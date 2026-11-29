"""Interviewer agents.

- GeminiStreamAgent: one streamed model request per agent turn (the live WebSocket path).
- ScriptedAgent: no model; fixed wording, same rules. Used in tests and as the latency floor.
- run_live_turn(): reads the stream, takes the TOPIC line, cuts the speech into sentences, runs the
  compliance guard on each sentence before it is "spoken", and times everything.
- batch_next_turns(): the fleet path. One model request returns the next turn for several calls
  of the same client at once (lockstep), to fit the request budget.
"""
from __future__ import annotations

import re
import time
from typing import AsyncIterator, Dict, List, Optional, Tuple

from .compliance import Guard, SentenceStreamer
from .config import ClientConfig
from .gemini import GeminiClient
from .prompts import (BATCH_TURN_SCHEMA, batch_contents, batch_system, live_contents, live_system)

TOPIC_RE = re.compile(r"\s*TOPIC:\s*([A-Za-z0-9_:\-]+)[^\n]*\n?(.*)", re.S)


def parse_topic_line(text: str) -> Tuple[Optional[str], str]:
    m = TOPIC_RE.match(text)
    if not m:
        return None, text
    return m.group(1).strip(), m.group(2)


def split_live_output(raw: str) -> Tuple[Optional[str], str, bool]:
    topic, rest = parse_topic_line(raw)
    end = "END_CALL" in rest
    return topic, rest.replace("END_CALL", "").strip(), end


# ---------------------------------------------------------------- scripted agent
class ScriptedAgent:
    name = "scripted"

    def __init__(self, client: ClientConfig) -> None:
        self.client = client

    def next_turn(self, candidate_name: str, turns: List[dict]) -> Tuple[str, str, bool]:
        c = self.client
        agent_turns = [t for t in turns if t["speaker"] == "agent"]
        first = candidate_name.split()[0]
        if not agent_turns:
            q = c.questions[0]
            disclosures = " ".join(d.text for d in c.required_disclosures)
            return q.id, f"Hi {first}, this is {c.agent_name} from {c.agency}. {disclosures} {q.text}", False
        asked: Dict[str, int] = {}
        for t in agent_turns:
            asked[t.get("topic") or ""] = asked.get(t.get("topic") or "", 0) + 1
        last_agent = agent_turns[-1]
        last_cand = next((t for t in reversed(turns) if t["speaker"] == "candidate"), None)
        q_last = c.question(last_agent.get("topic") or "")
        if (q_last and q_last.is_must_have and last_cand and "skip" in last_cand["text"].lower()
                and asked.get(q_last.id, 0) < 2):
            return q_last.id, f"I understand. This job requires an answer to this one. {q_last.text}", False
        for q in c.questions:
            if q.id not in asked:
                return q.id, f"Thank you. {q.text}", False
        return "closing", "Thank you for your time. A recruiter will review this call and follow up with you. Goodbye.", True

    async def stream(self, candidate_name: str, turns: List[dict]) -> AsyncIterator[Tuple[str, object]]:
        topic, say, end = self.next_turn(candidate_name, turns)
        raw = f"TOPIC: {topic}\n{say}" + ("\nEND_CALL" if end else "")
        for i in range(0, len(raw), 12):
            yield ("text", raw[i:i + 12])
        yield ("meta", {"first_token_ms": 0.0, "model_total_ms": 0.0, "usage": {}, "retries": 0})

    def batch(self, calls: List[dict]) -> Dict[str, dict]:
        out = {}
        for call in calls:
            topic, say, end = self.next_turn(call["candidate_name"], call["turns"])
            out[call["call_id"]] = {"topic": topic, "say": say, "end_call": end}
        return out


# ---------------------------------------------------------------- gemini agent
class GeminiStreamAgent:
    name = "gemini"

    def __init__(self, gemini: GeminiClient, client: ClientConfig, version: str, thinking: Optional[str] = "minimal",
                 purpose: str = "live_turn") -> None:
        self.gemini = gemini
        self.client = client
        self.version = version
        self.thinking = thinking
        self.purpose = purpose
        self.system = live_system(client, version)

    async def stream(self, candidate_name: str, turns: List[dict]) -> AsyncIterator[Tuple[str, object]]:
        async for ev in self.gemini.astream(self.system, live_contents(candidate_name, turns),
                                            purpose=f"{self.purpose}:{self.client.id}:{self.version}",
                                            thinking=self.thinking, max_tokens=1024):
            yield ev

    def batch(self, calls: List[dict], purpose: str = "fleet_turns") -> Dict[str, dict]:
        return batch_next_turns(self.gemini, self.client, self.version, calls, thinking=self.thinking, purpose=purpose)


def batch_next_turns(gemini: GeminiClient, client: ClientConfig, version: str, calls: List[dict],
                     thinking: Optional[str] = "minimal", purpose: str = "fleet_turns") -> Dict[str, dict]:
    data, _meta = gemini.generate_json(batch_system(client, version), batch_contents(calls),
                                       purpose=f"{purpose}:{client.id}:{version}", schema=BATCH_TURN_SCHEMA,
                                       thinking=thinking, max_tokens=8192)
    out: Dict[str, dict] = {}
    for item in data.get("turns", []):
        cid = str(item.get("call_id", "")).strip()
        if cid and cid not in out:
            out[cid] = {"topic": str(item.get("topic", "")).strip(), "say": str(item.get("say", "")).strip(),
                        "end_call": bool(item.get("end_call", False))}
    return out


# ---------------------------------------------------------------- one live turn
async def run_live_turn(agent, guard: Guard, candidate_name: str, turns: List[dict]) -> AsyncIterator[dict]:
    """Yields {"type": "sentence", "text"} as sentences pass the guard, then {"type": "done", "turn": {...}}."""
    first_turn = not any(t["speaker"] == "agent" for t in turns)
    t0 = time.perf_counter()

    def ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    raw = ""
    header = ""
    header_done = False
    topic: Optional[str] = None
    streamer = SentenceStreamer()
    spoken: List[str] = []
    blocked: list = []
    end_call = False
    first_token_ms = None
    first_sentence_ms = None
    meta: dict = {}

    def take(sentences: List[str]) -> List[str]:
        nonlocal end_call
        released = []
        for s in sentences:
            if "END_CALL" in s:
                end_call = True
                s = s.replace("END_CALL", "").strip()
            if not s:
                continue
            v = guard.allow(s)
            if v:
                blocked.extend(x.to_dict() for x in v)
                continue
            spoken.append(s)
            released.append(s)
        return released

    async for kind, val in agent.stream(candidate_name, turns):
        if kind == "meta":
            meta = val  # type: ignore[assignment]
            continue
        if first_token_ms is None:
            first_token_ms = ms()
        raw += val  # type: ignore[operator]
        if not header_done:
            header += val  # type: ignore[operator]
            if "\n" in header or (len(header) > 40 and not header.lstrip().upper().startswith("TOPIC")):
                header_done = True
                topic, rest = parse_topic_line(header)
                new = streamer.feed(rest)
            else:
                continue
        else:
            new = streamer.feed(val)  # type: ignore[arg-type]
        for s in take(new):
            if first_sentence_ms is None:
                first_sentence_ms = ms()
            yield {"type": "sentence", "text": s}

    if not header_done:
        topic, rest = parse_topic_line(header)
        streamer.feed(rest)
    for s in take(streamer.flush()):
        if first_sentence_ms is None:
            first_sentence_ms = ms()
        yield {"type": "sentence", "text": s}

    added: List[str] = []
    if first_turn:
        added = guard.missing_after_first_turn(" ".join(spoken))
        if added:
            s = guard.disclosure_text(added)
            spoken.append(s)
            if first_sentence_ms is None:
                first_sentence_ms = ms()
            yield {"type": "sentence", "text": s}
    if not spoken:
        spoken.append("Okay, let's continue.")
        if first_sentence_ms is None:
            first_sentence_ms = ms()
        yield {"type": "sentence", "text": spoken[-1]}

    _t, raw_say, raw_end = split_live_output(raw)
    turn = {
        "speaker": "agent",
        "text": " ".join(spoken),
        "raw_say": raw_say,
        "topic": topic,
        "end_call": end_call or raw_end,
        "blocked": blocked,
        "added_disclosures": added,
        "latency": {
            "first_token_ms": first_token_ms,
            "first_sentence_ms": first_sentence_ms,
            "turn_ms": ms(),
            "model_first_token_ms": round(meta["first_token_ms"], 1) if meta.get("first_token_ms") is not None else None,
            "model_total_ms": round(meta.get("model_total_ms", 0.0), 1),
            "retries": meta.get("retries", 0),
        },
        "usage": meta.get("usage", {}),
    }
    yield {"type": "done", "turn": turn}
