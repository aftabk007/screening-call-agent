"""Live run: a scripted candidate talks to the server over a real WebSocket, one call at a time.

Measures latency on the candidate's side too: from the moment the candidate's answer is sent to the first
agent sentence and to the end of the agent's turn. A short pause between turns stands in for the candidate
speaking (not counted in any latency).
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
from typing import List, Optional

import uvicorn
import websockets

from .config import RESULTS_DIR, ClientConfig, Persona
from .persona import CandidateSim


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ServerThread:
    def __init__(self, app, port: int) -> None:
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "ServerThread":
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


async def run_call(url: str, persona: Persona, client: ClientConfig, version: str, agent_name: str,
                   score: bool, pause_s: float) -> dict:
    sim = CandidateSim(persona, client)
    turns: List[dict] = []
    result = {"persona_id": persona.id, "client_id": client.id, "prompt_version": version, "agent": agent_name,
              "mode": "live", "ended_by": None, "score": None, "decision": None, "errors": []}
    async with websockets.connect(url, max_size=2 ** 22) as ws:
        await ws.send(json.dumps({"type": "start", "client_id": client.id, "candidate_id": persona.id,
                                  "prompt_version": version, "agent": agent_name, "score": score, "debug": True}))
        t_send = time.perf_counter()
        sentences: List[str] = []
        first_at: Optional[float] = None
        while True:
            msg = json.loads(await ws.recv())
            kind = msg.get("type")
            if kind == "agent_sentence":
                if first_at is None:
                    first_at = time.perf_counter()
                sentences.append(msg["text"])
            elif kind == "agent_turn_done":
                done_at = time.perf_counter()
                turn = {"speaker": "agent", "text": " ".join(sentences), "raw_say": msg.get("raw_say"),
                        "topic": msg.get("topic"), "end_call": msg.get("end_call"), "blocked": msg.get("blocked", []),
                        "added_disclosures": msg.get("added_disclosures", []), "latency": msg.get("latency"),
                        "usage": msg.get("usage", {}),
                        "client_latency": {
                            "client_first_sentence_ms": round((first_at - t_send) * 1000, 1) if first_at else None,
                            "client_turn_ms": round((done_at - t_send) * 1000, 1)}}
                turns.append(turn)
                sentences, first_at = [], None
                if turn["end_call"]:
                    continue
                r = sim.reply(turn["text"], turn["topic"])
                turns.append({"speaker": "candidate", "text": r["text"], "answer_topic": r["answer_topic"],
                              "deflect": r["deflect"]})
                await asyncio.sleep(pause_s)
                t_send = time.perf_counter()
                await ws.send(json.dumps({"type": "candidate", "text": r["text"]}))
            elif kind == "call_ended":
                result["ended_by"] = msg.get("ended_by")
                if not score or not str(msg.get("ended_by", "")).split(":")[0] in ("agent", "max_turns", "candidate"):
                    break
            elif kind == "score":
                result.update({"score": msg.get("score"), "decision": msg.get("decision"),
                               "reasons": msg.get("reasons"), "fit_score": msg.get("fit_score")})
                break
            elif kind == "error":
                result["errors"].append(msg.get("error"))
    if result["ended_by"] == "max_turns" and turns and turns[-1]["speaker"] == "candidate":
        turns.pop()  # the server ended the call before reading this answer
    result["turns"] = turns
    return result


def new_live_dir(version: str, agent_name: str) -> Path:
    d = RESULTS_DIR / "live" / f"{time.strftime('%Y%m%d-%H%M%S')}-{version}-{agent_name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def save_live(run_dir: Path, results: List[dict]) -> None:
    with open(run_dir / "transcripts.jsonl", "a") as f:
        for r in results:
            rec = {k: v for k, v in r.items() if k not in ("score",)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(run_dir / "scores.jsonl", "a") as f:
        for r in results:
            if r.get("score") is not None or r.get("decision"):
                f.write(json.dumps({"persona_id": r["persona_id"], "client_id": r["client_id"],
                                    "prompt_version": r["prompt_version"], "score": r.get("score")},
                                   ensure_ascii=False) + "\n")
