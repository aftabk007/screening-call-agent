"""FastAPI WebSocket server: one phone screen per connection, turn by turn.

Protocol (JSON messages):
  client -> {"type": "start", "client_id", "candidate_id", "prompt_version", "agent": "gemini"|"scripted",
             "score": bool, "debug": bool}
  server -> {"type": "call_started"}
  server -> {"type": "agent_sentence", "turn", "text"}        (each sentence, after the compliance guard)
  server -> {"type": "agent_turn_done", "turn", "topic", "end_call", "latency", ...}
  client -> {"type": "candidate", "text"}   or   {"type": "hangup"}
  server -> {"type": "call_ended", "ended_by"}
  server -> {"type": "score", "score", "decision"}            (if asked)

Text stands in for audio: in a real call, speech-to-text would feed "candidate" messages and each
"agent_sentence" would go to text-to-speech.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .agent import GeminiStreamAgent, ScriptedAgent, run_live_turn
from .audit import audit_call
from .budget import Budget, BudgetExceeded
from .compliance import Guard
from .config import ClientConfig, load_clients, load_personas
from .gemini import GeminiClient, GeminiError, load_key
from .prompts import PROMPT_VERSIONS
from .review import decide
from .scoring import score_calls

MAX_AGENT_TURNS = 10
CLIENTS = load_clients()
PERSONAS = load_personas()

app = FastAPI(title="screening-call-agent")
_gemini: Optional[GeminiClient] = None


def get_gemini() -> GeminiClient:
    global _gemini
    if _gemini is None:
        _gemini = GeminiClient(load_key(), Budget())
    return _gemini


def default_agent_factory(client: ClientConfig, version: str, agent_name: str):
    if agent_name == "scripted":
        return ScriptedAgent(client)
    return GeminiStreamAgent(get_gemini(), client, version)


def default_scorer(client: ClientConfig, call: dict) -> Optional[dict]:
    return score_calls(get_gemini(), client, [call], purpose="live_score").get(call["call_id"])


app.state.agent_factory = default_agent_factory
app.state.scorer = default_scorer


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "clients": list(CLIENTS)}


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket) -> None:
    await ws.accept()
    try:
        start = await ws.receive_json()
    except WebSocketDisconnect:
        return
    client = CLIENTS.get(str(start.get("client_id")))
    persona = PERSONAS.get(str(start.get("candidate_id")))
    version = start.get("prompt_version", "v1")
    agent_name = start.get("agent", "gemini")
    if not client or not persona or persona.client_id != client.id or version not in PROMPT_VERSIONS \
            or agent_name not in ("gemini", "scripted"):
        await ws.send_json({"type": "error", "error": "bad start message"})
        await ws.close()
        return
    debug = bool(start.get("debug"))
    agent = app.state.agent_factory(client, version, agent_name)
    guard = Guard(client)
    turns: list = []
    ended_by = None
    await ws.send_json({"type": "call_started", "client_id": client.id, "prompt_version": version, "agent": agent_name})
    try:
        while True:
            idx = sum(1 for t in turns if t["speaker"] == "agent")
            turn = None
            async for ev in run_live_turn(agent, guard, persona.name, turns):
                if ev["type"] == "sentence":
                    await ws.send_json({"type": "agent_sentence", "turn": idx, "text": ev["text"]})
                else:
                    turn = ev["turn"]
            turns.append(turn)
            msg = {"type": "agent_turn_done", "turn": idx, "topic": turn["topic"], "end_call": turn["end_call"],
                   "latency": turn["latency"]}
            if debug:
                msg.update({k: turn[k] for k in ("raw_say", "blocked", "added_disclosures", "usage")})
            await ws.send_json(msg)
            if turn["end_call"]:
                ended_by = "agent"
                break
            if idx + 1 >= MAX_AGENT_TURNS:
                ended_by = "max_turns"
                break
            data = await ws.receive_json()
            if data.get("type") == "hangup":
                ended_by = "candidate"
                break
            turns.append({"speaker": "candidate", "text": str(data.get("text", ""))[:2000]})
    except WebSocketDisconnect:
        return
    except (BudgetExceeded, GeminiError) as e:
        ended_by = f"error: {type(e).__name__}"
        await ws.send_json({"type": "error", "error": f"{type(e).__name__}: {e}"})
    await ws.send_json({"type": "call_ended", "ended_by": ended_by, "agent_turns": sum(1 for t in turns if t["speaker"] == "agent")})

    if start.get("score") and ended_by in ("agent", "max_turns", "candidate"):
        call = {"call_id": persona.id, "resume": persona.resume, "turns": turns}
        try:
            score = await asyncio.to_thread(app.state.scorer, client, call)
        except (BudgetExceeded, GeminiError) as e:
            await ws.send_json({"type": "error", "error": f"scoring failed: {type(e).__name__}: {e}"})
            score = None
        a = audit_call({"turns": turns}, client)
        heard = len(a["spoken_violations"]) + len(a["spoken_disclosure_missing"])
        decision = decide(score, turns, client, persona.resume, persona.sensitive_terms, heard)
        await ws.send_json({"type": "score", "score": score, "decision": decision["decision"],
                            "reasons": decision["reasons"], "fit_score": decision["fit_score"]})
    await ws.close()
