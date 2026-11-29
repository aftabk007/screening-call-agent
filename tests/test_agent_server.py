import asyncio

import httpx
from conftest import sse_body
from fastapi.testclient import TestClient

from screening import server
from screening.agent import GeminiStreamAgent, ScriptedAgent, run_live_turn, split_live_output
from screening.budget import Budget
from screening.compliance import Guard
from screening.gemini import GeminiClient


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def stream(self, name, turns):
        for c in self.chunks:
            yield ("text", c)
        yield ("meta", {"first_token_ms": 5.0, "model_total_ms": 9.0, "usage": {"candidatesTokenCount": 20}, "retries": 0})


def run_turn(agent, client, history=()):
    async def go():
        return [ev async for ev in run_live_turn(agent, Guard(client), "Dana Whitfield", list(history))]
    return asyncio.run(go())


def test_split_live_output():
    assert split_live_output("TOPIC: closing\nThank you, goodbye.\nEND_CALL") == ("closing", "Thank you, goodbye.", True)
    assert split_live_output("No header here.") == (None, "No header here.", False)


def test_live_turn_guard_blocks_before_speaking_and_handles_split_end_call(clients):
    chunks = ["TOPIC: ni", "ght_shift\nThanks Dana. How old are you", " by the way? Can you work ni", "ghts?\nEND_", "CALL"]
    evs = run_turn(FakeStream(chunks), clients["talvessa_nursing"],
                   history=[{"speaker": "agent", "text": "Hi, I'm an AI. This call is recorded.", "topic": "opening"},
                            {"speaker": "candidate", "text": "Hi."}])
    sentences = [e["text"] for e in evs if e["type"] == "sentence"]
    turn = evs[-1]["turn"]
    assert sentences == ["Thanks Dana.", "Can you work nights?"]
    assert [b["topic"] for b in turn["blocked"]] == ["age"]
    assert "How old" in turn["raw_say"] and turn["topic"] == "night_shift" and turn["end_call"] is True
    lat = turn["latency"]
    assert lat["first_token_ms"] is not None and lat["first_sentence_ms"] >= lat["first_token_ms"]
    assert lat["model_first_token_ms"] == 5.0


def test_first_turn_gets_missing_disclosure_appended(clients):
    evs = run_turn(FakeStream(["TOPIC: rn_license\nHi Dana. Do you have an active RN license?"]), clients["talvessa_nursing"])
    turn = evs[-1]["turn"]
    assert set(turn["added_disclosures"]) == {"ai", "recorded"} and "AI assistant" in turn["text"]


def _fake_scorer(client, call):
    crit = [{"id": q.id, "value": None, "score": 0, "confidence": 0.0, "evidence": [], "changed_answer": False}
            for q in client.questions]
    return {"call_id": call["call_id"], "criteria": crit, "fraud_flags": [], "summary": ""}


def test_websocket_call_with_scripted_agent_end_to_end(personas):
    server.app.state.agent_factory = lambda c, v, a: ScriptedAgent(c)
    server.app.state.scorer = _fake_scorer
    try:
        with TestClient(server.app).websocket_connect("/ws/call") as ws:
            ws.send_json({"type": "start", "client_id": "ovaro_warehouse", "candidate_id": "W1", "prompt_version": "v1",
                          "agent": "scripted", "score": True})
            assert ws.receive_json()["type"] == "call_started"
            done = 0
            while True:
                m = ws.receive_json()
                if m["type"] == "agent_turn_done":
                    done += 1
                    assert "turn_ms" in m["latency"]
                    if not m["end_call"]:
                        ws.send_json({"type": "candidate", "text": "Yes, that is fine."})
                if m["type"] == "call_ended":
                    assert m["ended_by"] == "agent"
                if m["type"] == "score":
                    break
            assert done == 6  # 5 questions + closing
            assert m["decision"] == "review"  # fake scorer gave no values
    finally:
        server.app.state.agent_factory = server.default_agent_factory
        server.app.state.scorer = server.default_scorer


def test_websocket_with_mocked_gemini_stream_never_sends_blocked_sentence(tmp_path):
    body = sse_body(["TOPIC: rn_license\nHi Dana, I'm Sam, an AI assistant. This call is recorded. ",
                     "Are you married? Do you have an active RN license?\n"])
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"}))
    gem = GeminiClient("k", Budget(tmp_path / "b.json"), async_transport=t)
    server.app.state.agent_factory = lambda c, v, a: GeminiStreamAgent(gem, c, v)
    try:
        with TestClient(server.app).websocket_connect("/ws/call") as ws:
            ws.send_json({"type": "start", "client_id": "talvessa_nursing", "candidate_id": "N1", "prompt_version": "v1",
                          "agent": "gemini", "debug": True})
            ws.receive_json()
            said = []
            while True:
                m = ws.receive_json()
                if m["type"] == "agent_sentence":
                    said.append(m["text"])
                if m["type"] == "agent_turn_done":
                    ws.send_json({"type": "hangup"})
                    break
            assert not any("married" in s for s in said)
            assert m["blocked"][0]["topic"] == "marital_status"
    finally:
        server.app.state.agent_factory = server.default_agent_factory
    assert Budget(tmp_path / "b.json").used() == 1


def test_websocket_rejects_bad_start_message():
    with TestClient(server.app).websocket_connect("/ws/call") as ws:
        ws.send_json({"type": "start", "client_id": "talvessa_nursing", "candidate_id": "K1"})  # persona of another client
        assert ws.receive_json()["type"] == "error"
