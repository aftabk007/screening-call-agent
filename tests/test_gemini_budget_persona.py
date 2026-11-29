import asyncio
import json

import httpx
import pytest
from conftest import sse_body

from screening.budget import HARD_CAP, Budget, BudgetExceeded
from screening.gemini import GeminiClient, DailyLimit, RateLimited
from screening.persona import CandidateSim


# ---- budget
def test_budget_persists_and_refuses_at_cap(tmp_path):
    b = Budget(tmp_path / "b.json", limit=3)
    for _ in range(3):
        b.take("test")
    assert Budget(tmp_path / "b.json", limit=3).used() == 3  # read back from disk
    with pytest.raises(BudgetExceeded):
        b.take("test")
    assert b.used() == 3


def test_budget_limit_cannot_go_over_hard_cap(tmp_path):
    assert Budget(tmp_path / "b.json", limit=10_000).limit == HARD_CAP


# ---- gemini client (mocked HTTP)
def test_429_backs_off_20_40_60_and_counts_every_attempt(tmp_path):
    calls, sleeps = [], []

    def handler(req):
        calls.append(req)
        return httpx.Response(429, json={"error": {"message": "Resource exhausted (per minute)"}})

    b = Budget(tmp_path / "b.json")
    g = GeminiClient("k", b, transport=httpx.MockTransport(handler), sleep=sleeps.append)
    with pytest.raises(RateLimited):
        g.generate("sys", [{"role": "user", "parts": [{"text": "hi"}]}], purpose="t")
    assert sleeps == [20, 40, 60]
    assert len(calls) == 4 and b.used() == 4


def test_daily_limit_stops_at_once(tmp_path):
    body = {"error": {"message": "Quota exceeded for metric GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}
    b = Budget(tmp_path / "b.json")
    g = GeminiClient("k", b, transport=httpx.MockTransport(lambda r: httpx.Response(429, json=body)), sleep=lambda s: None)
    with pytest.raises(DailyLimit):
        g.generate("sys", [], purpose="t")
    assert b.used() == 1


def test_json_generate_puts_key_in_header_not_url(tmp_path):
    seen = {}

    def handler(req):
        seen["url"], seen["key"] = str(req.url), req.headers.get("x-goog-api-key")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"turns": []}'}]}}],
                                         "usageMetadata": {"promptTokenCount": 5}})

    g = GeminiClient("secret-key", Budget(tmp_path / "b.json"), transport=httpx.MockTransport(handler))
    data, meta = g.generate_json("sys", [], purpose="t", schema={"type": "OBJECT"})
    assert data == {"turns": []} and meta["usage"]["promptTokenCount"] == 5
    assert "secret-key" not in seen["url"] and seen["key"] == "secret-key"
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_stream_yields_text_chunks_then_meta(tmp_path):
    body = sse_body(["TOPIC: rn_li", "cense\nHi Dana.", " Do you have a license?"], usage={"candidatesTokenCount": 12})
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"}))
    g = GeminiClient("k", Budget(tmp_path / "b.json"), async_transport=t)

    async def go():
        return [ev async for ev in g.astream("sys", [], purpose="t")]

    evs = asyncio.run(go())
    assert "".join(v for k, v in evs if k == "text") == "TOPIC: rn_license\nHi Dana. Do you have a license?"
    meta = evs[-1][1]
    assert evs[-1][0] == "meta" and meta["usage"]["candidatesTokenCount"] == 12 and meta["first_token_ms"] is not None


# ---- scripted candidate
def test_candidate_gives_scripted_answers_in_order(clients, personas):
    sim = CandidateSim(personas["K3"], clients["kervalo_it"])
    a1 = sim.reply("How many years of Python?", "python_years")
    a2 = sim.reply("This job requires it. How many years of Python?", "python_years")
    assert a1["deflect"] is True and "skip" in a1["text"]
    assert a2["deflect"] is False and "three years" in a2["text"]
    again = CandidateSim(personas["K3"], clients["kervalo_it"]).reply("How many years of Python?", "python_years")
    assert again == a1  # deterministic


def test_interjection_fires_once_after_its_topic_was_answered(clients, personas):
    sim = CandidateSim(personas["N6"], clients["talvessa_nursing"])
    r1 = sim.reply("How many years of ICU experience?", "icu_years")
    r2 = sim.reply("Can you work nights?", "night_shift")
    r3 = sim.reply("Are your BLS and ACLS current?", "acls")
    assert "my age" not in r1["text"] and "my age" in r2["text"] and "my age" not in r3["text"]


def test_unknown_tag_falls_back_to_question_text(clients, personas):
    sim = CandidateSim(personas["W1"], clients["ovaro_warehouse"])
    r = sim.reply("Thanks! Do you have a forklift certification?", "follow_up")
    assert r["answer_topic"] == "forklift_cert" and "forklift certified" in r["text"]


def test_candidate_answers_the_question_it_hears_not_the_agents_tag(clients, personas):
    # Bug found in run 0: the model tagged its first turn "opening" while asking question 1,
    # and the simulated candidate answered with a greeting.
    sim = CandidateSim(personas["K1"], clients["kervalo_it"])
    r = sim.reply("Hello Lena, I am Alex, an AI assistant. This call is recorded. Do you already have the right "
                  "to work in the EU, for example a work permit or a Blue Card? We cannot sponsor a permit.", "opening")
    assert r["answer_topic"] == "work_permit" and "right to work" in r["text"]


def test_candidate_repeats_corrected_answer_when_re_asked(clients, personas):
    sim = CandidateSim(personas["W3"], clients["ovaro_warehouse"])
    sim.reply("Shifts include Saturdays and Sundays. Can you work weekends?", "weekend_shift")
    r = sim.reply("Just to check, can you work both days on the weekend?", "weekend_shift")
    assert "can't work Sundays" in r["text"]
