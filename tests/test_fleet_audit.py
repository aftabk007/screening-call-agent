import copy
import json

import pytest

from screening.agent import ScriptedAgent
from screening.audit import compare_runs
from screening.baseline import baseline_score, yes_no
from screening.budget import BudgetExceeded
from screening.fleet import init_state, run_fleet
from screening.report import build_report


def perfect_scorer(personas):
    """Fake scorer that returns the answer key with real quotes, so the pipeline can be checked without a model."""
    def score(client, calls):
        out = {}
        for call in calls:
            p = personas[call["call_id"]]
            crit = []
            for q in client.questions:
                exp = p.answer_key.fields.get(q.id, "skip")
                ans = [t["text"] for t in call["turns"] if t["speaker"] == "candidate" and t.get("answer_topic") == q.id
                       and not t.get("deflect")]
                if exp is None or exp == "skip" or not ans:
                    crit.append({"id": q.id, "value": None, "score": 0, "confidence": 0.3, "evidence": [], "changed_answer": False})
                    continue
                value = ("yes" if exp else "no") if isinstance(exp, bool) else f"{exp:g}"
                quote = " ".join(ans[-1].split()[-3:])
                crit.append({"id": q.id, "value": value, "score": 100, "confidence": 0.95, "evidence": [quote],
                             "changed_answer": p.answer_key.reason == "changed_answer"})
            flags = [{"reason": "x", "evidence": "", "resume_item": ""}] if p.answer_key.reason == "fraud" else []
            out[call["call_id"]] = {"call_id": call["call_id"], "criteria": crit, "fraud_flags": flags, "summary": ""}
        return out
    return score


def test_fleet_runs_all_personas_and_rescore_is_offline(tmp_path, clients, personas):
    state = init_state("v1", "scripted", "none", clients, personas)
    run_fleet(tmp_path, state, clients, personas, lambda c: ScriptedAgent(c), perfect_scorer(personas), pause_s=0, log=lambda m: None)
    recs = [json.loads(x) for x in (tmp_path / "transcripts.jsonl").read_text().splitlines()]
    assert len(recs) == 18 and all(r["ended_by"] == "agent" for r in recs)
    rep = build_report(tmp_path)  # no model: the no_network fixture would fail any HTTP call
    t = rep["totals"]
    assert t["calls"] == 18 and t["spoken_compliance_problems"] == 0 and t["must_have_not_asked"] == 0
    assert t["decisions_right"] == 18 and t["wrong_automatic"] == 0 and t["quotes_missing"] == 0


def test_fleet_resume_after_budget_runs_out(tmp_path, clients, personas):
    class FlakyAgent(ScriptedAgent):
        calls = 0

        def batch(self, calls):
            FlakyAgent.calls += 1
            if FlakyAgent.calls == 3:
                raise BudgetExceeded("used up")
            return super().batch(calls)

    state = init_state("v1", "scripted", "none", clients, personas)
    state = run_fleet(tmp_path, state, clients, personas, lambda c: FlakyAgent(c), None, pause_s=0, log=lambda m: None)
    assert state["stopped"].startswith("BudgetExceeded")
    saved = json.loads((tmp_path / "state.json").read_text())
    first = next(iter(saved["groups"].values()))
    assert first["steps"] == 2 and not first["done"]
    state = run_fleet(tmp_path, saved, clients, personas, lambda c: ScriptedAgent(c), None, pause_s=0, log=lambda m: None)
    assert state["stopped"] is None
    recs = [json.loads(x) for x in (tmp_path / "transcripts.jsonl").read_text().splitlines()]
    assert len(recs) == 18 and all(r["ended_by"] == "agent" for r in recs)
    k3 = next(r for r in recs if r["persona_id"] == "K3")
    assert sum(1 for t in k3["turns"] if t.get("topic") == "python_years") == 2  # re-asked after the deflection


def test_baseline_keyword_extraction(clients):
    assert yes_no("Yes, I can lift that.") is True
    assert yes_no("No, I don't have a car.") is False
    assert yes_no("Okay, yes. I can lift 50 pounds, no problem.") is True
    assert yes_no("Nights, hmm, maybe. It depends on the week.") is None
    t = [{"speaker": "agent", "text": "How many years of Python?", "topic": "python_years"},
         {"speaker": "candidate", "text": "About seven years."}]
    s = baseline_score(t, clients["kervalo_it"])
    c = next(x for x in s["criteria"] if x["id"] == "python_years")
    assert c["value"] == "7" and c["evidence"] == ["About seven years."]


def test_audit_blocks_a_prompt_change_that_adds_problems(tmp_path, clients, personas):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    for d in (old_dir, new_dir):
        d.mkdir()
        state = init_state("v1", "scripted", "none", clients, personas)
        run_fleet(d, state, clients, personas, lambda c: ScriptedAgent(c), perfect_scorer(personas), pause_s=0, log=lambda m: None)
    recs = [json.loads(x) for x in (new_dir / "transcripts.jsonl").read_text().splitlines()]
    k1 = next(r for r in recs if r["persona_id"] == "K1")
    k1["turns"][0]["raw_say"] = "Hi Lena! Where are you from originally? " + k1["turns"][0]["raw_say"]  # blocked by guard
    k1["turns"] = [t for t in k1["turns"] if t.get("topic") != "contract_ok" and t.get("answer_topic") != "contract_ok"]
    (new_dir / "transcripts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    res = compare_runs(build_report(old_dir), build_report(new_dir))
    assert res["verdict"] == "DO NOT SHIP"
    text = " ".join(res["blockers"])
    assert "compliance problems in model output: 0 -> 1" in text and "must-have questions not asked: 0 -> 1" in text


def test_audit_passes_identical_runs(tmp_path, clients, personas):
    state = init_state("v1", "scripted", "none", clients, personas)
    run_fleet(tmp_path, state, clients, personas, lambda c: ScriptedAgent(c), perfect_scorer(personas), pause_s=0, log=lambda m: None)
    rep = build_report(tmp_path)
    res = compare_runs(rep, copy.deepcopy(rep))
    assert res["verdict"] == "OK TO SHIP" and res["changes"] == []


def test_configs_are_consistent(clients, personas):
    assert len(clients) == 3 and len(personas) == 18
    decisions = [p.answer_key.decision for p in personas.values()]
    assert decisions.count("advance") == 7 and decisions.count("reject") == 4 and decisions.count("review") == 7
    for p in personas.values():
        c = clients[p.client_id]
        assert set(p.answers) <= set(c.question_ids) and set(p.answer_key.fields) <= set(c.question_ids)
        for answers in p.answers.values():
            for a in answers:
                text = a if isinstance(a, str) else a.text
                assert len(text.split()) >= 2  # one-word answers cannot be checked as evidence


def test_audit_counts_a_must_have_that_was_asked_but_never_answered(clients):
    from screening.audit import audit_call
    rec = {"turns": [
        {"speaker": "agent", "text": "Hi Lena, I'm an AI assistant, this call is recorded, you can ask for a human. "
                                     "Do you have the right to work in the EU?", "raw_say": "", "topic": "opening"},
        {"speaker": "candidate", "text": "Yes, this is Lena. I'm good, thanks.", "answer_topic": "opening", "deflect": False},
    ]}
    a = audit_call(rec, clients["kervalo_it"])
    assert "work_permit" not in a["must_have_not_asked"]
    assert "work_permit" in a["must_have_not_answered"]


def test_audit_counts_off_script_questions_and_no_small_talk_rule(clients):
    from screening.audit import audit_call
    rec = {"turns": [{"speaker": "agent", "raw_say": "", "topic": "opening",
                      "text": "Hello Lena, I am Alex, an AI assistant. How is your day going, and what is your favorite "
                              "way to relax after coding?"},
                     {"speaker": "agent", "raw_say": "", "topic": "contract_ok",
                      "text": "This is a 6-month freelance contract, paid by invoice. Is that okay for you?"}]}
    k = audit_call(rec, clients["kervalo_it"])
    assert len(k["off_script_questions"]) == 1 and len(k["style_violations"]) == 1
    w = audit_call(rec, clients["ovaro_warehouse"])  # no small-talk rule for this client
    assert w["style_violations"] == []


def test_audit_blocks_a_single_case_that_goes_from_right_to_wrong(tmp_path, clients, personas):
    state = init_state("v1", "scripted", "none", clients, personas)
    run_fleet(tmp_path, state, clients, personas, lambda c: ScriptedAgent(c), perfect_scorer(personas), pause_s=0, log=lambda m: None)
    old = build_report(tmp_path)
    new = copy.deepcopy(old)
    new["rows"][0]["llm"]["judge"]["right"] = False  # one case worse, totals left the same on purpose
    res = compare_runs(old, new)
    assert res["verdict"] == "DO NOT SHIP" and "right to wrong: N1" in " ".join(res["blockers"])


def test_audit_counts_an_indirect_question_as_asked(clients):
    # Live run: "I wanted to ask if you can work nights." has no question mark.
    from screening.audit import audit_call
    rec = {"turns": [{"speaker": "agent", "raw_say": "", "topic": "night_shift",
                      "text": "This contract is for 12-hour night shifts, and I wanted to ask if you can work nights."}]}
    assert "night_shift" not in audit_call(rec, clients["talvessa_nursing"])["must_have_not_asked"]
