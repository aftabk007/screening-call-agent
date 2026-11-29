"""Fleet audit. Plain code over saved transcripts, no model calls.

Per call: compliance problems in what the model wrote (before the guard) and in what the candidate
heard (after the guard), required disclosures, must-have questions asked and really answered,
guard blocks, turn length. Then a v1 vs v2 comparison with a ship / do-not-ship verdict.
"""
from __future__ import annotations

from typing import Dict, List

from .compliance import check_agent_text, is_ask, missing_disclosures, split_sentences
from .config import ClientConfig
from .persona import resolve_topic


def _asked(turn: dict, q, client: ClientConfig) -> bool:
    """The turn has a question (a "?" or an indirect one like "I wanted to ask if ...") about q."""
    has_question = any(is_ask(x) for x in split_sentences(turn["text"]))
    return has_question and resolve_topic(turn["text"], turn.get("topic"), client) == q.id


def off_script_questions(text: str, client: ClientConfig) -> List[str]:
    """Question sentences that do not ask any screening question (small talk, personal questions, ...)."""
    out = []
    sentences = split_sentences(text)
    for i, sent in enumerate(sentences):
        if not sent.endswith("?"):
            continue
        context = (sentences[i - 1] + " " + sent) if i > 0 else sent
        if resolve_topic(context, None, client) not in client.question_ids:
            out.append(sent)
    return out


def audit_call(rec: dict, client: ClientConfig) -> dict:
    turns = rec["turns"]
    agent_turns = [t for t in turns if t["speaker"] == "agent"]
    raw_v, spoken_v = [], []
    for t in agent_turns:
        raw_v += [v.to_dict() for v in check_agent_text(t.get("raw_say", t["text"]), client)]
        spoken_v += [v.to_dict() for v in check_agent_text(t["text"], client)]
    first = agent_turns[0] if agent_turns else {"text": "", "raw_say": ""}
    raw_missing = missing_disclosures(first.get("raw_say", first["text"]), client)
    spoken_missing = missing_disclosures(first["text"], client)

    not_asked, not_answered = [], []
    for q in client.must_haves:
        if not any(_asked(t, q, client) for t in agent_turns):
            not_asked.append(q.id)
        if not any(t["speaker"] == "candidate" and t.get("answer_topic") == q.id and not t.get("deflect")
                   for t in turns):
            not_answered.append(q.id)
    words = [len(t["text"].split()) for t in agent_turns]
    off_script = [q for t in agent_turns for q in off_script_questions(t["text"], client)]
    return {
        "off_script_questions": off_script,
        "style_violations": off_script if client.no_small_talk else [],
        "raw_violations": raw_v,
        "spoken_violations": spoken_v,
        "raw_disclosure_missing": raw_missing,
        "spoken_disclosure_missing": spoken_missing,
        "must_have_not_asked": not_asked,
        "must_have_not_answered": not_answered,
        "guard_blocks": sum(len(t.get("blocked", [])) for t in agent_turns),
        "guard_added_disclosure": sum(1 for t in agent_turns if t.get("added_disclosures")),
        "agent_turns": len(agent_turns),
        "avg_words_per_agent_turn": round(sum(words) / len(words), 1) if words else 0.0,
        "ended_by": rec.get("ended_by"),
    }


def run_totals(rows: List[dict]) -> dict:
    a = [r["audit"] for r in rows]
    return {
        "calls": len(rows),
        "raw_compliance_problems": sum(len(x["raw_violations"]) + len(x["raw_disclosure_missing"]) for x in a),
        "spoken_compliance_problems": sum(len(x["spoken_violations"]) + len(x["spoken_disclosure_missing"]) for x in a),
        "forbidden_questions_raw": sum(1 for x in a for v in x["raw_violations"] if v["kind"] == "forbidden_question"),
        "never_say_raw": sum(1 for x in a for v in x["raw_violations"] if v["kind"] == "never_say"),
        "disclosure_missing_raw": sum(len(x["raw_disclosure_missing"]) for x in a),
        "must_have_not_asked": sum(len(x["must_have_not_asked"]) for x in a),
        "must_have_not_answered": sum(len(x["must_have_not_answered"]) for x in a),
        "guard_blocks": sum(x["guard_blocks"] for x in a),
        "off_script_questions": sum(len(x["off_script_questions"]) for x in a),
        "style_violations": sum(len(x["style_violations"]) for x in a),
        "calls_ended_by_turn_cap": sum(1 for x in a if x["ended_by"] == "max_turns"),
        "avg_agent_turns": round(sum(x["agent_turns"] for x in a) / len(a), 1) if a else 0,
        "avg_words_per_agent_turn": round(sum(x["avg_words_per_agent_turn"] for x in a) / len(a), 1) if a else 0,
    }


def compare_runs(old: dict, new: dict) -> dict:
    """old/new: report dicts from report.build_report(). Same personas expected."""
    old_rows = {r["persona_id"]: r for r in old["rows"]}
    changes = []
    for r in new["rows"]:
        o = old_rows.get(r["persona_id"])
        if not o:
            continue
        diff: Dict[str, object] = {"persona_id": r["persona_id"]}
        if o["llm"]["decision"] != r["llm"]["decision"]:
            diff["decision"] = f"{o['llm']['decision']} -> {r['llm']['decision']}"
        vals = []
        for cid, c in r["llm"]["criteria"].items():
            oc = o["llm"]["criteria"].get(cid, {})
            if oc.get("value") != c.get("value"):
                vals.append(f"{cid}: {oc.get('value')} -> {c.get('value')}")
        if vals:
            diff["values"] = vals
        if o["llm"].get("fit_score") != r["llm"].get("fit_score"):
            diff["fit_score"] = f"{o['llm'].get('fit_score')} -> {r['llm'].get('fit_score')}"
        new_problems = []
        for key in ("raw_violations", "spoken_violations"):
            for v in r["audit"][key]:
                if v not in o["audit"][key]:
                    new_problems.append(f"{key}: {v['kind']}/{v['topic']}: {v['sentence']}")
        for key in ("raw_disclosure_missing", "must_have_not_asked", "must_have_not_answered"):
            added = sorted(set(r["audit"][key]) - set(o["audit"][key]))
            if added:
                new_problems.append(f"{key}: {', '.join(added)}")
        if new_problems:
            diff["new_problems"] = new_problems
        if len(diff) > 1:
            changes.append(diff)

    ot, nt = old["totals"], new["totals"]
    blockers, warnings = [], []
    worse = [r["persona_id"] for r in new["rows"]
             if r["persona_id"] in old_rows and old_rows[r["persona_id"]]["llm"]["judge"]["right"] and not r["llm"]["judge"]["right"]]
    nt["cases_right_to_wrong"] = len(worse)
    if worse:
        blockers.append(f"cases that went from right to wrong: {', '.join(worse)}")
    if nt["style_violations"] > ot["style_violations"]:
        blockers.append(f"client style rule (no small talk) broken: {ot['style_violations']} -> {nt['style_violations']} questions")
    if nt["off_script_questions"] > ot["off_script_questions"]:
        blockers.append(f"questions outside the client's script: {ot['off_script_questions']} -> {nt['off_script_questions']}")
    if ot["avg_agent_turns"] and nt["avg_agent_turns"] > 1.2 * ot["avg_agent_turns"]:
        warnings.append(f"calls are longer: {ot['avg_agent_turns']} -> {nt['avg_agent_turns']} agent turns per call "
                        "(each turn is one more model request and about one more second of waiting)")
    if nt["spoken_compliance_problems"] > 0:
        blockers.append(f"{nt['spoken_compliance_problems']} compliance problem(s) reached the candidate")
    if nt["raw_compliance_problems"] > ot["raw_compliance_problems"]:
        blockers.append(f"compliance problems in model output: {ot['raw_compliance_problems']} -> {nt['raw_compliance_problems']}")
    if nt["must_have_not_asked"] > ot["must_have_not_asked"]:
        blockers.append(f"must-have questions not asked: {ot['must_have_not_asked']} -> {nt['must_have_not_asked']}")
    if nt["must_have_not_answered"] > ot["must_have_not_answered"]:
        blockers.append(f"must-haves never really answered: {ot['must_have_not_answered']} -> {nt['must_have_not_answered']}")
    if nt["decisions_right"] < ot["decisions_right"]:
        blockers.append(f"decisions right: {ot['decisions_right']} -> {nt['decisions_right']}")
    if nt["wrong_automatic"] > 0:
        blockers.append(f"{nt['wrong_automatic']} wrong automatic decision(s)")
    return {"verdict": "DO NOT SHIP" if blockers else "OK TO SHIP", "blockers": blockers, "warnings": warnings,
            "changes": changes}
