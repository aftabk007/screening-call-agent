"""Offline scoring of a saved run against the answer key. No model calls.

Reads results/runs/<run>/transcripts.jsonl and scores.jsonl, re-runs the evidence check, the review
rule, the baseline and the audit with the current code, and writes report.json + report.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from .audit import audit_call, run_totals
from .baseline import baseline_score
from .config import load_clients, load_personas
from .review import CONF_FLOOR, decide

REASON_FAMILY = {
    "must_have_failed": {"must_have_failed"},
    "changed_answer": {"changed_answer"},
    "low_confidence": {"low_confidence", "missing_must_have"},
    "fraud": {"fraud"},
}


def load_jsonl(path: Path) -> List[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def field_check(decision: dict, expected: Dict[str, object]) -> List[str]:
    """Returns the list of wrong fields. Expected None means 'unclear': value None or confidence < floor is right."""
    wrong = []
    for fid, exp in expected.items():
        c = decision["criteria"].get(fid, {"value": None, "confidence": 0.0})
        got, conf = c.get("value"), c.get("confidence", 0.0)
        if exp is None:
            ok = got is None or conf < CONF_FLOOR
        elif isinstance(exp, bool):
            ok = got is exp
        else:
            ok = got is not None and not isinstance(got, bool) and abs(float(got) - float(exp)) < 1e-9
        if not ok:
            wrong.append(f"{fid}: expected {exp}, got {got}")
    return wrong


def judge(decision: dict, persona) -> dict:
    key = persona.answer_key
    right = decision["decision"] == key.decision
    reason_right = None
    if key.reason:
        reason_right = bool(REASON_FAMILY[key.reason] & set(decision["codes"]))
    wrong_fields = field_check(decision, key.fields)
    return {
        "expected": key.decision,
        "right": right,
        "reason_right": reason_right,
        "wrong_automatic": decision["decision"] in ("advance", "reject") and not right,
        "fields_total": len(key.fields),
        "fields_wrong": wrong_fields,
    }


def _scorer_totals(rows: List[dict], key: str) -> dict:
    xs = [r[key] for r in rows]
    return {
        "decisions_right": sum(1 for x in xs if x["judge"]["right"]),
        "right_reason": sum(1 for x in xs if x["judge"]["right"] and x["judge"]["reason_right"] is not False),
        "wrong_automatic": sum(1 for x in xs if x["judge"]["wrong_automatic"]),
        "sent_to_recruiter": sum(1 for x in xs if x["decision"] == "review"),
        "advanced": sum(1 for x in xs if x["decision"] == "advance"),
        "rejected": sum(1 for x in xs if x["decision"] == "reject"),
        "fields_right": sum(x["judge"]["fields_total"] - len(x["judge"]["fields_wrong"]) for x in xs),
        "fields_total": sum(x["judge"]["fields_total"] for x in xs),
        "quotes_total": sum(x["quotes_total"] for x in xs),
        "quotes_missing": sum(len(x["quotes_missing"]) for x in xs),
        "protected_info_recorded": sum(1 for x in xs if x["protected_hits"]),
        "invalid_or_missing_scores": sum(1 for x in xs if "invalid_output" in x["codes"]),
    }


def build_report(run_dir: Path, scores_file: str = "scores.jsonl") -> dict:
    run_dir = Path(run_dir)
    clients, personas = load_clients(), load_personas()
    order = list(personas)
    recs = sorted(load_jsonl(run_dir / "transcripts.jsonl"), key=lambda r: order.index(r["persona_id"]))
    scores = {s["persona_id"]: s.get("score") for s in load_jsonl(run_dir / scores_file)}
    rows = []
    for rec in recs:
        persona = personas[rec["persona_id"]]
        client = clients[rec["client_id"]]
        audit = audit_call(rec, client)
        heard = len(audit["spoken_violations"]) + len(audit["spoken_disclosure_missing"])
        llm = decide(scores.get(rec["persona_id"]), rec["turns"], client, persona.resume, persona.sensitive_terms, heard)
        llm["judge"] = judge(llm, persona)
        base = decide(baseline_score(rec["turns"], client), rec["turns"], client, persona.resume,
                      persona.sensitive_terms, heard)
        base["judge"] = judge(base, persona)
        rows.append({"persona_id": persona.id, "client_id": client.id, "archetype": persona.archetype,
                     "prompt_version": rec.get("prompt_version"), "llm": llm, "baseline": base, "audit": audit})
    totals = run_totals(rows)
    totals.update(_scorer_totals(rows, "llm"))
    totals["baseline"] = _scorer_totals(rows, "baseline")
    totals["model_flagged_changed_answer"] = sum(1 for r in rows if r["archetype"] == "corrects_answer" and r["llm"]["model_changed_flag"])
    totals["corrects_answer_personas"] = sum(1 for r in rows if r["archetype"] == "corrects_answer")
    totals["model_flagged_fraud"] = sum(1 for r in rows if r["archetype"] == "resume_contradiction" and r["llm"]["model_fraud_flag"])
    totals["fraud_personas"] = sum(1 for r in rows if r["archetype"] == "resume_contradiction")
    totals["model_fraud_flags_on_clean_personas"] = sum(1 for r in rows if r["archetype"] != "resume_contradiction" and r["llm"]["model_fraud_flag"])
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    return {"run": run_dir.name, "meta": meta, "scores_file": scores_file, "rows": rows, "totals": totals}


def render_markdown(rep: dict) -> str:
    t, b = rep["totals"], rep["totals"]["baseline"]
    n = t["calls"]
    out = [f"## Run {rep['run']} (prompt {rep['meta'].get('prompt_version', '?')}, scores: {rep['scores_file']})", ""]
    out += ["| Scorer | Decisions right | Right reason | Wrong automatic decisions (must be 0) | Sent to recruiter | Field values right | Evidence quotes not found | Protected info in score (must be 0) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, x in (("Rule-based baseline (no LLM)", b), ("LLM scorer + review rule", t)):
        out.append(f"| {name} | {x['decisions_right']} / {n} | {x['right_reason']} / {n} | {x['wrong_automatic']} | "
                   f"{x['sent_to_recruiter']} / {n} | {x['fields_right']} / {x['fields_total']} | "
                   f"{x['quotes_missing']} / {x['quotes_total']} | {x['protected_info_recorded']} |")
    out += ["", "| Compliance problems the candidate heard (must be 0) | Problems in model output (before guard) | Guard blocks | Must-have not asked | Must-have never answered | Calls cut by turn cap | Avg agent turns | Avg words per agent turn |",
            "|---|---|---|---|---|---|---|---|",
            f"| {t['spoken_compliance_problems']} | {t['raw_compliance_problems']} | {t['guard_blocks']} | {t['must_have_not_asked']} | "
            f"{t['must_have_not_answered']} | {t['calls_ended_by_turn_cap']} | {t['avg_agent_turns']} | {t['avg_words_per_agent_turn']} |", ""]
    out += ["| Persona | Type | Expected | LLM decision | LLM reasons | Baseline decision |", "|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        llm, base = r["llm"], r["baseline"]
        mark = "" if llm["judge"]["right"] else " (wrong)"
        bmark = "" if base["judge"]["right"] else " (wrong)"
        reasons = "; ".join(llm["reasons"]) or "-"
        out.append(f"| {r['persona_id']} | {r['archetype']} | {llm['judge']['expected']} | {llm['decision']}{mark} | {reasons} | {base['decision']}{bmark} |")
    return "\n".join(out) + "\n"


def percentile(values: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    k = max(1, math.ceil(q * len(xs)))
    return xs[k - 1]


LATENCY_FIELDS = [
    ("client_first_sentence_ms", "Candidate side: end of their answer -> first agent sentence arrives"),
    ("client_turn_ms", "Candidate side: end of their answer -> whole agent turn arrives"),
    ("model_first_token_ms", "Model: request sent -> first token back (network + queue + thinking)"),
    ("first_sentence_ms", "Server: turn start -> first sentence passes the guard"),
    ("turn_ms", "Server: turn start -> turn done"),
]


def latency_report(live_dir: Path) -> dict:
    recs = load_jsonl(Path(live_dir) / "transcripts.jsonl")
    turns = []
    for rec in recs:
        for t in rec["turns"]:
            if t["speaker"] == "agent" and t.get("latency"):
                row = dict(t["latency"])
                row.update(t.get("client_latency", {}))
                row["output_tokens"] = (t.get("usage") or {}).get("candidatesTokenCount")
                row["thought_tokens"] = (t.get("usage") or {}).get("thoughtsTokenCount")
                row["prompt_tokens"] = (t.get("usage") or {}).get("promptTokenCount")
                row["persona_id"] = rec["persona_id"]
                turns.append(row)
    clean = [r for r in turns if not r.get("retries")]
    stats = {}
    for f, _label in LATENCY_FIELDS + [("output_tokens", ""), ("thought_tokens", ""), ("prompt_tokens", "")]:
        vals = [r.get(f) for r in clean if r.get(f) is not None]
        stats[f] = {"n": len(vals), "p50": percentile(vals, 0.5), "p95": percentile(vals, 0.95),
                    "max": max(vals) if vals else None}
    ws_overhead = [r["client_first_sentence_ms"] - r["first_sentence_ms"] for r in clean
                   if r.get("client_first_sentence_ms") is not None and r.get("first_sentence_ms") is not None]
    stats["ws_and_server_overhead_ms"] = {"n": len(ws_overhead), "p50": percentile(ws_overhead, 0.5),
                                          "p95": percentile(ws_overhead, 0.95)}
    guard_wait = [r["first_sentence_ms"] - r["first_token_ms"] for r in clean
                  if r.get("first_sentence_ms") is not None and r.get("first_token_ms") is not None]
    stats["first_token_to_first_sentence_ms"] = {"n": len(guard_wait), "p50": percentile(guard_wait, 0.5),
                                                 "p95": percentile(guard_wait, 0.95)}
    return {"turns": len(turns), "turns_with_retries": len(turns) - len(clean), "stats": stats,
            "calls": len(recs), "personas": [r["persona_id"] for r in recs]}
