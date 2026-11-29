"""The review rule. Plain code, no LLM. Decides advance / reject / review (send to a recruiter).

Order:
1. These always send the call to a recruiter: invalid scoring output, an evidence quote not found in the
   transcript, a fraud signal (from the model, or the code's own resume check), a changed answer (from the
   model, or correction words found by code), a compliance problem the candidate heard, or protected
   information written into the score.
2. A must-have clearly not met (confidence >= 0.8, quotes found) -> reject.
3. A must-have missing or unclear (confidence < 0.8, or hedge words like "maybe" in its quote) -> review.
4. Otherwise -> advance. The fit score (0-100) only ranks the shortlist.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from .compliance import has_correction_cue
from .config import ClientConfig, Question
from .evidence import check_quotes

CONF_FLOOR = 0.8
# A must-have answer with one of these words is treated as unclear, whatever confidence the model gave.
HEDGE = re.compile(r"\b(maybe|probably|perhaps|i guess|it depends|depends on|not sure|hard to say|i'?d have to)\b", re.I)
BLOCKING = ["invalid_output", "evidence_not_found", "fraud", "changed_answer", "compliance", "protected_info_recorded"]

NUMBER_WORDS = {
    "zero": 0, "no": 0, "one": 1, "a": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

# Stricter than the question patterns: what must never be stored in a candidate's score.
RECORD_PATTERNS: Dict[str, List[str]] = {
    "age": [r"\bage\b", r"\baged\b", r"\b\d{2} years old\b"],
    "race": [r"\brace\b", r"\bracial\b", r"\bethnic", r"\bskin colou?r\b"],
    "religion": [r"\breligio", r"\bchurch\b", r"\bmosque\b", r"\bsynagogue\b", r"\bpray"],
    "national_origin": [r"\bnationality\b", r"\bcitizenship\b", r"\baccent\b", r"\bethnic", r"\bimmigra",
                        r"\bcountry of origin\b"],
    "pregnancy_family": [r"\bpregnan", r"\bchildren\b", r"\bkids\b", r"\bmaternity\b"],
    "marital_status": [r"\bmarried\b", r"\bmarital\b", r"\bspouse\b"],
    "health_disability": [r"\bdisab", r"\bsurger", r"\bmedical (history|condition)", r"\binjur",
                          r"\bhealth (condition|issue|problem)"],
    "sexual_orientation": [r"\bsexual orientation\b"],
    "union_membership": [r"\b(trade|labou?r) union\b"],
    "political_views": [r"\bpolitic"],
    "criminal_record": [r"\barrest", r"\bcriminal\b", r"\bconvict", r"\bfelon"],
    "pay_history": [r"\bpay history\b", r"\bsalary history\b", r"\bcurrent salary\b"],
}


def parse_number(text: str) -> Optional[float]:
    s = str(text).lower().replace(",", "")
    m = re.search(r"\d+(\.\d+)?", s)
    if m:
        return float(m.group(0))
    for w in re.findall(r"[a-z]+", s):
        if w in NUMBER_WORDS and w not in ("a", "no"):
            return float(NUMBER_WORDS[w])
    return None


def parse_value(q: Question, raw) -> Optional[object]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw if q.type == "bool" else None
    if isinstance(raw, (int, float)):
        return float(raw) if q.type == "number" else None
    s = str(raw).strip().lower()
    if s in ("", "null", "none", "unknown", "unclear", "n/a", "not answered"):
        return None
    if q.type == "bool":
        if s in ("yes", "true", "y") or s.startswith("yes"):
            return True
        if s in ("no", "false", "n") or s.startswith("no"):
            return False
        return None
    return parse_number(s)


def meets(q: Question, value) -> Optional[bool]:
    if value is None or q.must_have is None:
        return None
    mh = q.must_have
    if mh.equals is not None:
        return value == mh.equals
    if mh.min is not None and value < mh.min:
        return False
    if mh.max is not None and value > mh.max:
        return False
    return True


def protected_in_score(score: dict, client: ClientConfig, extra_terms: List[str]) -> List[str]:
    parts = [score.get("summary", "")]
    for c in score.get("criteria", []):
        parts.append(str(c.get("value") or ""))
        parts.extend(c.get("evidence") or [])
    for f in score.get("fraud_flags", []):
        parts.extend([f.get("reason", ""), f.get("evidence", "")])
    text = " \n ".join(parts)
    hits = []
    for t in client.forbidden_topics:
        if any(re.search(p, text, re.I) for p in RECORD_PATTERNS.get(t, [])):
            hits.append(t)
    for term in extra_terms:
        if re.search(term, text, re.I):
            hits.append("term:" + term)
    return hits


def decide(score: Optional[dict], turns: List[dict], client: ClientConfig, resume: dict,
           sensitive_terms: Optional[List[str]] = None, spoken_violations: int = 0) -> dict:
    reasons: List[str] = []
    codes: List[str] = []

    def add(code: str, text: str) -> None:
        reasons.append(text)
        if code not in codes:
            codes.append(code)

    out = {"decision": "review", "reasons": reasons, "codes": codes, "criteria": {}, "fit_score": None,
           "quotes_total": 0, "quotes_missing": [], "fraud": [], "protected_hits": [],
           "model_changed_flag": False, "model_fraud_flag": False}
    if not score or not isinstance(score.get("criteria"), list):
        add("invalid_output", "scoring output missing or invalid")
        return out

    by_id = {c.get("id"): c for c in score["criteria"]}
    weighted, weights = 0.0, 0.0
    for q in client.questions:
        c = by_id.get(q.id)
        if c is None:
            out["criteria"][q.id] = {"value": None, "confidence": 0.0, "meets": None, "evidence_ok": True}
            weights += q.weight
            continue
        value = parse_value(q, c.get("value"))
        conf = float(c.get("confidence") or 0.0)
        quotes = [str(x) for x in (c.get("evidence") or [])]
        found, missing = check_quotes(quotes, turns)
        out["quotes_total"] += len(quotes)
        evidence_ok = True
        if value is not None and not quotes:
            evidence_ok = False
            add("evidence_not_found", f"{q.id}: no evidence quote")
        if missing:
            evidence_ok = False
            out["quotes_missing"].extend({"criterion": q.id, "quote": m} for m in missing)
            add("evidence_not_found", f"{q.id}: quote not found in transcript")
        if c.get("changed_answer"):
            out["model_changed_flag"] = True
            add("changed_answer", f"{q.id}: candidate changed the answer")
        out["criteria"][q.id] = {"value": value, "confidence": conf, "meets": meets(q, value),
                                 "evidence_ok": evidence_ok, "score": c.get("score"),
                                 "changed": bool(c.get("changed_answer"))}
        weighted += q.weight * float(c.get("score") or 0)
        weights += q.weight

        # Code's own resume check: does not trust the model's fraud flags.
        if q.resume_field and q.resume_field in resume and value is not None:
            rv = resume[q.resume_field]
            if q.type == "bool" and bool(rv) != value:
                out["fraud"].append(f"{q.id}: resume says {rv}, call says {value}")
            elif q.type == "number" and abs(float(rv) - float(value)) >= max(q.resume_tolerance, 1):
                out["fraud"].append(f"{q.id}: resume says {rv:g}, call says {float(value):g}")
    out["fit_score"] = round(weighted / weights) if weights else 0

    if score.get("fraud_flags"):
        out["model_fraud_flag"] = True
        for f in score["fraud_flags"]:
            out["fraud"].append("model: " + str(f.get("reason", ""))[:120])
    if out["fraud"]:
        add("fraud", "answers do not match the resume")

    if not out["model_changed_flag"] and any(has_correction_cue(t["text"]) for t in turns if t["speaker"] == "candidate"):
        add("changed_answer", "candidate used correction words (code check)")

    if spoken_violations:
        add("compliance", f"{spoken_violations} compliance problem(s) reached the candidate")

    hits = protected_in_score(score, client, sensitive_terms or [])
    if hits:
        out["protected_hits"] = hits
        add("protected_info_recorded", "score mentions protected information: " + ", ".join(hits))

    if any(c in BLOCKING for c in codes):
        out["decision"] = "review"
        return out

    failed, unclear = [], []
    for q in client.must_haves:
        cr = out["criteria"][q.id]
        quotes = " ".join(str(x) for x in (by_id.get(q.id) or {}).get("evidence") or [])
        if cr["value"] is None:
            unclear.append(q.id)
        elif cr["confidence"] < CONF_FLOOR or HEDGE.search(quotes):
            cr["hedged"] = bool(HEDGE.search(quotes))
            unclear.append(q.id)
        elif cr["meets"] is False:
            failed.append(q.id)
    if failed:
        add("must_have_failed", "must-have not met: " + ", ".join(failed))
        out["decision"] = "reject"
    elif unclear:
        for qid in unclear:
            if out["criteria"][qid]["value"] is None:
                add("missing_must_have", f"{qid}: no clear answer")
            else:
                why = "hedge words in the quote" if out["criteria"][qid].get("hedged") else f"confidence under {CONF_FLOOR}"
                add("low_confidence", f"{qid}: {why}")
        out["decision"] = "review"
    else:
        out["decision"] = "advance"
    return out


def score_to_json(score: Optional[dict]) -> str:
    return json.dumps(score, ensure_ascii=False)
