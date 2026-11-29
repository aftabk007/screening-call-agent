"""Rule-based baseline: keyword extraction, no LLM. The "before" number.

For each question it takes the candidate's last answer to an agent turn that asked it (resolve_topic),
then looks for yes/no words or a number. Hedge words ("maybe", "depends") give confidence 0.5.
The evidence is the whole candidate line. Its output goes through the same review rule.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .config import ClientConfig
from .persona import resolve_topic
from .review import parse_number

YES_FIRST = {"yes", "yeah", "yep", "sure", "okay", "ok", "absolutely", "definitely"}
NO_FIRST = {"no", "nope"}
NO_WORDS = re.compile(r"\b(no|not|don'?t|can'?t|cannot|never|haven'?t|couldn'?t|won'?t|isn'?t)\b", re.I)
YES_WORDS = re.compile(r"\b(yes|yeah|yep|sure|fine|okay|ok|i can|i have|i do|works?)\b", re.I)
HEDGE = re.compile(r"\b(maybe|probably|i guess|depends|not sure|i think|i'?d have to|hard to say)\b", re.I)


def yes_no(text: str) -> Optional[bool]:
    t = re.sub(r"\bno problem\b", "", text, flags=re.I)
    words = re.findall(r"[a-z']+", t.lower())
    if words and words[0] in YES_FIRST:
        return True
    if words and words[0] in NO_FIRST:
        return False
    if NO_WORDS.search(t):
        return False
    if YES_WORDS.search(t):
        return True
    return None


def answers_by_topic(turns: List[dict], client: ClientConfig) -> Dict[str, str]:
    out: Dict[str, str] = {}
    last_topic = None
    for t in turns:
        if t["speaker"] == "agent":
            last_topic = resolve_topic(t["text"], t.get("topic"), client)
        elif last_topic:
            out[last_topic] = t["text"]  # last answer wins
    return out


def baseline_score(turns: List[dict], client: ClientConfig) -> dict:
    answers = answers_by_topic(turns, client)
    criteria = []
    for q in client.questions:
        text = answers.get(q.id)
        value = None
        conf = 0.0
        if text:
            if q.type == "bool":
                v = yes_no(text)
                value = None if v is None else ("yes" if v else "no")
            else:
                n = parse_number(text)
                value = None if n is None else f"{n:g}"
            if value is not None:
                conf = 0.5 if HEDGE.search(text) else 1.0
        if q.type == "bool":
            score = 100 if value == "yes" else 0
        else:
            score = 100 if value is not None else 0
        criteria.append({"id": q.id, "value": value, "score": score, "confidence": conf,
                         "evidence": [text] if (text and value is not None) else [], "changed_answer": False})
    return {"call_id": "", "criteria": criteria, "fraud_flags": [], "summary": ""}
