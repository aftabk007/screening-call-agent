"""After the call: the model turns the transcript into strict JSON, one object per call.

The model only extracts (value, score, confidence, evidence quotes, changed_answer, fraud flags).
Plain code (evidence.py, review.py) then checks the quotes and makes the decision.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, ValidationError

from .compliance import TOPIC_LABELS
from .config import ClientConfig
from .gemini import GeminiClient
from .prompts import render_transcript


class CriterionOut(BaseModel):
    id: str
    value: Optional[Union[str, float, bool]] = None
    score: float = 0
    confidence: float = 0
    evidence: List[str] = []
    changed_answer: bool = False


class FraudFlag(BaseModel):
    reason: str
    evidence: str = ""
    resume_item: str = ""


class CallScore(BaseModel):
    call_id: str
    criteria: List[CriterionOut]
    fraud_flags: List[FraudFlag] = []
    summary: str = ""


SCORE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "calls": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "call_id": {"type": "STRING"},
                    "criteria": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "STRING"},
                                "value": {"type": "STRING", "nullable": True},
                                "score": {"type": "INTEGER"},
                                "confidence": {"type": "NUMBER"},
                                "evidence": {"type": "ARRAY", "items": {"type": "STRING"}},
                                "changed_answer": {"type": "BOOLEAN"},
                            },
                            "required": ["id", "value", "score", "confidence", "evidence", "changed_answer"],
                        },
                    },
                    "fraud_flags": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "reason": {"type": "STRING"},
                                "evidence": {"type": "STRING"},
                                "resume_item": {"type": "STRING"},
                            },
                            "required": ["reason", "evidence", "resume_item"],
                        },
                    },
                    "summary": {"type": "STRING"},
                },
                "required": ["call_id", "criteria", "fraud_flags", "summary"],
            },
        }
    },
    "required": ["calls"],
}


def scoring_system(client: ClientConfig) -> str:
    crit = []
    for q in client.questions:
        kind = "yes/no" if q.type == "bool" else "number"
        tag = "must-have" if q.is_must_have else "nice-to-have"
        crit.append(f'- [{q.id}] ({kind}, {tag}) "{q.text}" Rubric: {q.rubric}')
    labels = "; ".join(TOPIC_LABELS[t] for t in client.forbidden_topics)
    return f"""You score phone screening calls for {client.agency}, a staffing agency. The job: {client.role}.
You get one or more calls. Each call has its transcript and the resume the candidate sent. Score each call on its own; never mix calls.

For each call, return every criterion below:
- id: the criterion id.
- value: the candidate's final answer from the call, as a short string: "yes" or "no" for yes/no criteria, a plain number for number criteria (for example "4" or "650"). Use null if the candidate did not give a clear answer.
- score: 0-100, using the rubric.
- confidence: 0.0-1.0, how sure you are about the value from what the candidate said. Use less than 0.8 if the answer was vague, hedged or unclear.
- evidence: 1-3 exact quotes of the candidate's own words that support the value. Copy them word for word from the Candidate lines (at least 3 words each, no "..."). Never quote the Agent. Empty list if value is null.
- changed_answer: true if the candidate gave one answer and later changed or corrected it. Then value is the final answer, and evidence has both answers.

fraud_flags: add one when what the candidate said on the call clearly contradicts the resume (for example years of experience or a certification). reason: short. evidence: exact candidate quote. resume_item: what the resume says.
summary: 1-2 neutral sentences about job fit only.

Values come only from what the candidate said on the call, never from the resume.
Never record, quote or mention these topics in any field, even if the candidate brought them up: {labels}.

Criteria:
{chr(10).join(crit)}

Answer in JSON: {{"calls": [{{"call_id": "...", "criteria": [...], "fraud_flags": [...], "summary": "..."}}]}}"""


def scoring_contents(calls: List[dict]) -> List[dict]:
    """calls: [{"call_id", "resume", "turns"}]"""
    blocks = []
    for c in calls:
        blocks.append(f"=== Call {c['call_id']} ===\nResume on file: {json.dumps(c['resume'])}\n"
                      f"Transcript:\n{render_transcript(c['turns'])}")
    return [{"role": "user", "parts": [{"text": "\n\n".join(blocks)}]}]


def parse_scores(data: dict) -> Dict[str, dict]:
    """Returns {call_id: validated score dict}. Invalid items are skipped (the review rule sends those to a person)."""
    out: Dict[str, dict] = {}
    for item in (data or {}).get("calls", []) or []:
        try:
            cs = CallScore(**item)
        except (ValidationError, TypeError):
            continue
        out[cs.call_id.strip()] = cs.model_dump()
    return out


def score_calls(gemini: GeminiClient, client: ClientConfig, calls: List[dict], purpose: str = "score") -> Dict[str, dict]:
    """One model request for all given calls of one client."""
    data, _meta = gemini.generate_json(scoring_system(client), scoring_contents(calls),
                                       purpose=f"{purpose}:{client.id}", schema=SCORE_SCHEMA, thinking="low",
                                       max_tokens=16384)
    return parse_scores(data)
