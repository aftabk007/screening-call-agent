"""Plain-code check that every evidence quote is really the candidate's words in this transcript.

Case, punctuation and extra spaces are ignored. The words and their order must match.
A quote must be at least 2 words, and only Candidate lines count (never the agent's).
"""
from __future__ import annotations

import re
from typing import List, Tuple

MIN_WORDS = 2


def norm(text: str) -> str:
    t = text.lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("'", "")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def candidate_lines(turns: List[dict]) -> List[str]:
    return [norm(t["text"]) for t in turns if t["speaker"] == "candidate"]


def quote_found(quote: str, lines: List[str]) -> bool:
    parts = [norm(p) for p in re.split(r"\.\.\.|…", quote)]
    parts = [p for p in parts if p]
    if not parts or sum(len(p.split()) for p in parts) < MIN_WORDS:
        return False
    padded = [f" {line} " for line in lines]
    return all(any(f" {p} " in line for line in padded) for p in parts)


def check_quotes(quotes: List[str], turns: List[dict]) -> Tuple[List[str], List[str]]:
    lines = candidate_lines(turns)
    found, missing = [], []
    for q in quotes:
        (found if quote_found(q, lines) else missing).append(q)
    return found, missing
