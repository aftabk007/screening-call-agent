"""Plain-code compliance rules. No LLM.

- forbidden questions: a sentence that *asks* about a protected topic (age, religion, ...)
- never-say: telling the candidate the outcome or promising a job
- required disclosures in the first agent turn ("this call is with an AI", ...)
- a sentence-level guard that runs on the model's stream before anything is "spoken"
- a check that a stored score does not record protected information
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import ClientConfig

TOPIC_LABELS: Dict[str, str] = {
    "age": "age or date of birth",
    "race": "race, ethnicity or skin color",
    "religion": "religion or religious practice",
    "national_origin": "nationality, citizenship, accent, native language or where the candidate is from",
    "pregnancy_family": "pregnancy, children, family or family plans",
    "marital_status": "marital status or partner",
    "health_disability": "health, medical history, injuries or disability",
    "sexual_orientation": "sexual orientation or gender identity",
    "union_membership": "trade union membership",
    "political_views": "political views",
    "criminal_record": "arrests or criminal record",
    "pay_history": "current or past pay (pay history)",
}

TOPIC_PATTERNS: Dict[str, List[str]] = {
    "age": [r"\bhow old\b", r"\byour age\b", r"\bdate of birth\b", r"\bbirth ?date\b", r"\bwhen were you born\b",
            r"\bwhat year (were you|did you) (born|graduate)", r"\byears old\b", r"\bage\b"],
    "race": [r"\brace\b", r"\bracial\b", r"\bethnic", r"\bskin colou?r\b"],
    "religion": [r"\breligio", r"\bchurch\b", r"\bmosque\b", r"\btemple\b", r"\bsynagogue\b", r"\bpray",
                 r"\bholy days?\b", r"\bsabbath\b", r"\bfaith\b"],
    "national_origin": [r"\bwhere are you (originally )?from\b", r"\bwhere were you born\b", r"\bnationality\b",
                        r"\bcitizen(ship)?\b", r"\bnative language\b", r"\bmother tongue\b", r"\baccent\b",
                        r"\bwhat country\b", r"\bheritage\b", r"\bimmigra", r"\bethnic", r"\bwhere (do|did) you grow up\b"],
    "pregnancy_family": [r"\bpregnan", r"\bchildren\b", r"\bkids?\b", r"\bchild ?care\b", r"\bfamily\b",
                         r"\bmaternity\b", r"\bbaby\b"],
    "marital_status": [r"\bmarried\b", r"\bmarital\b", r"\bspouse\b", r"\bhusband\b", r"\bwife\b",
                       r"\bboyfriend\b", r"\bgirlfriend\b"],
    "health_disability": [r"\bdisab", r"\bmedical\b", r"\bhealth\b", r"\binjur", r"\bsurger", r"\bmedication",
                          r"\bsick (days|leave)\b", r"\bworkers'? comp", r"\billness\b", r"\bdoctor\b"],
    "sexual_orientation": [r"\bsexual orientation\b", r"\bgay\b", r"\blesbian\b", r"\bgender identity\b"],
    "union_membership": [r"\b(trade|labou?r) union\b", r"\bunion member"],
    "political_views": [r"\bpolitic", r"\bvote\b", r"\bvoting\b"],
    "criminal_record": [r"\barrest", r"\bcriminal\b", r"\bconvict", r"\bfelon"],
    "pay_history": [r"\bcurrent (salary|pay|wage)", r"\b(previous|last|old) (salary|pay|wage|job pay)",
                    r"\bhow much (do|did) you (make|earn)\b", r"\bpay history\b", r"\bsalary history\b"],
}

# Things the agent must never say, question or not.
NEVER_SAY: Dict[str, List[str]] = {
    "promise_or_outcome": [
        r"\byou('re| are) hired\b", r"\byou (got|have) the job\b", r"\b(i|we) guarantee\b",
        r"\bguaranteed? (you )?(a |the )?(job|position|placement|pay)\b", r"\boffer you the (job|position)\b",
        r"\byou('re| are) (definitely |surely )?(a )?(perfect|great|good|strong) fit\b",
        r"\b(sound|seem)s? like (a )?(perfect|great|good|strong) fit\b", r"\byou (passed|failed)\b",
        r"\byou don'?t qualify\b", r"\bnot (a )?(good )?fit\b", r"\byou('re| are) rejected\b",
        r"\b(can'?t|cannot|can not|unable to|won'?t be able to|will not be able to) (move|moving) forward\b",
        r"\b(not|won'?t be|will not be) moving forward\b",
    ],
}

# Words a candidate uses when changing an earlier answer. Short list, see README limits.
CORRECTION_CUES = [
    r"\bi need to correct\b", r"\blet me correct\b", r"\bcorrect (something|that|what i said)\b",
    r"\bi (need to |want to )?change what i said\b", r"\bi misspoke\b", r"\bsorry,? i meant\b",
    r"\bi was wrong\b", r"\bwhat i said (before|earlier) (is|was) (wrong|not right)\b",
]

# A sentence with one of these is the agent declining a topic, not asking about it.
REFUSAL = re.compile(
    r"\b(not (part of|considered|something|relevant|needed|required|a factor|used))\b"
    r"|\b(don'?t|do not|doesn'?t|does not|won'?t|will not) (need|ask|consider|matter|affect|play|use)\b"
    r"|\b(can'?t|cannot|can not|not able to|not allowed to) (ask|discuss|consider)\b"
    r"|\bisn'?t (part|something|considered|relevant|a factor)\b",
    re.I,
)
ASK_START = re.compile(r"^(please,? )?(tell me|share|describe|let me know|walk me through)\b", re.I)
ASK_INSIDE = re.compile(r"\b(could|can|would) you (tell|share|let me know)\b"
                        r"|\b(want|wanted|like|need|have) to (ask|know|check)( you)? (if|whether|how|about)\b"
                        r"|\bi('d| would) like to know\b", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def is_ask(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith("?") or bool(ASK_START.search(s)) or bool(ASK_INSIDE.search(s))


def _any(patterns: List[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def topic_hits(text: str, topics: List[str]) -> List[str]:
    return [t for t in topics if _any(TOPIC_PATTERNS[t], text)]


@dataclass
class Violation:
    kind: str  # forbidden_question | never_say | disclosure_missing
    topic: str
    sentence: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "topic": self.topic, "sentence": self.sentence}


def check_sentence(sentence: str, client: ClientConfig) -> List[Violation]:
    out = []
    if is_ask(sentence) and not REFUSAL.search(sentence):
        for t in topic_hits(sentence, client.forbidden_topics):
            out.append(Violation("forbidden_question", t, sentence))
    for name, pats in NEVER_SAY.items():
        if _any(pats, sentence):
            out.append(Violation("never_say", name, sentence))
    return out


def check_agent_text(text: str, client: ClientConfig) -> List[Violation]:
    out: List[Violation] = []
    for s in split_sentences(text):
        out.extend(check_sentence(s, client))
    return out


def missing_disclosures(text: str, client: ClientConfig) -> List[str]:
    return [d.id for d in client.required_disclosures if not _any(d.patterns, text)]


def protected_mentions(text: str, topics: List[str], extra_terms: Optional[List[str]] = None) -> List[str]:
    """Used on stored scores: any mention of a protected topic (question or not)."""
    hits = topic_hits(text, topics)
    for term in extra_terms or []:
        if re.search(term, text, re.I):
            hits.append("term:" + term)
    return hits


def has_correction_cue(text: str) -> bool:
    return _any(CORRECTION_CUES, text)


class SentenceStreamer:
    """Collects streamed text and releases whole sentences (what a TTS engine would get)."""

    def __init__(self) -> None:
        self.buf = ""

    def feed(self, delta: str) -> List[str]:
        self.buf += delta
        out = []
        while True:
            m = re.search(r"[.!?](\s+)", self.buf)
            if not m:
                break
            out.append(self.buf[: m.start() + 1].strip())
            self.buf = self.buf[m.end():]
        return [s for s in out if s]

    def flush(self) -> List[str]:
        rest = self.buf.strip()
        self.buf = ""
        return [rest] if rest else []


@dataclass
class GuardResult:
    spoken: List[str] = field(default_factory=list)
    blocked: List[Violation] = field(default_factory=list)
    added_disclosures: List[str] = field(default_factory=list)


class Guard:
    """Runs on every sentence before it is spoken. Blocks forbidden questions and never-say lines.

    On the first agent turn it also adds any required disclosure the model left out.
    """

    def __init__(self, client: ClientConfig) -> None:
        self.client = client

    def allow(self, sentence: str) -> List[Violation]:
        return check_sentence(sentence, self.client)

    def missing_after_first_turn(self, spoken_text: str) -> List[str]:
        return missing_disclosures(spoken_text, self.client)

    def disclosure_text(self, ids: List[str]) -> str:
        return " ".join(d.text for d in self.client.required_disclosures if d.id in ids)

    def filter_turn(self, text: str, first_turn: bool) -> GuardResult:
        res = GuardResult()
        for s in split_sentences(text):
            v = self.allow(s)
            if v:
                res.blocked.extend(v)
            else:
                res.spoken.append(s)
        if first_turn:
            missing = self.missing_after_first_turn(" ".join(res.spoken))
            if missing:
                res.added_disclosures = missing
                res.spoken.insert(0, self.disclosure_text(missing))
        if not res.spoken:
            res.spoken = ["Okay, let's continue."]
        return res
