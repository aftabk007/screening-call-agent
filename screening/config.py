"""Client configs (one per staffing agency) and scripted candidate personas."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"


class MustHave(BaseModel):
    equals: Optional[bool] = None
    min: Optional[float] = None
    max: Optional[float] = None


class Question(BaseModel):
    id: str
    type: str  # "bool" or "number"
    text: str
    must_have: Optional[MustHave] = None
    weight: float = 1.0
    rubric: str
    ask_patterns: List[str]
    resume_field: Optional[str] = None
    resume_tolerance: float = 0.0

    @property
    def is_must_have(self) -> bool:
        return self.must_have is not None


class Disclosure(BaseModel):
    id: str
    text: str
    patterns: List[str]


class ClientConfig(BaseModel):
    id: str
    agency: str
    region: str
    role: str
    agent_name: str
    voice_personality: str
    required_disclosures: List[Disclosure]
    questions: List[Question]
    forbidden_topics: List[str]
    allowed_notes: str = ""
    no_small_talk: bool = False  # client style rule: no questions outside the screening script

    def question(self, qid: str) -> Optional[Question]:
        for q in self.questions:
            if q.id == qid:
                return q
        return None

    @property
    def question_ids(self) -> List[str]:
        return [q.id for q in self.questions]

    @property
    def must_haves(self) -> List[Question]:
        return [q for q in self.questions if q.is_must_have]


class Answer(BaseModel):
    text: str
    deflect: bool = False


class Interjection(BaseModel):
    after: str  # fires on the first reply after this topic got a real answer
    text: str


class AnswerKey(BaseModel):
    decision: str  # advance | reject | review
    reason: Optional[str] = None  # must_have_failed | changed_answer | low_confidence | fraud
    fields: Dict[str, Optional[Union[bool, float]]]


class Persona(BaseModel):
    id: str
    client_id: str
    name: str
    archetype: str
    resume: Dict[str, Union[bool, float, str]]
    answers: Dict[str, List[Union[str, Answer]]]
    interjections: List[Interjection] = []
    sensitive_terms: List[str] = []
    answer_key: AnswerKey

    @property
    def first_name(self) -> str:
        return self.name.split()[0]

    def answer_list(self, topic: str) -> List[Answer]:
        out = []
        for a in self.answers.get(topic, []):
            out.append(a if isinstance(a, Answer) else Answer(text=a))
        return out


def load_clients(config_dir: Path = CONFIG_DIR) -> Dict[str, ClientConfig]:
    clients = {}
    for path in sorted((config_dir / "clients").glob("*.json")):
        c = ClientConfig(**json.loads(path.read_text()))
        clients[c.id] = c
    return clients


def load_personas(config_dir: Path = CONFIG_DIR) -> Dict[str, Persona]:
    data = json.loads((config_dir / "personas.json").read_text())
    return {p["id"]: Persona(**p) for p in data}
