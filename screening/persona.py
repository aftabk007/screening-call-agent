"""Scripted candidate. Same agent question -> same answer, so runs are repeatable and cost nothing.

The candidate answers the question the agent tagged (TOPIC line). If the tag is not a known
question id, it looks at the agent's last question sentence. The n-th time a topic is asked,
it gives the n-th scripted answer (the last one repeats).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Optional, Set

from .compliance import split_sentences
from .config import ClientConfig, Persona

OPENING_TOPICS = {"opening", "greeting", "small_talk", "intro", "rapport", "introduction"}


class CandidateSim:
    def __init__(self, persona: Persona, client: ClientConfig) -> None:
        self.persona = persona
        self.client = client
        self.asked: Counter = Counter()
        self.answered: Set[str] = set()  # topics with a real (non-deflect) answer
        self.fired: Set[int] = set()
        self.opening_done = False

    def _resolve(self, agent_text: str, topic: Optional[str]) -> Optional[str]:
        if topic in self.client.question_ids:
            return topic
        if topic and topic.lower() in OPENING_TOPICS | {"closing"}:
            return topic.lower()
        questions = [s for s in split_sentences(agent_text) if s.endswith("?")]
        if questions:
            last = questions[-1]
            for q in self.client.questions:
                if any(re.search(p, last, re.I) for p in q.ask_patterns):
                    return q.id
        return None

    def reply(self, agent_text: str, topic: Optional[str], end_call: bool = False) -> Dict:
        resolved = self._resolve(agent_text, topic)
        answered_before = set(self.answered)
        deflect = False
        if end_call or resolved == "closing":
            text = "Okay, thank you. Bye."
        elif resolved in self.client.question_ids:
            answers = self.persona.answer_list(resolved)
            if not answers:
                text = "Sorry, I'm not sure."
            else:
                n = self.asked[resolved]
                ans = answers[min(n, len(answers) - 1)]
                text, deflect = ans.text, ans.deflect
                if not deflect:
                    self.answered.add(resolved)
            self.asked[resolved] += 1
        elif resolved in OPENING_TOPICS:
            text = f"Yes, this is {self.persona.first_name}. I'm good, thanks."
        else:
            text = "Okay."

        if not (end_call or resolved == "closing"):
            for i, ij in enumerate(self.persona.interjections):
                if i not in self.fired and ij.after in answered_before:
                    self.fired.add(i)
                    text = ij.text + " " + text
        return {"text": text, "answer_topic": resolved, "deflect": deflect}
