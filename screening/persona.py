"""Scripted candidate. Same agent question -> same answer, so runs are repeatable and cost nothing.

The candidate answers the question it hears in the agent's words (see resolve_topic). The n-th time
a topic is asked, it gives the n-th scripted answer (the last one repeats).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Optional, Set

from .compliance import split_sentences
from .config import ClientConfig, Persona

OPENING_TOPICS = {"opening", "greeting", "small_talk", "intro", "rapport", "introduction"}


def resolve_topic(agent_text: str, tag: Optional[str], client: ClientConfig) -> Optional[str]:
    """Which screening question does this agent turn ask? Decided from the words the candidate hears.

    Looks at the last question sentence (then the sentence before it) for a question's keywords.
    The agent's own TOPIC tag is only used to break a tie, or when no keywords match.
    """
    sentences = split_sentences(agent_text)
    q_idx = [i for i, s in enumerate(sentences) if s.endswith("?")]
    if q_idx:
        last = q_idx[-1]
        for window in (sentences[last], sentences[last - 1] if last > 0 else ""):
            matches = [q.id for q in client.questions if window and any(re.search(p, window, re.I) for p in q.ask_patterns)]
            if matches:
                return tag if tag in matches else matches[0]
    if tag in client.question_ids:
        return tag
    if tag and tag.lower() in OPENING_TOPICS | {"closing"}:
        return tag.lower()
    return None


class CandidateSim:
    def __init__(self, persona: Persona, client: ClientConfig) -> None:
        self.persona = persona
        self.client = client
        self.asked: Counter = Counter()
        self.answered: Set[str] = set()  # topics with a real (non-deflect) answer
        self.fired: Set[int] = set()

    def reply(self, agent_text: str, topic: Optional[str], end_call: bool = False) -> Dict:
        resolved = resolve_topic(agent_text, topic, self.client)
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
