"""
Lightweight NegEx-style negation and uncertainty detection.

This avoids pulling new runtime dependencies into the local demo while covering
the common failure mode: "no chest pain" should not become positive evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


NEGATION_CUES = (
    "no",
    "not",
    "never",
    "without",
    "denies",
    "deny",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "no history of",
    "free of",
)

UNCERTAIN_CUES = (
    "maybe",
    "might",
    "possible",
    "possibly",
    "not sure",
    "unsure",
    "uncertain",
    "i think",
    "i guess",
)

TERMINATORS = ("but", "however", "except", "although", "though", "yet")


@dataclass(frozen=True)
class AssertionStatus:
    status: str
    cue: str = ""

    @property
    def blocked(self) -> bool:
        return self.status in {"negated", "uncertain"}


def _normalize(text: str) -> str:
    lowered = str(text or "").lower()
    lowered = lowered.replace("’", "'")
    lowered = re.sub(r"[^a-z0-9\u0900-\u097f' ]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def assertion_for_phrase(text: str, phrase: str, window: int = 8) -> AssertionStatus:
    normalized_text = _normalize(text)
    normalized_phrase = _normalize(phrase)
    if not normalized_text or not normalized_phrase:
        return AssertionStatus("present")

    match = re.search(r"(?<![a-z0-9])" + re.escape(normalized_phrase) + r"(?![a-z0-9])", normalized_text)
    if not match:
        return AssertionStatus("present")

    before = normalized_text[:match.start()].split()
    scope = before[-window:]
    if any(term in scope for term in TERMINATORS):
        last_term_idx = max(idx for idx, token in enumerate(scope) if token in TERMINATORS)
        scope = scope[last_term_idx + 1:]
    scope_text = " ".join(scope)

    for cue in sorted(NEGATION_CUES, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(cue) + r"(?![a-z0-9])", scope_text):
            return AssertionStatus("negated", cue)

    for cue in sorted(UNCERTAIN_CUES, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(cue) + r"(?![a-z0-9])", scope_text):
            return AssertionStatus("uncertain", cue)

    return AssertionStatus("present")


def is_blocked(text: str, phrase: str) -> bool:
    return assertion_for_phrase(text, phrase).blocked
