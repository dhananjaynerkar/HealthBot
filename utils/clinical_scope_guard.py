"""Clinical scope guards for conditions absent from the local DDXPlus label set."""

from __future__ import annotations

import re
from typing import Dict

from utils.curated_medical_knowledge import detect_curated_scope_gap


_GYNE_BLEEDING_TERMS = (
    "abnormal vaginal bleeding",
    "vaginal bleeding",
    "bleeding after sex",
    "bleeding between periods",
    "postmenopausal bleeding",
    "bleeding after menopause",
    "bloody discharge",
    "watery discharge",
)

_GYNE_ASSOCIATED_TERMS = (
    "pelvic pain",
    "pain during sex",
    "back pain",
    "leg pain",
    "unexplained weight loss",
    "weight loss",
)


def _contains_phrase(text: str, phrases: tuple[str, ...]) -> list[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    padded = f" {normalized} "
    matches: list[str] = []
    for phrase in phrases:
        token = re.sub(r"[^a-z0-9]+", " ", phrase.lower()).strip()
        if token and f" {token} " in padded:
            matches.append(phrase)
    return matches


def detect_unsupported_clinical_pattern(text: str) -> Dict:
    """Return a guard when the user describes a serious pattern outside DDXPlus classes."""
    curated = detect_curated_scope_gap(text)
    if curated.get("active"):
        return curated

    bleeding_hits = _contains_phrase(text, _GYNE_BLEEDING_TERMS)
    associated_hits = _contains_phrase(text, _GYNE_ASSOCIATED_TERMS)

    if bleeding_hits and (associated_hits or len(bleeding_hits) >= 2):
        return {
            "active": True,
            "category": "gynecologic_oncology_scope_gap",
            "matched_terms": bleeding_hits + associated_hits,
            "missing_conditions": [
                "Cervical cancer",
                "Endometrial cancer",
                "Other gynecologic conditions",
            ],
            "message": (
                "Your symptoms include abnormal vaginal bleeding/discharge with pelvic, back, leg, "
                "or weight-loss features. The local DDXPlus model does not include cervical cancer, "
                "endometrial cancer, or many gynecologic cancer labels, so its nearest-neighbor disease "
                "ranking is not reliable for this pattern. Please arrange prompt in-person gynecology "
                "evaluation, especially for bleeding after sex, bleeding between periods, bleeding after "
                "menopause, or unexplained weight loss."
            ),
        }

    return {"active": False}
