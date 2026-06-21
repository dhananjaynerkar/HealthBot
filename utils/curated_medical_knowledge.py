"""Small source-grounded medical knowledge supplement.

This module loads `data/curated_medical_knowledge.json` and exposes only
deterministic helpers. It does not diagnose and it does not add trained disease
classes; it only improves wording/alias handling and flags known dataset gaps.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable


BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_PATH = BASE_DIR / "data" / "curated_medical_knowledge.json"
CONDITIONS_PATH = BASE_DIR / "data" / "release_conditions.json"


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _phrase_hits(text: str, phrases: Iterable[str]) -> list[str]:
    normalized = _normalize(text)
    padded = f" {normalized} "
    hits: list[str] = []
    for phrase in phrases:
        cleaned = _normalize(phrase)
        if cleaned and f" {cleaned} " in padded:
            hits.append(str(phrase))
    return hits


@lru_cache(maxsize=1)
def load_curated_knowledge() -> Dict[str, Any]:
    if not KNOWLEDGE_PATH.exists():
        return {}
    try:
        return json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


@lru_cache(maxsize=1)
def available_condition_names() -> set[str]:
    if not CONDITIONS_PATH.exists():
        return set()
    try:
        data = json.loads(CONDITIONS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return set()

    rows = data.items() if isinstance(data, dict) else enumerate(data)
    names: set[str] = set()
    for key, value in rows:
        if isinstance(value, dict):
            label = (
                value.get("condition_name")
                or value.get("name")
                or value.get("display_name")
                or key
            )
        else:
            label = value
        if str(label).strip():
            names.add(str(label).strip().lower())
    return names


@lru_cache(maxsize=1)
def curated_symptom_alias_map() -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for row in load_curated_knowledge().get("symptom_aliases", []) or []:
        canonical = str(row.get("canonical", "")).strip()
        if not canonical:
            continue
        alias_map[canonical.lower()] = canonical
        for alias in row.get("aliases", []) or []:
            if str(alias).strip():
                alias_map[str(alias).strip().lower()] = canonical
    return alias_map


def curated_symptom_hits(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for alias, canonical in sorted(curated_symptom_alias_map().items(), key=lambda item: len(item[0]), reverse=True):
        if not _phrase_hits(text, [alias]):
            continue
        key = (alias, canonical)
        if key in seen:
            continue
        seen.add(key)
        hits.append(
            {
                "source": alias,
                "canonical": canonical,
                "match_type": "curated_source_alias",
                "score": 1.0,
            }
        )
    return hits


def curated_query_expansion_terms(text: str) -> list[str]:
    terms: list[str] = []
    for hit in curated_symptom_hits(text):
        canonical = str(hit.get("canonical", "")).strip()
        if canonical and canonical not in terms:
            terms.append(canonical)
    return terms


def curated_red_flag_patterns() -> list[tuple[str, str, str]]:
    rows = []
    for item in load_curated_knowledge().get("red_flag_patterns", []) or []:
        phrase = str(item.get("phrase", "")).strip()
        label = str(item.get("label", phrase)).strip()
        urgency = str(item.get("urgency", "urgent")).strip().lower()
        if phrase and label and urgency in {"urgent", "emergency"}:
            rows.append((phrase, label, urgency))
    return rows


def detect_curated_scope_gap(text: str) -> Dict[str, Any]:
    known = available_condition_names()
    for rule in load_curated_knowledge().get("scope_gap_rules", []) or []:
        missing_conditions = [str(item) for item in rule.get("missing_conditions", []) if str(item).strip()]
        if missing_conditions and any(condition.lower() in known for condition in missing_conditions):
            continue

        required_hits = _phrase_hits(text, rule.get("required_any", []) or [])
        supportive_hits = _phrase_hits(text, rule.get("supportive_any", []) or [])
        min_required = int(rule.get("min_required", 1) or 1)
        min_supportive = int(rule.get("min_supportive", 0) or 0)
        if len(required_hits) < min_required or len(supportive_hits) < min_supportive:
            continue

        return {
            "active": True,
            "category": str(rule.get("category") or rule.get("id") or "curated_scope_gap"),
            "matched_terms": list(dict.fromkeys(required_hits + supportive_hits)),
            "missing_conditions": missing_conditions,
            "message": str(rule.get("message", "")).strip()
            or "This symptom pattern appears outside the local DDXPlus label coverage.",
            "source_urls": rule.get("source_urls", []) or [],
        }
    return {"active": False}
