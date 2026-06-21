"""
Interactive DDXPlus evidence acquisition policy.

The policy ranks unasked official evidence by how well it separates the current
top candidate pathologies. It uses condition metadata already on disk.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List

from utils.ddxplus_decoder import decode_evidence, condition_metadata


def _base_code(code: str) -> str:
    return str(code or "").upper().split("_@_", 1)[0]


def _condition_key(name: str) -> str:
    lower = str(name or "").lower()
    for key, entry in condition_metadata().items():
        if not isinstance(entry, dict):
            continue
        names = {
            str(key).lower(),
            str(entry.get("condition_name", "")).lower(),
            str(entry.get("cond-name-eng", "")).lower(),
            str(entry.get("cond_name_eng", "")).lower(),
            str(entry.get("name", "")).lower(),
        }
        if lower in names:
            return key
    return str(name or "")


def _candidate_evidence_for_condition(condition: str) -> set[str]:
    entry = condition_metadata().get(_condition_key(condition), {})
    if not isinstance(entry, dict):
        return set()
    evidence = set()
    for section in ("symptoms", "antecedents"):
        values = entry.get(section, {})
        if isinstance(values, dict):
            evidence.update(str(code).upper() for code in values)
    return evidence


def _entropy(probabilities: Iterable[float]) -> float:
    total = sum(max(0.0, float(item)) for item in probabilities)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in probabilities:
        p = max(0.0, float(value)) / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def suggest_next_evidence_question(
    predictions: List[Dict],
    known_evidence: Iterable[str],
    asked_evidence: Iterable[str] | None = None,
    top_k: int = 5,
) -> Dict:
    top = [row for row in (predictions or [])[:top_k] if row.get("confidence", 0.0) > 0]
    if len(top) < 2:
        return {"available": False, "reason": "not_enough_candidate_pathologies"}

    known = {_base_code(code) for code in known_evidence or []}
    asked = {_base_code(code) for code in asked_evidence or []}
    candidate_sets = {
        row.get("pathology") or row.get("disease"): _candidate_evidence_for_condition(row.get("pathology") or row.get("disease"))
        for row in top
    }
    universe = set().union(*candidate_sets.values()) if candidate_sets else set()
    universe -= known
    universe -= asked
    if not universe:
        return {"available": False, "reason": "no_unasked_candidate_evidence"}

    base_entropy = _entropy(row.get("confidence", 0.0) for row in top)
    scored = []
    for evidence_code in universe:
        yes_mass = 0.0
        no_mass = 0.0
        present_conditions = []
        absent_conditions = []
        for row in top:
            condition = row.get("pathology") or row.get("disease")
            prob = float(row.get("confidence", 0.0) or 0.0)
            if evidence_code in candidate_sets.get(condition, set()):
                yes_mass += prob
                present_conditions.append(condition)
            else:
                no_mass += prob
                absent_conditions.append(condition)
        if yes_mass <= 0 or no_mass <= 0:
            continue
        balance = min(yes_mass, no_mass)
        score = balance * base_entropy
        scored.append((score, evidence_code, present_conditions, absent_conditions))

    if not scored:
        return {"available": False, "reason": "no_discriminative_evidence"}

    score, evidence_code, present, absent = sorted(scored, reverse=True)[0]
    decoded = decode_evidence(evidence_code)
    question = decoded.get("question") or decoded.get("meaning") or f"Do you have {evidence_code}?"
    return {
        "available": True,
        "evidence_code": evidence_code,
        "question": question,
        "meaning": decoded.get("meaning", question),
        "score": round(float(score), 4),
        "base_entropy": round(float(base_entropy), 4),
        "present_in_top_conditions": present,
        "absent_in_top_conditions": absent,
    }
