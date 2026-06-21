"""
Severity-aware safety scoring from official DDXPlus condition metadata.

DDXPlus severity uses 1 as most severe and 5 as least severe.
"""

from __future__ import annotations

from typing import Dict, List

from utils.ddxplus_decoder import condition_metadata, decode_condition


def condition_severity(condition: str) -> int | None:
    decoded = decode_condition(condition)
    key = decoded.get("metadata_key") or decoded.get("display_name") or condition
    entry = condition_metadata().get(key)
    if not isinstance(entry, dict):
        entry = condition_metadata().get(decoded.get("display_name", ""))
    if not isinstance(entry, dict):
        return None
    try:
        return int(entry.get("severity"))
    except (TypeError, ValueError):
        return None


def assess_differential_severity(
    predictions: List[Dict],
    emergency_threshold: float = 0.08,
    urgent_threshold: float = 0.15,
) -> Dict:
    rows = []
    weighted_score = 0.0
    highest_urgency = "routine"

    for pred in predictions or []:
        condition = pred.get("pathology") or pred.get("disease")
        severity = condition_severity(condition)
        probability = float(pred.get("confidence", 0.0) or 0.0)
        if severity is None:
            continue
        severity_weight = max(0.0, (6 - severity) / 5)
        weighted_score += probability * severity_weight
        urgency = "routine"
        if severity <= 1 and probability >= emergency_threshold:
            urgency = "emergency"
            highest_urgency = "emergency"
        elif severity <= 2 and probability >= urgent_threshold and highest_urgency != "emergency":
            urgency = "urgent"
            highest_urgency = "urgent"
        rows.append({
            "condition": condition,
            "display_name": pred.get("disease", condition),
            "probability": probability,
            "probability_pct": pred.get("confidence_pct"),
            "severity": severity,
            "urgency": urgency,
        })

    flagged = [row for row in rows if row["urgency"] in {"urgent", "emergency"}]
    if highest_urgency == "emergency":
        message = "Official DDXPlus severity metadata flags a high-severity candidate in the current differential."
    elif highest_urgency == "urgent":
        message = "Official DDXPlus severity metadata flags an urgent candidate in the current differential."
    else:
        message = "No high-severity candidate crossed the configured probability threshold."

    return {
        "urgency_level": highest_urgency,
        "severity_weighted_score": round(weighted_score, 4),
        "flagged_conditions": flagged,
        "condition_severities": rows,
        "safety_message": message,
    }
