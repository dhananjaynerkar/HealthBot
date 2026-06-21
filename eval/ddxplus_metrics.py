"""
DDXPlus-style evaluation metrics.

Implemented from the DDXPlus paper's metric descriptions:
- GTPA@k: ground-truth pathology appears in top-k predicted differential.
- DDR/DDP/DDF1@k: recall/precision/F1 between gold and predicted differentials.
- PER/PEP/PEF1: recall/precision/F1 for acquired patient evidence.
- IL: interaction length, represented as number of acquired evidence items.
"""

from __future__ import annotations

from typing import Iterable


def _norm(value: str) -> str:
    return str(value or "").strip().lower()


def _top_k(items: Iterable[str], k: int) -> set[str]:
    return {_norm(item) for item in list(items or [])[:k] if str(item).strip()}


def gtpa_at_k(true_pathology: str, predicted_conditions: Iterable[str], k: int = 1) -> float:
    return float(_norm(true_pathology) in _top_k(predicted_conditions, k))


def differential_metrics(gold_conditions: Iterable[str], predicted_conditions: Iterable[str], k: int = 5) -> dict:
    gold = _top_k(gold_conditions, k)
    pred = _top_k(predicted_conditions, k)
    tp = len(gold & pred)
    recall = tp / len(gold) if gold else 0.0
    precision = tp / len(pred) if pred else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        f"DDR@{k}": recall,
        f"DDP@{k}": precision,
        f"DDF1@{k}": f1,
    }


def evidence_metrics(gold_evidence: Iterable[str], acquired_evidence: Iterable[str]) -> dict:
    gold = {_norm(item).upper() for item in gold_evidence or [] if str(item).strip()}
    acquired = {_norm(item).upper() for item in acquired_evidence or [] if str(item).strip()}
    tp = len(gold & acquired)
    recall = tp / len(gold) if gold else 0.0
    precision = tp / len(acquired) if acquired else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "PER": recall,
        "PEP": precision,
        "PEF1": f1,
        "IL": len(acquired),
    }
