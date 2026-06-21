"""Shared dense retrieval for local DDXPlus case matching.

This module owns the SentenceTransformer model and dense case index used by the
Flask predictor/search endpoints and HealthBot. It loads lazily on first use and
fails closed by returning an empty list instead of raising into the UI.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import BASE_DIR, SEARCH_CASES_PATH
from utils.clinical_case_features import format_case_record
from utils.curated_medical_knowledge import curated_query_expansion_terms
from utils.ddxplus_decoder import alias_to_evidence_map, decode_condition, decode_evidences


DENSE_MODEL_NAME = os.getenv("DENSE_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
DENSE_INDEX_PATH = BASE_DIR / os.getenv("DENSE_INDEX_PATH", "saved_models/dense_case_embeddings.npz")
DENSE_INDEX_META_PATH = BASE_DIR / os.getenv(
    "DENSE_INDEX_META_PATH",
    "saved_models/dense_case_embeddings_meta.json",
)
DENSE_INDEX_ROWS = int(os.getenv("DENSE_INDEX_ROWS", "30000"))
SELECTION_STRATEGY = "stratified_by_condition"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_embedding_model = None
_dense_embeddings = None
_dense_cases: list[dict[str, Any]] = []
_dense_texts: list[str] = []

__all__ = ["dense_case_search"]


def _load_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(DENSE_MODEL_NAME, local_files_only=True)
    except TypeError:
        return SentenceTransformer(DENSE_MODEL_NAME)


def _case_condition(case: dict[str, Any]) -> str:
    pathology = str(
        case.get("pathology")
        or case.get("PATHOLOGY")
        or case.get("condition")
        or "Unknown condition"
    )
    return decode_condition(pathology).get("display_name", pathology)


def _case_text(case: dict[str, Any]) -> str:
    condition = _case_condition(case)
    try:
        record = format_case_record(case)
    except Exception:
        record = " ".join(str(value) for value in case.values() if value)
    return f"Condition: {condition}. Clinical case: {record}"


def _load_all_cases() -> list[dict[str, Any]]:
    cases = joblib.load(SEARCH_CASES_PATH)
    if not isinstance(cases, list):
        return []
    return [dict(case) for case in cases]


def _cached_case_count() -> int | None:
    if not DENSE_INDEX_META_PATH.exists():
        return None
    try:
        meta = json.loads(DENSE_INDEX_META_PATH.read_text(encoding="utf-8"))
        count = int(meta.get("case_count") or meta.get("n_cases") or 0)
    except Exception:
        return None
    return count if count > 0 else None


def _select_cases_evenly_spaced(all_cases: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(all_cases):
        return all_cases
    indices = np.linspace(0, len(all_cases) - 1, num=limit, dtype=int)
    return [all_cases[int(index)] for index in indices]


def _select_cases_stratified(all_cases: list[dict[str, Any]], n_total: int) -> list[dict[str, Any]]:
    """Sample cases with approximately equal representation per pathology."""
    from collections import defaultdict
    import math

    if n_total <= 0 or n_total >= len(all_cases):
        return all_cases

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in all_cases:
        label = str(
            case.get("PATHOLOGY")
            or case.get("pathology")
            or case.get("condition")
            or "unknown"
        )
        by_condition[label].append(case)

    if not by_condition:
        return []

    per_condition = max(1, math.floor(n_total / len(by_condition)))
    selected: list[dict[str, Any]] = []
    for _, cases in sorted(by_condition.items(), key=lambda item: item[0]):
        if len(cases) <= per_condition:
            selected.extend(cases)
            continue
        step = len(cases) / per_condition
        indices = [int(i * step) for i in range(per_condition)]
        selected.extend(cases[index] for index in indices)

    return selected


def _load_cases() -> list[dict[str, Any]]:
    all_cases = _load_all_cases()
    if not all_cases:
        return []

    # Use the configured target so stratified sampling is reproducible across
    # fresh processes and can correctly match the saved dense cache metadata.
    limit = DENSE_INDEX_ROWS
    limit = min(len(all_cases), limit) if limit > 0 else len(all_cases)
    return _select_cases_stratified(all_cases, limit)


def _cache_is_current(meta: dict[str, Any], cases: list[dict[str, Any]]) -> bool:
    return (
        meta.get("model_name") == DENSE_MODEL_NAME
        and meta.get("case_count") == len(cases)
        and meta.get("source_path") == str(SEARCH_CASES_PATH)
        and meta.get("selection_strategy") == SELECTION_STRATEGY
    )


def _ensure_dense_index() -> None:
    global _embedding_model, _dense_embeddings, _dense_cases, _dense_texts

    if _dense_embeddings is not None:
        return

    import torch

    _dense_cases = _load_cases()
    _dense_texts = [_case_text(case) for case in _dense_cases]
    _embedding_model = _load_sentence_transformer()

    if DENSE_INDEX_PATH.exists() and DENSE_INDEX_META_PATH.exists():
        meta = json.loads(DENSE_INDEX_META_PATH.read_text(encoding="utf-8"))
        if _cache_is_current(meta, _dense_cases):
            cached = np.load(DENSE_INDEX_PATH)
            _dense_embeddings = torch.tensor(cached["embeddings"], dtype=torch.float32)
            return

    DENSE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    embeddings = _embedding_model.encode(
        _dense_texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    _dense_embeddings = embeddings.detach().cpu()
    np.savez_compressed(DENSE_INDEX_PATH, embeddings=_dense_embeddings.numpy())
    DENSE_INDEX_META_PATH.write_text(
        json.dumps(
            {
                "model_name": DENSE_MODEL_NAME,
                "case_count": len(_dense_cases),
                "source_path": str(SEARCH_CASES_PATH),
                "selection_strategy": SELECTION_STRATEGY,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _score_flag(score: float) -> str:
    if score >= 0.70:
        return "HIGH"
    if score >= 0.50:
        return "MEDIUM"
    return "LOW"


def _exact_alias_evidence_codes(query: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9\u0900-\u097f]+", " ", query.lower()).strip()
    padded = f" {normalized} "
    codes: list[str] = []
    seen: set[str] = set()
    for alias, alias_codes in sorted(alias_to_evidence_map().items(), key=lambda item: len(item[0]), reverse=True):
        if not alias or f" {alias} " not in padded:
            continue
        for code in alias_codes:
            if code not in seen:
                seen.add(code)
                codes.append(code)
    return codes


def _expanded_query_text(query: str) -> tuple[str, list[str]]:
    codes = _exact_alias_evidence_codes(query)
    meanings = [row["meaning"] for row in decode_evidences(codes) if row.get("known")]
    curated_terms = curated_query_expansion_terms(query)
    expansions = list(dict.fromkeys([*meanings, *curated_terms]))
    if not expansions:
        return query, []
    return " ".join([query, *expansions]), expansions


def _case_evidence_meanings(case: dict[str, Any], limit: int = 8) -> list[str]:
    decoded = case.get("decoded_evidences") or []
    meanings = []
    for item in decoded[:limit]:
        if isinstance(item, dict) and item.get("meaning"):
            meanings.append(str(item["meaning"]))
    return meanings


def dense_case_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Given a natural language query string, return top_k ranked condition matches.
    Each result dict contains at minimum:
        'pathology': str
        'score': float
        'evidence': list
        'rank': int
    Returns empty list on failure.
    """
    try:
        if not str(query or "").strip():
            return []

        _ensure_dense_index()
        if _embedding_model is None or _dense_embeddings is None:
            return []

        from sentence_transformers import util

        expanded_query, query_evidence = _expanded_query_text(str(query))
        query_embedding = _embedding_model.encode(
            expanded_query,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        scores = util.cos_sim(query_embedding, _dense_embeddings)[0]
        raw_k = min(max(int(top_k) * 8, int(top_k)), len(_dense_cases))
        top_indices = scores.topk(k=raw_k).indices.detach().cpu().numpy().tolist()

        rows: list[dict] = []
        seen_pathologies = set()
        for idx in top_indices:
            score = float(scores[idx].detach().cpu().item())
            case = _dense_cases[idx]
            condition = _case_condition(case)
            pathology = str(case.get("pathology") or case.get("PATHOLOGY") or case.get("condition") or condition)
            if pathology in seen_pathologies:
                continue
            seen_pathologies.add(pathology)
            rounded_score = round(max(0.0, score), 4)
            rows.append(
                {
                    "rank": len(rows) + 1,
                    "disease": condition,
                    "pathology": pathology,
                    "score": rounded_score,
                    "confidence": rounded_score,
                    "confidence_pct": f"{max(0.0, score) * 100:.1f}%",
                    "similarity": round(score, 4),
                    "similarity_pct": f"{score * 100:.1f}%",
                    "flag": _score_flag(score),
                    "source": "dense sentence embedding retrieval",
                    "score_type": "cosine similarity",
                    "evidence": _case_evidence_meanings(case),
                    "query_evidence": query_evidence,
                    "text": format_case_record(case),
                }
            )
            if len(rows) >= int(top_k):
                break
        return rows
    except Exception:
        return []
