"""
Structured clinical evidence inference engine.

Primary API:
  predict_case(age, sex, evidences, initial_evidence, top_n)
  semantic_search_case(age, sex, evidences, initial_evidence, top_k)

Backward-compatible API:
  predict(text, top_n)
  semantic_search(query, top_k)

The current dataset is structured, not free-text. The UI maps natural symptom
phrases to official DDXPlus evidence values before calling this module.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    EMBEDDINGS_PATH,
    ENCODER_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    SEARCH_CASES_PATH,
    TOP_K_RESULTS,
    VECTORIZER_PATH,
)
from utils.clinical_case_features import (  # noqa: E402
    EVIDENCE_CODE_RE,
    build_case_feature_text,
    evidence_codes,
    format_case_record,
)
from utils.ddxplus_decoder import decode_condition  # noqa: E402
from utils.preprocessor import clean_text  # noqa: E402


DATASET_MODE = "structured_clinical_evidence_v1"

_vectorizer = None
_clf = None
_le = None
_X_search = None
_search_cases = None
_metadata = None


def _score_flag(score: float) -> str:
    if score >= 0.60:
        return "HIGH"
    if score >= CONFIDENCE_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def _predict_probabilities(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[0]
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(X)
        scores = scores[0] if getattr(scores, "ndim", 1) > 1 else scores
        scores = np.asarray(scores, dtype=float)
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum()
    raise AttributeError("Classifier does not expose predict_proba or decision_function.")


def _metadata_is_current() -> bool:
    if not MODEL_METADATA_PATH.exists():
        return False
    try:
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return metadata.get("dataset_mode") == DATASET_MODE


def _ensure_loaded(load_search: bool = False):
    global _vectorizer, _clf, _le, _X_search, _search_cases, _metadata

    if _clf is not None and (not load_search or _X_search is not None):
        return

    required = [MODEL_PATH, VECTORIZER_PATH, ENCODER_PATH, EMBEDDINGS_PATH, SEARCH_CASES_PATH]
    if not all(Path(path).exists() for path in required) or not _metadata_is_current():
        print("No current structured clinical model found. Training now ...")
        subprocess.run([sys.executable, str(Path(__file__).parent / "train.py")], check=True)

    if _vectorizer is None:
        _vectorizer = joblib.load(VECTORIZER_PATH)
    if _clf is None:
        _clf = joblib.load(MODEL_PATH)
    if _le is None:
        _le = joblib.load(ENCODER_PATH)
    if load_search and _X_search is None:
        _X_search = joblib.load(EMBEDDINGS_PATH)
    if load_search and _search_cases is None:
        _search_cases = joblib.load(SEARCH_CASES_PATH)
    if _metadata is None:
        _metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


def model_metadata() -> dict:
    _ensure_loaded()
    return dict(_metadata or {})


def _prediction_rows(feature_text: str, top_n: int, source: str = "structured ML") -> List[Dict]:
    _ensure_loaded(load_search=False)
    if not feature_text.strip():
        return [{
            "rank": 1,
            "disease": "No valid clinical evidence provided",
            "label_id": -1,
            "confidence": 0.0,
            "confidence_pct": "0.0%",
            "flag": "ERROR",
            "source": source,
            "score_type": "model confidence",
        }]

    X = _vectorizer.transform([feature_text])
    proba = _predict_probabilities(_clf, X)
    top_cols = np.argsort(proba)[::-1][:top_n]

    rows = []
    for rank, col_idx in enumerate(top_cols, 1):
        score = float(proba[col_idx])
        encoded_label = _clf.classes_[col_idx]
        pathology = str(_le.inverse_transform([encoded_label])[0])
        decoded_condition = decode_condition(pathology)
        display_name = decoded_condition.get("display_name", pathology)
        rows.append({
            "rank": rank,
            "disease": display_name,
            "pathology": pathology,
            "label_id": int(encoded_label),
            "confidence": round(score, 4),
            "confidence_pct": f"{score * 100:.1f}%",
            "flag": _score_flag(score),
            "source": source,
            "score_type": "model confidence",
        })
    return rows


def predict_case(
    age: Any,
    sex: Any,
    evidences: Any,
    initial_evidence: Any = "",
    top_n: int = 5,
) -> List[Dict]:
    """Predict PATHOLOGY from structured clinical evidence fields."""
    feature_text = build_case_feature_text(
        age=age,
        sex=sex,
        evidences=evidences,
        initial_evidence=initial_evidence,
    )
    return _prediction_rows(feature_text, top_n=int(top_n), source="structured clinical evidence")


def _text_to_feature_text(text: str) -> str:
    """Convert pasted evidence-code text into model feature text."""
    raw = str(text or "")
    codes = evidence_codes(raw)
    if codes:
        age_match = re.search(r"\bage\s*[:=]?\s*(\d{1,3})\b", raw, flags=re.I)
        sex_match = re.search(r"\bsex\s*[:=]?\s*([MF])\b", raw, flags=re.I)
        initial_match = re.search(r"\binitial(?:_evidence)?\s*[:=]?\s*(E_\d+(?:_@_(?:V_)?\d+)?)\b", raw, flags=re.I)
        return build_case_feature_text(
            age=age_match.group(1) if age_match else None,
            sex=sex_match.group(1) if sex_match else None,
            evidences=codes,
            initial_evidence=initial_match.group(1) if initial_match else "",
        )

    # This keeps the legacy free-text path from crashing, but the structured
    # model is not trained on ordinary prose. The UI warns users about this.
    cleaned = clean_text(raw)
    return " ".join(f"text_{token}" for token in cleaned.split())


def predict(text: str, top_n: int = 5) -> List[Dict]:
    """Backward-compatible predictor for evidence-code text."""
    if not EVIDENCE_CODE_RE.search(str(text or "")):
        return [{
            "rank": 1,
            "disease": "Recognized symptom evidence required",
            "pathology": "Recognized symptom evidence required",
            "label_id": -1,
            "confidence": 0.0,
            "confidence_pct": "0.0%",
            "flag": "INFO",
            "source": "structured clinical evidence",
            "score_type": "not run",
            "warning": "The current model needs symptoms that can be mapped to official DDXPlus evidence metadata.",
        }]
    feature_text = _text_to_feature_text(text)
    return _prediction_rows(feature_text, top_n=int(top_n), source="structured evidence text")


def _similarity_rows(feature_text: str, top_k: int) -> List[Dict]:
    from sklearn.metrics.pairwise import cosine_similarity

    _ensure_loaded(load_search=True)
    if not feature_text.strip():
        return []

    q_vec = _vectorizer.transform([feature_text])
    sims = cosine_similarity(q_vec, _X_search)[0]
    top_idx = np.argsort(sims)[::-1][:max(top_k * 10, top_k)]

    rows = []
    seen = set()
    for idx in top_idx:
        score = float(sims[idx])
        if score <= 0:
            continue
        case = dict(_search_cases[int(idx)])
        key = (
            case.get("pathology"),
            case.get("age"),
            case.get("sex"),
            case.get("initial_evidence"),
            tuple(case.get("evidences", [])[:8]),
        )
        if key in seen:
            continue
        seen.add(key)
        decoded_condition = decode_condition(case.get("pathology", "Unknown pathology"))
        display_name = decoded_condition.get("display_name", case.get("pathology", "Unknown pathology"))
        rows.append({
            "rank": len(rows) + 1,
            "disease": display_name,
            "pathology": case.get("pathology", "Unknown pathology"),
            "similarity": round(score, 4),
            "similarity_pct": f"{score * 100:.1f}%",
            "age": case.get("age"),
            "sex": case.get("sex"),
            "initial_evidence": case.get("initial_evidence"),
            "evidence_count": case.get("evidence_count"),
            "evidences": case.get("evidences", []),
            "differential_diagnosis": case.get("differential_diagnosis", []),
            "text": format_case_record(case),
        })
        if len(rows) >= top_k:
            break
    return rows


def semantic_search_case(
    age: Any,
    sex: Any,
    evidences: Any,
    initial_evidence: Any = "",
    top_k: int | None = None,
) -> List[Dict]:
    feature_text = build_case_feature_text(
        age=age,
        sex=sex,
        evidences=evidences,
        initial_evidence=initial_evidence,
    )
    return _similarity_rows(feature_text, int(top_k or TOP_K_RESULTS))


def semantic_search(query: str, top_k: int = None) -> List[Dict]:
    """Backward-compatible search for pasted evidence-code text."""
    if not EVIDENCE_CODE_RE.search(str(query or "")):
        return []
    feature_text = _text_to_feature_text(query)
    return _similarity_rows(feature_text, int(top_k or TOP_K_RESULTS))
