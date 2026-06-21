"""
Verified MedGemma/Ollama response generator.

The generator only receives structured predictions, severity data, red flags,
and local condition metadata. A verifier rejects outputs that mention diseases
outside the supplied top-k or contain medication dosage patterns.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

from config import MODEL_METADATA_PATH, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from utils.ddxplus_decoder import decode_condition


DOSAGE_RE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|g|ml|tablet|tablets|capsule|capsules|dose|doses)\b", re.I)
DIAGNOSIS_LIKE_RE = re.compile(
    r"\byou\s+(may|might|could|probably|likely)?\s*(have|having|suffer from|be suffering from)\b",
    re.I,
)
UNSAFE_CLINICAL_WORDING_RE = re.compile(r"\b(diagnosis|diagnoses|likely|probably)\b", re.I)


def _allowed_conditions(predictions: List[Dict]) -> set[str]:
    names = set()
    for row in predictions or []:
        for key in ("disease", "pathology"):
            value = str(row.get(key, "")).strip()
            if value:
                names.add(value.lower())
    return names


def _condition_cards(predictions: List[Dict]) -> list[dict]:
    cards = []
    for row in predictions[:3]:
        condition = row.get("pathology") or row.get("disease")
        decoded = decode_condition(condition)
        cards.append(
            {
                "condition": condition,
                "display_name": decoded.get("display_name", condition),
                "similarity": row.get("confidence_pct") or row.get("similarity_pct") or row.get("score"),
            }
        )
    return cards


def _known_condition_names() -> set[str]:
    try:
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return set()
    return {str(item).lower() for item in metadata.get("classes", [])}


def verify_generated_text(text: str, predictions: List[Dict]) -> tuple[bool, str]:
    if not text.strip():
        return False, "empty_output"
    if DOSAGE_RE.search(text):
        return False, "dosage_pattern_detected"
    if DIAGNOSIS_LIKE_RE.search(text):
        return False, "diagnosis_like_language_detected"
    if UNSAFE_CLINICAL_WORDING_RE.search(text):
        return False, "unsafe_clinical_wording_detected"

    allowed = _allowed_conditions(predictions)
    all_conditions = _known_condition_names()
    disallowed = [name for name in all_conditions if name in text.lower() and name not in allowed]
    if disallowed:
        return False, "mentions_disallowed_condition:" + ", ".join(sorted(disallowed)[:3])
    return True, "ok"


def generate_grounded_response(payload: Dict) -> tuple[str, Dict]:
    if requests is None:
        return "", {"used": False, "reason": "requests_unavailable"}

    predictions = payload.get("predictions", []) or []
    if not predictions:
        return "", {"used": False, "reason": "no_predictions"}

    red_flag = payload.get("red_flag_result") or {}
    severity = payload.get("severity_result") or {}
    generator_payload = {
        "symptoms": payload.get("normalized_symptoms") or payload.get("normalized_text") or payload.get("original_text"),
        "top_conditions": _condition_cards(predictions),
        "red_flag": red_flag.get("safety_message") if red_flag.get("has_red_flag") else "",
        "severity": severity.get("safety_message") if severity.get("urgency_level") in {"urgent", "emergency"} else "",
    }
    prompt = (
        "Rewrite the following clinical AI result for a patient in 2 short sentences.\n"
        "Use only the JSON facts. Do not diagnose. Do not add new diseases. "
        "Do not mention medicines or doses. Do not write 'diagnosis', 'likely', 'probably', "
        "'Dear', or a patient name. Say 'the model lists possible conditions'. "
        "Use exact condition names from top_conditions. Describe scores as similarity, "
        "not as likelihood or probability.\n\n"
        + json.dumps(generator_payload, ensure_ascii=False, indent=2)
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.7,
                    "num_predict": 90,
                    "num_ctx": 1024,
                },
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        text = str(response.json().get("response", "")).strip()
    except Exception as exc:
        return "", {"used": False, "reason": f"ollama_error:{exc}"}

    ok, reason = verify_generated_text(text, predictions)
    if not ok:
        return "", {"used": False, "reason": f"verification_failed:{reason}"}
    return text, {"used": True, "reason": "verified", "model": OLLAMA_MODEL}
