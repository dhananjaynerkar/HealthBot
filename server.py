"""
Dense-embedding backend for the Healthcare NLP Assistant.

Routes:
- /predict and /api/predict
- /search and /api/search
- /chat and /api/chat
- /api/reset_chat

The prediction path uses SentenceTransformers instead of the old word-level
TF-IDF classifier. Dense sentence embeddings are more robust for synonyms and
minor spelling mistakes because the model represents full phrases in semantic
vector space instead of requiring exact vocabulary-token overlap. This improves
matching for cases like "kidney" vs "renal", but it is still not perfect and
must not be treated as clinical diagnosis.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, redirect, request, send_from_directory

from chatbot.bot import ChatSession
from utils.clinical_scope_guard import detect_unsupported_clinical_pattern
from utils.dense_retrieval import dense_case_search
from utils.multilingual_normalizer import normalize_symptoms
from utils.ollama_client import format_with_ollama
from utils.red_flag_rules import detect_red_flags


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
DEFAULT_PORT = int(os.getenv("APP_PORT", "8090"))
DENSE_MODEL_NAME = os.getenv("DENSE_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# This project is normally run as a local demo. These flags prevent Hugging Face
# from spending a minute retrying blocked network metadata checks when the model
# is already cached on disk.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

app = Flask(__name__)
_API_LOCK = threading.Lock()
_CHAT_SESSIONS: dict[str, ChatSession] = {}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _parse_int(value: Any, default: int, minimum: int = 1, maximum: int = 10) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _openai_explanation(symptoms: str, top_match: dict[str, Any]) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return ""
    try:
        from openai import OpenAI
    except ImportError:
        return ""

    client = OpenAI(api_key=api_key)
    prompt = (
        "You are a careful clinical communication assistant. "
        "Write 3 to 4 compassionate sentences for a patient. "
        "Use only the supplied symptoms and matched condition. "
        "Do not claim diagnosis. Do not prescribe treatment. "
        "Mention that medical evaluation is needed for worsening or severe symptoms.\n\n"
        f"Symptoms: {symptoms}\n"
        f"Matched condition: {top_match.get('disease', 'Unknown')}\n"
        f"Similarity: {top_match.get('similarity_pct', 'n/a')}\n"
    )
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You communicate clinical AI results safely and concisely."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=180,
    )
    return response.choices[0].message.content.strip()


def _template_explanation(symptoms: str, top_match: dict[str, Any], red_flags: dict[str, Any]) -> str:
    disease = top_match.get("disease", "a similar condition")
    score = top_match.get("similarity_pct", "not available")
    safety = red_flags.get("safety_message") if red_flags.get("has_red_flag") else ""
    base = (
        f"Based on your symptoms, the closest historical DDXPlus case is most similar to {disease} "
        f"with a cosine similarity of {score}. This is a semantic match from symptom text, not a medical diagnosis. "
        "If symptoms are severe, worsening, or persistent, please contact a qualified healthcare professional."
    )
    if safety:
        return f"{safety} {base}"
    return base


def generate_clinical_explanation(
    symptoms: str,
    top_match: dict[str, Any],
    red_flags: dict[str, Any],
    normalization: dict[str, Any] | None = None,
    predictions: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    prediction_rows = predictions or [top_match]
    normalized_terms = [
        item.get("canonical", "")
        for item in (normalization or {}).get("mapped_symptoms", [])
        if item.get("canonical")
    ]
    ollama_payload = {
        "original_text": symptoms,
        "normalized_symptoms": normalized_terms or [(normalization or {}).get("normalized_text") or symptoms],
        "normalized_text": (normalization or {}).get("normalized_text") or symptoms,
        "predictions": prediction_rows,
        "red_flag_result": red_flags,
        "severity_result": {},
    }
    ollama_text = format_with_ollama(ollama_payload)
    if ollama_text:
        return ollama_text, "Ollama"

    generated = _openai_explanation(symptoms, top_match)
    if generated:
        return generated, f"OpenAI {OPENAI_MODEL}"
    return _template_explanation(symptoms, top_match, red_flags), "deterministic_template"


def prediction_payload(payload: dict[str, Any]) -> dict[str, Any]:
    symptoms = str(payload.get("symptoms") or payload.get("query") or payload.get("text") or "").strip()
    top_k = _parse_int(payload.get("top_k"), default=5)
    normalization = normalize_symptoms(symptoms)
    red_flags = detect_red_flags(symptoms)
    scope_guard = detect_unsupported_clinical_pattern(symptoms)
    matches = dense_case_search(symptoms, top_k=top_k)

    if not matches:
        return {
            "ok": False,
            "message": "Please enter symptoms before prediction.",
            "explanation": "Please enter your symptoms in one sentence so I can compare them with the local DDXPlus case index.",
            "predictions": [],
            "similar_cases": [],
            "normalization": normalization,
            "red_flags": red_flags,
            "scope_guard": scope_guard,
            "model": DENSE_MODEL_NAME,
        }

    explanation, explanation_source = generate_clinical_explanation(
        symptoms,
        matches[0],
        red_flags,
        normalization=normalization,
        predictions=matches,
    )
    if scope_guard.get("active"):
        explanation = (
            scope_guard["message"]
            + " The dense model results are shown only as nearest available DDXPlus labels, not as reliable matches for this symptom pattern."
        )
        explanation_source = "clinical_scope_guard"
    return {
        "ok": True,
        "message": "Dense embedding prediction completed.",
        "explanation": explanation,
        "explanation_source": explanation_source,
        "predictions": matches,
        "similar_cases": matches,
        "normalization": normalization,
        "red_flags": red_flags,
        "scope_guard": scope_guard,
        "model": DENSE_MODEL_NAME,
    }


@app.get("/")
def root():
    return redirect("/frontend/index.html")


@app.get("/frontend/<path:filename>")
def frontend_file(filename: str):
    return send_from_directory(FRONTEND_DIR, filename)


@app.post("/api/predict")
def predict_endpoint():
    with _API_LOCK:
        return jsonify(_json_safe(prediction_payload(request.get_json(silent=True) or {})))


@app.post("/predict")
def predict_compat():
    return predict_endpoint()


@app.post("/api/search")
def search_endpoint():
    payload = request.get_json(silent=True) or {}
    response = prediction_payload(payload)
    return jsonify(
        _json_safe(
            {
                "ok": response["ok"],
                "message": "Dense similarity search completed." if response["ok"] else response["message"],
                "results": response["similar_cases"],
                "predictions": response["predictions"],
                "explanation": response["explanation"],
                "model": response["model"],
            }
        )
    )


@app.post("/search")
def search_compat():
    return search_endpoint()


@app.post("/api/chat")
def chat_endpoint():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message") or "").strip()
    session_id = str(payload.get("session_id") or "").strip()
    if not session_id or session_id not in _CHAT_SESSIONS:
        session_id = uuid.uuid4().hex
        _CHAT_SESSIONS[session_id] = ChatSession()
    if not message:
        return jsonify({"ok": False, "session_id": session_id, "reply": "Please type your symptoms first."})
    with _API_LOCK:
        reply = _CHAT_SESSIONS[session_id].reply(message)
    return jsonify({"ok": True, "session_id": session_id, "reply": reply})


@app.post("/chat")
def chat_compat():
    return chat_endpoint()


@app.post("/api/reset_chat")
def reset_chat_endpoint():
    payload = request.get_json(silent=True) or {}
    session_id = str(payload.get("session_id") or "").strip()
    if session_id and session_id in _CHAT_SESSIONS:
        _CHAT_SESSIONS[session_id].reset()
    else:
        session_id = uuid.uuid4().hex
        _CHAT_SESSIONS[session_id] = ChatSession()
    return jsonify({"ok": True, "session_id": session_id, "reply": "Chat reset. Describe your symptoms in one sentence."})


def main() -> None:
    print(f"Healthcare NLP Assistant running at http://127.0.0.1:{DEFAULT_PORT}/frontend/index.html")
    print(f"Dense model: {DENSE_MODEL_NAME}")
    app.run(host="127.0.0.1", port=DEFAULT_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
