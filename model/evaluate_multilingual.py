"""
model/evaluate_multilingual.py
──────────────────────────────
Evaluate multilingual symptom understanding and safe response formatting.

This script does not perform RAG and does not call external APIs. If Ollama is
disabled or unavailable, the deterministic template formatter is used.

Usage:
    python -m model.evaluate_multilingual
    python model/evaluate_multilingual.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.bot import assess_symptoms  # noqa: E402


TEST_EXAMPLES = [
    "I have fever and headache",
    "mujhe bukhar aur sar dard hai",
    "mala taap ani dokedukhi aahe",
    "मला ताप आणि डोकेदुखी आहे",
    "khansi aur saans lene me dikkat",
    "मला खोकला आणि श्वास घेण्यास त्रास आहे",
    "I have chest pain and shortness of breath",
    "mala chatit dukhane ani shwas ghenyas tras hoto",
]


def evaluate_examples() -> pd.DataFrame:
    rows = []
    for text in TEST_EXAMPLES:
        result = assess_symptoms(text, top_n=3)
        normalization = result["normalization"]
        detected = normalization.get("detected_language", {})
        red_flags = result["red_flag_result"]
        predictions = result["predictions"]
        top_prediction = predictions[0] if predictions else {}

        rows.append({
            "input": text,
            "detected_language": detected.get("language"),
            "script": detected.get("script"),
            "language_confidence": detected.get("confidence"),
            "normalized_text": normalization.get("normalized_text"),
            "mapped_symptoms": normalization.get("mapped_symptoms"),
            "has_red_flag": red_flags.get("has_red_flag"),
            "matched_red_flags": red_flags.get("matched_flags"),
            "urgency_level": red_flags.get("urgency_level"),
            "top_prediction": top_prediction.get("disease"),
            "top_confidence": top_prediction.get("confidence_pct"),
            "confidence_status": result.get("confidence_status"),
            "formatter_used": result.get("formatter_used"),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = evaluate_examples()
    pd.set_option("display.max_colwidth", 120)
    print(df.to_string(index=False))
