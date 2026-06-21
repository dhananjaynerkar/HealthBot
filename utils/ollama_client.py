"""Optional local Ollama response formatter.

Ollama/MedGemma is not the diagnosis engine. It only rewrites structured model
and safety output after the deterministic verifier accepts the generated text.
"""

from typing import Dict

from config import OLLAMA_ENABLED, USE_OLLAMA_RESPONSE_FORMATTER
from utils.grounded_generator import generate_grounded_response


def _enabled() -> bool:
    return bool(OLLAMA_ENABLED and USE_OLLAMA_RESPONSE_FORMATTER)


def format_with_ollama(payload: Dict) -> str:
    """
    Format structured prediction output with local Ollama.

    Returns an empty string if Ollama is disabled or unavailable. Callers should
    fall back to `utils.response_summarizer.summarize_response`.
    """
    if not _enabled():
        return ""
    response, status = generate_grounded_response(payload)
    payload["grounded_generation"] = status
    return response
