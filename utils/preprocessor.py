"""
utils/preprocessor.py
─────────────────────
Multi-layer medical text pre-processor.

Pipeline stages
───────────────
1. Lowercase & Unicode normalise
2. Expand comma-separated symptom keywords (structured input)
3. Remove noise (URLs, emails, punctuation, digits-only tokens)
4. NLTK tokenise → remove stopwords → lemmatise (WordNetLemmatizer)
5. SpaCy NER — extract DISEASE, SYMPTOM, BODY entities
6. Return cleaned string ready for TF-IDF or BERT encoding
"""

import re
import string
import unicodedata
from typing import List, Tuple

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from utils.multilingual_normalizer import normalize_symptoms

# ── SpaCy (optional — degrade gracefully if not installed) ───
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    _nlp = None
    SPACY_AVAILABLE = False

# ── Constants ─────────────────────────────────────────────────
_FALLBACK_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "i", "in",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "she", "that",
    "the", "their", "them", "there", "they", "this", "to", "was", "we",
    "were", "with", "you", "your",
}

try:
    _STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    _STOP_WORDS = set(_FALLBACK_STOP_WORDS)

_LEMMATIZER = WordNetLemmatizer()
_WORDNET_AVAILABLE = True
try:
    _LEMMATIZER.lemmatize("tests")
except LookupError:
    _WORDNET_AVAILABLE = False

_MED_KEEP    = {          # symptom / body words to never remove as "stopwords"
    "pain", "fever", "cough", "loss", "gain", "high", "low",
    "chronic", "acute", "sudden", "mild", "severe", "upper", "lower",
}
_STOP_WORDS -= _MED_KEEP  # carve out medical terms


def _tokenize(text: str) -> List[str]:
    try:
        return word_tokenize(text)
    except LookupError:
        return re.findall(r"[a-z]+", text)


def _lemmatize(token: str) -> str:
    if not _WORDNET_AVAILABLE:
        return token
    try:
        return _LEMMATIZER.lemmatize(token)
    except LookupError:
        return token

# ── Medical abbreviation expansion ───────────────────────────
_ABBREV = {
    "sob":  "shortness of breath",
    "cp":   "chest pain",
    "ha":   "headache",
    "gi":   "gastrointestinal",
    "n/v":  "nausea vomiting",
    "htn":  "hypertension",
    "dm":   "diabetes mellitus",
    "mi":   "myocardial infarction",
    "uti":  "urinary tract infection",
}


# ─────────────────────────────────────────────────────────────
# Public helpers
# ─────────────────────────────────────────────────────────────

def expand_symptom_keywords(text: str) -> str:
    """
    'cough,high_fever,breathlessness'  →  'cough high fever breathlessness'
    Handles both CSV-style and free-prose inputs.
    """
    if "," in text and len(text.split()) <= 15:
        # Likely structured symptom list
        text = text.replace(",", " ").replace("_", " ")
    return text


def clean_text(text: str) -> str:
    """
    Full pre-processing pipeline. Returns a clean, lemmatised string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1 — Unicode normalise but keep Devanagari until multilingual normalization
    text = unicodedata.normalize("NFKD", text)

    # 2 — Normalize multilingual symptoms to canonical English medical terms
    normalized = normalize_symptoms(text)
    text = normalized.get("normalized_text") or text

    # 3 — Expand structured symptoms
    text = expand_symptom_keywords(text)

    # 4 — Lowercase
    text = text.lower()

    # 5 — Expand abbreviations
    for abbr, full in _ABBREV.items():
        text = re.sub(rf"\b{re.escape(abbr)}\b", full, text)

    # 6 — Strip URLs, emails, special chars after multilingual normalization
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # 7 — Tokenise → remove stopwords → lemmatise
    tokens = _tokenize(text)
    tokens = [
        _lemmatize(tok)
        for tok in tokens
        if tok not in _STOP_WORDS and len(tok) > 2
    ]

    return " ".join(tokens)


def extract_entities(text: str) -> List[Tuple[str, str]]:
    """
    Run SpaCy NER on raw (uncleaned) text.
    Returns list of (entity_text, label) tuples.
    Falls back to empty list if SpaCy is unavailable.
    """
    if not SPACY_AVAILABLE or not _nlp:
        return []
    doc = _nlp(text[:1000])   # cap at 1000 chars for speed
    return [(ent.text, ent.label_) for ent in doc.ents]


def extract_symptoms_from_text(text: str) -> List[str]:
    """
    Heuristic symptom extractor — returns unique symptom tokens.
    Works on both structured and free-text inputs.
    """
    if "," in text and len(text.split()) <= 15:
        # Structured list
        return [s.strip().replace("_", " ") for s in text.split(",") if s.strip()]

    # Free text — pick noun phrases via SpaCy or fallback to adjective+noun pairs
    if SPACY_AVAILABLE and _nlp:
        doc = _nlp(text[:512])
        chunks = [chunk.text.lower() for chunk in doc.noun_chunks]
        return list(dict.fromkeys(chunks))  # preserve order, dedupe

    # Fallback — return cleaned tokens
    return clean_text(text).split()
