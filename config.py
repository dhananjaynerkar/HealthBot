"""
config.py — Central configuration loader
Reads .env and exposes typed settings across the project.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env from project root ───────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ── Model ─────────────────────────────────────────────────────
MODEL_PATH       = BASE_DIR / os.getenv("MODEL_PATH", "saved_models/disease_classifier.pkl")
VECTORIZER_PATH  = BASE_DIR / os.getenv("VECTORIZER_PATH", "saved_models/tfidf_vectorizer.pkl")
ENCODER_PATH     = BASE_DIR / os.getenv("ENCODER_PATH", "saved_models/label_encoder.pkl")
EMBEDDINGS_PATH  = BASE_DIR / os.getenv("EMBEDDINGS_PATH", "saved_models/tfidf_matrix.pkl")
TRAIN_DATA_PATH  = BASE_DIR / os.getenv("TRAIN_DATA_PATH", "data/train.csv")
TEST_DATA_PATH   = BASE_DIR / os.getenv("TEST_DATA_PATH", "data/test.csv")
VALIDATE_DATA_PATH = BASE_DIR / os.getenv("VALIDATE_DATA_PATH", "data/validate.csv")
TOP_K_RESULTS    = int(os.getenv("TOP_K_RESULTS", "5"))
TRAIN_SAMPLE_ROWS = int(os.getenv("TRAIN_SAMPLE_ROWS", "200000"))
SEARCH_INDEX_ROWS = int(os.getenv("SEARCH_INDEX_ROWS", "100000"))
TRAIN_RANDOM_STATE = int(os.getenv("TRAIN_RANDOM_STATE", "42"))
MODEL_METADATA_PATH = BASE_DIR / os.getenv("MODEL_METADATA_PATH", "saved_models/model_metadata.json")
SEARCH_CASES_PATH = BASE_DIR / os.getenv("SEARCH_CASES_PATH", "saved_models/search_cases.pkl")

# ── Local Ollama response formatting ──────────────────────────
OLLAMA_ENABLED   = os.getenv("OLLAMA_ENABLED", "False").lower() == "true"
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL", "medgemma:4b")
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT   = int(os.getenv("OLLAMA_TIMEOUT", "60"))
USE_OLLAMA_RESPONSE_FORMATTER = (
    os.getenv("USE_OLLAMA_RESPONSE_FORMATTER", "False").lower() == "true"
)

# ── Optional BioBERT semantic symptom matcher ─────────────────
BIOBERT_ENABLED = os.getenv("BIOBERT_ENABLED", "False").lower() == "true"
BIOBERT_MODEL_NAME = os.getenv("BIOBERT_MODEL_NAME", "dmis-lab/biobert-base-cased-v1.1")
BIOBERT_MIN_SIMILARITY = float(os.getenv("BIOBERT_MIN_SIMILARITY", "0.84"))
BIOBERT_TOP_K_ALIASES = int(os.getenv("BIOBERT_TOP_K_ALIASES", "2"))
BIOBERT_LOCAL_FILES_ONLY = os.getenv("BIOBERT_LOCAL_FILES_ONLY", "True").lower() == "true"
BIOBERT_ALIAS_INDEX_PATH = BASE_DIR / os.getenv(
    "BIOBERT_ALIAS_INDEX_PATH",
    "saved_models/biobert_alias_index.npz",
)

# ── NLP ───────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.30"))
MAX_CLARIFICATION_TURNS = int(os.getenv("MAX_CLARIFICATION_TURNS", "3"))
RED_FLAG_FIRST   = os.getenv("RED_FLAG_FIRST", "True").lower() == "true"
SHOW_DEBUG_OUTPUT = os.getenv("SHOW_DEBUG_OUTPUT", "True").lower() == "true"

# ── Interactive evidence acquisition ─────────────────────────
INQUIRY_ENABLED = os.getenv("INQUIRY_ENABLED", "True").lower() == "true"
INQUIRY_MAX_TURNS = int(os.getenv("INQUIRY_MAX_TURNS", "6"))
INQUIRY_CONFIDENCE_STOP = float(os.getenv("INQUIRY_CONFIDENCE_STOP", "0.60"))
SEVERITY_EMERGENCY_THRESHOLD = float(os.getenv("SEVERITY_EMERGENCY_THRESHOLD", "0.08"))
SEVERITY_URGENT_THRESHOLD = float(os.getenv("SEVERITY_URGENT_THRESHOLD", "0.15"))
