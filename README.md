# AI-Powered Healthcare NLP Assistant

## About

A local educational healthcare NLP assistant for structured symptom matching, dense DDXPlus case retrieval, multilingual normalization, red-flag rules, slot filling, and optional local response formatting. It is not a medical diagnosis system and it is not a document RAG application.

> **Status:** Educational local NLP demo; not a diagnosis system and not a document-RAG application.  
> **Stack:** Flask · sentence-transformers · dense retrieval · multilingual normalization  
> **Proof:** Structured symptom matching, slot filling, red-flag rules, and local evaluation/audit artifacts.


Last updated: 2026-06-21

Local healthcare NLP demo for symptom-based condition matching, similar-case
search, and a rule-aware HealthBot conversation. The current app uses a custom
HTML/CSS/JavaScript frontend in `frontend/` and a local Flask backend in
`server.py`.

This project is for education, experimentation, and portfolio demonstration.
It is not a medical diagnosis system and must not be used as a replacement for
qualified medical care.

## Current Status

Gradio has been removed. The active runnable app is:

```text
frontend/index.html -> frontend/assets/js/app.js -> server.py
```

The browser has four views:

| View | Purpose |
|---|---|
| Disease Predictor | Enter symptoms and get closest DDXPlus condition matches from dense retrieval |
| Similarity Search | Find nearest DDXPlus historical cases from the local case index |
| HealthBot Chat | Multi-turn symptom conversation with slot filling, red flags, and model-backed replies |
| How It Works | Short in-app usage explanation |

## What Is Actually Used

| Area | Current implementation |
|---|---|
| UI | Static HTML/CSS/JavaScript in `frontend/` |
| Backend | Flask API in `server.py` |
| Main browser prediction | Dense embedding retrieval with `sentence-transformers/all-MiniLM-L6-v2` |
| Dense similarity | `sentence_transformers.util.cos_sim` over cached case embeddings |
| Dense cache | `saved_models/dense_case_embeddings.npz` |
| Dense case source | `saved_models/search_cases.pkl` |
| Query enrichment | Exact DDXPlus alias expansion from `utils/ddxplus_decoder.py` |
| Curated supplement | `data/curated_medical_knowledge.json` for source-grounded aliases, red flags, and missing-label scope guards |
| Natural-language explanation | Optional local Ollama formatter first; optional OpenAI `gpt-4o-mini` when `OPENAI_API_KEY` exists; deterministic fallback otherwise |
| HealthBot model path | Dense retrieval through `utils/dense_retrieval.py` plus deterministic slot filling and safety rules |
| Structured training | `model/train.py` trains TF-IDF + MultinomialNB/SGD candidates |
| Metadata decoding | Official DDXPlus metadata in `data/release_evidences.json` and `data/release_conditions.json` |
| Multilingual normalization | `utils/multilingual_normalizer.py`, `utils/language_detector.py`, `utils/medical_synonyms.py` |
| BioBERT | Optional semantic evidence-alias fallback in `utils/biobert_embedder.py` |
| Fuzzy matching | `utils/fuzzy_symptom_matcher.py` and `scikit-fuzzy` |
| Safety checks | Rule-based red flags in `utils/red_flag_rules.py` |
| Severity support | `utils/severity_engine.py` |
| Ollama | Optional local response formatter only; it rewrites structured payloads and is not a diagnosis engine |
| RAG | Not used |
| External medical API | Not used |

Important split:

- `server.py` prediction/search endpoints use dense MiniLM retrieval.
- `chatbot/bot.py` also uses dense retrieval, but wraps it in conversation
  state, slot filling, red-flag checks, and scope-gap checks.
- OpenAI and Ollama are only language formatters. They are not disease
  classifiers.

## Project Structure

```text
healthcare_nlp_assistant/
|-- .env
|-- .gitattributes
|-- .gitignore
|-- config.py
|-- server.py
|-- README.md
|-- PROJECT_FLOW_ARCHITECTURE.md
|-- requirements.txt
|-- frontend/
|   |-- index.html
|   `-- assets/
|       |-- css/
|       |   `-- styles.css
|       `-- js/
|           `-- app.js
|-- chatbot/
|   |-- __init__.py
|   `-- bot.py
|-- data/
|   |-- DDXPLUS_README.md
|   |-- evidence_bridge_eval.json
|   |-- curated_medical_knowledge.json
|   |-- release_conditions.json
|   |-- release_evidences.json
|   |-- train.csv
|   |-- validate.csv
|   |-- test.csv
|   `-- disease_cards/
|       `-- README.md
|-- eval/
|   |-- __init__.py
|   `-- ddxplus_metrics.py
|-- model/
|   |-- __init__.py
|   |-- audit_classifier.py
|   |-- capture_chatbot_transcripts.py
|   |-- evaluate_evidence_bridge.py
|   |-- evaluate_multilingual.py
|   |-- evaluate_partial_evidence.py
|   |-- predictor.py
|   |-- run_regression_suite.py
|   `-- train.py
|-- nlp/
|   |-- __init__.py
|   `-- negation.py
|-- utils/
|   |-- __init__.py
|   |-- biobert_embedder.py
|   |-- clinical_case_features.py
|   |-- clinical_scope_guard.py
|   |-- curated_medical_knowledge.py
|   |-- ddxplus_decoder.py
|   |-- evidence_policy.py
|   |-- fuzzy_symptom_matcher.py
|   |-- grounded_generator.py
|   |-- language_detector.py
|   |-- medical_synonyms.py
|   |-- multilingual_normalizer.py
|   |-- ollama_client.py
|   |-- preprocessor.py
|   |-- red_flag_rules.py
|   |-- response_summarizer.py
|   `-- severity_engine.py
|-- saved_models/
|-- audits/
|-- reports/
|-- venv/
|-- .agents/
|-- .codex/
`-- .git/
```

Folders such as `.git/`, `.agents/`, `.codex/`, `venv/`, and `__pycache__/`
are local infrastructure and are not part of the app runtime.

## Runtime API

`server.py` exposes these routes:

| Route | Method | Used by | Purpose |
|---|---|---|---|
| `/` | GET | Browser | Redirects to `/frontend/index.html` |
| `/frontend/<path>` | GET | Browser | Serves static frontend files |
| `/predict` | POST | Compatibility | Dense symptom prediction |
| `/api/predict` | POST | Frontend | Dense symptom prediction |
| `/search` | POST | Compatibility | Dense similar-case search |
| `/api/search` | POST | Frontend | Dense similar-case search |
| `/chat` | POST | Compatibility | HealthBot message endpoint |
| `/api/chat` | POST | Frontend | HealthBot message endpoint |
| `/api/reset_chat` | POST | Frontend | Reset the current HealthBot session |

Typical prediction request:

```json
{
  "symptoms": "high fever severe headache joint pain nausea",
  "age": 25,
  "sex": "F",
  "top_k": 5
}
```

Typical prediction response includes:

```text
ok
message
explanation
explanation_source
predictions
similar_cases
normalization
red_flags
model
```

## Disease Predictor Flow

1. User enters natural symptom text in the browser.
2. `frontend/assets/js/app.js` posts JSON to `/api/predict`.
3. `server.py` normalizes text and checks rule-based red flags.
4. Exact DDXPlus aliases and curated source-grounded aliases are detected from
   the text.
5. Alias evidence meanings and curated canonical symptom terms are appended to
   the query for better semantic
   matching.
6. `sentence-transformers/all-MiniLM-L6-v2` encodes the expanded query.
7. The query embedding is compared with cached case embeddings using cosine
   similarity.
8. The nearest unique pathologies are ranked.
9. Missing-label scope guards check patterns such as gynecologic oncology and
   urinary infection presentations that are not covered by the local DDXPlus
   labels.
10. A short explanation is generated:
   - Local Ollama formatter if enabled and verified.
   - OpenAI `gpt-4o-mini` if `OPENAI_API_KEY` is set.
   - Otherwise deterministic safe text.
11. The frontend displays explanation, safety status, ranked conditions, and
    debug JSON.

## Similarity Search Flow

Similarity Search uses the same dense retrieval backend as Disease Predictor.
It is dataset similarity search over local DDXPlus cases. It is not RAG and it
does not retrieve external medical documents.

## HealthBot Flow

`chatbot/bot.py` implements a multi-turn chatbot:

1. Detect greeting, reset, thanks, question, or symptom text.
2. Normalize English, Hinglish, Marathi, and Romanized Marathi symptom wording.
3. Check rule-based red flags first when enabled.
4. Extract slots such as symptoms, duration, severity, age group, and focus
   symptom.
5. Apply curated scope-gap checks for known missing coverage areas.
6. Infer DDXPlus evidence codes when possible.
7. Ask follow-up questions using `utils/evidence_policy.py` when more
   information is needed.
8. Run dense DDXPlus case retrieval through `utils/dense_retrieval.py`.
9. Assess differential severity.
10. Format the response through deterministic templates or optional local
   Ollama formatting.

HealthBot is intentionally conservative. When evidence is weak, it asks for
more detail or gives a low-confidence answer rather than inventing a diagnosis.

## Data

| File | Purpose |
|---|---|
| `data/train.csv` | DDXPlus training split |
| `data/validate.csv` | DDXPlus validation split |
| `data/test.csv` | DDXPlus test split |
| `data/release_evidences.json` | Official evidence code metadata |
| `data/release_conditions.json` | Official condition metadata |
| `data/evidence_bridge_eval.json` | Labeled examples for text-to-evidence evaluation |
| `data/curated_medical_knowledge.json` | Small source-grounded supplement for aliases, red flags, and missing-label scope guards |
| `data/DDXPLUS_README.md` | Local dataset notes |
| `data/disease_cards/README.md` | Placeholder/notes for disease-card content |

Structured training contract:

```text
AGE + SEX + INITIAL_EVIDENCE + EVIDENCES -> PATHOLOGY
```

`DIFFERENTIAL_DIAGNOSIS` is excluded from training features because it already
contains candidate conditions and would leak target information. It is kept as
reference metadata for similar-case display.

## Model And Artifacts

Training entry point:

```powershell
python -m model.train
```

Current saved metadata:

| Item | Value |
|---|---|
| Dataset mode | `structured_clinical_evidence_v1` |
| Trained at | `2026-06-20T11:14:43Z` |
| Train rows used | `200001` |
| Validate rows used | `49999` |
| Test rows used | `49999` |
| Search index rows | `99990` |
| Number of classes | `49` |
| Selected model | `sgd_log_loss` |
| Test accuracy | `0.996279925598512` |
| Test macro F1 | `0.9955925162130601` |
| Test weighted F1 | `0.9962302776278879` |
| Test top-3 accuracy | `1.0` |
| Test top-5 accuracy | `1.0` |

These metrics are for the structured synthetic DDXPlus split. They are not
real-world clinical accuracy.

Saved artifacts:

| File | Purpose |
|---|---|
| `saved_models/disease_classifier.pkl` | Selected structured classifier used by `model/predictor.py` |
| `saved_models/tfidf_vectorizer.pkl` | Structured clinical feature vectorizer |
| `saved_models/label_encoder.pkl` | PATHOLOGY label encoder |
| `saved_models/tfidf_matrix.pkl` | Legacy TF-IDF similarity matrix |
| `saved_models/search_cases.pkl` | Local case metadata used by dense retrieval and legacy search |
| `saved_models/dense_case_embeddings.npz` | Cached MiniLM embeddings for browser predictor/search |
| `saved_models/dense_case_embeddings_meta.json` | Dense cache metadata |
| `saved_models/model_metadata.json` | Training metadata |
| `saved_models/model_comparison.csv` | Candidate model validation metrics |
| `saved_models/test_metrics.csv` | Final test metrics |
| `saved_models/classification_report.csv` | Class-level report |
| `saved_models/confusion_matrix.png` | Confusion matrix image |
| `saved_models/biobert_alias_index.npz` | Cached BioBERT alias embeddings |

Current dense cache metadata:

| Item | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Case count | `19141` |
| Source | `saved_models/search_cases.pkl` |
| Selection strategy | `stratified_by_condition` |

The dense index is intentionally smaller than the full 99,990-case search
source for local interactive speed. Increase `DENSE_INDEX_ROWS` only when you
are willing to rebuild a larger embedding cache.

## Current `.env` Settings

| Setting | Current value |
|---|---|
| `MODEL_PATH` | `saved_models/disease_classifier.pkl` |
| `VECTORIZER_PATH` | `saved_models/tfidf_vectorizer.pkl` |
| `ENCODER_PATH` | `saved_models/label_encoder.pkl` |
| `EMBEDDINGS_PATH` | `saved_models/tfidf_matrix.pkl` |
| `TRAIN_DATA_PATH` | `data/train.csv` |
| `VALIDATE_DATA_PATH` | `data/validate.csv` |
| `TEST_DATA_PATH` | `data/test.csv` |
| `TOP_K_RESULTS` | `5` |
| `TRAIN_SAMPLE_ROWS` | `200000` |
| `SEARCH_INDEX_ROWS` | `100000` |
| `TRAIN_RANDOM_STATE` | `42` |
| `MODEL_METADATA_PATH` | `saved_models/model_metadata.json` |
| `SEARCH_CASES_PATH` | `saved_models/search_cases.pkl` |
| `OLLAMA_ENABLED` | `True` |
| `OLLAMA_MODEL` | `phi3:mini` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_TIMEOUT` | `30` |
| `USE_OLLAMA_RESPONSE_FORMATTER` | `True` |
| `BIOBERT_ENABLED` | `False` |
| `BIOBERT_MODEL_NAME` | `dmis-lab/biobert-base-cased-v1.1` |
| `BIOBERT_MIN_SIMILARITY` | `0.84` |
| `BIOBERT_TOP_K_ALIASES` | `2` |
| `BIOBERT_LOCAL_FILES_ONLY` | `True` |
| `BIOBERT_ALIAS_INDEX_PATH` | `saved_models/biobert_alias_index.npz` |
| `DENSE_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` |
| `DENSE_INDEX_PATH` | `saved_models/dense_case_embeddings.npz` |
| `DENSE_INDEX_META_PATH` | `saved_models/dense_case_embeddings_meta.json` |
| `DENSE_INDEX_ROWS` | `20000` |
| `OPENAI_MODEL` | `gpt-4o-mini` |
| `CONFIDENCE_THRESHOLD` | `0.55` |
| `MAX_CLARIFICATION_TURNS` | `2` |
| `RED_FLAG_FIRST` | `True` |
| `SHOW_DEBUG_OUTPUT` | `True` |
| `INQUIRY_ENABLED` | `True` |
| `INQUIRY_MAX_TURNS` | `2` |
| `INQUIRY_CONFIDENCE_STOP` | `0.70` |
| `SEVERITY_EMERGENCY_THRESHOLD` | `0.08` |
| `SEVERITY_URGENT_THRESHOLD` | `0.15` |

Note: `server.py` imports `config.py`, so `.env` is loaded before dense runtime
settings are read.

## Validation And Audit Files

| File | Purpose |
|---|---|
| `model/run_regression_suite.py` | Fixed HealthBot regression scenarios |
| `model/evaluate_evidence_bridge.py` | Text-to-evidence bridge evaluation |
| `model/evaluate_multilingual.py` | Multilingual normalization/evidence checks |
| `model/evaluate_partial_evidence.py` | Partial evidence performance analysis |
| `model/audit_classifier.py` | Classifier cross-validation, ablation, and calibration audit |
| `model/capture_chatbot_transcripts.py` | Captures debug conversation transcripts |
| `audits/chatbot_transcripts_debug.json` | Saved chatbot debug transcripts |
| `audits/classifier_audit_summary.json` | Classifier audit summary |
| `audits/classifier_kfold_ablation_summary.csv` | Cross-validation/ablation summary |
| `audits/classifier_kfold_ablation_results.csv` | Detailed audit results |
| `audits/classifier_calibration_bins.csv` | Probability calibration bins |
| `audits/evidence_bridge_eval_summary.json` | Evidence bridge summary |
| `audits/evidence_bridge_eval_results.csv` | Evidence bridge case results |
| `audits/regression_suite_summary.json` | Regression suite output |
| `reports/partial_evidence_results.csv` | Partial evidence results |
| `reports/partial_evidence_summary.csv` | Partial evidence summary |
| `reports/partial_evidence_curve.png` | Partial evidence curve |

## Run Commands

Open PowerShell:

```powershell
cd "C:\Users\15dha\OneDrive\Desktop\healthcare_nlp_assistant"
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train or retrain the structured classifier:

```powershell
python -m model.train
```

Run validation checks:

```powershell
python -m py_compile server.py
python -m model.run_regression_suite
python -m model.evaluate_evidence_bridge
python -m model.evaluate_multilingual
```

Run the app:

```powershell
python server.py
```

Open:

```text
http://127.0.0.1:8090/frontend/index.html
```

## Known Limitations

- The app can only rank conditions that exist in the local DDXPlus condition
  labels or case index.
- The curated supplement improves aliases, red flags, and scope-gap warnings
  without downloading a new dataset and without changing the UI.
- Dense embeddings improve synonym and typo robustness, but they do not create
  missing disease classes.
- The current official DDXPlus condition metadata in this project does not
  include common urinary labels such as UTI, cystitis, kidney infection, or
  renal stone. Urinary symptom examples may therefore map to the nearest
  available DDXPlus condition instead of the expected real-world disease.
- The current official DDXPlus condition metadata also does not include cervical
  cancer, endometrial cancer, or many gynecologic condition labels. The scope
  guard warns the user instead of treating a nearest DDXPlus label as clinically
  reliable for those patterns.
- Structured test metrics are high because the model is evaluated on synthetic
  structured DDXPlus evidence, not free-form real clinical conversations.
- OpenAI and Ollama wording must remain grounded in the model payload and
  red-flag rules. They should not be used to invent diagnoses.

## Removed UI Stack

The project no longer uses Gradio as the active app layer.

Removed/retired from the UI path:

- `app.py`
- `run_app.ps1`
- Old single-file dashboard HTML
- Gradio runtime dependency
- Gradio launcher/log flow

## Documentation Files

| File | Purpose |
|---|---|
| `README.md` | Full project overview, setup, runtime behavior, models, artifacts, and limitations |
| `PROJECT_FLOW_ARCHITECTURE.md` | Vertical Mermaid diagrams and detailed execution flow |
