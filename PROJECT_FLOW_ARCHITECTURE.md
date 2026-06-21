# Project Flow Architecture

Last updated: 2026-06-21

This document describes the current Healthcare NLP Assistant architecture after
Gradio removal and the Flask/frontend split. All diagrams use vertical Mermaid
`flowchart TD` format for readability.

## System Overview

```mermaid
flowchart TD
    A["User"]
    A --> B["Browser"]
    B --> C["frontend/index.html"]
    C --> D["frontend/assets/css/styles.css"]
    C --> E["frontend/assets/js/app.js"]
    E --> F["Disease Predictor View"]
    E --> G["Similarity Search View"]
    E --> H["HealthBot Chat View"]
    E --> I["How It Works View"]
    F --> J["POST /api/predict"]
    G --> K["POST /api/search"]
    H --> L["POST /api/chat"]
    H --> M["POST /api/reset_chat"]
    J --> N["server.py Flask backend"]
    K --> N
    L --> N
    M --> N
```

## Runtime Components

```mermaid
flowchart TD
    A["server.py"]
    A --> B["Flask routes"]
    B --> C["/predict and /api/predict"]
    B --> D["/search and /api/search"]
    B --> E["/chat and /api/chat"]
    B --> F["/api/reset_chat"]
    B --> G["/frontend/<path>"]

    C --> H["Dense retrieval predictor"]
    D --> H
    H --> I["SentenceTransformer all-MiniLM-L6-v2"]
    I --> J["saved_models/dense_case_embeddings.npz"]
    J --> K["saved_models/search_cases.pkl"]

    E --> L["chatbot.bot.ChatSession"]
    L --> M["Conversation slot filling"]
    M --> N["Curated scope-gap checks"]
    N --> O["Dense retrieval predictor"]
    O --> P["SentenceTransformer all-MiniLM-L6-v2"]
```

## Current File Structure

```mermaid
flowchart TD
    A["healthcare_nlp_assistant"]
    A --> B["server.py"]
    A --> C["config.py"]
    A --> D["requirements.txt"]
    A --> E[".env"]
    A --> F["README.md"]
    A --> G["PROJECT_FLOW_ARCHITECTURE.md"]

    A --> H["frontend"]
    H --> I["index.html"]
    I --> J["assets/css/styles.css"]
    I --> K["assets/js/app.js"]

    A --> L["chatbot"]
    L --> M["bot.py"]

    A --> N["model"]
    N --> O["train.py"]
    N --> P["predictor.py"]
    N --> Q["audit and evaluation scripts"]

    A --> R["utils"]
    R --> S["ddxplus_decoder.py"]
    R --> T["clinical_case_features.py"]
    R --> U["evidence_policy.py"]
    R --> V["multilingual and synonym utilities"]
    R --> W["red_flag_rules.py"]
    R --> X["biobert_embedder.py"]
    R --> Y["curated_medical_knowledge.py"]
    R --> AJ["response and severity utilities"]

    A --> Z["data"]
    Z --> AA["DDXPlus CSV splits"]
    Z --> AB["release_evidences.json"]
    Z --> AC["release_conditions.json"]
    Z --> AK["curated_medical_knowledge.json"]

    A --> AD["saved_models"]
    AD --> AE["TF-IDF classifier artifacts"]
    AD --> AF["dense_case_embeddings.npz"]
    AD --> AG["search_cases.pkl"]

    A --> AH["audits"]
    A --> AI["reports"]
```

## Disease Predictor Flow

```mermaid
flowchart TD
    A["User enters symptoms, optional age, optional sex"]
    A --> B["Click Predict Disease"]
    B --> C["frontend/assets/js/app.js"]
    C --> D["POST /api/predict"]
    D --> E["server.py prediction_payload"]
    E --> F["normalize_symptoms"]
    F --> G["Curated symptom alias matching"]
    E --> H["detect_red_flags"]
    H --> I["Built-in red flags plus curated red flags"]
    E --> J["detect_unsupported_clinical_pattern"]
    J --> K["Curated scope-gap rules"]
    E --> L["dense_case_search"]
    L --> M["Exact DDXPlus alias matching"]
    M --> N["Decode alias evidence meanings"]
    N --> O["Expand query with evidence and curated terms"]
    O --> P["Encode with all-MiniLM-L6-v2"]
    P --> Q["Load or build dense case index"]
    Q --> R["Cosine similarity with util.cos_sim"]
    R --> S["Rank nearest unique pathologies"]
    S --> T["Generate clinical explanation"]
    T --> U["Ollama formatter if enabled and verified"]
    T --> V["OpenAI if API key exists"]
    T --> W["Deterministic fallback"]
    U --> X["Return JSON"]
    V --> X
    W --> X
    X --> Y["Frontend renders explanation, safety, predictions, debug JSON"]
```

## Dense Index Flow

```mermaid
flowchart TD
    A["First dense prediction/search request"]
    A --> B["Load saved_models/search_cases.pkl"]
    B --> C["Select DENSE_INDEX_ROWS cases"]
    C --> D["Selection strategy: stratified_by_condition"]
    D --> E["Format each case with condition and clinical evidence text"]
    E --> F["Encode cases with all-MiniLM-L6-v2"]
    F --> G["Save saved_models/dense_case_embeddings.npz"]
    G --> H["Save saved_models/dense_case_embeddings_meta.json"]
    H --> I["Later requests reuse cached embeddings"]
```

## Similarity Search Flow

```mermaid
flowchart TD
    A["User enters search query"]
    A --> B["Click Search Similar Cases"]
    B --> C["POST /api/search"]
    C --> D["server.py search_endpoint"]
    D --> E["prediction_payload"]
    E --> F["dense_case_search"]
    F --> G["Expanded query embedding"]
    G --> H["Cosine similarity against dense case embeddings"]
    H --> I["Rank similar dataset cases"]
    I --> J["Return results and explanation"]
    J --> K["Frontend renders Dense Similar Dataset Cases"]
```

Similarity Search is local dataset search. It is not RAG and does not retrieve
external medical documents.

## HealthBot Chat Flow

```mermaid
flowchart TD
    A["User sends chat message"]
    A --> B["frontend/assets/js/app.js"]
    B --> C["POST /api/chat"]
    C --> D["server.py chat_endpoint"]
    D --> E["Find or create ChatSession"]
    E --> F["chatbot.bot.ChatSession.reply"]
    F --> G["Detect reset, greeting, thanks, or question"]
    G --> H["Normalize multilingual symptom text"]
    H --> I["Apply curated symptom aliases"]
    I --> J["Check red flags"]
    J --> K["Built-in red flags plus curated red flags"]
    K --> L["Extract slots: duration, severity, age group, focus symptom"]
    L --> M["Curated scope-gap checks"]
    M --> N{"Missing-label scope gap?"}
    N -->|"Yes"| O["Return grounded scope warning with nearest labels for transparency"]
    N -->|"No"| P["Infer DDXPlus evidence codes when possible"]
    P --> Q["Suggest next evidence question if needed"]
    Q --> R["dense_case_search"]
    R --> S["SentenceTransformer all-MiniLM-L6-v2"]
    S --> T["Severity assessment"]
    T --> U["Response summarizer or optional Ollama formatter"]
    U --> V["Return bot reply"]
```

## Text To Evidence Flow

```mermaid
flowchart TD
    A["Human symptom text"]
    A --> B["utils.ddxplus_decoder"]
    B --> C["Direct evidence code parsing"]
    C --> D["Curated alias matching"]
    D --> E{"Exact evidence found?"}
    E -->|"Yes"| F["Return evidence codes and decoded meanings"]
    E -->|"No"| G{"BIOBERT_ENABLED?"}
    G -->|"No"| H["Return no evidence match"]
    G -->|"Yes"| I["utils.biobert_embedder semantic alias search"]
    I --> J["Similarity threshold and relevance filters"]
    J --> F
```

In the Flask dense predictor, only exact DDXPlus alias expansion is used for
speed. The heavier BioBERT fallback remains available for the HealthBot and
evaluation paths.

## Structured Training Flow

```mermaid
flowchart TD
    A["python -m model.train"]
    A --> B["Load .env through config.py"]
    B --> C["Read data/train.csv"]
    C --> D["Read data/validate.csv"]
    D --> E["Read data/test.csv"]
    E --> F["Validate required columns"]
    F --> G["Build structured feature text"]
    G --> H["AGE + SEX + INITIAL_EVIDENCE + EVIDENCES"]
    H --> I["Encode PATHOLOGY labels"]
    I --> J["Fit TF-IDF vectorizer"]
    J --> K["Train MultinomialNB"]
    J --> L["Train SGDClassifier log_loss"]
    K --> M["Compare validation metrics"]
    L --> M
    M --> N["Select model by configured metric"]
    N --> O["Evaluate on test split"]
    O --> P["Save classifier, vectorizer, encoder"]
    P --> Q["Save reports and search_cases.pkl"]
```

Training contract:

```text
AGE + SEX + INITIAL_EVIDENCE + EVIDENCES -> PATHOLOGY
```

`DIFFERENTIAL_DIAGNOSIS` is excluded from training features to avoid target
leakage.

## Red Flag And Safety Flow

```mermaid
flowchart TD
    A["Raw user symptom text"]
    A --> B["utils.red_flag_rules.detect_red_flags"]
    B --> C["Built-in red-flag patterns"]
    B --> D["Curated red-flag patterns"]
    C --> E{"Emergency phrase or risky combination?"}
    D --> E
    E -->|"Yes"| F["Return urgent or emergency safety message"]
    E -->|"No"| G["Return routine safety message"]
    F --> H["Frontend or chatbot displays safety warning"]
    G --> H
```

Safety rules are deterministic and separate from LLM wording.

## Curated Knowledge Flow

```mermaid
flowchart TD
    A["data/curated_medical_knowledge.json"]
    A --> B["utils.curated_medical_knowledge"]
    B --> C["curated_symptom_alias_map"]
    B --> D["curated_red_flag_patterns"]
    B --> E["detect_curated_scope_gap"]
    C --> F["utils.medical_synonyms"]
    F --> G["normalize_symptoms"]
    C --> H["dense_case_search query expansion"]
    D --> I["detect_red_flags"]
    E --> J["utils.clinical_scope_guard"]
    J --> K["server.py prediction_payload"]
    J --> L["chatbot.bot.ChatSession"]
```

The curated file is intentionally small. It improves aliases and missing-label
warnings without downloading a new dataset, retraining the model, or changing
the UI.

## Explanation Flow

```mermaid
flowchart TD
    A["Prediction payload"]
    A --> B["Top dense match"]
    A --> C["Red flag result"]
    B --> D["generate_clinical_explanation"]
    C --> D
    D --> E{"Ollama enabled and verified?"}
    E -->|"Yes"| F["Local Ollama model rewrites structured facts"]
    E -->|"No"| G{"OPENAI_API_KEY exists?"}
    G -->|"Yes"| H["OpenAI gpt-4o-mini formats 3 to 4 safe sentences"]
    G -->|"No"| I["Deterministic template explanation"]
    F --> J["explanation key in JSON"]
    H --> J
    I --> J
```

Ollama and OpenAI are optional. They should only paraphrase structured facts and
must not add new diagnoses, treatments, or claims.

## Theme Flow

```mermaid
flowchart TD
    A["User clicks theme toggle"]
    A --> B["app.js toggles data-theme"]
    B --> C["CSS variables update colors"]
    C --> D["Theme saved in localStorage"]
    D --> E["Reload preserves selected theme"]
```

## Validation Flow

```mermaid
flowchart TD
    A["Developer validates project"]
    A --> B["python -m py_compile server.py"]
    B --> C["python -m model.run_regression_suite"]
    C --> D["python -m model.evaluate_evidence_bridge"]
    D --> E["python -m model.evaluate_multilingual"]
    E --> F["Manual API smoke test /api/predict"]
    F --> G["Open frontend URL"]
```

## Run Flow

```mermaid
flowchart TD
    A["Open PowerShell"]
    A --> B["cd project folder"]
    B --> C["Activate venv"]
    C --> D["Install requirements if needed"]
    D --> E["Train or verify saved artifacts"]
    E --> F["Start server.py"]
    F --> G["Open localhost frontend URL"]
```

Commands:

```powershell
cd "C:\Users\15dha\OneDrive\Desktop\healthcare_nlp_assistant"
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python server.py
```

Open:

```text
http://127.0.0.1:8090/frontend/index.html
```

## Architecture Notes

- Browser Disease Predictor, Similarity Search, and HealthBot use dense MiniLM
  retrieval.
- HealthBot adds deterministic conversation state, slot filling, red flags, and
  curated missing-label scope guards.
- The project does not use RAG.
- The project does not call an external medical knowledge API.
- OpenAI and Ollama are optional communication layers only.
- Dataset label coverage limits output quality. If a condition label is absent,
  the system can only return the closest available DDXPlus label.
