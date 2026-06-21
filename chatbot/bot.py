"""
chatbot/bot.py
──────────────
Rule-aware multilingual symptom-checker chatbot.

New flow:
Greeting
→ detect language
→ normalize symptoms
→ check red flags
→ collect a few missing clinical slots
→ predict disease/category with supervised ML
→ format with local Ollama if enabled
→ fallback to deterministic template summarizer

Important:
Qwen/Ollama is not used as a diagnosis engine. The ML classifier produces the
prediction data. Red-flag triage is rule-based. Ollama only formats structured
output into safe language.
"""

import re
from typing import Dict, List, Tuple

from config import (
    CONFIDENCE_THRESHOLD,
    INQUIRY_CONFIDENCE_STOP,
    INQUIRY_ENABLED,
    INQUIRY_MAX_TURNS,
    MAX_CLARIFICATION_TURNS,
    RED_FLAG_FIRST,
    SEVERITY_EMERGENCY_THRESHOLD,
    SEVERITY_URGENT_THRESHOLD,
)
from utils.ddxplus_decoder import decode_evidence, parse_age_sex_from_text
from utils.dense_retrieval import dense_case_search
from utils.evidence_policy import suggest_next_evidence_question
from utils.clinical_scope_guard import detect_unsupported_clinical_pattern
from utils.multilingual_normalizer import normalize_symptoms
from utils.ollama_client import format_with_ollama
from utils.red_flag_rules import detect_red_flags
from utils.response_summarizer import summarize_response
from utils.severity_engine import assess_differential_severity


STATE_GREETING = "greeting"
STATE_COLLECTING = "collecting"
STATE_DONE = "done"


_GREETING = (
    "Hello! I am **HealthBot**, a local non-RAG healthcare assistant.\n\n"
    "You can describe symptoms in English, Hinglish, Marathi, or Romanized "
    "Marathi. I can help normalize symptoms, check red flags, and show ML model "
    "predictions.\n\n"
    "This is not a medical diagnosis. Type `reset` anytime to start over."
)

_RESET_TRIGGERS = {"reset", "clear", "start over", "restart", "new", "exit", "quit"}
_GREETING_WORDS = {"hi", "hello", "hey", "namaste", "नमस्कार"}
_THANKS_WORDS = {"thanks", "thank you", "thx", "ok thanks", "okay thanks"}
_HELP_HINT = (
    "You can type your symptoms in one sentence, for example: "
    "`I have burning urination for 2 days with lower back pain`."
)
_QUESTION_PREFIXES = (
    "what",
    "why",
    "how",
    "when",
    "where",
    "can",
    "could",
    "should",
    "do",
    "does",
    "did",
    "is",
    "are",
    "will",
    "would",
    "which",
    "who",
    "explain",
)
_SLOT_HINTS = {
    "main_symptoms": "Please describe the main symptoms in one sentence, such as `burning urination with lower back pain`.",
    "duration": "You can answer like `2 days`, `since yesterday`, or `for 1 week`.",
    "focus_symptom": "You can answer with one symptom, such as `fever`, `headache`, `back pain`, or `cough`.",
    "severity": "You can answer like `mild`, `moderate`, `severe`, or a pain score such as `8/10`.",
    "age_group": "You can answer like `child`, `adult`, `elderly`, or give the age such as `45 years old`.",
}
_DURATION_NEEDS_UNIT = "NEEDS_UNIT"
_SYMPTOM_SIGNAL_TERMS = {
    "fever", "cough", "pain", "ache", "headache", "chest", "breath", "breathing",
    "vomiting", "vomit", "nausea", "dizzy", "dizziness", "rash", "itching",
    "tired", "fatigue", "fatigued", "weak", "weakness",
    "swelling", "urine", "urination", "stomach", "abdominal", "back", "throat",
    "bleeding", "vaginal", "discharge", "pelvic", "menopause", "postmenopausal",
    "flank", "groin", "dysuria", "renal", "weight loss",
    "bukhar", "khansi", "dard", "sar dard", "saans", "ulti", "chakkar",
    "taap", "dokedukhi", "dok dukhi", "khokla", "potdukhi", "pot dukhi",
    "chatit", "dukhane", "shwas", "kamar", "jalan", "peshab", "laghvi",
    "ताप", "डोकेदुखी", "खोकला", "पोटदुखी", "छातीत", "श्वास", "उलटी", "चक्कर",
    "दुख", "खाज", "पुरळ", "लघवी", "जळजळ",
}
_UNCLEAR_OR_PROFANE_TERMS = {"fuck", "shit", "wtf", "nonsense"}


def _is_reset(msg: str) -> bool:
    return msg.strip().lower() in _RESET_TRIGGERS


def _is_greeting_only(msg: str) -> bool:
    cleaned = re.sub(r"[^a-zA-Z\u0900-\u097F ]", " ", msg).strip().lower()
    return cleaned in _GREETING_WORDS


def _is_thanks_only(msg: str) -> bool:
    cleaned = re.sub(r"[^a-zA-Z\u0900-\u097F ]", " ", msg).strip().lower()
    return cleaned in _THANKS_WORDS


def _looks_like_question(msg: str) -> bool:
    text = (msg or "").strip().lower()
    if not text:
        return False
    if "?" in text:
        return True
    return any(text.startswith(prefix + " ") for prefix in _QUESTION_PREFIXES)


def extract_age(text: str) -> int | None:
    age, _ = parse_age_sex_from_text(text)
    if age is not None:
        return age
    match = re.fullmatch(r"\s*(\d{1,3})(?:\.\d+)?\s*", str(text or ""))
    if not match:
        return None
    candidate = int(match.group(1))
    if 1 <= candidate <= 120:
        return candidate
    return None


def contains_symptom_signal(text: str) -> bool:
    lower = str(text or "").lower()
    return any(term in lower for term in _SYMPTOM_SIGNAL_TERMS)


def is_age_only_message(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    if extract_age(raw) is None or contains_symptom_signal(raw):
        return False
    demographic_pattern = re.compile(
        r"^\s*(?:my\s+)?age\s*(?:is|=|:)?\s*\d{1,3}(?:\.\d+)?\s*$"
        r"|^\s*(?:i\s*am|im|i'm)\s*\d{1,3}(?:\.\d+)?(?:\s*(?:years?|yrs?|yo)(?:\s*old)?)?\s*$"
        r"|^\s*\d{1,3}(?:\.\d+)?\s*(?:years?|yrs?|yo)\s*old\s*$",
        re.IGNORECASE,
    )
    return bool(demographic_pattern.match(raw))


def extract_duration(text: str) -> str | None:
    raw = str(text or "").strip()
    if re.fullmatch(r"\d{1,3}", raw):
        return _DURATION_NEEDS_UNIT
    normalized = raw.lower()
    patterns = [
        r"\b\d+\s*(?:minute|minutes|min|hour|hours|hr|hrs|day|days|week|weeks|month|months|year|years)\b",
        r"\b(?:since|from)\s+(?:yesterday|today|this morning|morning|last night|tonight|last week|last month)\b",
        r"\b(?:for|from)\s+\d+\s*(?:minute|minutes|min|hour|hours|hr|hrs|day|days|week|weeks|month|months|year|years)\b",
        r"\bfrom\s+(?:last night|yesterday|morning|last week|last month)\b",
        r"\b(?:few|couple of)\s+(?:minutes|hours|days|weeks|months|years)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _extract_duration(text: str) -> str | None:
    duration = extract_duration(text)
    if duration == _DURATION_NEEDS_UNIT:
        return None
    return duration


def _extract_severity(text: str) -> str | None:
    lower = text.lower()
    if any(word in lower for word in ["mild", "हलका", "halka"]):
        return "mild"
    if any(word in lower for word in ["moderate", "medium", "मध्यम"]):
        return "moderate"
    if any(word in lower for word in ["severe", "तीव्र", "जास्त", "bahut", "khup"]):
        return "severe"

    scale_match = re.search(
        r"\b([1-9]|10)\s*(?:/10|out of 10)\b|\b(?:pain|severity|score)\s*(?:is|=|:)?\s*([1-9]|10)\b",
        lower,
    )
    if scale_match:
        score = int(scale_match.group(1) or scale_match.group(2))
        if score <= 3:
            return "mild"
        if score <= 6:
            return "moderate"
        return "severe"
    return None


def _age_group_from_age(age: int | None) -> str | None:
    if age is None:
        return None
    if age < 18:
        return "child"
    if age >= 65:
        return "elderly"
    return "adult"


def _standalone_age_reply(text: str) -> int | None:
    match = re.fullmatch(r"\s*(\d{1,3})(?:\.\d+)?\s*", str(text or ""))
    if not match:
        return None
    candidate = int(match.group(1))
    if 1 <= candidate <= 120:
        return candidate
    return None


def _slot_label(slot: str) -> str:
    labels = {
        "main_symptoms": "main symptoms",
        "duration": "symptom duration",
        "focus_symptom": "main concern",
        "severity": "symptom severity",
        "age_group": "age group",
    }
    return labels.get(slot, slot.replace("_", " "))


def _list_phrase(items: List[str]) -> str:
    clean = [str(item).strip() for item in items if str(item).strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} and {clean[1]}"
    return f"{', '.join(clean[:-1])}, and {clean[-1]}"


def _is_slot_only_answer(message: str, normalization: Dict) -> bool:
    if normalization.get("mapped_symptoms"):
        return False
    lower = message.lower()
    age, sex = parse_age_sex_from_text(message)
    has_slot_info = bool(_extract_duration(lower) or _extract_severity(lower) or age is not None or sex != "U")
    token_count = len(re.findall(r"[\u0900-\u097Fa-zA-Z0-9]+", message))
    return has_slot_info and token_count <= 6


def confidence_status(predictions: List[Dict]) -> str:
    if not predictions:
        return "unknown"
    confidence = float(predictions[0].get("confidence", 0.0))
    if confidence >= 0.60:
        return "high"
    if confidence >= CONFIDENCE_THRESHOLD:
        return "medium"
    return "low"


def should_return_red_flag_immediately(red_flag_result: Dict) -> bool:
    if not red_flag_result.get("has_red_flag"):
        return False
    matched = [str(flag).lower() for flag in red_flag_result.get("matched_flags", [])]
    chest_only = bool(matched) and all("chest pain" in flag for flag in matched)
    return red_flag_result.get("urgency_level") == "emergency" and not chest_only


def build_assessment_payload(
    original_text: str,
    predictions: List[Dict],
    normalization: Dict,
    red_flag_result: Dict,
    missing_info: List[str] | None = None,
    evidence_bridge: Dict | None = None,
    severity_result: Dict | None = None,
) -> Dict:
    mapped = normalization.get("mapped_symptoms", [])
    normalized_symptoms = [item.get("canonical", "") for item in mapped if item.get("canonical")]
    if not normalized_symptoms:
        normalized_symptoms = [normalization.get("normalized_text", original_text)]

    return {
        "original_text": original_text,
        "detected_language": normalization.get("detected_language", {}),
        "normalized_symptoms": list(dict.fromkeys(normalized_symptoms)),
        "normalized_text": normalization.get("normalized_text", original_text),
        "mapped_symptoms": mapped,
        "predictions": predictions,
        "red_flag_result": red_flag_result,
        "evidence_bridge": evidence_bridge or {},
        "severity_result": severity_result or {},
        "confidence_status": confidence_status(predictions),
        "missing_info": missing_info or [],
        "disclaimer": (
            "This tool is for educational information only and does not replace "
            "professional medical advice, diagnosis, or treatment."
        ),
    }


def format_assessment(payload: Dict) -> Tuple[str, str]:
    """Return (formatted_response, formatter_used)."""
    ollama_response = format_with_ollama(payload)
    if ollama_response:
        return ollama_response, "Ollama"
    return summarize_response(payload), "Template"


def assess_symptoms(
    symptoms_text: str,
    top_n: int = 5,
    missing_info: List[str] | None = None,
    use_formatter: bool = False,
) -> Dict:
    """Run the complete local non-RAG assessment pipeline."""
    normalization = normalize_symptoms(symptoms_text)
    red_flag_result = detect_red_flags(symptoms_text)
    age, sex = parse_age_sex_from_text(symptoms_text)
    normalized_text = normalization.get("normalized_text") or symptoms_text
    query_parts = [normalized_text.lower()]
    if age is not None:
        query_parts.insert(0, f"age {age}")
    if sex != "U":
        query_parts.insert(0, sex)
    query = " ".join(part for part in query_parts if part).strip()
    predictions = dense_case_search(query or symptoms_text, top_k=top_n)
    search_results = predictions[:3]
    query_evidence = []
    if predictions:
        query_evidence = [
            {"meaning": meaning, "match_type": "exact_alias"}
            for meaning in predictions[0].get("query_evidence", [])
        ]
    evidence_bridge = {
        "mode": "dense_natural_language_retrieval",
        "age": age,
        "sex": sex,
        "inferred_evidences": query_evidence,
        "message": "Natural-language text was matched directly with the dense DDXPlus case index.",
    }

    severity_result = assess_differential_severity(
        predictions,
        emergency_threshold=SEVERITY_EMERGENCY_THRESHOLD,
        urgent_threshold=SEVERITY_URGENT_THRESHOLD,
    )

    payload = build_assessment_payload(
        original_text=symptoms_text,
        predictions=predictions,
        normalization=normalization,
        red_flag_result=red_flag_result,
        missing_info=missing_info,
        evidence_bridge=evidence_bridge,
        severity_result=severity_result,
    )
    payload["scope_guard"] = detect_unsupported_clinical_pattern(symptoms_text)
    if use_formatter:
        formatted_response, formatter_used = format_assessment(payload)
    else:
        formatted_response, formatter_used = "", "Template"

    return {
        "normalization": normalization,
        "red_flag_result": red_flag_result,
        "predictions": predictions,
        "semantic_search": search_results,
        "evidence_bridge": evidence_bridge,
        "severity_result": severity_result,
        "payload": payload,
        "formatted_response": formatted_response,
        "formatter_used": formatter_used,
        "confidence_status": payload["confidence_status"],
    }


class ChatSession:
    """Conversation state for one browser/API user session."""

    def __init__(self):
        self.state = STATE_GREETING
        self.symptom_messages: List[str] = []
        self.clarification_turns = 0
        self.pending_slot: str | None = None
        self.pending_evidence_question: Dict | None = None
        self.asked_evidence_codes: set[str] = set()
        self.confirmed_evidence_codes: set[str] = set()
        self.denied_evidence_codes: set[str] = set()
        self.inquiry_turns = 0
        self.last_assessment: Dict | None = None
        self.age = None
        self.duration = None
        self.main_symptoms = []
        self.mapped_symptoms = []
        self.focus_symptom = None
        self.awaiting_duration = False
        self.awaiting_symptoms = True
        self.duration_unclear_count = 0
        self.slots = {
            "main_symptoms": [],
            "duration": None,
            "focus_symptom": None,
            "severity": None,
            "age_group": None,
            "age_years": None,
            "sex": None,
            "fever": None,
            "pain_location": None,
            "breathing_problem": None,
            "chronic_conditions": None,
            "medication_allergy": None,
            "red_flags": [],
            "language": None,
        }

    def reset(self):
        self.__init__()

    def _combined_text(self, message: str) -> str:
        return " ".join(self.symptom_messages + [message]).strip()

    def _context_summary(self) -> str:
        parts = []
        main_symptoms = self.slots.get("main_symptoms") or []
        if main_symptoms:
            parts.append(f"main symptoms: {_list_phrase(main_symptoms)}")
        if self.slots.get("duration"):
            parts.append(f"duration: {self.slots['duration']}")
        if self.slots.get("focus_symptom"):
            parts.append(f"main concern: {self.slots['focus_symptom']}")
        if self.slots.get("severity"):
            parts.append(f"severity: {self.slots['severity']}")
        if self.slots.get("age_years") is not None:
            parts.append(f"age: {self.slots['age_years']}")
        elif self.slots.get("age_group"):
            parts.append(f"age group: {self.slots['age_group']}")
        if self.slots.get("sex"):
            parts.append(f"sex: {self.slots['sex']}")
        return "; ".join(parts)

    def _assembled_case_text(self) -> str:
        segments: List[str] = []
        seen = set()
        for item in self.symptom_messages:
            text = str(item).strip()
            if text and text not in seen:
                segments.append(text)
                seen.add(text)

        main_symptoms = self.slots.get("main_symptoms") or []
        if main_symptoms:
            phrase = _list_phrase(main_symptoms)
            if phrase and phrase not in seen:
                segments.append(phrase)
                seen.add(phrase)

        if self.slots.get("duration"):
            segments.append(f"duration {self.slots['duration']}")
        if self.slots.get("focus_symptom"):
            segments.append(f"main concern {self.slots['focus_symptom']}")
        if self.slots.get("severity"):
            segments.append(f"severity {self.slots['severity']}")
        if self.slots.get("age_years") is not None:
            segments.append(f"age {self.slots['age_years']}")
        elif self.slots.get("age_group"):
            segments.append(self.slots["age_group"])
        if self.slots.get("sex"):
            segments.append(f"sex {self.slots['sex']}")
        for code in sorted(self.confirmed_evidence_codes):
            decoded = decode_evidence(code)
            segments.append(decoded.get("meaning", code))
        for code in sorted(self.denied_evidence_codes):
            decoded = decode_evidence(code)
            segments.append(f"no {decoded.get('question', decoded.get('meaning', code))}")
        return ". ".join(segment for segment in segments if segment).strip()

    def _severity_focus(self) -> str:
        if self.slots.get("focus_symptom"):
            return self.slots["focus_symptom"]
        main_symptoms = self.slots.get("main_symptoms") or []
        for symptom in main_symptoms:
            if "urination" in symptom or "urine" in symptom:
                return symptom
        if self.slots.get("pain_location"):
            return f"{self.slots['pain_location']} pain"
        if self.slots.get("breathing_problem"):
            return "breathing difficulty"
        if self.slots.get("fever"):
            return "fever"
        if main_symptoms:
            return main_symptoms[0]
        return "symptoms"

    def _should_collect_context(self) -> bool:
        if not self._slot_is_filled("main_symptoms"):
            return True
        if not self._slot_is_filled("duration"):
            return True
        if len(self.slots.get("main_symptoms") or []) >= 3 and not self._slot_is_filled("focus_symptom"):
            return True
        if not self._slot_is_filled("severity") and (
            self.slots["focus_symptom"]
            or self.slots["pain_location"]
            or self.slots["breathing_problem"]
            or self.slots["fever"]
        ):
            return True
        if self.clarification_turns >= 1 and not self._slot_is_filled("age_group"):
            return True
        return False

    def _pending_slot_prompt(self, slot: str) -> str:
        if slot == "main_symptoms":
            context = self._context_summary()
            if context:
                return f"I have noted {context}. What is the main symptom complaint you want me to focus on?"
            return "Please describe the main symptoms in one sentence."
        if slot == "duration":
            main_symptoms = self.slots.get("main_symptoms") or []
            if main_symptoms:
                return f"How long have you had {_list_phrase(main_symptoms)}?"
            return "How long have you had these symptoms?"
        if slot == "focus_symptom":
            main_symptoms = self.slots.get("main_symptoms") or []
            if len(main_symptoms) >= 3:
                return f"Which symptom is bothering you most right now: {_list_phrase(main_symptoms)}?"
            return "Which symptom is bothering you most right now?"
        if slot == "severity":
            focus = self._severity_focus()
            return f"How severe is the {focus} right now?"
        if slot == "age_group":
            if self.slots.get("age_years") is not None:
                return f"I captured age {self.slots['age_years']}. Is this for a child, adult, or elderly person?"
            return "Is this for a child, adult, or elderly person?"
        return "Could you share one more detail about your symptoms?"

    def _update_slots(self, message: str, normalization: Dict, red_flags: Dict) -> None:
        lower_msg = message.lower()
        normalized_text = normalization.get("normalized_text", "").lower()
        detected_language = normalization.get("detected_language", {})
        pending_slot = self.pending_slot

        self.slots["language"] = detected_language.get("language", "unknown")

        mapped = normalization.get("mapped_symptoms", [])
        symptoms = [item["canonical"] for item in mapped if item.get("canonical")]
        if symptoms:
            existing = self.slots["main_symptoms"] or []
            self.slots["main_symptoms"] = list(dict.fromkeys(existing + symptoms))
            self.main_symptoms = self.slots["main_symptoms"]
            self.mapped_symptoms = mapped
            self.awaiting_symptoms = False
            if pending_slot == "focus_symptom":
                self.slots["focus_symptom"] = symptoms[0]
                self.focus_symptom = symptoms[0]
        elif (
            normalized_text
            and not _looks_like_question(message)
            and len(re.findall(r"[\u0900-\u097Fa-zA-Z]+", message)) >= 3
            and not _is_slot_only_answer(message, normalization)
            and contains_symptom_signal(message)
        ):
            self.slots["main_symptoms"] = self.slots["main_symptoms"] or [normalized_text]
            self.main_symptoms = self.slots["main_symptoms"]
            self.awaiting_symptoms = False

        if pending_slot == "focus_symptom" and not self.slots.get("focus_symptom"):
            for symptom in self.slots.get("main_symptoms") or []:
                if symptom.lower() in lower_msg or lower_msg in symptom.lower():
                    self.slots["focus_symptom"] = symptom
                    self.focus_symptom = symptom
                    break

        duration = _extract_duration(lower_msg)
        if duration:
            self.slots["duration"] = duration
            self.duration = duration
            self.awaiting_duration = False
            self.duration_unclear_count = 0

        severity = _extract_severity(lower_msg)
        if severity:
            self.slots["severity"] = severity

        age, sex = parse_age_sex_from_text(message)
        if age is None and self.pending_slot == "age_group":
            age = _standalone_age_reply(message)
        if age is not None:
            self.age = age
            self.slots["age_years"] = age
            self.slots["age_group"] = _age_group_from_age(age)
        if sex != "U":
            self.slots["sex"] = sex

        if any(word in lower_msg for word in ["child", "baby", "infant", "kid", "लहान", "बाळ"]):
            self.slots["age_group"] = "child"
        elif any(word in lower_msg for word in ["elderly", "senior", "old age", "वृद्ध"]):
            self.slots["age_group"] = "elderly"
        elif any(word in lower_msg for word in ["adult", "वयस्क"]):
            self.slots["age_group"] = "adult"

        self.slots["fever"] = self.slots["fever"] or ("fever" in normalized_text)
        self.slots["breathing_problem"] = self.slots["breathing_problem"] or any(
            phrase in normalized_text for phrase in ["difficulty breathing", "shortness of breath"]
        )

        for location in ["chest", "abdominal", "stomach", "head", "joint", "body", "back", "lower back"]:
            if location in normalized_text or location in lower_msg or any(location in item for item in symptoms):
                self.slots["pain_location"] = location
                break

        if any(word in lower_msg for word in ["diabetes", "asthma", "hypertension", "bp", "thyroid"]):
            self.slots["chronic_conditions"] = "mentioned"

        if "allergy" in lower_msg or "allergic" in lower_msg:
            self.slots["medication_allergy"] = "mentioned"

        self.slots["red_flags"] = red_flags.get("matched_flags", [])

    def _slot_is_filled(self, slot: str) -> bool:
        value = self.slots.get(slot)
        if isinstance(value, list):
            return bool(value)
        return value is not None and value != ""

    def _missing_slots(self, require_age_group: bool = False) -> List[str]:
        missing = []
        if not self.slots["main_symptoms"]:
            missing.append("main_symptoms")
        if not self.slots["duration"]:
            missing.append("duration")
        if len(self.slots["main_symptoms"] or []) >= 3 and not self.slots["focus_symptom"]:
            missing.append("focus_symptom")
        if not self.slots["severity"] and (
            self.slots["focus_symptom"]
            or self.slots["pain_location"]
            or self.slots["breathing_problem"]
            or self.slots["fever"]
        ):
            missing.append("severity")
        if require_age_group and not self.slots["age_group"]:
            missing.append("age_group")
        return missing

    def _question_for_slot(self, slot: str) -> str:
        return self._pending_slot_prompt(slot)

    def _yes_no_answer(self, message: str) -> str | None:
        lower = message.lower().strip()
        if re.fullmatch(r"(yes|y|yeah|yep|ha|haan|हो|होय|true)", lower):
            return "yes"
        if re.fullmatch(r"(no|n|nope|nahi|nahin|नाही|false)", lower):
            return "no"
        if "not sure" in lower or "dont know" in lower or "don't know" in lower or "माहित नाही" in lower:
            return "unknown"
        return None

    def _current_evidence_codes(self, assessment: Dict | None = None) -> list[str]:
        rows = []
        if assessment:
            rows.extend(assessment.get("evidence_bridge", {}).get("inferred_evidences", []) or [])
        codes = [str(item.get("code", "")).upper() for item in rows if item.get("code")]
        codes.extend(self.confirmed_evidence_codes)
        return list(dict.fromkeys(codes))

    def _next_official_evidence_question(self, assessment: Dict) -> Dict:
        if not INQUIRY_ENABLED or self.inquiry_turns >= INQUIRY_MAX_TURNS:
            return {"available": False, "reason": "inquiry_disabled_or_turn_cap"}
        predictions = assessment.get("predictions", []) or []
        if predictions and float(predictions[0].get("confidence", 0.0) or 0.0) >= INQUIRY_CONFIDENCE_STOP:
            return {"available": False, "reason": "confidence_stop_reached"}
        asked = set(self.asked_evidence_codes) | set(self.denied_evidence_codes) | set(self.confirmed_evidence_codes)
        return suggest_next_evidence_question(
            predictions=predictions,
            known_evidence=self._current_evidence_codes(assessment),
            asked_evidence=asked,
        )

    def _slot_hint(self, slot: str) -> str:
        return _SLOT_HINTS.get(slot, "Please share one more detail.")

    def _message_should_extend_case_text(self, message: str, normalization: Dict) -> bool:
        if self.pending_slot == "focus_symptom":
            return False
        if normalization.get("mapped_symptoms"):
            return True
        if _looks_like_question(message) or _is_greeting_only(message) or _is_thanks_only(message):
            return False
        if _is_slot_only_answer(message, normalization):
            return False
        tokens = re.findall(r"[\u0900-\u097Fa-zA-Z]+", message)
        return len(tokens) >= 3 and contains_symptom_signal(message)

    def _next_detail_to_ask(self, low_confidence: bool) -> str | None:
        if not self._slot_is_filled("main_symptoms"):
            return "main_symptoms"
        if not low_confidence:
            return None
        if not self._slot_is_filled("duration"):
            return "duration"
        if len(self.slots.get("main_symptoms") or []) >= 3 and not self._slot_is_filled("focus_symptom"):
            return "focus_symptom"
        if not self._slot_is_filled("severity") and (
            self.slots["focus_symptom"]
            or self.slots["pain_location"]
            or self.slots["breathing_problem"]
            or self.slots["fever"]
        ):
            return "severity"
        if self.clarification_turns >= 1 and not self._slot_is_filled("age_group"):
            return "age_group"
        return None

    def _reply_for_question(self, user_msg: str) -> str | None:
        lower = user_msg.lower().strip()

        if any(phrase in lower for phrase in ["what can you do", "how to use", "help", "how should i ask"]):
            return (
                "I can take your symptoms in natural language, look for warning signs, "
                "and show the closest model matches from your local clinical dataset.\n\n"
                f"{_HELP_HINT}"
            )

        if any(phrase in lower for phrase in ["what detail", "what more", "what info", "what do you need"]):
            slot = self.pending_slot or self._next_detail_to_ask(low_confidence=True) or "main_symptoms"
            return (
                f"The most useful next detail is the **{_slot_label(slot)}**.\n\n"
                f"{self._question_for_slot(slot)}\n\n{self._slot_hint(slot)}"
            )

        if "confidence" in lower or "why low" in lower:
            return (
                "Low confidence usually means the current symptom pattern overlaps several conditions "
                "or there is not enough detail yet for the model to separate them clearly. "
                "Duration, severity, age, and a clearer symptom description usually help."
            )

        if any(phrase in lower for phrase in ["what do you think", "what could it be", "possible condition", "what is it"]):
            if self.last_assessment:
                missing = self._missing_slots(require_age_group=False)
                return self._chat_assessment_reply(self.last_assessment, missing, include_reset_hint=False)
            if self.symptom_messages:
                combined_text = " ".join(self.symptom_messages).strip()
                assessment = assess_symptoms(combined_text, top_n=5, missing_info=self._missing_slots())
                self.last_assessment = assessment
                return self._chat_assessment_reply(assessment, self._missing_slots(), include_reset_hint=False)
            return f"I can help with that once you share the symptoms first.\n\n{_HELP_HINT}"

        return None

    def _chat_assessment_reply(
        self,
        assessment: Dict,
        missing: List[str],
        include_reset_hint: bool = True,
    ) -> str:
        predictions = assessment.get("predictions", [])
        top = predictions[0] if predictions else {}
        red_flag = assessment.get("red_flag_result", {}) or {}
        confidence = assessment.get("confidence_status", "unknown")
        scope_guard = assessment.get("payload", {}).get("scope_guard", {}) or {}
        if scope_guard.get("active"):
            lines = [scope_guard.get("message", "This symptom pattern is outside the local model scope.")]
            if predictions:
                top3 = ", ".join(
                    f"{item.get('disease', 'Unknown')} ({item.get('confidence_pct', 'n/a')})"
                    for item in predictions[:3]
                )
                missing_conditions = scope_guard.get("missing_conditions") or []
                if missing_conditions:
                    missing_text = _list_phrase(missing_conditions)
                    gap_reason = f"because {missing_text} are absent from the dataset"
                else:
                    gap_reason = "because key relevant conditions are absent from the dataset"
                lines.append(
                    "For transparency, the local dense retriever's nearest available labels were "
                    f"{top3}, but these should not be interpreted as the closest real-world diagnoses "
                    f"{gap_reason}."
                )
            if include_reset_hint:
                lines.append("Type `reset` if you want to start a new case.")
            return "\n\n".join(lines)
        if assessment.get("formatter_used") == "Ollama" and assessment.get("formatted_response"):
            lines = [assessment["formatted_response"]]
            if include_reset_hint:
                lines.append("Type `reset` if you want to start a new case.")
            return "\n\n".join(lines)
        lines: List[str] = []

        if red_flag.get("has_red_flag"):
            lines.append(red_flag.get("safety_message", "A warning sign was detected."))
        severity = assessment.get("severity_result", {}) or {}
        if severity.get("urgency_level") in {"urgent", "emergency"}:
            lines.append(severity.get("safety_message", "A severe candidate was detected in the model differential."))

        if predictions:
            top3 = ", ".join(
                f"{item.get('disease', 'Unknown')} ({item.get('confidence_pct', 'n/a')})"
                for item in predictions[:3]
            )
            alternatives = ", ".join(
                f"{item.get('disease', 'Unknown')} ({item.get('confidence_pct', 'n/a')})"
                for item in predictions[1:3]
            )
            symptom_phrase = _list_phrase(self.slots.get("main_symptoms") or [])
            symptom_intro = f"Based on your symptoms of {symptom_phrase}" if symptom_phrase else "Based on your symptoms"
            if confidence == "high":
                lines.append(
                    f"{symptom_intro}, I suggest you consider **{top.get('disease', 'Unknown')}** first "
                    f"as the strongest model-ranked possibility ({top.get('confidence_pct', 'n/a')})."
                )
            elif confidence == "medium":
                lines.append(
                    f"{symptom_intro}, I suggest you consider **{top.get('disease', 'Unknown')}** first "
                    f"among the model-ranked possibilities."
                    + (f" Other close matches are {alternatives}." if alternatives else "")
                )
                top_score = float(top.get("score") or top.get("confidence") or 0.0)
                if 0.55 <= top_score < 0.70:
                    lines.append(
                        "Note: my confidence is moderate -- please describe your symptoms in more detail for a better match."
                    )
            else:
                lines.append(
                    f"{symptom_intro}, consider **{top.get('disease', 'Unknown')}** first among the model-ranked possibilities. "
                    + (f"Other close matches are {alternatives}. " if alternatives else "")
                    + "Confidence is still low, so treat this as a rough suggestion rather than a diagnosis."
                )
        else:
            lines.append("I could not form a reliable model match from the current message.")

        if confidence == "low" and missing:
            next_slot = self._next_detail_to_ask(low_confidence=True)
            if next_slot:
                lines.append(
                    f"To refine it, the most useful next detail is the **{_slot_label(next_slot)}**. "
                    f"{self._slot_hint(next_slot)}"
                )
        elif not red_flag.get("has_red_flag"):
            lines.append(
                "No emergency red flag was detected from the current text, but this is still not a medical diagnosis."
            )

        if include_reset_hint:
            lines.append("Type `reset` if you want to start a new case.")

        return "\n\n".join(lines)

    def _slot_update_reply(self, changed_slots: List[str]) -> str:
        labels = ", ".join(_slot_label(slot) for slot in changed_slots)
        if self.last_assessment and self.last_assessment.get("predictions"):
            top = self.last_assessment["predictions"][0]
            next_slot = self._next_detail_to_ask(low_confidence=True)
            scope_guard = self.last_assessment.get("payload", {}).get("scope_guard", {}) or {}
            if next_slot and next_slot not in changed_slots and self._should_collect_context():
                self.pending_slot = next_slot
                self.awaiting_duration = next_slot == "duration"
                self.awaiting_symptoms = next_slot == "main_symptoms"
                if scope_guard.get("active"):
                    return (
                        f"Thanks, I noted the **{labels}**.\n\n"
                        + scope_guard.get("message", "This symptom pattern is outside the local model scope.")
                        + f"\n\nThe next useful detail is the **{_slot_label(next_slot)}**.\n\n"
                        + f"{self._question_for_slot(next_slot)}\n\n{self._slot_hint(next_slot)}"
                    )
                return (
                    f"Thanks, I noted the **{labels}**.\n\n"
                    f"The current top model match is **{top.get('disease', 'Unknown')}** "
                    f"({top.get('confidence_pct', 'n/a')}). The next most useful detail is the **{_slot_label(next_slot)}**.\n\n"
                    f"{self._question_for_slot(next_slot)}\n\n{self._slot_hint(next_slot)}"
                )
            return (
                f"Thanks, I noted the **{labels}**.\n\n"
                + self._chat_assessment_reply(
                    self.last_assessment,
                    self._missing_slots(require_age_group=False),
                    include_reset_hint=False,
                )
            )
        next_slot = self._next_detail_to_ask(low_confidence=True)
        if next_slot and next_slot not in changed_slots:
            self.pending_slot = next_slot
            self.awaiting_duration = next_slot == "duration"
            self.awaiting_symptoms = next_slot == "main_symptoms"
            return (
                f"Thanks, I noted the **{labels}**.\n\n"
                f"The next most useful detail is the **{_slot_label(next_slot)}**.\n\n"
                f"{self._question_for_slot(next_slot)}\n\n{self._slot_hint(next_slot)}"
            )
        return (
            f"Thanks, I noted the **{labels}**.\n\n"
            "You can add another symptom or ask `what do you think?` and I will summarize the current case."
        )

    def reply(self, user_msg: str) -> str:
        user_msg = (user_msg or "").strip()

        if not user_msg:
            return "Please type your symptoms so I can help."

        if _is_reset(user_msg):
            self.reset()
            return _GREETING

        if self.state == STATE_GREETING:
            self.state = STATE_COLLECTING
            if _is_greeting_only(user_msg):
                return _GREETING

        if _is_thanks_only(user_msg):
            return "You're welcome. Share more symptoms anytime and I will continue from here."

        if is_age_only_message(user_msg):
            age = extract_age(user_msg)
            self.age = age
            self.slots["age_years"] = age
            self.slots["age_group"] = _age_group_from_age(age)
            if not self._slot_is_filled("main_symptoms"):
                self.pending_slot = None
                self.awaiting_symptoms = True
                return f"Got it, your age is {age}. Please describe your symptoms."
            if self.pending_slot == "age_group":
                self.pending_slot = None
                return self._slot_update_reply(["age_group"])
            next_slot = self._next_detail_to_ask(low_confidence=True)
            if next_slot:
                self.pending_slot = next_slot
                self.awaiting_duration = next_slot == "duration"
                return (
                    f"Got it, your age is {age}.\n\n"
                    f"{self._question_for_slot(next_slot)}\n\n{self._slot_hint(next_slot)}"
                )
            return f"Got it, your age is {age}. You can add another symptom or ask `what do you think?`."

        if self.pending_slot == "duration":
            duration = extract_duration(user_msg)
            if duration == _DURATION_NEEDS_UNIT:
                return "Do you mean 3 days, 3 weeks, or 3 months? Please include the unit."
            if duration:
                self.slots["duration"] = duration
                self.duration = duration
                self.pending_slot = None
                self.awaiting_duration = False
                self.duration_unclear_count = 0
                return self._slot_update_reply(["duration"])
            if not contains_symptom_signal(user_msg):
                self.duration_unclear_count += 1
                if self.duration_unclear_count >= 2 and self.symptom_messages:
                    self.pending_slot = None
                    self.awaiting_duration = False
                    combined_text = self._assembled_case_text()
                    assessment = assess_symptoms(combined_text, top_n=5, missing_info=self._missing_slots())
                    self.last_assessment = assessment
                    return (
                        "I could not clearly capture duration, so I will continue with the details available.\n\n"
                        + self._chat_assessment_reply(assessment, self._missing_slots(), include_reset_hint=False)
                    )
                return (
                    "I could not understand that. Please answer with a duration like `3 days`, "
                    "`2 weeks`, `1 month`, or `since yesterday`."
                )

        if not contains_symptom_signal(user_msg) and any(term in user_msg.lower() for term in _UNCLEAR_OR_PROFANE_TERMS):
            return (
                "I could not understand that. Please describe your symptoms, for example "
                "fever, cough, headache, chest pain, or stomach pain."
            )

        if not contains_symptom_signal(user_msg) and extract_age(user_msg) is None and not _looks_like_question(user_msg):
            if not self._slot_is_filled("main_symptoms"):
                return (
                    "I could not understand that. Please describe your symptoms, for example "
                    "fever, cough, headache, chest pain, or stomach pain."
                )

        if self.pending_evidence_question:
            answer = self._yes_no_answer(user_msg)
            if answer:
                code = str(self.pending_evidence_question.get("evidence_code", "")).upper()
                self.asked_evidence_codes.add(code)
                if answer == "yes":
                    self.confirmed_evidence_codes.add(code)
                    noted = f"Thanks, I recorded **yes** for: {self.pending_evidence_question.get('question')}."
                elif answer == "no":
                    self.denied_evidence_codes.add(code)
                    noted = f"Thanks, I recorded **no** for: {self.pending_evidence_question.get('question')}."
                else:
                    noted = "Thanks, I recorded that you are not sure about that evidence."
                self.pending_evidence_question = None
                combined_text = self._assembled_case_text()
                assessment = assess_symptoms(combined_text, top_n=5, missing_info=self._missing_slots())
                self.last_assessment = assessment
                next_question = self._next_official_evidence_question(assessment)
                if next_question.get("available"):
                    self.pending_evidence_question = next_question
                    self.inquiry_turns += 1
                    return (
                        f"{noted}\n\n"
                        f"Current top match: **{assessment['predictions'][0].get('disease', 'Unknown')}** "
                        f"({assessment['predictions'][0].get('confidence_pct', 'n/a')}).\n\n"
                        f"Next official DDXPlus question:\n\n**{next_question['question']}**\n\n"
                        "Answer `yes`, `no`, or `not sure`."
                    )
                return noted + "\n\n" + self._chat_assessment_reply(assessment, self._missing_slots())

        question_reply = None
        msg_normalization = normalize_symptoms(user_msg)
        extends_case_text = self._message_should_extend_case_text(user_msg, msg_normalization)
        if _looks_like_question(user_msg) and not extends_case_text:
            question_reply = self._reply_for_question(user_msg)
        if question_reply:
            return question_reply

        msg_red_flags = detect_red_flags(user_msg)
        previous_slots = {
            "duration": self.slots["duration"],
            "focus_symptom": self.slots["focus_symptom"],
            "severity": self.slots["severity"],
            "age_group": self.slots["age_group"],
        }
        self._update_slots(user_msg, msg_normalization, msg_red_flags)
        changed_slots = [
            slot
            for slot, previous_value in previous_slots.items()
            if previous_value != self.slots[slot] and self._slot_is_filled(slot)
        ]

        if extends_case_text and user_msg not in self.symptom_messages:
            self.symptom_messages.append(user_msg)

        if self.pending_slot and not self._slot_is_filled(self.pending_slot):
            if self.clarification_turns >= MAX_CLARIFICATION_TURNS:
                unresolved_slot = self.pending_slot
                combined_text = self._assembled_case_text()
                if not combined_text:
                    return self._question_for_slot(unresolved_slot)
                assessment = assess_symptoms(combined_text, top_n=5, missing_info=self._missing_slots())
                self.last_assessment = assessment
                self.pending_slot = None
                return (
                    f"I still could not clearly capture the **{_slot_label(unresolved_slot)}**, "
                    "so I am giving the best answer from the details I already have.\n\n"
                    + self._chat_assessment_reply(assessment, self._missing_slots(), include_reset_hint=False)
                )
            self.clarification_turns += 1
            return (
                f"I could not understand the **{_slot_label(self.pending_slot)}** from that message.\n\n"
                f"{self._slot_hint(self.pending_slot)}"
            )
        self.pending_slot = None

        if not extends_case_text and changed_slots and self.symptom_messages:
            return self._slot_update_reply(changed_slots)

        if not extends_case_text and not changed_slots and not _looks_like_question(user_msg):
            if self.symptom_messages:
                return (
                    "I did not catch a clear new symptom or detail from that message.\n\n"
                    "You can tell me another symptom, or give details like `2 days`, `moderate`, or `45 years old`."
                )
            return f"I need the symptom details first.\n\n{_HELP_HINT}"

        combined_text = " ".join(self.symptom_messages).strip()
        combined_text = self._assembled_case_text() or combined_text
        if not combined_text:
            return f"I need the symptom details first.\n\n{_HELP_HINT}"

        combined_normalization = normalize_symptoms(combined_text)
        combined_red_flags = detect_red_flags(combined_text)

        normalized_text = combined_normalization.get("normalized_text", "")
        has_enough_symptoms = bool(self.slots["main_symptoms"]) and len(normalized_text.split()) >= 1
        if not has_enough_symptoms and self.clarification_turns < MAX_CLARIFICATION_TURNS:
            self.clarification_turns += 1
            self.pending_slot = "main_symptoms"
            self.awaiting_symptoms = True
            return self._question_for_slot("main_symptoms")

        preview_assessment = assess_symptoms(combined_text, top_n=5)
        self.last_assessment = preview_assessment
        preview_predictions = preview_assessment["predictions"]
        low_confidence = confidence_status(preview_predictions) == "low"
        missing = self._missing_slots(require_age_group=self.clarification_turns >= 1)
        preview_scope_guard = preview_assessment.get("payload", {}).get("scope_guard", {}) or {}

        if preview_scope_guard.get("active"):
            self.state = STATE_DONE
            return self._chat_assessment_reply(preview_assessment, missing)

        if RED_FLAG_FIRST and should_return_red_flag_immediately(combined_red_flags):
            self.last_assessment = preview_assessment
            self.state = STATE_DONE
            return self._chat_assessment_reply(preview_assessment, missing)

        next_slot = self._next_detail_to_ask(low_confidence=low_confidence or self._should_collect_context())
        if next_slot and self.clarification_turns < MAX_CLARIFICATION_TURNS and self._should_collect_context():
            self.clarification_turns += 1
            self.pending_slot = next_slot
            self.awaiting_duration = next_slot == "duration"
            self.awaiting_symptoms = next_slot == "main_symptoms"
            intro = "One more detail will improve the case."
            if combined_red_flags.get("has_red_flag"):
                intro = (
                    combined_red_flags.get("safety_message", "A warning sign was detected.")
                    + "\n\nI can still narrow the case better with one more detail."
                )
            elif low_confidence:
                intro = "The current model confidence is low, so one more detail may help."
            return f"{intro}\n\n**{self._question_for_slot(next_slot)}**\n\n{self._slot_hint(next_slot)}"

        assessment = assess_symptoms(combined_text, top_n=5, missing_info=missing)
        self.last_assessment = assessment
        next_question = self._next_official_evidence_question(assessment)
        if next_question.get("available"):
            self.pending_evidence_question = next_question
            self.asked_evidence_codes.add(str(next_question.get("evidence_code", "")).upper())
            self.inquiry_turns += 1
            return (
                self._chat_assessment_reply(assessment, missing, include_reset_hint=False)
                + "\n\nNext official DDXPlus question:\n\n"
                + f"**{next_question['question']}**\n\n"
                + "Answer `yes`, `no`, or `not sure`."
            )
        formatted_response, formatter_used = format_assessment(assessment["payload"])
        assessment["formatted_response"] = formatted_response
        assessment["formatter_used"] = formatter_used
        self.state = STATE_DONE
        return self._chat_assessment_reply(assessment, missing)
