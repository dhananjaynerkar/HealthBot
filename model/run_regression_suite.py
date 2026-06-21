"""
Fast regression suite for parser safety, evidence mapping, and HealthBot flow.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.bot import ChatSession  # noqa: E402
from model.evaluate_evidence_bridge import evaluate  # noqa: E402
from utils.ddxplus_decoder import infer_evidence_codes_from_text, parse_age_sex_from_text  # noqa: E402
from utils.red_flag_rules import detect_red_flags  # noqa: E402


PARSER_SAFETY_CASES = [
    {
        "text": "im dhaananjay nerkar, at night there is so much pain in my chest around 2 am",
        "expected_age": None,
        "expected_sex": "U",
    },
    {
        "text": "pain since 3 days at 2 pm",
        "expected_age": None,
        "expected_sex": "U",
    },
    {
        "text": "I have burning urination for 3 days at 2 pm",
        "expected_age": None,
        "expected_sex": "U",
    },
    {
        "text": "my age is 22",
        "expected_age": 22,
        "expected_sex": "U",
    },
    {
        "text": "my age is 22.34",
        "expected_age": 22,
        "expected_sex": "U",
    },
    {
        "text": "my age is 33",
        "expected_age": 33,
        "expected_sex": "U",
    },
    {
        "text": "I am 45 years old",
        "expected_age": 45,
        "expected_sex": "U",
    },
]


CHAT_FLOW_CASES = [
    {
        "id": "chest_pain_progressive_slots",
        "messages": ["I have chest pain", "2 days", "severe"],
        "assertions": [
            {"turn": 0, "contains": "How long have you had chest pain?"},
            {"turn": 1, "contains": "How severe is the chest pain right now?"},
            {"turn": 2, "contains": "age group"},
        ],
    },
    {
        "id": "urinary_case_progressive_slots",
        "messages": ["burning urination with lower back pain", "for 2 days", "moderate"],
        "assertions": [
            {"turn": 0, "contains": "How long have you had burning urination and lower back pain?"},
            {"turn": 1, "contains": "How severe is the"},
        ],
    },
    {
        "id": "generic_question_stays_fallback",
        "messages": ["what do you think?"],
        "assertions": [
            {"turn": 0, "contains": "share the symptoms first"},
        ],
    },
    {
        "id": "age_slot_accepts_natural_and_numeric_age",
        "messages": ["actually since yesterday i feel serious back pain", "severe", "my age is 22"],
        "assertions": [
            {"turn": 2, "contains": "I noted the **age group**"},
        ],
    },
    {
        "id": "age_slot_accepts_standalone_number",
        "messages": ["actually since yesterday i feel serious back pain", "severe", "23"],
        "assertions": [
            {"turn": 2, "contains": "I noted the **age group**"},
        ],
    },
    {
        "id": "age_only_does_not_become_symptom",
        "messages": ["my age is 33"],
        "assertions": [
            {"turn": 0, "contains": "Got it, your age is 33. Please describe your symptoms."},
        ],
    },
    {
        "id": "age_sentence_does_not_become_symptom",
        "messages": ["I am 45 years old"],
        "assertions": [
            {"turn": 0, "contains": "Got it, your age is 45. Please describe your symptoms."},
        ],
    },
    {
        "id": "bare_duration_number_needs_unit",
        "messages": ["I have fever and headache", "3"],
        "assertions": [
            {"turn": 0, "contains": "How long have you had"},
            {"turn": 1, "contains": "Do you mean 3 days, 3 weeks, or 3 months?"},
        ],
    },
    {
        "id": "valid_duration_is_stored",
        "messages": ["I have fever and headache", "3 days"],
        "assertions": [
            {"turn": 1, "contains": "I noted the **symptom duration**"},
        ],
    },
    {
        "id": "multi_symptom_chronological_flow",
        "messages": [
            "I have fever cough headache nausea vomiting",
            "3 days",
            "headache",
            "severe",
            "23",
        ],
        "assertions": [
            {"turn": 0, "contains": "How long have you had fever, cough, headache, nausea, and vomiting?"},
            {"turn": 1, "contains": "main concern"},
            {"turn": 2, "contains": "How severe is the headache right now?"},
            {"turn": 3, "contains": "age group"},
            {"turn": 4, "contains": "Based on your symptoms of fever, cough, headache, nausea, and vomiting"},
        ],
    },
    {
        "id": "one_word_symptom_flow",
        "messages": ["fever", "2 days", "mild"],
        "assertions": [
            {"turn": 0, "contains": "How long have you had fever?"},
            {"turn": 1, "contains": "How severe is the fever right now?"},
            {"turn": 2, "contains": "age group"},
        ],
    },
    {
        "id": "unclear_message_guides_user",
        "messages": ["what the fuck"],
        "assertions": [
            {"turn": 0, "contains": "I could not understand that. Please describe your symptoms"},
        ],
    },
]

NEGATION_CASES = [
    {
        "text": "I do not have chest pain, just headache",
        "blocked_codes": ["E_55_@_V_29"],
        "blocked_red_flags": ["chest pain"],
    },
    {
        "text": "No fever and no cough, only throat irritation",
        "blocked_codes": ["E_91", "E_201"],
        "blocked_red_flags": [],
    },
    {
        "text": "I am not sure if it is chest pain",
        "blocked_codes": ["E_55_@_V_29"],
        "blocked_red_flags": ["chest pain"],
    },
]


def _check_parser_safety() -> list[dict]:
    rows = []
    for case in PARSER_SAFETY_CASES:
        age, sex = parse_age_sex_from_text(case["text"])
        rows.append({
            "text": case["text"],
            "expected_age": case["expected_age"],
            "actual_age": age,
            "expected_sex": case["expected_sex"],
            "actual_sex": sex,
            "passed": age == case["expected_age"] and sex == case["expected_sex"],
        })
    return rows


def _check_chat_flows() -> list[dict]:
    rows = []
    for case in CHAT_FLOW_CASES:
        session = ChatSession()
        replies = [session.reply(message) for message in case["messages"]]
        for assertion in case["assertions"]:
            actual = replies[assertion["turn"]]
            rows.append({
                "case_id": case["id"],
                "turn": assertion["turn"],
                "expected_substring": assertion["contains"],
                "passed": assertion["contains"] in actual,
                "reply": actual,
            })
    return rows


def _check_generic_question_semantic_guard() -> dict:
    matches = infer_evidence_codes_from_text("what do you think?")
    return {
        "text": "what do you think?",
        "match_count": len(matches),
        "passed": len(matches) == 0,
    }


def _check_reset_clears_state() -> dict:
    session = ChatSession()
    session.reply("my age is 33")
    session.reply("I have fever and headache")
    session.reply("3 days")
    session.reply("reset")
    cleared = (
        session.age is None
        and session.duration is None
        and session.main_symptoms == []
        and session.mapped_symptoms == []
        and session.slots["age_years"] is None
        and session.slots["duration"] is None
        and session.slots["main_symptoms"] == []
        and session.symptom_messages == []
        and session.clarification_turns == 0
    )
    return {"passed": cleared}


def _check_negation() -> list[dict]:
    rows = []
    for case in NEGATION_CASES:
        codes = [item["code"] for item in infer_evidence_codes_from_text(case["text"])]
        red_flags = detect_red_flags(case["text"]).get("matched_flags", [])
        blocked_code_hit = sorted(set(codes) & set(case["blocked_codes"]))
        blocked_flag_hit = sorted(set(red_flags) & set(case["blocked_red_flags"]))
        rows.append({
            "text": case["text"],
            "predicted_codes": codes,
            "red_flags": red_flags,
            "blocked_code_hit": blocked_code_hit,
            "blocked_flag_hit": blocked_flag_hit,
            "passed": not blocked_code_hit and not blocked_flag_hit,
        })
    return rows


def main() -> None:
    output_dir = Path("audits")
    output_dir.mkdir(parents=True, exist_ok=True)

    parser_rows = _check_parser_safety()
    chat_rows = _check_chat_flows()
    generic_guard = _check_generic_question_semantic_guard()
    reset_check = _check_reset_clears_state()
    negation_rows = _check_negation()
    evidence_summary = evaluate(Path("data/evidence_bridge_eval.json"), output_dir)

    summary = {
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "parser_safety": parser_rows,
        "chat_flow": chat_rows,
        "negation": negation_rows,
        "generic_question_semantic_guard": generic_guard,
        "reset_clears_state": reset_check,
        "evidence_bridge_overall": evidence_summary["overall"],
        "passed": all(row["passed"] for row in parser_rows)
        and all(row["passed"] for row in chat_rows)
        and all(row["passed"] for row in negation_rows)
        and generic_guard["passed"]
        and reset_check["passed"]
        and evidence_summary["overall"]["precision"] == 1.0
        and evidence_summary["overall"]["recall"] == 1.0,
    }
    path = output_dir / "regression_suite_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(path), "passed": summary["passed"]}, indent=2))


if __name__ == "__main__":
    main()
