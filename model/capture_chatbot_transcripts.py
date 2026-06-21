"""
Capture real chatbot transcripts with debug payloads.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.bot import ChatSession, assess_symptoms  # noqa: E402
from config import SHOW_DEBUG_OUTPUT  # noqa: E402


DEFAULT_CONVERSATIONS = [
    {
        "id": "generic_no_evidence",
        "messages": ["ww", "what do you think?"],
    },
    {
        "id": "urinary_back_pain",
        "messages": ["I feel lower back pain and longer time for urine", "2 days", "severe"],
    },
    {
        "id": "chest_pain_time_not_age",
        "messages": ["im dhaananjay nerkar, at night there is so much pain in my chest around 2 am"],
    },
]


def capture(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    transcripts = []
    for conversation in DEFAULT_CONVERSATIONS:
        session = ChatSession()
        turns = []
        for message in conversation["messages"]:
            reply = session.reply(message)
            debug = assess_symptoms(" ".join(session.symptom_messages) or message, top_n=5)
            turns.append({
                "user": message,
                "bot": reply,
                "debug_json": debug,
            })
        transcripts.append({
            "id": conversation["id"],
            "messages": conversation["messages"],
            "turns": turns,
        })

    payload = {
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "show_debug_output_config": SHOW_DEBUG_OUTPUT,
        "transcripts": transcripts,
    }
    path = output_dir / "chatbot_transcripts_debug.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("audits"))
    args = parser.parse_args()
    result = capture(args.output_dir)
    print(json.dumps({
        "output": str(args.output_dir / "chatbot_transcripts_debug.json"),
        "show_debug_output_config": result["show_debug_output_config"],
        "conversation_count": len(result["transcripts"]),
    }, indent=2))


if __name__ == "__main__":
    main()
