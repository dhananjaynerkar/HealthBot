"""
Evaluate natural-language symptom text to DDXPlus evidence-code mapping.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.ddxplus_decoder import decode_evidence, infer_evidence_codes_from_text  # noqa: E402


def _metrics(rows: list[dict]) -> dict:
    tp = fp = fn = 0
    for row in rows:
        expected = set(row["expected_codes"])
        predicted = set(row["predicted_codes"])
        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = sum(1 for row in rows if set(row["expected_codes"]) == set(row["predicted_codes"])) / len(rows)
    return {
        "cases": len(rows),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_set_match": exact,
    }


def evaluate(eval_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    rows = []
    by_language = defaultdict(list)

    for case in cases:
        inferred = infer_evidence_codes_from_text(case["text"])
        predicted = list(dict.fromkeys(item["code"] for item in inferred))
        expected = [str(code).upper() for code in case["expected_codes"]]
        missing = sorted(set(expected) - set(predicted))
        extra = sorted(set(predicted) - set(expected))
        row = {
            "id": case["id"],
            "language": case.get("language", "unknown"),
            "text": case["text"],
            "expected_codes": expected,
            "predicted_codes": predicted,
            "missing_codes": missing,
            "extra_codes": extra,
            "match_types": list(dict.fromkeys(item.get("match_type", "unknown") for item in inferred)),
            "predicted_meanings": [decode_evidence(code)["meaning"] for code in predicted],
            "passed_exact_set": set(expected) == set(predicted),
        }
        rows.append(row)
        by_language[row["language"]].append(row)

    flat = []
    for row in rows:
        flat.append({
            **row,
            "expected_codes": ", ".join(row["expected_codes"]),
            "predicted_codes": ", ".join(row["predicted_codes"]),
            "missing_codes": ", ".join(row["missing_codes"]),
            "extra_codes": ", ".join(row["extra_codes"]),
            "match_types": ", ".join(row["match_types"]),
            "predicted_meanings": " | ".join(row["predicted_meanings"]),
        })
    pd.DataFrame(flat).to_csv(output_dir / "evidence_bridge_eval_results.csv", index=False)

    summary = {
        "eval_file": str(eval_path),
        "overall": _metrics(rows),
        "by_language": {language: _metrics(items) for language, items in sorted(by_language.items())},
        "failed_cases": [
            {
                "id": row["id"],
                "text": row["text"],
                "expected_codes": row["expected_codes"],
                "predicted_codes": row["predicted_codes"],
                "missing_codes": row["missing_codes"],
                "extra_codes": row["extra_codes"],
            }
            for row in rows
            if not row["passed_exact_set"]
        ],
        "outputs": ["evidence_bridge_eval_results.csv", "evidence_bridge_eval_summary.json"],
    }
    (output_dir / "evidence_bridge_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", type=Path, default=Path("data/evidence_bridge_eval.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("audits"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.eval_file, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
