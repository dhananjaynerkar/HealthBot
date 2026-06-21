"""
Evaluate the classifier under partial evidence.

This simulates the interactive setting by revealing only 1, 2, 3, 5, 8, or 15
evidence items from each test row, then computing DDXPlus-style metrics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TEST_DATA_PATH, TRAIN_RANDOM_STATE  # noqa: E402
from eval.ddxplus_metrics import differential_metrics, evidence_metrics, gtpa_at_k  # noqa: E402
from model.predictor import predict_case  # noqa: E402
from utils.clinical_case_features import evidence_codes, parse_differential_diagnosis  # noqa: E402


REVEAL_COUNTS = [1, 2, 3, 5, 8, 15]


def _sample_evidence(codes: list[str], count: int, seed: int) -> list[str]:
    if len(codes) <= count:
        return codes
    series = pd.Series(codes)
    return series.sample(n=count, random_state=seed).tolist()


def evaluate(sample_rows: int, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TEST_DATA_PATH)
    if sample_rows and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=TRAIN_RANDOM_STATE).reset_index(drop=True)

    rows = []
    for reveal_count in REVEAL_COUNTS:
        for idx, row in df.iterrows():
            gold_evidence = evidence_codes(row["EVIDENCES"])
            acquired = _sample_evidence(gold_evidence, reveal_count, TRAIN_RANDOM_STATE + idx + reveal_count)
            if not acquired:
                continue
            predictions = predict_case(row["AGE"], row["SEX"], acquired, acquired[0], top_n=5)
            predicted_conditions = [item.get("pathology") or item.get("disease") for item in predictions]
            gold_ddx = [
                item["condition"]
                for item in parse_differential_diagnosis(row.get("DIFFERENTIAL_DIAGNOSIS", ""), limit=5)
            ]
            metrics = {
                "revealed_evidence": reveal_count,
                "GTPA@1": gtpa_at_k(row["PATHOLOGY"], predicted_conditions, 1),
                "GTPA@3": gtpa_at_k(row["PATHOLOGY"], predicted_conditions, 3),
                "GTPA@5": gtpa_at_k(row["PATHOLOGY"], predicted_conditions, 5),
            }
            metrics.update(differential_metrics(gold_ddx, predicted_conditions, k=5))
            metrics.update(evidence_metrics(gold_evidence, acquired))
            rows.append(metrics)

    result = pd.DataFrame(rows)
    summary = result.groupby("revealed_evidence").mean(numeric_only=True).reset_index()
    result.to_csv(output_dir / "partial_evidence_results.csv", index=False)
    summary.to_csv(output_dir / "partial_evidence_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(summary["revealed_evidence"], summary["GTPA@1"], marker="o", label="GTPA@1")
    ax.plot(summary["revealed_evidence"], summary["GTPA@3"], marker="o", label="GTPA@3")
    ax.plot(summary["revealed_evidence"], summary["DDF1@5"], marker="o", label="DDF1@5")
    ax.set_xlabel("Revealed evidence items")
    ax.set_ylabel("Score")
    ax.set_title("Partial Evidence Curve")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "partial_evidence_curve.png", dpi=150)
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-rows", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    print(evaluate(args.sample_rows, args.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
