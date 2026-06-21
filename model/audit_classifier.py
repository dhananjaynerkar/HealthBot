"""
Classifier audit: stratified k-fold, feature ablation, and calibration.

This script is read-only with respect to production artifacts. It writes audit
outputs under audits/ and does not replace saved_models/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TRAIN_DATA_PATH, TRAIN_RANDOM_STATE, TRAIN_SAMPLE_ROWS  # noqa: E402
from model.train import build_vectorizer, probability_scores, stratified_sample, top_k_accuracy  # noqa: E402
from utils.clinical_case_features import (  # noqa: E402
    REQUIRED_COLUMNS,
    build_case_feature_text,
    evidence_codes,
    row_to_feature_text,
)


FEATURE_MODES = ("full", "no_evidences", "evidences_only")


def _feature_text(row, mode: str) -> str:
    if mode == "full":
        return row_to_feature_text(row)
    if mode == "no_evidences":
        return build_case_feature_text(
            age=row["AGE"],
            sex=row["SEX"],
            evidences=[],
            initial_evidence=row["INITIAL_EVIDENCE"],
        )
    if mode == "evidences_only":
        return build_case_feature_text(
            age=None,
            sex=None,
            evidences=evidence_codes(row["EVIDENCES"]),
            initial_evidence=None,
        )
    raise ValueError(f"Unknown feature mode: {mode}")


def _model(random_state: int) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=1e-5,
        l1_ratio=0.05,
        class_weight="balanced",
        max_iter=60,
        tol=1e-3,
        random_state=random_state,
        n_jobs=-1,
    )


def _calibration_rows(y_true, y_pred, confidence) -> list[dict]:
    bins = [
        ("low_<0.30", 0.0, 0.30),
        ("medium_0.30_to_0.60", 0.30, 0.60),
        ("high_>=0.60", 0.60, 1.01),
    ]
    rows = []
    correct = (y_true == y_pred)
    for name, lo, hi in bins:
        mask = (confidence >= lo) & (confidence < hi)
        count = int(mask.sum())
        rows.append({
            "confidence_bin": name,
            "count": count,
            "accuracy": float(correct[mask].mean()) if count else None,
            "mean_confidence": float(confidence[mask].mean()) if count else None,
        })
    return rows


def run_audit(sample_rows: int, folds: int, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(TRAIN_DATA_PATH)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {sorted(missing)}")

    sampled = stratified_sample(raw, sample_rows, "classifier-audit")
    sampled = sampled.reset_index(drop=True)
    encoder = LabelEncoder()
    y = encoder.fit_transform(sampled["PATHOLOGY"].astype(str))

    all_rows = []
    calibration = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=TRAIN_RANDOM_STATE)

    for mode in FEATURE_MODES:
        print(f"\nFeature mode: {mode}")
        texts = np.array([_feature_text(row, mode) for _, row in sampled.iterrows()], dtype=object)
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(texts, y), 1):
            start = time.time()
            vectorizer = build_vectorizer()
            X_train = vectorizer.fit_transform(texts[train_idx])
            X_test = vectorizer.transform(texts[test_idx])
            clf = _model(TRAIN_RANDOM_STATE + fold_idx)
            clf.fit(X_train, y[train_idx])
            y_pred = clf.predict(X_test)
            proba = probability_scores(clf, X_test)
            confidence = proba.max(axis=1)
            metrics = {
                "feature_mode": mode,
                "fold": fold_idx,
                "rows_train": int(len(train_idx)),
                "rows_test": int(len(test_idx)),
                "accuracy": float(accuracy_score(y[test_idx], y_pred)),
                "macro_f1": float(f1_score(y[test_idx], y_pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(y[test_idx], y_pred, average="weighted", zero_division=0)),
                "top3_accuracy": top_k_accuracy(y[test_idx], proba, clf.classes_, 3),
                "top5_accuracy": top_k_accuracy(y[test_idx], proba, clf.classes_, 5),
                "elapsed_sec": round(time.time() - start, 2),
            }
            print(
                f"  fold {fold_idx}: acc={metrics['accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f} top5={metrics['top5_accuracy']:.4f}"
            )
            all_rows.append(metrics)
            for row in _calibration_rows(y[test_idx], y_pred, confidence):
                row.update({"feature_mode": mode, "fold": fold_idx})
                calibration.append(row)

    results = pd.DataFrame(all_rows)
    calibration_df = pd.DataFrame(calibration)
    grouped = results.groupby("feature_mode").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        weighted_f1_mean=("weighted_f1", "mean"),
        top3_mean=("top3_accuracy", "mean"),
        top5_mean=("top5_accuracy", "mean"),
    ).reset_index()

    results.to_csv(output_dir / "classifier_kfold_ablation_results.csv", index=False)
    calibration_df.to_csv(output_dir / "classifier_calibration_bins.csv", index=False)
    grouped.to_csv(output_dir / "classifier_kfold_ablation_summary.csv", index=False)

    summary = {
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "sample_rows_requested": sample_rows,
        "sample_rows_used": int(len(sampled)),
        "folds": folds,
        "classes": int(len(encoder.classes_)),
        "feature_modes": list(FEATURE_MODES),
        "outputs": [
            "classifier_kfold_ablation_results.csv",
            "classifier_calibration_bins.csv",
            "classifier_kfold_ablation_summary.csv",
        ],
        "summary": grouped.to_dict(orient="records"),
    }
    (output_dir / "classifier_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-rows", type=int, default=TRAIN_SAMPLE_ROWS or 200000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("audits"))
    args = parser.parse_args()
    summary = run_audit(args.sample_rows, args.folds, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
