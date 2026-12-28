"""Optimize contract risk classifiers using validation data."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import hstack
from scipy.special import expit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

from .data_prep import load_splits
from .labels import LABELS
from .metrics import labels_matrix


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)

log = logging.getLogger(__name__)

SEED = 42


def validate_dataset(splits):
    required = {
        "train": 9241,
        "validation": 1418,
        "test": 1341,
    }

    contract_ids = {}

    for name, expected in required.items():
        if name not in splits:
            raise ValueError(f"Missing split: {name}")

        df = splits[name]

        if len(df) != expected:
            raise ValueError(
                f"Expected {expected} samples in {name}, "
                f"received {len(df)}"
            )

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name}")

        if df["contract_id"].isna().any():
            raise ValueError(f"Missing contract IDs in {name}")

        contract_ids[name] = set(
            df["contract_id"].astype(str)
        )

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        if contract_ids[first] & contract_ids[second]:
            raise ValueError(
                f"Contract overlap between {first} and {second}"
            )

    log.info("Dataset verification passed")


def build_features(train_text, validation_text):
    log.info("Building word-level TF-IDF features")

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100_000,
        min_df=2,
        max_df=0.98,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )

    word_train = word_vectorizer.fit_transform(train_text)

    word_val = word_vectorizer.transform(validation_text)

    log.info(
        "Word vocabulary size: %d",
        word_train.shape[1],
    )

    log.info("Building character-level TF-IDF features")

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=75_000,
        min_df=3,
        max_df=0.98,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )

    char_train = char_vectorizer.fit_transform(train_text)

    char_val = char_vectorizer.transform(validation_text)

    log.info(
        "Character vocabulary size: %d",
        char_train.shape[1],
    )

    combined_train = hstack(
        [
            word_train,
            char_train * 0.6,
        ],
        format="csr",
    )

    combined_val = hstack(
        [
            word_val,
            char_val * 0.6,
        ],
        format="csr",
    )

    log.info(
        "Combined feature count: %d",
        combined_train.shape[1],
    )

    return {
        "word": (word_train, word_val),
        "character": (char_train, char_val),
        "combined": (combined_train, combined_val),
    }


def fit_classifier(
    x_train,
    y_train,
    x_val,
    model_type,
    c_value,
):
    scores = np.zeros(
        (x_val.shape[0], len(LABELS)),
        dtype=np.float64,
    )

    for i, label in enumerate(LABELS):
        target = y_train[:, i]

        if len(np.unique(target)) < 2:
            raise ValueError(
                f"Insufficient training classes for {label}"
            )

        if model_type == "logistic_regression":
            model = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=SEED,
            )

            model.fit(x_train, target)

            scores[:, i] = model.predict_proba(
                x_val
            )[:, 1]

        elif model_type == "linear_svm":
            model = LinearSVC(
                C=c_value,
                class_weight="balanced",
                max_iter=5000,
                dual=True,
                random_state=SEED,
            )

            model.fit(x_train, target)

            margins = model.decision_function(x_val)

            # Map margins into a bounded score range.
            # These are not calibrated probabilities.
            scores[:, i] = expit(margins)

        else:
            raise ValueError(
                f"Unknown classifier: {model_type}"
            )

    return scores


def calculate_metrics(y_true, scores, thresholds=0.5):
    predictions = (
        scores >= np.asarray(thresholds)
    ).astype(int)

    return {
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "micro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="micro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "map_macro": float(
            average_precision_score(
                y_true,
                scores,
                average="macro",
            )
        ),
        "subset_accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "false_positives": int(
            np.sum(
                (predictions == 1) & (y_true == 0)
            )
        ),
        "false_negatives": int(
            np.sum(
                (predictions == 0) & (y_true == 1)
            )
        ),
    }


def optimize_thresholds(y_true, scores):
    thresholds = np.full(
        len(LABELS),
        0.5,
        dtype=float,
    )

    candidates = np.round(
        np.arange(0.15, 0.91, 0.05),
        2,
    )

    for i, label in enumerate(LABELS):
        actual = y_true[:, i]

        if actual.sum() < 10:
            continue

        best_threshold = 0.5

        best_score = f1_score(
            actual,
            scores[:, i] >= 0.5,
            zero_division=0,
        )

        for threshold in candidates:
            predictions = (
                scores[:, i] >= threshold
            ).astype(int)

            score = f1_score(
                actual,
                predictions,
                zero_division=0,
            )

            if score > best_score:
                best_score = score
                best_threshold = float(threshold)

        thresholds[i] = best_threshold

    return thresholds


def category_metrics(y_true, scores, thresholds):
    predictions = (
        scores >= np.asarray(thresholds)
    ).astype(int)

    rows = []

    for i, label in enumerate(LABELS):
        actual = y_true[:, i]
        predicted = predictions[:, i]

        rows.append(
            {
                "label": label,
                "precision": float(
                    precision_score(
                        actual,
                        predicted,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        actual,
                        predicted,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        actual,
                        predicted,
                        zero_division=0,
                    )
                ),
                "support": int(actual.sum()),
                "false_positives": int(
                    np.sum(
                        (actual == 0) & (predicted == 1)
                    )
                ),
                "false_negatives": int(
                    np.sum(
                        (actual == 1) & (predicted == 0)
                    )
                ),
                "threshold": float(thresholds[i]),
            }
        )

    return rows


def write_report(results, best, output_dir):
    lines = [
        "# Contract Risk Classifier Optimization",
        "",
        "## Dataset",
        "",
        "- Total samples: 12,000",
        "- Training samples: 9,241",
        "- Validation samples: 1,418",
        "- Reserved test samples: 1,341",
        "- Risk categories: 10",
        "",
        "## Validation model comparison",
        "",
        "| Features | Classifier | C | Macro F1 | "
        "Micro F1 | mAP | Tuned Macro F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    ordered = sorted(
        results,
        key=lambda row: row["default"]["macro_f1"],
        reverse=True,
    )

    for row in ordered:
        default = row["default"]
        tuned = row["tuned"]

        lines.append(
            f"| {row['features']} "
            f"| {row['classifier']} "
            f"| {row['C']} "
            f"| {default['macro_f1']:.4f} "
            f"| {default['micro_f1']:.4f} "
            f"| {default['map_macro']:.4f} "
            f"| {tuned['macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Selected model",
            "",
            f"- Features: {best['features']}",
            f"- Classifier: {best['classifier']}",
            f"- C: {best['C']}",
            "",
            "## Validation metrics",
            "",
            "| Metric | Default | Tuned |",
            "|---|---:|---:|",
        ]
    )

    metrics = [
        ("Macro F1", "macro_f1"),
        ("Micro F1", "micro_f1"),
        ("Weighted F1", "weighted_f1"),
        ("Macro precision", "precision_macro"),
        ("Macro recall", "recall_macro"),
        ("Mean average precision", "map_macro"),
        ("Subset accuracy", "subset_accuracy"),
    ]

    for title, key in metrics:
        lines.append(
            f"| {title} "
            f"| {best['default'][key]:.4f} "
            f"| {best['tuned'][key]:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Validation results by category",
            "",
            "| Category | Precision | Recall | F1 | "
            "Support | Threshold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for row in best["per_category"]:
        lines.append(
            f"| {row['label']} "
            f"| {row['precision']:.4f} "
            f"| {row['recall']:.4f} "
            f"| {row['f1']:.4f} "
            f"| {row['support']} "
            f"| {row['threshold']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Evaluation method",
            "",
            "- Features fitted on training data only.",
            "- Models fitted on training data only.",
            "- Model selected using default-threshold validation Macro F1.",
            "- Thresholds optimized on validation data.",
            "- Tuned validation scores may be optimistic.",
            "- No test predictions were used during optimization.",
            "",
        ]
    )

    report = "\n".join(lines)

    (output_dir / "optimization_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print(report)


def run_optimization(data_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(data_dir)

    validate_dataset(splits)

    train = splits["train"]
    validation = splits["validation"]

    y_train = labels_matrix(train)
    y_val = labels_matrix(validation)

    features = build_features(
        train["text"].tolist(),
        validation["text"].tolist(),
    )

    experiments = {
        "logistic_regression": [1.0, 4.0, 10.0],
        "linear_svm": [0.5, 1.0, 2.0],
    }

    results = []
    best = None
    best_scores = None

    total_experiments = len(features) * sum(
        len(values)
        for values in experiments.values()
    )

    completed = 0

    for feature_name, matrices in features.items():
        x_train, x_val = matrices

        for classifier, c_values in experiments.items():
            for c_value in c_values:
                completed += 1

                log.info(
                    "Experiment %d/%d: %s, %s, C=%s",
                    completed,
                    total_experiments,
                    feature_name,
                    classifier,
                    c_value,
                )

                scores = fit_classifier(
                    x_train,
                    y_train,
                    x_val,
                    classifier,
                    c_value,
                )

                default_metrics = calculate_metrics(
                    y_val,
                    scores,
                )

                thresholds = optimize_thresholds(
                    y_val,
                    scores,
                )

                tuned_metrics = calculate_metrics(
                    y_val,
                    scores,
                    thresholds,
                )

                result = {
                    "features": feature_name,
                    "classifier": classifier,
                    "C": c_value,
                    "default": default_metrics,
                    "tuned": tuned_metrics,
                    "thresholds": thresholds.tolist(),
                }

                results.append(result)

                log.info(
                    "Default Macro F1: %.4f | "
                    "Tuned Macro F1: %.4f",
                    default_metrics["macro_f1"],
                    tuned_metrics["macro_f1"],
                )

                if (
                    best is None
                    or default_metrics["macro_f1"]
                    > best["default"]["macro_f1"]
                ):
                    best = dict(result)

                    best["per_category"] = category_metrics(
                        y_val,
                        scores,
                        thresholds,
                    )

                    best_scores = scores.copy()

    if best is None or best_scores is None:
        raise RuntimeError("No experiments completed.")

    report_data = {
        "training_samples": len(train),
        "validation_samples": len(validation),
        "total_experiments": total_experiments,
        "labels": list(LABELS),
        "best_model": best,
        "experiments": results,
        "selection_metric": "default_validation_macro_f1",
        "seed": SEED,
    }

    (output_dir / "optimization_results.json").write_text(
        json.dumps(
            report_data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    (output_dir / "best_model_config.json").write_text(
        json.dumps(best, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        y_true=y_val,
        scores=best_scores,
        thresholds=np.asarray(best["thresholds"]),
        labels=np.asarray(LABELS, dtype=str),
        contract_ids=np.asarray(
            validation["contract_id"].astype(str),
            dtype=str,
        ),
        row_ids=validation["row_id"].to_numpy(),
    )

    comparison = []

    for result in results:
        comparison.append(
            {
                "features": result["features"],
                "classifier": result["classifier"],
                "C": result["C"],
                "macro_f1": result["default"]["macro_f1"],
                "micro_f1": result["default"]["micro_f1"],
                "map_macro": result["default"]["map_macro"],
                "tuned_macro_f1": result["tuned"]["macro_f1"],
            }
        )

    pd.DataFrame(comparison).sort_values(
        "macro_f1",
        ascending=False,
    ).to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    write_report(results, best, output_dir)

    log.info("Optimization completed successfully")
    log.info("Results saved to %s", output_dir)

    return report_data


def main():
    parser = argparse.ArgumentParser(
        description="Optimize contract risk classifiers"
    )

    parser.add_argument(
        "--data-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--output-dir",
        default="results/optimization",
    )

    args = parser.parse_args()

    run_optimization(
        args.data_dir,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
