"""Evaluate a three-model ensemble for contract risk classification."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

from .data_prep import load_splits
from .evaluate import predict_split
from .inference import ContractRiskAnalyzer
from .labels import LABELS
from .metrics import labels_matrix

from .optimize_classifier import (
    build_features,
    calculate_metrics,
    category_metrics,
    fit_classifier,
    optimize_thresholds,
    validate_dataset,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)

log = logging.getLogger(__name__)

SEED = 42


def generate_weights():
    """Generate all weight combinations in increments of 0.10."""

    combinations = []

    for lr in range(11):
        for svm in range(11 - lr):
            lora = 10 - lr - svm

            combinations.append(
                (
                    lr / 10,
                    svm / 10,
                    lora / 10,
                )
            )

    return combinations


def combine_scores(scores, weights):
    """Combine model scores using a weighted average."""

    weights = np.asarray(weights, dtype=float)

    if len(weights) != 3:
        raise ValueError("Three model weights are required.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to one.")

    if np.any(weights < 0):
        raise ValueError("Weights cannot be negative.")

    return (
        weights[0] * scores["logistic"]
        + weights[1] * scores["svm"]
        + weights[2] * scores["lora"]
    )


def validate_scores(scores, expected_shape):
    for name, values in scores.items():
        values = np.asarray(values)

        if values.shape != expected_shape:
            raise ValueError(
                f"Unexpected score shape for {name}: "
                f"{values.shape}"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid scores for {name}"
            )

        if np.any(values < 0) or np.any(values > 1):
            raise ValueError(
                f"Scores outside expected range for {name}"
            )


def select_weights(y_true, scores):
    """Select weights using default-threshold macro F1."""

    best_weights = None
    best_f1 = -1.0
    history = []

    for weights in generate_weights():
        combined = combine_scores(scores, weights)

        predictions = (
            combined >= 0.5
        ).astype(int)

        macro_f1 = float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        )

        micro_f1 = float(
            f1_score(
                y_true,
                predictions,
                average="micro",
                zero_division=0,
            )
        )

        history.append(
            {
                "logistic_weight": weights[0],
                "svm_weight": weights[1],
                "lora_weight": weights[2],
                "macro_f1": macro_f1,
                "micro_f1": micro_f1,
            }
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_weights = weights

    if best_weights is None:
        raise RuntimeError(
            "Unable to select ensemble weights."
        )

    return best_weights, history


def select_category_weights(y_true, scores):
    """Select model weights separately for each risk category."""

    selected = []

    for i, label in enumerate(LABELS):
        actual = y_true[:, i]

        best_score = -1.0
        best_weights = (0.4, 0.4, 0.2)

        if actual.sum() < 10:
            selected.append(best_weights)
            continue

        for weights in generate_weights():
            combined = (
                weights[0] * scores["logistic"][:, i]
                + weights[1] * scores["svm"][:, i]
                + weights[2] * scores["lora"][:, i]
            )

            predictions = combined >= 0.5

            score = f1_score(
                actual,
                predictions,
                zero_division=0,
            )

            if score > best_score:
                best_score = score
                best_weights = weights

        selected.append(best_weights)

    return np.asarray(selected, dtype=float)


def combine_category_scores(scores, weights):
    weights = np.asarray(weights, dtype=float)

    if weights.shape != (len(LABELS), 3):
        raise ValueError(
            "Invalid category weight dimensions."
        )

    if not np.allclose(weights.sum(axis=1), 1.0):
        raise ValueError(
            "Each category's weights must sum to one."
        )

    return (
        scores["logistic"] * weights[:, 0]
        + scores["svm"] * weights[:, 1]
        + scores["lora"] * weights[:, 2]
    )


def subset_scores(scores, indexes):
    return {
        name: values[indexes]
        for name, values in scores.items()
    }


def grouped_validation(y_true, scores, groups):
    """Evaluate weight and threshold selection on separate contracts."""

    splitter = GroupKFold(n_splits=5)

    methods = [
        "logistic_tuned",
        "svm_tuned",
        "lora_tuned",
        "global_default",
        "global_tuned",
        "category_default",
        "category_tuned",
    ]

    predictions = {
        name: np.zeros_like(y_true, dtype=int)
        for name in methods
    }

    fold_results = []

    for fold, (fit_idx, holdout_idx) in enumerate(
        splitter.split(y_true, groups=groups),
        start=1,
    ):
        log.info("Processing validation fold %d/5", fold)

        fit_groups = set(groups[fit_idx])
        holdout_groups = set(groups[holdout_idx])

        if fit_groups & holdout_groups:
            raise ValueError(
                "Contract overlap detected between folds."
            )

        fit_scores = subset_scores(scores, fit_idx)
        holdout_scores = subset_scores(scores, holdout_idx)

        y_fit = y_true[fit_idx]

        for model in ("logistic", "svm", "lora"):
            thresholds = optimize_thresholds(
                y_fit,
                fit_scores[model],
            )

            predictions[f"{model}_tuned"][holdout_idx] = (
                holdout_scores[model] >= thresholds
            ).astype(int)

        global_weights, _ = select_weights(
            y_fit,
            fit_scores,
        )

        global_fit = combine_scores(
            fit_scores,
            global_weights,
        )

        global_holdout = combine_scores(
            holdout_scores,
            global_weights,
        )

        global_thresholds = optimize_thresholds(
            y_fit,
            global_fit,
        )

        predictions["global_default"][holdout_idx] = (
            global_holdout >= 0.5
        ).astype(int)

        predictions["global_tuned"][holdout_idx] = (
            global_holdout >= global_thresholds
        ).astype(int)

        category_weights = select_category_weights(
            y_fit,
            fit_scores,
        )

        category_fit = combine_category_scores(
            fit_scores,
            category_weights,
        )

        category_holdout = combine_category_scores(
            holdout_scores,
            category_weights,
        )

        category_thresholds = optimize_thresholds(
            y_fit,
            category_fit,
        )

        predictions["category_default"][holdout_idx] = (
            category_holdout >= 0.5
        ).astype(int)

        predictions["category_tuned"][holdout_idx] = (
            category_holdout >= category_thresholds
        ).astype(int)

        fold_results.append(
            {
                "fold": fold,
                "selection_contracts": len(fit_groups),
                "holdout_contracts": len(holdout_groups),
                "holdout_samples": len(holdout_idx),
                "global_weights": list(global_weights),
            }
        )

    results = {}

    for name, predicted in predictions.items():
        results[name] = {
            "macro_f1": float(
                f1_score(
                    y_true,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "micro_f1": float(
                f1_score(
                    y_true,
                    predicted,
                    average="micro",
                    zero_division=0,
                )
            ),
            "precision_macro": float(
                precision_score(
                    y_true,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "false_positives": int(
                np.sum(
                    (predicted == 1) & (y_true == 0)
                )
            ),
            "false_negatives": int(
                np.sum(
                    (predicted == 0) & (y_true == 1)
                )
            ),
        }

    return results, fold_results, predictions


def get_model_scores(
    train,
    validation,
    adapter_dir,
    batch_size,
):
    """Train the linear classifiers and load the existing LoRA adapter."""

    y_train = labels_matrix(train)

    features = build_features(
        train["text"].tolist(),
        validation["text"].tolist(),
    )

    log.info("Training optimized logistic regression")

    word_train, word_val = features["word"]

    logistic_scores = fit_classifier(
        word_train,
        y_train,
        word_val,
        "logistic_regression",
        10.0,
    )

    log.info("Training combined-feature Linear SVM")

    combined_train, combined_val = features["combined"]

    svm_scores = fit_classifier(
        combined_train,
        y_train,
        combined_val,
        "linear_svm",
        1.0,
    )

    del features
    del word_train, word_val
    del combined_train, combined_val

    log.info("Loading existing LoRA adapter")

    adapter_dir = Path(adapter_dir)

    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"Adapter not found: {adapter_dir}"
        )

    metadata_path = adapter_dir / "run_metadata.json"

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if metadata.get("labels") != list(LABELS):
            raise ValueError(
                "LoRA label order does not match the dataset."
            )

    analyzer = ContractRiskAnalyzer.from_pretrained(
        str(adapter_dir)
    )

    log.info("Generating LoRA validation predictions")

    lora_scores = predict_split(
        analyzer,
        validation,
        batch_size=batch_size,
    )

    return {
        "logistic": np.asarray(logistic_scores),
        "svm": np.asarray(svm_scores),
        "lora": np.asarray(lora_scores),
    }


def write_report(results, output_dir):
    lines = [
        "# Advanced Contract Risk Ensemble",
        "",
        "## Dataset",
        "",
        "- Total samples: 12,000",
        "- Linear model training samples: 9,241",
        "- Validation samples: 1,418",
        "- Test samples reserved for later evaluation: 1,341",
        "- Risk categories: 10",
        "- Validation folds: 5",
        "- Weight combinations: 66",
        "",
        "## Model configuration",
        "",
        "| Model | Configuration |",
        "|---|---|",
        "| Logistic Regression | Word TF-IDF, C=10 |",
        "| Linear SVM | Word and character TF-IDF, C=1 |",
        "| DistilBERT LoRA | Existing trained adapter |",
        "",
        "## Contract-grouped validation",
        "",
        "| Model | Macro F1 | Micro F1 | Precision | "
        "Recall | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    ordered = sorted(
        results["grouped_validation"].items(),
        key=lambda item: item[1]["macro_f1"],
        reverse=True,
    )

    for name, metrics in ordered:
        lines.append(
            f"| {name} "
            f"| {metrics['macro_f1']:.4f} "
            f"| {metrics['micro_f1']:.4f} "
            f"| {metrics['precision_macro']:.4f} "
            f"| {metrics['recall_macro']:.4f} "
            f"| {metrics['false_positives']} "
            f"| {metrics['false_negatives']} |"
        )

    lines.extend(
        [
            "",
            "## Selected validation strategy",
            "",
            f"**{results['selected_strategy']}**",
            "",
            "## Full validation calibration",
            "",
            "| Model | Macro F1 | Micro F1 | "
            "mAP | Subset accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for name, metrics in results["calibration"].items():
        lines.append(
            f"| {name} "
            f"| {metrics['macro_f1']:.4f} "
            f"| {metrics['micro_f1']:.4f} "
            f"| {metrics['map_macro']:.4f} "
            f"| {metrics['subset_accuracy']:.4f} |"
        )

    weights = results["global_weights"]

    lines.extend(
        [
            "",
            "## Global ensemble weights",
            "",
            "| Model | Weight |",
            "|---|---:|",
            f"| Logistic Regression | {weights[0]:.2f} |",
            f"| Linear SVM | {weights[1]:.2f} |",
            f"| LoRA | {weights[2]:.2f} |",
            "",
            "## Category-specific ensemble weights",
            "",
            "| Category | Logistic | SVM | LoRA | Threshold |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for i, label in enumerate(LABELS):
        weights = results["category_weights"][i]

        threshold = results["category_thresholds"][i]

        lines.append(
            f"| {label} "
            f"| {weights[0]:.2f} "
            f"| {weights[1]:.2f} "
            f"| {weights[2]:.2f} "
            f"| {threshold:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Category ensemble calibration results",
            "",
            "| Risk category | Precision | Recall | "
            "F1 | Support | Missed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for row in results["category_metrics"]:
        lines.append(
            f"| {row['label']} "
            f"| {row['precision']:.4f} "
            f"| {row['recall']:.4f} "
            f"| {row['f1']:.4f} "
            f"| {row['support']} "
            f"| {row['false_negatives']} |"
        )

    lines.extend(
        [
            "",
            "## Evaluation method",
            "",
            "- Linear models trained on the expanded training split.",
            "- Existing LoRA adapter reused without retraining.",
            "- Ensemble calibration evaluated across five contract groups.",
            "- Contract groups kept separate during weight selection.",
            "- SVM scores are transformed decision margins.",
            "- Full-validation calibration scores may be optimistic.",
            "- Earlier model selection used the same validation split.",
            "- No test predictions generated during this experiment.",
            "- Independent evaluation is required for final claims.",
            "",
        ]
    )

    report = "\n".join(lines)

    (output_dir / "advanced_ensemble_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print(report)


def run_ensemble(
    data_dir,
    adapter_dir,
    output_dir,
    batch_size=16,
):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    splits = load_splits(data_dir)

    validate_dataset(splits)

    train = splits["train"]
    validation = splits["validation"]

    y_val = labels_matrix(validation)

    groups = np.asarray(
        validation["contract_id"].astype(str),
        dtype=str,
    )

    if len(np.unique(groups)) < 5:
        raise ValueError(
            "At least five validation contracts are required."
        )

    log.info("Training samples: %d", len(train))
    log.info("Validation samples: %d", len(validation))
    log.info("Risk categories: %d", len(LABELS))

    scores = get_model_scores(
        train,
        validation,
        adapter_dir,
        batch_size,
    )

    validate_scores(scores, y_val.shape)

    log.info("Running contract-grouped validation")

    grouped_results, folds, grouped_predictions = (
        grouped_validation(
            y_val,
            scores,
            groups,
        )
    )

    selected_strategy = max(
        grouped_results,
        key=lambda name: grouped_results[name]["macro_f1"],
    )

    log.info(
        "Selected strategy: %s",
        selected_strategy,
    )

    log.info("Selecting global ensemble weights")

    global_weights, weight_history = select_weights(
        y_val,
        scores,
    )

    global_scores = combine_scores(
        scores,
        global_weights,
    )

    global_thresholds = optimize_thresholds(
        y_val,
        global_scores,
    )

    log.info("Selecting category-specific weights")

    category_weights = select_category_weights(
        y_val,
        scores,
    )

    category_scores = combine_category_scores(
        scores,
        category_weights,
    )

    category_thresholds = optimize_thresholds(
        y_val,
        category_scores,
    )

    calibration = {}
    individual_thresholds = {}

    for name, values in scores.items():
        thresholds = optimize_thresholds(
            y_val,
            values,
        )

        individual_thresholds[name] = thresholds.tolist()

        calibration[f"{name}_default"] = calculate_metrics(
            y_val,
            values,
        )

        calibration[f"{name}_tuned"] = calculate_metrics(
            y_val,
            values,
            thresholds,
        )

    calibration["global_default"] = calculate_metrics(
        y_val,
        global_scores,
    )

    calibration["global_tuned"] = calculate_metrics(
        y_val,
        global_scores,
        global_thresholds,
    )

    calibration["category_default"] = calculate_metrics(
        y_val,
        category_scores,
    )

    calibration["category_tuned"] = calculate_metrics(
        y_val,
        category_scores,
        category_thresholds,
    )

    per_category = category_metrics(
        y_val,
        category_scores,
        category_thresholds,
    )

    results = {
        "training_samples": int(len(train)),
        "validation_samples": int(len(validation)),
        "test_samples": int(len(splits["test"])),
        "risk_categories": len(LABELS),
        "labels": list(LABELS),
        "weight_combinations": len(generate_weights()),
        "selected_strategy": selected_strategy,
        "grouped_validation": grouped_results,
        "folds": folds,
        "calibration": calibration,
        "global_weights": list(global_weights),
        "global_thresholds": global_thresholds.tolist(),
        "category_weights": category_weights.tolist(),
        "category_thresholds": category_thresholds.tolist(),
        "individual_thresholds": individual_thresholds,
        "category_metrics": per_category,
        "weight_search": weight_history,
        "seed": SEED,
    }

    results_path = output_dir / "advanced_ensemble_results.json"

    results_path.write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    config = {
        "selected_strategy": selected_strategy,
        "labels": list(LABELS),
        "logistic_config": {
            "features": "word",
            "C": 10.0,
        },
        "svm_config": {
            "features": "combined",
            "C": 1.0,
        },
        "global_weights": list(global_weights),
        "global_thresholds": global_thresholds.tolist(),
        "category_weights": category_weights.tolist(),
        "category_thresholds": category_thresholds.tolist(),
        "individual_thresholds": individual_thresholds,
    }

    (output_dir / "ensemble_config.json").write_text(
        json.dumps(
            config,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    np.savez_compressed(
        output_dir / "advanced_validation_predictions.npz",
        y_true=y_val,
        logistic_scores=scores["logistic"],
        svm_scores=scores["svm"],
        lora_scores=scores["lora"],
        global_scores=global_scores,
        category_scores=category_scores,
        contract_ids=groups,
        labels=np.asarray(LABELS, dtype=str),
        row_ids=validation["row_id"].to_numpy(),
        **{
            f"grouped_{name}": values
            for name, values in grouped_predictions.items()
        },
    )

    write_report(
        results,
        output_dir,
    )

    log.info("Ensemble evaluation completed")
    log.info("Saved results to %s", output_dir)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate advanced contract risk ensemble"
    )

    parser.add_argument(
        "--data-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--adapter-dir",
        default="models/github-adapter",
    )

    parser.add_argument(
        "--output-dir",
        default="results/advanced-ensemble",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    run_ensemble(
        data_dir=args.data_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
