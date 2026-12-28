"""Combine TF-IDF logistic regression and LoRA predictions."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .baselines import (
    BaselineConfig,
    predict_proba,
    train_tfidf_baseline,
)
from .data_prep import load_splits
from .inference import ContractRiskAnalyzer
from .labels import LABELS
from .metrics import (
    apply_thresholds,
    labels_matrix,
    per_label_markdown,
    per_label_metrics,
    summary_metrics,
)

log = logging.getLogger(__name__)


# Candidate weights and thresholds for validation
WEIGHT_GRID = np.round(np.arange(0.0, 1.01, 0.1), 2)
THRESHOLD_GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)


def combine_predictions(
    baseline_probs: np.ndarray,
    lora_probs: np.ndarray,
    lora_weight: float,
) -> np.ndarray:
    """Calculate a weighted average of both models."""

    baseline_probs = np.asarray(baseline_probs, dtype=float)
    lora_probs = np.asarray(lora_probs, dtype=float)

    if baseline_probs.shape != lora_probs.shape:
        raise ValueError("Prediction shapes do not match.")

    if not 0 <= lora_weight <= 1:
        raise ValueError("LoRA weight must be between 0 and 1.")

    if not np.isfinite(baseline_probs).all():
        raise ValueError("Invalid baseline probabilities.")

    if not np.isfinite(lora_probs).all():
        raise ValueError("Invalid LoRA probabilities.")

    if np.any((baseline_probs < 0) | (baseline_probs > 1)):
        raise ValueError("Baseline probabilities outside [0, 1].")

    if np.any((lora_probs < 0) | (lora_probs > 1)):
        raise ValueError("LoRA probabilities outside [0, 1].")

    baseline_weight = 1.0 - lora_weight

    return (
        baseline_weight * baseline_probs
        + lora_weight * lora_probs
    )


def tune_weight(
    y_true: np.ndarray,
    baseline_probs: np.ndarray,
    lora_probs: np.ndarray,
) -> tuple[float, float]:
    """Select a shared model weight using validation macro F1."""

    best_weight = 0.0
    best_score = -1.0

    for weight in WEIGHT_GRID:
        combined = combine_predictions(
            baseline_probs,
            lora_probs,
            float(weight),
        )

        predictions = apply_thresholds(combined, 0.5)

        score = f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        )

        log.info(
            "LoRA weight %.2f, validation macro F1 %.4f",
            weight,
            score,
        )

        if score > best_score:
            best_score = float(score)
            best_weight = float(weight)

    return best_weight, best_score


def tune_f1_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> list[float]:
    """Select one F1 threshold per category on validation data."""

    thresholds = []

    for i, label in enumerate(LABELS):
        actual = y_true[:, i]
        scores = probs[:, i]

        if actual.sum() == 0:
            thresholds.append(0.5)
            continue

        best_threshold = 0.5

        best_score = f1_score(
            actual,
            (scores > 0.5).astype(int),
            zero_division=0,
        )

        for threshold in THRESHOLD_GRID:
            predictions = (scores > threshold).astype(int)

            score = f1_score(
                actual,
                predictions,
                zero_division=0,
            )

            if score > best_score:
                best_threshold = float(threshold)
                best_score = float(score)

        thresholds.append(best_threshold)

        log.info(
            "%s threshold %.2f, validation F1 %.4f",
            label,
            best_threshold,
            best_score,
        )

    return thresholds


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float] | float = 0.5,
) -> dict:
    """Calculate aggregate and per-category evaluation metrics."""

    predictions = apply_thresholds(probs, thresholds)

    summary = summary_metrics(
        y_true,
        predictions,
        probs,
    )

    rows = per_label_metrics(
        y_true,
        predictions,
        probs,
    )

    summary["true_positives"] = sum(
        row["true_positives"] for row in rows
    )

    summary["false_positives"] = sum(
        row["false_positives"] for row in rows
    )

    summary["false_negatives"] = sum(
        row["false_negatives"] for row in rows
    )

    return {
        "summary": summary,
        "per_label": rows,
    }


def validate_contract_splits(
    splits: dict[str, pd.DataFrame],
) -> None:
    """Check that each contract belongs to one split."""

    contract_ids = {}

    for name in ("train", "validation", "test"):
        if name not in splits or splits[name].empty:
            raise ValueError(f"Missing or empty {name} split.")

        df = splits[name]

        if "contract_id" not in df.columns:
            raise ValueError(f"Missing contract_id in {name}.")

        if df["contract_id"].isna().any():
            raise ValueError(f"Missing contract IDs in {name}.")

        contract_ids[name] = set(
            df["contract_id"].astype(str)
        )

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for first, second in pairs:
        overlap = contract_ids[first] & contract_ids[second]

        if overlap:
            raise ValueError(
                f"Found {len(overlap)} shared contracts "
                f"between {first} and {second}."
            )


def render_report(results: dict) -> str:
    """Build a Markdown report for GitHub Actions."""

    config = results["configuration"]

    lines = [
        "# Contract Risk Ensemble Results",
        "",
        "## Dataset",
        "",
        f"- Training samples: {config['train_samples']:,}",
        f"- Validation samples: {config['validation_samples']:,}",
        f"- Test samples: {config['test_samples']:,}",
        f"- Risk categories: {len(LABELS)}",
        "",
        "## Ensemble configuration",
        "",
        f"- TF-IDF weight: {config['baseline_weight']:.2f}",
        f"- LoRA weight: {config['lora_weight']:.2f}",
        f"- Validation macro F1 before threshold tuning: "
        f"{config['validation_macro_f1']:.4f}",
        "",
        "## Test model comparison",
        "",
        "| Model | Macro-F1 | Micro-F1 | mAP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    models = [
        ("TF-IDF + Logistic Regression", "baseline"),
        ("TF-IDF tuned", "baseline_tuned"),
        ("LoRA default", "lora"),
        ("LoRA F1 tuned", "lora_tuned"),
        ("Ensemble default", "ensemble"),
        ("Ensemble F1 tuned", "ensemble_tuned"),
    ]

    for name, key in models:
        metrics = results[key]["summary"]

        lines.append(
            f"| {name} "
            f"| {metrics['f1_macro']:.4f} "
            f"| {metrics['f1_micro']:.4f} "
            f"| {metrics['map_macro']:.4f} "
            f"| {metrics['false_positives']} "
            f"| {metrics['false_negatives']} |"
        )

    lines.extend(
        [
            "",
            "## Ensemble results by category",
            "",
            per_label_markdown(
                results["ensemble_tuned"]["per_label"]
            ),
            "",
            "## Validation thresholds",
            "",
            "| Risk category | TF-IDF | LoRA | Ensemble |",
            "|---|---:|---:|---:|",
        ]
    )

    thresholds = results["thresholds"]

    for i, label in enumerate(LABELS):
        lines.append(
            f"| {label} "
            f"| {thresholds['baseline'][i]:.2f} "
            f"| {thresholds['lora'][i]:.2f} "
            f"| {thresholds['ensemble'][i]:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Evaluation method",
            "",
            "- Logistic regression was fitted on training data.",
            "- The existing LoRA adapter was reused.",
            "- Ensemble weights were selected on validation data.",
            "- Thresholds were selected on validation data.",
            "- All models were evaluated on the same test split.",
            "- Previous experiments used this test split, so these "
            "comparisons are exploratory.",
            "",
        ]
    )

    return "\n".join(lines)


def run_ensemble(
    data_dir: str | Path,
    adapter_dir: str | Path,
    output_dir: str | Path,
    batch_size: int = 16,
) -> dict:
    """Run the ensemble experiment using a trained LoRA adapter."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(adapter_dir)

    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing adapter configuration in {adapter_dir}"
        )

    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"Missing trained adapter weights in {adapter_dir}"
        )

    metadata_path = adapter_dir / "run_metadata.json"

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if metadata.get("labels") != list(LABELS):
            raise ValueError("Adapter label order does not match.")

    print("Loading prepared dataset")

    splits = load_splits(data_dir)

    validate_contract_splits(splits)

    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    y_val = labels_matrix(val_df)

    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(val_df):,}")
    print(f"Test samples: {len(test_df):,}")

    # Fit the traditional baseline on training data.
    print("\nTraining TF-IDF logistic regression")

    vectoriser, models = train_tfidf_baseline(
        train_df,
        BaselineConfig(),
    )

    print("Loading existing LoRA adapter")

    analyzer = ContractRiskAnalyzer.from_pretrained(
        str(adapter_dir)
    )

    # Generate validation predictions.
    print("Generating validation predictions")

    val_texts = val_df["text"].tolist()

    baseline_val = predict_proba(
        vectoriser,
        models,
        val_texts,
    )

    lora_val = analyzer.predict_proba(
        val_texts,
        batch_size=batch_size,
    )

    if baseline_val.shape != y_val.shape:
        raise ValueError("Incorrect baseline validation shape.")

    if lora_val.shape != y_val.shape:
        raise ValueError("Incorrect LoRA validation shape.")

    # Select the ensemble weight before evaluating test data.
    print("Selecting ensemble weight")

    lora_weight, validation_score = tune_weight(
        y_val,
        baseline_val,
        lora_val,
    )

    ensemble_val = combine_predictions(
        baseline_val,
        lora_val,
        lora_weight,
    )

    print(f"Selected LoRA weight: {lora_weight:.2f}")
    print(f"Selected TF-IDF weight: {1 - lora_weight:.2f}")

    # Apply the same threshold optimization to each model.
    print("Selecting validation thresholds")

    thresholds = {
        "baseline": tune_f1_thresholds(
            y_val,
            baseline_val,
        ),
        "lora": tune_f1_thresholds(
            y_val,
            lora_val,
        ),
        "ensemble": tune_f1_thresholds(
            y_val,
            ensemble_val,
        ),
    }

    # Save validation scores for future experiments.
    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        labels=np.asarray(LABELS, dtype=str),
        y_true=y_val,
        baseline_probs=baseline_val,
        lora_probs=lora_val,
        ensemble_probs=ensemble_val,
        contract_ids=val_df["contract_id"].astype(str).to_numpy(
            dtype=str
        ),
    )

    # Evaluate all configurations using the same test data.
    print("Generating test predictions")

    test_texts = test_df["text"].tolist()

    y_test = labels_matrix(test_df)

    baseline_test = predict_proba(
        vectoriser,
        models,
        test_texts,
    )

    lora_test = analyzer.predict_proba(
        test_texts,
        batch_size=batch_size,
    )

    if baseline_test.shape != y_test.shape:
        raise ValueError("Incorrect baseline test shape.")

    if lora_test.shape != y_test.shape:
        raise ValueError("Incorrect LoRA test shape.")

    ensemble_test = combine_predictions(
        baseline_test,
        lora_test,
        lora_weight,
    )

    results = {
        "configuration": {
            "train_samples": len(train_df),
            "validation_samples": len(val_df),
            "test_samples": len(test_df),
            "baseline_weight": 1.0 - lora_weight,
            "lora_weight": lora_weight,
            "validation_macro_f1": validation_score,
            "threshold_objective": "F1",
            "labels": list(LABELS),
        },
        "thresholds": thresholds,
        "baseline": evaluate_predictions(
            y_test,
            baseline_test,
        ),
        "baseline_tuned": evaluate_predictions(
            y_test,
            baseline_test,
            thresholds["baseline"],
        ),
        "lora": evaluate_predictions(
            y_test,
            lora_test,
        ),
        "lora_tuned": evaluate_predictions(
            y_test,
            lora_test,
            thresholds["lora"],
        ),
        "ensemble": evaluate_predictions(
            y_test,
            ensemble_test,
        ),
        "ensemble_tuned": evaluate_predictions(
            y_test,
            ensemble_test,
            thresholds["ensemble"],
        ),
    }

    # Save test predictions separately.
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        labels=np.asarray(LABELS, dtype=str),
        y_true=y_test,
        baseline_probs=baseline_test,
        lora_probs=lora_test,
        ensemble_probs=ensemble_test,
        contract_ids=test_df["contract_id"].astype(str).to_numpy(
            dtype=str
        ),
    )

    predictions = pd.DataFrame(
        {
            "sample_id": np.arange(len(test_df)),
        }
    )

    tuned_predictions = apply_thresholds(
        ensemble_test,
        thresholds["ensemble"],
    )

    for i, label in enumerate(LABELS):
        predictions[f"{label}_actual"] = y_test[:, i]
        predictions[f"{label}_baseline"] = baseline_test[:, i]
        predictions[f"{label}_lora"] = lora_test[:, i]
        predictions[f"{label}_ensemble"] = ensemble_test[:, i]
        predictions[f"{label}_predicted"] = tuned_predictions[:, i]

    predictions.to_csv(
        output_dir / "ensemble_predictions.csv",
        index=False,
    )

    pd.DataFrame(
        results["ensemble_tuned"]["per_label"]
    ).to_csv(
        output_dir / "ensemble_per_label.csv",
        index=False,
    )

    (output_dir / "ensemble_metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report = render_report(results)

    (output_dir / "ensemble_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + report)

    print(f"\nResults saved to {output_dir}")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a TF-IDF and LoRA ensemble."
    )

    parser.add_argument(
        "--data-dir",
        default="data/processed",
    )

    parser.add_argument(
        "--adapter-dir",
        default="models/github-adapter",
    )

    parser.add_argument(
        "--output-dir",
        default="results/ensemble",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run_ensemble(
        data_dir=args.data_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
