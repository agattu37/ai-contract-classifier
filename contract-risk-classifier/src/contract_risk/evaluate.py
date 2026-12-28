"""Evaluate contract risk classification models and export results."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .labels import LABELS
from .metrics import (
    apply_thresholds,
    labels_matrix,
    per_label_markdown,
    per_label_metrics,
    summary_metrics,
)
from .thresholds import (
    save_thresholds,
    thresholds_markdown,
    tune_thresholds,
)

log = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    # Convert NumPy values into standard JSON types.
    if isinstance(value, dict):
        return {
            key: _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if isinstance(value, Path):
        return str(value)

    return value


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(_json_safe(data), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _validate_predictions(
    probs: np.ndarray,
    df: pd.DataFrame,
    split_name: str,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)

    if df.empty:
        raise ValueError(f"{split_name} dataset is empty.")

    expected_shape = (len(df), len(LABELS))

    if probs.shape != expected_shape:
        raise ValueError(
            f"Expected {split_name} predictions with shape "
            f"{expected_shape}, received {probs.shape}."
        )

    if not np.isfinite(probs).all():
        raise ValueError(
            f"Invalid probabilities in {split_name} predictions."
        )

    if np.any((probs < 0) | (probs > 1)):
        raise ValueError(
            f"{split_name} probabilities must be between 0 and 1."
        )

    return probs


def predict_split(
    analyzer,
    df: pd.DataFrame,
    batch_size: int = 32,
) -> np.ndarray:
    # Generate probabilities for each contract clause.
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if "text" not in df.columns:
        raise ValueError("Dataset is missing the text column.")

    if df.empty:
        raise ValueError("Cannot predict an empty dataset.")

    if df["text"].isna().any():
        raise ValueError("Dataset contains missing clause text.")

    probs = analyzer.predict_proba(
        df["text"].tolist(),
        batch_size=batch_size,
    )

    return _validate_predictions(probs, df, "prediction")


def evaluate_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float] | float = 0.5,
    name: str = "model",
) -> dict[str, Any]:
    preds = apply_thresholds(probs, thresholds)

    threshold_values = np.asarray(thresholds, dtype=float)

    if threshold_values.ndim == 0:
        threshold_values = float(threshold_values)
    else:
        threshold_values = threshold_values.flatten().tolist()

    return {
        "name": name,
        "thresholds": threshold_values,
        "n_samples": int(len(y_true)),
        "n_labels": len(LABELS),
        "summary": summary_metrics(y_true, preds, probs),
        "per_label": per_label_metrics(y_true, preds, probs),
    }


def _check_split_overlap(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    # Prevent threshold tuning on contracts included in the test set.
    if (
        "contract_id" not in val_df.columns
        or "contract_id" not in test_df.columns
    ):
        log.warning(
            "Contract IDs unavailable. Split overlap could not be verified."
        )
        return

    if (
        val_df["contract_id"].isna().any()
        or test_df["contract_id"].isna().any()
    ):
        raise ValueError("Missing contract IDs in evaluation data.")

    val_ids = set(val_df["contract_id"].astype(str))
    test_ids = set(test_df["contract_id"].astype(str))

    overlap = val_ids & test_ids

    if overlap:
        raise ValueError(
            f"Validation and test sets share {len(overlap)} contracts."
        )

    log.info("Validation and test contract IDs are disjoint.")


def _save_predictions(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float],
    out_path: Path,
) -> None:
    # Export predictions without including contract text.
    default_preds = apply_thresholds(probs, 0.5)
    tuned_preds = apply_thresholds(probs, thresholds)

    predictions = pd.DataFrame({
        "sample_id": np.arange(len(test_df)),
    })

    for i, label in enumerate(LABELS):
        predictions[f"{label}_actual"] = y_true[:, i]
        predictions[f"{label}_probability"] = probs[:, i]
        predictions[f"{label}_default"] = default_preds[:, i]
        predictions[f"{label}_tuned"] = tuned_preds[:, i]

    predictions.to_csv(out_path, index=False)


def full_evaluation(
    val_probs: np.ndarray,
    val_df: pd.DataFrame,
    test_probs: np.ndarray,
    test_df: pd.DataFrame,
    out_dir: str | Path = "results",
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _check_split_overlap(val_df, test_df)

    val_probs = _validate_predictions(
        val_probs, val_df, "validation"
    )

    test_probs = _validate_predictions(
        test_probs, test_df, "test"
    )

    y_val = labels_matrix(val_df)
    y_test = labels_matrix(test_df)

    # Select thresholds using validation predictions only.
    tuned = tune_thresholds(y_val, val_probs)

    save_thresholds(
        tuned,
        out_dir / "thresholds.json",
    )

    results = {
        "dataset": {
            "validation_samples": len(val_df),
            "test_samples": len(test_df),
            "num_labels": len(LABELS),
            "labels": list(LABELS),
        },
        "test_default_threshold": evaluate_probs(
            y_test,
            test_probs,
            0.5,
            "LoRA @ 0.50 (default)",
        ),
        "test_tuned_thresholds": evaluate_probs(
            y_test,
            test_probs,
            tuned["thresholds"],
            "LoRA @ tuned per-category",
        ),
        "validation_tuned_thresholds": evaluate_probs(
            y_val,
            val_probs,
            tuned["thresholds"],
            "LoRA @ tuned (validation)",
        ),
        "threshold_tuning": tuned,
    }

    if "contract_id" in val_df.columns:
        results["dataset"]["validation_contracts"] = int(
            val_df["contract_id"].nunique()
        )

    if "contract_id" in test_df.columns:
        results["dataset"]["test_contracts"] = int(
            test_df["contract_id"].nunique()
        )

    # Compare default and validation-tuned thresholds.
    default_summary = results["test_default_threshold"]["summary"]
    tuned_summary = results["test_tuned_thresholds"]["summary"]

    results["threshold_comparison"] = {
        "macro_f1_change": (
            tuned_summary["f1_macro"]
            - default_summary["f1_macro"]
        ),
        "micro_f1_change": (
            tuned_summary["f1_micro"]
            - default_summary["f1_micro"]
        ),
    }

    if baseline_metrics:
        results["baselines"] = {
            "majority": baseline_metrics.get(
                "majority", {}
            ).get("summary"),
            "tfidf_logreg": baseline_metrics.get(
                "tfidf_logreg", {}
            ).get("summary"),
        }

    # Save evaluation metrics and individual test predictions.
    _save_json(
        results,
        out_dir / "model_metrics.json",
    )

    _save_predictions(
        test_df,
        y_test,
        test_probs,
        tuned["thresholds"],
        out_dir / "predictions.csv",
    )

    pd.DataFrame(
        results["test_tuned_thresholds"]["per_label"]
    ).to_csv(
        out_dir / "per_label_metrics.csv",
        index=False,
    )

    report = render_report(results, baseline_metrics)

    (out_dir / "evaluation_report.md").write_text(
        report,
        encoding="utf-8",
    )

    log.info(
        "Default test macro F1: %.4f",
        default_summary["f1_macro"],
    )

    log.info(
        "Tuned test macro F1: %.4f",
        tuned_summary["f1_macro"],
    )

    log.info(
        "Tuned test micro F1: %.4f",
        tuned_summary["f1_micro"],
    )

    log.info("Evaluation results saved to %s", out_dir)

    return results


def _format_metric(value: Any) -> str:
    if value is None or not np.isfinite(float(value)):
        return "N/A"

    return f"{float(value):.4f}"


def render_report(
    results: dict[str, Any],
    baseline_metrics: dict[str, Any] | None = None,
) -> str:
    # Generate a Markdown evaluation report.
    lines = [
        "# Contract Risk Classification Results",
        "",
    ]

    dataset = results.get("dataset", {})

    if dataset:
        lines.extend([
            "## Dataset",
            "",
            f"- Validation samples: {dataset['validation_samples']}",
            f"- Test samples: {dataset['test_samples']}",
            f"- Risk categories: {dataset['num_labels']}",
        ])

        if "validation_contracts" in dataset:
            lines.append(
                f"- Validation contracts: "
                f"{dataset['validation_contracts']}"
            )

        if "test_contracts" in dataset:
            lines.append(
                f"- Test contracts: {dataset['test_contracts']}"
            )

        lines.append("")

    lines.extend([
        "## Model comparison",
        "",
        "| Model | Macro-F1 | Micro-F1 | mAP | Subset accuracy |",
        "|---|---:|---:|---:|---:|",
    ])

    def add_row(label, summary):
        if not summary:
            return

        lines.append(
            f"| {label} "
            f"| {_format_metric(summary.get('f1_macro'))} "
            f"| {_format_metric(summary.get('f1_micro'))} "
            f"| {_format_metric(summary.get('map_macro'))} "
            f"| {_format_metric(summary.get('subset_accuracy'))} |"
        )

    if baseline_metrics:
        add_row(
            "Majority baseline",
            baseline_metrics.get("majority", {}).get("summary"),
        )

        add_row(
            "TF-IDF + Logistic Regression",
            baseline_metrics.get("tfidf_logreg", {}).get("summary"),
        )

    elif results.get("baselines"):
        add_row(
            "Majority baseline",
            results["baselines"].get("majority"),
        )

        add_row(
            "TF-IDF + Logistic Regression",
            results["baselines"].get("tfidf_logreg"),
        )

    add_row(
        "LoRA (default threshold)",
        results["test_default_threshold"]["summary"],
    )

    add_row(
        "LoRA (tuned thresholds)",
        results["test_tuned_thresholds"]["summary"],
    )

    comparison = results.get("threshold_comparison")

    if comparison:
        lines.extend([
            "",
            "## Threshold comparison",
            "",
            "Thresholds were selected using validation data.",
            "",
            f"- Macro-F1 change: "
            f"{comparison['macro_f1_change']:+.4f}",
            f"- Micro-F1 change: "
            f"{comparison['micro_f1_change']:+.4f}",
        ])

    lines.extend([
        "",
        "## Per-category results with tuned thresholds",
        "",
        per_label_markdown(
            results["test_tuned_thresholds"]["per_label"]
        ),
        "",
        "## Validation thresholds",
        "",
        thresholds_markdown(results["threshold_tuning"]),
        "",
        "## Per-category results with default thresholds",
        "",
        per_label_markdown(
            results["test_default_threshold"]["per_label"]
        ),
        "",
        "## Evaluation protocol",
        "",
        "Thresholds were calibrated on the validation split.",
        "Final model comparisons use held-out test predictions.",
        "Macro-F1 gives each risk category equal weight.",
        "",
    ])

    return "\n".join(lines)


# Evaluation plots

def _save_plot(fig, out_path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return out_path


def plot_label_distribution(
    stats: dict[str, Any],
    out_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    counts = stats["label_counts"]

    if not counts:
        raise ValueError("No label counts available.")

    order = sorted(
        counts.items(),
        key=lambda item: item[1],
    )

    names = [name for name, _ in order]
    values = [value for _, value in order]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(names, values, color="#3b6ea5")
    ax.set_xlabel("Number of clause chunks")

    ax.set_title(
        f"Risk categories across {stats['n_contracts']} contracts "
        f"({stats['n_chunks']:,} chunks)"
    )

    offset = max(values) * 0.01

    for i, value in enumerate(values):
        ax.text(
            value + offset,
            i,
            str(value),
            va="center",
            fontsize=9,
        )

    ax.margins(x=0.12)

    return _save_plot(fig, out_path)


def plot_per_label_f1(
    rows_model: list[dict[str, Any]],
    rows_baseline: list[dict[str, Any]] | None,
    out_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    names = [row["label"] for row in rows_model]
    model_f1 = [row["f1"] for row in rows_model]

    y = np.arange(len(names))
    height = 0.38 if rows_baseline else 0.6

    fig, ax = plt.subplots(figsize=(9, 5.5))

    if rows_baseline:
        base_by_name = {
            row["label"]: row["f1"]
            for row in rows_baseline
        }

        # Missing baseline measurements should remain unreported.
        base_f1 = [
            base_by_name.get(name, np.nan)
            for name in names
        ]

        ax.barh(
            y + height / 2,
            model_f1,
            height,
            label="LoRA",
            color="#3b6ea5",
        )

        ax.barh(
            y - height / 2,
            base_f1,
            height,
            label="TF-IDF + Logistic Regression",
            color="#c0c6cc",
        )

        ax.legend(loc="lower right")

    else:
        ax.barh(
            y,
            model_f1,
            height,
            color="#3b6ea5",
        )

    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test F1 score")
    ax.set_title("F1 score by contract risk category")

    return _save_plot(fig, out_path)


def plot_confusion_for_label(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str,
    out_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    if label not in LABELS:
        raise ValueError(f"Unknown risk category: {label}")

    idx = LABELS.index(label)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(
        y_true[:, idx],
        y_pred[:, idx],
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(
        [0, 1],
        ["No flag", "Flagged"],
    )

    ax.set_yticks(
        [0, 1],
        ["No risk", "Risk present"],
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(2):
        for j in range(2):
            missed = i == 1 and j == 0

            text = str(cm[i, j])

            if missed:
                text += "\n(missed)"

            color = (
                "white"
                if cm[i, j] > cm.max() / 2
                else "#b00020" if missed
                else "black"
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=color,
                fontweight="bold" if missed else "normal",
            )

    ax.set_title(f"Confusion matrix — {label}")

    fig.colorbar(im, ax=ax, shrink=0.8)

    return _save_plot(fig, out_path)


__all__ = [
    "evaluate_probs",
    "full_evaluation",
    "plot_confusion_for_label",
    "plot_label_distribution",
    "plot_per_label_f1",
    "predict_split",
    "render_report",
]
