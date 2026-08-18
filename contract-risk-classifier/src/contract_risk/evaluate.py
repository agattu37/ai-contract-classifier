"""Evaluation: the part that turns a trained model into an argument.

Three things happen here that a one-number evaluation skips:

1. **Per-category precision/recall/F1 with the missed-clause count.** The
   aggregate hides exactly what a reviewer cares about.
2. **Default vs tuned thresholds, side by side.** The gain from threshold tuning
   is real and free, and showing both proves you understood that a classifier's
   output is a probability, not a decision.
3. **The same table for the baseline.** A number with no control group is not a
   result.
"""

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
from .thresholds import save_thresholds, thresholds_markdown, tune_thresholds

log = logging.getLogger(__name__)


def predict_split(analyzer, df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
    """Score a prepared split with a loaded analyzer (clause texts already cut)."""
    return analyzer.predict_proba(df["text"].tolist(), batch_size=batch_size)


def evaluate_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float] | float = 0.5,
    name: str = "model",
) -> dict[str, Any]:
    preds = apply_thresholds(probs, thresholds)
    return {
        "name": name,
        "thresholds": (
            list(map(float, thresholds)) if not np.isscalar(thresholds) else float(thresholds)
        ),
        "summary": summary_metrics(y_true, preds, probs),
        "per_label": per_label_metrics(y_true, preds, probs),
    }


def full_evaluation(
    val_probs: np.ndarray,
    val_df: pd.DataFrame,
    test_probs: np.ndarray,
    test_df: pd.DataFrame,
    out_dir: str | Path = "results",
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tune on validation, report on test, write every artifact to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_val = labels_matrix(val_df)
    y_test = labels_matrix(test_df)

    tuned = tune_thresholds(y_val, val_probs)
    save_thresholds(tuned, out_dir / "thresholds.json")

    results = {
        "test_default_threshold": evaluate_probs(
            y_test, test_probs, 0.5, "LoRA @ 0.50 (default)"
        ),
        "test_tuned_thresholds": evaluate_probs(
            y_test, test_probs, tuned["thresholds"], "LoRA @ tuned per-category"
        ),
        "validation_tuned_thresholds": evaluate_probs(
            y_val, val_probs, tuned["thresholds"], "LoRA @ tuned (validation)"
        ),
        "threshold_tuning": tuned,
    }
    if baseline_metrics:
        results["baselines"] = {
            "majority": baseline_metrics.get("majority", {}).get("summary"),
            "tfidf_logreg": baseline_metrics.get("tfidf_logreg", {}).get("summary"),
        }

    (out_dir / "model_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "evaluation_report.md").write_text(
        render_report(results, baseline_metrics), encoding="utf-8"
    )
    return results


def render_report(
    results: dict[str, Any], baseline_metrics: dict[str, Any] | None = None
) -> str:
    """The markdown block that goes straight into the README."""
    lines: list[str] = ["# Evaluation report", "", "## Headline comparison", ""]
    lines += [
        "| Model | Macro-F1 | Micro-F1 | mAP | Subset accuracy |",
        "|---|---|---|---|---|",
    ]

    def row(label: str, summary: dict[str, float] | None) -> str:
        if not summary:
            return ""
        return (
            f"| {label} | {summary.get('f1_macro', 0):.3f} | "
            f"{summary.get('f1_micro', 0):.3f} | "
            f"{summary.get('map_macro', float('nan')):.3f} | "
            f"{summary.get('subset_accuracy', 0):.3f} |"
        )

    if baseline_metrics:
        lines.append(
            row("Baseline A - majority class", baseline_metrics.get("majority", {}).get("summary"))
        )
        lines.append(
            row(
                "Baseline B - TF-IDF + LogReg",
                baseline_metrics.get("tfidf_logreg", {}).get("summary"),
            )
        )
    lines.append(row("LoRA DistilBERT @ 0.50", results["test_default_threshold"]["summary"]))
    lines.append(
        row("LoRA DistilBERT @ tuned", results["test_tuned_thresholds"]["summary"])
    )

    lines += [
        "",
        "## Per category (test split, tuned thresholds)",
        "",
        per_label_markdown(results["test_tuned_thresholds"]["per_label"]),
        "",
        "## Tuned thresholds (chosen on validation only)",
        "",
        thresholds_markdown(results["threshold_tuning"]),
        "",
        "## Per category (test split, default 0.50 threshold)",
        "",
        per_label_markdown(results["test_default_threshold"]["per_label"]),
        "",
    ]
    return "\n".join(l for l in lines if l != "")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_label_distribution(
    stats: dict[str, Any], out_path: str | Path
) -> Path:
    """Label frequency, framed as a business question rather than a data dump."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = stats["label_counts"]
    order = sorted(counts.items(), key=lambda kv: kv[1])
    names = [k for k, _ in order]
    values = [v for _, v in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, values, color="#3b6ea5")
    ax.set_xlabel("Clause chunks containing this risk category")
    ax.set_title(
        f"Risk categories across {stats['n_contracts']} contracts "
        f"({stats['n_chunks']:,} clause chunks)"
    )
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.01, i, str(v), va="center", fontsize=9)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_label_f1(
    rows_model: list[dict[str, Any]],
    rows_baseline: list[dict[str, Any]] | None,
    out_path: str | Path,
) -> Path:
    """Model vs baseline F1 per category - the chart that carries the README."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["label"] for r in rows_model]
    model_f1 = [r["f1"] for r in rows_model]
    y = np.arange(len(names))
    height = 0.38 if rows_baseline else 0.6

    fig, ax = plt.subplots(figsize=(9, 5.5))
    if rows_baseline:
        base_by_name = {r["label"]: r["f1"] for r in rows_baseline}
        base_f1 = [base_by_name.get(n, 0.0) for n in names]
        ax.barh(y + height / 2, model_f1, height, label="LoRA DistilBERT", color="#3b6ea5")
        ax.barh(y - height / 2, base_f1, height, label="TF-IDF + LogReg", color="#c0c6cc")
        ax.legend(loc="lower right")
    else:
        ax.barh(y, model_f1, height, color="#3b6ea5")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (test split)")
    ax.set_title("Per-category F1: where the transformer earns its complexity")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_for_label(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str,
    out_path: str | Path,
) -> Path:
    """A 2x2 for one category, with the costly cell called out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    idx = LABELS.index(label)
    cm = confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Predicted: no flag", "Predicted: flag"])
    ax.set_yticks([0, 1], ["Actual: no clause", "Actual: clause"])
    for i in range(2):
        for j in range(2):
            costly = i == 1 and j == 0
            ax.text(
                j,
                i,
                f"{cm[i, j]}" + ("\n(missed)" if costly else ""),
                ha="center",
                va="center",
                color="#b00020" if costly else "black",
                fontweight="bold" if costly else "normal",
            )
    ax.set_title(f"{label}\nthe red cell is the expensive one")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


__all__ = [
    "evaluate_probs",
    "full_evaluation",
    "plot_confusion_for_label",
    "plot_label_distribution",
    "plot_per_label_f1",
    "predict_split",
    "render_report",
]
