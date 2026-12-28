"""Evaluation metrics for multi-label contract risk classification."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from .labels import BY_NAME, LABELS


def sigmoid(x: np.ndarray) -> np.ndarray:
    # Convert logits into independent probabilities for each label.
    x = np.asarray(x, dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError("Logits contain invalid values.")

    out = np.empty_like(x)
    positive = x >= 0

    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))

    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)

    return out


def _validate_probabilities(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)

    if not np.isfinite(probs).all():
        raise ValueError("Probabilities contain invalid values.")

    if np.any((probs < 0) | (probs > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    return probs


def _validate_inputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
):
    # Check prediction dimensions before calculating metrics.
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("Expected two-dimensional label matrices.")

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: {y_true.shape} and {y_pred.shape}."
        )

    if y_true.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Ground truth labels must be binary.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predicted labels must be binary.")

    if probs is not None:
        probs = _validate_probabilities(probs)

        if probs.shape != y_true.shape:
            raise ValueError(
                "Probability dimensions do not match labels."
            )

    return y_true.astype(int), y_pred.astype(int), probs


def apply_thresholds(
    probs: np.ndarray,
    thresholds: Sequence[float] | float = 0.5,
) -> np.ndarray:
    # Support a shared threshold or individual label thresholds.
    probs = _validate_probabilities(probs)
    threshold = np.asarray(thresholds, dtype=float)

    if not np.isfinite(threshold).all():
        raise ValueError("Thresholds contain invalid values.")

    if np.any((threshold < 0) | (threshold > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")

    if threshold.ndim == 0:
        return (probs > float(threshold)).astype(int)

    if probs.ndim != 2:
        raise ValueError(
            "Per-label thresholds require a probability matrix."
        )

    threshold = threshold.reshape(1, -1)

    if threshold.shape[1] != probs.shape[1]:
        raise ValueError(
            f"Got {threshold.shape[1]} thresholds "
            f"for {probs.shape[1]} labels."
        )

    return (probs > threshold).astype(int)


def summary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, float]:
    y_true, y_pred, probs = _validate_inputs(
        y_true, y_pred, probs
    )

    # Macro metrics give each risk category equal weight.
    metrics = {
        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_micro": float(
            f1_score(
                y_true, y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "precision_micro": float(
            precision_score(
                y_true, y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "recall_micro": float(
            recall_score(
                y_true, y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "hamming_loss": float(
            hamming_loss(y_true, y_pred)
        ),
        "subset_accuracy": float(
            (y_true == y_pred).all(axis=1).mean()
        ),
    }

    # Calculate average precision for labels with positive examples.
    if probs is not None:
        per_label_ap = []

        for i in range(y_true.shape[1]):
            if y_true[:, i].sum() > 0:
                ap = average_precision_score(
                    y_true[:, i],
                    probs[:, i],
                )
                per_label_ap.append(float(ap))

        metrics["map_macro"] = (
            float(np.mean(per_label_ap))
            if per_label_ap
            else 0.0
        )

    return metrics


def per_label_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
    labels: Sequence[str] = LABELS,
) -> list[dict[str, Any]]:
    y_true, y_pred, probs = _validate_inputs(
        y_true, y_pred, probs
    )

    if len(labels) != y_true.shape[1]:
        raise ValueError(
            f"Expected {y_true.shape[1]} label names, "
            f"received {len(labels)}."
        )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0,
            labels=list(range(len(labels))),
        )
    )

    rows = []

    for i, name in enumerate(labels):
        actual = y_true[:, i]
        predicted = y_pred[:, i]

        # Count correct predictions and classification errors.
        tp = int(((actual == 1) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        row = {
            "label": name,
            "severity": (
                BY_NAME[name].severity
                if name in BY_NAME
                else "unknown"
            ),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
        }

        if probs is not None and actual.sum() > 0:
            row["average_precision"] = float(
                average_precision_score(
                    actual,
                    probs[:, i],
                )
            )

        rows.append(row)

    return rows


def per_label_markdown(rows: list[dict[str, Any]]) -> str:
    # Format individual category results for the evaluation report.
    header = (
        "| Risk category | Severity | Precision | Recall | F1 | Support | Missed (FN) |\n"
        "|---|---|---:|---:|---:|---:|---:|"
    )

    body = [
        f"| {row['label']} | {row['severity']} "
        f"| {row['precision']:.4f} "
        f"| {row['recall']:.4f} "
        f"| {row['f1']:.4f} "
        f"| {row['support']} "
        f"| {row['false_negatives']} |"
        for row in rows
    ]

    return "\n".join([header, *body])


def labels_matrix(
    df,
    labels: Sequence[str] = LABELS,
) -> np.ndarray:
    # Keep label ordering consistent across training and evaluation.
    if all(label in df.columns for label in labels):
        matrix = df[list(labels)].to_numpy()

    elif "labels" in df.columns:
        matrix = np.asarray(df["labels"].tolist())

    else:
        raise ValueError("Dataset is missing the required label columns.")

    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError(
            f"Expected a label matrix with {len(labels)} columns."
        )

    if not np.isin(matrix, [0, 1]).all():
        raise ValueError("Label matrix contains non-binary values.")

    return matrix.astype(int)


def build_compute_metrics(
    thresholds: Sequence[float] | float = 0.5,
):
    # Hugging Face Trainer evaluation callback.
    def compute_metrics(eval_pred) -> dict[str, float]:
        logits = eval_pred[0]
        label_ids = eval_pred[1]

        if isinstance(logits, tuple):
            logits = logits[0]

        probs = sigmoid(np.asarray(logits))
        preds = apply_thresholds(probs, thresholds)

        y_true = np.asarray(label_ids)

        metrics = summary_metrics(
            y_true,
            preds,
            probs,
        )

        rows = per_label_metrics(
            y_true,
            preds,
            probs,
        )

        # Track recall for high-severity contract risks.
        for row in rows:
            if row["severity"] == "high":
                key = re.sub(
                    r"[^a-z0-9]+",
                    "_",
                    row["label"].lower(),
                ).strip("_")

                metrics[f"recall_{key}"] = row["recall"]

        return metrics

    return compute_metrics


__all__ = [
    "apply_thresholds",
    "build_compute_metrics",
    "labels_matrix",
    "per_label_markdown",
    "per_label_metrics",
    "sigmoid",
    "summary_metrics",
]
