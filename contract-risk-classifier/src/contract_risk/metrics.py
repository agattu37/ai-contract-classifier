"""Metrics for multi-label clause classification.

The headline number is macro-F1, and that choice is deliberate. Micro-F1 and
accuracy are both dominated by the frequent labels. Liability Cap has 589
positives in this dataset and Liquidated Damages has 111; a model that ignores
Liquidated Damages entirely barely dents micro-F1 but visibly damages macro-F1.
Since the rare labels are the expensive ones to miss, macro-F1 is the metric that
points the same direction as the business problem.

Accuracy is not reported anywhere in this project. On data that is ~90% negative
per label, a model predicting "no risk" for everything scores about 90% and is
worth nothing.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)

from .labels import BY_NAME, LABELS


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function.

    scipy.special.expit would do, but writing it out keeps the dependency list
    honest and makes the shape of the multi-label output explicit: one
    independent probability per label, not a softmax over labels.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def apply_thresholds(
    probs: np.ndarray, thresholds: Sequence[float] | float = 0.5
) -> np.ndarray:
    """Binarise probabilities, with a per-label threshold vector if given."""
    probs = np.asarray(probs)
    if np.isscalar(thresholds):
        return (probs > float(thresholds)).astype(int)
    thr = np.asarray(thresholds, dtype=float).reshape(1, -1)
    if thr.shape[1] != probs.shape[1]:
        raise ValueError(
            f"Got {thr.shape[1]} thresholds for {probs.shape[1]} labels."
        )
    return (probs > thr).astype(int)


def summary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None
) -> dict[str, float]:
    """The four aggregate numbers that go in the results table."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
    }
    if probs is not None:
        # Threshold-free, so it separates "the model ranks clauses well" from
        # "the threshold happens to be well placed".
        per_label_ap = []
        for i in range(y_true.shape[1]):
            if y_true[:, i].sum() > 0:
                per_label_ap.append(
                    average_precision_score(y_true[:, i], np.asarray(probs)[:, i])
                )
        out["map_macro"] = float(np.mean(per_label_ap)) if per_label_ap else 0.0
    return out


def per_label_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
    labels: Sequence[str] = LABELS,
) -> list[dict[str, Any]]:
    """Precision / recall / F1 / support per risk category, plus missed count.

    `false_negatives` is in here because it is the number a legal team would
    actually ask about: how many risky clauses did this thing walk past?
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(len(labels)))
    )
    rows = []
    for i, name in enumerate(labels):
        tp = int(((y_true[:, i] == 1) & (y_pred[:, i] == 1)).sum())
        fp = int(((y_true[:, i] == 0) & (y_pred[:, i] == 1)).sum())
        fn = int(((y_true[:, i] == 1) & (y_pred[:, i] == 0)).sum())
        row = {
            "label": name,
            # Tolerate label names outside the taxonomy so this function can also
            # be pointed at an ad-hoc label set during experiments.
            "severity": BY_NAME[name].severity if name in BY_NAME else "unknown",
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        }
        if probs is not None and y_true[:, i].sum() > 0:
            row["average_precision"] = float(
                average_precision_score(y_true[:, i], np.asarray(probs)[:, i])
            )
        rows.append(row)
    return rows


def per_label_markdown(rows: list[dict[str, Any]]) -> str:
    """Per-category table, ready to paste into the README."""
    head = (
        "| Risk category | Severity | Precision | Recall | F1 | Support | Missed (FN) |\n"
        "|---|---|---|---|---|---|---|"
    )
    body = [
        f"| {r['label']} | {r['severity']} | {r['precision']:.2f} | {r['recall']:.2f} "
        f"| {r['f1']:.2f} | {r['support']} | {r['false_negatives']} |"
        for r in rows
    ]
    return "\n".join([head, *body])


def labels_matrix(df, labels: Sequence[str] = LABELS) -> np.ndarray:
    """Pull the label columns out of a prepared DataFrame in the canonical order."""
    return df[list(labels)].to_numpy(dtype=int)


def build_compute_metrics(thresholds: Sequence[float] | float = 0.5):
    """Factory for the `compute_metrics` callback the HF Trainer expects.

    Returned as a closure rather than a bare function so the same code can
    evaluate at the default 0.5 during training and at tuned per-label
    thresholds afterwards.
    """

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, label_ids = eval_pred[0], eval_pred[1]
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = sigmoid(np.asarray(logits))
        preds = apply_thresholds(probs, thresholds)
        y_true = np.asarray(label_ids).astype(int)
        metrics = summary_metrics(y_true, preds, probs)
        # Surfacing the highest-severity label during training is a cheap way to
        # notice early that the rare, expensive category is being ignored.
        rows = per_label_metrics(y_true, preds, probs)
        for row in rows:
            if row["severity"] == "high":
                key = row["label"].split(" ")[0].lower().strip("/")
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
