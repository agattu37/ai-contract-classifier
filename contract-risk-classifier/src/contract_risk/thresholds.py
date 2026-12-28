"""Per-category threshold calibration using validation predictions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import fbeta_score

from .labels import BY_NAME, LABELS

log = logging.getLogger(__name__)


# Candidate thresholds and minimum validation precision.
DEFAULT_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
MIN_ACCEPTABLE_PRECISION = 0.25


def _validate_inputs(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)

    if y_true.shape != probs.shape:
        raise ValueError(
            f"Shape mismatch: {y_true.shape} and {probs.shape}."
        )

    if y_true.size == 0:
        raise ValueError("Validation data cannot be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain binary values.")

    if not np.isfinite(probs).all():
        raise ValueError("Probabilities contain invalid values.")

    if np.any((probs < 0) | (probs > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    return y_true.astype(int), probs


def _validate_grid(grid: Sequence[float]) -> np.ndarray:
    grid = np.asarray(grid, dtype=float)

    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("Threshold grid must be a non-empty vector.")

    if not np.isfinite(grid).all():
        raise ValueError("Threshold grid contains invalid values.")

    if np.any((grid < 0) | (grid > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")

    return np.unique(grid)


def _select_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    beta: float,
    grid: Sequence[float],
    min_precision: float,
) -> tuple[float, float, str]:
    y_true, probs = _validate_inputs(y_true, probs)
    grid = _validate_grid(grid)

    if y_true.ndim != 1:
        raise ValueError("Expected predictions for a single label.")

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Beta must be positive.")

    if not 0 <= min_precision <= 1:
        raise ValueError("Minimum precision must be between 0 and 1.")

    # Use the default threshold when validation has no positive examples.
    if y_true.sum() == 0:
        return 0.5, 0.0, "no_positive_examples"

    best_threshold = None
    best_score = -1.0

    for threshold in grid:
        pred = (probs > threshold).astype(int)

        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())

        if tp + fp == 0:
            continue

        precision = tp / (tp + fp)

        # Apply the precision requirement to every candidate.
        if precision < min_precision:
            continue

        score = float(
            fbeta_score(
                y_true,
                pred,
                beta=beta,
                zero_division=0,
            )
        )

        if score > best_score:
            best_threshold = float(threshold)
            best_score = score

    # Record when no candidate satisfies the precision requirement.
    if best_threshold is None:
        default_pred = (probs > 0.5).astype(int)

        default_score = float(
            fbeta_score(
                y_true,
                default_pred,
                beta=beta,
                zero_division=0,
            )
        )

        return 0.5, default_score, "precision_floor_unmet"

    return best_threshold, best_score, "tuned"


def tune_threshold_for_label(
    y_true: np.ndarray,
    probs: np.ndarray,
    beta: float,
    grid: Sequence[float] = DEFAULT_GRID,
    min_precision: float = MIN_ACCEPTABLE_PRECISION,
) -> tuple[float, float]:
    # Select the threshold that maximizes validation F-beta.
    threshold, score, _ = _select_threshold(
        y_true,
        probs,
        beta,
        grid,
        min_precision,
    )

    return threshold, score


def tune_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    labels: Sequence[str] = LABELS,
    grid: Sequence[float] = DEFAULT_GRID,
) -> dict[str, Any]:
    y_true, probs = _validate_inputs(y_true, probs)

    if y_true.ndim != 2:
        raise ValueError("Expected a two-dimensional label matrix.")

    if y_true.shape[1] != len(labels):
        raise ValueError(
            f"Expected {len(labels)} labels, "
            f"received {y_true.shape[1]}."
        )

    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate label names detected.")

    thresholds = []
    detail = []

    for i, name in enumerate(labels):
        if name not in BY_NAME:
            raise ValueError(f"Unknown risk category: {name}")

        # Higher severity categories can place more weight on recall.
        beta = float(BY_NAME[name].fbeta)

        threshold, score, status = _select_threshold(
            y_true[:, i],
            probs[:, i],
            beta,
            grid,
            MIN_ACCEPTABLE_PRECISION,
        )

        pred = (probs[:, i] > threshold).astype(int)
        actual = y_true[:, i]

        tp = int(((actual == 1) & (pred == 1)).sum())
        fp = int(((actual == 0) & (pred == 1)).sum())
        fn = int(((actual == 1) & (pred == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        thresholds.append(threshold)

        detail.append({
            "label": name,
            "severity": BY_NAME[name].severity,
            "beta": beta,
            "threshold": threshold,
            "fbeta_on_validation": score,
            "precision_on_validation": precision,
            "recall_on_validation": recall,
            "support": int(actual.sum()),
            "false_positives": fp,
            "false_negatives": fn,
            "status": status,
        })

        if status != "tuned":
            log.warning(
                "%s: using default threshold (%s)",
                name,
                status,
            )

        log.info(
            "%s: threshold=%.2f, F-beta=%.4f, "
            "precision=%.4f, recall=%.4f",
            name,
            threshold,
            score,
            precision,
            recall,
        )

    return {
        "thresholds": thresholds,
        "labels": list(labels),
        "detail": detail,
        "minimum_precision": MIN_ACCEPTABLE_PRECISION,
        "validation_samples": int(len(y_true)),
    }


def save_thresholds(
    result: dict[str, Any],
    path: str | Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    log.info("Saved thresholds to %s", path)

    return path


def load_thresholds(
    path: str | Path,
    labels: Sequence[str] = LABELS,
) -> list[float]:
    path = Path(path)

    if not path.exists():
        log.warning(
            "No saved thresholds found at %s. Using 0.5.",
            path,
        )

        return [0.5] * len(labels)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if "detail" not in payload:
        raise ValueError("Threshold file is missing category details.")

    by_name = {}

    # Match thresholds by label name to preserve category ordering.
    for entry in payload["detail"]:
        name = entry["label"]
        threshold = float(entry["threshold"])

        if name in by_name:
            raise ValueError(
                f"Duplicate threshold entry for {name}."
            )

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                f"Invalid threshold for {name}: {threshold}"
            )

        by_name[name] = threshold

    missing = [
        name for name in labels
        if name not in by_name
    ]

    if missing:
        log.warning(
            "Using default thresholds for missing labels: %s",
            missing,
        )

    return [
        by_name.get(name, 0.5)
        for name in labels
    ]


def thresholds_markdown(result: dict[str, Any]) -> str:
    # Generate the threshold table for the evaluation report.
    rows = [
        "| Risk category | Severity | Beta | Threshold | Validation F-beta | Status |",
        "|---|---|---:|---:|---:|---|",
    ]

    for entry in result["detail"]:
        rows.append(
            f"| {entry['label']} "
            f"| {entry['severity']} "
            f"| {entry['beta']:.1f} "
            f"| {entry['threshold']:.2f} "
            f"| {entry['fbeta_on_validation']:.4f} "
            f"| {entry.get('status', 'unknown')} |"
        )

    return "\n".join(rows)


__all__ = [
    "DEFAULT_GRID",
    "MIN_ACCEPTABLE_PRECISION",
    "load_thresholds",
    "save_thresholds",
    "thresholds_markdown",
    "tune_threshold_for_label",
    "tune_thresholds",
]
