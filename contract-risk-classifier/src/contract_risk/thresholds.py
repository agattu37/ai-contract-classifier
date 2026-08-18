"""Per-category decision thresholds, tuned on validation data.

The idea in one line: 0.5 is not a decision, it is a default.

A threshold encodes how you trade a missed clause against a wasted minute of
review. Those costs are wildly different per category. Missing an uncapped
liability clause can cost more than the contract is worth; a false positive on
Governing Law costs a reviewer four seconds of glancing at a paragraph. So the
threshold for Uncapped Liability should sit *below* 0.5 and the one for Governing
Law can sit at or above it.

Two rules keep this honest:
  * Thresholds are tuned on the **validation** split and reported on **test**.
    Tuning on test is how portfolio projects accidentally report a number they
    could never reproduce.
  * The objective is F-beta, with beta taken from the category's severity
    (high severity -> beta=2, recall weighted 4x precision). The weighting comes
    from the taxonomy, not from whatever makes the chart look best.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import fbeta_score

from .labels import BY_NAME, LABELS

log = logging.getLogger(__name__)

DEFAULT_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
# Below this, a "detector" is really just flagging everything. Precision that low
# makes reviewers stop trusting the tool, which is a worse outcome than a slightly
# lower recall.
MIN_ACCEPTABLE_PRECISION = 0.25


def tune_threshold_for_label(
    y_true: np.ndarray,
    probs: np.ndarray,
    beta: float,
    grid: Sequence[float] = DEFAULT_GRID,
    min_precision: float = MIN_ACCEPTABLE_PRECISION,
) -> tuple[float, float]:
    """Best threshold for one label by F-beta, subject to a precision floor."""
    if y_true.sum() == 0:
        return 0.5, 0.0

    best_threshold, best_score = 0.5, -1.0
    for threshold in grid:
        pred = (probs > threshold).astype(int)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        if precision < min_precision and best_score > 0:
            # Once we are past the useful region, stop widening the net.
            continue
        score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold, best_score


def tune_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    labels: Sequence[str] = LABELS,
    grid: Sequence[float] = DEFAULT_GRID,
) -> dict[str, Any]:
    """Tune one threshold per label. Returns thresholds plus an audit trail."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    thresholds: list[float] = []
    detail: list[dict[str, Any]] = []
    for i, name in enumerate(labels):
        beta = BY_NAME[name].fbeta
        threshold, score = tune_threshold_for_label(
            y_true[:, i], probs[:, i], beta=beta, grid=grid
        )
        thresholds.append(threshold)
        detail.append(
            {
                "label": name,
                "severity": BY_NAME[name].severity,
                "beta": beta,
                "threshold": threshold,
                "fbeta_on_validation": score,
                "support": int(y_true[:, i].sum()),
            }
        )
        log.info(
            "%s: threshold %.2f (beta=%.1f, F-beta %.3f)", name, threshold, beta, score
        )
    return {"thresholds": thresholds, "labels": list(labels), "detail": detail}


def save_thresholds(result: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def load_thresholds(
    path: str | Path, labels: Sequence[str] = LABELS
) -> list[float]:
    """Read thresholds back, re-ordered to match the current label order.

    Re-ordering by name rather than trusting position is deliberate: if the
    taxonomy ever changes, a positional read would silently apply the liability
    threshold to the governing-law head.
    """
    path = Path(path)
    if not path.exists():
        log.warning("No tuned thresholds at %s; falling back to 0.5", path)
        return [0.5] * len(labels)
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_name = {d["label"]: d["threshold"] for d in payload["detail"]}
    missing = [name for name in labels if name not in by_name]
    if missing:
        log.warning("No tuned threshold for %s; using 0.5 for those", missing)
    return [float(by_name.get(name, 0.5)) for name in labels]


def thresholds_markdown(result: dict[str, Any]) -> str:
    rows = [
        "| Risk category | Severity | beta | Tuned threshold | Validation F-beta |",
        "|---|---|---|---|---|",
    ]
    for d in result["detail"]:
        rows.append(
            f"| {d['label']} | {d['severity']} | {d['beta']:.1f} | "
            f"{d['threshold']:.2f} | {d['fbeta_on_validation']:.3f} |"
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
