"""Two baselines, so "macro-F1 0.7x" means something.

Without a control group, a reported score is unreadable. These two answer the
only questions that matter about a headline number:

  Baseline A - always predict "no risk". This is the floor. It shows what the
  data's class balance alone buys you, and it is the reason accuracy is never
  reported in this project.

  Baseline B - TF-IDF + logistic regression, one classifier per label. This is
  the real bar. Legal clauses are full of giveaway phrases ("shall not exceed",
  "automatically renew", "governed by the laws of"), and bag-of-words models eat
  that kind of signal for breakfast. If the fine-tuned transformer cannot beat
  this, the transformer is not earning its complexity - and being able to say
  that out loud is worth more in an interview than a big number.

Baseline B trains in well under a minute on CPU, so there is no excuse to skip it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .labels import LABELS
from .metrics import (
    labels_matrix,
    per_label_markdown,
    per_label_metrics,
    summary_metrics,
)

log = logging.getLogger(__name__)


@dataclass
class BaselineConfig:
    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    sublinear_tf: bool = True
    C: float = 4.0
    # Without this, logistic regression on a 5% positive label mostly predicts
    # zero and recall collapses. It is the sklearn equivalent of the pos_weight
    # trick used in the transformer's loss, so the comparison stays fair.
    class_weight: str | None = "balanced"
    max_iter: int = 2000
    seed: int = 42


def majority_baseline(y_true: np.ndarray) -> dict[str, Any]:
    """Predict the majority class for every label (in practice: all zeros)."""
    majority = (y_true.mean(axis=0) > 0.5).astype(int)
    y_pred = np.tile(majority, (len(y_true), 1))
    return {
        "name": "Baseline A - majority class",
        "summary": summary_metrics(y_true, y_pred),
        "per_label": per_label_metrics(y_true, y_pred),
    }


def build_tfidf_model(cfg: BaselineConfig) -> Pipeline:
    """One shared vectoriser, one independent logistic regression per label.

    Independent per-label classifiers are the correct shape for a multi-label
    problem: a clause can be an IP assignment *and* an exclusivity restriction,
    so the labels must not compete for a single softmax.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=cfg.max_features,
                    ngram_range=cfg.ngram_range,
                    min_df=cfg.min_df,
                    sublinear_tf=cfg.sublinear_tf,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
        ]
    )


def train_tfidf_baseline(
    train_df: pd.DataFrame, cfg: BaselineConfig | None = None
) -> tuple[TfidfVectorizer, list[LogisticRegression]]:
    cfg = cfg or BaselineConfig()
    vectoriser = build_tfidf_model(cfg).named_steps["tfidf"]
    x_train = vectoriser.fit_transform(train_df["text"].tolist())
    y_train = labels_matrix(train_df)

    models: list[LogisticRegression] = []
    for i, name in enumerate(LABELS):
        clf = LogisticRegression(
            C=cfg.C,
            class_weight=cfg.class_weight,
            max_iter=cfg.max_iter,
            random_state=cfg.seed,
        )
        clf.fit(x_train, y_train[:, i])
        log.info("fitted baseline for %s (%d positives)", name, int(y_train[:, i].sum()))
        models.append(clf)
    return vectoriser, models


def predict_proba(
    vectoriser: TfidfVectorizer, models: list[LogisticRegression], texts: list[str]
) -> np.ndarray:
    x = vectoriser.transform(texts)
    return np.column_stack([m.predict_proba(x)[:, 1] for m in models])


def run_baselines(
    splits: dict[str, pd.DataFrame],
    cfg: BaselineConfig | None = None,
    out_dir: str | Path = "results",
    eval_split: str = "test",
) -> dict[str, Any]:
    """Fit both baselines on train, score them on `eval_split`, save the results."""
    cfg = cfg or BaselineConfig()
    train_df = splits["train"]
    eval_df = splits[eval_split]
    y_eval = labels_matrix(eval_df)

    results: dict[str, Any] = {
        "config": {**cfg.__dict__, "eval_split": eval_split},
        "n_train": int(len(train_df)),
        "n_eval": int(len(eval_df)),
    }
    results["majority"] = majority_baseline(y_eval)

    vectoriser, models = train_tfidf_baseline(train_df, cfg)
    probs = predict_proba(vectoriser, models, eval_df["text"].tolist())
    y_pred = (probs > 0.5).astype(int)
    results["tfidf_logreg"] = {
        "name": "Baseline B - TF-IDF + logistic regression",
        "summary": summary_metrics(y_eval, y_pred, probs),
        "per_label": per_label_metrics(y_eval, y_pred, probs),
        "vocabulary_size": int(len(vectoriser.vocabulary_)),
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "baseline_per_label.md").write_text(
        "# Baseline B - TF-IDF + logistic regression (per category)\n\n"
        + per_label_markdown(results["tfidf_logreg"]["per_label"])
        + "\n",
        encoding="utf-8",
    )
    return results


def top_features(
    vectoriser: TfidfVectorizer,
    models: list[LogisticRegression],
    label: str,
    k: int = 12,
) -> list[tuple[str, float]]:
    """The n-grams the baseline leans on for one label.

    Useful for two reasons: it is a free sanity check that the labels are not
    noise (if "automatically renew" is not near the top for Auto-Renewal, suspect
    the pipeline), and it gives the demo something to say about interpretability
    without a SHAP dependency.
    """
    idx = LABELS.index(label)
    coefs = models[idx].coef_[0]
    names = vectoriser.get_feature_names_out()
    order = np.argsort(coefs)[::-1][:k]
    return [(str(names[i]), float(coefs[i])) for i in order]


__all__ = [
    "BaselineConfig",
    "majority_baseline",
    "predict_proba",
    "run_baselines",
    "top_features",
    "train_tfidf_baseline",
]
