"""Compare validation predictions without loading the test split.

From contract-risk-classifier, use the expanded dataset and extracted
DistilBERT results artifacts:
    python compare_blends.py data/expanded results/adapter/validation_predictions.npz
The JSON output contains validation diagnostics and a candidate rule only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold


def load_inputs(folder, archive):
    train = pd.read_parquet(folder / "train.parquet")
    val = pd.read_parquet(folder / "validation.parquet")
    with np.load(archive, allow_pickle=False) as data:
        names = data["labels"].tolist()
        p = data["probabilities"].astype(float)
        y = val[names].to_numpy()
        groups = val.contract_id.astype(str).str.strip().to_numpy()
        if (not np.array_equal(groups, data["contract_ids"])
                or not np.array_equal(val.row_id.astype(str), data["row_ids"])
                or not np.array_equal(y, data["y_true"])):
            raise ValueError("Validation rows or labels differ from the prediction archive.")
    if train.contract_id.isna().any() or val.contract_id.isna().any():
        raise ValueError("Missing contract ID.")
    if set(groups).intersection(train.contract_id.astype(str).str.strip()):
        raise ValueError("Training and validation contracts overlap.")
    if p.shape != y.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid DistilBERT probabilities.")
    return train, val, names, p, y, groups


def lexical_scores(train, val, names):
    vectorizer = TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), min_df=2,
        sublinear_tf=True, strip_accents="unicode",
    )
    x = vectorizer.fit_transform(train.text)
    z = vectorizer.transform(val.text)
    scores = []
    for name in names:
        model = LogisticRegression(C=4, class_weight="balanced", max_iter=2000, random_state=42)
        model.fit(x, train[name])
        scores.append(model.predict_proba(z)[:, 1])
    return np.column_stack(scores)


def metrics(y, flags):
    return {avg: float(f1_score(y, flags, average=avg, zero_division=0))
            for avg in ("macro", "micro")}


def compare(y, groups, p, q):
    grid = {}
    for weight in (0.5, 0.25, 0.0, 0.1, 0.2, 0.3, 0.4, 0.75, 1.0):
        scores = weight * p + (1 - weight) * q
        for cutoff in (0.5, 0.45, 0.55, 0.4, 0.6):
            grid[weight, cutoff] = scores > cutoff

    def select(rows):
        def score(key):
            return f1_score(y[rows], grid[key][rows], average="macro", zero_division=0)
        return max(grid, key=score)

    # Only the blend parameters are cross-fitted. The neural checkpoint
    # was already selected on this validation set.
    flags = np.zeros_like(y, dtype=bool)
    folds = []
    for fit, check in GroupKFold(5).split(p, y, groups):
        key = select(fit)
        flags[check] = grid[key][check]
        folds.append(dict(distilbert_weight=key[0], cutoff=key[1]))
    best = select(slice(None))
    return {
        "validation_rows": len(y),
        "validation_contracts": len(set(groups)),
        "distilbert": metrics(y, grid[1, 0.5]),
        "tfidf": metrics(y, grid[0, 0.5]),
        "equal_blend": metrics(y, grid[0.5, 0.5]),
        "grouped_selection": metrics(y, flags),
        "fold_choices": folds,
        "candidate_fitted_on_all_validation": {
            "distilbert_weight": best[0], "tfidf_weight": 1 - best[0],
            "strict_cutoff": best[1], "in_sample": metrics(y, grid[best]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    train, val, names, p, y, groups = load_inputs(args.folder, args.predictions)
    q = lexical_scores(train, val, names)
    print(json.dumps(compare(y, groups, p, q), indent=2))
