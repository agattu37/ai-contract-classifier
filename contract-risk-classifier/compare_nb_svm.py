"""Compare binary TF-IDF and log-count weighted SVMs on validation only.

Run with the same arguments as compare_svm.py. The paired bootstrap
resamples whole contracts, conditional on the fitted validation rules.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from compare_svm import evaluate, load_inputs, margins


def weighted_scores(train, val, labels):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=50000,
        sublinear_tf=True, strip_accents="unicode",
    )
    x = vectorizer.fit_transform(train.text)
    z = vectorizer.transform(val.text)

    def frequency(mask):
        counts = np.asarray(x[mask].sum(axis=0)).ravel() + 0.1
        return counts / counts.sum()

    scores = []
    for label in labels:
        positive = train[label].to_numpy() == 1
        ratio = np.log(frequency(positive) / frequency(~positive))
        model = LinearSVC(C=0.5, class_weight="balanced", random_state=42, dual="auto")
        model.fit(x.multiply(ratio), positive)
        scores.append(model.decision_function(z.multiply(ratio)))
    return np.column_stack(scores)


def paired_interval(y, groups, baseline, candidate):
    ids = np.unique(groups)
    samples = np.random.default_rng(42).integers(len(ids), size=(5000, len(ids)))

    def macro(flags):
        counts = np.stack([2 * y * flags, y.astype(int) + flags], axis=1)
        blocks = np.stack([counts[groups == key].sum(axis=0) for key in ids])
        totals = blocks[samples].sum(axis=1)
        return (totals[:, 0] / totals[:, 1].clip(min=1)).mean(axis=1)

    return np.quantile(macro(candidate) - macro(baseline), [0.025, 0.975]).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    train, val, labels, p, y, groups = load_inputs(args.folder, args.predictions)
    base = margins(train, val, labels)
    blend = (base + weighted_scores(train, val, labels)) / 2
    # Zero scale excludes neural scores from both SVMs.
    original, a = evaluate(y, groups, p, base, [0])
    combined, b = evaluate(y, groups, p, blend, [0])
    print(json.dumps(dict(original=original, combined=combined,
                          macro_delta_interval=paired_interval(y, groups, a, b)), indent=2))
