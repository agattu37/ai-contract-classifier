"""Repeat five-fold contract splits to measure threshold and window sensitivity.
Use the same two arguments as compare_windows.py. These are validation
experiments on a fixed training set, not independent test results.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from compare_windows import windows, load_inputs


def candidates(train, val, labels):
    vec = TfidfVectorizer(ngram_range=(1, 2), binary=True, min_df=2,
                          max_features=50000, strip_accents="unicode")
    x = vec.fit_transform(train.text)
    models = [LinearSVC(C=1, class_weight="balanced", random_state=42,
                        dual="auto").fit(x, train[label]) for label in labels]

    def predict(text):
        z = vec.transform(text)
        return np.column_stack([model.decision_function(z) for model in models])

    full = predict(val.text)
    yield "full", full
    for width in (48, 96, 144):
        chunks = [windows(s, width) for s in val.text]
        offsets = np.cumsum([0] + [len(row) for row in chunks[:-1]])
        local = predict([part for row in chunks for part in row])
        peak = np.maximum(full, np.maximum.reduceat(local, offsets, axis=0))
        yield f"half-{width}", (full + peak) / 2
        yield f"peak-{width}", peak


def scores(counts):
    tp2, denominator = counts[..., 0], counts[..., 1]
    macro = (tp2 / denominator.clip(min=1)).mean(axis=-1)
    micro = tp2.sum(axis=-1) / denominator.sum(axis=-1).clip(min=1)
    return np.stack([macro, micro], axis=-1)


def run(train, val, labels, _, y, groups):
    ids = np.unique(groups)
    rules, blocks = [], []
    for name, margin in candidates(train, val, labels):
        for threshold in (0, -0.1, -0.2, -0.3, -0.4, 0.1):
            pred = margin > threshold
            counts = np.stack([2 * pred * y, pred + y.astype(int)], axis=-1)
            blocks.append([counts[groups == key].sum(axis=0) for key in ids])
            rules.append((name, threshold))
    blocks = np.array(blocks)
    total = blocks.sum(axis=1)
    families = ["full", "half-48", "half-96", "all"]
    masks = np.array([[family in (name, "all") for name, _ in rules]
                      for family in families])
    rng = np.random.default_rng(42)
    results, choices = [], Counter()
    for _ in range(100):
        held = np.zeros((len(families), len(labels), 2), dtype=int)
        for check in np.array_split(rng.permutation(len(ids)), 5):
            subset = blocks[:, check].sum(axis=1)
            fit_macro = scores(total - subset)[:, 0]
            best = np.where(masks, fit_macro, -np.inf).argmax(axis=1)
            held += subset[best]
            choices[rules[best[-1]]] += 1
        results.append(scores(held))
    results = np.array(results)
    for i, family in enumerate(families):
        delta = results[:, i, 0] - results[:, 0, 0]
        print(family, "mean macro/micro", results[:, i].mean(axis=0),
              "wins vs full", (delta > 0).sum(),
              "delta percentiles", np.percentile(delta, [5, 50, 95]))
    print("Most frequent rules", choices.most_common(5))
    print("All-validation candidate", rules[scores(total)[:, 0].argmax()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    run(*load_inputs(args.folder, args.predictions))
