"""Compare binary TF-IDF SVM and DistilBERT on validation contracts.

Run beside compare_blends.py with the same two artifact paths.
Each rule is [DistilBERT scale, strict margin cutoff]. Only rule selection
is cross-fitted. The model families were explored on this validation set.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from compare_blends import load_inputs, metrics


def margins(train, val, names):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), binary=True, min_df=2,
        max_features=50000, strip_accents="unicode",
    )
    x = vectorizer.fit_transform(train.text)
    z = vectorizer.transform(val.text)
    scores = []
    for label in names:
        model = LinearSVC(C=1, class_weight="balanced", random_state=42, dual="auto")
        model.fit(x, train[label])
        scores.append(model.decision_function(z))
    return np.column_stack(scores)


def evaluate(y, groups, p, svm, scales):
    # LinearSVC outputs margins. The combined score is not a probability.
    keys = [(scale, cutoff) for scale in scales
            for cutoff in (0, -0.1, -0.2, -0.3, -0.4, 0.1)]
    flags = np.stack([svm + scale * (p - 0.5) > cutoff for scale, cutoff in keys])

    def choose(rows):
        target = y[rows]
        predicted = flags[:, rows]
        tp = (predicted * target).sum(axis=1)
        denom = predicted.sum(axis=1) + target.sum(axis=0)
        return int(np.argmax((2 * tp / denom.clip(min=1)).mean(axis=1)))

    held_out = np.zeros_like(y, dtype=bool)
    choices = []
    for fit, check in GroupKFold(5).split(p, y, groups):
        i = choose(fit)
        held_out[check] = flags[i, check]
        choices.append(keys[i])
    return dict(grouped=metrics(y, held_out), fold_rules=choices,
                candidate=keys[choose(slice(None))]), held_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    train, val, names, p, y, groups = load_inputs(args.folder, args.predictions)
    svm = margins(train, val, names)
    result = {}
    for name, scales in (("svm", [0]), ("svm_plus_distilbert", [0.25, 0.5, 1.0])):
        result[name], _ = evaluate(y, groups, p, svm, scales)
    print(json.dumps(result, indent=2))
