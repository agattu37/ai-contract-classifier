"""Test overlapping windows within the original validation clauses.
Run with the same two arguments as compare_svm.py. Never assign a
parent's labels to individual windows or change evaluation units.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from compare_svm import evaluate, load_inputs


def windows(text, width):
    words = text.split()
    if len(words) <= width:
        return [text]
    last = len(words) - width
    starts = list(range(0, last, width // 2)) + [last]
    return [" ".join(words[i:i + width]) for i in starts]


def experiment(train, val, labels, p, y, groups):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), binary=True, min_df=2,
                                 max_features=50000, strip_accents="unicode")
    x = vectorizer.fit_transform(train.text)
    models = [LinearSVC(C=1, class_weight="balanced", random_state=42,
                        dual="auto").fit(x, train[name]) for name in labels]

    def score(texts):
        z = vectorizer.transform(texts)
        return np.column_stack([m.decision_function(z) for m in models])

    full = score(val.text)
    base, flags = evaluate(y, groups, p, full, [0])
    results = {"full": base}
    for width in (48, 96, 144):
        pieces = [windows(text, width) for text in val.text]
        starts = np.cumsum([0] + [len(v) for v in pieces[:-1]])
        local = score([part for row in pieces for part in row])
        peak = np.maximum.reduceat(local, starts, axis=0)
        for weight in (0.5, 1.0):
            pooled = (1 - weight) * full + weight * np.maximum(full, peak)
            report, pred = evaluate(y, groups, p, pooled, [0])
            report["recovered"] = int(((y == 1) & ~flags & pred).sum())
            report["lost"] = int(((y == 1) & flags & ~pred).sum())
            report["errors"] = {str(name): {
                "missed": int(((y[:, i] == 1) & ~pred[:, i]).sum()),
                "baseline_missed": int(((y[:, i] == 1) & ~flags[:, i]).sum()),
                "false_flags": int(((y[:, i] == 0) & pred[:, i]).sum()),
                "baseline_false_flags": int(((y[:, i] == 0) & flags[:, i]).sum()),
            } for i, name in enumerate(labels)}
            results[f"{width} words, peak weight {weight}"] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(experiment(*load_inputs(args.folder, args.predictions)), indent=2))
