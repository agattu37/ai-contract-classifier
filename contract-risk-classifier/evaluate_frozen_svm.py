"""Run python evaluate_frozen_svm.py data.zip > svm_test_report.md.

Use the expanded-cuad-dataset ZIP from Actions run 52369387758.
The 96-word half-peak rule and -0.2 cutoff were chosen on validation.
"""
import hashlib
import io
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

from compare_windows import windows

DIGEST = "9cfd21351c27bb71aeb3e74fa455d1966dda1c1e38a8d148eb8f2442d229bf73"
LABELS = ["Uncapped Liability", "Liability Cap", "Liquidated Damages",
          "Auto-Renewal", "Termination for Convenience", "Change of Control",
          "Anti-Assignment", "Non-Compete / Exclusivity", "IP Ownership Transfer",
          "Governing Law"]


def evaluate(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the original expanded CUAD artifact.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        frames = [pd.read_parquet(io.BytesIO(archive.read(name + ".parquet")))
                  for name in ("train", "validation", "test")]
    train, val, test = frames
    groups = []
    for df, size, count in zip(frames, (9241, 1418, 1341), (327, 70, 70)):
        ids = df.contract_id.astype(str).str.strip()
        if len(df) != size or ids.nunique() != count or df.contract_id.isna().any() or ids.eq("").any():
            raise ValueError("Unexpected split or missing contract ID.")
        groups.append(set(ids))
        if not np.array_equal(df[LABELS].values, np.asarray(df.labels.tolist())):
            raise ValueError("Label order mismatch.")
    if any(a & b for a, b in combinations(groups, 2)):
        raise ValueError("Shared contract IDs.")

    vec = TfidfVectorizer(ngram_range=(1, 2), binary=True, min_df=2,
                          max_features=50000, strip_accents="unicode")
    x = vec.fit_transform(train.text)
    models = [LinearSVC(C=1, class_weight="balanced", random_state=42,
                        dual="auto").fit(x, train[name]) for name in LABELS]

    def score(texts):
        z = vec.transform(texts)
        return np.column_stack([m.decision_function(z) for m in models])

    full = score(test.text)
    parts = [windows(text, 96) for text in test.text]
    starts = np.cumsum([0] + [len(row) for row in parts[:-1]])
    local = score([piece for row in parts for piece in row])
    peak = np.maximum.reduceat(local, starts, axis=0)
    pred = (full + np.maximum(full, peak)) / 2 > -0.2
    y = test[LABELS].values.astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, average=None, zero_division=0)
    shared = int(test.text.isin(set(train.text) | set(val.text)).sum())
    print("# Expanded CUAD held-out evaluation\n")
    print("Binary TF-IDF + linear SVM, 96-word windows, 50% peak weight, strict cutoff −0.2.")
    print("\n9,241 training clauses, 1,418 validation clauses and 1,341 test clauses.")
    print("The 327 training, 70 validation and 70 test contracts have disjoint IDs.")
    print(f"Exact test texts also present in training or validation: {shared} rows.")
    print("\nValidation selected the rule. Only training rows fitted the vectorizer and classifiers.")
    print("Scores describe this sampled clause dataset. DistilBERT and LegalBERT were excluded.\n")
    for avg in ("macro", "micro"):
        print(f"- {avg.title()} F1 {f1_score(y, pred, average=avg):.2%}")
    print("\n| Category | Precision | Recall | F1 | Support | Missed | False flags |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for i, name in enumerate(LABELS):
        tp = int((y[:, i] * pred[:, i]).sum())
        print(f"| {name} | {precision[i]:.2%} | {recall[i]:.2%} | {f1[i]:.2%} | "
              f"{support[i]} | {support[i]-tp} | {pred[:, i].sum()-tp} |")
    print(f"\nReproduce with scikit-learn {sklearn.__version__}, NumPy {np.__version__}, "
          f"pandas {pd.__version__} and the original expanded-cuad-dataset ZIP from "
          "[run 52369387758](https://github.com/agattu37/ai-contract-classifier/actions/runs/52369387758).")
    print("\n`python evaluate_frozen_svm.py data.zip`")


if __name__ == "__main__":
    evaluate(sys.argv[1])
