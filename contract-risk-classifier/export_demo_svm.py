"""Build the demo weights from the frozen CUAD training split."""
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from evaluate_frozen_svm import DIGEST, LABELS


def export(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the original expanded CUAD ZIP")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        train = pd.read_parquet(io.BytesIO(archive.read("train.parquet")))
    vec = TfidfVectorizer(ngram_range=(1, 2), binary=True, min_df=2,
                          max_features=50000, strip_accents="unicode")
    x = vec.fit_transform(train.text)
    models = [LinearSVC(C=1, class_weight="balanced", random_state=42,
                        dual="auto").fit(x, train[name]) for name in LABELS]
    out = Path(__file__).resolve().parent / "app" / "svm.npz"
    np.savez_compressed(out, terms=np.asarray(vec.get_feature_names_out(), dtype=str),
                        labels=np.asarray(LABELS), idf=vec.idf_,
                        coef=np.vstack([m.coef_ for m in models]),
                        bias=np.concatenate([m.intercept_ for m in models]))
    print(out)


if __name__ == "__main__":
    export(sys.argv[1])
