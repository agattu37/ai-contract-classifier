"""Frozen, CPU-only 96-word SVM inference for the Gradio demo."""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from contract_risk.labels import LABELS
from contract_risk.segmentation import segment_contract


class WindowSVM:
    def __init__(self, path=Path(__file__).with_name("svm.npz")):
        with np.load(path, allow_pickle=False) as data:
            if data["labels"].tolist() != list(LABELS):
                raise ValueError("Unexpected SVM label order.")
            self.vec = TfidfVectorizer(
                vocabulary=data["terms"].tolist(), ngram_range=(1, 2),
                binary=True, strip_accents="unicode",
            )
            self.vec.idf_ = data["idf"]
            self.coef = data["coef"]
            self.bias = data["bias"]

    def score(self, texts):
        return self.vec.transform(texts) @ self.coef.T + self.bias

    def analyze(self, text):
        chunks = [c.clean() for c in segment_contract(text)]
        if not chunks:
            return [], np.empty((0, len(LABELS)))
        pieces, starts = [], []
        for chunk in chunks:
            words = chunk.split()
            last = max(0, len(words) - 96)
            starts.append(len(pieces))
            for i in [*range(0, last, 48), last]:
                pieces.append(" ".join(words[i:i + 96]))
        full = self.score(chunks)
        peak = np.maximum.reduceat(self.score(pieces), starts, axis=0)
        return chunks, (full + np.maximum(full, peak)) / 2
