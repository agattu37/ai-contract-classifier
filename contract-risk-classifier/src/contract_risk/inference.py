"""Turn a trained adapter into something that reads a contract.

This is the class the Gradio app and any future API would both use. It exists as
a separate module, not inside the app file, for one reason: the demo and the
evaluation must run the *same* preprocessing. The moment the app does its own
`text.split("\\n")` clause splitting, the numbers in your README stop describing
the thing a recruiter is clicking on.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .labels import BY_NAME, LABELS, NUM_LABELS
from .metrics import sigmoid
from .segmentation import Chunk, segment_contract
from .thresholds import load_thresholds

log = logging.getLogger(__name__)

# Minutes a reviewer spends reading one clause carefully enough to judge risk.
# Used only for the "time saved" estimate, and stated as an assumption everywhere
# it appears. See docs/ASSUMPTIONS.md.
MINUTES_PER_CLAUSE_MANUAL = 0.5


@dataclass
class ClauseFinding:
    """One flagged clause, ready to render."""

    clause_index: int
    text: str
    char_start: int
    char_end: int
    flags: list[str]
    probabilities: dict[str, float]
    max_severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause": self.clause_index,
            "risk_flags": self.flags,
            "severity": self.max_severity,
            "confidence": {k: round(v, 3) for k, v in self.probabilities.items()},
            "chars": [self.char_start, self.char_end],
            "text": self.text,
        }


@dataclass
class ContractReport:
    n_clauses: int
    findings: list[ClauseFinding]
    risk_score: float
    category_counts: dict[str, int]
    minutes_to_read_all: float
    minutes_to_read_flagged: float

    @property
    def minutes_saved(self) -> float:
        return max(0.0, self.minutes_to_read_all - self.minutes_to_read_flagged)

    def summary_text(self) -> str:
        if self.n_clauses == 0:
            return "No text to analyse."
        pct = 100 * len(self.findings) / self.n_clauses
        return (
            f"Scanned {self.n_clauses} clauses and flagged {len(self.findings)} "
            f"({pct:.0f}%). Document risk score: {self.risk_score:.0f}/100. "
            f"Reading only the flagged clauses is about "
            f"{self.minutes_to_read_flagged:.0f} minutes instead of "
            f"{self.minutes_to_read_all:.0f} - roughly {self.minutes_saved:.0f} "
            f"minutes of first-pass reading redirected. "
            f"This is triage, not legal advice: a lawyer still reads the flags."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary_text(),
            "n_clauses": self.n_clauses,
            "n_flagged": len(self.findings),
            "risk_score": round(self.risk_score, 1),
            "category_counts": self.category_counts,
            "minutes_saved_estimate": round(self.minutes_saved, 1),
            "findings": [f.to_dict() for f in self.findings],
        }


class ContractRiskAnalyzer:
    """Loads a LoRA adapter and scores contracts.

    Usage:
        analyzer = ContractRiskAnalyzer.from_pretrained("models/lora-adapter")
        report = analyzer.analyze(contract_text)
    """

    def __init__(
        self,
        model,
        tokenizer,
        thresholds: Sequence[float] | None = None,
        max_length: int = 384,
        device: str | None = None,
        labels: Sequence[str] = LABELS,
    ) -> None:
        import torch

        self.model = model
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.max_length = max_length
        self.thresholds = np.asarray(
            thresholds if thresholds is not None else [0.5] * len(self.labels),
            dtype=float,
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    # -- construction --------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        adapter_dir: str | Path,
        thresholds_path: str | Path | None = None,
        device: str | None = None,
    ) -> "ContractRiskAnalyzer":
        """Load base model + adapter, using the metadata saved at training time."""
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        adapter_dir = Path(adapter_dir)
        metadata = {}
        meta_path = adapter_dir / "run_metadata.json"
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        labels = metadata.get("labels", list(LABELS))
        max_length = metadata.get("model_config", {}).get("max_length", 384)

        peft_config = PeftConfig.from_pretrained(adapter_dir)
        base_name = peft_config.base_model_name_or_path
        base = AutoModelForSequenceClassification.from_pretrained(
            base_name,
            num_labels=len(labels),
            problem_type="multi_label_classification",
            id2label={i: name for i, name in enumerate(labels)},
            label2id={name: i for i, name in enumerate(labels)},
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
        # Merging folds the adapter into the base weights: one less indirection
        # per forward pass, which is free latency at inference time.
        try:
            model = model.merge_and_unload()
        except Exception as exc:  # pragma: no cover - depends on peft internals
            log.warning("Could not merge adapter (%s); running unmerged", exc)

        tokenizer_dir = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_name
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

        thresholds = (
            load_thresholds(thresholds_path, labels)
            if thresholds_path
            else [0.5] * len(labels)
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            thresholds=thresholds,
            max_length=max_length,
            device=device,
            labels=labels,
        )

    # -- prediction ---------------------------------------------------------

    def predict_proba(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Sigmoid probabilities for a list of clause texts."""
        import torch

        if not texts:
            return np.zeros((0, len(self.labels)))
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                encoded = self.tokenizer(
                    batch,
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits.float().cpu().numpy()
                outputs.append(logits)
        return sigmoid(np.concatenate(outputs, axis=0))

    def analyze(
        self, contract_text: str, batch_size: int = 16, max_clauses: int | None = None
    ) -> ContractReport:
        """Segment a contract, score every clause, and build the report."""
        chunks: list[Chunk] = segment_contract(contract_text)
        if max_clauses is not None:
            chunks = chunks[:max_clauses]
        if not chunks:
            return ContractReport(0, [], 0.0, {}, 0.0, 0.0)

        texts = [c.clean() for c in chunks]
        probs = self.predict_proba(texts, batch_size=batch_size)
        preds = probs > self.thresholds.reshape(1, -1)

        findings: list[ClauseFinding] = []
        counts: dict[str, int] = {}
        for i, chunk in enumerate(chunks):
            flags = [self.labels[j] for j in range(len(self.labels)) if preds[i, j]]
            if not flags:
                continue
            for flag in flags:
                counts[flag] = counts.get(flag, 0) + 1
            severities = [BY_NAME[f].severity for f in flags if f in BY_NAME]
            max_severity = (
                "high"
                if "high" in severities
                else "medium"
                if "medium" in severities
                else "low"
            )
            findings.append(
                ClauseFinding(
                    clause_index=i + 1,
                    text=texts[i],
                    char_start=chunk.start,
                    char_end=chunk.end,
                    flags=flags,
                    probabilities={
                        self.labels[j]: float(probs[i, j]) for j in range(len(self.labels)) if preds[i, j]
                    },
                    max_severity=max_severity,
                )
            )

        return ContractReport(
            n_clauses=len(chunks),
            findings=findings,
            risk_score=document_risk_score(counts),
            category_counts=counts,
            minutes_to_read_all=len(chunks) * MINUTES_PER_CLAUSE_MANUAL,
            minutes_to_read_flagged=len(findings) * MINUTES_PER_CLAUSE_MANUAL,
        )


def document_risk_score(category_counts: dict[str, int]) -> float:
    """A 0-100 severity-weighted score for one document.

    Deliberately simple and deliberately explained: a weighted count of flagged
    categories, squashed into 0-100. It is a *sorting key* for a queue of
    contracts, not a measurement of legal risk, and the README says so. An
    unexplained "risk score: 73" is the kind of number that gets a legal-tech
    product thrown out of a procurement review.
    """
    if not category_counts:
        return 0.0
    weighted = sum(
        BY_NAME[name].fn_cost for name in category_counts if name in BY_NAME
    )
    # Five high-severity categories present is already "read this properly".
    ceiling = 5 * 5.0
    return float(min(100.0, 100.0 * weighted / ceiling))


__all__ = [
    "ClauseFinding",
    "ContractReport",
    "ContractRiskAnalyzer",
    "MINUTES_PER_CLAUSE_MANUAL",
    "document_risk_score",
]
