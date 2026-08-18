"""Turn CUAD (a span-extraction QA dataset) into clause-level multi-label data.

The pipeline, in one screen:

    CUADv1.json
      -> 510 contracts, each with the full text and 41 questions
      -> keep the answer spans belonging to our 10 risk labels
      -> segment the full text into clause-sized chunks (segmentation.py)
      -> a chunk gets label c if it overlaps a span of c enough to contain it
      -> keep every positive chunk; sample negatives at a fixed ratio
      -> split by CONTRACT (never by chunk) into train / validation / test

The two decisions that make or break this file are the overlap rule and the
group split. Both are explained where they happen.
"""

from __future__ import annotations

import json
import logging
import random
import re
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from .labels import CUAD_TO_LABEL, LABELS, NUM_LABELS
from .segmentation import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    Chunk,
    overlap_chars,
    segment_contract,
)

log = logging.getLogger(__name__)

# Official release of CUAD v1 by The Atticus Project (CC BY 4.0).
CUAD_ZIP_URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip"
CUAD_JSON_IN_ZIP = "CUADv1.json"
HF_DATASET_ID = "theatticusproject/cuad-qa"

_TRAILING_INDEX = re.compile(r"_\d+$")


@dataclass
class PrepConfig:
    """Every knob for dataset construction, so a run is reproducible from one object."""

    min_chars: int = DEFAULT_MIN_CHARS
    max_chars: int = DEFAULT_MAX_CHARS
    # A chunk is positive for a label if it holds at least this share of a span...
    min_span_coverage: float = 0.5
    # ...or at least this many characters of it (for spans that straddle a cut).
    min_overlap_chars: int = 60
    # Negatives kept per positive chunk. 2.0 keeps the task realistic without
    # drowning the positives.
    negative_ratio: float = 2.0
    # Share of the negatives that must be "hard" - chunks CUAD annotated under
    # some *other* category. These are the confusable ones, e.g. a License Grant
    # paragraph that is not an IP assignment.
    hard_negative_share: float = 0.5
    test_size: float = 0.15
    val_size: float = 0.15
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def category_from_qa_id(qa_id: str) -> str:
    """'FOO_AGREEMENT__Cap On Liability_0' -> 'Cap On Liability'.

    CUAD hides the clause category in the question id. Every downstream label
    depends on parsing it correctly, which is why this is one line with a test.
    """
    tail = qa_id.split("__")[-1]
    return _TRAILING_INDEX.sub("", tail).strip()


def load_cuad(source: str | Path | None = None, cache_dir: str | Path = "data/raw") -> list[dict]:
    """Load CUAD v1 and return the raw list of contract records.

    Resolution order - the first one that works wins:
      1. `source` pointing at CUADv1.json or a zip containing it
      2. a previously downloaded copy in `cache_dir`
      3. download data.zip from the official CUAD GitHub repo
      4. the Hugging Face hub copy (`theatticusproject/cuad-qa`), regrouped

    Four routes because dataset hosting moves, and a portfolio project that
    cannot load its data six months later is not a portfolio project.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = []
    if source is not None:
        candidates.append(Path(source))
    candidates += [cache_dir / CUAD_JSON_IN_ZIP, cache_dir / "cuad_data.zip"]

    for path in candidates:
        if path.exists():
            log.info("Loading CUAD from %s", path)
            return _read_cuad_path(path)

    zip_path = cache_dir / "cuad_data.zip"
    try:
        log.info("Downloading CUAD v1 from %s", CUAD_ZIP_URL)
        import urllib.request

        urllib.request.urlretrieve(CUAD_ZIP_URL, zip_path)  # noqa: S310
        return _read_cuad_path(zip_path)
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("GitHub download failed (%s); trying the Hugging Face hub", exc)
        return _load_cuad_from_hub()


def _read_cuad_path(path: Path) -> list[dict]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith(CUAD_JSON_IN_ZIP)]
            if not names:
                raise FileNotFoundError(f"{CUAD_JSON_IN_ZIP} not found inside {path}")
            payload = json.loads(zf.read(names[0]))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    data = payload["data"] if isinstance(payload, dict) else payload
    log.info("Loaded %d contracts", len(data))
    return data


def _load_cuad_from_hub() -> list[dict]:  # pragma: no cover - network dependent
    """Rebuild the SQuAD-style structure from the flat Hugging Face rows."""
    from datasets import load_dataset

    try:
        ds = load_dataset(HF_DATASET_ID)
    except Exception:
        # Script-based datasets are gone from `datasets` v3+; the auto-converted
        # parquet branch still serves the same rows.
        ds = load_dataset(HF_DATASET_ID, revision="refs/convert/parquet")

    grouped: dict[str, dict] = {}
    for split in ds:
        for row in ds[split]:
            title = row.get("title") or row["id"].split("__")[0]
            entry = grouped.setdefault(title, {"title": title, "paragraphs": [{"context": row["context"], "qas": []}]})
            answers = row["answers"]
            spans = [
                {"text": t, "answer_start": s}
                for t, s in zip(answers["text"], answers["answer_start"])
            ]
            entry["paragraphs"][0]["qas"].append(
                {"id": row["id"], "question": row["question"], "answers": spans}
            )
    return list(grouped.values())


# ---------------------------------------------------------------------------
# Contract -> labelled chunks
# ---------------------------------------------------------------------------


@dataclass
class ContractSpans:
    """Everything we need from one CUAD contract."""

    contract_id: str
    text: str
    # label name -> list of (start, end) spans
    target_spans: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # spans annotated under CUAD categories we do NOT predict -> hard negatives
    other_spans: list[tuple[int, int]] = field(default_factory=list)


def extract_spans(contract: dict) -> ContractSpans:
    """Pull answer spans out of one contract record and split them by target/other."""
    title = contract["title"]
    paragraphs = contract["paragraphs"]
    if len(paragraphs) != 1:
        # CUAD v1 is one paragraph per contract; concatenating would corrupt offsets.
        log.warning("%s has %d paragraphs; using the first only", title, len(paragraphs))
    para = paragraphs[0]
    text = para["context"]

    result = ContractSpans(contract_id=title, text=text)
    for qa in para["qas"]:
        category = category_from_qa_id(qa["id"])
        label = CUAD_TO_LABEL.get(category)
        for answer in qa.get("answers", []):
            start = answer["answer_start"]
            end = start + len(answer["text"])
            if start < 0 or end > len(text):
                log.warning("Span out of bounds in %s (%s); skipping", title, category)
                continue
            if label is None:
                result.other_spans.append((start, end))
            else:
                result.target_spans.setdefault(label, []).append((start, end))
    return result


def label_chunk(
    chunk: Chunk, spans: ContractSpans, cfg: PrepConfig
) -> tuple[list[int], bool]:
    """Decide the 10 labels for one chunk, plus whether it is a hard negative.

    The overlap rule, which is the whole game:

      a chunk is positive for label c if some span of c overlaps it by
      at least `min_span_coverage` of that span, OR by at least
      `min_overlap_chars` characters.

    Why not "any overlap at all"? Because a two-character brush from a
    neighbouring clause would teach the model that unrelated text is a liability
    cap. Why the character floor as well? Because a 900-character clause split
    across two chunks should light up *both* chunks - at review time a human
    still needs to look at both.
    """
    labels = [0] * NUM_LABELS
    span_of = (chunk.start, chunk.end)
    for label, label_spans in spans.target_spans.items():
        idx = LABELS.index(label)
        for span in label_spans:
            shared = overlap_chars(span_of, span)
            if shared == 0:
                continue
            span_len = max(1, span[1] - span[0])
            if (
                shared / span_len >= cfg.min_span_coverage
                or shared >= cfg.min_overlap_chars
            ):
                labels[idx] = 1
                break

    is_hard_negative = False
    if not any(labels):
        is_hard_negative = any(
            overlap_chars(span_of, other) >= cfg.min_overlap_chars
            for other in spans.other_spans
        )
    return labels, is_hard_negative


def contract_to_rows(contract: dict, cfg: PrepConfig) -> list[dict]:
    """One contract -> a list of candidate rows (before negative sampling)."""
    spans = extract_spans(contract)
    rows: list[dict] = []
    for i, chunk in enumerate(segment_contract(spans.text, cfg.min_chars, cfg.max_chars)):
        labels, hard = label_chunk(chunk, spans, cfg)
        rows.append(
            {
                "contract_id": spans.contract_id,
                "chunk_index": i,
                "text": chunk.clean(),
                "char_start": chunk.start,
                "char_end": chunk.end,
                "labels": labels,
                "n_labels": sum(labels),
                "is_hard_negative": hard,
            }
        )
    return rows


def sample_negatives(rows: list[dict], cfg: PrepConfig, rng: random.Random) -> list[dict]:
    """Keep all positives; keep a controlled mix of hard and easy negatives.

    Left alone, the raw output is roughly 10% positive and 90% "boilerplate about
    invoicing addresses". Sampling negatives does two things: it keeps training
    cheap enough for a free T4, and it raises the share of *hard* negatives so the
    model has to learn the clause, not the vocabulary of the surrounding text.

    This is a training-set decision only. The test set is built from the same
    recipe so the numbers are comparable, and the demo runs on whole contracts,
    where the real class balance applies again - stated plainly in the README
    rather than buried.
    """
    positives = [r for r in rows if r["n_labels"] > 0]
    hard = [r for r in rows if r["n_labels"] == 0 and r["is_hard_negative"]]
    easy = [r for r in rows if r["n_labels"] == 0 and not r["is_hard_negative"]]

    budget = int(round(len(positives) * cfg.negative_ratio))
    n_hard = min(len(hard), int(round(budget * cfg.hard_negative_share)))
    n_easy = min(len(easy), budget - n_hard)
    # If there were not enough hard negatives, top up with easy ones (and vice versa).
    if n_hard + n_easy < budget:
        if n_hard < len(hard):
            n_hard = min(len(hard), budget - n_easy)
        elif n_easy < len(easy):
            n_easy = min(len(easy), budget - n_hard)

    kept = positives + rng.sample(hard, n_hard) + rng.sample(easy, n_easy)
    rng.shuffle(kept)
    return kept


def split_by_contract(
    contract_ids: Sequence[str], cfg: PrepConfig
) -> dict[str, str]:
    """Assign each contract to train/validation/test. Returns id -> split.

    Splitting by contract, not by chunk, is not a style preference. Clauses inside
    one contract share drafting language, defined terms and party names. Split by
    chunk and near-duplicate paragraphs land on both sides of the line, the test
    score is inflated, and the model looks better than it is. This is the most
    common silent bug in clause-classification portfolio projects.
    """
    ids = sorted(set(contract_ids))
    rng = random.Random(cfg.seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = int(round(n * cfg.test_size))
    n_val = int(round(n * cfg.val_size))
    assignment: dict[str, str] = {}
    for i, cid in enumerate(ids):
        if i < n_test:
            assignment[cid] = "test"
        elif i < n_test + n_val:
            assignment[cid] = "validation"
        else:
            assignment[cid] = "train"
    return assignment


def build_dataset(
    contracts: Iterable[dict], cfg: PrepConfig | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """CUAD records -> a single DataFrame with a `split` column, plus stats."""
    cfg = cfg or PrepConfig()
    rng = random.Random(cfg.seed)

    contracts = list(contracts)
    all_rows: list[dict] = []
    raw_counts = Counter()
    for contract in contracts:
        rows = contract_to_rows(contract, cfg)
        raw_counts["candidate_chunks"] += len(rows)
        raw_counts["positive_chunks"] += sum(1 for r in rows if r["n_labels"])
        raw_counts["hard_negative_chunks"] += sum(
            1 for r in rows if r["is_hard_negative"]
        )
        all_rows.extend(sample_negatives(rows, cfg, rng))

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise ValueError("No rows produced - check the CUAD file and PrepConfig.")

    assignment = split_by_contract(df["contract_id"].tolist(), cfg)
    df["split"] = df["contract_id"].map(assignment)

    # Explode the label vector into named columns: easier EDA, and the exact
    # format sklearn's baselines want.
    for i, name in enumerate(LABELS):
        df[name] = df["labels"].apply(lambda v, i=i: v[i])

    df = df.reset_index(drop=True)
    df.insert(0, "row_id", df.index)

    stats = dataset_stats(df, cfg, n_contracts=len(contracts), raw_counts=dict(raw_counts))
    return df, stats


def dataset_stats(
    df: pd.DataFrame,
    cfg: PrepConfig,
    n_contracts: int,
    raw_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Everything you would want on a dataset card, computed once and saved."""
    per_split = {}
    for split, part in df.groupby("split"):
        counts = {name: int(part[name].sum()) for name in LABELS}
        per_split[str(split)] = {
            "chunks": int(len(part)),
            "contracts": int(part["contract_id"].nunique()),
            "positive_chunks": int((part["n_labels"] > 0).sum()),
            "multi_label_chunks": int((part["n_labels"] > 1).sum()),
            "label_counts": counts,
        }
    label_counts = {name: int(df[name].sum()) for name in LABELS}
    nonzero = [v for v in label_counts.values() if v]
    return {
        "config": cfg.to_dict(),
        "n_contracts": n_contracts,
        "n_chunks": int(len(df)),
        "chars_per_chunk_mean": float((df["char_end"] - df["char_start"]).mean()),
        "chars_per_chunk_p95": float(
            (df["char_end"] - df["char_start"]).quantile(0.95)
        ),
        "positive_chunks": int((df["n_labels"] > 0).sum()),
        "multi_label_chunks": int((df["n_labels"] > 1).sum()),
        "label_counts": label_counts,
        "imbalance_ratio": (max(nonzero) / min(nonzero)) if nonzero else None,
        "raw_counts": raw_counts or {},
        "per_split": per_split,
    }


def save_dataset(
    df: pd.DataFrame, stats: dict[str, Any], out_dir: str | Path = "data/processed"
) -> dict[str, Path]:
    """Write parquet per split (plus a stats json) and return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, part in df.groupby("split"):
        path = out_dir / f"{split}.parquet"
        part.reset_index(drop=True).to_parquet(path, index=False)
        paths[str(split)] = path
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    paths["stats"] = stats_path
    return paths


def load_splits(
    data_dir: str | Path = "data/processed",
) -> dict[str, pd.DataFrame]:
    """Read back what `save_dataset` wrote."""
    data_dir = Path(data_dir)
    splits = {}
    for split in ("train", "validation", "test"):
        path = data_dir / f"{split}.parquet"
        if path.exists():
            splits[split] = pd.read_parquet(path)
    if not splits:
        raise FileNotFoundError(
            f"No parquet splits in {data_dir}. Run: python -m contract_risk.cli prepare-data"
        )
    return splits


def prepare(
    source: str | Path | None = None,
    out_dir: str | Path = "data/processed",
    cfg: PrepConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """End-to-end: load CUAD, build the dataset, save it."""
    contracts = load_cuad(source)
    df, stats = build_dataset(contracts, cfg)
    save_dataset(df, stats, out_dir)
    return df, stats


__all__ = [
    "CUAD_ZIP_URL",
    "ContractSpans",
    "PrepConfig",
    "build_dataset",
    "category_from_qa_id",
    "contract_to_rows",
    "dataset_stats",
    "extract_spans",
    "label_chunk",
    "load_cuad",
    "load_splits",
    "prepare",
    "sample_negatives",
    "save_dataset",
    "split_by_contract",
]
