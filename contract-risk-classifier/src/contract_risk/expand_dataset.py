"""Expand the training dataset using previously unused CUAD clauses."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .data_prep import (
    PrepConfig,
    contract_to_rows,
    dataset_stats,
    load_cuad,
    load_splits,
)
from .labels import LABELS
from .metrics import labels_matrix

log = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for duplicate detection."""
    return " ".join(str(text).lower().split())


def verify_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Check dataset structure and contract separation."""

    contract_ids = {}

    for name in ("train", "validation", "test"):
        if name not in splits:
            raise ValueError(f"Missing {name} split.")

        df = splits[name]

        if df.empty:
            raise ValueError(f"Empty {name} split.")

        required = {
            "contract_id",
            "text",
            "labels",
            "char_start",
            "char_end",
            "n_labels",
            "row_id",
            *LABELS,
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {sorted(missing)}"
            )

        if df["contract_id"].isna().any():
            raise ValueError(f"Missing contract IDs in {name}.")

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name}.")

        y = labels_matrix(df)

        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid labels in {name}.")

        stored_labels = np.asarray(
            df["labels"].tolist(),
            dtype=int,
        )

        if not np.array_equal(y, stored_labels):
            raise ValueError(
                f"Label columns do not match stored labels in {name}."
            )

        contract_ids[name] = set(
            df["contract_id"].astype(str)
        )

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for first, second in pairs:
        overlap = contract_ids[first] & contract_ids[second]

        if overlap:
            raise ValueError(
                f"Contract overlap between {first} and {second}: "
                f"{len(overlap)}"
            )


def collect_candidates(
    contracts: list[dict],
    splits: dict[str, pd.DataFrame],
    cfg: PrepConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Find unused negative examples from training contracts."""

    train_ids = set(
        splits["train"]["contract_id"].astype(str)
    )

    existing_text = set()

    for df in splits.values():
        existing_text.update(
            normalize_text(text)
            for text in df["text"]
        )

    existing_locations = set()

    for row in splits["train"].itertuples():
        existing_locations.add(
            (
                str(row.contract_id),
                int(row.char_start),
                int(row.char_end),
            )
        )

    hard_negatives = []
    easy_negatives = []

    seen_text = set(existing_text)

    stats = {
        "source_contracts": len(contracts),
        "matched_training_contracts": 0,
        "candidate_chunks": 0,
        "existing_chunks_skipped": 0,
        "duplicate_text_skipped": 0,
        "positive_chunks_skipped": 0,
        "empty_chunks_skipped": 0,
    }

    matched_contracts = set()

    for contract in contracts:
        contract_id = str(contract["title"])

        # Only use contracts already assigned to training.
        if contract_id not in train_ids:
            continue

        matched_contracts.add(contract_id)

        rows = contract_to_rows(contract, cfg)

        for row in rows:
            stats["candidate_chunks"] += 1

            location = (
                str(row["contract_id"]),
                int(row["char_start"]),
                int(row["char_end"]),
            )

            if location in existing_locations:
                stats["existing_chunks_skipped"] += 1
                continue

            # The original preparation keeps all positive chunks.
            if row["n_labels"] > 0:
                stats["positive_chunks_skipped"] += 1
                continue

            normalized = normalize_text(row["text"])

            if not normalized:
                stats["empty_chunks_skipped"] += 1
                continue

            if normalized in seen_text:
                stats["duplicate_text_skipped"] += 1
                continue

            seen_text.add(normalized)

            for i, label in enumerate(LABELS):
                row[label] = int(row["labels"][i])

            if row["is_hard_negative"]:
                hard_negatives.append(row)
            else:
                easy_negatives.append(row)

    stats["matched_training_contracts"] = len(matched_contracts)
    stats["available_hard_negatives"] = len(hard_negatives)
    stats["available_easy_negatives"] = len(easy_negatives)

    missing_contracts = train_ids - matched_contracts

    if missing_contracts:
        raise ValueError(
            f"Could not match {len(missing_contracts)} training "
            "contracts to the original CUAD source."
        )

    return hard_negatives, easy_negatives, stats


def select_candidates(
    hard: list[dict],
    easy: list[dict],
    required: int,
    hard_share: float,
    seed: int,
) -> list[dict]:
    """Sample additional training examples without replacement."""

    if required < 0:
        raise ValueError("Required sample count cannot be negative.")

    if not 0 <= hard_share <= 1:
        raise ValueError("Hard negative share must be between 0 and 1.")

    available = len(hard) + len(easy)

    if available < required:
        raise ValueError(
            f"Requested {required:,} additional chunks, "
            f"but only {available:,} unique candidates are available."
        )

    rng = random.Random(seed)

    hard_count = min(
        len(hard),
        round(required * hard_share),
    )

    easy_count = min(
        len(easy),
        required - hard_count,
    )

    remaining = required - hard_count - easy_count

    if remaining > 0:
        extra_hard = min(
            len(hard) - hard_count,
            remaining,
        )

        hard_count += extra_hard
        remaining -= extra_hard

    if remaining > 0:
        easy_count += remaining

    selected = (
        rng.sample(hard, hard_count)
        + rng.sample(easy, easy_count)
    )

    rng.shuffle(selected)

    if len(selected) != required:
        raise RuntimeError("Incorrect number of selected candidates.")

    return selected


def expand_dataset(
    source: str | Path | None = None,
    data_dir: str | Path = "data/processed",
    output_dir: str | Path = "data/expanded",
    target_size: int = 12_000,
    hard_share: float = 0.5,
    seed: int = 42,
) -> dict:
    """Expand training data and preserve evaluation splits."""

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    if data_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "Use a separate output directory for expanded data."
        )

    print("Loading existing dataset")

    splits = load_splits(data_dir)

    verify_splits(splits)

    train_df = splits["train"].copy()
    val_df = splits["validation"].copy()
    test_df = splits["test"].copy()

    original_size = sum(
        len(df) for df in splits.values()
    )

    required = target_size - original_size

    if required <= 0:
        raise ValueError(
            "Target size must exceed the existing dataset size."
        )

    print(f"Original dataset: {original_size:,}")
    print(f"Target dataset: {target_size:,}")
    print(f"Additional chunks required: {required:,}")

    # Reuse the original chunking configuration when available.
    stats_path = data_dir / "dataset_stats.json"

    if stats_path.exists():
        original_stats = json.loads(
            stats_path.read_text(encoding="utf-8")
        )

        original_config = original_stats.get("config", {})

        supported = PrepConfig.__dataclass_fields__

        cfg = PrepConfig(
            **{
                key: value
                for key, value in original_config.items()
                if key in supported
            }
        )
    else:
        cfg = PrepConfig(
            min_chars=250,
            max_chars=1400,
            seed=seed,
        )

    print("\nLoading original CUAD contracts")

    contracts = load_cuad(source)

    print(f"Source contracts: {len(contracts):,}")

    hard, easy, candidate_stats = collect_candidates(
        contracts,
        splits,
        cfg,
    )

    print("\nCandidate statistics")

    for key, value in candidate_stats.items():
        print(f"{key}: {value:,}")

    selected = select_candidates(
        hard,
        easy,
        required,
        hard_share,
        seed,
    )

    new_rows = pd.DataFrame(selected)

    new_rows["split"] = "train"

    # Continue the original row IDs.
    next_id = max(
        int(df["row_id"].max())
        for df in splits.values()
    ) + 1

    new_rows["row_id"] = np.arange(
        next_id,
        next_id + len(new_rows),
    )

    for name in train_df.columns:
        if name not in new_rows.columns:
            raise ValueError(
                f"Unable to populate existing column: {name}"
            )

    new_rows = new_rows[train_df.columns].copy()

    expanded_train = pd.concat(
        [train_df, new_rows],
        ignore_index=True,
    )

    expanded_train = expanded_train.sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)

    expanded_splits = {
        "train": expanded_train,
        "validation": val_df,
        "test": test_df,
    }

    verify_splits(expanded_splits)

    all_rows = pd.concat(
        expanded_splits.values(),
        ignore_index=True,
    )

    if len(all_rows) != target_size:
        raise ValueError("Expanded dataset size is incorrect.")

    if not all_rows["row_id"].is_unique:
        raise ValueError("Duplicate row IDs detected.")

    # Preserve the original distribution of positive labels.
    original_counts = labels_matrix(train_df).sum(axis=0)
    expanded_counts = labels_matrix(expanded_train).sum(axis=0)

    np.testing.assert_array_equal(
        original_counts,
        expanded_counts,
    )

    # Verify that evaluation data has not changed.
    pd.testing.assert_frame_equal(
        splits["validation"],
        val_df,
    )

    pd.testing.assert_frame_equal(
        splits["test"],
        test_df,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, df in expanded_splits.items():
        path = output_dir / f"{name}.parquet"

        df.to_parquet(
            path,
            index=False,
        )

        print(f"Saved {path}")

    stats = dataset_stats(
        all_rows,
        cfg,
        n_contracts=int(all_rows["contract_id"].nunique()),
        raw_counts=candidate_stats,
    )

    stats["expansion"] = {
        "original_size": original_size,
        "target_size": target_size,
        "additional_chunks": len(new_rows),
        "added_hard_negatives": int(
            new_rows["is_hard_negative"].sum()
        ),
        "added_easy_negatives": int(
            (~new_rows["is_hard_negative"].astype(bool)).sum()
        ),
        "requested_hard_share": hard_share,
        "seed": seed,
        "validation_preserved": True,
        "test_preserved": True,
        "sampling_without_replacement": True,
    }

    (output_dir / "dataset_stats.json").write_text(
        json.dumps(
            stats,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # Check that saved parquet files can be loaded.
    saved_splits = load_splits(output_dir)

    verify_splits(saved_splits)

    for name in ("validation", "test"):
        pd.testing.assert_frame_equal(
            saved_splits[name].reset_index(drop=True),
            splits[name].reset_index(drop=True),
        )

    print("\nExpanded dataset summary")

    print(f"Total clause chunks: {len(all_rows):,}")
    print(f"Training chunks: {len(expanded_train):,}")
    print(f"Validation chunks: {len(val_df):,}")
    print(f"Test chunks: {len(test_df):,}")
    print(f"Additional chunks: {len(new_rows):,}")
    print(f"Contracts: {all_rows['contract_id'].nunique():,}")
    print(f"Risk categories: {len(LABELS)}")

    print("\nTraining label counts")

    for label, count in zip(LABELS, expanded_counts):
        print(f"{label:<32} {int(count):,}")

    print("\nContract separation checks passed.")
    print("Validation and test datasets preserved.")

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Expand the CUAD training dataset."
    )

    parser.add_argument(
        "--source",
        default=None,
    )

    parser.add_argument(
        "--data-dir",
        default="data/processed",
    )

    parser.add_argument(
        "--output-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--target-size",
        type=int,
        default=12_000,
    )

    parser.add_argument(
        "--hard-share",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    expand_dataset(
        source=args.source,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_size=args.target_size,
        hard_share=args.hard_share,
        seed=args.seed,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
