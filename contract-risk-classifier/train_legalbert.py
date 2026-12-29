"""Fine-tune LegalBERT with LoRA on the expanded CUAD dataset."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contract_risk.data_prep import load_splits
from contract_risk.labels import LABELS
from contract_risk.metrics import (
    apply_thresholds,
    labels_matrix,
    per_label_markdown,
    per_label_metrics,
    summary_metrics,
)
from contract_risk.modeling import environment_report
from contract_risk.train import (
    TrainConfig,
    compute_pos_weights,
    train,
    validate_splits,
)

from verify_legalbert import (
    create_model_config,
    download_legalbert,
    verify_dataset,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger(__name__)


# LegalBERT configuration

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

MODEL_CONFIGURATION = {
    "name": "legalbert_qv_rank16",
    "rank": 16,
    "alpha": 32,
    "attention": "qv",
}

EXPECTED_SPLITS = {
    "train": 9241,
    "validation": 1418,
    "test": 1341,
}

EXPECTED_TOTAL = 12000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LegalBERT with LoRA on CUAD."
    )

    parser.add_argument(
        "--data-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--output-dir",
        default="models/legalbert-qv16",
    )

    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints/legalbert-qv16",
    )

    parser.add_argument(
        "--results-dir",
        default="results/legalbert-qv16",
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.06,
    )

    parser.add_argument(
        "--max-pos-weight",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--save-steps",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
    )

    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def release_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def json_default(value: Any):
    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            default=json_default,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def check_dataset(splits: dict) -> dict:
    """Validate dataset sizes and contract separation."""

    dataset_summary = {}
    contract_ids = {}

    for name, expected_size in EXPECTED_SPLITS.items():
        if name not in splits:
            raise ValueError(
                f"Missing dataset split: {name}"
            )

        df = splits[name]

        if len(df) != expected_size:
            raise ValueError(
                f"Expected {expected_size:,} samples in "
                f"{name}, received {len(df):,}."
            )

        required = {
            "text",
            "labels",
            "contract_id",
            *LABELS,
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {sorted(missing)}"
            )

        if df["contract_id"].isna().any():
            raise ValueError(
                f"Missing contract IDs in {name}."
            )

        ids = set(
            df["contract_id"].astype(str)
        )

        contract_ids[name] = ids

        dataset_summary[name] = {
            "samples": int(len(df)),
            "contracts": int(len(ids)),
        }

        log.info(
            "%s: %s samples from %s contracts",
            name,
            f"{len(df):,}",
            f"{len(ids):,}",
        )

    split_pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for first, second in split_pairs:
        overlap = (
            contract_ids[first]
            & contract_ids[second]
        )

        if overlap:
            raise ValueError(
                f"Contract leakage between {first} "
                f"and {second}: {len(overlap)} contracts."
            )

    total = sum(
        item["samples"]
        for item in dataset_summary.values()
    )

    if total != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL:,} samples, "
            f"received {total:,}."
        )

    log.info("Total dataset samples: %s", f"{total:,}")
    log.info("Dataset integrity checks passed.")

    return {
        "total_samples": total,
        "total_contracts": len(
            set().union(*contract_ids.values())
        ),
        "splits": dataset_summary,
        "contract_overlap": 0,
    }


def check_training_labels(splits: dict) -> None:
    """Check that label vectors match their named columns."""

    for name in ("train", "validation"):
        df = splits[name]

        named_labels = df[list(LABELS)].to_numpy()

        vector_labels = np.asarray(
            df["labels"].tolist(),
            dtype=np.float64,
        )

        expected_shape = (len(df), len(LABELS))

        if vector_labels.shape != expected_shape:
            raise ValueError(
                f"Invalid label shape in {name}: "
                f"{vector_labels.shape}"
            )

        if not np.isin(named_labels, [0, 1]).all():
            raise ValueError(
                f"Invalid named labels in {name}."
            )

        if not np.isin(vector_labels, [0, 1]).all():
            raise ValueError(
                f"Invalid label vectors in {name}."
            )

        if not np.array_equal(
            named_labels,
            vector_labels,
        ):
            raise ValueError(
                f"Label order mismatch in {name}."
            )

    log.info("Training label consistency checks passed.")


def get_class_weights(
    train_df,
    max_weight: float,
) -> dict:
    weights = compute_pos_weights(
        train_df,
        max_weight=max_weight,
    )

    targets = labels_matrix(train_df)
    positives = targets.sum(axis=0)

    details = {}

    for label, count, weight in zip(
        LABELS,
        positives,
        weights,
    ):
        details[label] = {
            "positive_samples": int(count),
            "negative_samples": int(
                len(train_df) - count
            ),
            "positive_weight": float(weight),
        }

        log.info(
            "%s: %d positive samples, weight %.4f",
            label,
            int(count),
            float(weight),
        )

    return details


def build_train_config(
    args: argparse.Namespace,
) -> TrainConfig:
    return TrainConfig(
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=(
            args.gradient_accumulation_steps
        ),
        weight_decay=args.weight_decay,
        warmup_fraction=args.warmup_fraction,
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=25,
        seed=args.seed,
        fp16=bool(
            args.fp16 and torch.cuda.is_available()
        ),
        max_pos_weight=args.max_pos_weight,
        early_stopping_patience=args.patience,
        dataloader_num_workers=args.num_workers,
    )


def print_configuration(
    args: argparse.Namespace,
    train_cfg: TrainConfig,
) -> None:
    effective_batch_size = (
        train_cfg.train_batch_size
        * train_cfg.gradient_accumulation_steps
    )

    log.info("Base model: %s", MODEL_NAME)
    log.info("LoRA rank: %d", MODEL_CONFIGURATION["rank"])
    log.info("LoRA alpha: %d", MODEL_CONFIGURATION["alpha"])
    log.info("Attention targets: query and value")
    log.info("Maximum sequence length: %d", args.max_length)
    log.info("Epochs: %.2f", train_cfg.epochs)
    log.info("Learning rate: %.6f", train_cfg.learning_rate)
    log.info("Batch size: %d", train_cfg.train_batch_size)
    log.info("Effective batch size: %d", effective_batch_size)
    log.info("Weight decay: %.4f", train_cfg.weight_decay)
    log.info("Warmup fraction: %.4f", train_cfg.warmup_fraction)
    log.info("Maximum positive weight: %.2f", train_cfg.max_pos_weight)
    log.info("Seed: %d", train_cfg.seed)
    log.info("FP16 enabled: %s", train_cfg.fp16)
    log.info(
        "Device: %s",
        "cuda" if torch.cuda.is_available() else "cpu",
    )


def read_training_metadata(
    adapter_dir: Path,
) -> dict:
    path = adapter_dir / "run_metadata.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Training metadata missing: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def verify_saved_adapter(
    adapter_dir: Path,
) -> None:
    required_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "run_metadata.json",
    ]

    for filename in required_files:
        path = adapter_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing adapter file: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty adapter file: {path}"
            )

    metadata = read_training_metadata(adapter_dir)

    if list(metadata["labels"]) != list(LABELS):
        raise ValueError(
            "Saved adapter label order is incorrect."
        )

    trainable = int(
        metadata["trainable_parameters"]
    )

    total = int(
        metadata["total_parameters"]
    )

    if not 0 < trainable < total:
        raise ValueError(
            "Invalid trainable parameter count."
        )

    log.info("Saved adapter verification passed.")
    log.info("Total parameters: %s", f"{total:,}")
    log.info("Trainable parameters: %s", f"{trainable:,}")
    log.info(
        "Trainable percentage: %.4f%%",
        metadata["trainable_pct"],
    )


def evaluate_validation(
    adapter_dir: Path,
    validation_df,
    batch_size: int,
    results_dir: Path,
) -> dict:
    """Reload the saved adapter and evaluate validation data."""

    from contract_risk.evaluate import predict_split
    from contract_risk.inference import ContractRiskAnalyzer

    log.info("Reloading saved LegalBERT adapter.")

    analyzer = ContractRiskAnalyzer.from_pretrained(
        str(adapter_dir)
    )

    probabilities = np.asarray(
        predict_split(
            analyzer,
            validation_df,
            batch_size=batch_size,
        )
    )

    expected_shape = (
        len(validation_df),
        len(LABELS),
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Unexpected probability shape: "
            f"{probabilities.shape}"
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Predictions contain non-finite values."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Predictions fall outside [0, 1]."
        )

    y_true = labels_matrix(validation_df)

    predictions = apply_thresholds(
        probabilities,
        0.5,
    )

    summary = summary_metrics(
        y_true,
        predictions,
        probabilities,
    )

    rows = per_label_metrics(
        y_true,
        predictions,
        probabilities,
    )

    results = {
        "model": MODEL_NAME,
        "configuration": MODEL_CONFIGURATION,
        "split": "validation",
        "threshold": 0.5,
        "samples": int(len(validation_df)),
        "summary": summary,
        "per_label": rows,
    }

    write_json(
        results,
        results_dir / "validation_evaluation.json",
    )

    row_ids = (
        validation_df["row_id"].astype(str).to_numpy(dtype=str)
        if "row_id" in validation_df.columns
        else np.arange(len(validation_df)).astype(str)
    )

    np.savez_compressed(
        results_dir / "validation_predictions.npz",
        probabilities=probabilities,
        y_true=y_true,
        predictions=predictions,
        labels=np.asarray(LABELS, dtype=str),
        row_ids=row_ids,
        contract_ids=validation_df[
            "contract_id"
        ].to_numpy(dtype=str),
    )

    log.info(
        "Validation macro F1: %.4f",
        summary["f1_macro"],
    )

    log.info(
        "Validation micro F1: %.4f",
        summary["f1_micro"],
    )

    for row in rows:
        log.info(
            "%s | Precision %.4f | Recall %.4f | F1 %.4f",
            row["label"],
            row["precision"],
            row["recall"],
            row["f1"],
        )

    del analyzer
    release_memory()

    return results


def plot_training_history(
    metadata: dict,
    results_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    history = (
        metadata.get("evaluation_history")
        or metadata.get("log_history")
        or []
    )

    evaluations = [
        row for row in history
        if "eval_f1_macro" in row
        and "step" in row
    ]

    # The final evaluation can repeat the last training step
    # after the best checkpoint has been restored.
    unique_steps = {}

    for row in evaluations:
        step = int(row["step"])

        if step not in unique_steps:
            unique_steps[step] = row

    evaluations = [
        unique_steps[step]
        for step in sorted(unique_steps)
    ]

    if not evaluations:
        log.warning(
            "No evaluation history available for plotting."
        )
        return

    steps = [
        row["step"] for row in evaluations
    ]

    macro_f1 = [
        row["eval_f1_macro"] for row in evaluations
    ]

    micro_f1 = [
        row.get("eval_f1_micro", np.nan)
        for row in evaluations
    ]

    losses = [
        row.get("eval_loss", np.nan)
        for row in evaluations
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
    )

    axes[0].plot(
        steps,
        macro_f1,
        marker="o",
        label="Macro F1",
        color="#2563eb",
    )

    axes[0].plot(
        steps,
        micro_f1,
        marker="o",
        label="Micro F1",
        color="#059669",
    )

    axes[0].set_title("Validation F1")
    axes[0].set_xlabel("Optimizer steps")
    axes[0].set_ylabel("F1 score")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        steps,
        losses,
        marker="o",
        color="#dc2626",
    )

    axes[1].set_title("Validation loss")
    axes[1].set_xlabel("Optimizer steps")
    axes[1].set_ylabel("Weighted BCE loss")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        results_dir / "training_history.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_category_scores(
    rows: list[dict],
    results_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    rows = sorted(
        rows,
        key=lambda row: row["f1"],
    )

    names = [row["label"] for row in rows]
    scores = [row["f1"] for row in rows]

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    bars = ax.barh(
        names,
        scores,
        color="#3569a8",
    )

    for bar, score in zip(bars, scores):
        ax.text(
            score + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Validation F1")
    ax.set_title(
        "LegalBERT LoRA performance by risk category"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        results_dir / "validation_per_label_f1.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def generate_report(
    dataset: dict,
    metadata: dict,
    evaluation: dict,
    elapsed_seconds: float,
    results_dir: Path,
) -> None:
    summary = evaluation["summary"]
    train_config = metadata["train_config"]

    lines = [
        "# LegalBERT LoRA training report",
        "",
        "## Dataset",
        "",
        "| Split | Samples | Contracts |",
        "|---|---:|---:|",
    ]

    for name, details in dataset["splits"].items():
        lines.append(
            f"| {name} | {details['samples']:,} | "
            f"{details['contracts']:,} |"
        )

    lines.extend([
        f"| Total | {dataset['total_samples']:,} | "
        f"{dataset['total_contracts']:,} |",
        "",
        "## Training configuration",
        "",
        "| Setting | Value |",
        "|---|---:|",
        f"| Base model | {MODEL_NAME} |",
        f"| LoRA rank | {MODEL_CONFIGURATION['rank']} |",
        f"| LoRA alpha | {MODEL_CONFIGURATION['alpha']} |",
        "| Attention projections | Query and value |",
        f"| Maximum epochs | {train_config['epochs']} |",
        f"| Learning rate | {train_config['learning_rate']} |",
        f"| Batch size | {train_config['train_batch_size']} |",
        f"| Total parameters | {metadata['total_parameters']:,} |",
        f"| Trainable parameters | "
        f"{metadata['trainable_parameters']:,} |",
        f"| Trainable percentage | "
        f"{metadata['trainable_pct']:.4f}% |",
        f"| Training time | {elapsed_seconds / 60:.2f} minutes |",
        "",
        "## Validation results",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Macro F1 | {summary['f1_macro']:.4f} |",
        f"| Micro F1 | {summary['f1_micro']:.4f} |",
    ])

    optional_metrics = {
        "precision_macro": "Macro precision",
        "recall_macro": "Macro recall",
        "map_macro": "Mean average precision",
        "hamming_loss": "Hamming loss",
        "subset_accuracy": "Subset accuracy",
    }

    for key, name in optional_metrics.items():
        if key in summary:
            lines.append(
                f"| {name} | {summary[key]:.4f} |"
            )

    lines.extend([
        "",
        "## Results by risk category",
        "",
        per_label_markdown(evaluation["per_label"]),
        "",
        "## Evaluation protocol",
        "",
        "- Contracts are separated across dataset splits.",
        "- Class weights are calculated from training data.",
        "- Checkpoints are selected using validation macro F1.",
        "- Validation predictions use a threshold of 0.5.",
        "- The held-out test split has not been scored.",
        "",
    ])

    report = "\n".join(lines)

    report_path = results_dir / "training_report.md"

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    github_summary = os.environ.get(
        "GITHUB_STEP_SUMMARY"
    )

    if github_summary:
        with open(
            github_summary,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(report)
            file.write("\n")

    print("\n" + report)


def main() -> None:
    args = parse_args()

    os.chdir(ROOT)

    set_random_seed(args.seed)

    results_dir = Path(args.results_dir)
    adapter_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    adapter_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log.info("Starting LegalBERT LoRA training.")
    log.info("Loading expanded CUAD dataset.")

    splits = load_splits(args.data_dir)

    dataset = check_dataset(splits)

    # Reuse the dataset verification from the earlier workflow.
    verify_dataset(splits)

    check_training_labels(splits)

    training_splits = {
        "train": splits["train"],
        "validation": splits["validation"],
    }

    validate_splits(training_splits)

    write_json(
        dataset,
        results_dir / "dataset_summary.json",
    )

    weights = get_class_weights(
        training_splits["train"],
        args.max_pos_weight,
    )

    write_json(
        weights,
        results_dir / "class_weights.json",
    )

    log.info("Preparing LegalBERT SafeTensors checkpoint.")

    checkpoint_info = download_legalbert()

    model_cfg = create_model_config(
        MODEL_CONFIGURATION,
        args.max_length,
    )

    train_cfg = build_train_config(args)

    print_configuration(
        args,
        train_cfg,
    )

    configuration = {
        "base_model": MODEL_NAME,
        "architecture": MODEL_CONFIGURATION,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "environment": environment_report(),
        "dataset": dataset,
        "checkpoint_info": checkpoint_info,
    }

    write_json(
        configuration,
        results_dir / "experiment_config.json",
    )

    if args.resume:
        checkpoints = list(
            checkpoint_dir.glob("checkpoint-*")
        )

        if not checkpoints:
            raise FileNotFoundError(
                "Resume requested but no checkpoints were found."
            )

        log.info("Resuming from the latest checkpoint.")

    release_memory()

    start_time = time.perf_counter()

    log.info("Beginning fine-tuning.")

    metrics = train(
        training_splits,
        model_cfg,
        train_cfg,
        resume=args.resume,
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    log.info(
        "Training finished in %.2f minutes.",
        elapsed_seconds / 60,
    )

    write_json(
        metrics,
        results_dir / "validation_metrics.json",
    )

    verify_saved_adapter(adapter_dir)

    metadata = read_training_metadata(
        adapter_dir
    )

    write_json(
        metadata,
        results_dir / "run_metadata.json",
    )

    release_memory()

    evaluation = evaluate_validation(
        adapter_dir=adapter_dir,
        validation_df=training_splits["validation"],
        batch_size=args.eval_batch_size,
        results_dir=results_dir,
    )

    # Compare validation scores before and after saving.
    if "eval_f1_macro" in metrics:
        original_score = float(
            metrics["eval_f1_macro"]
        )

        reloaded_score = float(
            evaluation["summary"]["f1_macro"]
        )

        difference = abs(
            original_score - reloaded_score
        )

        reload_check = {
            "trainer_macro_f1": original_score,
            "reloaded_macro_f1": reloaded_score,
            "absolute_difference": difference,
            "tolerance": 0.0001,
            "passed": difference <= 0.0001,
        }

        write_json(
            reload_check,
            results_dir / "adapter_reload_check.json",
        )

        if difference > 0.0001:
            raise RuntimeError(
                "Reloaded adapter validation F1 differs "
                "from the original model. "
                f"Difference: {difference:.6f}"
            )

        log.info("Adapter reload consistency check passed.")

    plot_training_history(
        metadata,
        results_dir,
    )

    plot_category_scores(
        evaluation["per_label"],
        results_dir,
    )

    generate_report(
        dataset=dataset,
        metadata=metadata,
        evaluation=evaluation,
        elapsed_seconds=elapsed_seconds,
        results_dir=results_dir,
    )

    final_summary = {
        "status": "completed",
        "model": MODEL_NAME,
        "configuration": MODEL_CONFIGURATION,
        "dataset_samples": dataset["total_samples"],
        "training_samples": len(training_splits["train"]),
        "validation_samples": len(
            training_splits["validation"]
        ),
        "test_samples": len(splits["test"]),
        "test_evaluated": False,
        "training_seconds": elapsed_seconds,
        "trainable_parameters": metadata[
            "trainable_parameters"
        ],
        "total_parameters": metadata[
            "total_parameters"
        ],
        "trainable_pct": metadata["trainable_pct"],
        "best_checkpoint": metadata.get(
            "best_checkpoint"
        ),
        "best_validation_metric": metadata.get(
            "best_metric"
        ),
        "validation_results": evaluation["summary"],
    }

    write_json(
        final_summary,
        results_dir / "training_summary.json",
    )

    log.info("LegalBERT training completed successfully.")
    log.info("Adapter saved to %s", adapter_dir)
    log.info("Results saved to %s", results_dir)
    log.info("Held-out test data remains unevaluated.")


if __name__ == "__main__":
    main()
