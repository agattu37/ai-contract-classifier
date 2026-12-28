"""LoRA fine-tuning for multi-label contract risk classification."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .labels import LABELS, NUM_LABELS
from .metrics import build_compute_metrics, labels_matrix
from .modeling import (
    ModelConfig,
    build_model,
    build_training_arguments,
    count_parameters,
    environment_report,
    trainer_kwargs_for_processor,
)

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    # Training and checkpoint settings
    output_dir: str = "models/lora-adapter"
    checkpoint_dir: str = "checkpoints"
    epochs: float = 6.0
    learning_rate: float = 3e-4
    train_batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    weight_decay: float = 0.01
    warmup_fraction: float = 0.06
    save_steps: int = 100
    save_total_limit: int = 2
    logging_steps: int = 25
    seed: int = 42
    fp16: bool = True
    max_pos_weight: float = 8.0
    early_stopping_patience: int = 3
    dataloader_num_workers: int = 2

    def __post_init__(self):
        if self.epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if self.train_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("Batch sizes must be positive.")

        if self.gradient_accumulation_steps < 1:
            raise ValueError("Invalid gradient accumulation steps.")

        if not 0 <= self.warmup_fraction <= 1:
            raise ValueError("Warmup fraction must be between 0 and 1.")

        if self.save_steps < 1:
            raise ValueError("Save steps must be positive.")

        if self.max_pos_weight < 1:
            raise ValueError("Maximum positive weight must be at least 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    # Require separate training and validation datasets.
    for name in ("train", "validation"):
        if name not in splits or splits[name].empty:
            raise ValueError(f"Missing or empty {name} split.")

    for name, df in splits.items():
        required = {"text", "labels"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {sorted(missing)}"
            )

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name} split.")

        if df["text"].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty text in {name} split.")

        labels = labels_matrix(df)

        if labels.ndim != 2 or labels.shape[1] != NUM_LABELS:
            raise ValueError(
                f"Expected {NUM_LABELS} labels per sample in {name}."
            )

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"Invalid label values in {name}.")

    # Check that contracts are separated across dataset splits.
    contract_ids = {}

    for name, df in splits.items():
        if "contract_id" in df.columns:
            if df["contract_id"].isna().any():
                raise ValueError(f"Missing contract IDs in {name}.")

            contract_ids[name] = set(df["contract_id"].astype(str))

    names = list(contract_ids)

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = contract_ids[first] & contract_ids[second]

            if overlap:
                raise ValueError(
                    f"Data leakage between {first} and {second}: "
                    f"{len(overlap)} shared contracts."
                )


def tokenize_splits(
    splits: dict[str, pd.DataFrame],
    tokenizer,
    model_cfg: ModelConfig,
):
    from datasets import Dataset

    def encode(batch: dict[str, list]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=model_cfg.max_length,
            padding=False,
        )

        # BCE loss requires floating-point labels.
        encoded["labels"] = [
            [float(value) for value in row]
            for row in batch["labels"]
        ]

        return encoded

    tokenized = {}

    for name, df in splits.items():
        ds = Dataset.from_pandas(
            df[["text", "labels"]].reset_index(drop=True),
            preserve_index=False,
        )

        tokenized[name] = ds.map(
            encode,
            batched=True,
            remove_columns=ds.column_names,
            desc=f"Tokenizing {name}",
        )

    return tokenized


def compute_pos_weights(
    train_df: pd.DataFrame,
    max_weight: float = 8.0,
) -> np.ndarray:
    # Calculate class weights using training labels only.
    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if max_weight < 1:
        raise ValueError("Maximum weight must be at least 1.")

    y = labels_matrix(train_df)

    positives = y.sum(axis=0).astype(float)
    negatives = len(y) - positives

    ratios = np.divide(
        negatives,
        positives,
        out=np.ones_like(positives),
        where=positives > 0,
    )

    # Square-root weighting reduces the effect of class imbalance
    # without giving rare categories excessively large weights.
    weights = np.sqrt(ratios)

    for label, count in zip(LABELS, positives):
        if count == 0:
            log.warning("No positive training examples for %s", label)

    return np.clip(weights, 1.0, max_weight)


def build_trainer(
    tokenized,
    tokenizer,
    model,
    cfg: TrainConfig,
    pos_weights: np.ndarray | None = None,
    thresholds: float = 0.5,
):
    import torch
    from torch import nn
    from transformers import DataCollatorWithPadding, Trainer
    from transformers.trainer_callback import EarlyStoppingCallback

    class WeightedBCETrainer(Trainer):
        def __init__(self, *args, pos_weight=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._pos_weight = pos_weight
            self.model_accepts_loss_kwargs = False

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs=False,
            **kwargs,
        ):
            labels = inputs["labels"]

            # Keep labels separate from model inputs.
            model_inputs = {
                key: value
                for key, value in inputs.items()
                if key != "labels"
            }

            outputs = model(**model_inputs)
            logits = outputs.logits

            weight = (
                self._pos_weight.to(logits.device)
                if self._pos_weight is not None
                else None
            )

            loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)

            loss = loss_fn(
                logits.float(),
                labels.float().to(logits.device),
            )

            return (loss, outputs) if return_outputs else loss

    if "train" not in tokenized or len(tokenized["train"]) == 0:
        raise ValueError("Training dataset is required.")

    if "validation" not in tokenized or len(tokenized["validation"]) == 0:
        raise ValueError(
            "A separate validation dataset is required for model selection."
        )

    train_ds = tokenized["train"]
    eval_ds = tokenized["validation"]

    # Estimate the number of optimizer updates.
    effective_batch_size = (
        cfg.train_batch_size * cfg.gradient_accumulation_steps
    )

    steps_per_epoch = max(
        1,
        math.ceil(len(train_ds) / effective_batch_size),
    )

    total_steps = max(
        1,
        math.ceil(steps_per_epoch * cfg.epochs),
    )

    # Ensure shorter training runs also produce checkpoints.
    checkpoint_interval = min(
        cfg.save_steps,
        steps_per_epoch,
        total_steps,
    )

    use_fp16 = bool(cfg.fp16 and torch.cuda.is_available())

    args = build_training_arguments(
        output_dir=cfg.checkpoint_dir,
        eval_strategy="steps",
        eval_steps=checkpoint_interval,
        save_strategy="steps",
        save_steps=checkpoint_interval,
        save_total_limit=cfg.save_total_limit,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        warmup_steps=int(total_steps * cfg.warmup_fraction),
        logging_steps=cfg.logging_steps,
        fp16=use_fp16,
        seed=cfg.seed,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        dataloader_num_workers=cfg.dataloader_num_workers,
        label_names=["labels"],
        remove_unused_columns=False,
    )

    weight_tensor = (
        torch.tensor(pos_weights, dtype=torch.float32)
        if pos_weights is not None
        else None
    )

    callbacks = []

    if cfg.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=cfg.early_stopping_patience
            )
        )

    return WeightedBCETrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=build_compute_metrics(thresholds),
        callbacks=callbacks,
        pos_weight=weight_tensor,
        **trainer_kwargs_for_processor(tokenizer),
    )


def save_run(
    trainer,
    tokenizer,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    pos_weights: np.ndarray,
    history: list[dict] | None = None,
    validation_metrics: dict | None = None,
    dataset_stats: dict | None = None,
) -> Path:
    # Save the trained adapter and experiment metadata.
    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    trainable, total = count_parameters(trainer.model)

    if total <= 0:
        raise ValueError("Invalid model parameter count.")

    trainable_pct = 100 * trainable / total

    metadata = {
        "labels": list(LABELS),
        "num_labels": NUM_LABELS,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "pos_weights": [float(w) for w in pos_weights],
        "weighting_method": "sqrt_class_ratio",
        "trainable_parameters": int(trainable),
        "total_parameters": int(total),
        "frozen_parameters": int(total - trainable),
        "trainable_pct": round(trainable_pct, 4),
        "dataset_stats": dataset_stats or {},
        "validation_metrics": validation_metrics or {},
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "environment": environment_report(),
        "log_history": (
            history
            if history is not None
            else trainer.state.log_history
        ),
    }

    metadata_path = out_dir / "run_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    if validation_metrics is not None:
        metrics_path = out_dir / "validation_metrics.json"

        metrics_path.write_text(
            json.dumps(validation_metrics, indent=2),
            encoding="utf-8",
        )

    log.info("Trainable parameters: %s", f"{trainable:,}")
    log.info("Total parameters: %s", f"{total:,}")
    log.info("Trainable percentage: %.4f%%", trainable_pct)
    log.info("Saved adapter and metadata to %s", out_dir)

    return out_dir


def train(
    splits: dict[str, pd.DataFrame],
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    from transformers import set_seed

    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainConfig()

    # Set the seed before initializing model weights.
    set_seed(train_cfg.seed)

    validate_splits(splits)

    dataset_stats = {}

    for name, df in splits.items():
        dataset_stats[name] = {
            "samples": len(df),
            "positive_counts": {
                label: int(count)
                for label, count in zip(
                    LABELS,
                    labels_matrix(df).sum(axis=0),
                )
            },
        }

        if "contract_id" in df.columns:
            dataset_stats[name]["contracts"] = int(
                df["contract_id"].nunique()
            )

        log.info("%s samples: %d", name, len(df))

    tokenizer, model = build_model(model_cfg)

    trainable, total = count_parameters(model)

    if trainable <= 0 or total <= 0:
        raise ValueError("Model has no trainable parameters.")

    log.info(
        "Trainable parameters: %s / %s (%.4f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100 * trainable / total,
    )

    # Keep the test set separate from model selection.
    training_splits = {
        "train": splits["train"],
        "validation": splits["validation"],
    }

    tokenized = tokenize_splits(
        training_splits,
        tokenizer,
        model_cfg,
    )

    pos_weights = compute_pos_weights(
        splits["train"],
        train_cfg.max_pos_weight,
    )

    log.info(
        "Positive class weights: %s",
        {
            name: round(float(weight), 2)
            for name, weight in zip(LABELS, pos_weights)
        },
    )

    trainer = build_trainer(
        tokenized,
        tokenizer,
        model,
        train_cfg,
        pos_weights,
    )

    trainer.train(resume_from_checkpoint=resume or None)

    # Evaluate the best checkpoint on the validation set.
    metrics = trainer.evaluate()

    validation_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.number))
    }

    log.info("Validation metrics: %s", validation_metrics)

    save_run(
        trainer,
        tokenizer,
        model_cfg,
        train_cfg,
        pos_weights,
        validation_metrics=validation_metrics,
        dataset_stats=dataset_stats,
    )

    return validation_metrics


__all__ = [
    "TrainConfig",
    "build_trainer",
    "compute_pos_weights",
    "save_run",
    "tokenize_splits",
    "validate_splits",
    "train",
]
