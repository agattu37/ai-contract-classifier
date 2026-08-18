"""LoRA fine-tuning for multi-label clause risk classification.

Design choices you should be able to defend, all in one place:

* **LoRA, not full fine-tuning.** Around 1% of parameters are trainable, so the
  optimiser state shrinks by roughly the same factor. On a free-tier T4 that
  freed memory becomes sequence length (384 tokens for clauses that run long)
  rather than a bigger batch. It also means each run finishes inside a Colab
  session, which matters more than it sounds: a run that dies at hour eight
  teaches you nothing.
* **Weighted BCE.** Liquidated Damages is 1.2% of chunks. Plain BCE lets the
  model score well by predicting "no" forever. `pos_weight` in the loss raises
  the cost of a miss per label, which is the same asymmetry the business has.
* **Checkpoints to Drive every N steps.** Free Colab disconnects. This is not a
  theoretical concern.
* **Everything about the run is saved next to the adapter** - config, library
  versions, label order, dataset stats. An adapter whose label order is unknown
  is a random number generator.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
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
    """Hyperparameters. Defaults are tuned for a free-tier T4 and this dataset size."""

    output_dir: str = "models/lora-adapter"
    checkpoint_dir: str = "checkpoints"
    epochs: float = 6.0
    # 1e-3 looks huge next to the 2e-5 of a normal fine-tune. It is correct here:
    # only the small LoRA matrices and the fresh head are learning, and both want
    # a much larger step than pretrained weights would tolerate.
    learning_rate: float = 1e-3
    train_batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    weight_decay: float = 0.01
    warmup_fraction: float = 0.06
    save_steps: int = 100
    save_total_limit: int = 2
    logging_steps: int = 25
    seed: int = 42
    fp16: bool = True  # ignored automatically when no GPU is present
    max_pos_weight: float = 20.0
    early_stopping_patience: int = 3
    dataloader_num_workers: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tokenize_splits(splits: dict[str, pd.DataFrame], tokenizer, model_cfg: ModelConfig):
    """DataFrames -> tokenised HF datasets with float labels.

    Labels must be floats. BCEWithLogitsLoss requires float targets, and passing
    int64 produces a dtype error deep inside the loss that reads like a bug in
    transformers. It is the single most common failure when moving from
    single-label to multi-label.
    """
    from datasets import Dataset

    def encode(batch: dict[str, list]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=model_cfg.max_length,
            padding=False,  # the collator pads per batch: less wasted compute
        )
        encoded["labels"] = [[float(v) for v in row] for row in batch["labels"]]
        return encoded

    out = {}
    for name, df in splits.items():
        ds = Dataset.from_pandas(
            df[["text", "labels"]].reset_index(drop=True), preserve_index=False
        )
        out[name] = ds.map(
            encode,
            batched=True,
            remove_columns=[c for c in ds.column_names if c != "labels"],
            desc=f"tokenising {name}",
        )
    return out


def compute_pos_weights(train_df: pd.DataFrame, max_weight: float = 20.0) -> np.ndarray:
    """Per-label pos_weight = negatives / positives, clipped.

    Clipping matters. An unclipped weight on a very rare label (a ratio of 80+)
    makes the model fire on almost anything, which floods a reviewer with false
    positives and destroys trust in the tool faster than a missed clause does.
    """
    y = labels_matrix(train_df)
    positives = y.sum(axis=0).astype(float)
    negatives = len(y) - positives
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(positives > 0, negatives / np.maximum(positives, 1), 1.0)
    return np.clip(weights, 1.0, max_weight)


def build_trainer(
    tokenized,
    tokenizer,
    model,
    cfg: TrainConfig,
    pos_weights: np.ndarray | None = None,
    thresholds: float = 0.5,
):
    """Assemble a Trainer with weighted BCE and F1-macro-based model selection."""
    import torch
    from torch import nn
    from transformers import DataCollatorWithPadding, Trainer
    from transformers.trainer_callback import EarlyStoppingCallback

    class WeightedBCETrainer(Trainer):
        """Trainer with per-label positive weighting.

        `**kwargs` on compute_loss is not decoration: transformers started passing
        `num_items_in_batch` in 4.46, and a signature without it silently breaks
        on newer versions.
        """

        def __init__(self, *args, pos_weight=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._pos_weight = pos_weight

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            weight = (
                self._pos_weight.to(logits.device)
                if self._pos_weight is not None
                else None
            )
            loss = nn.BCEWithLogitsLoss(pos_weight=weight)(
                logits, labels.float().to(logits.device)
            )
            inputs["labels"] = labels  # restore, so evaluation still sees them
            return (loss, outputs) if return_outputs else loss

    train_ds = tokenized["train"]
    eval_ds = tokenized.get("validation") or tokenized.get("test")

    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_ds) / (cfg.train_batch_size * cfg.gradient_accumulation_steps)
        ),
    )
    total_steps = int(steps_per_epoch * cfg.epochs)
    use_fp16 = bool(cfg.fp16 and torch.cuda.is_available())

    args = build_training_arguments(
        output_dir=cfg.checkpoint_dir,
        # Both strategies must be "steps" with the same interval. `load_best_model_
        # at_end` requires the save and eval schedules to match, so the common
        # tutorial combination of eval-per-epoch + save-per-N-steps raises a
        # ValueError before training even starts. Evaluating on the same step
        # interval keeps the frequent checkpoints a free Colab session needs.
        eval_strategy="steps",
        eval_steps=cfg.save_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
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
        # Without this the Trainer cannot find the labels for evaluation on a
        # PEFT-wrapped model and compute_metrics receives nothing useful.
        label_names=["labels"],
        remove_unused_columns=False,
    )

    weight_tensor = (
        torch.tensor(pos_weights, dtype=torch.float32) if pos_weights is not None else None
    )
    callbacks = []
    if cfg.early_stopping_patience:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)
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
) -> Path:
    """Write the adapter plus everything needed to reload and trust it."""
    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    trainable, total = count_parameters(trainer.model)
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "labels": list(LABELS),
                "num_labels": NUM_LABELS,
                "model_config": model_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "pos_weights": [float(w) for w in pos_weights],
                "trainable_parameters": trainable,
                "total_parameters": total,
                "trainable_pct": round(100 * trainable / total, 4),
                "environment": environment_report(),
                "log_history": history if history is not None else trainer.state.log_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info("Saved adapter and metadata to %s", out_dir)
    return out_dir


def train(
    splits: dict[str, pd.DataFrame],
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Full training run. Returns the final validation metrics."""
    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainConfig()

    tokenizer, model = build_model(model_cfg)
    tokenized = tokenize_splits(splits, tokenizer, model_cfg)
    pos_weights = compute_pos_weights(splits["train"], train_cfg.max_pos_weight)
    log.info(
        "pos_weights: %s",
        {name: round(float(w), 1) for name, w in zip(LABELS, pos_weights)},
    )

    trainer = build_trainer(tokenized, tokenizer, model, train_cfg, pos_weights)
    trainer.train(resume_from_checkpoint=resume or None)
    metrics = trainer.evaluate()
    save_run(trainer, tokenizer, model_cfg, train_cfg, pos_weights)
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


__all__ = [
    "TrainConfig",
    "build_trainer",
    "compute_pos_weights",
    "save_run",
    "tokenize_splits",
    "train",
]
