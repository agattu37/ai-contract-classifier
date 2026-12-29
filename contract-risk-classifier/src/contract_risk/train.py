"""LoRA fine-tuning for multi-label contract risk classification."""

from __future__ import annotations

import json
import logging
import math
import time

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .labels import LABELS, NUM_LABELS

from .metrics import (
    build_compute_metrics,
    labels_matrix,
    sigmoid,
)

from .modeling import (
    ModelConfig,
    build_model,
    build_training_arguments,
    environment_report,
    parameter_summary,
    trainer_kwargs_for_processor,
)


log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    output_dir: str = "models/lora-adapter"
    checkpoint_dir: str = "checkpoints"

    epochs: float = 6.0
    learning_rate: float = 3e-4

    train_batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 2

    weight_decay: float = 0.01
    warmup_fraction: float = 0.06
    max_grad_norm: float = 1.0

    lr_scheduler_type: str = "cosine"

    save_steps: int = 100
    save_total_limit: int = 2
    logging_steps: int = 25

    seed: int = 42
    fp16: bool = True

    max_pos_weight: float = 8.0
    early_stopping_patience: int = 3
    dataloader_num_workers: int = 2

    # Optional checkpoint selection and threshold tuning.
    selection_metric: str = "f1_macro"
    calibrate_thresholds: bool = False

    def __post_init__(self):
        if self.selection_metric not in (
            "f1_macro",
            "map_macro",
        ):
            raise ValueError(
                "Selection metric must be f1_macro or map_macro."
            )

        if not math.isfinite(self.epochs) or self.epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if (
            not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Learning rate must be positive.")

        if self.train_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("Batch sizes must be positive.")

        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "Gradient accumulation steps must be positive."
            )

        if not 0 <= self.warmup_fraction <= 1:
            raise ValueError(
                "Warmup fraction must be between 0 and 1."
            )

        if (
            not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("Invalid weight decay.")

        if (
            not math.isfinite(self.max_grad_norm)
            or self.max_grad_norm <= 0
        ):
            raise ValueError(
                "Maximum gradient norm must be positive."
            )

        if self.save_steps < 1:
            raise ValueError("Save steps must be positive.")

        if self.save_total_limit < 1:
            raise ValueError(
                "Checkpoint retention must be positive."
            )

        if self.logging_steps < 1:
            raise ValueError("Logging steps must be positive.")

        if (
            not math.isfinite(self.max_pos_weight)
            or self.max_pos_weight < 1
        ):
            raise ValueError(
                "Maximum positive weight must be at least 1."
            )

        if self.early_stopping_patience < 0:
            raise ValueError(
                "Early stopping patience cannot be negative."
            )

        if self.dataloader_num_workers < 0:
            raise ValueError(
                "Data loader workers cannot be negative."
            )

        if self.lr_scheduler_type not in (
            "linear",
            "cosine",
            "constant_with_warmup",
        ):
            raise ValueError(
                f"Unsupported scheduler: {self.lr_scheduler_type}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Verify dataset structure, labels and contract separation."""

    for name in ("train", "validation"):
        if name not in splits or splits[name].empty:
            raise ValueError(
                f"Missing or empty {name} split."
            )

    contract_ids = {}

    for name, df in splits.items():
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

        if df["text"].isna().any():
            raise ValueError(
                f"Missing text in {name} split."
            )

        if df["text"].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"Empty text in {name} split."
            )

        if df["contract_id"].isna().any():
            raise ValueError(
                f"Missing contract IDs in {name}."
            )

        ids = df["contract_id"].astype(str).str.strip()

        if ids.eq("").any():
            raise ValueError(
                f"Empty contract IDs in {name}."
            )

        contract_ids[name] = set(ids)

        # Check raw values before integer conversion.
        labels = df[list(LABELS)].to_numpy()

        if df[list(LABELS)].isna().any().any():
            raise ValueError(
                f"Missing label values in {name}."
            )

        if labels.shape != (len(df), NUM_LABELS):
            raise ValueError(
                f"Expected {NUM_LABELS} labels per sample "
                f"in {name}."
            )

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                f"Invalid label values in {name}."
            )

        # Confirm that training vectors and named columns agree.
        if len(df):
            vectors = np.asarray(
                df["labels"].tolist()
            )

            if not np.array_equal(vectors, labels):
                raise ValueError(
                    f"Label order mismatch in {name}."
                )

        if name == "train":
            counts = labels.sum(axis=0)

            for label, count in zip(LABELS, counts):
                if count == 0:
                    raise ValueError(
                        f"No positive training samples for {label}."
                    )

                if count == len(df):
                    raise ValueError(
                        f"No negative training samples for {label}."
                    )

    names = list(contract_ids)

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = contract_ids[first] & contract_ids[second]

            if overlap:
                raise ValueError(
                    f"Data leakage between {first} and {second}: "
                    f"{len(overlap)} shared contracts."
                )

    log.info("Dataset integrity checks passed.")

    log.info(
        "Total dataset samples: %s",
        f"{sum(len(df) for df in splits.values()):,}",
    )


def tokenize_splits(
    splits: dict[str, pd.DataFrame],
    tokenizer,
    model_cfg: ModelConfig,
):
    """Tokenize contract clauses using dynamic padding."""

    from datasets import Dataset

    def encode(batch: dict[str, list]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=model_cfg.max_length,
            padding=False,
        )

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

        log.info(
            "Tokenized %s samples for %s",
            f"{len(tokenized[name]):,}",
            name,
        )

    return tokenized


def compute_pos_weights(
    train_df: pd.DataFrame,
    max_weight: float = 8.0,
) -> np.ndarray:
    """Calculate square-root class weights from training data."""

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if not math.isfinite(max_weight) or max_weight < 1:
        raise ValueError(
            "Maximum weight must be at least 1."
        )

    y = labels_matrix(train_df)

    positives = y.sum(axis=0).astype(np.float64)
    negatives = len(y) - positives

    ratios = np.divide(
        negatives,
        positives,
        out=np.ones_like(positives),
        where=positives > 0,
    )

    weights = np.sqrt(ratios)

    weights = np.clip(
        weights,
        1.0,
        max_weight,
    )

    if not np.isfinite(weights).all():
        raise ValueError(
            "Invalid class weights detected."
        )

    for label, count, weight in zip(
        LABELS,
        positives,
        weights,
    ):
        log.info(
            "%s: %d positive samples, weight %.4f",
            label,
            int(count),
            float(weight),
        )

    return weights.astype(np.float32)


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

    from transformers import (
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
    )

    from transformers.trainer_callback import (
        EarlyStoppingCallback,
    )

    class WeightedBCETrainer(Trainer):
        """Trainer with weighted multi-label classification loss."""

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

            model_inputs = {
                key: value
                for key, value in inputs.items()
                if key != "labels"
            }

            outputs = model(**model_inputs)

            logits = outputs.logits.float()

            labels = labels.to(
                device=logits.device,
                dtype=torch.float32,
            )

            if logits.shape != labels.shape:
                raise ValueError(
                    f"Logits shape {logits.shape} does not "
                    f"match labels shape {labels.shape}."
                )

            weight = None

            if self._pos_weight is not None:
                if self._pos_weight.device != logits.device:
                    self._pos_weight = self._pos_weight.to(
                        logits.device
                    )

                weight = self._pos_weight

            loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=weight,
            )

            loss = loss_fn(
                logits,
                labels,
            )

            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    "Non-finite training or validation loss."
                )

            return (loss, outputs) if return_outputs else loss

    class FinalStepCallback(TrainerCallback):
        """Evaluate and save the final optimizer step."""

        def on_step_end(
            self,
            args,
            state,
            control,
            **kwargs,
        ):
            if state.global_step >= state.max_steps:
                control.should_evaluate = True
                control.should_save = True
                control.should_log = True

            return control

    if "train" not in tokenized or len(tokenized["train"]) == 0:
        raise ValueError(
            "Training dataset is required."
        )

    if (
        "validation" not in tokenized
        or len(tokenized["validation"]) == 0
    ):
        raise ValueError(
            "A separate validation dataset is required."
        )

    train_ds = tokenized["train"]
    eval_ds = tokenized["validation"]

    effective_batch_size = (
        cfg.train_batch_size
        * cfg.gradient_accumulation_steps
    )

    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_ds) / effective_batch_size
        ),
    )

    total_steps = max(
        1,
        math.ceil(steps_per_epoch * cfg.epochs),
    )

    checkpoint_interval = min(
        cfg.save_steps,
        steps_per_epoch,
        total_steps,
    )

    warmup_steps = int(
        total_steps * cfg.warmup_fraction
    )

    use_fp16 = bool(
        cfg.fp16 and torch.cuda.is_available()
    )

    log.info(
        "Training samples: %s",
        f"{len(train_ds):,}",
    )

    log.info(
        "Validation samples: %s",
        f"{len(eval_ds):,}",
    )

    log.info(
        "Effective batch size per device: %d",
        effective_batch_size,
    )

    log.info(
        "Estimated optimizer steps per epoch: %d",
        steps_per_epoch,
    )

    log.info(
        "Estimated total optimizer steps: %d",
        total_steps,
    )

    log.info("Warmup steps: %d", warmup_steps)

    log.info(
        "Checkpoint interval: %d",
        checkpoint_interval,
    )

    log.info(
        "Checkpoint selection metric: %s",
        cfg.selection_metric,
    )

    log.info(
        "Learning rate scheduler: %s",
        cfg.lr_scheduler_type,
    )

    log.info(
        "Maximum gradient norm: %.2f",
        cfg.max_grad_norm,
    )

    log.info("FP16 enabled: %s", use_fp16)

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

        gradient_accumulation_steps=(
            cfg.gradient_accumulation_steps
        ),

        num_train_epochs=cfg.epochs,

        weight_decay=cfg.weight_decay,
        warmup_steps=warmup_steps,
        max_grad_norm=cfg.max_grad_norm,

        lr_scheduler_type=cfg.lr_scheduler_type,

        logging_strategy="steps",
        logging_steps=cfg.logging_steps,
        logging_first_step=True,

        fp16=use_fp16,

        seed=cfg.seed,
        data_seed=cfg.seed,

        load_best_model_at_end=True,

        metric_for_best_model=cfg.selection_metric,
        greater_is_better=True,

        report_to="none",

        dataloader_num_workers=cfg.dataloader_num_workers,

        dataloader_pin_memory=torch.cuda.is_available(),

        label_names=["labels"],
        remove_unused_columns=False,
    )

    weight_tensor = None

    if pos_weights is not None:
        weights = np.asarray(
            pos_weights,
            dtype=np.float32,
        )

        if weights.shape != (NUM_LABELS,):
            raise ValueError(
                f"Expected {NUM_LABELS} positive class weights."
            )

        if not np.isfinite(weights).all():
            raise ValueError(
                "Class weights must be finite."
            )

        if np.any(weights <= 0):
            raise ValueError(
                "Class weights must be positive."
            )

        weight_tensor = torch.tensor(
            weights,
            dtype=torch.float32,
        )

    callbacks = [
        FinalStepCallback(),
    ]

    if cfg.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=(
                    cfg.early_stopping_patience
                ),
            )
        )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if use_fp16 else None,
    )

    trainer = WeightedBCETrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=build_compute_metrics(thresholds),
        callbacks=callbacks,
        pos_weight=weight_tensor,
        **trainer_kwargs_for_processor(tokenizer),
    )

    return trainer


def collect_dataset_stats(
    splits: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Collect dataset sizes and label counts."""

    stats = {}

    for name, df in splits.items():
        info = {
            "samples": int(len(df)),
            "contracts": int(
                df["contract_id"].nunique()
            ),
        }

        if name in ("train", "validation"):
            labels = labels_matrix(df)

            info["positive_counts"] = {
                label: int(count)
                for label, count in zip(
                    LABELS,
                    labels.sum(axis=0),
                )
            }

            info["positive_chunks"] = int(
                (labels.sum(axis=1) > 0).sum()
            )

            info["negative_chunks"] = int(
                (labels.sum(axis=1) == 0).sum()
            )

            info["multi_label_chunks"] = int(
                (labels.sum(axis=1) > 1).sum()
            )

        stats[name] = info

    return stats


def extract_evaluation_history(
    history: list[dict],
) -> list[dict]:
    """Extract validation metrics recorded during training."""

    evaluations = []

    for item in history:
        if "eval_f1_macro" not in item:
            continue

        row = {}

        for key, value in item.items():
            if (
                key.startswith("eval_")
                or key in ("epoch", "step")
            ):
                if isinstance(
                    value,
                    (int, float, np.number),
                ):
                    row[key] = float(value)

        evaluations.append(row)

    return evaluations


def _json_safe(value):
    """Convert training metadata into JSON-compatible values."""

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, Path):
        return str(value)

    return value


def _write_json(path: Path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            _json_safe(data),
            indent=2,
            allow_nan=False,
            default=str,
        ),
        encoding="utf-8",
    )


def _fit_cutoffs(
    y: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Find the highest-F1 decision threshold for each category."""

    cutoffs = np.full(
        y.shape[1],
        0.5,
        dtype=np.float64,
    )

    for i, (target, values) in enumerate(
        zip(y.T, scores.T)
    ):
        positives = target.sum()

        if positives == 0 or positives == len(target):
            continue

        order = np.argsort(
            -values,
            kind="stable",
        )

        ranked = values[order]

        # Equal scores must receive equal predictions.
        ends = np.flatnonzero(
            np.r_[
                ranked[:-1] != ranked[1:],
                True,
            ]
        )

        true_positives = np.cumsum(
            target[order]
        )[ends]

        f1 = (
            2.0 * true_positives
            / (positives + ends + 1)
        )

        best = ends[int(np.argmax(f1))]

        boundary = float(ranked[best])

        # Match the strict greater-than rule used in metrics.py.
        cutoffs[i] = max(
            0.0,
            float(
                np.nextafter(
                    boundary,
                    -np.inf,
                )
            ),
        )

    return cutoffs


def validation_diagnostics(
    y_true,
    probabilities,
    contracts,
) -> dict:
    """Evaluate category thresholds using separate contract groups."""

    from sklearn.metrics import (
        average_precision_score,
        f1_score,
    )

    from sklearn.model_selection import GroupKFold

    y = np.asarray(y_true)

    p = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    groups = np.asarray(
        contracts,
        dtype=str,
    )

    if (
        groups.ndim != 1
        or y.shape != (len(groups), NUM_LABELS)
        or p.shape != y.shape
    ):
        raise ValueError(
            "Validation labels, predictions and contracts "
            "must have matching dimensions."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Validation labels must be binary."
        )

    if not np.isfinite(p).all():
        raise ValueError(
            "Validation probabilities must be finite."
        )

    if np.any((p < 0) | (p > 1)):
        raise ValueError(
            "Validation probabilities must be in [0, 1]."
        )

    n_folds = min(
        5,
        len(np.unique(groups)),
    )

    if n_folds < 2:
        raise ValueError(
            "At least two validation contracts are required."
        )

    held_out = np.zeros_like(
        y,
        dtype=bool,
    )

    splitter = GroupKFold(
        n_splits=n_folds,
    )

    # Fit thresholds on other validation contracts.
    # The model itself is shared across all folds.
    for fit, check in splitter.split(
        p,
        y,
        groups,
    ):
        cutoffs = _fit_cutoffs(
            y[fit],
            p[fit],
        )

        held_out[check] = (
            p[check] > cutoffs
        )

    # Candidate thresholds for a future test evaluation.
    final = _fit_cutoffs(y, p)

    default = p > 0.5

    base_f1 = f1_score(
        y,
        default,
        average=None,
        zero_division=0,
    )

    tuned_f1 = f1_score(
        y,
        held_out,
        average=None,
        zero_division=0,
    )

    detail = []

    for i, name in enumerate(LABELS):
        support = int(y[:, i].sum())

        average_precision = None

        if support:
            average_precision = float(
                average_precision_score(
                    y[:, i],
                    p[:, i],
                )
            )

        row = {
            "label": name,
            "threshold": float(final[i]),
            "support": support,
            "average_precision": average_precision,
            "max_probability": float(
                p[:, i].max()
            ),
            "flags_at_0_5": int(
                default[:, i].sum()
            ),
            "flags_cross_fitted": int(
                held_out[:, i].sum()
            ),
            "f1_at_0_5": float(
                base_f1[i]
            ),
            "f1_cross_fitted": float(
                tuned_f1[i]
            ),
        }

        detail.append(row)

        log.info(
            "%s | Default F1 %.4f | Tuned F1 %.4f",
            name,
            base_f1[i],
            tuned_f1[i],
        )

    return {
        "split": "validation",
        "method": (
            "Per-label F1 with contract-grouped thresholds"
        ),
        "folds": n_folds,
        "scope": (
            "Only thresholds are cross-fitted. "
            "Checkpoint selected on validation."
        ),
        "labels": list(LABELS),
        "thresholds": final.tolist(),
        "macro_f1_at_0_5": float(
            base_f1.mean()
        ),
        "macro_f1_cross_fitted": float(
            tuned_f1.mean()
        ),
        "micro_f1_cross_fitted": float(
            f1_score(
                y,
                held_out,
                average="micro",
                zero_division=0,
            )
        ),
        "detail": detail,
    }


def _save_diagnostics(
    output,
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Save validation predictions and threshold analysis."""

    logits = output.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    if not np.isfinite(logits).all():
        raise ValueError(
            "Non-finite validation logits."
        )

    y = labels_matrix(df)

    if not np.array_equal(
        y,
        output.label_ids,
    ):
        raise ValueError(
            "Validation label order mismatch."
        )

    probabilities = sigmoid(
        np.asarray(logits)
    )

    groups = (
        df["contract_id"]
        .astype(str)
        .str.strip()
        .to_numpy(dtype=str)
    )

    report = validation_diagnostics(
        y,
        probabilities,
        groups,
    )

    if not math.isclose(
        report["macro_f1_at_0_5"],
        output.metrics["eval_f1_macro"],
        abs_tol=1e-6,
    ):
        raise ValueError(
            "Saved predictions disagree with Trainer F1."
        )

    row_ids = (
        df["row_id"]
        if "row_id" in df
        else df.index
    )

    np.savez_compressed(
        out_dir / "validation_predictions.npz",
        y_true=y,
        probabilities=probabilities,
        labels=np.asarray(LABELS, dtype=str),
        contract_ids=groups,
        row_ids=np.asarray(row_ids, dtype=str),
        predictions=(probabilities > 0.5).astype(int),
    )

    _write_json(
        out_dir / "validation_thresholds_f1.json",
        report,
    )

    log.info(
        "Default validation macro F1: %.4f",
        report["macro_f1_at_0_5"],
    )

    log.info(
        "Cross-fitted validation macro F1: %.4f",
        report["macro_f1_cross_fitted"],
    )

    log.info(
        "Cross-fitted validation micro F1: %.4f",
        report["micro_f1_cross_fitted"],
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
    training_metrics: dict | None = None,
    elapsed_seconds: float | None = None,
) -> Path:
    """Save the selected adapter and experiment metadata."""

    out_dir = Path(train_cfg.output_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = parameter_summary(trainer.model)

    if summary["total_parameters"] <= 0:
        raise ValueError(
            "Invalid model parameter count."
        )

    if summary["lora_parameters"] <= 0:
        raise ValueError(
            "No trainable LoRA parameters found."
        )

    log_history = (
        history
        if history is not None
        else trainer.state.log_history
    )

    evaluation_history = extract_evaluation_history(
        log_history
    )

    effective_batch_size = (
        train_cfg.train_batch_size
        * train_cfg.gradient_accumulation_steps
    )

    metadata = {
        "labels": list(LABELS),
        "num_labels": NUM_LABELS,

        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),

        "pos_weights": [
            float(weight)
            for weight in pos_weights
        ],

        "weighting_method": "sqrt_class_ratio",

        "trainable_parameters": (
            summary["trainable_parameters"]
        ),

        "total_parameters": (
            summary["total_parameters"]
        ),

        "frozen_parameters": (
            summary["frozen_parameters"]
        ),

        "lora_parameters": (
            summary["lora_parameters"]
        ),

        "other_trainable_parameters": (
            summary["other_trainable_parameters"]
        ),

        "adapter_layers": summary.get(
            "adapter_layers"
        ),

        "trainable_pct": summary["trainable_pct"],
        "frozen_pct": summary["frozen_pct"],

        "lora_pct": summary.get(
            "lora_pct",
            100
            * summary["lora_parameters"]
            / summary["total_parameters"],
        ),

        "effective_batch_size": effective_batch_size,

        "scheduler": train_cfg.lr_scheduler_type,
        "max_grad_norm": train_cfg.max_grad_norm,

        "completed_epochs": (
            float(trainer.state.epoch)
            if trainer.state.epoch is not None
            else None
        ),

        "optimizer_steps": int(
            trainer.state.global_step
        ),

        "elapsed_seconds": elapsed_seconds,

        "dataset_stats": dataset_stats or {},

        "training_metrics": training_metrics or {},
        "validation_metrics": validation_metrics or {},

        "best_checkpoint": (
            trainer.state.best_model_checkpoint
        ),

        "best_metric": trainer.state.best_metric,

        "selection_metric": (
            "validation_macro_f1"
            if train_cfg.selection_metric == "f1_macro"
            else "validation_macro_average_precision"
        ),

        "environment": environment_report(),

        "evaluation_history": evaluation_history,
        "log_history": log_history,
    }

    _write_json(
        out_dir / "run_metadata.json",
        metadata,
    )

    _write_json(
        out_dir / "training_history.json",
        log_history,
    )

    _write_json(
        out_dir / "evaluation_history.json",
        evaluation_history,
    )

    _write_json(
        out_dir / "parameter_summary.json",
        summary,
    )

    if validation_metrics is not None:
        _write_json(
            out_dir / "validation_metrics.json",
            validation_metrics,
        )

    if training_metrics is not None:
        _write_json(
            out_dir / "training_metrics.json",
            training_metrics,
        )

    if evaluation_history:
        pd.DataFrame(
            evaluation_history
        ).to_csv(
            out_dir / "evaluation_history.csv",
            index=False,
        )

    log.info(
        "Trainable parameters: %s",
        f"{summary['trainable_parameters']:,}",
    )

    log.info(
        "Total parameters: %s",
        f"{summary['total_parameters']:,}",
    )

    log.info(
        "LoRA parameters: %s",
        f"{summary['lora_parameters']:,}",
    )

    log.info(
        "Trainable percentage: %.4f%%",
        summary["trainable_pct"],
    )

    log.info(
        "Frozen percentage: %.4f%%",
        summary["frozen_pct"],
    )

    log.info(
        "Saved adapter and metadata to %s",
        out_dir,
    )

    return out_dir


def train(
    splits: dict[str, pd.DataFrame],
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Fine-tune LoRA using separate training and validation data."""

    from transformers import set_seed

    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainConfig()

    set_seed(train_cfg.seed)

    validate_splits(splits)

    if train_cfg.calibrate_thresholds:
        ids = (
            splits["validation"]["contract_id"]
            .astype(str)
            .str.strip()
        )

        if ids.nunique() < 2:
            raise ValueError(
                "Threshold tuning requires at least "
                "two validation contracts."
            )

    dataset_stats = collect_dataset_stats(splits)

    for name, info in dataset_stats.items():
        log.info(
            "%s: %s samples, %s contracts",
            name,
            f"{info['samples']:,}",
            f"{info['contracts']:,}",
        )

    log.info(
        "Base model: %s",
        model_cfg.base_model,
    )

    log.info(
        "LoRA rank: %d",
        model_cfg.lora_r,
    )

    log.info(
        "LoRA alpha: %d",
        model_cfg.lora_alpha,
    )

    log.info(
        "LoRA dropout: %.3f",
        model_cfg.lora_dropout,
    )

    log.info(
        "Attention mode: %s",
        getattr(model_cfg, "attention_mode", "auto"),
    )

    log.info(
        "Rank-stabilized LoRA: %s",
        getattr(model_cfg, "use_rslora", False),
    )

    log.info(
        "Selection metric: %s",
        train_cfg.selection_metric,
    )

    log.info(
        "Threshold tuning enabled: %s",
        train_cfg.calibrate_thresholds,
    )

    tokenizer, model = build_model(model_cfg)

    summary = parameter_summary(model)

    if (
        summary["trainable_parameters"] <= 0
        or summary["total_parameters"] <= 0
    ):
        raise ValueError(
            "Model has no trainable parameters."
        )

    log.info(
        "Trainable parameters: %s / %s (%.4f%%)",
        f"{summary['trainable_parameters']:,}",
        f"{summary['total_parameters']:,}",
        summary["trainable_pct"],
    )

    # Exclude test data from optimization and model selection.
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
            name: round(float(weight), 4)
            for name, weight in zip(
                LABELS,
                pos_weights,
            )
        },
    )

    trainer = build_trainer(
        tokenized,
        tokenizer,
        model,
        train_cfg,
        pos_weights,
    )

    resume_checkpoint = None

    if resume:
        from transformers.trainer_utils import (
            get_last_checkpoint,
        )

        checkpoint_dir = Path(
            train_cfg.checkpoint_dir
        )

        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"Checkpoint directory not found: "
                f"{checkpoint_dir}"
            )

        resume_checkpoint = get_last_checkpoint(
            str(checkpoint_dir)
        )

        if resume_checkpoint is None:
            raise FileNotFoundError(
                "No checkpoint available for resuming."
            )

        log.info(
            "Resuming training from %s",
            resume_checkpoint,
        )

    start_time = time.perf_counter()

    training_output = trainer.train(
        resume_from_checkpoint=resume_checkpoint
    )

    elapsed_seconds = time.perf_counter() - start_time

    training_metrics = {
        key: float(value)
        for key, value in training_output.metrics.items()
        if isinstance(
            value,
            (int, float, np.number),
        )
    }

    log.info(
        "Training completed in %.2f minutes",
        elapsed_seconds / 60,
    )

    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "Training completed without selecting a checkpoint."
        )

    log.info(
        "Best checkpoint: %s",
        trainer.state.best_model_checkpoint,
    )

    log.info(
        "Best validation %s: %s",
        train_cfg.selection_metric,
        trainer.state.best_metric,
    )

    # Evaluate the restored best checkpoint.
    prediction = None

    if train_cfg.calibrate_thresholds:
        prediction = trainer.predict(
            tokenized["validation"],
            metric_key_prefix="eval",
        )

        metrics = prediction.metrics

    else:
        metrics = trainer.evaluate()

    validation_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(
            value,
            (int, float, np.number),
        )
    }

    required_metrics = {
        "eval_loss",
        "eval_f1_macro",
        "eval_f1_micro",
        "eval_" + train_cfg.selection_metric,
    }

    for key in required_metrics:
        if key not in validation_metrics:
            raise RuntimeError(
                f"Missing validation metric: {key}"
            )

        if not math.isfinite(
            validation_metrics[key]
        ):
            raise RuntimeError(
                f"Non-finite validation metric: {key}"
            )

    log.info(
        "Validation macro F1: %.4f",
        validation_metrics["eval_f1_macro"],
    )

    log.info(
        "Validation micro F1: %.4f",
        validation_metrics["eval_f1_micro"],
    )

    log.info(
        "Validation loss: %.4f",
        validation_metrics["eval_loss"],
    )

    if "eval_map_macro" in validation_metrics:
        log.info(
            "Validation mean average precision: %.4f",
            validation_metrics["eval_map_macro"],
        )

    saved_dir = save_run(
        trainer,
        tokenizer,
        model_cfg,
        train_cfg,
        pos_weights,
        validation_metrics=validation_metrics,
        dataset_stats=dataset_stats,
        training_metrics=training_metrics,
        elapsed_seconds=round(
            elapsed_seconds,
            2,
        ),
    )

    if prediction is not None:
        _save_diagnostics(
            prediction,
            training_splits["validation"],
            saved_dir,
        )

    return validation_metrics


__all__ = [
    "TrainConfig",
    "build_trainer",
    "collect_dataset_stats",
    "compute_pos_weights",
    "extract_evaluation_history",
    "save_run",
    "tokenize_splits",
    "validate_splits",
    "validation_diagnostics",
    "train",
]
