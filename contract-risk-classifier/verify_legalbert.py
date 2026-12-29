"""Verify Legal-BERT compatibility with the contract risk classifier."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from transformers import set_seed

from contract_risk.data_prep import load_splits
from contract_risk.evaluate import predict_split
from contract_risk.inference import ContractRiskAnalyzer
from contract_risk.labels import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    NUM_LABELS,
)
from contract_risk.metrics import labels_matrix
from contract_risk.modeling import (
    ModelConfig,
    build_model,
    environment_report,
    parameter_summary,
)
from contract_risk.train import (
    TrainConfig,
    compute_pos_weights,
    train,
    validate_splits,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger(__name__)


# Legal-BERT checkpoint configuration

MODEL_REPOSITORY = "nlpaueb/legal-bert-base-uncased"

MODEL_REVISION = (
    "418b58a010be042386a2ad50f350a9881ef3c578"
)

BASE_MODEL = "models/legalbert-base"

SEED = 42


CONFIGURATIONS = [
    {
        "name": "legalbert_qv_rank8",
        "rank": 8,
        "alpha": 16,
        "attention": "qv",
    },
    {
        "name": "legalbert_qv_rank16",
        "rank": 16,
        "alpha": 32,
        "attention": "qv",
    },
    {
        "name": "legalbert_full_rank8",
        "rank": 8,
        "alpha": 16,
        "attention": "full",
    },
    {
        "name": "legalbert_full_rank16",
        "rank": 16,
        "alpha": 32,
        "attention": "full",
    },
]


def save_json(data, path):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(
            f"Unsupported type: {type(value)}"
        )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            default=convert,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def release_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Download the SafeTensors conversion of Legal-BERT.

def download_legalbert():
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    model_dir = Path(BASE_MODEL)

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log.info("Preparing Legal-BERT checkpoint.")
    log.info("Repository: %s", MODEL_REPOSITORY)
    log.info("Revision: %s", MODEL_REVISION)

    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        local_dir=str(model_dir),
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "vocab.txt",
        ],
    )

    required = [
        "config.json",
        "model.safetensors",
        "vocab.txt",
    ]

    files = {}

    for filename in required:
        path = model_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Legal-BERT file: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty Legal-BERT file: {path}"
            )

        size_mb = path.stat().st_size / (1024 * 1024)

        files[filename] = round(size_mb, 4)

        log.info(
            "Verified %s (%.2f MB)",
            filename,
            size_mb,
        )

    weights_path = model_dir / "model.safetensors"

    # Inspect the checkpoint without loading pickle files.

    with safe_open(
        str(weights_path),
        framework="pt",
        device="cpu",
    ) as weights:
        tensors = list(weights.keys())

        if not tensors:
            raise RuntimeError(
                "Legal-BERT checkpoint contains no tensors."
            )

        if not any("encoder.layer" in key for key in tensors):
            raise RuntimeError(
                "Legal-BERT encoder weights were not found."
            )

        log.info(
            "Verified %d SafeTensors entries.",
            len(tensors),
        )

    config = AutoConfig.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    if config.model_type != "bert":
        raise ValueError(
            f"Unexpected model architecture: {config.model_type}"
        )

    # Configure the classifier for the contract risk taxonomy.

    config.num_labels = NUM_LABELS

    config.id2label = {
        index: label
        for index, label in enumerate(LABELS)
    }

    config.label2id = {
        label: index
        for index, label in enumerate(LABELS)
    }

    config.problem_type = "multi_label_classification"

    config.save_pretrained(str(model_dir))

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    tokenizer.save_pretrained(str(model_dir))

    log.info("Legal-BERT checkpoint prepared successfully.")
    log.info("Model type: %s", config.model_type)
    log.info("Hidden size: %d", config.hidden_size)
    log.info(
        "Transformer layers: %d",
        config.num_hidden_layers,
    )
    log.info(
        "Attention heads: %d",
        config.num_attention_heads,
    )
    log.info(
        "Maximum positions: %d",
        config.max_position_embeddings,
    )
    log.info("Classification labels: %d", config.num_labels)

    report = {
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "local_directory": str(model_dir),
        "checkpoint_format": "safetensors",
        "tensor_count": len(tensors),
        "model_type": config.model_type,
        "hidden_size": config.hidden_size,
        "transformer_layers": config.num_hidden_layers,
        "attention_heads": config.num_attention_heads,
        "maximum_positions": config.max_position_embeddings,
        "num_labels": config.num_labels,
        "vocabulary_size": len(tokenizer),
        "files_mb": files,
    }

    del tokenizer, config

    release_memory()

    return report


# Dataset verification

def verify_dataset(splits):
    expected = {
        "train": (9241, 327),
        "validation": (1418, 70),
        "test": (1341, 70),
    }

    report = {}
    contracts = {}

    for name, (samples, contract_count) in expected.items():
        if name not in splits:
            raise ValueError(
                f"Missing dataset split: {name}"
            )

        df = splits[name]

        if len(df) != samples:
            raise ValueError(
                f"Expected {samples} samples in {name}, "
                f"received {len(df)}."
            )

        if "contract_id" not in df.columns:
            raise ValueError(
                f"Missing contract IDs in {name}"
            )

        if df["contract_id"].isna().any():
            raise ValueError(
                f"Invalid contract IDs in {name}"
            )

        ids = set(
            df["contract_id"].astype(str)
        )

        if len(ids) != contract_count:
            raise ValueError(
                f"Unexpected contract count in {name}: "
                f"{len(ids)}"
            )

        contracts[name] = ids

        report[name] = {
            "samples": len(df),
            "contracts": len(ids),
        }

        log.info(
            "%s: %d samples from %d contracts",
            name,
            len(df),
            len(ids),
        )

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = contracts[first] & contracts[second]

        if overlap:
            raise ValueError(
                f"Contract leakage between {first} and {second}"
            )

    validate_splits({
        "train": splits["train"],
        "validation": splits["validation"],
    })

    total_samples = sum(
        row["samples"]
        for row in report.values()
    )

    if total_samples != 12000:
        raise ValueError(
            f"Expected 12000 samples, received {total_samples}"
        )

    log.info(
        "Complete dataset verified: %d samples",
        total_samples,
    )

    return report


# Model configuration

def create_model_config(configuration, max_length):
    if configuration["attention"] == "qv":
        targets = (
            "query",
            "value",
        )
    else:
        targets = (
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        )

    kwargs = {
        "base_model": BASE_MODEL,
        "max_length": max_length,
        "lora_r": configuration["rank"],
        "lora_alpha": configuration["alpha"],
        "lora_dropout": 0.1,
        "target_modules": targets,
    }

    fields = ModelConfig.__dataclass_fields__

    if "attention_mode" in fields:
        kwargs["attention_mode"] = configuration["attention"]

    return ModelConfig(**kwargs)


# Tokenization analysis

def inspect_tokenization(tokenizer, train_df):
    sample = train_df.sample(
        n=min(1000, len(train_df)),
        random_state=SEED,
    )

    texts = sample["text"].astype(str).tolist()

    encoded = tokenizer(
        texts,
        truncation=False,
        padding=False,
        verbose=False,
    )

    lengths = np.asarray([
        len(ids)
        for ids in encoded["input_ids"]
    ])

    if len(lengths) == 0:
        raise RuntimeError(
            "Tokenizer returned no sequences."
        )

    report = {
        "sample_size": len(lengths),
        "mean_tokens": float(lengths.mean()),
        "median_tokens": float(np.median(lengths)),
        "p95_tokens": float(
            np.percentile(lengths, 95)
        ),
        "maximum_tokens": int(lengths.max()),
        "above_256_pct": float(
            100 * np.mean(lengths > 256)
        ),
        "above_384_pct": float(
            100 * np.mean(lengths > 384)
        ),
        "above_512_pct": float(
            100 * np.mean(lengths > 512)
        ),
        "vocabulary_size": len(tokenizer),
    }

    log.info("Tokenizer statistics: %s", report)

    return report


# LoRA architecture verification

def verify_architecture(
    configuration,
    train_df,
    max_length,
):
    set_seed(SEED)

    cfg = create_model_config(
        configuration,
        max_length,
    )

    log.info(
        "Checking %s",
        configuration["name"],
    )

    tokenizer, model = build_model(cfg)

    summary = parameter_summary(model)

    base = model.get_base_model()

    hidden_size = base.config.hidden_size
    transformer_layers = base.config.num_hidden_layers
    attention_heads = base.config.num_attention_heads

    if base.config.model_type != "bert":
        raise ValueError(
            f"Unexpected model type: {base.config.model_type}"
        )

    if base.config.num_labels != NUM_LABELS:
        raise ValueError(
            "Incorrect classification output size."
        )

    if max_length > base.config.max_position_embeddings:
        raise ValueError(
            "Maximum sequence length exceeds model limit."
        )

    adapter_modules = [
        name
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
        and len(module.lora_A) > 0
    ]

    projections = (
        2
        if configuration["attention"] == "qv"
        else 4
    )

    expected_layers = (
        transformer_layers * projections
    )

    expected_parameters = (
        expected_layers
        * configuration["rank"]
        * hidden_size
        * 2
    )

    if len(adapter_modules) != expected_layers:
        raise RuntimeError(
            f"Expected {expected_layers} adapter layers, "
            f"found {len(adapter_modules)}."
        )

    if summary["lora_parameters"] != expected_parameters:
        raise RuntimeError(
            f"Expected {expected_parameters} LoRA parameters, "
            f"found {summary['lora_parameters']}."
        )

    if summary["frozen_parameters"] <= 0:
        raise RuntimeError(
            "Base model was not frozen."
        )

    classifier_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "classifier" in name
    )

    if classifier_parameters <= 0:
        raise RuntimeError(
            "Classification head is frozen."
        )

    invalid_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "lora_" not in name
        and "classifier" not in name
    ]

    if invalid_trainable:
        raise RuntimeError(
            f"Unexpected trainable parameters: "
            f"{invalid_trainable}"
        )

    sample = train_df.sample(
        n=4,
        random_state=SEED,
    )

    texts = sample["text"].astype(str).tolist()

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    labels = torch.tensor(
        labels_matrix(sample),
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():
        outputs = model(
            **inputs,
            labels=labels,
        )

    if outputs.logits.shape != (4, NUM_LABELS):
        raise RuntimeError(
            f"Unexpected output shape: {outputs.logits.shape}"
        )

    if not torch.isfinite(outputs.logits).all():
        raise RuntimeError(
            "Invalid output logits."
        )

    if outputs.loss is None:
        raise RuntimeError(
            "Classification loss was not calculated."
        )

    if not torch.isfinite(outputs.loss):
        raise RuntimeError(
            "Invalid classification loss."
        )

    probabilities = torch.sigmoid(
        outputs.logits
    )

    if not torch.isfinite(probabilities).all():
        raise RuntimeError(
            "Invalid classification scores."
        )

    tokenizer_stats = inspect_tokenization(
        tokenizer,
        train_df,
    )

    report = {
        "configuration": configuration["name"],
        "base_model": cfg.base_model,
        "model_repository": MODEL_REPOSITORY,
        "model_type": base.config.model_type,
        "hidden_size": hidden_size,
        "transformer_layers": transformer_layers,
        "attention_heads": attention_heads,
        "maximum_positions": (
            base.config.max_position_embeddings
        ),
        "rank": cfg.lora_r,
        "alpha": cfg.lora_alpha,
        "dropout": cfg.lora_dropout,
        "attention": configuration["attention"],
        "adapter_layers": len(adapter_modules),
        "adapter_modules": adapter_modules,
        "classifier_parameters": classifier_parameters,
        "forward_pass": "passed",
        "forward_loss": float(outputs.loss.item()),
        "output_shape": list(outputs.logits.shape),
        "tokenizer": tokenizer_stats,
        **summary,
    }

    log.info(
        "%s verified successfully.",
        configuration["name"],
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
        "Trainable percentage: %.4f%%",
        summary["trainable_pct"],
    )

    del model, base, tokenizer
    del inputs, outputs, labels, probabilities

    release_memory()

    return report


# Select a small training sample with positive label coverage.

def select_training_sample(df, size):
    if size > len(df):
        raise ValueError(
            "Requested sample exceeds dataset size."
        )

    y = labels_matrix(df)

    rng = np.random.default_rng(SEED)

    selected = set()

    for column in range(NUM_LABELS):
        indices = np.flatnonzero(
            y[:, column] == 1
        )

        if len(indices) > 0:
            chosen = rng.choice(
                indices,
                size=min(2, len(indices)),
                replace=False,
            )

            selected.update(
                chosen.tolist()
            )

    if len(selected) > size:
        raise ValueError(
            "Sample size too small for category coverage."
        )

    remaining = np.setdiff1d(
        np.arange(len(df)),
        np.asarray(
            sorted(selected),
            dtype=int,
        ),
    )

    extra = rng.choice(
        remaining,
        size=size - len(selected),
        replace=False,
    )

    selected.update(
        extra.tolist()
    )

    indices = np.asarray(
        sorted(selected)
    )

    rng.shuffle(indices)

    return df.iloc[indices].reset_index(
        drop=True
    )


# Training and checkpoint compatibility

def verify_training(
    splits,
    out_dir,
    max_length,
):
    from peft import PeftModel

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    from safetensors.torch import load_file

    log.info(
        "Starting Legal-BERT training compatibility test."
    )

    set_seed(SEED)

    configuration = CONFIGURATIONS[1]

    model_cfg = create_model_config(
        configuration,
        max_length,
    )

    train_sample = select_training_sample(
        splits["train"],
        64,
    )

    validation_sample = select_training_sample(
        splits["validation"],
        32,
    )

    sample_splits = {
        "train": train_sample,
        "validation": validation_sample,
    }

    validate_splits(sample_splits)

    adapter_dir = out_dir / "smoke-adapter"
    checkpoint_dir = out_dir / "smoke-checkpoints"

    train_cfg = TrainConfig(
        output_dir=str(adapter_dir),
        checkpoint_dir=str(checkpoint_dir),
        epochs=1.0,
        learning_rate=2e-4,
        train_batch_size=4,
        eval_batch_size=8,
        gradient_accumulation_steps=4,
        weight_decay=0.01,
        warmup_fraction=0.06,
        save_steps=2,
        seed=SEED,
        fp16=False,
        max_pos_weight=8.0,
        early_stopping_patience=3,
        dataloader_num_workers=0,
    )

    started = time.perf_counter()

    metrics = train(
        sample_splits,
        model_cfg,
        train_cfg,
        resume=False,
    )

    elapsed = time.perf_counter() - started

    release_memory()

    required = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "run_metadata.json",
        "validation_metrics.json",
    ]

    for filename in required:
        path = adapter_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing training output: {path}"
            )

        if path.stat().st_size == 0:
            raise RuntimeError(
                f"Empty training output: {path}"
            )

        log.info(
            "Verified training output: %s",
            filename,
        )

    metadata = json.loads(
        (adapter_dir / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if not metadata.get("best_checkpoint"):
        raise RuntimeError(
            "No best checkpoint selected."
        )

    best_checkpoint = Path(
        metadata["best_checkpoint"]
    )

    if not best_checkpoint.is_dir():
        raise RuntimeError(
            "Best checkpoint directory missing."
        )

    if "eval_loss" not in metrics:
        raise RuntimeError(
            "Validation loss missing."
        )

    if not np.isfinite(metrics["eval_loss"]):
        raise RuntimeError(
            "Invalid validation loss."
        )

    optimizer_steps = metadata.get(
        "optimizer_steps"
    )

    if optimizer_steps is not None:
        if optimizer_steps <= 0:
            raise RuntimeError(
                "No optimizer steps completed."
            )

    # Inspect the saved LoRA tensors.

    adapter_weights = load_file(
        str(
            adapter_dir / "adapter_model.safetensors"
        )
    )

    lora_b = {
        name: tensor
        for name, tensor in adapter_weights.items()
        if "lora_B" in name
    }

    if not lora_b:
        raise RuntimeError(
            "Missing LoRA B matrices."
        )

    updated = sum(
        int(
            torch.count_nonzero(tensor).item() > 0
        )
        for tensor in lora_b.values()
    )

    if updated == 0:
        raise RuntimeError(
            "No LoRA B matrices were updated."
        )

    for name, tensor in adapter_weights.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"Invalid saved parameter: {name}"
            )

    log.info(
        "Updated LoRA B matrices: %d",
        updated,
    )

    del adapter_weights, lora_b

    release_memory()

    # Reload the trained adapter using the local SafeTensors model.

    log.info(
        "Verifying direct PEFT adapter reload."
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_dir),
        local_files_only=True,
    )

    base_model = (
        AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,
            local_files_only=True,
            use_safetensors=True,
            num_labels=NUM_LABELS,
            problem_type="multi_label_classification",
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
    )

    reloaded_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_dir),
        is_trainable=False,
    )

    reloaded_model.eval()

    sample = validation_sample.iloc[:8].copy()

    inputs = tokenizer(
        sample["text"].astype(str).tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    with torch.inference_mode():
        outputs = reloaded_model(**inputs)

        direct_scores = torch.sigmoid(
            outputs.logits
        ).cpu().numpy()

    if direct_scores.shape != (8, NUM_LABELS):
        raise RuntimeError(
            "Invalid PEFT inference output."
        )

    if not np.isfinite(direct_scores).all():
        raise RuntimeError(
            "Non-finite PEFT inference scores."
        )

    del reloaded_model, base_model
    del inputs, tokenizer, outputs

    release_memory()

    # Verify compatibility with the project's inference class.

    log.info(
        "Verifying project inference compatibility."
    )

    analyzer = ContractRiskAnalyzer.from_pretrained(
        str(adapter_dir)
    )

    project_scores = np.asarray(
        predict_split(
            analyzer,
            sample,
            batch_size=8,
        )
    )

    if project_scores.shape != direct_scores.shape:
        raise RuntimeError(
            "Project inference returned an unexpected shape."
        )

    if not np.isfinite(project_scores).all():
        raise RuntimeError(
            "Invalid project inference values."
        )

    if np.any(project_scores < 0):
        raise RuntimeError(
            "Negative prediction probabilities."
        )

    if np.any(project_scores > 1):
        raise RuntimeError(
            "Prediction probabilities exceed one."
        )

    difference = float(
        np.max(
            np.abs(
                direct_scores - project_scores
            )
        )
    )

    log.info(
        "Maximum inference difference: %.8f",
        difference,
    )

    if difference > 0.001:
        raise RuntimeError(
            "Project inference differs from direct PEFT inference. "
            f"Maximum absolute difference: {difference:.6f}. "
            "Check the base model, tokenizer, sequence length, "
            "and saved classification layers."
        )

    del analyzer

    release_memory()

    return {
        "status": "passed",
        "configuration": configuration["name"],
        "training_samples": len(train_sample),
        "validation_samples": len(validation_sample),
        "training_seconds": round(elapsed, 2),
        "validation_loss": float(metrics["eval_loss"]),
        "optimizer_steps": optimizer_steps,
        "best_checkpoint": str(best_checkpoint),
        "updated_lora_b_matrices": updated,
        "checkpoint_selection": "passed",
        "adapter_saving": "passed",
        "adapter_reload": "passed",
        "project_inference": "passed",
        "maximum_prediction_difference": difference,
    }


# GitHub Actions report

def generate_report(report, out_dir):
    checkpoint = report["checkpoint"]

    lines = [
        "# Legal-BERT Compatibility Verification",
        "",
        "## Pretrained checkpoint",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Repository | {MODEL_REPOSITORY} |",
        f"| Revision | {MODEL_REVISION} |",
        "| Checkpoint format | SafeTensors |",
        f"| Weight tensors | {checkpoint['tensor_count']:,} |",
        f"| Classification labels | {checkpoint['num_labels']} |",
        "| Checkpoint validation | Passed |",
        "",
        "## Dataset verification",
        "",
        "| Split | Samples | Contracts |",
        "|---|---:|---:|",
    ]

    for name, data in report["dataset"].items():
        lines.append(
            f"| {name.title()} | "
            f"{data['samples']:,} | "
            f"{data['contracts']:,} |"
        )

    lines.extend([
        "",
        "**Total dataset samples:** 12,000",
        "",
        "## Legal-BERT architecture",
        "",
    ])

    architecture = report["architectures"][0]

    lines.extend([
        "| Setting | Value |",
        "|---|---:|",
        f"| Base model | {MODEL_REPOSITORY} |",
        f"| Hidden size | {architecture['hidden_size']} |",
        f"| Transformer layers | {architecture['transformer_layers']} |",
        f"| Attention heads | {architecture['attention_heads']} |",
        f"| Maximum positions | {architecture['maximum_positions']} |",
        f"| Risk categories | {NUM_LABELS} |",
        "",
        "## LoRA configuration comparison",
        "",
        "| Configuration | Rank | Alpha | Attention | Adapter layers | LoRA parameters | Trainable parameters | Trainable | Frozen |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ])

    for row in report["architectures"]:
        lines.append(
            f"| {row['configuration']} | "
            f"{row['rank']} | "
            f"{row['alpha']} | "
            f"{row['attention']} | "
            f"{row['adapter_layers']} | "
            f"{row['lora_parameters']:,} | "
            f"{row['trainable_parameters']:,} | "
            f"{row['trainable_pct']:.4f}% | "
            f"{100 - row['trainable_pct']:.4f}% |"
        )

    stats = architecture["tokenizer"]

    lines.extend([
        "",
        "## Tokenization analysis",
        "",
        "| Measurement | Value |",
        "|---|---:|",
        f"| Training examples inspected | {stats['sample_size']:,} |",
        f"| Vocabulary size | {stats['vocabulary_size']:,} |",
        f"| Average tokens | {stats['mean_tokens']:.2f} |",
        f"| Median tokens | {stats['median_tokens']:.2f} |",
        f"| 95th percentile | {stats['p95_tokens']:.2f} |",
        f"| Maximum tokens | {stats['maximum_tokens']} |",
        f"| Exceeding 256 tokens | {stats['above_256_pct']:.2f}% |",
        f"| Exceeding 384 tokens | {stats['above_384_pct']:.2f}% |",
        f"| Exceeding 512 tokens | {stats['above_512_pct']:.2f}% |",
        "",
        "## Training class distribution",
        "",
        "| Category | Positive samples | Positive weight |",
        "|---|---:|---:|",
    ])

    for name in LABELS:
        count = report["positive_counts"][name]
        weight = report["positive_weights"][name]

        lines.append(
            f"| {name} | {count:,} | {weight:.4f} |"
        )

    training = report["training"]

    lines.extend([
        "",
        "## Training compatibility test",
        "",
        "| Check | Result |",
        "|---|---:|",
        f"| Training status | {training['status']} |",
        f"| Configuration | {training['configuration']} |",
        f"| Training samples | {training['training_samples']} |",
        f"| Validation samples | {training['validation_samples']} |",
        f"| Optimizer steps | {training['optimizer_steps']} |",
        f"| Training time | {training['training_seconds']:.2f} seconds |",
        f"| Validation loss | {training['validation_loss']:.4f} |",
        f"| Updated LoRA B matrices | {training['updated_lora_b_matrices']} |",
        f"| Checkpoint selection | {training['checkpoint_selection']} |",
        f"| Adapter saving | {training['adapter_saving']} |",
        f"| Adapter reload | {training['adapter_reload']} |",
        f"| Project inference | {training['project_inference']} |",
        (
            "| Maximum prediction difference | "
            f"{training['maximum_prediction_difference']:.8f} |"
        ),
        "",
        "## Verification checklist",
        "",
        "- ✅ Expanded dataset verified",
        "- ✅ Contract separation verified",
        "- ✅ SafeTensors checkpoint downloaded",
        "- ✅ Pretrained weights inspected",
        "- ✅ Legal-BERT tokenizer loaded",
        "- ✅ Legal-BERT model loaded",
        "- ✅ Ten-label classification configured",
        "- ✅ Four LoRA architectures initialized",
        "- ✅ Attention projections verified",
        "- ✅ Adapter parameter counts verified",
        "- ✅ Classification head trainability verified",
        "- ✅ Multi-label forward passes completed",
        "- ✅ Training class weights calculated",
        "- ✅ Small training run completed",
        "- ✅ LoRA weight updates confirmed",
        "- ✅ Best checkpoint verified",
        "- ✅ Adapter saving and reloading verified",
        "- ✅ Project inference matched direct PEFT inference",
        "",
        "## Evaluation limitations",
        "",
        "This experiment verifies implementation compatibility.",
        "The small training run does not establish classification quality.",
        "Full training and comparative validation remain pending.",
        "No test predictions were generated.",
    ])

    markdown = "\n".join(lines)

    (out_dir / "legalbert_verification.md").write_text(
        markdown,
        encoding="utf-8",
    )

    summary_path = os.environ.get(
        "GITHUB_STEP_SUMMARY"
    )

    if summary_path:
        with open(
            summary_path,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(markdown + "\n")

    print(markdown)


# Main verification pipeline

def main():
    parser = argparse.ArgumentParser(
        description="Verify Legal-BERT training compatibility."
    )

    parser.add_argument(
        "--data-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--out-dir",
        default="results/legalbert-verification",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=384,
    )

    args = parser.parse_args()

    if not 1 <= args.max_length <= 512:
        raise ValueError(
            "Maximum length must be between 1 and 512."
        )

    set_seed(SEED)

    out_dir = Path(args.out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    started = time.perf_counter()

    report = {
        "base_model": BASE_MODEL,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "max_length": args.max_length,
        "architectures": [],
        "test_predictions_generated": False,
        "status": "started",
    }

    progress_path = (
        out_dir / "verification_progress.json"
    )

    save_json(report, progress_path)

    try:
        log.info("Checking training environment.")

        report["environment"] = environment_report()

        report["stage"] = "dataset_verification"

        log.info("Loading expanded CUAD dataset.")

        splits = load_splits(args.data_dir)

        dataset = verify_dataset(splits)

        report["dataset"] = dataset

        train_df = splits["train"]

        y_train = labels_matrix(train_df)

        positive_counts = {
            label: int(count)
            for label, count in zip(
                LABELS,
                y_train.sum(axis=0),
            )
        }

        weights = compute_pos_weights(
            train_df,
            max_weight=8.0,
        )

        if not np.isfinite(weights).all():
            raise RuntimeError(
                "Invalid training class weights."
            )

        if np.any(weights < 1) or np.any(weights > 8):
            raise RuntimeError(
                "Class weights outside expected range."
            )

        positive_weights = {
            label: float(weight)
            for label, weight in zip(
                LABELS,
                weights,
            )
        }

        report["positive_counts"] = positive_counts
        report["positive_weights"] = positive_weights

        save_json(report, progress_path)

        # Download the pinned SafeTensors checkpoint.

        report["stage"] = "checkpoint_download"

        log.info(
            "Preparing Legal-BERT SafeTensors model."
        )

        report["checkpoint"] = download_legalbert()

        save_json(report, progress_path)

        # Verify all four adapter configurations.

        for configuration in CONFIGURATIONS:
            report["stage"] = configuration["name"]

            save_json(report, progress_path)

            architecture = verify_architecture(
                configuration,
                train_df,
                args.max_length,
            )

            report["architectures"].append(
                architecture
            )

            save_json(report, progress_path)

        if len(report["architectures"]) != 4:
            raise RuntimeError(
                "Incomplete architecture verification."
            )

        # Perform the small training and inference test.

        report["stage"] = "training_compatibility"

        save_json(report, progress_path)

        report["training"] = verify_training(
            splits,
            out_dir,
            args.max_length,
        )

        report["total_seconds"] = round(
            time.perf_counter() - started,
            2,
        )

        report["status"] = "passed"
        report["stage"] = "completed"

        save_json(
            report,
            out_dir / "legalbert_verification.json",
        )

        save_json(
            report,
            progress_path,
        )

        generate_report(
            report,
            out_dir,
        )

        log.info(
            "Legal-BERT verification completed successfully."
        )

        log.info(
            "Total verification time: %.2f seconds",
            report["total_seconds"],
        )

    except Exception as error:
        report["status"] = "failed"

        report["error_type"] = type(error).__name__

        report["error_message"] = str(error)

        report["total_seconds"] = round(
            time.perf_counter() - started,
            2,
        )

        save_json(
            report,
            progress_path,
        )

        log.exception(
            "Legal-BERT verification failed during %s",
            report.get("stage", "initialization"),
        )

        raise

    finally:
        release_memory()


if __name__ == "__main__":
    main()
