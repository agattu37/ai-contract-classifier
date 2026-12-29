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
from contract_risk.labels import LABELS, NUM_LABELS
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

BASE_MODEL = "nlpaueb/legal-bert-base-uncased"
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
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(f"Unsupported type: {type(value)}")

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
            raise ValueError(f"Missing dataset split: {name}")

        df = splits[name]

        if len(df) != samples:
            raise ValueError(
                f"Expected {samples} samples in {name}, "
                f"received {len(df)}."
            )

        if "contract_id" not in df.columns:
            raise ValueError(f"Missing contract IDs in {name}")

        if df["contract_id"].isna().any():
            raise ValueError(f"Invalid contract IDs in {name}")

        ids = set(df["contract_id"].astype(str))

        if len(ids) != contract_count:
            raise ValueError(
                f"Unexpected contract count in {name}: {len(ids)}"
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

    return report


def create_model_config(configuration, max_length):
    targets = (
        ("query", "value")
        if configuration["attention"] == "qv"
        else (
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        )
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
        return_length=True,
        verbose=False,
    )

    lengths = np.asarray(
        [len(ids) for ids in encoded["input_ids"]]
    )

    report = {
        "sample_size": len(lengths),
        "mean_tokens": float(lengths.mean()),
        "median_tokens": float(np.median(lengths)),
        "p95_tokens": float(np.percentile(lengths, 95)),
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


def verify_architecture(configuration, train_df, max_length):
    set_seed(SEED)

    cfg = create_model_config(
        configuration,
        max_length,
    )

    log.info("Checking %s", configuration["name"])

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
        raise ValueError("Incorrect classification output size.")

    if max_length > base.config.max_position_embeddings:
        raise ValueError("Maximum sequence length exceeds model limit.")

    adapter_modules = [
        name
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
        and len(module.lora_A) > 0
    ]

    projections = (
        2 if configuration["attention"] == "qv" else 4
    )

    expected_layers = transformer_layers * projections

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
        raise RuntimeError("Base model was not frozen.")

    classifier_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "classifier" in name
    )

    if classifier_parameters <= 0:
        raise RuntimeError("Classification head is frozen.")

    invalid_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "lora_" not in name
        and "classifier" not in name
    ]

    if invalid_trainable:
        raise RuntimeError(
            f"Unexpected trainable parameters: {invalid_trainable}"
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
        raise RuntimeError("Invalid output logits.")

    if not torch.isfinite(outputs.loss):
        raise RuntimeError("Invalid classification loss.")

    probabilities = torch.sigmoid(outputs.logits)

    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Invalid classification scores.")

    tokenizer_stats = inspect_tokenization(
        tokenizer,
        train_df,
    )

    report = {
        "configuration": configuration["name"],
        "base_model": cfg.base_model,
        "model_type": base.config.model_type,
        "hidden_size": hidden_size,
        "transformer_layers": transformer_layers,
        "attention_heads": attention_heads,
        "maximum_positions": base.config.max_position_embeddings,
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
        "%s verified: %d trainable parameters, %.4f%% trainable",
        configuration["name"],
        summary["trainable_parameters"],
        summary["trainable_pct"],
    )

    del model, base, tokenizer
    del inputs, outputs, labels, probabilities

    release_memory()

    return report


def select_training_sample(df, size):
    if size > len(df):
        raise ValueError("Requested sample exceeds dataset size.")

    y = labels_matrix(df)

    rng = np.random.default_rng(SEED)

    selected = set()

    # Include positive examples from each available category.
    for column in range(NUM_LABELS):
        indices = np.flatnonzero(y[:, column] == 1)

        if len(indices) > 0:
            chosen = rng.choice(
                indices,
                size=min(2, len(indices)),
                replace=False,
            )

            selected.update(chosen.tolist())

    if len(selected) > size:
        raise ValueError(
            "Sample size too small for category coverage."
        )

    remaining = np.setdiff1d(
        np.arange(len(df)),
        np.asarray(sorted(selected), dtype=int),
    )

    extra = rng.choice(
        remaining,
        size=size - len(selected),
        replace=False,
    )

    selected.update(extra.tolist())

    indices = np.asarray(sorted(selected))
    rng.shuffle(indices)

    return df.iloc[indices].reset_index(drop=True)


def verify_training(splits, out_dir, max_length):
    from peft import PeftModel
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    from contract_risk.labels import ID2LABEL, LABEL2ID

    log.info("Starting Legal-BERT training compatibility test.")

    configuration = CONFIGURATIONS[1]

    model_cfg = create_model_config(
        configuration,
        max_length,
    )

    train_sample = select_training_sample(
        splits["train"],
        64,
    )

    validation_sample = splits["validation"].sample(
        n=32,
        random_state=SEED,
    ).reset_index(drop=True)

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

        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing training output: {path}"
            )

    metadata = json.loads(
        (adapter_dir / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if not metadata.get("best_checkpoint"):
        raise RuntimeError("No best checkpoint selected.")

    if not Path(metadata["best_checkpoint"]).is_dir():
        raise RuntimeError("Best checkpoint directory missing.")

    if "eval_loss" not in metrics:
        raise RuntimeError("Validation loss missing.")

    if not np.isfinite(metrics["eval_loss"]):
        raise RuntimeError("Invalid validation loss.")

    from safetensors.torch import load_file

    adapter_weights = load_file(
        str(adapter_dir / "adapter_model.safetensors")
    )

    lora_b = {
        name: tensor
        for name, tensor in adapter_weights.items()
        if "lora_B" in name
    }

    if not lora_b:
        raise RuntimeError("Missing LoRA B matrices.")

    updated = sum(
        int(torch.count_nonzero(tensor).item() > 0)
        for tensor in lora_b.values()
    )

    if updated == 0:
        raise RuntimeError("No LoRA B matrices were updated.")

    for name, tensor in adapter_weights.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"Invalid saved parameter: {name}"
            )

    del adapter_weights, lora_b

    release_memory()

    log.info("Verifying direct PEFT adapter reload.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_dir)
    )

    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    reloaded_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_dir),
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
        direct_scores = torch.sigmoid(
            reloaded_model(**inputs).logits
        ).cpu().numpy()

    if direct_scores.shape != (8, NUM_LABELS):
        raise RuntimeError("Invalid PEFT inference output.")

    del reloaded_model, base_model
    del inputs, tokenizer

    release_memory()

    log.info("Verifying project inference compatibility.")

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
        raise RuntimeError("Invalid project inference values.")

    difference = float(
        np.max(np.abs(direct_scores - project_scores))
    )

    if difference > 0.001:
        raise RuntimeError(
            "Project inference differs from direct PEFT inference. "
            f"Maximum absolute difference: {difference:.6f}"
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
        "optimizer_steps": metadata.get("optimizer_steps"),
        "best_checkpoint": metadata["best_checkpoint"],
        "updated_lora_b_matrices": updated,
        "checkpoint_selection": "passed",
        "adapter_saving": "passed",
        "adapter_reload": "passed",
        "project_inference": "passed",
        "maximum_prediction_difference": difference,
    }


def generate_report(report, out_dir):
    lines = [
        "# Legal-BERT Compatibility Verification",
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
        f"| Base model | {BASE_MODEL} |",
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
        "- ✅ Legal-BERT tokenizer loaded",
        "- ✅ Legal-BERT model loaded",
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

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")

    if summary_path:
        with open(
            summary_path,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(markdown + "\n")

    print(markdown)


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
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()

    log.info("Loading expanded CUAD dataset.")

    splits = load_splits(args.data_dir)

    dataset = verify_dataset(splits)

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
        raise RuntimeError("Invalid training class weights.")

    if np.any(weights < 1) or np.any(weights > 8):
        raise RuntimeError("Class weights outside expected range.")

    positive_weights = {
        label: float(weight)
        for label, weight in zip(LABELS, weights)
    }

    report = {
        "base_model": BASE_MODEL,
        "seed": SEED,
        "max_length": args.max_length,
        "environment": environment_report(),
        "dataset": dataset,
        "positive_counts": positive_counts,
        "positive_weights": positive_weights,
        "architectures": [],
        "test_predictions_generated": False,
    }

    save_json(
        report,
        out_dir / "verification_progress.json",
    )

    for configuration in CONFIGURATIONS:
        architecture = verify_architecture(
            configuration,
            train_df,
            args.max_length,
        )

        report["architectures"].append(architecture)

        save_json(
            report,
            out_dir / "verification_progress.json",
        )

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

    save_json(
        report,
        out_dir / "legalbert_verification.json",
    )

    generate_report(report, out_dir)

    log.info("Legal-BERT verification completed successfully.")


if __name__ == "__main__":
    main()
