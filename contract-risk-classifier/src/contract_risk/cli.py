"""Command-line interface for contract risk classification."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .labels import LABELS, taxonomy_markdown, validate_taxonomy


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


# Dataset preparation

def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .data_prep import PrepConfig, prepare

    validate_taxonomy()

    cfg = PrepConfig(
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        negative_ratio=args.negative_ratio,
        seed=args.seed,
    )

    output_dir = args.out_dir or args.data_dir

    _, stats = prepare(
        source=args.source,
        out_dir=output_dir,
        cfg=cfg,
    )

    print("\nDataset summary")
    print(f"Contracts: {stats['n_contracts']:,}")
    print(f"Clause chunks: {stats['n_chunks']:,}")
    print(f"Positive chunks: {stats['positive_chunks']:,}")
    print(f"Multi-label chunks: {stats['multi_label_chunks']:,}")

    if stats.get("imbalance_ratio") is not None:
        print(f"Imbalance ratio: {stats['imbalance_ratio']:.1f}x")

    for split, info in sorted(stats["per_split"].items()):
        print(
            f"{split}: {info['chunks']:,} chunks, "
            f"{info['contracts']:,} contracts"
        )

    print(f"\nDataset saved to {output_dir}")

    if args.plot:
        from .evaluate import plot_label_distribution

        path = plot_label_distribution(
            stats,
            Path(args.results_dir) / "label_distribution.png",
        )

        print(f"Saved plot to {path}")

    return 0


# Dataset verification

def _verify_dataset(splits, expanded=False):
    import numpy as np

    from .metrics import labels_matrix

    required = ("train", "validation", "test")

    expected_sizes = {
        "train": 9241,
        "validation": 1418,
        "test": 1341,
    }

    contract_ids = {}
    report = {}
    total = 0

    for name in required:
        if name not in splits:
            raise ValueError(f"Missing dataset split: {name}")

        df = splits[name]

        if df.empty:
            raise ValueError(f"Empty dataset split: {name}")

        required_columns = {
            "text",
            "labels",
            "contract_id",
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {sorted(missing)}"
            )

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name}")

        if df["text"].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty text in {name}")

        if df["contract_id"].isna().any():
            raise ValueError(f"Missing contract IDs in {name}")

        if expanded and len(df) != expected_sizes[name]:
            raise ValueError(
                f"Expected {expected_sizes[name]} samples in "
                f"{name}, received {len(df)}."
            )

        labels = labels_matrix(df)

        if labels.shape != (len(df), len(LABELS)):
            raise ValueError(
                f"Unexpected label dimensions in {name}"
            )

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                f"Invalid label values in {name}"
            )

        contract_ids[name] = set(
            df["contract_id"].astype(str)
        )

        if name == "train":
            counts = labels.sum(axis=0)

            for label, count in zip(LABELS, counts):
                if count == 0 or count == len(df):
                    raise ValueError(
                        f"Training label lacks class variation: {label}"
                    )

        report[name] = {
            "samples": int(len(df)),
            "contracts": int(len(contract_ids[name])),
        }

        total += len(df)

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = contract_ids[first] & contract_ids[second]

        if overlap:
            raise ValueError(
                f"Data leakage between {first} and {second}: "
                f"{len(overlap)} shared contracts."
            )

    print("\nDataset verification")

    for name in required:
        print(
            f"{name}: "
            f"{report[name]['samples']:,} samples, "
            f"{report[name]['contracts']:,} contracts"
        )

    print(f"Total samples: {total:,}")
    print(f"Risk categories: {len(LABELS)}")
    print("Contract separation verified.")

    return {
        "total_samples": int(total),
        "risk_categories": len(LABELS),
        "splits": report,
        "contract_separation": True,
        "expanded_size_verified": bool(expanded),
    }


def cmd_verify_data(args: argparse.Namespace) -> int:
    from .data_prep import load_splits

    validate_taxonomy()

    splits = load_splits(args.data_dir)

    report = _verify_dataset(
        splits,
        expanded=args.require_expanded,
    )

    path = Path(args.results_dir) / "dataset_verification.json"

    _save_json(report, path)

    print(f"\nVerification report saved to {path}")

    return 0


# Baseline models

def cmd_baseline(args: argparse.Namespace) -> int:
    from .baselines import BaselineConfig, run_baselines
    from .data_prep import load_splits

    splits = load_splits(args.data_dir)

    results = run_baselines(
        splits,
        BaselineConfig(),
        out_dir=args.results_dir,
        eval_split=args.eval_split,
    )

    print(f"\nEvaluation split: {args.eval_split}")

    print("\nMajority baseline")
    print(json.dumps(results["majority"]["summary"], indent=2))

    print("\nTF-IDF + Logistic Regression")
    print(json.dumps(results["tfidf_logreg"]["summary"], indent=2))

    print(f"\nResults saved to {args.results_dir}/baseline_metrics.json")

    return 0


# Model configuration

def _model_config(args: argparse.Namespace):
    from .modeling import ModelConfig

    alpha = (
        args.lora_alpha
        if args.lora_alpha is not None
        else args.lora_r * 2
    )

    return ModelConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=alpha,
        lora_dropout=args.lora_dropout,
        attention_mode=args.attention_mode,
        use_rslora=args.use_rslora,
    )


def _print_model_config(cfg):
    print("\nModel configuration")
    print(f"Base model: {cfg.base_model}")
    print(f"Maximum sequence length: {cfg.max_length}")
    print(f"LoRA rank: {cfg.lora_r}")
    print(f"LoRA alpha: {cfg.lora_alpha}")
    print(f"LoRA dropout: {cfg.lora_dropout}")
    print(f"Attention mode: {cfg.attention_mode}")
    print(f"Rank-stabilized LoRA: {cfg.use_rslora}")
    print(f"Risk categories: {cfg.num_labels}")


def _print_parameter_summary(summary):
    print("\nParameter counts")

    print(f"Total: {summary['total_parameters']:,}")
    print(f"Trainable: {summary['trainable_parameters']:,}")
    print(f"Frozen: {summary['frozen_parameters']:,}")
    print(f"LoRA: {summary['lora_parameters']:,}")

    print(
        f"Other trainable parameters: "
        f"{summary['other_trainable_parameters']:,}"
    )

    print(f"Adapter layers: {summary['adapter_layers']}")
    print(f"Trainable percentage: {summary['trainable_pct']:.4f}%")
    print(f"Frozen percentage: {summary['frozen_pct']:.4f}%")
    print(f"LoRA percentage: {summary['lora_pct']:.4f}%")


# Model parameter verification

def cmd_parameters(args: argparse.Namespace) -> int:
    from transformers import set_seed

    from .modeling import (
        build_model,
        environment_report,
        parameter_summary,
        verify_forward_pass,
    )

    validate_taxonomy()

    set_seed(args.seed)

    cfg = _model_config(args)

    tokenizer, model = build_model(cfg)

    summary = parameter_summary(model)

    _print_model_config(cfg)
    _print_parameter_summary(summary)

    verification = verify_forward_pass(
        model,
        tokenizer,
        cfg,
    )

    print("\nForward pass verification")
    print(f"Status: {verification['forward_pass']}")
    print(f"Output shape: {verification['output_shape']}")
    print(f"Device: {verification['device']}")

    report = {
        "model_config": cfg.to_dict(),
        "parameters": summary,
        "forward_pass": verification,
        "environment": environment_report(),
        "seed": args.seed,
    }

    path = Path(args.results_dir) / "parameter_summary.json"

    _save_json(report, path)

    print(f"\nParameter report saved to {path}")

    return 0


# LoRA configuration comparison

def cmd_compare_ranks(args: argparse.Namespace) -> int:
    import gc

    from transformers import set_seed

    from .modeling import (
        ModelConfig,
        build_model,
        environment_report,
        parameter_summary,
        verify_forward_pass,
    )

    validate_taxonomy()

    configurations = [
        {
            "name": "original_rank16",
            "rank": 16,
            "alpha": 32,
            "dropout": 0.1,
            "attention_mode": "qv",
            "use_rslora": False,
        },
        {
            "name": "full_rank8",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
            "attention_mode": "full",
            "use_rslora": False,
        },
        {
            "name": "full_rank16",
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "attention_mode": "full",
            "use_rslora": False,
        },
        {
            "name": "full_rank32",
            "rank": 32,
            "alpha": 64,
            "dropout": 0.05,
            "attention_mode": "full",
            "use_rslora": False,
        },
        {
            "name": "rslora_rank16",
            "rank": 16,
            "alpha": 8,
            "dropout": 0.05,
            "attention_mode": "full",
            "use_rslora": True,
        },
    ]

    results = []

    for experiment in configurations:
        print("\n" + "=" * 60)
        print(f"Checking {experiment['name']}")
        print("=" * 60)

        set_seed(args.seed)

        cfg = ModelConfig(
            base_model=args.base_model,
            max_length=args.max_length,
            lora_r=experiment["rank"],
            lora_alpha=experiment["alpha"],
            lora_dropout=experiment["dropout"],
            attention_mode=experiment["attention_mode"],
            use_rslora=experiment["use_rslora"],
        )

        tokenizer, model = build_model(cfg)

        summary = parameter_summary(model)

        verification = verify_forward_pass(
            model,
            tokenizer,
            cfg,
        )

        _print_model_config(cfg)
        _print_parameter_summary(summary)

        print(
            f"Forward pass: {verification['forward_pass']}"
        )

        results.append(
            {
                "name": experiment["name"],
                "model_config": cfg.to_dict(),
                "parameters": summary,
                "forward_pass": verification,
            }
        )

        del model
        del tokenizer

        gc.collect()

        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "base_model": args.base_model,
        "seed": args.seed,
        "configurations_checked": len(results),
        "environment": environment_report(),
        "experiments": results,
    }

    results_dir = Path(args.results_dir)

    _save_json(
        report,
        results_dir / "rank_comparison.json",
    )

    lines = [
        "# LoRA Configuration Verification",
        "",
        "| Configuration | Rank | Alpha | Attention | "
        "Adapter layers | LoRA parameters | "
        "Trainable percentage | Forward pass |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]

    for result in results:
        cfg = result["model_config"]
        params = result["parameters"]
        verification = result["forward_pass"]

        lines.append(
            f"| {result['name']} "
            f"| {cfg['lora_r']} "
            f"| {cfg['lora_alpha']} "
            f"| {cfg['attention_mode']} "
            f"| {params['adapter_layers']} "
            f"| {params['lora_parameters']:,} "
            f"| {params['trainable_pct']:.4f}% "
            f"| {verification['forward_pass']} |"
        )

    lines.extend(
        [
            "",
            "## Verification method",
            "",
            "- Each model was initialized with the same seed.",
            "- Adapter parameters were counted directly.",
            "- Classification output dimensions were checked.",
            "- Forward passes were checked for finite logits.",
            "- No model training was performed.",
            "- Classification performance remains unmeasured.",
            "",
        ]
    )

    markdown = "\n".join(lines)

    (results_dir / "rank_comparison.md").write_text(
        markdown,
        encoding="utf-8",
    )

    print("\n" + markdown)

    print(f"\nResults saved to {results_dir}")

    return 0


# LoRA training

def cmd_train(args: argparse.Namespace) -> int:
    from .data_prep import load_splits
    from .train import TrainConfig, train

    validate_taxonomy()

    splits = load_splits(args.data_dir)

    dataset_report = _verify_dataset(
        splits,
        expanded=args.require_expanded,
    )

    model_cfg = _model_config(args)

    output_dir = args.output_dir or args.adapter_dir

    train_cfg = TrainConfig(
        output_dir=output_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        warmup_fraction=args.warmup_fraction,
        save_steps=args.save_steps,
        seed=args.seed,
        fp16=not args.no_fp16,
        max_pos_weight=args.max_pos_weight,
        early_stopping_patience=args.patience,
        dataloader_num_workers=args.num_workers,
    )

    effective_batch_size = (
        train_cfg.train_batch_size
        * train_cfg.gradient_accumulation_steps
    )

    _print_model_config(model_cfg)

    print("\nTraining configuration")
    print(f"Epochs: {train_cfg.epochs}")
    print(f"Learning rate: {train_cfg.learning_rate}")
    print(f"Batch size: {train_cfg.train_batch_size}")
    print(f"Evaluation batch size: {train_cfg.eval_batch_size}")
    print(f"Effective batch size per device: {effective_batch_size}")
    print(f"Weight decay: {train_cfg.weight_decay}")
    print(f"Warmup fraction: {train_cfg.warmup_fraction}")
    print(f"Maximum positive weight: {train_cfg.max_pos_weight}")
    print("Class weighting: square root of negative/positive ratio")
    print(f"Early stopping patience: {train_cfg.early_stopping_patience}")
    print(f"Checkpoint interval: {train_cfg.save_steps}")
    print(f"Seed: {train_cfg.seed}")
    print(f"Resume training: {args.resume}")

    results_dir = Path(args.results_dir)

    experiment = {
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "dataset": dataset_report,
        "effective_batch_size": effective_batch_size,
        "seed": args.seed,
    }

    _save_json(
        experiment,
        results_dir / "training_configuration.json",
    )

    if args.verify_before_training:
        import gc

        from transformers import set_seed

        from .modeling import (
            build_model,
            parameter_summary,
            verify_forward_pass,
        )

        set_seed(args.seed)

        tokenizer, model = build_model(model_cfg)

        verification = verify_forward_pass(
            model,
            tokenizer,
            model_cfg,
        )

        summary = parameter_summary(model)

        _print_parameter_summary(summary)

        _save_json(
            {
                "model_config": model_cfg.to_dict(),
                "parameters": summary,
                "forward_pass": verification,
            },
            results_dir / "pretraining_verification.json",
        )

        del tokenizer
        del model

        gc.collect()

        print("\nPre-training verification passed.")

    metrics = train(
        splits,
        model_cfg,
        train_cfg,
        resume=args.resume,
    )

    print("\nFinal validation metrics")

    for key, value in sorted(metrics.items()):
        print(f"{key:<35} {value:.4f}")

    _save_json(
        metrics,
        results_dir / "validation_metrics.json",
    )

    metadata_path = Path(output_dir) / "run_metadata.json"

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        print("\nTraining parameters")
        print(f"Trainable: {metadata['trainable_parameters']:,}")
        print(f"Total: {metadata['total_parameters']:,}")
        print(f"Trainable percentage: {metadata['trainable_pct']:.4f}%")

        if metadata.get("best_checkpoint"):
            print(f"Best checkpoint: {metadata['best_checkpoint']}")

        if metadata.get("best_metric") is not None:
            print(
                f"Best validation macro F1: "
                f"{metadata['best_metric']:.4f}"
            )

        if metadata.get("pos_weights"):
            print("\nPositive class weights")

            for label, weight in zip(
                LABELS,
                metadata["pos_weights"],
            ):
                print(f"{label:<32} {weight:.4f}")

    print(f"\nAdapter saved to {output_dir}")

    return 0


# Model evaluation

def cmd_evaluate(args: argparse.Namespace) -> int:
    from .data_prep import load_splits
    from .evaluate import (
        full_evaluation,
        plot_confusion_for_label,
        plot_per_label_f1,
        predict_split,
    )
    from .inference import ContractRiskAnalyzer
    from .metrics import apply_thresholds, labels_matrix

    splits = load_splits(args.data_dir)

    _verify_dataset(
        splits,
        expanded=args.require_expanded,
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(args.adapter_dir)

    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_dir}"
        )

    analyzer = ContractRiskAnalyzer.from_pretrained(
        args.adapter_dir
    )

    baseline_path = results_dir / "baseline_metrics.json"

    baseline_metrics = None

    if baseline_path.exists():
        candidate = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )

        baseline_split = candidate.get(
            "config", {}
        ).get("eval_split")

        expected_train = len(splits["train"])
        expected_test = len(splits["test"])

        if (
            baseline_split == "test"
            and candidate.get("n_train") == expected_train
            and candidate.get("n_eval") == expected_test
        ):
            baseline_metrics = candidate
        else:
            print(
                "Baseline results do not match the current "
                "dataset sizes or evaluation split."
            )
    else:
        print("Baseline results unavailable. Run baseline first.")

    val_probs = predict_split(
        analyzer,
        splits["validation"],
        batch_size=args.batch_size,
    )

    test_probs = predict_split(
        analyzer,
        splits["test"],
        batch_size=args.batch_size,
    )

    results = full_evaluation(
        val_probs,
        splits["validation"],
        test_probs,
        splits["test"],
        out_dir=results_dir,
        baseline_metrics=baseline_metrics,
    )

    baseline_rows = None

    if baseline_metrics:
        baseline_rows = baseline_metrics.get(
            "tfidf_logreg", {}
        ).get("per_label")

    plot_per_label_f1(
        results["test_tuned_thresholds"]["per_label"],
        baseline_rows,
        results_dir / "per_label_f1.png",
    )

    y_test = labels_matrix(splits["test"])

    preds = apply_thresholds(
        test_probs,
        results["threshold_tuning"]["thresholds"],
    )

    for label in ("Uncapped Liability", "Auto-Renewal"):
        if label in LABELS:
            filename = label.replace(" ", "_").lower()

            plot_confusion_for_label(
                y_test,
                preds,
                label,
                results_dir / f"confusion_{filename}.png",
            )

    default = results["test_default_threshold"]["summary"]
    tuned = results["test_tuned_thresholds"]["summary"]

    print("\nTest evaluation")
    print(f"Default macro F1: {default['f1_macro']:.4f}")
    print(f"Tuned macro F1: {tuned['f1_macro']:.4f}")
    print(f"Tuned micro F1: {tuned['f1_micro']:.4f}")
    print(f"Macro precision: {tuned['precision_macro']:.4f}")
    print(f"Macro recall: {tuned['recall_macro']:.4f}")

    macro_change = tuned["f1_macro"] - default["f1_macro"]
    micro_change = tuned["f1_micro"] - default["f1_micro"]

    print(f"Macro F1 change: {macro_change:+.4f}")
    print(f"Micro F1 change: {micro_change:+.4f}")

    report_path = results_dir / "evaluation_report.md"

    print("\n" + report_path.read_text(encoding="utf-8"))

    return 0


# Estimated review costs

def cmd_roi(args: argparse.Namespace) -> int:
    from .roi import (
        ROIAssumptions,
        compute_roi,
        roi_markdown,
        save_roi,
        sensitivity_table,
    )

    overrides = {}

    if args.flag_rate is not None:
        overrides["flag_rate"] = args.flag_rate

    if args.recall is not None:
        overrides["model_recall"] = args.recall

    if args.contracts is not None:
        overrides["contracts_per_year"] = args.contracts

    if args.rate is not None:
        overrides["blended_lawyer_hourly_cost"] = args.rate

    assumptions = ROIAssumptions(**overrides)

    result = compute_roi(assumptions)
    sensitivity = sensitivity_table(assumptions)

    print(roi_markdown(result, sensitivity))

    path = save_roi(
        result,
        sensitivity,
        args.results_dir,
    )

    print(f"\nSaved to {path}")

    return 0


# Contract inference

def cmd_analyze(args: argparse.Namespace) -> int:
    from .inference import ContractRiskAnalyzer

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    if not text.strip():
        raise ValueError("Contract text cannot be empty.")

    analyzer = ContractRiskAnalyzer.from_pretrained(
        args.adapter_dir,
        thresholds_path=Path(args.results_dir) / "thresholds.json",
    )

    report = analyzer.analyze(text)

    print(report.summary_text())

    for finding in report.findings:
        print(
            f"\n[Clause {finding.clause_index}] "
            f"{', '.join(finding.flags)} "
            f"({finding.max_severity})"
        )

        print(f"  {finding.text[:200]}...")

    if args.json:
        _save_json(
            report.to_dict(),
            Path(args.json),
        )

        print(f"\nReport saved to {args.json}")

    return 0


def cmd_taxonomy(args: argparse.Namespace) -> int:
    validate_taxonomy()
    print(taxonomy_markdown())

    return 0


# Shared model arguments

def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-model",
        default="distilbert-base-uncased",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=None,
        help="Defaults to twice the LoRA rank",
    )

    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--attention-mode",
        choices=["qv", "full"],
        default="full",
        help="Select query/value or all attention projections",
    )

    parser.add_argument(
        "--use-rslora",
        action="store_true",
        help="Enable rank-stabilized LoRA",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contract_risk",
        description="Multi-label contract risk classification using LoRA.",
    )

    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--adapter-dir", default="models/lora-adapter")

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    p = sub.add_parser(
        "prepare-data",
        help="Prepare CUAD clause-level datasets",
    )

    p.add_argument("--source", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--min-chars", type=int, default=250)
    p.add_argument("--max-chars", type=int, default=1400)
    p.add_argument("--negative-ratio", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot", action="store_true")

    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser(
        "verify-data",
        help="Verify dataset integrity and contract separation",
    )

    p.add_argument(
        "--require-expanded",
        action="store_true",
    )

    p.set_defaults(func=cmd_verify_data)

    p = sub.add_parser(
        "baseline",
        help="Run majority and TF-IDF baselines",
    )

    p.add_argument(
        "--eval-split",
        choices=["validation", "test"],
        default="test",
    )

    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser(
        "parameters",
        help="Inspect model parameters and verify inference",
    )

    _add_model_arguments(p)

    p.set_defaults(func=cmd_parameters)

    p = sub.add_parser(
        "compare-ranks",
        help="Compare five LoRA configurations without training",
    )

    p.add_argument(
        "--base-model",
        default="distilbert-base-uncased",
    )

    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)

    p.set_defaults(func=cmd_compare_ranks)

    p = sub.add_parser(
        "train",
        help="Fine-tune the contract classifier",
    )

    _add_model_arguments(p)

    p.add_argument("--epochs", type=float, default=6.0)

    p.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )

    p.add_argument(
        "--max-pos-weight",
        type=float,
        default=8.0,
    )

    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)

    p.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
    )

    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-fraction", type=float, default=0.06)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--resume", action="store_true")

    p.add_argument(
        "--require-expanded",
        action="store_true",
        help="Require the verified 12,000-sample dataset",
    )

    p.add_argument(
        "--verify-before-training",
        action="store_true",
        help="Run a forward-pass check before training",
    )

    p.set_defaults(func=cmd_train)

    p = sub.add_parser(
        "evaluate",
        help="Calibrate thresholds and evaluate test predictions",
    )

    p.add_argument("--batch-size", type=int, default=32)

    p.add_argument(
        "--require-expanded",
        action="store_true",
    )

    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser(
        "roi",
        help="Estimate review costs and savings",
    )

    p.add_argument("--flag-rate", type=float, default=None)
    p.add_argument("--recall", type=float, default=None)
    p.add_argument("--contracts", type=int, default=None)
    p.add_argument("--rate", type=float, default=None)

    p.set_defaults(func=cmd_roi)

    p = sub.add_parser(
        "analyze",
        help="Analyze a contract from a file or standard input",
    )

    p.add_argument("--file", default=None)
    p.add_argument("--json", default=None)

    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser(
        "taxonomy",
        help="Display contract risk categories",
    )

    p.set_defaults(func=cmd_taxonomy)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()

    args = parser.parse_args(argv)

    _setup_logging(args.verbose)

    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
