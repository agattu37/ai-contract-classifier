"""One entrypoint for the whole pipeline.

    python -m contract_risk.cli prepare-data
    python -m contract_risk.cli baseline
    python -m contract_risk.cli train
    python -m contract_risk.cli evaluate
    python -m contract_risk.cli roi
    python -m contract_risk.cli analyze --file data/sample_contract.txt

Having a CLI instead of only notebooks is a small thing that reads as
professional: it means every result in the README was produced by a command
someone else can run, in order, and get the same artifacts.
"""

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


# ---------------------------------------------------------------------------


def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .data_prep import PrepConfig, prepare

    validate_taxonomy()
    cfg = PrepConfig(
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        negative_ratio=args.negative_ratio,
        seed=args.seed,
    )
    df, stats = prepare(source=args.source, out_dir=args.out_dir, cfg=cfg)
    print(f"\nBuilt {stats['n_chunks']:,} clause chunks from {stats['n_contracts']} contracts")
    print(f"  positive chunks : {stats['positive_chunks']:,}")
    print(f"  multi-label     : {stats['multi_label_chunks']:,}")
    print(f"  imbalance ratio : {stats['imbalance_ratio']:.1f}x")
    for split, info in sorted(stats["per_split"].items()):
        print(f"  {split:<11}: {info['chunks']:>6,} chunks / {info['contracts']:>3} contracts")
    print(f"\nSaved to {args.out_dir}/")

    if args.plot:
        from .evaluate import plot_label_distribution

        path = plot_label_distribution(stats, Path(args.results_dir) / "label_distribution.png")
        print(f"Wrote {path}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    from .baselines import BaselineConfig, run_baselines
    from .data_prep import load_splits

    splits = load_splits(args.data_dir)
    results = run_baselines(splits, BaselineConfig(), out_dir=args.results_dir)
    print("\nBaseline A (majority) :", json.dumps(results["majority"]["summary"], indent=None))
    print("Baseline B (TF-IDF+LR):", json.dumps(results["tfidf_logreg"]["summary"], indent=None))
    print(f"\nSaved to {args.results_dir}/baseline_metrics.json")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .data_prep import load_splits
    from .modeling import ModelConfig
    from .train import TrainConfig, train

    splits = load_splits(args.data_dir)
    model_cfg = ModelConfig(base_model=args.base_model, max_length=args.max_length, lora_r=args.lora_r)
    train_cfg = TrainConfig(
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        train_batch_size=args.batch_size,
    )
    metrics = train(splits, model_cfg, train_cfg, resume=args.resume)
    print("\nFinal validation metrics:")
    for key, value in sorted(metrics.items()):
        print(f"  {key:<28} {value:.4f}")
    print(f"\nAdapter saved to {args.output_dir}/")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .data_prep import load_splits
    from .evaluate import full_evaluation, plot_per_label_f1, predict_split
    from .inference import ContractRiskAnalyzer
    from .metrics import apply_thresholds, labels_matrix

    splits = load_splits(args.data_dir)
    analyzer = ContractRiskAnalyzer.from_pretrained(args.adapter_dir)

    baseline_path = Path(args.results_dir) / "baseline_metrics.json"
    baseline_metrics = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    )
    if baseline_metrics is None:
        print("No baseline_metrics.json found - run `baseline` first for a comparison table.")

    val_probs = predict_split(analyzer, splits["validation"])
    test_probs = predict_split(analyzer, splits["test"])
    results = full_evaluation(
        val_probs, splits["validation"], test_probs, splits["test"],
        out_dir=args.results_dir, baseline_metrics=baseline_metrics,
    )

    plot_per_label_f1(
        results["test_tuned_thresholds"]["per_label"],
        baseline_metrics["tfidf_logreg"]["per_label"] if baseline_metrics else None,
        Path(args.results_dir) / "per_label_f1.png",
    )
    from .evaluate import plot_confusion_for_label

    y_test = labels_matrix(splits["test"])
    preds = apply_thresholds(test_probs, results["threshold_tuning"]["thresholds"])
    for label in ("Uncapped Liability", "Auto-Renewal"):
        plot_confusion_for_label(
            y_test, preds, label,
            Path(args.results_dir) / f"confusion_{label.replace(' ', '_').lower()}.png",
        )

    print("\n" + (Path(args.results_dir) / "evaluation_report.md").read_text(encoding="utf-8"))
    return 0


def cmd_roi(args: argparse.Namespace) -> int:
    from .roi import ROIAssumptions, compute_roi, roi_markdown, save_roi, sensitivity_table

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
    path = save_roi(result, sensitivity, args.results_dir)
    print(f"\nSaved to {path}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from .inference import ContractRiskAnalyzer

    text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    analyzer = ContractRiskAnalyzer.from_pretrained(
        args.adapter_dir, thresholds_path=Path(args.results_dir) / "thresholds.json"
    )
    report = analyzer.analyze(text)
    print(report.summary_text())
    print()
    for finding in report.findings:
        print(f"[clause {finding.clause_index}] {', '.join(finding.flags)} ({finding.max_severity})")
        print(f"  {finding.text[:200]}...")
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")
    return 0


def cmd_taxonomy(args: argparse.Namespace) -> int:
    validate_taxonomy()
    print(taxonomy_markdown())
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contract_risk",
        description="AI Contract Risk Classifier - CUAD, LoRA, and a business case.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--adapter-dir", default="models/lora-adapter")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="CUAD -> clause-level multi-label splits")
    p.add_argument("--source", default=None, help="path to CUADv1.json or data.zip")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--min-chars", type=int, default=250)
    p.add_argument("--max-chars", type=int, default=1400)
    p.add_argument("--negative-ratio", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot", action="store_true", help="also write label_distribution.png")
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("baseline", help="majority + TF-IDF/LogReg control group")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("train", help="LoRA fine-tune the clause classifier")
    p.add_argument("--base-model", default="distilbert-base-uncased")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--epochs", type=float, default=6.0)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-dir", default="models/lora-adapter")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="tune thresholds on validation, report on test")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("roi", help="business case with sensitivity analysis")
    p.add_argument("--flag-rate", type=float, default=None)
    p.add_argument("--recall", type=float, default=None)
    p.add_argument("--contracts", type=int, default=None)
    p.add_argument("--rate", type=float, default=None)
    p.set_defaults(func=cmd_roi)

    p = sub.add_parser("analyze", help="score one contract from a file or stdin")
    p.add_argument("--file", default=None)
    p.add_argument("--json", default=None, help="also write the report as JSON")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("taxonomy", help="print the CUAD -> risk label mapping")
    p.set_defaults(func=cmd_taxonomy)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
