"""Optimize LoRA thresholds and compare contract risk classifiers."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from contract_risk.data_prep import load_splits
from contract_risk.evaluate import predict_split
from contract_risk.inference import ContractRiskAnalyzer
from contract_risk.labels import LABELS, NUM_LABELS
from contract_risk.metrics import labels_matrix


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger(__name__)

SEED = 42
N_FOLDS = 5

THRESHOLDS = np.round(
    np.arange(0.10, 0.951, 0.025),
    3,
)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(f"Unsupported value: {type(value)}")

    path.write_text(
        json.dumps(
            data,
            indent=2,
            default=convert,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def verify_dataset(splits):
    expected = {
        "train": 9241,
        "validation": 1418,
        "test": 1341,
    }

    contracts = {}

    for name, count in expected.items():
        if name not in splits:
            raise ValueError(f"Missing split: {name}")

        df = splits[name]

        if len(df) != count:
            raise ValueError(
                f"{name}: expected {count}, received {len(df)}"
            )

        if "contract_id" not in df.columns:
            raise ValueError(f"Missing contract_id in {name}")

        if df["contract_id"].isna().any():
            raise ValueError(f"Missing contract IDs in {name}")

        contracts[name] = set(
            df["contract_id"].astype(str)
        )

        log.info(
            "%s: %d samples, %d contracts",
            name,
            len(df),
            len(contracts[name]),
        )

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = contracts[first] & contracts[second]

        if overlap:
            raise ValueError(
                f"Contract overlap between {first} and {second}"
            )

    for name in ("train", "validation"):
        df = splits[name]

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name}")

        y = labels_matrix(df)

        if y.shape != (len(df), NUM_LABELS):
            raise ValueError(f"Invalid labels in {name}")

        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"Non-binary labels in {name}")

    log.info("Dataset verification passed.")


def verify_scores(scores, rows):
    scores = np.asarray(scores, dtype=np.float64)

    if scores.shape != (rows, NUM_LABELS):
        raise ValueError(
            f"Unexpected prediction shape: {scores.shape}"
        )

    if not np.isfinite(scores).all():
        raise ValueError("Predictions contain invalid values.")

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Scores must be between zero and one.")

    return scores


def word_features():
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=80000,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )


def combined_features():
    return FeatureUnion([
        (
            "word",
            word_features(),
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=80000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
    ])


def train_linear_models(train_df, val_df):
    train_text = train_df["text"].astype(str).tolist()
    val_text = val_df["text"].astype(str).tolist()

    y_train = labels_matrix(train_df)

    log.info("Training logistic regression.")

    vectorizer = word_features()

    x_train = vectorizer.fit_transform(train_text)
    x_val = vectorizer.transform(val_text)

    logistic = OneVsRestClassifier(
        LogisticRegression(
            C=10.0,
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=SEED,
        ),
        n_jobs=1,
    )

    logistic.fit(x_train, y_train)

    logistic_scores = logistic.predict_proba(x_val)

    del logistic, vectorizer, x_train, x_val
    gc.collect()

    log.info("Training combined TF-IDF Linear SVM.")

    vectorizer = combined_features()

    x_train = vectorizer.fit_transform(train_text)
    x_val = vectorizer.transform(val_text)

    svm = OneVsRestClassifier(
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            random_state=SEED,
        ),
        n_jobs=1,
    )

    svm.fit(x_train, y_train)

    # Transform decision margins to bounded scores.
    # These are not calibrated probabilities.
    svm_scores = expit(
        svm.decision_function(x_val)
    )

    del svm, vectorizer, x_train, x_val
    gc.collect()

    return {
        "logistic": verify_scores(
            logistic_scores,
            len(val_df),
        ),
        "svm": verify_scores(
            svm_scores,
            len(val_df),
        ),
    }


def load_lora_predictions(adapter_dir, val_df, batch_size):
    import torch

    adapter_dir = Path(adapter_dir)

    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"Adapter directory missing: {adapter_dir}"
        )

    config_path = adapter_dir / "adapter_config.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    metadata_path = adapter_dir / "run_metadata.json"

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if "labels" in metadata:
            if list(metadata["labels"]) != list(LABELS):
                raise ValueError(
                    "Adapter label order does not match taxonomy."
                )

    log.info("Loading adapter from %s", adapter_dir)

    analyzer = ContractRiskAnalyzer.from_pretrained(
        str(adapter_dir)
    )

    with torch.inference_mode():
        scores = predict_split(
            analyzer,
            val_df,
            batch_size=batch_size,
        )

    scores = verify_scores(scores, len(val_df))

    del analyzer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("LoRA validation predictions completed.")

    return scores


def calculate_metrics(y_true, predictions, scores):
    false_positives = int(
        np.sum((predictions == 1) & (y_true == 0))
    )

    false_negatives = int(
        np.sum((predictions == 0) & (y_true == 1))
    )

    true_positives = int(
        np.sum((predictions == 1) & (y_true == 1))
    )

    return {
        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_micro": float(
            f1_score(
                y_true,
                predictions,
                average="micro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "map_macro": float(
            average_precision_score(
                y_true,
                scores,
                average="macro",
            )
        ),
        "subset_accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def category_metrics(y_true, predictions):
    rows = []

    for i, label in enumerate(LABELS):
        actual = y_true[:, i]
        predicted = predictions[:, i]

        tp = int(np.sum((actual == 1) & (predicted == 1)))
        fp = int(np.sum((actual == 0) & (predicted == 1)))
        fn = int(np.sum((actual == 1) & (predicted == 0)))
        tn = int(np.sum((actual == 0) & (predicted == 0)))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)

        rows.append({
            "category": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(actual.sum()),
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
        })

    return rows


def macro_f1_fast(y_true, predictions):
    tp = np.sum(
        (predictions == 1) & (y_true == 1),
        axis=0,
    )

    actual = y_true.sum(axis=0)
    predicted = predictions.sum(axis=0)

    denominator = actual + predicted

    scores = np.divide(
        2.0 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator > 0,
    )

    return float(scores.mean())


def optimize_thresholds(y_true, scores):
    thresholds = np.full(NUM_LABELS, 0.5)

    for i in range(NUM_LABELS):
        actual = y_true[:, i].astype(bool)

        if actual.sum() < 5:
            continue

        candidate_predictions = (
            scores[:, i, None] >= THRESHOLDS[None, :]
        )

        tp = np.sum(
            candidate_predictions & actual[:, None],
            axis=0,
        )

        denominator = (
            candidate_predictions.sum(axis=0)
            + actual.sum()
        )

        f1 = np.divide(
            2.0 * tp,
            denominator,
            out=np.zeros_like(tp, dtype=float),
            where=denominator > 0,
        )

        best = np.flatnonzero(
            np.isclose(f1, f1.max())
        )

        index = best[
            np.argmin(
                np.abs(THRESHOLDS[best] - 0.5)
            )
        ]

        thresholds[i] = THRESHOLDS[index]

    return thresholds


def weight_combinations(n_models, resolution=10):
    combinations = []

    for values in product(
        range(resolution + 1),
        repeat=n_models,
    ):
        if sum(values) != resolution:
            continue

        combinations.append(
            np.asarray(values, dtype=float) / resolution
        )

    return combinations


def blend_scores(score_stack, weights):
    return np.einsum(
        "m,mnl->nl",
        weights,
        score_stack,
        optimize=False,
    )


def optimize_weights(y_true, score_stack, combinations):
    best_score = -1.0
    best_weights = None

    for weights in combinations:
        combined = blend_scores(
            score_stack,
            weights,
        )

        predictions = combined >= 0.5

        score = macro_f1_fast(
            y_true,
            predictions,
        )

        if score > best_score:
            best_score = score
            best_weights = weights.copy()

    return best_weights


def fit_strategy(
    strategy,
    y_calibration,
    calibration_stack,
    model_names,
    combinations,
):
    thresholds = np.full(NUM_LABELS, 0.5)

    if strategy.startswith("ensemble_"):
        weights = optimize_weights(
            y_calibration,
            calibration_stack,
            combinations,
        )
    else:
        model_name = strategy.rsplit("_", 1)[0]

        weights = np.zeros(len(model_names))
        weights[model_names.index(model_name)] = 1.0

    calibration_scores = blend_scores(
        calibration_stack,
        weights,
    )

    if strategy.endswith("_tuned"):
        thresholds = optimize_thresholds(
            y_calibration,
            calibration_scores,
        )

    return weights, thresholds


def grouped_validation(y_true, groups, predictions):
    model_names = list(predictions)
    score_stack = np.stack(
        [predictions[name] for name in model_names]
    )

    combinations = weight_combinations(
        len(model_names)
    )

    strategies = []

    for name in model_names:
        strategies.append(f"{name}_default")
        strategies.append(f"{name}_tuned")

    strategies.extend([
        "ensemble_default",
        "ensemble_tuned",
    ])

    log.info(
        "Evaluating %d weight combinations.",
        len(combinations),
    )

    splitter = GroupKFold(n_splits=N_FOLDS)

    folds = list(
        splitter.split(
            np.arange(len(y_true)),
            y_true,
            groups,
        )
    )

    results = {}
    all_predictions = {}
    fold_details = {}

    for strategy in strategies:
        log.info("Evaluating %s", strategy)

        oof_predictions = np.zeros_like(
            y_true,
            dtype=np.int8,
        )

        oof_scores = np.zeros_like(
            y_true,
            dtype=float,
        )

        seen = np.zeros(len(y_true), dtype=int)

        strategy_folds = []

        for fold, (cal_idx, hold_idx) in enumerate(
            folds,
            start=1,
        ):
            cal_groups = set(groups[cal_idx])
            hold_groups = set(groups[hold_idx])

            if cal_groups & hold_groups:
                raise RuntimeError(
                    "Contract overlap within validation folds."
                )

            weights, thresholds = fit_strategy(
                strategy,
                y_true[cal_idx],
                score_stack[:, cal_idx, :],
                model_names,
                combinations,
            )

            hold_scores = blend_scores(
                score_stack[:, hold_idx, :],
                weights,
            )

            hold_predictions = (
                hold_scores >= thresholds
            ).astype(np.int8)

            oof_scores[hold_idx] = hold_scores
            oof_predictions[hold_idx] = hold_predictions

            seen[hold_idx] += 1

            strategy_folds.append({
                "fold": fold,
                "calibration_samples": len(cal_idx),
                "held_out_samples": len(hold_idx),
                "held_out_contracts": len(hold_groups),
                "weights": dict(zip(model_names, weights)),
                "thresholds": dict(zip(LABELS, thresholds)),
                "f1_macro": macro_f1_fast(
                    y_true[hold_idx],
                    hold_predictions,
                ),
            })

        if not np.all(seen == 1):
            raise RuntimeError(
                "Incomplete validation fold coverage."
            )

        metrics = calculate_metrics(
            y_true,
            oof_predictions,
            oof_scores,
        )

        metrics["fold_f1_std"] = float(
            np.std([
                row["f1_macro"]
                for row in strategy_folds
            ])
        )

        results[strategy] = metrics
        all_predictions[strategy] = oof_predictions
        fold_details[strategy] = strategy_folds

        log.info(
            "%s Macro F1: %.4f | Micro F1: %.4f",
            strategy,
            metrics["f1_macro"],
            metrics["f1_micro"],
        )

    ranked = sorted(
        results,
        key=lambda name: (
            results[name]["f1_macro"],
            results[name]["f1_micro"],
        ),
        reverse=True,
    )

    selected = ranked[0]

    weights, thresholds = fit_strategy(
        selected,
        y_true,
        score_stack,
        model_names,
        combinations,
    )

    final_scores = blend_scores(
        score_stack,
        weights,
    )

    final_predictions = (
        final_scores >= thresholds
    ).astype(np.int8)

    configuration = {
        "strategy": selected,
        "weights": dict(zip(model_names, weights)),
        "thresholds": dict(zip(LABELS, thresholds)),
        "weight_combinations": len(combinations),
        "calibration_metrics": calculate_metrics(
            y_true,
            final_predictions,
            final_scores,
        ),
    }

    return {
        "ranked": ranked,
        "results": results,
        "selected": selected,
        "configuration": configuration,
        "fold_details": fold_details,
        "predictions": all_predictions,
    }


def create_error_report(val_df, y_true, predictions):
    errors = []

    for row in range(len(val_df)):
        for column, label in enumerate(LABELS):
            actual = int(y_true[row, column])
            predicted = int(predictions[row, column])

            if actual == predicted:
                continue

            errors.append({
                "row_index": row,
                "contract_id": str(
                    val_df.iloc[row]["contract_id"]
                ),
                "category": label,
                "error_type": (
                    "false_positive"
                    if predicted == 1
                    else "false_negative"
                ),
                "actual": actual,
                "predicted": predicted,
            })

    return pd.DataFrame(
        errors,
        columns=[
            "row_index",
            "contract_id",
            "category",
            "error_type",
            "actual",
            "predicted",
        ],
    )


def generate_report(
    results,
    category_rows,
    expanded_rows,
    out_dir,
):
    selected = results["selected"]
    scores = results["results"]
    configuration = results["configuration"]

    lines = [
        "# Expanded LoRA Optimization",
        "",
        "## Experiment overview",
        "",
        "| Setting | Value |",
        "|---|---:|",
        "| Total dataset | 12,000 |",
        "| Training samples | 9,241 |",
        "| Validation samples | 1,418 |",
        "| Reserved test samples | 1,341 |",
        f"| Risk categories | {NUM_LABELS} |",
        f"| Contract-grouped folds | {N_FOLDS} |",
        f"| Strategies evaluated | {len(scores)} |",
        f"| Threshold candidates | {len(THRESHOLDS)} |",
        (
            "| Ensemble weight combinations | "
            f"{configuration['weight_combinations']} |"
        ),
        "",
        "## Ranked grouped validation results",
        "",
        "| Rank | Model | Macro F1 | Micro F1 | Precision | Recall | FP | FN |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    for rank, name in enumerate(
        results["ranked"],
        start=1,
    ):
        row = scores[name]

        lines.append(
            f"| {rank} | {name} | "
            f"{row['f1_macro']:.2%} | "
            f"{row['f1_micro']:.2%} | "
            f"{row['precision_macro']:.2%} | "
            f"{row['recall_macro']:.2%} | "
            f"{row['false_positives']} | "
            f"{row['false_negatives']} |"
        )

    lines.extend([
        "",
        "## Expanded LoRA threshold optimization",
        "",
        "| Metric | Default | Tuned | Change (pp) |",
        "|---|---:|---:|---:|",
    ])

    default = scores["expanded_lora_default"]
    tuned = scores["expanded_lora_tuned"]

    for key, label in [
        ("f1_macro", "Macro F1"),
        ("f1_micro", "Micro F1"),
        ("f1_weighted", "Weighted F1"),
        ("precision_macro", "Precision"),
        ("recall_macro", "Recall"),
        ("subset_accuracy", "Subset accuracy"),
    ]:
        difference = (tuned[key] - default[key]) * 100

        lines.append(
            f"| {label} | {default[key]:.2%} | "
            f"{tuned[key]:.2%} | {difference:+.2f} |"
        )

    lines.extend([
        "",
        "## Selected strategy",
        "",
        f"**{selected}**",
        "",
        "| Metric | Grouped validation | Full calibration |",
        "|---|---:|---:|",
    ])

    selected_metrics = scores[selected]
    calibration = configuration["calibration_metrics"]

    for key, title in [
        ("f1_macro", "Macro F1"),
        ("f1_micro", "Micro F1"),
        ("f1_weighted", "Weighted F1"),
        ("precision_macro", "Precision"),
        ("recall_macro", "Recall"),
        ("map_macro", "Mean average precision"),
        ("subset_accuracy", "Subset accuracy"),
    ]:
        lines.append(
            f"| {title} | {selected_metrics[key]:.2%} | "
            f"{calibration[key]:.2%} |"
        )

    lines.extend([
        "",
        "## Selected model weights",
        "",
        "| Model | Weight |",
        "|---|---:|",
    ])

    for name, weight in configuration["weights"].items():
        lines.append(f"| {name} | {weight:.2%} |")

    lines.extend([
        "",
        "## Selected thresholds",
        "",
        "| Risk category | Threshold |",
        "|---|---:|",
    ])

    for name, threshold in configuration["thresholds"].items():
        lines.append(f"| {name} | {threshold:.3f} |")

    for title, rows in [
        ("Selected model by category", category_rows),
        ("Expanded LoRA by category after tuning", expanded_rows),
    ]:
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Category | Precision | Recall | F1 | Support | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])

        for row in rows:
            lines.append(
                f"| {row['category']} | "
                f"{row['precision']:.2%} | "
                f"{row['recall']:.2%} | "
                f"{row['f1']:.2%} | "
                f"{row['support']} | "
                f"{row['false_positives']} | "
                f"{row['false_negatives']} |"
            )

    weakest = sorted(
        category_rows,
        key=lambda row: row["f1"],
    )[:3]

    lines.extend([
        "",
        "## Categories requiring improvement",
        "",
    ])

    for row in weakest:
        lines.append(
            f"- {row['category']} — "
            f"{row['f1']:.2%} F1, "
            f"{row['false_negatives']} missed positives"
        )

    previous = 0.7311
    current = selected_metrics["f1_macro"]
    change = (current - previous) * 100

    lines.extend([
        "",
        "## Historical validation comparison",
        "",
        "| Experiment | Macro F1 |",
        "|---|---:|",
        f"| Previous advanced ensemble | {previous:.2%} |",
        f"| Current selected strategy | {current:.2%} |",
        f"| Difference | {change:+.2f} pp |",
        "",
        "Historical comparison is descriptive. Feature settings "
        "and candidate strategies may differ between experiments.",
        "",
        "## Evaluation integrity",
        "",
        "- Training and validation contracts kept separate.",
        "- TF-IDF features fitted on training data only.",
        "- Existing LoRA adapters reused without retraining.",
        "- Thresholds fitted outside each held-out validation fold.",
        "- Ensemble weights fitted outside each held-out validation fold.",
        "- Every validation example received one held-out prediction.",
        "- Test predictions excluded from optimization.",
        "- Prior model selection reused the validation split.",
        "- Full calibration scores may be optimistic.",
        "- Independent evaluation remains necessary for final claims.",
    ])

    report = "\n".join(lines)

    (out_dir / "optimization_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print(report)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")

    if summary_path:
        with open(
            summary_path,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(report + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Optimize expanded contract risk models."
    )

    parser.add_argument(
        "--data-dir",
        default="data/expanded",
    )

    parser.add_argument(
        "--expanded-adapter",
        default="models/expanded-lora",
    )

    parser.add_argument(
        "--original-adapter",
        default=None,
    )

    parser.add_argument(
        "--out-dir",
        default="results/expanded-optimization",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    np.random.seed(SEED)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading expanded dataset.")

    splits = load_splits(args.data_dir)

    verify_dataset(splits)

    train_df = splits["train"].reset_index(drop=True)
    val_df = splits["validation"].reset_index(drop=True)

    y_true = np.asarray(
        labels_matrix(val_df),
        dtype=np.int8,
    )

    groups = val_df["contract_id"].astype(str).to_numpy()

    if len(np.unique(groups)) < N_FOLDS:
        raise ValueError(
            "Insufficient contracts for grouped validation."
        )

    predictions = train_linear_models(
        train_df,
        val_df,
    )

    predictions["expanded_lora"] = load_lora_predictions(
        args.expanded_adapter,
        val_df,
        args.batch_size,
    )

    if args.original_adapter:
        predictions["original_lora"] = load_lora_predictions(
            args.original_adapter,
            val_df,
            args.batch_size,
        )
    else:
        log.warning(
            "Original adapter was not supplied. "
            "Continuing with the available models."
        )

    expanded_default = (
        predictions["expanded_lora"] >= 0.5
    ).astype(np.int8)

    expanded_f1 = macro_f1_fast(
        y_true,
        expanded_default,
    )

    log.info(
        "Reloaded expanded adapter Macro F1: %.4f",
        expanded_f1,
    )

    if abs(expanded_f1 - 0.6184) > 0.005:
        raise RuntimeError(
            "Reloaded adapter performance differs from training. "
            "Check tokenizer settings, sequence length, "
            "label order and adapter files before optimization."
        )

    np.savez_compressed(
        out_dir / "validation_scores.npz",
        **predictions,
        labels=y_true,
        contract_ids=groups.astype(str),
    )

    results = grouped_validation(
        y_true,
        groups,
        predictions,
    )

    selected = results["selected"]

    selected_predictions = results["predictions"][selected]

    expanded_predictions = results["predictions"][
        "expanded_lora_tuned"
    ]

    category_rows = category_metrics(
        y_true,
        selected_predictions,
    )

    expanded_rows = category_metrics(
        y_true,
        expanded_predictions,
    )

    save_json(
        results["results"],
        out_dir / "validation_metrics.json",
    )

    save_json(
        results["configuration"],
        out_dir / "selected_configuration.json",
    )

    save_json(
        results["fold_details"],
        out_dir / "validation_folds.json",
    )

    save_json(
        category_rows,
        out_dir / "category_metrics.json",
    )

    save_json(
        expanded_rows,
        out_dir / "expanded_lora_metrics.json",
    )

    save_json(
        {
            "seed": SEED,
            "folds": N_FOLDS,
            "models": list(predictions),
            "labels": list(LABELS),
            "training_samples": len(train_df),
            "validation_samples": len(val_df),
            "threshold_candidates": THRESHOLDS,
            "selected_strategy": selected,
            "test_predictions_generated": False,
        },
        out_dir / "experiment_metadata.json",
    )

    pd.DataFrame(
        category_rows
    ).to_csv(
        out_dir / "category_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        expanded_rows
    ).to_csv(
        out_dir / "expanded_lora_metrics.csv",
        index=False,
    )

    comparison = pd.DataFrame.from_dict(
        results["results"],
        orient="index",
    )

    comparison.index.name = "strategy"

    comparison.sort_values(
        "f1_macro",
        ascending=False,
    ).to_csv(
        out_dir / "model_comparison.csv"
    )

    create_error_report(
        val_df,
        y_true,
        selected_predictions,
    ).to_csv(
        out_dir / "classification_errors.csv",
        index=False,
    )

    create_error_report(
        val_df,
        y_true,
        expanded_predictions,
    ).to_csv(
        out_dir / "expanded_lora_errors.csv",
        index=False,
    )

    np.savez_compressed(
        out_dir / "grouped_validation_predictions.npz",
        **results["predictions"],
    )

    generate_report(
        results,
        category_rows,
        expanded_rows,
        out_dir,
    )

    log.info("Optimization completed.")
    log.info("Selected strategy: %s", selected)
    log.info("Results saved to %s", out_dir)


if __name__ == "__main__":
    main()
