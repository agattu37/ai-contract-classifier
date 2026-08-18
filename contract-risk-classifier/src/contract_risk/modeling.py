"""Build the base model, attach LoRA, and construct TrainingArguments safely.

Two things in here exist purely to stop this project from rotting.

1. `resolve_target_modules` finds the attention projections by inspecting the
   model instead of hard-coding ["q_lin", "v_lin"]. Those names are DistilBERT's.
   BERT and LegalBERT call them query/value; RoBERTa too; ModernBERT fuses them
   into Wqkv. Hard-coding means "swap the base model" silently trains nothing.

2. `build_training_arguments` filters keyword arguments against the installed
   TrainingArguments dataclass. Transformers v5 deleted a pile of arguments that
   every tutorial still passes (`evaluation_strategy`, `warmup_ratio`,
   `overwrite_output_dir`...). Filtering means this repo runs on 4.4x and on 5.x
   instead of crashing on whichever one the reader has.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

from .labels import ID2LABEL, LABEL2ID, NUM_LABELS

log = logging.getLogger(__name__)

# Attention projection names by family. The auto-detector tries these in order and
# falls back to a suffix scan, so an unlisted architecture still works.
KNOWN_ATTENTION_MODULES: tuple[tuple[str, ...], ...] = (
    ("q_lin", "v_lin"),  # DistilBERT
    ("query", "value"),  # BERT / LegalBERT / ELECTRA
    ("q_proj", "v_proj"),  # Llama-style, DeBERTa-v3 in newer versions
    ("Wqkv",),  # ModernBERT (fused qkv)
)

# Classifier heads are randomly initialised, so LoRA alone would leave them
# frozen and the model could never learn to use its own output layer.
KNOWN_HEAD_MODULES: tuple[str, ...] = (
    "classifier",
    "pre_classifier",
    "score",
    "head",
    "classifier.dense",
)


@dataclass
class ModelConfig:
    """Everything about the model, in one serialisable object."""

    base_model: str = "distilbert-base-uncased"
    max_length: int = 384
    # LoRA. r=16 rather than the usual 8 because legal phrasing carries more
    # distinct patterns than sentiment, and at DistilBERT's size the extra rank
    # costs almost nothing.
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: tuple[str, ...] | None = None  # None = auto-detect
    num_labels: int = NUM_LABELS

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_target_modules(model, override: Iterable[str] | None = None) -> list[str]:
    """Return the module *suffixes* LoRA should wrap.

    PEFT matches `target_modules` by suffix, so returning short names like
    "q_lin" applies the adapter to every layer's query projection.
    """
    if override:
        return list(override)

    names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    for group in KNOWN_ATTENTION_MODULES:
        if all(candidate in names for candidate in group):
            log.info("LoRA target modules (matched known family): %s", list(group))
            return list(group)

    # Fallback: anything that looks like a query or value projection.
    guessed = sorted(
        n for n in names if any(k in n.lower() for k in ("query", "value", "q_", "v_"))
    )
    if not guessed:
        raise ValueError(
            "Could not find attention projections automatically. Pass "
            "ModelConfig(target_modules=(...)) explicitly. Available leaf module "
            f"names include: {sorted(names)[:40]}"
        )
    log.warning("Falling back to guessed LoRA targets: %s", guessed)
    return guessed


def resolve_modules_to_save(model) -> list[str]:
    """Find the classification head so it trains alongside the adapter."""
    names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    found = [h for h in KNOWN_HEAD_MODULES if h in names]
    if not found:
        log.warning(
            "No classification head found among %s; PEFT's task_type default will "
            "be relied on instead.",
            KNOWN_HEAD_MODULES,
        )
    return found


def load_tokenizer(cfg: ModelConfig):
    """Separate function so tests can substitute a locally built tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.base_model)


def load_base_model(cfg: ModelConfig):
    """Load the encoder with a fresh multi-label classification head.

    `problem_type="multi_label_classification"` is the important line: it swaps
    softmax + cross-entropy for per-label sigmoid + binary cross-entropy. Without
    it the model is forced to pick exactly one risk category per clause, which is
    wrong - a single paragraph is routinely both an IP assignment and an
    exclusivity restriction.
    """
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model,
        num_labels=cfg.num_labels,
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


def attach_lora(model, cfg: ModelConfig):
    """Wrap the model in a LoRA adapter and report the parameter saving."""
    from peft import LoraConfig, TaskType, get_peft_model

    targets = resolve_target_modules(model, cfg.target_modules)
    heads = resolve_modules_to_save(model)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=targets,
        modules_to_save=heads or None,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    trainable, total = count_parameters(peft_model)
    log.info(
        "LoRA attached: %s trainable of %s total (%.2f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100 * trainable / total,
    )
    return peft_model


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def build_model(cfg: ModelConfig):
    """tokenizer + LoRA-wrapped model, ready for the Trainer."""
    tokenizer = load_tokenizer(cfg)
    base = load_base_model(cfg)
    return tokenizer, attach_lora(base, cfg)


# ---------------------------------------------------------------------------
# Version-tolerant TrainingArguments
# ---------------------------------------------------------------------------

# Old name -> new name, applied only when the new name exists in the installed
# version. Keeps one call site working across the v4 -> v5 rename wave.
ARG_ALIASES: dict[str, str] = {
    "evaluation_strategy": "eval_strategy",
    "warmup_ratio": "warmup_steps",
    "no_cuda": "use_cpu",
    "per_gpu_train_batch_size": "per_device_train_batch_size",
    "per_gpu_eval_batch_size": "per_device_eval_batch_size",
}


def supported_training_arg_names() -> set[str]:
    from transformers import TrainingArguments

    return {f.name for f in dataclasses.fields(TrainingArguments)}


def build_training_arguments(**kwargs: Any):
    """Construct TrainingArguments, dropping anything this version removed.

    Returns the object and logs exactly what was renamed or dropped, so a version
    mismatch produces a readable warning instead of a TypeError three months from
    now.
    """
    from transformers import TrainingArguments

    supported = supported_training_arg_names()
    resolved: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    dropped: list[str] = []

    for key, value in kwargs.items():
        if key in supported:
            resolved[key] = value
            continue
        alias = ARG_ALIASES.get(key)
        if alias and alias in supported and alias not in kwargs:
            resolved[alias] = value
            renamed[key] = alias
            continue
        dropped.append(key)

    if renamed:
        log.info("TrainingArguments renamed for this version: %s", renamed)
    if dropped:
        log.warning(
            "TrainingArguments not supported by transformers %s and dropped: %s",
            _transformers_version(),
            dropped,
        )
    return TrainingArguments(**resolved)


def trainer_kwargs_for_processor(tokenizer) -> dict[str, Any]:
    """Pass the tokenizer under whichever name the installed Trainer accepts.

    v5 removed `tokenizer=` in favour of `processing_class=`.
    """
    from transformers import Trainer

    params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}


def _transformers_version() -> str:
    try:
        import transformers

        return transformers.__version__
    except Exception:  # pragma: no cover
        return "unknown"


def environment_report() -> dict[str, str]:
    """Version stamp saved next to every trained adapter.

    A model artifact whose library versions are unknown is not reproducible, and
    "which transformers version was that?" is a question you will be asked.
    """
    report: dict[str, str] = {}
    for name in ("torch", "transformers", "peft", "datasets", "accelerate", "sklearn"):
        try:
            module = __import__("sklearn" if name == "sklearn" else name)
            report[name] = getattr(module, "__version__", "unknown")
        except Exception:
            report[name] = "not installed"
    try:
        import torch

        report["cuda_available"] = str(torch.cuda.is_available())
        report["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        )
    except Exception:
        pass
    return report


__all__ = [
    "ARG_ALIASES",
    "ModelConfig",
    "attach_lora",
    "build_model",
    "build_training_arguments",
    "count_parameters",
    "environment_report",
    "load_base_model",
    "load_tokenizer",
    "resolve_modules_to_save",
    "resolve_target_modules",
    "supported_training_arg_names",
    "trainer_kwargs_for_processor",
]
