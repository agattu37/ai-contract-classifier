"""Model configuration and LoRA setup for contract risk classification."""

from __future__ import annotations

import dataclasses
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Iterable

from .labels import ID2LABEL, LABEL2ID, NUM_LABELS

log = logging.getLogger(__name__)


# Attention projection names used by different transformer architectures.
KNOWN_ATTENTION_MODULES: tuple[tuple[str, ...], ...] = (
    ("q_lin", "v_lin"),
    ("query", "value"),
    ("q_proj", "v_proj"),
    ("Wqkv",),
)

KNOWN_HEAD_MODULES: tuple[str, ...] = (
    "classifier",
    "pre_classifier",
    "score",
    "head",
)


@dataclass
class ModelConfig:
    base_model: str = "distilbert-base-uncased"
    max_length: int = 384

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: tuple[str, ...] | None = None
    num_labels: int = NUM_LABELS

    def __post_init__(self):
        if not self.base_model.strip():
            raise ValueError("Base model cannot be empty.")

        if self.max_length <= 0:
            raise ValueError("Maximum sequence length must be positive.")

        if self.lora_r <= 0:
            raise ValueError("LoRA rank must be positive.")

        if self.lora_alpha <= 0:
            raise ValueError("LoRA alpha must be positive.")

        if not 0 <= self.lora_dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1).")

        if self.num_labels <= 0:
            raise ValueError("Number of labels must be positive.")

        if isinstance(self.target_modules, list):
            self.target_modules = tuple(self.target_modules)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_target_modules(
    model,
    override: Iterable[str] | None = None,
) -> list[str]:
    # Find attention layers available in the selected model.
    module_names = {
        name for name, _ in model.named_modules() if name
    }

    names = {
        name.rsplit(".", 1)[-1]
        for name in module_names
    }

    if override is not None:
        targets = (
            [override]
            if isinstance(override, str)
            else list(override)
        )

        if not targets:
            raise ValueError("At least one LoRA target is required.")

        missing = [
            target
            for target in targets
            if not any(
                name == target or name.endswith("." + target)
                for name in module_names
            )
        ]

        if missing:
            raise ValueError(
                f"LoRA target modules not found: {missing}"
            )

        log.info("Using configured LoRA targets: %s", targets)
        return targets

    for group in KNOWN_ATTENTION_MODULES:
        if all(candidate in names for candidate in group):
            targets = list(group)
            log.info("Detected LoRA targets: %s", targets)
            return targets

    # Fall back to query and value projection names.
    guessed = sorted(
        name
        for name in names
        if any(
            key in name.lower()
            for key in ("query", "value", "q_", "v_")
        )
    )

    if not guessed:
        raise ValueError(
            "Could not identify attention projections. "
            "Specify target_modules in ModelConfig."
        )

    log.warning("Using inferred LoRA targets: %s", guessed)

    return guessed


def resolve_modules_to_save(model) -> list[str]:
    # Keep classification layers trainable alongside the adapters.
    names = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
    }

    heads = [
        name for name in KNOWN_HEAD_MODULES
        if name in names
    ]

    if not heads:
        log.warning(
            "No known classifier head found. Using PEFT defaults."
        )

    return heads


def load_tokenizer(cfg: ModelConfig):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.base_model)


def load_base_model(cfg: ModelConfig):
    from transformers import AutoModelForSequenceClassification

    if cfg.num_labels != NUM_LABELS:
        raise ValueError(
            f"Expected {NUM_LABELS} contract risk labels, "
            f"received {cfg.num_labels}."
        )

    # A contract clause can contain multiple risk categories.
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model,
        num_labels=cfg.num_labels,
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    max_positions = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    if max_positions is not None and cfg.max_length > max_positions:
        raise ValueError(
            f"Sequence length {cfg.max_length} exceeds "
            f"the model limit of {max_positions}."
        )

    return model


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    return trainable, total


def parameter_summary(model) -> dict[str, Any]:
    # Separate adapter parameters from the classification head.
    trainable, total = count_parameters(model)

    if total == 0:
        raise ValueError("Model contains no parameters.")

    adapter_params = sum(
        param.numel()
        for name, param in model.named_parameters()
        if param.requires_grad and "lora_" in name.lower()
    )

    other_trainable = trainable - adapter_params

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "lora_parameters": adapter_params,
        "other_trainable_parameters": other_trainable,
        "trainable_pct": round(100 * trainable / total, 4),
        "frozen_pct": round(100 * (total - trainable) / total, 4),
    }


def attach_lora(model, cfg: ModelConfig):
    from peft import LoraConfig, TaskType, get_peft_model

    targets = resolve_target_modules(
        model,
        cfg.target_modules,
    )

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

    summary = parameter_summary(peft_model)

    # Verify that the adapter was attached successfully.
    if summary["lora_parameters"] == 0:
        raise RuntimeError(
            "No trainable LoRA parameters were found."
        )

    if summary["frozen_parameters"] == 0:
        raise RuntimeError(
            "The base model has no frozen parameters."
        )

    log.info("Base model: %s", cfg.base_model)
    log.info("LoRA rank: %d", cfg.lora_r)
    log.info("LoRA alpha: %d", cfg.lora_alpha)
    log.info("LoRA dropout: %.2f", cfg.lora_dropout)
    log.info("Target modules: %s", targets)
    log.info("Classification heads: %s", heads)

    log.info(
        "Total parameters: %s",
        f"{summary['total_parameters']:,}",
    )

    log.info(
        "LoRA parameters: %s",
        f"{summary['lora_parameters']:,}",
    )

    log.info(
        "Other trainable parameters: %s",
        f"{summary['other_trainable_parameters']:,}",
    )

    log.info(
        "Trainable parameters: %s (%.4f%%)",
        f"{summary['trainable_parameters']:,}",
        summary["trainable_pct"],
    )

    log.info(
        "Frozen parameters: %.4f%%",
        summary["frozen_pct"],
    )

    return peft_model


def build_model(cfg: ModelConfig):
    # Load the tokenizer and attach LoRA to the base model.
    tokenizer = load_tokenizer(cfg)
    base_model = load_base_model(cfg)
    model = attach_lora(base_model, cfg)

    return tokenizer, model


# Training argument compatibility

ARG_ALIASES: dict[str, str] = {
    "evaluation_strategy": "eval_strategy",
    "eval_strategy": "evaluation_strategy",
    "no_cuda": "use_cpu",
    "use_cpu": "no_cuda",
    "per_gpu_train_batch_size": "per_device_train_batch_size",
    "per_gpu_eval_batch_size": "per_device_eval_batch_size",
}


def supported_training_arg_names() -> set[str]:
    from transformers import TrainingArguments

    return {
        item.name
        for item in dataclasses.fields(TrainingArguments)
        if item.init
    }


def build_training_arguments(**kwargs: Any):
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

        if alias and alias in supported:
            if alias not in kwargs:
                resolved[alias] = value
                renamed[key] = alias

            continue

        # A warmup ratio cannot be converted to an absolute
        # step count without knowing the training duration.
        if key == "warmup_ratio":
            raise ValueError(
                "This Transformers version requires warmup_steps. "
                "Calculate the step count before creating arguments."
            )

        dropped.append(key)

    if renamed:
        log.info("Renamed training arguments: %s", renamed)

    if dropped:
        log.warning(
            "Unsupported arguments in Transformers %s: %s",
            _transformers_version(),
            dropped,
        )

    return TrainingArguments(**resolved)


def trainer_kwargs_for_processor(tokenizer) -> dict[str, Any]:
    from transformers import Trainer

    params = inspect.signature(Trainer.__init__).parameters

    if "processing_class" in params:
        return {"processing_class": tokenizer}

    if "tokenizer" in params:
        return {"tokenizer": tokenizer}

    raise RuntimeError(
        "Unable to determine the Trainer tokenizer argument."
    )


def _transformers_version() -> str:
    try:
        import transformers

        return transformers.__version__

    except ImportError:
        return "unknown"


def environment_report() -> dict[str, str]:
    # Record library versions and training hardware.
    import platform

    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }

    packages = (
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "sklearn",
        "numpy",
        "pandas",
    )

    for name in packages:
        try:
            module = __import__(name)

            report[name] = getattr(
                module,
                "__version__",
                "unknown",
            )

        except ImportError:
            report[name] = "not installed"

    try:
        import torch

        cuda_available = torch.cuda.is_available()

        report["cuda_available"] = str(cuda_available)

        report["gpu"] = (
            torch.cuda.get_device_name(0)
            if cuda_available
            else "cpu"
        )

        report["cuda_version"] = str(torch.version.cuda)

    except ImportError:
        report["cuda_available"] = "unavailable"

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
    "parameter_summary",
    "resolve_modules_to_save",
    "resolve_target_modules",
    "supported_training_arg_names",
    "trainer_kwargs_for_processor",
]
