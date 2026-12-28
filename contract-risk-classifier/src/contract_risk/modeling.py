"""Model configuration and LoRA setup for contract risk classification."""

from __future__ import annotations

import dataclasses
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Iterable

from .labels import ID2LABEL, LABEL2ID, NUM_LABELS


log = logging.getLogger(__name__)


KNOWN_ATTENTION_MODULES = (
    ("q_lin", "v_lin"),
    ("query", "value"),
    ("q_proj", "v_proj"),
    ("Wqkv",),
)


FULL_ATTENTION_MODULES = (
    ("q_lin", "k_lin", "v_lin", "out_lin"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    ("q_proj", "k_proj", "v_proj", "out_proj"),
    (
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
    ),
)


KNOWN_HEAD_MODULES = (
    "classifier",
    "pre_classifier",
    "score",
    "head",
)


@dataclass
class ModelConfig:
    base_model: str = "distilbert-base-uncased"
    max_length: int = 384

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    target_modules: tuple[str, ...] | None = None
    num_labels: int = NUM_LABELS

    attention_mode: str = "full"
    use_rslora: bool = False

    def __post_init__(self):
        if not self.base_model.strip():
            raise ValueError("Base model cannot be empty.")

        if self.max_length <= 0:
            raise ValueError(
                "Maximum sequence length must be positive."
            )

        if self.lora_r <= 0:
            raise ValueError("LoRA rank must be positive.")

        if self.lora_alpha <= 0:
            raise ValueError("LoRA alpha must be positive.")

        if not 0 <= self.lora_dropout < 1:
            raise ValueError(
                "LoRA dropout must be in [0, 1)."
            )

        if self.num_labels != NUM_LABELS:
            raise ValueError(
                f"Expected {NUM_LABELS} contract risk labels."
            )

        if self.attention_mode not in ("qv", "full"):
            raise ValueError(
                "Attention mode must be 'qv' or 'full'."
            )

        if isinstance(self.target_modules, str):
            self.target_modules = (self.target_modules,)

        elif isinstance(self.target_modules, list):
            self.target_modules = tuple(self.target_modules)

        if self.target_modules is not None:
            if not self.target_modules:
                raise ValueError(
                    "Target modules cannot be empty."
                )

            if any(
                not isinstance(name, str) or not name.strip()
                for name in self.target_modules
            ):
                raise ValueError(
                    "Invalid target module name."
                )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_target_modules(
    model,
    override: Iterable[str] | None = None,
    attention_mode: str = "qv",
) -> list[str]:
    """Identify attention projections supported by the model."""

    module_names = {
        name
        for name, _ in model.named_modules()
        if name
    }

    def module_exists(target):
        return any(
            name == target or name.endswith("." + target)
            for name in module_names
        )

    if override is not None:
        targets = (
            [override]
            if isinstance(override, str)
            else list(override)
        )

        if not targets:
            raise ValueError(
                "At least one LoRA target is required."
            )

        missing = [
            target
            for target in targets
            if not module_exists(target)
        ]

        if missing:
            raise ValueError(
                f"LoRA target modules not found: {missing}"
            )

        log.info("Configured LoRA targets: %s", targets)

        return targets

    if attention_mode == "full":
        for group in FULL_ATTENTION_MODULES:
            if all(
                module_exists(candidate)
                for candidate in group
            ):
                targets = list(group)

                log.info(
                    "Full attention targets: %s",
                    targets,
                )

                return targets

        raise ValueError(
            "Full attention projections could not be identified. "
            "Use attention_mode='qv' or specify target_modules."
        )

    if attention_mode != "qv":
        raise ValueError(
            f"Unknown attention mode: {attention_mode}"
        )

    for group in KNOWN_ATTENTION_MODULES:
        if all(
            module_exists(candidate)
            for candidate in group
        ):
            targets = list(group)

            log.info(
                "Query and value targets: %s",
                targets,
            )

            return targets

    raise ValueError(
        "Unable to identify attention projections. "
        "Specify target_modules in ModelConfig."
    )


def resolve_modules_to_save(model) -> list[str]:
    """Keep classification layers trainable and save their weights."""

    names = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
        if name
    }

    heads = [
        name
        for name in KNOWN_HEAD_MODULES
        if name in names
    ]

    if not heads:
        log.warning(
            "No recognized classification head found. "
            "Using PEFT defaults."
        )

    return heads


def load_tokenizer(cfg: ModelConfig):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_model,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError(
                "Tokenizer has no padding or EOS token."
            )

    log.info(
        "Tokenizer loaded: %s",
        cfg.base_model,
    )

    return tokenizer


def load_base_model(cfg: ModelConfig):
    from transformers import AutoModelForSequenceClassification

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

    if (
        max_positions is not None
        and cfg.max_length > max_positions
    ):
        raise ValueError(
            f"Sequence length {cfg.max_length} exceeds "
            f"the model limit of {max_positions}."
        )

    log.info(
        "Base architecture: %s",
        model.config.model_type,
    )

    log.info(
        "Maximum sequence length: %d",
        cfg.max_length,
    )

    log.info(
        "Number of risk categories: %d",
        cfg.num_labels,
    )

    return model


def count_parameters(model) -> tuple[int, int]:
    """Return trainable and total parameter counts."""

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    return trainable, total


def parameter_summary(model) -> dict[str, Any]:
    """Separate adapter parameters from other trainable layers."""

    trainable, total = count_parameters(model)

    if total <= 0:
        raise ValueError(
            "Model contains no parameters."
        )

    adapter_params = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "lora_" in name.lower()
    )

    other_trainable = trainable - adapter_params

    adapter_layers = sum(
        1
        for _, module in model.named_modules()
        if hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
    )

    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "frozen_parameters": int(total - trainable),
        "lora_parameters": int(adapter_params),
        "other_trainable_parameters": int(other_trainable),
        "adapter_layers": int(adapter_layers),
        "trainable_pct": round(
            100 * trainable / total,
            4,
        ),
        "frozen_pct": round(
            100 * (total - trainable) / total,
            4,
        ),
        "lora_pct": round(
            100 * adapter_params / total,
            4,
        ),
    }


def validate_lora_model(model):
    """Check that LoRA and classification layers are trainable."""

    summary = parameter_summary(model)

    if summary["lora_parameters"] <= 0:
        raise RuntimeError(
            "No trainable LoRA parameters found."
        )

    if summary["frozen_parameters"] <= 0:
        raise RuntimeError(
            "The base model has no frozen parameters."
        )

    if summary["adapter_layers"] <= 0:
        raise RuntimeError(
            "No LoRA adapter layers detected."
        )

    if summary["other_trainable_parameters"] <= 0:
        raise RuntimeError(
            "No trainable classification parameters found."
        )

    if summary["trainable_parameters"] >= summary["total_parameters"]:
        raise RuntimeError(
            "The entire model is trainable."
        )

    return summary


def attach_lora(model, cfg: ModelConfig):
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
    )

    targets = resolve_target_modules(
        model,
        cfg.target_modules,
        attention_mode=cfg.attention_mode,
    )

    heads = resolve_modules_to_save(model)

    options = {
        "task_type": TaskType.SEQ_CLS,
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": targets,
        "modules_to_save": heads or None,
        "bias": "none",
        "inference_mode": False,
    }

    if cfg.use_rslora:
        supported = inspect.signature(
            LoraConfig.__init__
        ).parameters

        if "use_rslora" not in supported:
            raise RuntimeError(
                "Installed PEFT version does not support rsLoRA."
            )

        options["use_rslora"] = True

    lora_config = LoraConfig(**options)

    peft_model = get_peft_model(
        model,
        lora_config,
    )

    summary = validate_lora_model(peft_model)

    log.info("Base model: %s", cfg.base_model)
    log.info("LoRA rank: %d", cfg.lora_r)
    log.info("LoRA alpha: %d", cfg.lora_alpha)
    log.info("LoRA dropout: %.3f", cfg.lora_dropout)
    log.info("Attention mode: %s", cfg.attention_mode)
    log.info("Rank-stabilized LoRA: %s", cfg.use_rslora)
    log.info("Target modules: %s", targets)
    log.info("Classification heads: %s", heads)

    log.info(
        "Adapter layers: %d",
        summary["adapter_layers"],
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
    """Build the tokenizer and parameter-efficient classifier."""

    tokenizer = load_tokenizer(cfg)

    base_model = load_base_model(cfg)

    if base_model.config.pad_token_id is None:
        base_model.config.pad_token_id = (
            tokenizer.pad_token_id
        )

    model = attach_lora(
        base_model,
        cfg,
    )

    return tokenizer, model


def verify_forward_pass(model, tokenizer, cfg: ModelConfig):
    """Run a small inference check before training."""

    import torch

    examples = [
        (
            "This agreement shall automatically renew "
            "for successive one-year periods."
        ),
        (
            "The aggregate liability of either party "
            "shall not exceed the fees paid."
        ),
    ]

    inputs = tokenizer(
        examples,
        padding=True,
        truncation=True,
        max_length=cfg.max_length,
        return_tensors="pt",
    )

    device = next(model.parameters()).device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    was_training = model.training

    model.eval()

    try:
        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits

        expected = (
            len(examples),
            cfg.num_labels,
        )

        if tuple(logits.shape) != expected:
            raise RuntimeError(
                f"Expected output shape {expected}, "
                f"received {tuple(logits.shape)}."
            )

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                "Model generated invalid logits."
            )

        log.info("Forward pass verification passed.")

        return {
            "forward_pass": "passed",
            "output_shape": list(logits.shape),
            "device": str(device),
        }

    finally:
        model.train(was_training)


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
    """Handle TrainingArguments differences across library versions."""

    from transformers import TrainingArguments

    supported = supported_training_arg_names()

    resolved = {}
    renamed = {}
    dropped = []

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

        if key == "warmup_ratio":
            raise ValueError(
                "Calculate warmup_steps before creating "
                "training arguments."
            )

        dropped.append(key)

    if renamed:
        log.info(
            "Renamed training arguments: %s",
            renamed,
        )

    if dropped:
        log.warning(
            "Unsupported arguments in Transformers %s: %s",
            _transformers_version(),
            dropped,
        )

    return TrainingArguments(**resolved)


def trainer_kwargs_for_processor(tokenizer) -> dict[str, Any]:
    from transformers import Trainer

    params = inspect.signature(
        Trainer.__init__
    ).parameters

    if "processing_class" in params:
        return {
            "processing_class": tokenizer,
        }

    if "tokenizer" in params:
        return {
            "tokenizer": tokenizer,
        }

    raise RuntimeError(
        "Unable to determine Trainer tokenizer argument."
    )


def _transformers_version() -> str:
    try:
        import transformers

        return transformers.__version__

    except ImportError:
        return "unknown"


def environment_report() -> dict[str, str]:
    """Record Python, hardware and package versions."""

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
        "scipy",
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

        report["cpu_threads"] = str(
            torch.get_num_threads()
        )

    except ImportError:
        report["cuda_available"] = "unavailable"

    return report


__all__ = [
    "ARG_ALIASES",
    "FULL_ATTENTION_MODULES",
    "KNOWN_ATTENTION_MODULES",
    "KNOWN_HEAD_MODULES",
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
    "validate_lora_model",
    "verify_forward_pass",
]
