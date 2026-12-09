"""Command-line entry point for DiffuMER training."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader


VIBE_HARD_ROOT = Path(__file__).resolve().parents[1]
if str(VIBE_HARD_ROOT) not in sys.path:
    sys.path.insert(0, str(VIBE_HARD_ROOT))

LLADA_SOURCE = VIBE_HARD_ROOT.parent / "third_party" / "LLaDA-V" / "train"
if LLADA_SOURCE.is_dir() and str(LLADA_SOURCE) not in sys.path:
    sys.path.insert(0, str(LLADA_SOURCE))

from diffumer.data.collator import DiffuMERDataCollator
from diffumer.data.dataset import DiffuMERDataset
from diffumer.data.masking import MaskingConfig, VerificationDraftMaskingConfig
from diffumer.model.diffumer_model import DiffuMERModel
from diffumer.model.loading import build_model, load_model_for_training_stage
from diffumer.training2.trainer import (
    DiffuMERTrainer,
    TrainerConfig,
    seed_everything,
)


TRAIN_MODES = ("full", "freeze_llada", "audio_adapter", "verifier")


def _load_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    with path.open("r", encoding="utf-8") as handle:
        if suffix == ".json":
            config = json.load(handle)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "YAML config requires PyYAML; install it or use JSON."
                ) from exc
            config = yaml.safe_load(handle)
        else:
            raise ValueError("Config must be a .json, .yaml, or .yml file.")
    if not isinstance(config, dict):
        raise TypeError("The top-level training config must be a mapping.")
    return config


def _reject_unknown(config: dict[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {section}: {unknown}")


def _normalize_verifier_config(value: Any) -> dict[str, Any]:
    """A disabled verifier requires no head implementation or annotations."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise TypeError("model.verifier must be a mapping.")
    config = dict(value)
    _reject_unknown(config, {"enabled", "class_path", "kwargs"}, "model.verifier")
    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise TypeError("model.verifier.enabled must be a boolean.")
    class_path = config.get("class_path")
    kwargs = config.get("kwargs", {})
    if not isinstance(kwargs, Mapping):
        raise TypeError("model.verifier.kwargs must be a mapping.")
    if class_path is not None and not isinstance(class_path, str):
        raise TypeError("model.verifier.class_path must be a dotted class name.")
    if enabled and (not class_path or "." not in class_path):
        raise ValueError(
            "Enabled verifier requires model.verifier.class_path pointing to "
            "an implemented scoring nn.Module."
        )
    return {"enabled": enabled, "class_path": class_path, "kwargs": dict(kwargs)}


def _validate_verifier_supervision(
    dataset: DiffuMERDataset,
    collator: DiffuMERDataCollator,
) -> None:
    """Check the data interface; missing annotations remain valid per sample.

    Later batches are checked by the trainer/loss. Never synthesize semantic
    annotations from token logits or wording equality with the E-R-Y target.
    """
    # Validation must not advance the diffusion-corruption RNG for training.
    with torch.random.fork_rng(devices=[]):
        batch = collator([dataset[0]])
    targets = batch.get("verification_targets")
    masks = batch.get("verification_supervision_mask")
    if not isinstance(targets, Mapping) or not isinstance(masks, Mapping):
        raise ValueError(
            "Enabled verifier requires independent verification_targets and "
            "verification_supervision_mask mappings from the dataset/collator. "
            "Extend that data interface before enabling the head; ordinary "
            "E-R-Y targets are not semantic verifier annotations."
        )
    names = {"quality", "grounding", "adequacy", "relation", "discrepancy"}
    _reject_unknown(dict(targets), names, "verification_targets")
    _reject_unknown(dict(masks), names, "verification_supervision_mask")
    for name in names:
        target = targets.get(name)
        if target is None:
            continue
        mask = masks.get(name)
        if mask is None:
            raise ValueError(f"Verifier {name} annotations require a separate valid mask.")
        target = torch.as_tensor(target)
        mask = torch.as_tensor(mask)
        if target.shape != mask.shape:
            raise ValueError(f"Verifier {name} supervision mask must match targets.")


def _resolve_required_path(value: str, base_dir: Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _build_model(
    raw_config: dict[str, Any],
    *,
    config_dir: Path,
    train_mode: str,
) -> DiffuMERModel:
    if train_mode not in TRAIN_MODES:
        raise ValueError(f"Unsupported train_mode: {train_mode}")
    verifier_config = _normalize_verifier_config(raw_config.get("verifier", {}))
    if train_mode == "verifier" and not verifier_config["enabled"]:
        raise ValueError("train_mode='verifier' requires model.verifier.enabled=true.")
    return build_model(
        raw_config,
        config_dir=config_dir,
        freeze_llada_v=train_mode != "full",
    )


def _build_dataset_and_loader(
    raw_config: dict[str, Any],
    *,
    config_dir: Path,
    model: DiffuMERModel,
    masking_config: MaskingConfig,
    verification_masking_config: VerificationDraftMaskingConfig,
    require_verification: bool,
    enable_repair: bool,
    seed: int,
) -> tuple[DiffuMERDataset, DiffuMERDataCollator, DataLoader[Any]]:
    data_config = dict(raw_config)
    _reject_unknown(
        data_config,
        {
            "manifest_path",
            "data_root",
            "split",
            "num_video_frames",
            "require_audio_features",
            "validate_samples",
            "batch_size",
            "shuffle",
            "num_workers",
            "pin_memory",
            "persistent_workers",
            "drop_last",
        },
        "data",
    )
    if "manifest_path" not in data_config:
        raise ValueError("data.manifest_path is required.")

    batch_size = int(data_config.pop("batch_size", 1))
    shuffle = bool(data_config.pop("shuffle", True))
    num_workers = int(data_config.pop("num_workers", 0))
    pin_memory = bool(data_config.pop("pin_memory", torch.cuda.is_available()))
    persistent_workers = bool(data_config.pop("persistent_workers", False))
    drop_last = bool(data_config.pop("drop_last", False))
    if num_workers == 0:
        persistent_workers = False

    manifest_path = _resolve_required_path(
        str(data_config.pop("manifest_path")),
        config_dir,
    )
    data_root = data_config.pop("data_root", None)
    if data_root is not None:
        data_root = _resolve_required_path(str(data_root), config_dir)

    split = data_config.pop("split", "train")
    if enable_repair and split != "train":
        raise ValueError("Repair training requires data.split='train'.")

    dataset = DiffuMERDataset(
        manifest_path,
        data_root=data_root,
        split=split,
        num_video_frames=data_config.pop("num_video_frames", 8),
        require_audio_features=bool(
            data_config.pop("require_audio_features", True)
        ),
        require_target=True,
        require_verification=require_verification,
        validate_samples=bool(data_config.pop("validate_samples", True)),
    )
    if enable_repair and not any(
        sample.verification is not None and sample.verification.repairs
        for sample in dataset.samples
    ):
        raise ValueError("Repair loss is enabled but the training split has no explicit repairs.")
    collator = DiffuMERDataCollator(
        model.canvas_builder,
        image_processor=model.image_processor,
        masking_config=masking_config,
        verification_masking_config=verification_masking_config,
        enable_repair=enable_repair,
        mode="train",
    )
    if require_verification:
        _validate_verifier_supervision(dataset, collator)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
        generator=generator,
    )
    return dataset, collator, loader


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DiffuMER from a JSON or YAML config.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument(
        "--init-from-checkpoint",
        type=Path,
        help=(
            "Restore generation weights without optimizer/trainer state, then "
            "optionally attach the configured verifier for a new training stage."
        ),
    )
    parser.add_argument(
        "--train-mode",
        choices=TRAIN_MODES,
        help="Override training.train_mode from the config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override training.output_dir from the config.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_path = args.config.expanduser().resolve()
    config = _load_config(config_path)
    _reject_unknown(
        config,
        {"model", "data", "masking", "verification_masking", "training"},
        "top level",
    )
    masking_config = MaskingConfig(**dict(config.get("masking", {})))

    training_values = dict(config.get("training", {}))
    if args.train_mode is not None:
        training_values["train_mode"] = args.train_mode
    requested_mode = training_values.get("train_mode", "audio_adapter")
    if requested_mode not in TRAIN_MODES:
        raise ValueError(f"Unsupported train_mode: {requested_mode}")
    model_values = dict(config.get("model", {}))
    init_checkpoint_value: str | Path | None = args.init_from_checkpoint
    configured_checkpoint = model_values.pop("checkpoint", None)
    if init_checkpoint_value is None:
        init_checkpoint_value = configured_checkpoint
    elif configured_checkpoint is not None:
        # The explicit CLI override wins, but still consume the config key.
        configured_checkpoint = None
    verifier_config = _normalize_verifier_config(model_values.get("verifier", {}))
    if args.output_dir is not None:
        training_values["output_dir"] = str(args.output_dir.expanduser().resolve())
    elif "output_dir" in training_values:
        training_values["output_dir"] = _resolve_required_path(
            str(training_values["output_dir"]),
            config_path.parent,
        )
    trainer_config = TrainerConfig(**training_values)
    enable_repair = trainer_config.lambda_repair > 0
    verifier_weights = (
        trainer_config.lambda_quality,
        trainer_config.lambda_grounding,
        trainer_config.lambda_adequacy,
        trainer_config.lambda_relation,
        trainer_config.lambda_discrepancy,
    )
    seed_everything(trainer_config.seed)

    if args.resume_from_checkpoint is not None and init_checkpoint_value is not None:
        raise ValueError(
            "Use either --resume-from-checkpoint for the same stage or "
            "--init-from-checkpoint/model.checkpoint for a new stage, not both."
        )

    stage_resume = (
        args.resume_from_checkpoint
        if enable_repair or trainer_config.lambda_diffusion == 0
        else None
    )
    initialized_from: Path | None = None
    if init_checkpoint_value is None and stage_resume is None:
        model = _build_model(
            model_values,
            config_dir=config_path.parent,
            train_mode=trainer_config.train_mode,
        )
    else:
        allowed_stage_keys = {"verifier", "loader_kwargs"}
        ignored_build_keys = sorted(set(model_values) - allowed_stage_keys)
        if ignored_build_keys:
            raise ValueError(
                "When a stage checkpoint is loaded, model "
                "construction comes from that checkpoint; remove these override "
                f"keys: {ignored_build_keys}."
            )
        if stage_resume is not None:
            checkpoint = stage_resume.expanduser().resolve()
        else:
            initialized_from = _resolve_required_path(
                str(init_checkpoint_value),
                config_path.parent,
            )
            checkpoint = initialized_from
        model = load_model_for_training_stage(
            checkpoint,
            verifier=(
                verifier_config if stage_resume is None and verifier_config["enabled"]
                else None
            ),
            loader_kwargs=dict(model_values.get("loader_kwargs", {})),
        )

    if trainer_config.train_mode == "verifier" and model.verifier_heads is None:
        raise ValueError(
            "train_mode='verifier' requires a verifier restored from the "
            "checkpoint or enabled in model.verifier."
        )
    if any(verifier_weights) and model.verifier_heads is None:
        raise ValueError("Positive verifier loss weights require verifier heads.")
    verification_masking_config = VerificationDraftMaskingConfig(
        **dict(config.get("verification_masking", {}))
    )
    require_verification = any(verifier_weights)
    dataset, collator, train_loader = _build_dataset_and_loader(
        dict(config.get("data", {})),
        config_dir=config_path.parent,
        model=model,
        masking_config=masking_config,
        verification_masking_config=verification_masking_config,
        require_verification=require_verification,
        enable_repair=enable_repair,
        seed=trainer_config.seed,
    )

    trainer = DiffuMERTrainer(
        model,
        train_loader,
        collator,
        config=trainer_config,
        model_config=model.model_construction_config,
        verifier_config=(
            model.model_construction_config["verifier"]
            if model.verifier_heads is not None else None
        ),
    )
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "samples": len(dataset),
                "batches": len(train_loader),
                "train_mode": trainer_config.train_mode,
                "masking": asdict(masking_config),
                "initialized_from_checkpoint": (
                    str(initialized_from) if initialized_from is not None else None
                ),
                "trainable_parameters": trainable,
                "total_parameters": total,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
