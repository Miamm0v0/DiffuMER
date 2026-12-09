"""Train the warm-up and relation objectives using the same optimizer loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .canvas import CanvasBuilder
from .checkpoint import load_checkpoint, load_warmup, save_checkpoint, save_warmup
from .data import read_manifest
from .losses import denoising_losses
from .masking import MaskingConfig, corrupt
from .model import MoodHeistModel


@dataclass(frozen=True)
class TrainingOptions:
    batch_size: int = 1
    gradient_accumulation: int = 4
    max_steps: int | None = None
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    seed: int = 42
    precision: str = "bf16"
    checkpoint_every: int = 100
    validate_every: int = 100
    validation_limit: int | None = 128
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        counts = (self.batch_size, self.gradient_accumulation, self.checkpoint_every, self.validate_every)
        if any(count < 1 for count in counts):
            raise ValueError("Batch sizes and training intervals must be positive.")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be positive when configured.")
        if self.validation_limit is not None and self.validation_limit < 1:
            raise ValueError("validation_limit must be positive or null.")
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError("precision must be bf16 or fp32.")
        for value in (self.learning_rate, self.max_grad_norm):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate and max_grad_norm must be positive and finite.")


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    weight: float
    structured: bool
    training: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    manifest_hashes: dict[str, str]


@dataclass(frozen=True)
class Batch:
    source: int
    indices: tuple[int, ...]


def read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            config = json.load(handle)
        else:
            import yaml

            config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a configuration mapping.")
    return config


def _path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sources(config: list[dict[str, Any]], base: Path) -> list[Source]:
    sources = []
    names = set()
    training_groups = set()
    validation_groups = set()
    for item in config:
        dataset = item["dataset"]
        name = item.get("name", dataset)
        if name in names:
            raise ValueError(f"Duplicate source name {name!r}.")
        names.add(name)
        weight = float(item.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{name}: weight must be positive and finite.")
        train_path = _path(item["train_manifest"], base)
        validation_path = _path(item["validation_manifest"], base)
        training = read_manifest(train_path, split="train")
        validation = read_manifest(validation_path, split="validation")
        for records, groups in ((training, training_groups), (validation, validation_groups)):
            if not records or any(sample["dataset"] != dataset for sample in records):
                raise ValueError(f"{name}: expected nonempty manifests for {dataset!r}.")
            groups.update((dataset, sample["group_id"]) for sample in records)
        sources.append(
            Source(
                name,
                dataset,
                weight,
                bool(item.get("structured", False)),
                training,
                validation,
                {"train": _sha256(train_path), "validation": _sha256(validation_path)},
            )
        )
    if not sources:
        raise ValueError("Configure at least one external training source.")
    overlap = training_groups & validation_groups
    if overlap:
        example = sorted(overlap)[0]
        raise ValueError(f"Found {len(overlap)} overlapping train and validation groups, e.g. {example}.")
    return sources


def _schedule(sources: list[Source], opts: TrainingOptions, phase: str) -> list[Batch]:
    rng = random.Random(opts.seed)
    if phase == "warmup":
        batches = []
        for index, source in enumerate(sources):
            order = list(range(len(source.training)))
            rng.shuffle(order)
            batches.extend(
                Batch(index, tuple(order[start:start + opts.batch_size]))
                for start in range(0, len(order), opts.batch_size)
            )
        rng.shuffle(batches)
        return batches if opts.max_steps is None else batches[:opts.max_steps * opts.gradient_accumulation]

    if opts.max_steps is None:
        raise ValueError("Relation training requires max_steps.")
    source_ids = rng.choices(
        range(len(sources)),
        weights=[source.weight for source in sources],
        k=opts.max_steps * opts.gradient_accumulation,
    )
    return [
        Batch(
            index,
            tuple(rng.randrange(len(sources[index].training)) for _ in range(opts.batch_size)),
        )
        for index in source_ids
    ]


def _forward(
    model: MoodHeistModel,
    builder: CanvasBuilder,
    samples: list[dict[str, Any]],
    mask_config: MaskingConfig,
    structured: bool,
    generator: torch.Generator,
    precision: str,
) -> tuple[torch.Tensor, tuple[str, ...]]:
    canvas = builder.training(samples, model.device)
    damage = corrupt(
        canvas, model.mask_token_id, mask_config, structured=structured, generator=generator
    )
    with torch.autocast(
        device_type=model.device.type,
        dtype=torch.bfloat16,
        enabled=precision == "bf16",
    ):
        conditions = model.encode_conditions(samples)
        logits = model(damage.input_ids, canvas.attention_mask, conditions)
        return denoising_losses(logits, canvas, damage), damage.strategies


@torch.no_grad()
def _validate(
    model: MoodHeistModel,
    builder: CanvasBuilder,
    sources: list[Source],
    opts: TrainingOptions,
) -> dict[str, float]:
    rng = random.Random(opts.seed + 1)
    generator = torch.Generator().manual_seed(opts.seed + 1)
    model.eval()
    results = {}
    for source in sources:
        samples = source.validation
        if opts.validation_limit is not None and len(samples) > opts.validation_limit:
            samples = rng.sample(samples, opts.validation_limit)
        total = 0.0
        for start in range(0, len(samples), opts.batch_size):
            losses, _ = _forward(
                model,
                builder,
                samples[start:start + opts.batch_size],
                MaskingConfig(),
                False,
                generator,
                opts.precision,
            )
            total += float(losses.sum())
        results[source.name] = total / len(samples)
    model.train()
    return results


def _rng_state(generator: torch.Generator) -> dict[str, Any]:
    return {
        "mask": generator.get_state(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(generator: torch.Generator, state: dict[str, Any]) -> None:
    generator.set_state(state["mask"].cpu())
    torch.random.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact resume requires the same number of visible CUDA devices.")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def run_training(
    config_path: Path,
    workspace_root: Path,
    *,
    phase: str,
    init_from_warmup: Path | None,
    resume: Path | None,
    output_override: Path | None,
) -> None:
    config = read_config(config_path)
    if config.get("phase") != phase:
        raise ValueError(f"Expected phase {phase!r} in {config_path}.")
    opts = TrainingOptions(**config["training"])
    mask = MaskingConfig(**config.get("masking", {}))
    sources = _sources(config["sources"], config_path.parent)
    batches = _schedule(sources, opts, phase)
    steps = math.ceil(len(batches) / opts.gradient_accumulation)
    output = output_override or _path(config["output_dir"], config_path.parent)
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(f"{output} is nonempty. Choose --output-dir or --resume.")

    torch.manual_seed(opts.seed)
    generator = torch.Generator().manual_seed(opts.seed + 2)
    model = MoodHeistModel.from_config(config["model"], workspace_root)
    if opts.precision == "bf16" and (
        model.device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("bf16 training requires a bf16-capable CUDA device. Use fp32 for other devices.")
    if init_from_warmup is not None:
        load_warmup(model, init_from_warmup)
    builder = CanvasBuilder(model.tokenizer, model.mask_token_id, **config.get("canvas", {}))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters are configured.")
    optimizer = torch.optim.AdamW(trainable, lr=opts.learning_rate, weight_decay=opts.weight_decay)
    signature = {
        "config": {key: value for key, value in config.items() if key != "output_dir"},
        "manifests": {source.name: source.manifest_hashes for source in sources},
    }
    start = 0
    initialization = (
        {"kind": "warmup", "path": str(init_from_warmup.expanduser().resolve())}
        if init_from_warmup is not None
        else {"kind": "pretrained", "path": config["model"]["model_name_or_path"]}
    )
    source_counts: Counter[str] = Counter()
    mask_counts: Counter[str] = Counter()
    if resume is not None:
        state = load_checkpoint(model, resume)
        if state["signature"] != signature:
            raise ValueError("Resume configuration or manifests differ from the saved run.")
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(generator, state["rng"])
        start = state["step"]
        initialization = state["initialization"]
        source_counts.update(state["source_counts"])
        mask_counts.update(state["mask_counts"])
    if not 0 <= start <= steps:
        raise ValueError(f"Checkpoint step {start} is outside this run's {steps} updates.")

    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(
        json.dumps({"config": config, "initialization": initialization}, indent=2) + "\n",
        encoding="utf-8",
    )
    model.train()
    for step in range(start + 1, steps + 1):
        offset = (step - 1) * opts.gradient_accumulation
        update = batches[offset:offset + opts.gradient_accumulation]
        size = sum(len(batch.indices) for batch in update)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for batch in update:
            source = sources[batch.source]
            samples = [source.training[index] for index in batch.indices]
            losses, strategies = _forward(
                model, builder, samples, mask, source.structured, generator, opts.precision
            )
            loss = losses.sum() / size
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss at step {step}, source {source.name}.")
            loss.backward()
            step_loss += float(loss.detach())
            source_counts[source.name] += len(samples)
            mask_counts.update(strategies)
        torch.nn.utils.clip_grad_norm_(trainable, opts.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps({"step": step, "loss": step_loss}), flush=True)
        if step % opts.validate_every == 0 or step == steps:
            report = {
                "step": step,
                "validation_token_loss": _validate(model, builder, sources, opts),
                "source_examples": dict(source_counts),
                "mask_examples": dict(mask_counts),
            }
            report_path = output / f"validation-{step:06d}.json"
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if step % opts.checkpoint_every == 0 or step == steps:
            state = {
                "signature": signature,
                "step": step,
                "optimizer": optimizer.state_dict(),
                "rng": _rng_state(generator),
                "initialization": initialization,
                "source_counts": dict(source_counts),
                "mask_counts": dict(mask_counts),
            }
            name = "checkpoint-final.pt" if step == steps else f"checkpoint-{step:06d}.pt"
            save_checkpoint(model, output / name, state)
    if phase == "warmup":
        save_warmup(model, output / "warmup.pt")


def main(phase: str) -> None:
    parser = argparse.ArgumentParser(description=f"Train the Mood Heist {phase} stage.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    startup = parser.add_mutually_exclusive_group(required=phase == "relations")
    startup.add_argument("--resume", type=Path)
    if phase == "relations":
        startup.add_argument("--init-from-warmup", type=Path)
    args = parser.parse_args()
    workspace_root = Path(__file__).resolve().parents[3]
    run_training(
        args.config.expanduser().resolve(),
        workspace_root,
        phase=phase,
        init_from_warmup=getattr(args, "init_from_warmup", None),
        resume=args.resume,
        output_override=args.output_dir.expanduser().resolve() if args.output_dir else None,
    )
