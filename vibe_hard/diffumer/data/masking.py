"""Training-time corruption for DiffuMER's structured diffusion canvas.

This module implements the forward masking process used to construct
training states S_t from clean target canvases S_0.

Inference-time confidence decoding, consistency checking, and selective
re-masking should live in the future diffusion sampler rather than here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from diffumer.model.canvas import CanvasBatch


@dataclass(frozen=True, slots=True)
class MaskingConfig:
    """Choose one training corruption strategy per sample.

    The default schedule follows LLaDA-V training:

        t ~ Uniform(0, 1)
        p_mask(t) = eps + (1 - eps) * t

    The two structured probabilities are opt-in. The remaining probability
    uses the token schedule above, preserving the original default.
    """

    eps: float = 1e-3
    ensure_at_least_one_mask: bool = True
    block_mask_probability: float = 0.0
    full_mask_probability: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.eps < 1.0:
            raise ValueError(f"eps must be in [0, 1), got {self.eps}.")
        if not (
            0.0 <= self.block_mask_probability <= 1.0
            and 0.0 <= self.full_mask_probability <= 1.0
            and self.block_mask_probability + self.full_mask_probability <= 1.0
        ):
            raise ValueError(
                "block_mask_probability and full_mask_probability must each "
                "lie in [0, 1] and sum to at most 1."
            )


@dataclass(slots=True)
class MaskingResult:
    """Noisy canvas together with diffusion metadata used by the loss."""

    canvas: CanvasBatch
    timesteps: torch.Tensor
    mask_probabilities: torch.Tensor
    corruption_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class VerificationDraftMaskingConfig:
    """Optional masking for a separately annotated verifier draft.

    The default keeps the supplied draft intact. A positive probability may
    hide unannotated draft tokens, while ``preserve_visible_mask`` passed to
    :func:`construct_verification_draft` keeps every scored unit visible. This
    operation is independent of the forward diffusion corruption above.
    """

    mask_probability: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.mask_probability <= 1.0:
            raise ValueError(
                "verification mask_probability must lie in [0, 1]."
            )


@dataclass(slots=True)
class VerificationDraftResult:
    canvas: CanvasBatch
    hidden_mask: torch.Tensor


def linear_mask_probability(
    timesteps: torch.Tensor,
    *,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Map continuous diffusion times in [0, 1] to masking probabilities."""
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"eps must be in [0, 1), got {eps}.")
    if torch.any((timesteps < 0) | (timesteps > 1)):
        raise ValueError("timesteps must lie in [0, 1].")
    return eps + (1.0 - eps) * timesteps


def sample_timesteps(
    batch_size: int,
    *,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one continuous diffusion time independently for each sample."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return torch.rand(
        batch_size,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )


def _clone_canvas(canvas: CanvasBatch) -> CanvasBatch:
    return CanvasBatch(
        input_ids=canvas.input_ids.clone(),
        attention_mask=canvas.attention_mask.clone(),
        labels=canvas.labels.clone(),
        output_mask=canvas.output_mask.clone(),
        supervision_mask=canvas.supervision_mask.clone(),
        block_ids=canvas.block_ids.clone(),
    )


def _normalize_timesteps(
    timesteps: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    timesteps = torch.as_tensor(
        timesteps,
        dtype=torch.float32,
        device=device,
    )
    if timesteps.ndim == 0:
        timesteps = timesteps.expand(batch_size)
    if timesteps.ndim != 1 or timesteps.shape[0] != batch_size:
        raise ValueError(
            "timesteps must be scalar or have shape [batch], got "
            f"{tuple(timesteps.shape)} for batch={batch_size}."
        )
    if torch.any((timesteps < 0) | (timesteps > 1)):
        raise ValueError("timesteps must lie in [0, 1].")
    return timesteps


def _ensure_one_mask_per_supervised_sample(
    corruption_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    generator: torch.Generator | None,
) -> None:
    """Ensure every supervised sample contributes at least one masked token."""
    needs_mask = candidate_mask.any(dim=1) & ~corruption_mask.any(dim=1)

    for batch_index in torch.nonzero(
        needs_mask,
        as_tuple=False,
    ).flatten().tolist():
        candidates = torch.nonzero(
            candidate_mask[batch_index],
            as_tuple=False,
        ).flatten()

        choice = torch.randint(
            candidates.numel(),
            (1,),
            device=candidates.device,
            generator=generator,
        )
        corruption_mask[batch_index, candidates[choice]] = True


def corrupt_canvas(
    clean_canvas: CanvasBatch,
    *,
    mask_token_id: int,
    config: MaskingConfig | None = None,
    timesteps: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> MaskingResult:
    """Construct S_t by replacing supervised target tokens with MDM masks.

    Token masking replaces only supervised positions. Block masking chooses
    one supervised block uniformly and masks all its content slots. Full
    masking masks all output slots, as in the generation canvas. The latter
    two include unused slots so the input does not reveal the target length.
    Boundary tokens stay visible. ``corruption_mask`` selects only masked,
    supervised positions for the loss, using probabilities conditional on
    the chosen strategy.

    Args:
        clean_canvas:
            Clean target canvas from ``CanvasBuilder.encode_targets``.
        mask_token_id:
            Token id corresponding to ``<|mdm_mask|>``.
        config:
            Masking schedule configuration.
        timesteps:
            Optional scalar or ``[batch]`` tensor for the token schedule.
            If omitted, times are sampled independently for each sample.
            Structured modes do not use the sampled times.
        generator:
            Optional PyTorch random generator.

    Returns:
        ``MaskingResult`` containing the noisy canvas and diffusion metadata.
    """
    config = config or MaskingConfig()

    if clean_canvas.input_ids.ndim != 2:
        raise ValueError(
            "clean_canvas.input_ids must have shape [batch, length], got "
            f"{tuple(clean_canvas.input_ids.shape)}."
        )

    reference_shape = clean_canvas.input_ids.shape

    for name, tensor in (
        ("attention_mask", clean_canvas.attention_mask),
        ("labels", clean_canvas.labels),
        ("output_mask", clean_canvas.output_mask),
        ("supervision_mask", clean_canvas.supervision_mask),
        ("block_ids", clean_canvas.block_ids),
    ):
        if tensor.shape != reference_shape:
            raise ValueError(
                f"clean_canvas.{name} has shape {tuple(tensor.shape)}, "
                f"expected {tuple(reference_shape)}."
            )

    batch_size = reference_shape[0]
    device = clean_canvas.input_ids.device

    if timesteps is None:
        timesteps = sample_timesteps(
            batch_size,
            device=device,
            generator=generator,
        )
    else:
        timesteps = _normalize_timesteps(
            timesteps,
            batch_size=batch_size,
            device=device,
        )

    mask_probabilities = linear_mask_probability(
        timesteps,
        eps=config.eps,
    )

    output_mask = clean_canvas.output_mask.bool()
    candidate_mask = (
        output_mask
        & clean_canvas.supervision_mask.bool()
        & clean_canvas.attention_mask.bool()
        & clean_canvas.labels.ne(-100)
    )

    input_mask = torch.zeros_like(output_mask)
    token_candidates = candidate_mask
    block_cutoff = config.block_mask_probability
    full_cutoff = block_cutoff + config.full_mask_probability
    if full_cutoff > 0.0:
        strategy_draws = torch.rand(
            batch_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        block_samples = strategy_draws < block_cutoff
        full_samples = ~block_samples & (strategy_draws < full_cutoff)
        token_candidates = candidate_mask & ~(block_samples | full_samples).unsqueeze(1)

        input_mask[full_samples] = output_mask[full_samples]
        mask_probabilities[full_samples] = 1.0

        for index in block_samples.nonzero(as_tuple=True)[0].tolist():
            block_ids = clean_canvas.block_ids[index]
            supervised_blocks = block_ids[candidate_mask[index]].unique()
            num_blocks = supervised_blocks.numel()
            if num_blocks == 0:
                continue
            choice = torch.randint(num_blocks, (), device=device, generator=generator)
            selected_block = supervised_blocks[choice]
            input_mask[index] = output_mask[index] & block_ids.eq(selected_block)
            # Each supervised token is masked when its block is chosen.
            mask_probabilities[index] = 1.0 / num_blocks

    random_values = torch.rand(
        reference_shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    token_mask = (
        random_values < mask_probabilities.unsqueeze(1)
    ) & token_candidates

    if config.ensure_at_least_one_mask:
        _ensure_one_mask_per_supervised_sample(
            token_mask,
            token_candidates,
            generator=generator,
        )

    input_mask |= token_mask
    noisy_canvas = _clone_canvas(clean_canvas)
    noisy_canvas.input_ids[input_mask] = int(mask_token_id)

    return MaskingResult(
        canvas=noisy_canvas,
        timesteps=timesteps,
        mask_probabilities=mask_probabilities,
        corruption_mask=input_mask & candidate_mask,
    )


def construct_verification_draft(
    source_canvas: CanvasBatch,
    *,
    mask_token_id: int,
    preserve_visible_mask: torch.Tensor | None = None,
    config: VerificationDraftMaskingConfig | None = None,
    generator: torch.Generator | None = None,
) -> VerificationDraftResult:
    """Build a partially visible draft without changing diffusion masking.

    ``source_canvas`` must already encode the draft text that was independently
    annotated. This function never consults the clean target and therefore
    cannot invent semantic labels from token equality. Positions selected by
    ``preserve_visible_mask`` are guaranteed to stay visible; the collator uses
    this for every annotated unit and relation endpoint, including known bad
    spans that verifier training needs to observe.
    """
    config = config or VerificationDraftMaskingConfig()
    shape = source_canvas.input_ids.shape
    if source_canvas.input_ids.ndim != 2:
        raise ValueError("verification source canvas must have shape [B, L].")
    for name in (
        "attention_mask",
        "labels",
        "output_mask",
        "supervision_mask",
        "block_ids",
    ):
        if getattr(source_canvas, name).shape != shape:
            raise ValueError(
                f"source_canvas.{name} must have shape {tuple(shape)}."
            )

    if preserve_visible_mask is None:
        preserve_visible_mask = torch.zeros(
            shape,
            dtype=torch.bool,
            device=source_canvas.input_ids.device,
        )
    else:
        preserve_visible_mask = torch.as_tensor(
            preserve_visible_mask,
            dtype=torch.bool,
            device=source_canvas.input_ids.device,
        )
        if preserve_visible_mask.shape != shape:
            raise ValueError(
                "preserve_visible_mask must match verification canvas shape."
            )

    visible_content = (
        source_canvas.output_mask.bool()
        & source_canvas.supervision_mask.bool()
        & source_canvas.attention_mask.bool()
        & source_canvas.labels.ne(-100)
    )
    if torch.any(preserve_visible_mask & ~visible_content):
        raise ValueError(
            "preserve_visible_mask selects a boundary, MASK, or unused tail."
        )

    if config.mask_probability == 0.0:
        hidden_mask = torch.zeros_like(visible_content)
    else:
        random_values = torch.rand(
            shape,
            dtype=torch.float32,
            device=source_canvas.input_ids.device,
            generator=generator,
        )
        hidden_mask = (
            visible_content
            & ~preserve_visible_mask
            & random_values.lt(config.mask_probability)
        )

    canvas = source_canvas.clone()
    canvas.input_ids[hidden_mask] = int(mask_token_id)
    return VerificationDraftResult(canvas=canvas, hidden_mask=hidden_mask)
