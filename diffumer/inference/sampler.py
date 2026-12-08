"""Iterative masked-diffusion sampling for DiffuMER."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from diffumer.data.schema import TARGET_BLOCKS
from diffumer.model.canvas import CanvasBatch, CanvasBuilder
from diffumer.model.diffumer_model import ConditionBatch, DiffuMERModel

from .policy import InferencePolicy, PositionSelection, RevisionSelection
from .verifier import Metrics, evaluate


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    """Execution settings that are separate from position-selection policy."""

    temperature: float = 0.0
    use_verifier: bool = False
    verifier_start_step: int | None = None
    verifier_every_steps: int = 1
    extra_forbidden_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative.")
        if self.verifier_start_step is not None and self.verifier_start_step < 0:
            raise ValueError("verifier_start_step must be non-negative or None.")
        if self.verifier_every_steps <= 0:
            raise ValueError("verifier_every_steps must be positive.")
        if any(token_id < 0 for token_id in self.extra_forbidden_token_ids):
            raise ValueError("extra_forbidden_token_ids cannot contain negatives.")
        if len(set(self.extra_forbidden_token_ids)) != len(
            self.extra_forbidden_token_ids
        ):
            raise ValueError("extra_forbidden_token_ids must be unique.")


@dataclass(slots=True)
class SamplerState:
    """Canvas and revision history required to resume at ``next_step``.

    ``span_refill_mask`` marks pending positions where EOS would truncate a
    locally revised block. Whole-block revisions can choose a new length.
    """

    canvas: CanvasBatch
    remask_counts: torch.Tensor
    last_remask_steps: torch.Tensor
    revision_reserve: torch.Tensor | None = None
    next_step: int = 0
    span_refill_mask: torch.Tensor | None = None

    @classmethod
    def from_canvas(cls, canvas: CanvasBatch) -> "SamplerState":
        shape = canvas.input_ids.shape
        device = canvas.input_ids.device
        return cls(
            canvas=canvas.clone(),
            remask_counts=torch.zeros(shape, dtype=torch.long, device=device),
            last_remask_steps=torch.full(
                shape,
                -1,
                dtype=torch.long,
                device=device,
            ),
            revision_reserve=torch.zeros(
                shape[0],
                dtype=torch.long,
                device=device,
            ),
            next_step=0,
        )


@dataclass(frozen=True, slots=True)
class StepTrace:
    """Independent CPU snapshot of one diffusion update."""

    step: int
    unmasked: PositionSelection
    remasked: PositionSelection
    eos_tail_mask: torch.Tensor
    masked_before: torch.Tensor
    masked_after: torch.Tensor
    verification_scores: torch.Tensor | dict[str, torch.Tensor] | None
    revisions: tuple["RevisionTrace", ...]
    canvas: CanvasBatch
    finished: torch.Tensor
    stop_reason: str | None


@dataclass(frozen=True, slots=True)
class RevisionTrace:
    """One applied semantic revision with canvas-local token positions."""

    batch_index: int
    block_name: str
    token_indices: tuple[int, ...]
    trigger_reasons: tuple[str, ...]
    metrics: Metrics
    revision_scope: str


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Final canvas, decoded E-R-Y blocks, and the complete sampling trace."""

    canvas: CanvasBatch
    decoded: list[dict[str, str]]
    traces: list[StepTrace]
    stop_reason: str


def _masked_positions(canvas: CanvasBatch, mask_token_id: int) -> torch.Tensor:
    return canvas.output_mask.to(dtype=torch.bool) & canvas.input_ids.eq(mask_token_id)


def _empty_selection(reference: torch.Tensor) -> PositionSelection:
    return PositionSelection.from_mask(
        torch.zeros_like(reference, dtype=torch.bool)
    )


def _selection_to_cpu(selection: PositionSelection) -> PositionSelection:
    return PositionSelection.from_mask(selection.mask.detach().cpu())


def _scores_to_cpu(
    scores: torch.Tensor | Mapping[str, torch.Tensor] | None,
) -> torch.Tensor | dict[str, torch.Tensor] | None:
    if scores is None:
        return None
    if isinstance(scores, torch.Tensor):
        return scores.detach().cpu().clone()
    if not isinstance(scores, Mapping):
        raise TypeError("verification_scores must be a tensor or tensor mapping.")
    snapshot: dict[str, torch.Tensor] = {}
    for name, value in scores.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError("verification_scores mapping must contain tensor values.")
        snapshot[name] = value.detach().cpu().clone()
    return snapshot


def _validate_state(state: SamplerState, policy: InferencePolicy) -> None:
    if state.canvas.input_ids.ndim != 2:
        raise ValueError("Sampler canvas must have shape [batch, canvas_length].")
    shape = state.canvas.input_ids.shape
    for tensor, name in (
        (state.remask_counts, "remask_counts"),
        (state.last_remask_steps, "last_remask_steps"),
    ):
        if tensor.shape != shape:
            raise ValueError(f"{name} must match the canvas shape.")
        if tensor.is_floating_point() or tensor.is_complex():
            raise TypeError(f"{name} must use an integer dtype.")
    if torch.any(state.remask_counts < 0):
        raise ValueError("remask_counts cannot be negative.")
    if state.span_refill_mask is not None and (
        state.span_refill_mask.shape != shape or state.span_refill_mask.dtype != torch.bool
    ):
        raise ValueError("span_refill_mask must be a boolean tensor matching the canvas.")
    if state.revision_reserve is not None:
        if (
            state.revision_reserve.ndim != 1
            or state.revision_reserve.shape[0] != shape[0]
            or state.revision_reserve.is_floating_point()
            or state.revision_reserve.is_complex()
        ):
            raise ValueError("revision_reserve must be an integer [batch] tensor.")
        if torch.any(state.revision_reserve < 0):
            raise ValueError("revision_reserve cannot be negative.")
    if state.next_step < 0 or state.next_step >= policy.config.num_steps:
        raise ValueError("Sampler state has no valid next diffusion step.")


def _forbidden_token_ids(
    builder: CanvasBuilder,
    config: SamplerConfig,
    vocabulary_size: int,
) -> list[int]:
    token_ids = builder.token_ids
    forbidden = {
        token_ids.mask,
        token_ids.canvas_start,
        token_ids.canvas_end,
        *token_ids.condition_start.values(),
        *token_ids.condition_end.values(),
        *token_ids.block_start.values(),
        *token_ids.block_end.values(),
        *config.extra_forbidden_token_ids,
    }
    # PAD inside content is ambiguous; EOS is the only generated terminator.
    if token_ids.pad != token_ids.eos:
        forbidden.add(token_ids.pad)
    invalid = sorted(
        token_id
        for token_id in forbidden
        if token_id < 0 or token_id >= vocabulary_size
    )
    if invalid:
        raise ValueError(f"Forbidden token IDs are outside the vocabulary: {invalid}")
    if len(forbidden) >= vocabulary_size:
        raise ValueError("All vocabulary entries are forbidden for sampling.")
    return sorted(forbidden)


def _predict_masked_tokens(
    logits: torch.Tensor,
    masked_positions: torch.Tensor,
    *,
    builder: CanvasBuilder,
    config: SamplerConfig,
    generator: torch.Generator | None,
    span_refill_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 3 or logits.shape[:2] != masked_positions.shape:
        raise ValueError("Model logits must align with the canvas.")
    masked = masked_positions.to(device=logits.device, dtype=torch.bool)
    predicted_ids = torch.full(
        masked.shape,
        builder.token_ids.mask,
        dtype=torch.long,
        device=logits.device,
    )
    confidences = torch.zeros(
        masked.shape,
        dtype=torch.float32,
        device=logits.device,
    )
    if not torch.any(masked):
        return predicted_ids, confidences

    candidate_logits = logits[masked].float().clone()
    if torch.any(~torch.isfinite(candidate_logits)):
        raise ValueError("Model produced non-finite logits at masked positions.")
    forbidden = _forbidden_token_ids(
        builder,
        config,
        candidate_logits.shape[-1],
    )
    candidate_logits[:, forbidden] = -torch.inf
    eos_token_id = builder.token_ids.eos
    if span_refill_mask is not None and eos_token_id not in forbidden:
        protected_rows = span_refill_mask.to(device=logits.device)[masked]
        if len(forbidden) == candidate_logits.shape[-1] - 1 and torch.any(protected_rows):
            raise ValueError("Span refill requires an allowed token other than EOS.")
        candidate_logits[protected_rows, eos_token_id] = -torch.inf

    if config.temperature == 0.0:
        chosen_logits, chosen_ids = candidate_logits.max(dim=-1)
        normalizers = torch.logsumexp(candidate_logits, dim=-1)
        chosen_confidences = torch.exp(chosen_logits - normalizers)
    else:
        probabilities = torch.softmax(
            candidate_logits / config.temperature,
            dim=-1,
        )
        chosen_ids = torch.multinomial(
            probabilities,
            num_samples=1,
            generator=generator,
        ).squeeze(-1)
        chosen_confidences = probabilities.gather(
            1,
            chosen_ids.unsqueeze(1),
        ).squeeze(1)

    predicted_ids[masked] = chosen_ids
    confidences[masked] = chosen_confidences
    return predicted_ids, confidences


def _apply_eos_tails(
    canvas: CanvasBatch,
    builder: CanvasBuilder,
) -> torch.Tensor:
    """Replace positions after the first EOS in each block with inactive PAD."""
    tail_mask = torch.zeros_like(canvas.input_ids, dtype=torch.bool)
    eos_id = builder.token_ids.eos
    for batch_index in range(canvas.input_ids.shape[0]):
        for block_name in TARGET_BLOCKS:
            block_slice = builder.layout.block_slices[block_name]
            content = canvas.input_ids[batch_index, block_slice]
            eos_offsets = content.eq(eos_id).nonzero(as_tuple=False).flatten()
            if eos_offsets.numel() == 0:
                continue
            first_eos = block_slice.start + int(eos_offsets[0].item())
            if first_eos + 1 < block_slice.stop:
                tail_mask[batch_index, first_eos + 1:block_slice.stop] = True

    if torch.any(tail_mask):
        canvas.input_ids[tail_mask] = builder.token_ids.pad
        canvas.attention_mask[tail_mask] = False
        canvas.labels[tail_mask] = -100
        canvas.supervision_mask[tail_mask] = False
    return tail_mask


def apply_revisions(
    *,
    canvas: CanvasBatch,
    plan: RevisionSelection,
    builder: CanvasBuilder,
    span_refill_mask: torch.Tensor | None = None,
) -> PositionSelection:
    """Apply selected atomic units and return positions newly changed to MASK.

    Span revisions affect exactly the unit tokens. Block revisions reopen the
    complete content slice, including its previous EOS and inactive PAD tail,
    so regenerated text is not constrained by the old block length.
    If supplied, update ``span_refill_mask`` in place to track both scopes.
    """
    if canvas.input_ids.ndim != 2:
        raise ValueError("canvas.input_ids must have shape [batch, canvas_length].")
    if span_refill_mask is not None and (
        span_refill_mask.shape != canvas.input_ids.shape
        or span_refill_mask.dtype != torch.bool
        or span_refill_mask.device != canvas.input_ids.device
    ):
        raise ValueError("span_refill_mask must be boolean and align with the canvas.")
    changed = torch.zeros_like(canvas.input_ids, dtype=torch.bool)
    for selected in plan.selected:
        unit = selected.candidate.unit
        if not 0 <= unit.batch_index < canvas.input_ids.shape[0]:
            raise ValueError("Revision unit has an invalid batch_index.")
        if unit.scope == "span":
            expected_indices = tuple(unit.token_indices)
        elif unit.scope == "block":
            if unit.block_name not in builder.layout.block_slices:
                raise KeyError(f"Unknown revision block: {unit.block_name}")
            block_slice = builder.layout.block_slices[unit.block_name]
            expected_indices = tuple(range(block_slice.start, block_slice.stop))
        else:
            raise ValueError(f"Unknown revision scope: {unit.scope!r}")
        if expected_indices != selected.revision_token_indices:
            raise ValueError("Revision plan token indices do not match its unit scope.")
        if not expected_indices:
            continue

        positions = torch.tensor(
            expected_indices,
            dtype=torch.long,
            device=canvas.input_ids.device,
        )
        batch_index = unit.batch_index
        newly_changed = (
            canvas.input_ids[batch_index, positions].ne(builder.token_ids.mask)
            | ~canvas.attention_mask[batch_index, positions].to(dtype=torch.bool)
        )
        changed[batch_index, positions[newly_changed]] = True
        canvas.input_ids[batch_index, positions] = builder.token_ids.mask
        canvas.attention_mask[batch_index, positions] = True
        canvas.labels[batch_index, positions] = -100
        canvas.supervision_mask[batch_index, positions] = False
        if span_refill_mask is not None:
            span_refill_mask[batch_index, positions] = unit.scope == "span"

    return PositionSelection.from_mask(changed)


def _verification_is_due(
    step_index: int,
    policy: InferencePolicy,
    config: SamplerConfig,
) -> bool:
    if not config.use_verifier:
        return False
    start = (
        policy.config.evidence_only_steps
        if config.verifier_start_step is None
        else config.verifier_start_step
    )
    if start >= policy.config.num_steps:
        raise ValueError("verifier_start_step must be smaller than num_steps.")
    return (
        step_index >= start
        and (step_index - start) % config.verifier_every_steps == 0
    )


def _step_impl(
    model: DiffuMERModel,
    conditions: ConditionBatch,
    state: SamplerState,
    *,
    policy: InferencePolicy,
    config: SamplerConfig,
    generator: torch.Generator | None,
) -> tuple[SamplerState, StepTrace]:
    _validate_state(state, policy)
    step_index = state.next_step
    builder = model.canvas_builder
    model_device = model.llada_v.get_input_embeddings().weight.device
    canvas = state.canvas.to(model_device).clone()
    remask_counts = state.remask_counts.to(model_device).clone()
    last_remask_steps = state.last_remask_steps.to(model_device).clone()
    span_refill_mask = (
        state.span_refill_mask.to(model_device).clone()
        if state.span_refill_mask is not None
        else None
    )

    masked_before_mask = _masked_positions(canvas, builder.token_ids.mask)
    if not torch.any(masked_before_mask):
        raise RuntimeError("The canvas is already complete; no diffusion step is needed.")
    masked_before = masked_before_mask.sum(dim=1, dtype=torch.long)

    output = model.forward_canvas(conditions, canvas)
    predicted_ids, confidences = _predict_masked_tokens(
        output.logits,
        masked_before_mask,
        builder=builder,
        config=config,
        generator=generator,
        span_refill_mask=span_refill_mask,
    )
    final_step = step_index == policy.config.num_steps - 1
    verification_due = _verification_is_due(step_index, policy, config)
    pending_revision_reserve = (
        torch.zeros(
            canvas.input_ids.shape[0],
            dtype=torch.long,
            device=model_device,
        )
        if state.revision_reserve is None
        else state.revision_reserve.to(model_device)
    )
    revision_reserve = (
        pending_revision_reserve
        if verification_due and not final_step
        else 0
    )
    unmasked = policy.select_unmask(
        confidences,
        masked_before_mask,
        step=step_index,
        block_ids=canvas.block_ids,
        revision_reserve=revision_reserve,
    )
    if torch.any(unmasked.mask):
        canvas.input_ids[unmasked.mask] = predicted_ids[unmasked.mask]
        canvas.attention_mask[unmasked.mask] = True
    eos_tail_mask = _apply_eos_tails(canvas, builder)

    verification_scores: torch.Tensor | Mapping[str, torch.Tensor] | None = None
    remasked = _empty_selection(canvas.input_ids)
    revision_traces: tuple[RevisionTrace, ...] = ()
    next_revision_reserve = pending_revision_reserve.clone()
    if verification_due:
        next_revision_reserve.zero_()
        verified = model.verify_canvas(conditions, canvas)
        verification_scores = verified.verification_scores
        if verification_scores is None:
            raise RuntimeError("Verifier returned no scores.")
        # Never create fresh MASKs after the final forward pass.
        if (
            not final_step
            and policy.config.revision_token_budget_per_step > 0
            and policy.config.max_remasks_per_position > 0
        ):
            candidates = evaluate(
                canvas=canvas,
                output=verified,
            )
            plan = policy.select_revisions(
                candidates=candidates,
                canvas=canvas,
                step=step_index,
                remask_counts=remask_counts,
                last_remask_steps=last_remask_steps,
                masked_positions=_masked_positions(
                    canvas,
                    builder.token_ids.mask,
                ),
            )
            if plan.selected and span_refill_mask is None:
                span_refill_mask = torch.zeros_like(canvas.output_mask, dtype=torch.bool)
            remasked = apply_revisions(
                canvas=canvas,
                plan=plan,
                builder=builder,
                span_refill_mask=span_refill_mask,
            )
            if torch.any(remasked.mask):
                remask_counts[remasked.mask] += 1
                last_remask_steps[remasked.mask] = step_index
            revision_traces = tuple(
                RevisionTrace(
                    batch_index=selected.candidate.unit.batch_index,
                    block_name=selected.candidate.unit.block_name,
                    token_indices=selected.revision_token_indices,
                    trigger_reasons=selected.reasons,
                    metrics=selected.metrics,
                    revision_scope=selected.candidate.unit.scope,
                )
                for selected in plan.selected
            )
            for deferred in plan.deferred:
                batch_index = deferred.candidate.unit.batch_index
                next_revision_reserve[batch_index] = max(
                    int(next_revision_reserve[batch_index].item()),
                    min(
                        deferred.token_cost,
                        policy.config.revision_token_budget_per_step,
                    ),
                )

    masked_after_mask = _masked_positions(canvas, builder.token_ids.mask)
    if span_refill_mask is not None:
        span_refill_mask &= masked_after_mask
    masked_after = masked_after_mask.sum(dim=1, dtype=torch.long)
    finished = masked_after.eq(0)
    stop_reason = None
    if bool(finished.all().item()):
        stop_reason = "complete"
    elif final_step:
        stop_reason = "max_steps"

    next_state = SamplerState(
        canvas=canvas,
        remask_counts=remask_counts,
        last_remask_steps=last_remask_steps,
        revision_reserve=next_revision_reserve,
        next_step=step_index + 1,
        span_refill_mask=span_refill_mask,
    )
    trace = StepTrace(
        step=step_index,
        unmasked=_selection_to_cpu(unmasked),
        remasked=_selection_to_cpu(remasked),
        eos_tail_mask=eos_tail_mask.detach().cpu().clone(),
        masked_before=masked_before.detach().cpu().clone(),
        masked_after=masked_after.detach().cpu().clone(),
        verification_scores=_scores_to_cpu(verification_scores),
        revisions=revision_traces,
        canvas=canvas.to("cpu").clone(),
        finished=finished.detach().cpu().clone(),
        stop_reason=stop_reason,
    )
    return next_state, trace


@torch.inference_mode()
def step(
    model: DiffuMERModel,
    conditions: ConditionBatch,
    state: SamplerState,
    *,
    policy: InferencePolicy | None = None,
    config: SamplerConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[SamplerState, StepTrace]:
    """Execute one diffusion update using already cached AVT conditions."""
    active_policy = policy or InferencePolicy()
    active_config = config or SamplerConfig()
    was_training = model.training
    model.eval()
    try:
        return _step_impl(
            model,
            conditions,
            state,
            policy=active_policy,
            config=active_config,
            generator=generator,
        )
    finally:
        model.train(was_training)


@torch.inference_mode()
def generate(
    model: DiffuMERModel,
    *,
    video_frames: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    audio_features: torch.Tensor | None = None,
    audio_attention_mask: torch.Tensor | None = None,
    text_input_ids: torch.Tensor | None = None,
    text_attention_mask: torch.Tensor | None = None,
    transcripts: Sequence[str] | None = None,
    batch_size: int | None = None,
    initial_canvas: CanvasBatch | None = None,
    policy: InferencePolicy | None = None,
    config: SamplerConfig | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Run the complete diffusion loop with one cached AVT encoding.

    If ``initial_canvas`` is omitted, a fully masked canvas is created. A
    supplied canvas may resume a partially visible draft, but remask history
    starts empty; use :func:`step` with an existing :class:`SamplerState` for
    exact mid-trajectory continuation.
    """
    active_policy = policy or InferencePolicy()
    active_config = config or SamplerConfig()
    if initial_canvas is not None:
        canvas_batch_size = initial_canvas.input_ids.shape[0]
        if batch_size is not None and batch_size != canvas_batch_size:
            raise ValueError("batch_size differs from initial_canvas batch size.")
        batch_size = canvas_batch_size

    was_training = model.training
    model.eval()
    try:
        # Cache only the pre-backbone condition embeddings. Canvas-dependent
        # backbone hidden states are deliberately recomputed in every step.
        conditions = model.encode_conditions(
            video_frames=video_frames,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            text_input_ids=text_input_ids,
            text_attention_mask=text_attention_mask,
            transcripts=transcripts,
            batch_size=batch_size,
        )
        resolved_batch_size = conditions.embeddings.shape[0]
        device = model.llada_v.get_input_embeddings().weight.device
        if initial_canvas is None:
            canvas = model.build_generation_canvas(
                resolved_batch_size,
                device=device,
            )
        else:
            if initial_canvas.input_ids.shape[0] != resolved_batch_size:
                raise ValueError(
                    "Condition batch size differs from initial_canvas batch size."
                )
            canvas = initial_canvas.to(device).clone()
        _apply_eos_tails(canvas, model.canvas_builder)
        state = SamplerState.from_canvas(canvas)
        traces: list[StepTrace] = []

        initial_masked = _masked_positions(
            state.canvas,
            model.canvas_builder.token_ids.mask,
        )
        if not torch.any(initial_masked):
            stop_reason = "complete"
        else:
            stop_reason = "max_steps"
            while state.next_step < active_policy.config.num_steps:
                state, trace = step(
                    model,
                    conditions,
                    state,
                    policy=active_policy,
                    config=active_config,
                    generator=generator,
                )
                traces.append(trace)
                if trace.stop_reason is not None:
                    stop_reason = trace.stop_reason
                    break

        decoded = model.canvas_builder.decode_blocks(state.canvas.input_ids)
        return GenerationResult(
            canvas=state.canvas,
            decoded=decoded,
            traces=traces,
            stop_reason=stop_reason,
        )
    finally:
        model.train(was_training)
