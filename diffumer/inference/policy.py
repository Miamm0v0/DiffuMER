"""Pure selection rules for iterative DiffuMER inference.

This module decides *where* a sampler may unmask or remask. It never runs the
model, samples token IDs, mutates a canvas, or updates remask history in place.
All returned token indices are relative to the canvas, excluding any AVT
condition prefix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from diffumer.data.schema import TARGET_BLOCKS
from diffumer.model.canvas import CanvasBatch

from .verifier import Metrics, RevisionCandidate, VerificationResult


EVIDENCE_BLOCK_NAMES = (
    "visual_evidence",
    "audio_evidence",
    "text_evidence",
)
EVIDENCE_BLOCK_IDS = tuple(
    TARGET_BLOCKS.index(block_name) + 1
    for block_name in EVIDENCE_BLOCK_NAMES
)


def _validate_probability_threshold(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")


@dataclass(frozen=True, slots=True)
class EvidenceThresholds:
    g: float = 0.5
    u: float = 0.5
    d: float = 0.5
    i: float = 0.5
    supported_g_max: float = 0.2
    reliable_u_max: float = 0.2

    def __post_init__(self) -> None:
        for name in ("g", "u", "d", "i", "supported_g_max", "reliable_u_max"):
            _validate_probability_threshold(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class ReasoningThresholds:
    g: float = 0.5
    i: float = 0.5
    u: float = 0.5

    def __post_init__(self) -> None:
        for name in ("g", "i", "u"):
            _validate_probability_threshold(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class EmotionThresholds:
    c_strong: float = 0.7
    c_weak: float = 0.4
    u_high: float = 0.7
    u_mid: float = 0.4

    def __post_init__(self) -> None:
        for name in ("c_strong", "c_weak", "u_high", "u_mid"):
            _validate_probability_threshold(getattr(self, name), name)
        if self.c_strong <= self.c_weak:
            raise ValueError("c_strong must be greater than c_weak.")
        if self.u_high <= self.u_mid:
            raise ValueError("u_high must be greater than u_mid.")


def above(value: float | None, threshold: float) -> bool:
    """Return False for unassessable metrics and use a strict threshold."""
    return value is not None and value > threshold


def evidence_reasons(
    metrics: Metrics,
    thresholds: EvidenceThresholds,
) -> tuple[str, ...]:
    checks = {
        "grounding_error": above(metrics.g, thresholds.g),
        "high_uncertainty": above(metrics.u, thresholds.u),
        "unexplained_discrepancy": (
            above(metrics.d, thresholds.d)
            and above(metrics.i, thresholds.i)
        ),
    }
    return tuple(name for name, active in checks.items() if active)


def reasoning_reasons(
    metrics: Metrics,
    thresholds: ReasoningThresholds,
) -> tuple[str, ...]:
    checks = {
        "grounding_error": above(metrics.g, thresholds.g),
        "inadequate_explanation": above(metrics.i, thresholds.i),
        "high_uncertainty": above(metrics.u, thresholds.u),
    }
    return tuple(name for name, active in checks.items() if active)


def emotion_reasons(
    metrics: Metrics,
    thresholds: EmotionThresholds,
) -> tuple[str, ...]:
    checks = {
        "strong_conflict": above(metrics.c, thresholds.c_strong),
        "high_uncertainty": above(metrics.u, thresholds.u_high),
        "uncertain_and_conflicting": (
            above(metrics.u, thresholds.u_mid)
            and above(metrics.c, thresholds.c_weak)
        ),
    }
    return tuple(name for name, active in checks.items() if active)


@dataclass(frozen=True, slots=True)
class SelectedRevision:
    """An atomic revision decision, including any reopened EOS tail."""

    candidate: RevisionCandidate
    reasons: tuple[str, ...]
    metrics: Metrics
    revision_token_indices: tuple[int, ...]
    changed_token_indices: tuple[int, ...]
    reopened_tail_indices: tuple[int, ...]
    token_cost: int


@dataclass(frozen=True, slots=True)
class RevisionSelection:
    """Selected/deferred full units and the resulting canvas-local mask."""

    selected: tuple[SelectedRevision, ...]
    deferred: tuple[SelectedRevision, ...]
    token_mask: torch.Tensor
    token_costs: torch.Tensor
    target_visible_counts: torch.Tensor
    resolved_after_proposal: torch.Tensor


@dataclass(frozen=True, slots=True)
class _RevisionPlan:
    decision: SelectedRevision
    reliable_discrepancy_only: bool
    severity: float


@dataclass(frozen=True, slots=True)
class InferencePolicyConfig:
    """Configuration for confidence decoding and bounded semantic revision.

    ``tokens_per_step=None`` divides the remaining masked positions evenly
    over the remaining steps. The last step always receives the full remaining
    budget. During ``evidence_only_steps``, only positions in the three Evidence
    blocks may be unmasked.

    Remasking expects a normalized keep/quality score in ``[0, 1]``: lower
    scores are worse and positions strictly below the threshold are candidates.
    Set the threshold to ``None``, the budget to zero, or the maximum count to
    zero to disable remasking.
    """

    num_steps: int = 32
    tokens_per_step: int | None = None
    evidence_only_steps: int = 4
    evidence_block_ids: tuple[int, ...] = EVIDENCE_BLOCK_IDS
    evidence_thresholds: EvidenceThresholds = field(
        default_factory=EvidenceThresholds
    )
    reasoning_thresholds: ReasoningThresholds = field(
        default_factory=ReasoningThresholds
    )
    emotion_thresholds: EmotionThresholds = field(
        default_factory=EmotionThresholds
    )
    revision_token_budget_per_step: int = 96
    remask_score_threshold: float | None = 0.35
    remask_budget_per_step: int = 4
    remask_cooldown_steps: int = 2
    max_remasks_per_position: int = 2

    def __post_init__(self) -> None:
        threshold_types = (
            ("evidence_thresholds", EvidenceThresholds),
            ("reasoning_thresholds", ReasoningThresholds),
            ("emotion_thresholds", EmotionThresholds),
        )
        for field_name, threshold_type in threshold_types:
            value = getattr(self, field_name)
            if isinstance(value, Mapping):
                object.__setattr__(self, field_name, threshold_type(**dict(value)))
            elif not isinstance(value, threshold_type):
                raise TypeError(
                    f"{field_name} must be {threshold_type.__name__} or a mapping."
                )
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if self.tokens_per_step is not None and self.tokens_per_step <= 0:
            raise ValueError("tokens_per_step must be positive or None.")
        if not 0 <= self.evidence_only_steps < self.num_steps:
            raise ValueError(
                "evidence_only_steps must lie in [0, num_steps)."
            )
        if not self.evidence_block_ids:
            raise ValueError("evidence_block_ids cannot be empty.")
        if any(block_id <= 0 for block_id in self.evidence_block_ids):
            raise ValueError("Evidence block IDs must be positive.")
        if len(set(self.evidence_block_ids)) != len(self.evidence_block_ids):
            raise ValueError("evidence_block_ids must be unique.")
        if self.revision_token_budget_per_step < 0:
            raise ValueError("revision_token_budget_per_step must be non-negative.")
        if (
            self.remask_score_threshold is not None
            and not 0.0 <= self.remask_score_threshold <= 1.0
        ):
            raise ValueError("remask_score_threshold must lie in [0, 1] or be None.")
        if self.remask_budget_per_step < 0:
            raise ValueError("remask_budget_per_step must be non-negative.")
        if self.remask_cooldown_steps < 0:
            raise ValueError("remask_cooldown_steps must be non-negative.")
        if self.max_remasks_per_position < 0:
            raise ValueError("max_remasks_per_position must be non-negative.")


@dataclass(frozen=True, slots=True)
class PositionSelection:
    """Selected canvas-local positions for one policy decision.

    ``mask`` has shape ``[batch, canvas_length]``. ``indices`` is an ``[N, 2]``
    tensor containing ``(batch_index, canvas_index)`` pairs, and ``counts`` is
    the number selected for each batch item.
    """

    mask: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor

    @classmethod
    def from_mask(cls, mask: torch.Tensor) -> "PositionSelection":
        if mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError("Selection mask must be a boolean [batch, length] tensor.")
        # Clone so later caller-side edits to an intermediate mask cannot alter
        # a stored trajectory decision.
        result = mask.clone()
        return cls(
            mask=result,
            indices=result.nonzero(as_tuple=False),
            counts=result.sum(dim=1, dtype=torch.long),
        )


class InferencePolicy:
    """Stateless policy for selecting iterative unmask/remask positions."""

    def __init__(self, config: InferencePolicyConfig | None = None) -> None:
        self.config = config or InferencePolicyConfig()

    def _validate_step(self, step: int) -> None:
        if not isinstance(step, int):
            raise TypeError("step must be an integer.")
        if not 0 <= step < self.config.num_steps:
            raise ValueError(
                f"step must lie in [0, {self.config.num_steps}), got {step}."
            )

    @staticmethod
    def _validate_matrix(tensor: torch.Tensor, name: str) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            raise ValueError(f"{name} must have shape [batch, canvas_length].")

    @classmethod
    def _validate_same_shape(
        cls,
        reference: torch.Tensor,
        tensor: torch.Tensor,
        name: str,
    ) -> None:
        cls._validate_matrix(tensor, name)
        if tensor.shape != reference.shape:
            raise ValueError(f"{name} must have the same shape as the score tensor.")

    def tokens_for_step(
        self,
        masked_counts: torch.Tensor,
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the unmask budget for each sample without changing state."""
        self._validate_step(step)
        if not isinstance(masked_counts, torch.Tensor) or masked_counts.ndim != 1:
            raise ValueError("masked_counts must have shape [batch].")
        if masked_counts.is_floating_point() or masked_counts.is_complex():
            raise TypeError("masked_counts must use an integer dtype.")
        if torch.any(masked_counts < 0):
            raise ValueError("masked_counts cannot be negative.")

        remaining = masked_counts.to(dtype=torch.long)
        if step == self.config.num_steps - 1:
            return remaining.clone()
        if self.config.tokens_per_step is not None:
            fixed = torch.full_like(remaining, self.config.tokens_per_step)
            return torch.minimum(remaining, fixed)

        remaining_steps = self.config.num_steps - step
        # Integer ceil division evenly drains the current number of MASKs.
        return torch.div(
            remaining + remaining_steps - 1,
            remaining_steps,
            rounding_mode="floor",
        )

    def target_visible_counts(
        self,
        total_mutable_counts: torch.Tensor,
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the target resolved-position count K_k for each sample."""
        self._validate_step(step)
        if total_mutable_counts.ndim != 1:
            raise ValueError("total_mutable_counts must have shape [batch].")
        if total_mutable_counts.is_floating_point() or total_mutable_counts.is_complex():
            raise TypeError("total_mutable_counts must use an integer dtype.")
        if torch.any(total_mutable_counts < 0):
            raise ValueError("total_mutable_counts cannot be negative.")
        totals = total_mutable_counts.to(dtype=torch.long)
        if step == self.config.num_steps - 1:
            return totals.clone()
        if self.config.tokens_per_step is not None:
            target = torch.full_like(
                totals,
                (step + 1) * self.config.tokens_per_step,
            )
            return torch.minimum(totals, target)
        numerator = totals * (step + 1)
        return torch.div(
            numerator + self.config.num_steps - 1,
            self.config.num_steps,
            rounding_mode="floor",
        )

    @staticmethod
    def _revision_reserve_counts(
        revision_reserve: int | torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(revision_reserve, int):
            if revision_reserve < 0:
                raise ValueError("revision_reserve cannot be negative.")
            return torch.full_like(reference, revision_reserve)
        if not isinstance(revision_reserve, torch.Tensor):
            raise TypeError("revision_reserve must be an integer or tensor.")
        if revision_reserve.ndim != 1 or revision_reserve.shape != reference.shape:
            raise ValueError("revision_reserve tensor must have shape [batch].")
        if revision_reserve.is_floating_point() or revision_reserve.is_complex():
            raise TypeError("revision_reserve must use an integer dtype.")
        if torch.any(revision_reserve < 0):
            raise ValueError("revision_reserve cannot be negative.")
        return revision_reserve.to(device=reference.device, dtype=torch.long)

    def gate_unmask_candidates(
        self,
        candidate_mask: torch.Tensor,
        *,
        step: int,
        block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the initial Evidence-only gate to a candidate mask."""
        self._validate_step(step)
        self._validate_matrix(candidate_mask, "candidate_mask")
        gated = candidate_mask.to(dtype=torch.bool).clone()
        if step >= self.config.evidence_only_steps:
            return gated
        if block_ids is None:
            raise ValueError("block_ids are required during the Evidence-only gate.")
        if block_ids.ndim == 1:
            if block_ids.shape[0] != gated.shape[1]:
                raise ValueError("One-dimensional block_ids must match canvas length.")
            block_ids = block_ids.unsqueeze(0).expand(gated.shape[0], -1)
        elif block_ids.shape != gated.shape:
            raise ValueError(
                "block_ids must be [canvas_length] or [batch, canvas_length]."
            )
        evidence_ids = torch.tensor(
            self.config.evidence_block_ids,
            device=block_ids.device,
            dtype=block_ids.dtype,
        )
        evidence_mask = torch.isin(block_ids, evidence_ids)
        return gated & evidence_mask.to(device=gated.device)

    @staticmethod
    def _select_by_score(
        scores: torch.Tensor,
        candidates: torch.Tensor,
        budgets: torch.Tensor,
        *,
        largest: bool,
    ) -> PositionSelection:
        selected = torch.zeros_like(candidates, dtype=torch.bool)
        for batch_index in range(scores.shape[0]):
            positions = candidates[batch_index].nonzero(as_tuple=False).flatten()
            count = min(int(budgets[batch_index].item()), positions.numel())
            if count == 0:
                continue
            candidate_scores = scores[batch_index].index_select(0, positions)
            chosen = torch.topk(
                candidate_scores,
                k=count,
                largest=largest,
                sorted=False,
            ).indices
            selected[batch_index, positions.index_select(0, chosen)] = True
        return PositionSelection.from_mask(selected)

    def select_unmask(
        self,
        confidences: torch.Tensor,
        masked_positions: torch.Tensor,
        *,
        step: int,
        block_ids: torch.Tensor | None = None,
        revision_reserve: int | torch.Tensor = 0,
    ) -> PositionSelection:
        """Select the highest-confidence currently masked canvas positions.

        ``masked_positions`` must already exclude fixed boundaries and invalid
        tail positions. Consequently, this method cannot accidentally select
        positions outside the mutable canvas content. ``revision_reserve``
        raises this proposal toward ``K_k + reserve`` so a previously planned
        atomic revision has progress slack; zero preserves ordinary decoding.
        """
        self._validate_step(step)
        self._validate_matrix(confidences, "confidences")
        if not confidences.is_floating_point():
            raise TypeError("confidences must use a floating-point dtype.")
        self._validate_same_shape(confidences, masked_positions, "masked_positions")
        masked = masked_positions.to(device=confidences.device, dtype=torch.bool)
        if torch.any(~torch.isfinite(confidences[masked])):
            raise ValueError("Masked positions contain non-finite confidence values.")

        candidates = self.gate_unmask_candidates(
            masked,
            step=step,
            block_ids=block_ids,
        )
        masked_counts = masked.sum(dim=1, dtype=torch.long)
        reserve_counts = self._revision_reserve_counts(
            revision_reserve,
            masked_counts,
        )
        if block_ids is not None:
            normalized_block_ids = block_ids
            if normalized_block_ids.ndim == 1:
                normalized_block_ids = normalized_block_ids.unsqueeze(0).expand(
                    masked.shape[0], -1
                )
            if normalized_block_ids.shape != masked.shape:
                raise ValueError(
                    "block_ids must be [canvas_length] or [batch, canvas_length]."
                )
            mutable_counts = normalized_block_ids.gt(0).sum(dim=1, dtype=torch.long)
            resolved_counts = mutable_counts - masked_counts
            targets = self.target_visible_counts(mutable_counts, step=step)
            budgets = (targets + reserve_counts - resolved_counts).clamp_min(0)
            budgets = torch.minimum(budgets, masked_counts)
        else:
            budgets = torch.minimum(
                masked_counts,
                self.tokens_for_step(masked_counts, step=step) + reserve_counts,
            )
        return self._select_by_score(
            confidences,
            candidates,
            budgets,
            largest=True,
        )

    @staticmethod
    def _validate_revision_matrix(
        reference: torch.Tensor,
        tensor: torch.Tensor,
        name: str,
        *,
        boolean: bool = False,
    ) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape:
            raise ValueError(f"{name} must match [batch, canvas_length].")
        if boolean and tensor.dtype != torch.bool:
            raise TypeError(f"{name} must use boolean dtype.")

    def _candidate_reasons(
        self,
        candidate: RevisionCandidate,
        overall_reasoning_inadequacy: tuple[float | None, ...],
    ) -> tuple[tuple[str, ...], Metrics]:
        unit = candidate.unit
        metrics = candidate.metrics
        if unit.block_name in EVIDENCE_BLOCK_NAMES:
            decision_metrics = Metrics(
                u=metrics.u,
                g=metrics.g,
                i=(
                    metrics.i
                    if metrics.i is not None
                    else overall_reasoning_inadequacy[unit.batch_index]
                ),
                d=metrics.d,
                c=metrics.c,
            )
            return (
                evidence_reasons(
                    decision_metrics,
                    self.config.evidence_thresholds,
                ),
                decision_metrics,
            )
        if unit.block_name == "reasoning":
            return (
                reasoning_reasons(
                    metrics,
                    self.config.reasoning_thresholds,
                ),
                metrics,
            )
        if unit.block_name == "emotion":
            return (
                emotion_reasons(
                    metrics,
                    self.config.emotion_thresholds,
                ),
                metrics,
            )
        return (), metrics

    @staticmethod
    def _metric_severity(metrics: Metrics) -> float:
        values = (
            value
            for value in (metrics.g, metrics.u, metrics.i, metrics.d, metrics.c)
            if value is not None
        )
        return max(values, default=0.0)

    def select_revisions(
        self,
        candidates: VerificationResult,
        *,
        canvas: CanvasBatch,
        step: int,
        remask_counts: torch.Tensor,
        last_remask_steps: torch.Tensor,
        masked_positions: torch.Tensor | None = None,
    ) -> RevisionSelection:
        """Select complete revision units under progress and history limits.

        The per-sample token allowance is::

            min(revision_token_budget, resolved_after_proposal - K_k)

        Positions closed by EOS count as resolved. Block-scope revisions use
        the entire block content slice, so the EOS anchor and inactive tail
        count toward the atomic unit's cost. Units that do not fit are returned
        in ``deferred`` and are never truncated.
        """
        self._validate_step(step)
        if not isinstance(candidates, VerificationResult):
            raise TypeError("candidates must be a VerificationResult.")
        if not isinstance(canvas, CanvasBatch):
            raise TypeError("canvas must be a CanvasBatch.")
        mutable_positions = canvas.output_mask.to(dtype=torch.bool)
        if mutable_positions.ndim != 2 or mutable_positions.dtype != torch.bool:
            raise ValueError("canvas.output_mask must be boolean [batch, length].")
        if masked_positions is None:
            # Conservative fallback for callers that do not have the builder's
            # MASK id: candidates cover visible semantic tokens, and inactive
            # EOS tails (plus their EOS anchor) count as resolved.
            resolved = torch.zeros_like(mutable_positions)
            for candidate in candidates.candidates:
                if candidate.unit.token_indices:
                    resolved[
                        candidate.unit.batch_index,
                        list(candidate.unit.token_indices),
                    ] = True
            closed_tails = mutable_positions & ~canvas.attention_mask.to(
                device=mutable_positions.device,
                dtype=torch.bool,
            )
            resolved |= closed_tails
            for batch_index in range(resolved.shape[0]):
                for block_name in TARGET_BLOCKS:
                    block_id = TARGET_BLOCKS.index(block_name) + 1
                    tail = (
                        closed_tails[batch_index]
                        & canvas.block_ids[batch_index].eq(block_id)
                    ).nonzero(as_tuple=False).flatten()
                    if tail.numel() > 0:
                        resolved[batch_index, int(tail.min().item()) - 1] = True
            masked_positions = mutable_positions & ~resolved
        for tensor, name, boolean in (
            (masked_positions, "masked_positions", True),
            (remask_counts, "remask_counts", False),
            (last_remask_steps, "last_remask_steps", False),
            (canvas.block_ids, "canvas.block_ids", False),
        ):
            self._validate_revision_matrix(
                mutable_positions,
                tensor,
                name,
                boolean=boolean,
            )
        if remask_counts.is_floating_point() or remask_counts.is_complex():
            raise TypeError("remask_counts must use an integer dtype.")
        if last_remask_steps.is_floating_point() or last_remask_steps.is_complex():
            raise TypeError("last_remask_steps must use an integer dtype.")
        if torch.any(remask_counts < 0):
            raise ValueError("remask_counts cannot be negative.")
        if torch.any(last_remask_steps > step):
            raise ValueError("last_remask_steps cannot refer to a future step.")
        device = mutable_positions.device
        masked = masked_positions.to(device=device)
        counts = remask_counts.to(device=device)
        last_steps = last_remask_steps.to(device=device)
        block_ids = canvas.block_ids.to(device=device)
        closed_tails = mutable_positions & ~canvas.attention_mask.to(
            device=device,
            dtype=torch.bool,
        )
        total_counts = mutable_positions.sum(dim=1, dtype=torch.long)
        resolved_counts = total_counts - (masked & mutable_positions).sum(
            dim=1,
            dtype=torch.long,
        )
        targets = self.target_visible_counts(total_counts, step=step)
        progress_slack = (resolved_counts - targets).clamp_min(0)
        configured_budget = torch.full_like(
            progress_slack,
            self.config.revision_token_budget_per_step,
        )
        available_budget = torch.minimum(progress_slack, configured_budget)

        if len(candidates.overall_reasoning_inadequacy) != mutable_positions.shape[0]:
            raise ValueError(
                "overall_reasoning_inadequacy must match the canvas batch size."
            )
        plans: list[_RevisionPlan] = []
        block_id_by_name = {
            name: index for index, name in enumerate(TARGET_BLOCKS, start=1)
        }
        for candidate in candidates.candidates:
            reasons, decision_metrics = self._candidate_reasons(
                candidate,
                candidates.overall_reasoning_inadequacy,
            )
            if not reasons:
                continue
            unit = candidate.unit
            batch_index = unit.batch_index
            if not 0 <= batch_index < mutable_positions.shape[0]:
                raise ValueError("Revision candidate has an invalid batch_index.")
            unit_positions = torch.tensor(
                unit.token_indices,
                dtype=torch.long,
                device=device,
            )
            if unit_positions.numel() == 0:
                continue
            if torch.any(
                (unit_positions < 0) | (unit_positions >= mutable_positions.shape[1])
            ):
                raise ValueError("Revision candidate contains an invalid token index.")
            if not torch.all(mutable_positions[batch_index, unit_positions]):
                raise ValueError("Revision candidate selects a non-mutable position.")

            reopened_tail_indices: tuple[int, ...] = ()
            all_positions = unit_positions
            if unit.scope == "block":
                block_id = block_id_by_name[unit.block_name]
                all_positions = (
                    mutable_positions[batch_index]
                    & block_ids[batch_index].eq(block_id)
                ).nonzero(as_tuple=False).flatten()
                tail_positions = (
                    closed_tails[batch_index]
                    & block_ids[batch_index].eq(block_id)
                ).nonzero(as_tuple=False).flatten()
                if tail_positions.numel() > 0:
                    eos_position = int(tail_positions.min().item()) - 1
                    reopen = tail_positions
                    if (
                        eos_position >= 0
                        and mutable_positions[batch_index, eos_position]
                        and block_ids[batch_index, eos_position] == block_id
                    ):
                        reopen = torch.cat(
                            (
                                torch.tensor([eos_position], device=device),
                                reopen,
                            )
                        )
                    reopened_tail_indices = tuple(
                        int(index) for index in reopen.tolist()
                    )

            revision_indices = tuple(
                int(index) for index in all_positions.sort().values.tolist()
            )
            changed_positions = all_positions[
                ~masked[batch_index, all_positions]
            ]
            if changed_positions.numel() == 0:
                continue
            changed_indices = tuple(
                int(index) for index in changed_positions.sort().values.tolist()
            )
            reliable_discrepancy_only = (
                reasons == ("unexplained_discrepancy",)
                and decision_metrics.g is not None
                and decision_metrics.g
                <= self.config.evidence_thresholds.supported_g_max
                and decision_metrics.u is not None
                and decision_metrics.u
                <= self.config.evidence_thresholds.reliable_u_max
            )
            plans.append(
                _RevisionPlan(
                    decision=SelectedRevision(
                        candidate=candidate,
                        reasons=reasons,
                        metrics=decision_metrics,
                        revision_token_indices=revision_indices,
                        changed_token_indices=changed_indices,
                        reopened_tail_indices=reopened_tail_indices,
                        token_cost=len(changed_indices),
                    ),
                    reliable_discrepancy_only=reliable_discrepancy_only,
                    severity=self._metric_severity(decision_metrics),
                )
            )

        prefer_reasoning_for_batch = {
            plan.decision.candidate.unit.batch_index
            for plan in plans
            if plan.reliable_discrepancy_only
        }

        def sort_key(plan: _RevisionPlan) -> tuple[int, int, int, float, int]:
            unit = plan.decision.candidate.unit
            if (
                unit.block_name == "reasoning"
                and unit.batch_index in prefer_reasoning_for_batch
            ):
                priority = 0
            elif plan.reliable_discrepancy_only:
                priority = 2
            else:
                priority = 1
            scope_priority = 0 if unit.scope == "span" else 1
            return (
                unit.batch_index,
                priority,
                scope_priority,
                -plan.severity,
                plan.decision.candidate.unit_index,
            )

        plans.sort(key=sort_key)
        selected: list[SelectedRevision] = []
        deferred: list[SelectedRevision] = []
        selected_mask = torch.zeros_like(mutable_positions)
        used_costs = torch.zeros_like(available_budget)
        for plan in plans:
            decision = plan.decision
            batch_index = decision.candidate.unit.batch_index
            positions = torch.tensor(
                decision.changed_token_indices,
                dtype=torch.long,
                device=device,
            )
            never_remasked = last_steps[batch_index, positions] < 0
            cooldown_elapsed = (
                step - last_steps[batch_index, positions]
            ) > self.config.remask_cooldown_steps
            history_allows = bool(
                torch.all(
                    (counts[batch_index, positions]
                     < self.config.max_remasks_per_position)
                    & (never_remasked | cooldown_elapsed)
                ).item()
            )
            remaining_budget = int(
                (available_budget[batch_index] - used_costs[batch_index]).item()
            )
            overlaps = bool(selected_mask[batch_index, positions].any().item())
            if (
                not history_allows
                or overlaps
                or decision.token_cost > remaining_budget
            ):
                deferred.append(decision)
                continue
            selected.append(decision)
            selected_mask[batch_index, positions] = True
            used_costs[batch_index] += decision.token_cost

        return RevisionSelection(
            selected=tuple(selected),
            deferred=tuple(deferred),
            token_mask=selected_mask,
            token_costs=used_costs,
            target_visible_counts=targets,
            resolved_after_proposal=resolved_counts,
        )

    def select_remask(
        self,
        keep_scores: torch.Tensor,
        visible_positions: torch.Tensor,
        *,
        step: int,
        remask_counts: torch.Tensor,
        last_remask_steps: torch.Tensor,
        protected_positions: torch.Tensor | None = None,
    ) -> PositionSelection:
        """Select low-scoring visible positions within all revision limits.

        The caller owns ``remask_counts`` and ``last_remask_steps`` and updates
        them after accepting this result. A negative last-remask step means the
        position has never been remasked. Inputs are only read and never edited.
        """
        self._validate_step(step)
        self._validate_matrix(keep_scores, "keep_scores")
        if not keep_scores.is_floating_point():
            raise TypeError("keep_scores must use a floating-point dtype.")
        for tensor, name in (
            (visible_positions, "visible_positions"),
            (remask_counts, "remask_counts"),
            (last_remask_steps, "last_remask_steps"),
        ):
            self._validate_same_shape(keep_scores, tensor, name)
        if remask_counts.is_floating_point() or remask_counts.is_complex():
            raise TypeError("remask_counts must use an integer dtype.")
        if last_remask_steps.is_floating_point() or last_remask_steps.is_complex():
            raise TypeError("last_remask_steps must use an integer dtype.")
        if torch.any(remask_counts < 0):
            raise ValueError("remask_counts cannot be negative.")
        if torch.any(last_remask_steps > step):
            raise ValueError("last_remask_steps cannot refer to a future step.")
        if protected_positions is not None:
            self._validate_same_shape(
                keep_scores,
                protected_positions,
                "protected_positions",
            )

        disabled = (
            self.config.remask_score_threshold is None
            or self.config.remask_budget_per_step == 0
            or self.config.max_remasks_per_position == 0
        )
        if disabled:
            return PositionSelection.from_mask(
                torch.zeros_like(keep_scores, dtype=torch.bool)
            )

        visible = visible_positions.to(device=keep_scores.device, dtype=torch.bool)
        counts = remask_counts.to(device=keep_scores.device)
        last_steps = last_remask_steps.to(device=keep_scores.device)
        never_remasked = last_steps < 0
        cooldown_elapsed = (step - last_steps) > self.config.remask_cooldown_steps
        candidates = (
            visible
            & torch.isfinite(keep_scores)
            & (keep_scores < self.config.remask_score_threshold)
            & (counts < self.config.max_remasks_per_position)
            & (never_remasked | cooldown_elapsed)
        )
        if protected_positions is not None:
            protected = protected_positions.to(
                device=keep_scores.device,
                dtype=torch.bool,
            )
            candidates &= ~protected

        budgets = torch.full(
            (keep_scores.shape[0],),
            self.config.remask_budget_per_step,
            dtype=torch.long,
            device=keep_scores.device,
        )
        return self._select_by_score(
            keep_scores,
            candidates,
            budgets,
            largest=False,
        )
