"""Batch collation for DiffuMER training, loss evaluation, and generation."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import torch

from diffumer.model.canvas import CanvasBuilder, VerificationUnitBatch

from .masking import (
    MaskingConfig,
    VerificationDraftMaskingConfig,
    construct_verification_draft,
    corrupt_canvas,
)
from .repair import build_repair_batch
from .schema import (
    TARGET_BLOCKS,
    VERIFICATION_DISCREPANCIES,
    VERIFICATION_RELATIONS,
)


_VERIFICATION_CLASS_IDS: dict[str, dict[str, int]] = {
    "grounding": {
        "supported": 0,
        "contradicted": 1,
        "undetermined": 2,
    },
    "adequacy": {
        "adequate": 0,
        "inadequate": 1,
        "undetermined": 2,
    },
    "relation": {
        "compatible": 0,
        "conflicting": 1,
        "undetermined": 2,
    },
    "discrepancy": {
        "aligned": 0,
        "discrepant": 1,
        "undetermined": 2,
    },
}

_DISCREPANCY_BLOCKS = {
    "visual_audio": ("visual_evidence", "audio_evidence"),
    "visual_text": ("visual_evidence", "text_evidence"),
    "audio_text": ("audio_evidence", "text_evidence"),
}


class DiffuMERDataCollator:
    """Convert ``DiffuMERDataset`` samples into one model-ready batch.

    Training and loss-evaluation flow:

        dataset samples
            -> gather/pad multimodal conditions
            -> encode clean E_v/E_a/E_t/R/Y canvas S_0
            -> corrupt supervised canvas tokens to S_t
            -> return model inputs plus diffusion metadata

    Generation always starts from a fully masked canvas, even when samples
    have gold targets. Targets are returned separately as ``references`` in
    every mode; generation references may include ``None`` entries.

    ``canvas_builder`` should normally be ``model.canvas_builder`` so tokenizer,
    special-token ids, and canvas layout exactly match the model.
    """

    def __init__(
        self,
        canvas_builder: CanvasBuilder,
        *,
        image_processor: Any | None = None,
        masking_config: MaskingConfig | None = None,
        verification_masking_config: VerificationDraftMaskingConfig | None = None,
        enable_repair: bool = False,
        mode: Literal["train", "loss_eval", "generate"] = "train",
    ) -> None:
        if mode not in {"train", "loss_eval", "generate"}:
            raise ValueError(
                "mode must be 'train', 'loss_eval', or 'generate'; "
                f"got {mode!r}."
            )
        self.canvas_builder = canvas_builder
        self.image_processor = image_processor
        self.masking_config = masking_config or MaskingConfig()
        self.verification_masking_config = (
            verification_masking_config or VerificationDraftMaskingConfig()
        )
        self.enable_repair = enable_repair
        self.mode = mode

    def _process_video_frames(
        self,
        value: Any,
    ) -> torch.Tensor | None:
        """Accept already processed tensors or process a list of PIL frames."""
        if value is None:
            return None

        if isinstance(value, torch.Tensor):
            return value

        if isinstance(value, Sequence) and not isinstance(
            value,
            (str, bytes),
        ):
            frames = list(value)
            if not frames:
                return None
        else:
            raise TypeError(
                "video_frames must be a tensor, a sequence of PIL images, "
                "or None."
            )

        if self.image_processor is None:
            raise TypeError(
                "Received unprocessed video frames but no image_processor was "
                "provided. Pass model.image_processor to DiffuMERDataCollator "
                "or preprocess frames inside DiffuMERDataset."
            )

        if hasattr(self.image_processor, "preprocess"):
            processed = self.image_processor.preprocess(
                frames,
                return_tensors="pt",
            )
        else:
            try:
                processed = self.image_processor(
                    images=frames,
                    return_tensors="pt",
                )
            except TypeError:
                processed = self.image_processor(frames)

        if isinstance(processed, Mapping):
            if "pixel_values" not in processed:
                raise KeyError(
                    "image_processor returned a mapping without pixel_values."
                )
            processed = processed["pixel_values"]
        elif hasattr(processed, "pixel_values"):
            processed = processed.pixel_values

        if not isinstance(processed, torch.Tensor):
            raise TypeError(
                "image_processor must return a tensor or an object containing "
                "pixel_values."
            )

        return processed

    @staticmethod
    def _collate_audio(
        samples: Sequence[Mapping[str, Any]],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Pad variable-length HuBERT features along their time dimension."""
        features_per_sample = [
            sample.get("audio_features")
            for sample in samples
        ]

        present_features = [
            features
            for features in features_per_sample
            if features is not None
        ]

        if not present_features:
            return None, None

        for features in present_features:
            if not isinstance(features, torch.Tensor):
                raise TypeError("audio_features must be torch.Tensor or None.")
            if features.ndim != 2:
                raise ValueError(
                    "Each audio_features tensor must have shape [time, dim], "
                    f"got {tuple(features.shape)}."
                )

        feature_dim = present_features[0].shape[-1]
        dtype = present_features[0].dtype

        for features in present_features:
            if features.shape[-1] != feature_dim:
                raise ValueError(
                    "All audio features in a batch must share the same feature "
                    f"dimension; expected {feature_dim}, got "
                    f"{features.shape[-1]}."
                )

        batch_size = len(samples)
        max_length = max(
            features.shape[0]
            for features in present_features
        )

        audio_features = torch.zeros(
            (batch_size, max_length, feature_dim),
            dtype=dtype,
        )
        audio_attention_mask = torch.zeros(
            (batch_size, max_length),
            dtype=torch.bool,
        )

        for batch_index, sample in enumerate(samples):
            features = sample.get("audio_features")
            if features is None:
                continue

            length = features.shape[0]
            audio_features[batch_index, :length] = features

            sample_mask = sample.get("audio_attention_mask")

            if sample_mask is None:
                audio_attention_mask[batch_index, :length] = True
                continue

            if not isinstance(sample_mask, torch.Tensor):
                sample_mask = torch.as_tensor(sample_mask)

            sample_mask = sample_mask.squeeze().to(torch.bool)

            if (
                sample_mask.ndim != 1
                or sample_mask.shape[0] != length
            ):
                raise ValueError(
                    "audio_attention_mask must have shape [time] matching "
                    f"audio_features; got {tuple(sample_mask.shape)} for "
                    f"length={length}."
                )

            audio_attention_mask[batch_index, :length] = sample_mask

        return audio_features, audio_attention_mask

    @staticmethod
    def _collect_targets(
        samples: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, str | None] | None]:
        targets: list[Mapping[str, str | None] | None] = []

        for sample in samples:
            target = sample.get("target")

            if target is not None and not isinstance(target, Mapping):
                raise TypeError(
                    "sample['target'] must be a mapping or None, got "
                    f"{type(target).__name__}."
                )

            targets.append(target)

        return targets

    @staticmethod
    def _verification_class_id(task: str, value: Any) -> int:
        if isinstance(value, bool):
            raise TypeError(f"{task} labels must be class names or integer IDs.")
        if isinstance(value, int):
            if value not in {0, 1, 2}:
                raise ValueError(f"{task} integer labels must be 0, 1, or 2.")
            return value
        if not isinstance(value, str):
            raise TypeError(f"{task} labels must be strings or integer IDs.")
        normalized = value.strip().lower()
        try:
            return _VERIFICATION_CLASS_IDS[task][normalized]
        except KeyError as exc:
            expected = sorted(_VERIFICATION_CLASS_IDS[task])
            raise ValueError(
                f"Unsupported {task} label {value!r}; expected {expected}."
            ) from exc

    @staticmethod
    def _unit_signature(unit: Any) -> tuple[int, str, str, tuple[int, ...]]:
        return (
            int(unit.batch_index),
            str(unit.block_name),
            str(unit.scope),
            tuple(int(index) for index in unit.token_indices),
        )

    @staticmethod
    def _draft_has_text(
        draft: Mapping[str, str | None],
        block_name: str,
    ) -> bool:
        value = draft.get(block_name)
        return isinstance(value, str) and bool(value.strip())

    def _build_verification_batch(
        self,
        samples: Sequence[Mapping[str, Any]],
    ) -> tuple[
        Any | None,
        VerificationUnitBatch | None,
        dict[str, torch.Tensor] | None,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """Encode annotated drafts and align labels to verifier-head outputs.

        Unit labels are looked up only in ``verification_annotations`` attached
        to the same sample draft. The clean target is intentionally not an
        argument to this method, making token/gold equality unavailable as a
        source of semantic supervision.
        """
        drafts: list[Mapping[str, str | None] | None] = []
        annotations: list[Mapping[str, Any] | None] = []
        for sample in samples:
            draft = sample.get("verification_draft")
            annotation = sample.get("verification_annotations")
            if (draft is None) != (annotation is None):
                raise ValueError(
                    "verification_draft and verification_annotations must be "
                    "provided together."
                )
            if draft is not None and not isinstance(draft, Mapping):
                raise TypeError("verification_draft must be a mapping or None.")
            if annotation is not None and not isinstance(annotation, Mapping):
                raise TypeError(
                    "verification_annotations must be a mapping or None."
                )
            drafts.append(draft)
            annotations.append(annotation)

        if not any(draft is not None for draft in drafts):
            return None, None, None, None, None

        batch_size = len(samples)
        empty_draft = {name: None for name in TARGET_BLOCKS}
        source_canvas = self.canvas_builder.encode_targets(
            [draft if draft is not None else empty_draft for draft in drafts]
        )
        source_units = self.canvas_builder.build_verification_units(source_canvas)

        selector_lookup: dict[tuple[int, str, str, int], Any] = {}
        selector_counts: dict[tuple[int, str, str], int] = {}
        for unit in source_units.units:
            group = (unit.batch_index, unit.block_name, unit.scope)
            unit_index = selector_counts.get(group, 0)
            selector_counts[group] = unit_index + 1
            selector_lookup[(*group, unit_index)] = unit

        canvas_shape = source_canvas.input_ids.shape
        quality_targets = torch.full(canvas_shape, -100.0, dtype=torch.float32)
        quality_valid = torch.zeros(canvas_shape, dtype=torch.bool)
        preserve_visible = torch.zeros(canvas_shape, dtype=torch.bool)
        relation_targets = torch.full(
            (batch_size, len(VERIFICATION_RELATIONS)),
            -100,
            dtype=torch.long,
        )
        relation_valid = torch.zeros_like(relation_targets, dtype=torch.bool)
        discrepancy_targets = torch.full(
            (batch_size, len(VERIFICATION_DISCREPANCIES)),
            -100,
            dtype=torch.long,
        )
        discrepancy_valid = torch.zeros_like(
            discrepancy_targets,
            dtype=torch.bool,
        )
        semantic_labels: dict[
            tuple[int, str, str, tuple[int, ...]],
            dict[str, tuple[int, bool]],
        ] = {}

        def preserve_block(batch_index: int, block_name: str) -> None:
            block_id = TARGET_BLOCKS.index(block_name) + 1
            preserve_visible[batch_index] |= (
                source_canvas.block_ids[batch_index].eq(block_id)
                & source_canvas.supervision_mask[batch_index]
            )

        for batch_index, annotation_set in enumerate(annotations):
            if annotation_set is None:
                continue
            draft = drafts[batch_index]
            assert draft is not None
            raw_units = annotation_set.get("units", [])
            if not isinstance(raw_units, Sequence) or isinstance(
                raw_units, (str, bytes)
            ):
                raise TypeError("verification annotations 'units' must be a list.")

            for raw_annotation in raw_units:
                if not isinstance(raw_annotation, Mapping):
                    raise TypeError("Each verification unit annotation must be a mapping.")
                try:
                    block_name = str(raw_annotation["block_name"])
                    scope = str(raw_annotation["scope"])
                    unit_index = int(raw_annotation["unit_index"])
                except KeyError as exc:
                    raise KeyError(
                        "Verification unit annotations require block_name, "
                        "scope, and unit_index."
                    ) from exc
                selector = (batch_index, block_name, scope, unit_index)
                unit = selector_lookup.get(selector)
                if unit is None:
                    raise ValueError(
                        "Verification annotation does not match a unit in its "
                        f"draft: {selector[1:]}."
                    )
                signature = self._unit_signature(unit)
                indices = list(unit.token_indices)
                preserve_visible[batch_index, indices] = True

                expected_text = raw_annotation.get("text")
                if expected_text is not None:
                    if not isinstance(expected_text, str):
                        raise TypeError("verification unit text must be a string.")
                    actual_text = self.canvas_builder.tokenizer.decode(
                        source_canvas.input_ids[batch_index, indices].tolist(),
                        skip_special_tokens=True,
                    ).strip()
                    if actual_text != expected_text.strip():
                        raise ValueError(
                            "Verification annotation text does not match the "
                            f"scored draft unit: {expected_text!r} != {actual_text!r}."
                        )

                quality = raw_annotation.get("quality")
                if quality is not None:
                    if isinstance(quality, bool):
                        values = [float(quality)] * len(indices)
                    elif isinstance(quality, Sequence) and not isinstance(
                        quality, (str, bytes)
                    ):
                        if len(quality) != len(indices):
                            raise ValueError(
                                "Per-token quality annotations must match the "
                                "selected verification unit length."
                            )
                        if not all(isinstance(value, bool) for value in quality):
                            raise TypeError(
                                "Per-token quality annotations must be booleans."
                            )
                        values = [float(value) for value in quality]
                    else:
                        raise TypeError(
                            "quality must be a boolean or a boolean list."
                        )
                    value_tensor = torch.tensor(values, dtype=torch.float32)
                    already_valid = quality_valid[batch_index, indices]
                    if torch.any(
                        already_valid
                        & quality_targets[batch_index, indices].ne(value_tensor)
                    ):
                        raise ValueError(
                            "Overlapping verification units contain conflicting "
                            "token quality annotations."
                        )
                    quality_targets[batch_index, indices] = value_tensor
                    quality_valid[batch_index, indices] = True

                for task in ("grounding", "adequacy"):
                    label = raw_annotation.get(task)
                    if label is None:
                        continue
                    # Semantic labels were authored for this complete draft
                    # unit. Keep its block closure and surrounding unit layout
                    # stable if optional verifier masking is enabled.
                    preserve_block(batch_index, block_name)
                    task_labels = semantic_labels.setdefault(signature, {})
                    task_labels[task] = (
                        self._verification_class_id(task, label),
                        bool(unit.assessable),
                    )

            raw_relations = annotation_set.get("relation", {})
            if not isinstance(raw_relations, Mapping):
                raise TypeError("verification relation annotations must be a mapping.")
            unknown = set(raw_relations) - set(VERIFICATION_RELATIONS)
            if unknown:
                raise ValueError(f"Unsupported relation annotation keys: {sorted(unknown)}.")
            for relation_index, left_block in enumerate(VERIFICATION_RELATIONS):
                label = raw_relations.get(left_block)
                if label is None:
                    continue
                if not (
                    self._draft_has_text(draft, left_block)
                    and self._draft_has_text(draft, "emotion")
                ):
                    raise ValueError(
                        f"Relation label {left_block!r} requires both draft endpoints."
                    )
                relation_targets[batch_index, relation_index] = (
                    self._verification_class_id("relation", label)
                )
                relation_valid[batch_index, relation_index] = True
                preserve_block(batch_index, left_block)
                preserve_block(batch_index, "emotion")

            raw_discrepancies = annotation_set.get("discrepancy", {})
            if not isinstance(raw_discrepancies, Mapping):
                raise TypeError(
                    "verification discrepancy annotations must be a mapping."
                )
            unknown = set(raw_discrepancies) - set(VERIFICATION_DISCREPANCIES)
            if unknown:
                raise ValueError(
                    f"Unsupported discrepancy annotation keys: {sorted(unknown)}."
                )
            for discrepancy_index, pair_name in enumerate(
                VERIFICATION_DISCREPANCIES
            ):
                label = raw_discrepancies.get(pair_name)
                if label is None:
                    continue
                left_block, right_block = _DISCREPANCY_BLOCKS[pair_name]
                if not (
                    self._draft_has_text(draft, left_block)
                    and self._draft_has_text(draft, right_block)
                ):
                    raise ValueError(
                        f"Discrepancy label {pair_name!r} requires both draft endpoints."
                    )
                discrepancy_targets[batch_index, discrepancy_index] = (
                    self._verification_class_id("discrepancy", label)
                )
                discrepancy_valid[batch_index, discrepancy_index] = True
                preserve_block(batch_index, left_block)
                preserve_block(batch_index, right_block)

        draft_result = construct_verification_draft(
            source_canvas,
            mask_token_id=self.canvas_builder.token_ids.mask,
            preserve_visible_mask=preserve_visible,
            config=self.verification_masking_config,
        )
        verification_canvas = draft_result.canvas
        verification_units = self.canvas_builder.build_verification_units(
            verification_canvas
        )

        grounding_targets: list[int] = []
        grounding_valid: list[bool] = []
        adequacy_targets: list[int] = []
        adequacy_valid: list[bool] = []
        seen_semantic_signatures: set[
            tuple[int, str, str, tuple[int, ...]]
        ] = set()
        for unit in verification_units.units:
            signature = self._unit_signature(unit)
            task_labels = semantic_labels.get(signature, {})
            if unit.block_name.endswith("_evidence") and unit.scope == "span":
                label, valid = task_labels.get("grounding", (-100, False))
                grounding_targets.append(label)
                grounding_valid.append(valid and bool(unit.assessable))
                if "grounding" in task_labels:
                    seen_semantic_signatures.add(signature)
            if unit.block_name == "reasoning":
                label, valid = task_labels.get("adequacy", (-100, False))
                adequacy_targets.append(label)
                adequacy_valid.append(valid and bool(unit.assessable))
                if "adequacy" in task_labels:
                    seen_semantic_signatures.add(signature)

        expected_semantic_signatures = {
            signature
            for signature, labels in semantic_labels.items()
            if labels
        }
        if not expected_semantic_signatures.issubset(seen_semantic_signatures):
            raise RuntimeError(
                "Verification masking changed an independently annotated unit."
            )

        targets = {
            "quality": quality_targets,
            "grounding": torch.tensor(grounding_targets, dtype=torch.long),
            "adequacy": torch.tensor(adequacy_targets, dtype=torch.long),
            "relation": relation_targets,
            "discrepancy": discrepancy_targets,
        }
        valid_masks = {
            "quality": quality_valid,
            "grounding": torch.tensor(grounding_valid, dtype=torch.bool),
            "adequacy": torch.tensor(adequacy_valid, dtype=torch.bool),
            "relation": relation_valid,
            "discrepancy": discrepancy_valid,
        }
        return (
            verification_canvas,
            verification_units,
            targets,
            valid_masks,
            draft_result.hidden_mask,
        )

    def __call__(
        self,
        samples: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch.")

        # Keep video samples as a list because different examples may contain
        # different numbers of frames. DiffuMERModel already supports this form.
        video_frames_list = [
            self._process_video_frames(
                sample.get("video_frames")
            )
            for sample in samples
        ]

        video_frames: list[torch.Tensor | None] | None = (
            None
            if all(
                frames is None
                for frames in video_frames_list
            )
            else video_frames_list
        )

        audio_features, audio_attention_mask = self._collate_audio(
            samples
        )

        transcripts = [
            str(sample.get("transcript") or "")
            for sample in samples
        ]

        targets = self._collect_targets(samples)

        timesteps: torch.Tensor | None = None
        mask_probabilities: torch.Tensor | None = None
        corruption_mask: torch.Tensor | None = None
        verification_canvas = None
        verification_units = None
        verification_targets = None
        verification_supervision_mask = None
        verification_hidden_mask = None
        repair_fields = {}

        if self.mode == "generate":
            canvas = self.canvas_builder.build_masked(len(samples))
        else:
            if any(target is None for target in targets):
                missing = [
                    str(samples[index].get("sample_id", index))
                    for index, target in enumerate(targets)
                    if target is None
                ]
                raise ValueError(
                    f"mode={self.mode!r} requires targets for every sample; "
                    "missing target "
                    f"for {missing[:5]}."
                )

            clean_canvas = self.canvas_builder.encode_targets(
                [
                    target
                    for target in targets
                    if target is not None
                ]
            )

            masking_result = corrupt_canvas(
                clean_canvas,
                mask_token_id=self.canvas_builder.token_ids.mask,
                config=self.masking_config,
            )

            canvas = masking_result.canvas
            timesteps = masking_result.timesteps
            mask_probabilities = masking_result.mask_probabilities
            corruption_mask = masking_result.corruption_mask

            if self.enable_repair:
                repair_canvas, repair_mask = build_repair_batch(self.canvas_builder, samples)
                repair_fields = {"repair_canvas": repair_canvas, "repair_mask": repair_mask}

            (
                verification_canvas,
                verification_units,
                verification_targets,
                verification_supervision_mask,
                verification_hidden_mask,
            ) = self._build_verification_batch(samples)

        # Only AVT inputs and the current canvas are passed to the model.
        # Diffusion metadata belongs to the loss; references belong to metrics.
        return {
            "canvas": canvas,
            "video_frames": video_frames,
            "audio_features": audio_features,
            "audio_attention_mask": audio_attention_mask,
            "transcripts": transcripts,
            "timesteps": timesteps,
            "mask_probabilities": mask_probabilities,
            "corruption_mask": corruption_mask,
            "verification_canvas": verification_canvas,
            "verification_units": verification_units,
            "verification_targets": verification_targets,
            "verification_supervision_mask": verification_supervision_mask,
            "verification_hidden_mask": verification_hidden_mask,
            **repair_fields,
            "references": targets,
            "sample_ids": [
                str(sample.get("sample_id", index))
                for index, sample in enumerate(samples)
            ],
            "datasets": [
                str(sample.get("dataset", ""))
                for sample in samples
            ],
            "splits": [sample.get("split") for sample in samples],
            "frame_timestamps": [
                sample.get("frame_timestamps")
                for sample in samples
            ],
            "metadata": [
                sample.get("metadata", {})
                for sample in samples
            ],
        }
