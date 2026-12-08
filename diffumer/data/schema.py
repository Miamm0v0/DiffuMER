# diffumer/data/schema.py
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping


Split = Literal["train", "val", "test"]

TARGET_BLOCKS = (
    "visual_evidence",   # E_v
    "audio_evidence",    # E_a
    "text_evidence",     # E_t
    "reasoning",         # R
    "emotion",           # Y
)

VERIFICATION_RELATIONS = (
    "visual_evidence",
    "audio_evidence",
    "text_evidence",
    "reasoning",
)

VERIFICATION_DISCREPANCIES = (
    "visual_audio",
    "visual_text",
    "audio_text",
)

VerificationScope = Literal["span", "block"]
VerificationLabel = int | str


@dataclass(slots=True)
class MultimodalInput:
    # Visual
    video_path: str | None = None
    frame_paths: list[str] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)

    # Audio
    audio_path: str | None = None
    audio_feature_path: str | None = None

    # Text
    transcript: str = ""
    language: str | None = None

    def available_modalities(self) -> dict[str, bool]:
        return {
            "visual": bool(self.video_path or self.frame_paths),
            "audio": bool(self.audio_path or self.audio_feature_path),
            "text": bool(self.transcript.strip()),
        }

    def validate(self) -> None:
        modalities = self.available_modalities()

        if not any(modalities.values()):
            raise ValueError("Sample contains no available input modality.")

        if (
            self.frame_timestamps
            and len(self.frame_paths) != len(self.frame_timestamps)
        ):
            raise ValueError(
                "frame_paths and frame_timestamps must have the same length."
            )


@dataclass(slots=True)
class EMERTarget:
    visual_evidence: str | None = None
    audio_evidence: str | None = None
    text_evidence: str | None = None
    reasoning: str | None = None
    emotion: str | None = None

    def supervision_mask(self) -> dict[str, bool]:
        """
        True 表示该 block 有人工/可信监督。
        None 表示数据集没有该标注，不应计算该 block 的监督损失。
        """
        return {
            name: getattr(self, name) is not None
            for name in TARGET_BLOCKS
        }

    def has_supervision(self) -> bool:
        return any(self.supervision_mask().values())


@dataclass(slots=True)
class VerificationUnitAnnotation:
    """Independent labels for one unit in a particular verification draft.

    ``unit_index`` is zero-based within one ``(block_name, scope)`` pair.  It
    refers to the units extracted from ``VerificationExample.draft`` rather
    than to the clean generation target.  A scalar quality label is broadcast
    over the unit's visible tokens; a list supplies one label per unit token.
    ``text`` is optional but, when present, lets the collator reject a draft /
    annotation mismatch after tokenization.
    """

    block_name: str
    scope: VerificationScope
    unit_index: int
    quality: bool | list[bool] | None = None
    grounding: VerificationLabel | None = None
    adequacy: VerificationLabel | None = None
    text: str | None = None

    def validate(self) -> None:
        if self.block_name not in TARGET_BLOCKS:
            raise ValueError(
                f"Unsupported verification block: {self.block_name!r}."
            )
        if self.scope not in {"span", "block"}:
            raise ValueError(f"Unsupported verification scope: {self.scope!r}.")
        if self.unit_index < 0:
            raise ValueError("verification unit_index must be non-negative.")
        if self.quality is not None:
            if not isinstance(self.quality, (bool, list)):
                raise TypeError(
                    "quality must be a boolean or a per-token boolean list."
                )
            if isinstance(self.quality, list) and not all(
                isinstance(value, bool) for value in self.quality
            ):
                raise TypeError(
                    "Per-token quality annotations must contain booleans."
                )
        if self.grounding is not None and not (
            self.block_name.endswith("_evidence") and self.scope == "span"
        ):
            raise ValueError(
                "grounding annotations are valid only for Evidence span units."
            )
        if self.adequacy is not None and self.block_name != "reasoning":
            raise ValueError(
                "adequacy annotations are valid only for Reasoning units."
            )


@dataclass(slots=True)
class VerificationAnnotations:
    """Semantic supervision explicitly attached to one draft.

    Relation keys are the left blocks in E-Y/R-Y pairs (Emotion is implicit).
    Discrepancy keys are ``visual_audio``, ``visual_text``, and ``audio_text``.
    Missing keys mean missing annotation, not the ``undetermined`` class.
    """

    units: list[VerificationUnitAnnotation] = field(default_factory=list)
    relation: dict[str, VerificationLabel] = field(default_factory=dict)
    discrepancy: dict[str, VerificationLabel] = field(default_factory=dict)

    def validate(self) -> None:
        selectors: set[tuple[str, str, int]] = set()
        for annotation in self.units:
            annotation.validate()
            selector = (
                annotation.block_name,
                annotation.scope,
                annotation.unit_index,
            )
            if selector in selectors:
                raise ValueError(
                    "Duplicate verification unit annotation for "
                    f"{selector!r}."
                )
            selectors.add(selector)

        unknown_relations = set(self.relation) - set(VERIFICATION_RELATIONS)
        if unknown_relations:
            raise ValueError(
                "Unsupported verification relation keys: "
                f"{sorted(unknown_relations)}."
            )
        unknown_discrepancies = (
            set(self.discrepancy) - set(VERIFICATION_DISCREPANCIES)
        )
        if unknown_discrepancies:
            raise ValueError(
                "Unsupported verification discrepancy keys: "
                f"{sorted(unknown_discrepancies)}."
            )

    def has_supervision(self) -> bool:
        return bool(
            self.relation
            or self.discrepancy
            or any(
                annotation.quality is not None
                or annotation.grounding is not None
                or annotation.adequacy is not None
                for annotation in self.units
            )
        )


@dataclass(slots=True)
class VerificationRepair:
    """An explicit correction for one block of a particular draft."""

    block_name: str
    corrected_text: str
    scope: VerificationScope
    unit_indices: list[int] = field(default_factory=list)

    def validate(self) -> None:
        if self.block_name not in TARGET_BLOCKS:
            raise ValueError(f"Unsupported block {self.block_name!r}.")
        if self.scope not in ("span", "block"):
            raise ValueError(f"Unsupported repair scope {self.scope!r}.")
        if not isinstance(self.corrected_text, str):
            raise TypeError("corrected_text must be a string.")
        if not isinstance(self.unit_indices, list) or any(
            type(index) is not int or index < 0 for index in self.unit_indices
        ):
            raise ValueError("unit_indices must be a list of non-negative integers.")
        if self.scope == "block" and self.unit_indices:
            raise ValueError("Whole-block repairs cannot specify unit_indices.")
        if self.scope == "span" and (
            not self.unit_indices
            or len(self.unit_indices) != len(set(self.unit_indices))
        ):
            raise ValueError("Span repairs require unique unit_indices.")


def parse_verification_repairs(
    values: Any,
    draft: EMERTarget | Mapping[str, str | None] | None,
    *,
    sample_id: str | None = None,
) -> list[VerificationRepair]:
    """Validate correction entries against the draft they refer to."""
    sample = f"Sample {sample_id!r}" if sample_id is not None else "Sample"
    if not isinstance(values, list):
        raise TypeError(f"{sample} verification.repairs must be a list.")

    repairs: list[VerificationRepair] = []
    seen_blocks: set[str] = set()
    for index, value in enumerate(values):
        if isinstance(value, VerificationRepair):
            block_name = value.block_name
        elif isinstance(value, Mapping):
            block_name = value.get("block_name")
        else:
            raise TypeError(f"{sample} repair entry {index} must be an object.")
        try:
            repair = (
                value
                if isinstance(value, VerificationRepair)
                else VerificationRepair(**value)
            )
            repair.validate()
            if repair.block_name in seen_blocks:
                raise ValueError("Only one repair is allowed per block.")
            draft_text = (
                draft.get(repair.block_name)
                if isinstance(draft, Mapping)
                else getattr(draft, repair.block_name, None)
            )
            if not isinstance(draft_text, str) or not draft_text.strip():
                raise ValueError("Repair requires a nonempty original draft block.")
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{sample}, repair block {block_name!r}: {exc}") from exc
        repairs.append(repair)
        seen_blocks.add(repair.block_name)
    return repairs


@dataclass(slots=True)
class VerificationExample:
    """A scored draft and labels authored specifically for that draft."""

    draft: EMERTarget
    annotations: VerificationAnnotations
    repairs: list[VerificationRepair] = field(default_factory=list)

    def validate(self, *, sample_id: str | None = None) -> None:
        if not any(
            isinstance(getattr(self.draft, block_name), str)
            and bool(getattr(self.draft, block_name).strip())
            for block_name in TARGET_BLOCKS
        ):
            raise ValueError("verification draft contains no visible content.")
        self.annotations.validate()
        repairs = parse_verification_repairs(self.repairs, self.draft, sample_id=sample_id)
        if not self.annotations.has_supervision() and not repairs:
            raise ValueError("verification draft contains no independent labels.")


@dataclass(slots=True)
class EMERSample:
    schema_version: str
    sample_id: str
    dataset: str
    split: Split
    inputs: MultimodalInput

    # 测试集可能没有 target
    target: EMERTarget | None = None

    # Optional verifier-stage example. Labels are valid only for this draft.
    verification: VerificationExample | None = None

    # 原始ID、时长、fps、标签空间等非核心信息
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, require_target: bool = False) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be empty.")

        if not self.dataset.strip():
            raise ValueError("dataset must not be empty.")

        if self.split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {self.split}")

        self.inputs.validate()

        if require_target and self.target is None:
            raise ValueError(
                f"Target is required for sample {self.sample_id}."
            )

        if self.target is not None and not self.target.has_supervision():
            raise ValueError(
                f"Target of sample {self.sample_id} has no supervision."
            )

        if self.verification is not None:
            self.verification.validate(sample_id=self.sample_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EMERSample":
        input_data = data.get("inputs", {})
        target_data = data.get("target")
        verification_data = data.get("verification")

        verification: VerificationExample | None = None
        if verification_data is not None:
            if not isinstance(verification_data, dict):
                raise TypeError("verification must be an object or null.")
            draft_data = verification_data.get("draft")
            annotation_data = verification_data.get("annotations")
            if not isinstance(draft_data, dict):
                raise TypeError("verification.draft must be an object.")
            if not isinstance(annotation_data, dict):
                raise TypeError("verification.annotations must be an object.")
            raw_units = annotation_data.get("units", [])
            if not isinstance(raw_units, list):
                raise TypeError("verification.annotations.units must be a list.")
            draft = EMERTarget(**draft_data)
            verification = VerificationExample(
                draft=draft,
                annotations=VerificationAnnotations(
                    units=[
                        VerificationUnitAnnotation(**unit)
                        for unit in raw_units
                    ],
                    relation=dict(annotation_data.get("relation", {})),
                    discrepancy=dict(
                        annotation_data.get("discrepancy", {})
                    ),
                ),
                repairs=parse_verification_repairs(
                    verification_data.get("repairs", []),
                    draft,
                    sample_id=data.get("sample_id"),
                ),
            )

        return cls(
            schema_version=data.get("schema_version", "1.0"),
            sample_id=data["sample_id"],
            dataset=data["dataset"],
            split=data["split"],
            inputs=MultimodalInput(**input_data),
            target=(
                EMERTarget(**target_data)
                if target_data is not None
                else None
            ),
            verification=verification,
            metadata=data.get("metadata", {}),
        )
