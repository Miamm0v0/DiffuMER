"""LLaDA-V conditioning and a forward pass over an already-corrupted canvas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


MASK_TOKEN = "<|mdm_mask|>"
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
AUDIO_FEATURE_DEFAULTS = {
    "model_name_or_path": "facebook/hubert-base-ls960",
    "layer": -1,
    "sample_rate": 16000,
}


@dataclass(slots=True)
class ConditionBatch:
    embeddings: torch.Tensor
    attention_mask: torch.Tensor


class MoodHeistModel(nn.Module):
    """Use base-vocabulary text, visual features and HuBERT audio latents."""

    def __init__(
        self,
        llada_v: nn.Module,
        tokenizer: Any,
        vision_processor: Any,
        audio_adapter: nn.Module | None,
        settings: dict[str, Any],
    ) -> None:
        super().__init__()
        self.llada_v = llada_v
        self.tokenizer = tokenizer
        self.vision_processor = vision_processor
        self.audio_adapter = audio_adapter
        self.settings = settings

        vocabulary = tokenizer.get_vocab()
        if MASK_TOKEN not in vocabulary or tokenizer.eos_token_id is None:
            raise ValueError("LLaDA tokenizer must define its diffusion mask and end token.")
        self.mask_token_id = int(vocabulary[MASK_TOKEN])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if self.mask_token_id in (tokenizer.pad_token_id, tokenizer.eos_token_id):
            raise ValueError("The diffusion mask needs a distinct token ID.")
        self.checkpoint_metadata = {
            **settings,
            "tokenizer_vocabulary_hash": hashlib.sha256(
                json.dumps(vocabulary, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "mask_token_id": self.mask_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        self.inherited_state_keys: set[str] = set()
        self.inherited_vocab_indices: dict[str, torch.Tensor] = {}

    @property
    def base(self) -> nn.Module:
        return self.llada_v.get_base_model()

    @property
    def device(self) -> torch.device:
        return self.base.get_input_embeddings().weight.device

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], workspace_root: Path
    ) -> MoodHeistModel:
        options = dict(config)
        model_name = str(options.pop("model_name_or_path", "GSAI-ML/LLaDA-V"))
        revision = options.pop("revision", None)
        device = torch.device(options.pop("device", "cuda"))
        dtype_name = options.pop("dtype", "bfloat16")
        if dtype_name not in DTYPES:
            raise ValueError(f"Unsupported model dtype {dtype_name!r}.")
        dtype = DTYPES[dtype_name]
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The selected CUDA device is not available.")
        rank = int(options.pop("lora_rank", 16))
        alpha = int(options.pop("lora_alpha", 32))
        dropout = float(options.pop("lora_dropout", 0.0))
        raw_targets = options.pop("lora_targets", LORA_TARGETS)
        if isinstance(raw_targets, str):
            raise ValueError("model.lora_targets must be a list of module names.")
        targets = tuple(raw_targets)
        visual_trainable = bool(options.pop("train_visual_projector", True))
        enable_audio = bool(options.pop("enable_audio", True))
        audio_kwargs = dict(options.pop("audio", {}))
        audio_feature_config = {
            name: audio_kwargs.pop(name, default)
            for name, default in AUDIO_FEATURE_DEFAULTS.items()
        }
        video_frames = int(options.pop("num_video_frames", 8))
        max_text = int(options.pop("max_text_tokens", 1024))
        max_context = options.pop("max_context_tokens", None)
        max_visual = int(options.pop("max_visual_tokens", 1024))
        if options:
            raise ValueError(f"Unknown model options: {sorted(options)}.")
        if min(rank, alpha, video_frames, max_text, max_visual) < 1 or not 0 <= dropout < 1:
            raise ValueError("LoRA settings and input token/frame limits must be valid.")
        if not targets or len(set(targets)) != len(targets):
            raise ValueError("Choose at least one distinct LoRA target.")

        llada_source = workspace_root / "third_party" / "LLaDA-V" / "train"
        if not (llada_source / "llava").is_dir():
            raise FileNotFoundError(f"LLaDA-V checkout is missing at {llada_source}.")
        if str(llada_source) not in sys.path:
            sys.path.insert(0, str(llada_source))
        from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
        from llava.model.language_model.llava_llada import LlavaLLaDAConfig, LlavaLLaDAModelLM
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer

        backbone_config = LlavaLLaDAConfig.from_pretrained(model_name, revision=revision)
        resolved_revision = getattr(backbone_config, "_commit_hash", None) or revision
        if getattr(backbone_config, "pretraining_tp", 1) != 1:
            raise ValueError("LoRA training requires pretraining_tp=1 in the LLaDA-V config.")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=resolved_revision, use_fast=False
        )
        backbone = LlavaLLaDAModelLM.from_pretrained(
            model_name,
            revision=resolved_revision,
            config=backbone_config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        if getattr(backbone_config, "mm_use_im_patch_token", True):
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if getattr(backbone_config, "mm_use_im_start_end", False):
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        needed = max(tokenizer.get_vocab().values()) + 1
        if needed > backbone.get_input_embeddings().num_embeddings:
            backbone.resize_token_embeddings(needed)
        vision_tower = backbone.get_vision_tower()
        if vision_tower is None:
            raise ValueError("Use a LLaDA-V checkpoint with a vision tower.")
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        backbone.to(device=device, dtype=dtype).requires_grad_(False)
        vision_tower.eval()
        target_modules = []
        matched_targets = set()
        for name, module in backbone.get_model().named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if name.startswith("layers.") and isinstance(module, nn.Linear) and leaf in targets:
                target_modules.append(f"model.{name}")
                matched_targets.add(leaf)
        if missing := set(targets) - matched_targets:
            raise ValueError(f"LLaDA language layers lack LoRA targets: {sorted(missing)}.")
        llada_v = get_peft_model(
            backbone,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                bias="none",
            ),
        )
        if visual_trainable:
            backbone.get_model().mm_projector.requires_grad_(True)
        resolved_context = int(
            max_context if max_context is not None
            else getattr(backbone_config, "max_position_embeddings", 2048)
        )
        if resolved_context < 1:
            raise ValueError("model.max_context_tokens must be positive.")

        adapter = None
        if enable_audio:
            workspace_path = str(workspace_root.resolve())
            if workspace_path not in sys.path:
                sys.path.insert(0, workspace_path)
            from common.audio_adapter import AudioAdapter

            adapter = AudioAdapter.from_llada_config(backbone_config, **audio_kwargs)
            adapter.to(device=device, dtype=dtype)

        settings = {
            "model_name_or_path": model_name,
            "revision": resolved_revision,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "lora_targets": sorted(targets),
            "audio": None if adapter is None else {
                "features": audio_feature_config,
                "hubert_hidden_size": adapter.hubert_hidden_size,
                "llada_hidden_size": adapter.llada_hidden_size,
                "num_audio_latents": adapter.num_audio_latents,
                "num_attention_heads": adapter.temporal_resampler.num_heads,
                "projector_hidden_size": (
                    adapter.projector[0].out_features if len(adapter.projector) > 1
                    else adapter.llada_hidden_size
                ),
                "num_layers": sum(isinstance(layer, nn.Linear) for layer in adapter.projector),
                "dropout": adapter.temporal_resampler.dropout,
                "add_modality_embedding": adapter.audio_embedding is not None,
                "initializer_range": adapter.initializer_range,
            },
            "num_video_frames": video_frames,
            "max_text_tokens": max_text,
            "max_context_tokens": resolved_context,
            "max_visual_tokens": max_visual,
        }
        return cls(llada_v, tokenizer, vision_tower.image_processor, adapter, settings)

    def train(self, mode: bool = True) -> MoodHeistModel:
        super().train(mode)
        self.base.get_vision_tower().eval()
        return self

    def _text_embeddings(self, text: str, limit: int | None = None) -> torch.Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if limit is not None:
            ids = ids[:limit]
        tokens = torch.tensor(ids, device=self.device, dtype=torch.long)
        return self.base.get_input_embeddings()(tokens)

    def _visual_embeddings(self, inputs: Mapping[str, Any]) -> torch.Tensor:
        from PIL import Image

        image_path = inputs.get("image_path")
        video_path = inputs.get("video_path")
        frame_paths = inputs.get("frame_paths")
        if video_path and image_path or image_path and frame_paths:
            raise ValueError("A sample must select either an image or a video sequence.")
        count = self.settings["num_video_frames"]
        if frame_paths or image_path:
            paths = frame_paths if frame_paths else [image_path]
            names = [paths[i] for i in _frame_indices(len(paths), count)]
            frames = []
            for name in names:
                with Image.open(name) as image:
                    frames.append(image.convert("RGB"))
        else:
            from decord import VideoReader, cpu

            reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
            indices = _frame_indices(len(reader), count)
            frames = [Image.fromarray(frame).convert("RGB") for frame in reader.get_batch(indices).asnumpy()]
        pixels = self.vision_processor.preprocess(frames, return_tensors="pt")["pixel_values"]
        tower_weight = next(self.base.get_vision_tower().parameters())
        pixels = pixels.to(device=tower_weight.device, dtype=tower_weight.dtype)
        features = self.base.encode_images(pixels)
        stride = int(getattr(self.base.config, "mm_spatial_pool_stride", 1))
        if not image_path and stride > 1:
            features = self.base.get_2dPool(features, stride=stride)
        features = features.flatten(0, 1)
        limit = self.settings["max_visual_tokens"]
        if features.shape[0] > limit:
            features = F.adaptive_avg_pool1d(features.T.unsqueeze(0), limit).squeeze(0).T
        return features

    def _audio_embeddings(self, feature_path: str) -> torch.Tensor:
        payload = torch.load(feature_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("features"), torch.Tensor):
            raise ValueError(f"Expected a HuBERT feature mapping in {feature_path!r}.")
        expected = self.settings["audio"]["features"]
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Audio feature metadata {key!r} differs in {feature_path!r}.")
        features = payload["features"]
        mask = payload.get("attention_mask")
        if features.ndim != 2 or not features.shape[0]:
            raise ValueError(f"Expected nonempty [frames, hidden] features in {feature_path!r}.")
        audio_weight = next(self.audio_adapter.parameters())
        features = features.to(device=audio_weight.device, dtype=audio_weight.dtype)
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.shape != features.shape[:1]:
                raise ValueError(f"Audio attention mask has the wrong shape in {feature_path!r}.")
            if not mask.bool().any():
                raise ValueError(f"Audio attention mask contains no frames in {feature_path!r}.")
            mask = mask.to(device=audio_weight.device, dtype=torch.bool)
        return self.audio_adapter(features, audio_attention_mask=mask)

    def encode_conditions(self, samples: Sequence[Mapping[str, Any]]) -> ConditionBatch:
        if not samples:
            raise ValueError("A batch must contain at least one sample.")
        sequences = []
        embed_weight = self.base.get_input_embeddings().weight
        for sample in samples:
            inputs = sample["inputs"]
            parts = []
            if inputs.get("image_path") or inputs.get("video_path") or inputs.get("frame_paths"):
                parts += [self._text_embeddings("Visual input:\n"), self._visual_embeddings(inputs)]
            if self.audio_adapter is not None:
                feature_path = inputs.get("audio_feature_path")
                if feature_path:
                    parts += [self._text_embeddings("\nAudio input:\n"), self._audio_embeddings(feature_path)]
                elif inputs.get("audio_path"):
                    raise ValueError(
                        f"{sample.get('sample_id')!r} has audio without features. "
                        "Run tools/extract_audio_features.py on the manifest."
                    )
            if text := inputs.get("text"):
                parts.append(self._text_embeddings(f"\n{text}", self.settings["max_text_tokens"]))
            parts.append(self._text_embeddings("\nAnswer:\n"))
            sequences.append(torch.cat([part.to(embed_weight) for part in parts], dim=0))
        embeddings = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(seq) for seq in sequences], device=self.device)
        attention_mask = torch.arange(embeddings.shape[1], device=self.device) < lengths[:, None]
        return ConditionBatch(embeddings, attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        conditions: ConditionBatch,
    ) -> torch.Tensor:
        canvas_embeddings = self.base.get_input_embeddings()(input_ids.to(self.device))
        prefix_length = conditions.embeddings.shape[1]
        inputs_embeds = torch.cat((conditions.embeddings, canvas_embeddings), dim=1)
        attention = torch.cat(
            (conditions.attention_mask, attention_mask.to(self.device, dtype=torch.bool)), dim=1
        )
        if inputs_embeds.shape[1] > self.settings["max_context_tokens"]:
            raise ValueError("Condition and canvas together exceed model.max_context_tokens.")
        positions = attention.long().cumsum(dim=1).sub(1).clamp_min(0)
        positions.masked_fill_(~attention, 0)
        hidden = self.base.get_model()(
            inputs_embeds=inputs_embeds,
            attention_mask=attention,
            position_ids=positions,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        # The public LLaDA-V training forward would random-mask the canvas again.
        return self.base.lm_head(hidden[:, prefix_length:])


def _frame_indices(total: int, limit: int) -> list[int]:
    if total < 1:
        raise ValueError("A video must contain at least one decodable frame.")
    count = min(total, limit)
    if count == 1:
        return [(total - 1) // 2]
    return [(i * (total - 1)) // (count - 1) for i in range(count)]
