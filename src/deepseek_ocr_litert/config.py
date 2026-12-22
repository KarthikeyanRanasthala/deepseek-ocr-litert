"""Configuration for the DeepSeek-OCR VLM family (`Unlimited-SVG`, `DeepSeek-OCR`, `DeepSeek-OCR-2`)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Literal


@dataclasses.dataclass(frozen=True)
class UnlimitedSVGDecoderConfig:
    """Exact DeepSeek-V2 sparse MoE decoder hyperparameters shared across the DeepSeek-OCR family
    (`baidu/Unlimited-SVG`, `deepseek-ai/DeepSeek-OCR`, `deepseek-ai/DeepSeek-OCR-2`).
    """

    vocab_size: int = 129280
    hidden_size: int = 1280
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    head_dim: int = 128
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    use_mla: bool = False
    attention_bias: bool = False
    max_position_embeddings: int = 32768
    export_max_seq_len: int = 8192
    bos_token_id: int = 0
    eos_token_id: int = 1

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts


# Alias reflecting family-wide reuse across Unlimited-SVG, DeepSeek-OCR, and DeepSeek-OCR-2.
DeepSeekOCRDecoderConfig = UnlimitedSVGDecoderConfig


@dataclasses.dataclass(frozen=True)
class DeepEncoderV2Config:
    """Exact DeepEncoderV2 vision hyperparameters verified from `deepseek-ai/DeepSeek-OCR-2`
    (`config.json`, `deepencoderv2.py`, `modeling_deepseekocr2.py`, Apache-2.0).
    """

    image_size: int = 1024
    patch_size: int = 16
    sam_embed_dim: int = 768
    sam_num_layers: int = 12
    sam_num_heads: int = 12
    sam_window_size: int = 14
    sam_global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    sam_out_channels: int = 896
    # Qwen2-0.5B visual causal-flow encoder (replaces CLIP-L-14-224 in DeepEncoderV2)
    qwen2_num_layers: int = 24
    qwen2_hidden_size: int = 896
    qwen2_num_attention_heads: int = 14
    qwen2_num_key_value_heads: int = 2
    qwen2_intermediate_size: int = 4864
    qwen2_rms_norm_eps: float = 1e-6
    qwen2_rope_theta: float = 1_000_000.0
    # Projector -> LLM hidden_size
    projector_out_dim: int = 1280

    @property
    def sam_grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def token_grid(self) -> int:
        return self.sam_grid // 4

    @property
    def num_queries(self) -> int:
        return self.token_grid * self.token_grid

    @property
    def num_vision_tokens(self) -> int:
        # DeepSeek-OCR-2 omits image_newline and appends a single view_seperator token.
        return self.num_queries + 1


@dataclasses.dataclass(frozen=True)
class DeepSeekOCRFamilyProfile:
    """Checkpoint-specific configuration profile for the DeepSeek-OCR VLM family."""

    name: str
    repo_id: str
    license_id: str
    vision_arch: Literal["deepencoder_v1", "deepencoder_v2"]
    image_size: int
    vision_tokens: int
    default_prefill_len: int
    default_max_seq_len: int
    max_position_embeddings: int
    has_image_newline: bool
    sam_out_channels: int
    projector_in_dim: int
    default_prompt: str


MODEL_PROFILES: dict[str, DeepSeekOCRFamilyProfile] = {
    "unlimited_svg": DeepSeekOCRFamilyProfile(
        name="unlimited_svg",
        repo_id="baidu/Unlimited-SVG",
        license_id="MIT",
        vision_arch="deepencoder_v1",
        image_size=2048,
        vision_tokens=1057,
        default_prefill_len=1060,
        default_max_seq_len=8192,
        max_position_embeddings=32768,
        has_image_newline=True,
        sam_out_channels=1024,
        projector_in_dim=2048,
        default_prompt="<image> SVG:",
    ),
    "deepseek_ocr_2": DeepSeekOCRFamilyProfile(
        name="deepseek_ocr_2",
        repo_id="deepseek-ai/DeepSeek-OCR-2",
        license_id="Apache-2.0",
        vision_arch="deepencoder_v2",
        image_size=1024,
        vision_tokens=257,
        default_prefill_len=256,
        default_max_seq_len=8192,
        max_position_embeddings=8192,
        has_image_newline=False,
        sam_out_channels=896,
        projector_in_dim=896,
        default_prompt="<image>\n<|grounding|>Convert the document to markdown. ",
    ),
    "deepseek_ocr_v1": DeepSeekOCRFamilyProfile(
        name="deepseek_ocr_v1",
        repo_id="deepseek-ai/DeepSeek-OCR",
        license_id="MIT",
        vision_arch="deepencoder_v1",
        image_size=1024,
        vision_tokens=273,
        default_prefill_len=256,
        default_max_seq_len=8192,
        max_position_embeddings=8192,
        has_image_newline=True,
        sam_out_channels=1024,
        projector_in_dim=2048,
        default_prompt="<image>\n<|grounding|>Convert the document to markdown. ",
    ),
}


def detect_checkpoint_profile(checkpoint_dir: Path) -> DeepSeekOCRFamilyProfile:
    """Auto-detects the matching DeepSeek-OCR family profile from `config.json`."""
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in checkpoint directory: {checkpoint_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = set(cfg.get("architectures") or [])
    vis_name = str((cfg.get("vision_config") or {}).get("model_name") or "").lower()
    if "DeepseekOCR2ForCausalLM" in archs or vis_name == "deepencoderv2":
        return MODEL_PROFILES["deepseek_ocr_2"]
    if "UnlimitedSVGForCausalLM" in archs:
        return MODEL_PROFILES["unlimited_svg"]
    if "DeepseekOCRForCausalLM" in archs:
        return MODEL_PROFILES["deepseek_ocr_v1"]
    raise ValueError(
        f"Unrecognized DeepSeek-OCR family checkpoint at {checkpoint_dir}: "
        f"architectures={sorted(archs)}, vision_config.model_name={vis_name!r}"
    )
