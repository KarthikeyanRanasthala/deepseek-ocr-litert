"""Reproducible DeepEncoderV2 (SAM ViT-B + Qwen2-0.5B Visual Causal Flow + Linear Projector)
and Vision Adapter for `deepseek-ai/DeepSeek-OCR-2` (Apache-2.0).

Mathematical ground truth: `deepseek-ai/DeepSeek-OCR-2` (`deepencoderv2.py`,
`modeling_deepseekocr2.py`, Apache License 2.0, Copyright (c) 2023 DeepSeek).

Key design invariants:
- Reuses `SAMPatchEmbed`, `SAMLocalBlock`, `SAMGlobalBlock`, and `SAMNeckAndDownsampler`
  (parameterized to `image_size=1024` / `768` and `out_channels=896`).
- Implements the 24-layer Qwen2-0.5B visual causal-flow encoder (`dim=896`, `14` Q heads,
  `2` KV GQA heads, `head_dim=64`, QKV biases, bias-free `o_proj` and SwiGLU `4864` MLP,
  half-split NeoX RoPE with `rope_theta=1_000_000.0`, `rms_norm_eps=1e-6`).
- Uses adaptive max-normalized RMSNorm by default so FP16 GPU activations neither overflow
  on large-magnitude Qwen2 visual layers (`max_abs` up to `649.25`) nor underflow `eps`
  below FP16 subnormals on near-zero inputs or flush-to-zero GPUs.
- Uses a static FP16-safe `[1, 2*N, 2*N]` causal-flow attention mask: bidirectional among
  the `N` SAM visual tokens (`0..N-1`), full cross-attention from the `N` causal query
  tokens (`N..2*N-1`) to all `N` visual tokens, and lower-triangular causal attention among
  query tokens.
- Uses strictly rank <= 4 ops with zero `BROADCAST_TO` and zero KV head duplication via grouped
  3D BMM (`[n_kv, group * S, D] @ [n_kv, D, S]`), verified for 100% single-partition GPU
  delegation on Apple Metal and Android ARM Mali-G57 OpenCL, and end-to-end Chrome WebGPU
  execution.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import litert_torch  # noqa: F401
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepseek_ocr_litert.config import DeepEncoderV2Config
from deepseek_ocr_litert.vision_encoder import (
    SAMGlobalBlock,
    SAMLocalBlock,
    SAMNeckAndDownsampler,
    SAMPatchEmbed,
    load_sam_weights_from_handle,
)


def build_causal_flow_mask(n_query: int, neg_inf: float = -1e4) -> torch.Tensor:
    """Builds the exact DeepEncoderV2 attention mask `[1, 2*n_query, 2*n_query]`.

    Matches `CustomQwen2ModelInner._create_custom_4d_mask` in `deepencoderv2.py`:
      - Top-left  `[0:N, 0:N]`   : `0.0` (bidirectional image tokens)
      - Top-right `[0:N, N:2N]`  : `neg_inf` (image tokens cannot see query tokens)
      - Bot-left  `[N:2N, 0:N]`  : `0.0` (every query token sees all image tokens)
      - Bot-right `[N:2N, N:2N]` : lower-triangular `0.0`, strictly upper `neg_inf`

    Uses finite `neg_inf = -1e4` (exp(-1e4) == 0 in both FP32 and FP16) so FP16 GPU
    kernels never encounter `-inf` arithmetic edge cases.
    """
    seq_len = 2 * n_query
    mask = torch.full((seq_len, seq_len), float(neg_inf), dtype=torch.float32)
    # Image <-> Image bidirectional
    mask[:n_query, :n_query] = 0.0
    # Query -> Image full visibility
    mask[n_query:, :n_query] = 0.0
    # Query -> Query causal
    causal = torch.tril(torch.ones((n_query, n_query), dtype=torch.bool))
    mask[n_query:, n_query:] = torch.where(causal, torch.zeros(1), torch.full((1,), float(neg_inf)))
    return mask.unsqueeze(0).contiguous()  # [1, 2N, 2N]


class Qwen2VisualRMSNorm(nn.Module):
    """Exact Qwen2 RMSNorm with FP16-safe adaptive max-normalization by default.

    When `adaptive_fp16=True` (and `var_scale is None`), normalizes by
    `m = clamp_min(amax(|x|), sqrt(eps))`, keeping `|u| <= 1`, `mean(u^2) + (sqrt(eps)/m)^2 >= 1/D`
    (well above the FP16 minimum normal `6.10e-5`). This eliminates both FP16 overflow on
    large activations (`max_abs = 649.25` in layers 2-23) and FP16 subnormal/FTZ underflow
    (`NaN`/`Inf` on zero or near-zero tokens).
    """

    def __init__(
        self,
        dim: int = 896,
        eps: float = 1e-6,
        var_scale: float | None = None,
        adaptive_fp16: bool = True,
    ):
        super().__init__()
        self.eps = float(eps)
        self.eps_sqrt = math.sqrt(self.eps)
        self.var_scale = None if var_scale is None else float(var_scale)
        self.adaptive_fp16 = bool(adaptive_fp16 and self.var_scale is None)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adaptive_fp16:
            m = torch.clamp_min(x.abs().amax(dim=-1, keepdim=True), self.eps_sqrt)
            u = x / m
            eps_u = self.eps_sqrt / m
            var_u = (u * u).mean(dim=-1, keepdim=True)
            return (u * torch.rsqrt(var_u + eps_u * eps_u)) * self.weight
        if self.var_scale is None or self.var_scale == 1.0:
            var = (x * x).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight
        xs = x * self.var_scale
        var_s = (xs * xs).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var_s + (self.eps * self.var_scale * self.var_scale)) * self.var_scale
        return (x * inv) * self.weight


class Qwen2VisualMLP(nn.Module):
    """Bias-free Qwen2 SwiGLU MLP (`896 -> 4864 -> 896`, `SiLU`)."""

    def __init__(self, dim: int = 896, intermediate_size: int = 4864):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2VisualAttention(nn.Module):
    """Qwen2-0.5B GQA (`14` Q heads, `2` KV heads, `head_dim=64`) using strictly rank <= 4 ops.

    Computes exact grouped-query attention via 3D BMM `[n_kv, group*S, D] @ [n_kv, D, S]`
    with zero KV head duplication and zero `BROADCAST_TO` ops.
    """

    def __init__(
        self,
        dim: int = 896,
        num_heads: int = 14,
        num_kv_heads: int = 2,
    ):
        super().__init__()
        assert dim % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.head_dim = dim // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, self.kv_dim, bias=True)
        self.v_proj = nn.Linear(dim, self.kv_dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x_2d: torch.Tensor,      # [S, dim]
        cos_h: torch.Tensor,     # [1, S, head_dim // 2]
        sin_h: torch.Tensor,     # [1, S, head_dim // 2]
        attn_mask: torch.Tensor, # [1, S, S]
    ) -> torch.Tensor:
        seq_len = x_2d.shape[0]
        H = self.num_heads
        H_kv = self.num_kv_heads
        G = self.num_groups
        D = self.head_dim
        Dh = D // 2

        q = self.q_proj(x_2d).reshape(seq_len, H, D).permute(1, 0, 2)      # [14, S, 64]
        k = self.k_proj(x_2d).reshape(seq_len, H_kv, D).permute(1, 0, 2)   # [2, S, 64]
        v = self.v_proj(x_2d).reshape(seq_len, H_kv, D).permute(1, 0, 2)   # [2, S, 64]

        # Half-split (NeoX) RoPE matching Qwen2RotaryEmbedding
        q1, q2 = torch.split(q, Dh, dim=-1)
        q = torch.cat([q1 * cos_h - q2 * sin_h, q2 * cos_h + q1 * sin_h], dim=-1)
        k1, k2 = torch.split(k, Dh, dim=-1)
        k = torch.cat([k1 * cos_h - k2 * sin_h, k2 * cos_h + k1 * sin_h], dim=-1)

        # Grouped 3D BMM without KV repetition: [2, 7*S, 64] @ [2, 64, S] -> [2, 7*S, S]
        q_g = (q * self.scale).reshape(H_kv, G * seq_len, D)
        kt = k.transpose(1, 2)                                             # [2, 64, S]
        scores = torch.bmm(q_g, kt).reshape(H, seq_len, seq_len)           # [14, S, S]
        scores = scores + attn_mask
        probs = torch.softmax(scores, dim=-1).reshape(H_kv, G * seq_len, seq_len)
        attn = torch.bmm(probs, v)                                         # [2, 7*S, 64]
        attn = attn.reshape(H, seq_len, D).permute(1, 0, 2).reshape(seq_len, self.dim)
        return self.o_proj(attn)


class Qwen2VisualLayer(nn.Module):
    def __init__(
        self,
        dim: int = 896,
        num_heads: int = 14,
        num_kv_heads: int = 2,
        intermediate_size: int = 4864,
        rms_norm_eps: float = 1e-6,
        var_scale: float | None = None,
        adaptive_fp16: bool = True,
    ):
        super().__init__()
        self.input_layernorm = Qwen2VisualRMSNorm(
            dim, eps=rms_norm_eps, var_scale=var_scale, adaptive_fp16=adaptive_fp16
        )
        self.self_attn = Qwen2VisualAttention(dim, num_heads, num_kv_heads)
        self.post_attention_layernorm = Qwen2VisualRMSNorm(
            dim, eps=rms_norm_eps, var_scale=var_scale, adaptive_fp16=adaptive_fp16
        )
        self.mlp = Qwen2VisualMLP(dim, intermediate_size)

    def forward(
        self,
        x_2d: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x_2d + self.self_attn(self.input_layernorm(x_2d), cos_h, sin_h, attn_mask)
        x_2d = x_2d + self.mlp(self.post_attention_layernorm(x_2d))
        return x_2d


class Qwen2Decoder2EncoderExport(nn.Module):
    """Export-friendly `Qwen2Decoder2Encoder` matching `deepencoderv2.py` bit-for-bit."""

    def __init__(
        self,
        cfg: DeepEncoderV2Config,
        *,
        var_scale: float | None = None,
        adaptive_fp16: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.n_query = cfg.num_queries
        self.seq_len = 2 * self.n_query
        head_dim = cfg.qwen2_hidden_size // cfg.qwen2_num_attention_heads

        # Learned query tokens (`query_1024` for 256 queries, `query_768` for 144 queries)
        self.register_buffer("query_tokens", torch.zeros(self.n_query, cfg.qwen2_hidden_size, dtype=torch.float32))

        # Precomputed constant RoPE [1, 2N, head_dim // 2] and static causal-flow mask [1, 2N, 2N]
        inv_freq = 1.0 / (
            cfg.qwen2_rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(self.seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [2N, head_dim // 2]
        self.register_buffer("rope_cos_h", freqs.cos().unsqueeze(0).contiguous())
        self.register_buffer("rope_sin_h", freqs.sin().unsqueeze(0).contiguous())
        self.register_buffer("attn_mask", build_causal_flow_mask(self.n_query))

        self.layers = nn.ModuleList(
            [
                Qwen2VisualLayer(
                    dim=cfg.qwen2_hidden_size,
                    num_heads=cfg.qwen2_num_attention_heads,
                    num_kv_heads=cfg.qwen2_num_key_value_heads,
                    intermediate_size=cfg.qwen2_intermediate_size,
                    rms_norm_eps=cfg.qwen2_rms_norm_eps,
                    var_scale=var_scale,
                    adaptive_fp16=adaptive_fp16,
                )
                for _ in range(cfg.qwen2_num_layers)
            ]
        )
        self.norm = Qwen2VisualRMSNorm(
            cfg.qwen2_hidden_size,
            eps=cfg.qwen2_rms_norm_eps,
            var_scale=var_scale,
            adaptive_fp16=adaptive_fp16,
        )

    def load_from_handle(self, st_handle) -> None:
        if self.n_query == 256:
            q_key = "model.qwen2_model.query_1024.weight"
        elif self.n_query == 144:
            q_key = "model.qwen2_model.query_768.weight"
        else:
            raise ValueError(f"Unsupported DeepEncoderV2 num_queries={self.n_query}; expected 256 (1024px) or 144 (768px).")
        self.query_tokens.copy_(st_handle.get_tensor(q_key).float())

        for i, layer in enumerate(self.layers):
            p = f"model.qwen2_model.model.model.layers.{i}"
            layer.input_layernorm.weight.data.copy_(st_handle.get_tensor(f"{p}.input_layernorm.weight").float())
            layer.self_attn.q_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.self_attn.q_proj.weight").float())
            layer.self_attn.q_proj.bias.data.copy_(st_handle.get_tensor(f"{p}.self_attn.q_proj.bias").float())
            layer.self_attn.k_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.self_attn.k_proj.weight").float())
            layer.self_attn.k_proj.bias.data.copy_(st_handle.get_tensor(f"{p}.self_attn.k_proj.bias").float())
            layer.self_attn.v_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.self_attn.v_proj.weight").float())
            layer.self_attn.v_proj.bias.data.copy_(st_handle.get_tensor(f"{p}.self_attn.v_proj.bias").float())
            layer.self_attn.o_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.self_attn.o_proj.weight").float())
            layer.post_attention_layernorm.weight.data.copy_(
                st_handle.get_tensor(f"{p}.post_attention_layernorm.weight").float()
            )
            layer.mlp.gate_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.mlp.gate_proj.weight").float())
            layer.mlp.up_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.mlp.up_proj.weight").float())
            layer.mlp.down_proj.weight.data.copy_(st_handle.get_tensor(f"{p}.mlp.down_proj.weight").float())

        self.norm.weight.data.copy_(st_handle.get_tensor("model.qwen2_model.model.model.norm.weight").float())

    def forward(self, sam_flat: torch.Tensor) -> torch.Tensor:
        # sam_flat: [1, N, 896] -> returns causal flow query features [1, N, 896]
        x_img = sam_flat.reshape(self.n_query, self.cfg.qwen2_hidden_size)
        x = torch.cat([x_img, self.query_tokens], dim=0)  # [2N, 896]
        for layer in self.layers:
            x = layer(x, self.rope_cos_h, self.rope_sin_h, self.attn_mask)
        x = self.norm(x)
        return x[self.n_query :, :].unsqueeze(0)  # [1, N, 896]


class DeepEncoderV2VisionEncoder(nn.Module):
    """Complete reproducible DeepEncoderV2 (`[1, 1024, 1024, 3]` [0, 1] -> `[1, 256, 1280]`)."""

    def __init__(
        self,
        cfg: DeepEncoderV2Config | None = None,
        *,
        global_chunk_h: int = 8,
        pv_tiles: int = 16,
        sam_var_scale: float = 1.0,
        qwen2_var_scale: float | None = None,
        qwen2_adaptive_fp16: bool = True,
        sam_local_attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
        sam_global_attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
        compact_rel_pos: bool = True,
        fp16_pos_embed: bool = False,
    ):
        super().__init__()
        self.cfg = cfg or DeepEncoderV2Config()
        self.image_size = self.cfg.image_size
        self.sam_grid = self.cfg.sam_grid

        self.sam_patch = SAMPatchEmbed(
            image_size=self.cfg.image_size,
            patch_size=self.cfg.patch_size,
            embed_dim=self.cfg.sam_embed_dim,
            fp16_pos_embed=fp16_pos_embed,
        )
        self.sam_blocks = nn.ModuleList()
        for i in range(self.cfg.sam_num_layers):
            if i in self.cfg.sam_global_attn_indexes:
                self.sam_blocks.append(
                    SAMGlobalBlock(
                        dim=self.cfg.sam_embed_dim,
                        num_heads=self.cfg.sam_num_heads,
                        grid_size=self.sam_grid,
                        chunk_h=global_chunk_h,
                        var_scale=sam_var_scale,
                        attn_mode=sam_global_attn_mode,
                        compact_rel_pos=compact_rel_pos,
                        pv_tiles=pv_tiles,
                    )
                )
            else:
                self.sam_blocks.append(
                    SAMLocalBlock(
                        dim=self.cfg.sam_embed_dim,
                        num_heads=self.cfg.sam_num_heads,
                        window_size=self.cfg.sam_window_size,
                        grid_size=self.sam_grid,
                        var_scale=sam_var_scale,
                        attn_mode=sam_local_attn_mode,
                    )
                )
        self.sam_neck = SAMNeckAndDownsampler(
            var_scale=sam_var_scale,
            out_channels=self.cfg.sam_out_channels,
        )
        self.qwen2 = Qwen2Decoder2EncoderExport(
            self.cfg, var_scale=qwen2_var_scale, adaptive_fp16=qwen2_adaptive_fp16
        )
        self.projector = nn.Linear(self.cfg.qwen2_hidden_size, self.cfg.projector_out_dim, bias=True)

    def load_from_safetensors(self, safetensors_path: Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            load_sam_weights_from_handle(self.sam_patch, self.sam_blocks, self.sam_neck, f, self.sam_grid)
            self.qwen2.load_from_handle(f)
            self.projector.weight.data.copy_(f.get_tensor("model.projector.layers.weight").float())
            self.projector.bias.data.copy_(f.get_tensor("model.projector.layers.bias").float())

    def forward_with_intermediates(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.sam_patch(images)
        sam_patch_out = x
        for blk in self.sam_blocks:
            x = blk(x)
        sam_blocks_out = x
        sam_flat = self.sam_neck(x)            # [1, 256, 896]
        qwen2_out = self.qwen2(sam_flat)       # [1, 256, 896]
        proj_out = self.projector(qwen2_out.reshape(-1, self.cfg.qwen2_hidden_size)).reshape(
            1, self.cfg.num_queries, self.cfg.projector_out_dim
        )
        return {
            "sam_patch": sam_patch_out,
            "sam_blocks": sam_blocks_out,
            "sam_flat": sam_flat,
            "qwen2_out": qwen2_out,
            "projector_output": proj_out,
        }

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.sam_patch(images)
        for blk in self.sam_blocks:
            x = blk(x)
        sam_flat = self.sam_neck(x)
        qwen2_out = self.qwen2(sam_flat)
        return self.projector(qwen2_out.reshape(-1, self.cfg.qwen2_hidden_size)).reshape(
            1, self.cfg.num_queries, self.cfg.projector_out_dim
        )


class DeepEncoderV2VisionAdapter(nn.Module):
    """GPU-native DeepSeek-OCR-2 vision adapter (`[1, N, 1280]` -> `[1, N+1, 1280]`).

    DeepSeek-OCR-2 omits `image_newline` and appends only the single learned `view_seperator`.
    """

    def __init__(self, num_queries: int = 256, hidden_size: int = 1280):
        super().__init__()
        self.num_queries = int(num_queries)
        self.hidden_size = int(hidden_size)
        self.register_buffer("view_seperator_tok", torch.zeros(1, 1, self.hidden_size, dtype=torch.float32))

    def load_from_safetensors(self, safetensors_path: Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            vs = f.get_tensor("model.view_seperator").float()
            self.view_seperator_tok.copy_(vs.reshape(1, 1, self.hidden_size))

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        return torch.cat([vision_features, self.view_seperator_tok], dim=1)
