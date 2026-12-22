"""Milestone 3: Reproducible full Unlimited-SVG sparse GPU decoder for LiteRT-LM.

Architecture matches `baidu/Unlimited-SVG` (repo/weights: MIT License, Copyright (c) 2026 Baidu;
upstream `modeling_deepseekv2.py` carries an Apache-2.0 header; base `deepseek-ai/DeepSeek-OCR`,
MIT License, Copyright (c) 2023 DeepSeek):
- 12 layers: Layer 0 dense SwiGLU (6848), Layers 1..11 MoE (64 routed experts, top-6, 896 width,
  2 fused shared experts 1792 width, FP32 softmax router with norm_topk_prob=False, SiLU).
- Standard Llama MHA (use_mla=False, 10 Q/KV heads, head_dim=128, no biases).
- Llama half-split (NeoX) RoPE (theta=10000.0) via inline constant FP32 lookup table.
- Full causal KV cache (8K initial profile; configurable for Milestone 6 16K/32K).

Multi-signature placeholder-grafting pattern adapted from `john-rocky/hf-to-litertlm`
(`unlimitedocr2_work/moeop/graft.py`, Apache License 2.0), updated to use stock
`litert-torch==0.11.1` (`moe.moe_experts`, `bmm_4d`, `dynamic_update_slice`, `tfl.topk_v2`)
and `litert-quantizer==0.12.0` (`ModelModifier._update_quantized_moe_ops`) across
INT8 channelwise and INT4 channelwise/blockwise precisions.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import litert_torch  # noqa: F401
from litert_torch.generative.custom_ops import bmm_4d as bmm4_mod
from litert_torch.generative.custom_ops import dynamic_update_slice as dus_mod
from litert_torch.generative.export_hf.core.cache import _get_slice_indices
from litert_torch.generative.export_hf.experimental.composites import cache_update as gpu_cache_update
from litert_torch.generative.export_hf.experimental.composites import sdpa as gpu_sdpa
from litert_torch.generative.layers import moe as litert_moe
import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.moe_implementations import MoELayerWeights, validate_decoder_config


def is_moe_layer(layer_idx: int, config: UnlimitedSVGDecoderConfig) -> bool:
    """Returns True when `layer_idx` is a sparse MoE layer per DeepSeek-V2 config."""
    return layer_idx >= config.first_k_dense_replace and (layer_idx % config.moe_layer_freq == 0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(var + self.eps)
        return normed.to(input_dtype) * self.weight.to(input_dtype)


class RopeTable(nn.Module):
    """Precomputed half-split (NeoX) RoPE lookup table `[max_seq_len, head_dim]`.

    Stores `[cos_half (64), sin_half (64)]` in FP32 and looks up via `F.embedding`
    (`EMBEDDING_LOOKUP`). Must remain an inline constant in the exported FlatBuffer
    so ML Drift GPU delegates cleanly (see Milestone 1 / docs/upstream/).
    """

    def __init__(self, max_seq_len: int, head_dim: int = 128, theta: float = 10000.0):
        super().__init__()
        self.half_dim = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [C, 64]
        table = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()  # [C, 128]
        self.register_buffer("table", table)

    def forward(self, input_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # input_pos: [T] INT32 -> cos_half, sin_half each [1, 1, T, 64]
        cs = F.embedding(input_pos, self.table)  # [T, 128]
        cos_h, sin_h = torch.split(cs, self.half_dim, dim=-1)
        return cos_h.reshape(1, 1, -1, self.half_dim), sin_h.reshape(1, 1, -1, self.half_dim)


def _apply_neox_rope(x: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor) -> torch.Tensor:
    # x: [1, H, T, D], cos_h/sin_h: [1, 1, T, D/2]
    x1, x2 = torch.split(x, x.shape[-1] // 2, dim=-1)
    return torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)


class DenseSwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoEBlock(nn.Module):
    """Sparse MoE layer using stock `litert_torch.generative.layers.moe.moe_experts`."""

    def __init__(
        self,
        layer_idx: int,
        config: UnlimitedSVGDecoderConfig,
        *,
        placeholder_moe: bool = True,
        two_consumer_guard: bool = False,
    ):
        super().__init__()
        validate_decoder_config(config)
        self.layer_idx = layer_idx
        self.config = config
        self.placeholder_moe = placeholder_moe
        self.two_consumer_guard = two_consumer_guard

        self.router = nn.Linear(config.hidden_size, config.n_routed_experts, bias=False)
        self.shared_experts = DenseSwiGLUMLP(config.hidden_size, config.shared_intermediate_size)

        if placeholder_moe:
            # 4-element float marker tensors uniquely identifying (layer_idx, slot) for post-quant grafting.
            self.register_buffer("ff_gate_weight", torch.full((4,), float(layer_idx * 1000 + 0), dtype=torch.float32))
            self.register_buffer("ff1_weight", torch.full((4,), float(layer_idx * 1000 + 10), dtype=torch.float32))
            self.register_buffer("linear_weight", torch.full((4,), float(layer_idx * 1000 + 20), dtype=torch.float32))
        else:
            self.register_buffer(
                "ff_gate_weight",
                torch.zeros((config.moe_intermediate_size, config.n_routed_experts, 1, config.hidden_size), dtype=torch.float32),
            )
            self.register_buffer(
                "ff1_weight",
                torch.zeros((config.moe_intermediate_size, config.n_routed_experts, 1, config.hidden_size), dtype=torch.float32),
            )
            self.register_buffer(
                "linear_weight",
                torch.zeros((config.hidden_size, config.n_routed_experts, 1, config.moe_intermediate_size), dtype=torch.float32),
            )

        self.register_buffer(
            "per_expert_scale",
            torch.full((1, 1, 1, config.n_routed_experts), float(config.routed_scaling_factor), dtype=torch.float32),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(bsz * seq_len, hdim)
        scores = torch.softmax(self.router(x_flat), dim=-1)
        top_w_2d, top_i_2d = torch.ops.tfl.topk_v2(scores, self.config.num_experts_per_tok)
        if self.config.norm_topk_prob and self.config.num_experts_per_tok > 1:
            top_w_2d = top_w_2d / (top_w_2d.sum(dim=-1, keepdim=True) + 1e-20)
        top_w = top_w_2d.reshape(bsz, seq_len, self.config.num_experts_per_tok)
        top_i = top_i_2d.reshape(bsz, seq_len, self.config.num_experts_per_tok)

        routed = litert_moe.moe_experts(
            hidden_states,
            top_w,
            top_i,
            self.ff_gate_weight,
            self.ff1_weight,
            self.linear_weight,
            self.per_expert_scale,
            num_experts=self.config.n_routed_experts,
            num_active_experts=self.config.num_experts_per_tok,
            model_dim=self.config.hidden_size,
            hidden_dim=self.config.moe_intermediate_size,
            weight_type="fp32",
            activation="silu",
        )
        shared = self.shared_experts(x_flat).reshape(bsz, seq_len, hdim)
        if self.two_consumer_guard:
            half = routed * 0.5
            return shared + (half + (routed - half))
        return routed + shared


class DecoderAttention(nn.Module):
    """Standard Llama MHA/GQA supporting either unfused bmm_4d+DUS or fused odml.cache_update + odml.sdpa_transposed."""

    def __init__(self, config: UnlimitedSVGDecoderConfig, *, use_gpu_sdpa_composites: bool = False):
        super().__init__()
        validate_decoder_config(config)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(config.head_dim)
        self.use_gpu_sdpa_composites = use_gpu_sdpa_composites

        bias = bool(config.attention_bias)
        self.q_proj = nn.Linear(config.hidden_size, self.q_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_dim, bias=bias)
        self.o_proj = nn.Linear(self.q_dim, config.hidden_size, bias=bias)

    def forward(
        self,
        hidden_states: torch.Tensor,          # [1, T, D]
        cos_h: torch.Tensor,                  # [1, 1, T, D_h/2]
        sin_h: torch.Tensor,                  # [1, 1, T, D_h/2]
        pos0: torch.Tensor,                   # scalar INT32
        zero: torch.Tensor,                   # scalar INT32 (0)
        causal_mask: torch.Tensor,            # [1, 1, T, C]
        k_cache: torch.Tensor,                # [1, H_kv, C, D_h]
        v_cache: torch.Tensor,                # [1, H_kv, D_h, C]
        param_tensor: torch.Tensor | None = None,  # [1, 1, 1, 7] INT32 for GPU SDPA composites
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(bsz * seq_len, hdim)

        q = self.q_proj(x_flat).reshape(1, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x_flat).reshape(1, seq_len, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.use_gpu_sdpa_composites:
            assert param_tensor is not None
            v_ntd = self.v_proj(x_flat).reshape(1, seq_len, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
            q = _apply_neox_rope(q, cos_h, sin_h)
            k = _apply_neox_rope(k, cos_h, sin_h)

            k_idx = _get_slice_indices(pos0.clone(), 4, 2)
            v_idx = _get_slice_indices(pos0.clone(), 4, 3)
            k_cache, v_cache = gpu_cache_update.cache_update(
                k,
                v_ntd,
                param_tensor,
                k_cache,
                v_cache,
                indices_k=k_idx,
                indices_v=v_idx,
                kv_heads=self.num_kv_heads,
                kv_batch_size=1,
                cache_len=k_cache.shape[2],
                head_size=self.head_dim,
                is_ring_buffer=False,
                k_ts_idx=2,
                v_ts_idx=3,
            )
            attn = gpu_sdpa.scaled_dot_product_attention_transposed(
                query=q,
                key=k_cache,
                value=v_cache,
                head_size=self.head_dim,
                k_ts_idx=2,
                v_ts_idx=3,
                mask=causal_mask,
                scale=self.scale,
                param_tensor=param_tensor,
                is_global=True,
                is_causal=True,
                use_sdpa_composite=True,
            )
            attn_flat = attn.reshape(bsz * seq_len, self.q_dim)
            out = self.o_proj(attn_flat).reshape(1, seq_len, hdim)
            return out, k_cache, v_cache

        v = self.v_proj(x_flat).reshape(1, seq_len, self.num_kv_heads, self.head_dim).permute(0, 2, 3, 1)
        q = _apply_neox_rope(q, cos_h, sin_h) * self.scale
        k = _apply_neox_rope(k, cos_h, sin_h)

        k_cache = dus_mod.dynamic_update_slice(k_cache, k, [zero, zero, pos0, zero])
        v_cache = dus_mod.dynamic_update_slice(v_cache, v, [zero, zero, zero, pos0])

        k_for_attn = k_cache.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k_cache
        v_for_attn = v_cache.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v_cache

        # bmm_4d(a, b) computes a @ b^T on the last two dims
        scores = bmm4_mod.bmm_4d(q, k_for_attn) + causal_mask  # [1, H, T, C]
        probs = torch.softmax(scores, dim=-1)
        attn = bmm4_mod.bmm_4d(probs, v_for_attn)              # [1, H, T, D_h]
        attn = attn.permute(0, 2, 1, 3).reshape(bsz * seq_len, self.q_dim)
        out = self.o_proj(attn).reshape(1, seq_len, hdim)
        return out, k_cache, v_cache


class SparseDecoderLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        config: UnlimitedSVGDecoderConfig,
        *,
        placeholder_moe: bool = True,
        two_consumer_guard: bool = False,
        use_gpu_sdpa_composites: bool = False,
    ):
        super().__init__()
        validate_decoder_config(config)
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = DecoderAttention(config, use_gpu_sdpa_composites=use_gpu_sdpa_composites)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if not is_moe_layer(layer_idx, config):
            self.mlp = DenseSwiGLUMLP(config.hidden_size, config.intermediate_size)
            self.is_moe = False
        else:
            self.mlp = SparseMoEBlock(
                layer_idx,
                config,
                placeholder_moe=placeholder_moe,
                two_consumer_guard=two_consumer_guard,
            )
            self.is_moe = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        pos0: torch.Tensor,
        zero: torch.Tensor,
        causal_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        param_tensor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_cache, v_cache = self.self_attn(
            self.input_layernorm(hidden_states),
            cos_h,
            sin_h,
            pos0,
            zero,
            causal_mask,
            k_cache,
            v_cache,
            param_tensor=param_tensor,
        )
        hidden_states = hidden_states + attn_out
        hn2 = self.post_attention_layernorm(hidden_states)
        if self.is_moe:
            mlp_out = self.mlp(hn2)
        else:
            bsz, seq_len, hdim = hn2.shape
            mlp_out = self.mlp(hn2.reshape(bsz * seq_len, hdim)).reshape(bsz, seq_len, hdim)
        hidden_states = hidden_states + mlp_out
        return hidden_states, k_cache, v_cache


class SparseUnlimitedSVGDecoder(nn.Module):
    """Complete 12-layer Unlimited-SVG sparse decoder matching LiteRT-LM's KV-cache contract."""

    def __init__(
        self,
        config: UnlimitedSVGDecoderConfig = UnlimitedSVGDecoderConfig(),
        *,
        max_seq_len: int | None = None,
        placeholder_moe: bool = True,
        two_consumer_guard: bool = False,
        use_gpu_sdpa_composites: bool = False,
        split_lm_head: bool = False,
    ):
        super().__init__()
        validate_decoder_config(config)
        self.config = config
        self.max_seq_len = max_seq_len or config.export_max_seq_len
        self.placeholder_moe = placeholder_moe
        self.use_gpu_sdpa_composites = use_gpu_sdpa_composites
        self.split_lm_head = split_lm_head

        self.rope = RopeTable(self.max_seq_len, config.head_dim, config.rope_theta)
        self.register_buffer("cache_positions", torch.arange(self.max_seq_len, dtype=torch.int32).reshape(1, 1, 1, self.max_seq_len))
        self.register_buffer("zero_i32", torch.tensor(0, dtype=torch.int32))

        self.layers = nn.ModuleList(
            [
                SparseDecoderLayer(
                    li,
                    config,
                    placeholder_moe=placeholder_moe,
                    two_consumer_guard=two_consumer_guard,
                    use_gpu_sdpa_composites=use_gpu_sdpa_composites,
                )
                for li in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if split_lm_head:
            half = config.vocab_size // 2
            self.lm_head_0 = nn.Linear(config.hidden_size, half, bias=False)
            self.lm_head_1 = nn.Linear(config.hidden_size, config.vocab_size - half, bias=False)
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def load_from_safetensors(self, safetensors_path: Path, *, load_moe_experts: bool = False) -> None:
        """Loads all non-MoE (and optionally MoE) checkpoint weights in FP32 from safetensors."""
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            self.norm.weight.data.copy_(f.get_tensor("model.norm.weight").float())
            lm_w = f.get_tensor("lm_head.weight").float()
            if self.split_lm_head:
                half = self.config.vocab_size // 2
                self.lm_head_0.weight.data.copy_(lm_w[:half])
                self.lm_head_1.weight.data.copy_(lm_w[half:])
            else:
                self.lm_head.weight.data.copy_(lm_w)
            for li, layer in enumerate(self.layers):
                p = f"model.layers.{li}"
                layer.input_layernorm.weight.data.copy_(f.get_tensor(f"{p}.input_layernorm.weight").float())
                layer.post_attention_layernorm.weight.data.copy_(f.get_tensor(f"{p}.post_attention_layernorm.weight").float())
                layer.self_attn.q_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.q_proj.weight").float())
                layer.self_attn.k_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.k_proj.weight").float())
                layer.self_attn.v_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.v_proj.weight").float())
                layer.self_attn.o_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.o_proj.weight").float())
                if self.config.attention_bias:
                    layer.self_attn.q_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.q_proj.bias").float())
                    layer.self_attn.k_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.k_proj.bias").float())
                    layer.self_attn.v_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.v_proj.bias").float())
                    layer.self_attn.o_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.o_proj.bias").float())
                if not layer.is_moe:
                    layer.mlp.gate_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.gate_proj.weight").float())
                    layer.mlp.up_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.up_proj.weight").float())
                    layer.mlp.down_proj.weight.data.copy_(f.get_tensor(f"{p}.mlp.down_proj.weight").float())
                else:
                    layer.mlp.router.weight.data.copy_(f.get_tensor(f"{p}.mlp.gate.weight").float())
                    layer.mlp.shared_experts.gate_proj.weight.data.copy_(
                        f.get_tensor(f"{p}.mlp.shared_experts.gate_proj.weight").float()
                    )
                    layer.mlp.shared_experts.up_proj.weight.data.copy_(
                        f.get_tensor(f"{p}.mlp.shared_experts.up_proj.weight").float()
                    )
                    layer.mlp.shared_experts.down_proj.weight.data.copy_(
                        f.get_tensor(f"{p}.mlp.shared_experts.down_proj.weight").float()
                    )
                    if load_moe_experts and not self.placeholder_moe:
                        mw = MoELayerWeights.from_safetensors(safetensors_path, li, self.config, dtype=torch.float32)
                        layer.mlp.ff_gate_weight.copy_(litert_moe.flatten_expert_weight(mw.routed_gate_weight))
                        layer.mlp.ff1_weight.copy_(litert_moe.flatten_expert_weight(mw.routed_up_weight))
                        layer.mlp.linear_weight.copy_(litert_moe.flatten_expert_weight(mw.routed_down_weight))

    def forward_core(
        self,
        embeddings: torch.Tensor,
        input_pos: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        *,
        mask: torch.Tensor | None = None,
        param_tensor: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        cos_h, sin_h = self.rope(input_pos)
        pos0 = input_pos[0]
        if self.use_gpu_sdpa_composites:
            assert mask is not None and param_tensor is not None
            # Match litert_torch core/exportable_module.py:374-378 param_tensor[3] = update_length
            update_length = param_tensor[..., 1:2] - param_tensor[..., 0:1]
            eff_param = torch.cat([param_tensor[..., :3], update_length, param_tensor[..., 4:]], dim=-1)
            causal_mask = mask
        else:
            eff_param = None
            # Masked positions where cache_pos > input_pos get -3.0e4 (within FP16/FP32 safe range; exp(-3e4)==0).
            causal_mask = (self.cache_positions > input_pos.reshape(1, 1, -1, 1)).to(torch.float32) * (-3.0e4)

        h = embeddings
        out_k: list[torch.Tensor] = []
        out_v: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            h, kc, vc = layer(
                h,
                cos_h,
                sin_h,
                pos0,
                self.zero_i32,
                causal_mask,
                k_caches[li],
                v_caches[li],
                param_tensor=eff_param,
            )
            out_k.append(kc)
            out_v.append(vc)

        result: dict[str, torch.Tensor] = {}
        for li in range(len(self.layers)):
            result[f"kv_cache_k_{li}"] = out_k[li]
            result[f"kv_cache_v_{li}"] = out_v[li]
        if return_logits:
            last_h = self.norm(h[:, -1:, :]).reshape(1, self.config.hidden_size)
            if self.split_lm_head:
                logits = torch.cat([self.lm_head_0(last_h), self.lm_head_1(last_h)], dim=-1).reshape(
                    1, 1, self.config.vocab_size
                )
            else:
                logits = self.lm_head(last_h).reshape(1, 1, self.config.vocab_size)
            result["logits"] = logits
        return result


class DecoderSignatureWrapper(nn.Module):
    """Named-kwarg signature wrapper for `litert_torch.signature(...)`."""

    def __init__(self, decoder: SparseUnlimitedSVGDecoder, *, return_logits: bool = True):
        super().__init__()
        self.decoder = decoder
        self.return_logits = return_logits
        self.num_layers = decoder.config.num_hidden_layers
        self.use_gpu_sdpa_composites = decoder.use_gpu_sdpa_composites

    def forward(
        self,
        embeddings: torch.Tensor,
        input_pos: torch.Tensor,
        mask: torch.Tensor | None = None,
        param_tensor: torch.Tensor | None = None,
        **kv_caches: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        k_list = [kv_caches[f"kv_cache_k_{i}"] for i in range(self.num_layers)]
        v_list = [kv_caches[f"kv_cache_v_{i}"] for i in range(self.num_layers)]
        return self.decoder.forward_core(
            embeddings,
            input_pos,
            k_list,
            v_list,
            mask=mask,
            param_tensor=param_tensor,
            return_logits=self.return_logits,
        )


def make_sample_kwargs(
    config: UnlimitedSVGDecoderConfig,
    seq_len: int,
    max_seq_len: int,
    *,
    use_gpu_sdpa_composites: bool = False,
) -> dict[str, torch.Tensor]:
    kwargs: dict[str, torch.Tensor] = {
        "embeddings": torch.zeros((1, seq_len, config.hidden_size), dtype=torch.float32),
        "input_pos": torch.arange(seq_len, dtype=torch.int32),
    }
    if use_gpu_sdpa_composites:
        kwargs["mask"] = torch.zeros((1, 1, seq_len, max_seq_len), dtype=torch.float32)
        kwargs["param_tensor"] = torch.ones((1, 1, 1, 7), dtype=torch.int32)
    for li in range(config.num_hidden_layers):
        kwargs[f"kv_cache_k_{li}"] = torch.zeros((1, config.num_key_value_heads, max_seq_len, config.head_dim), dtype=torch.float32)
        kwargs[f"kv_cache_v_{li}"] = torch.zeros((1, config.num_key_value_heads, config.head_dim, max_seq_len), dtype=torch.float32)
    return kwargs


def _quantize_moe_weight(
    w: np.ndarray,
    *,
    num_bits: int,
    granularity_name: str,
    floor_zero_scales: float = 2.0**-14,
):
    """Quantizes an OHWI MoE expert weight tensor with safe minimum scale flooring.

    Floors tiny/zero channel or block scales to `floor_zero_scales` (default `2^-14`,
    the smallest positive normal FP16 value) BEFORE calling `uniform_quantize` so
    `quantized_data` is computed consistently against the floored scale with zero
    division-by-zero warnings and no dequantization blowup on near-zero blocks.
    """
    from litert_quantizer import qtyping
    from litert_quantizer.algorithms.uniform_quantize import common_quantize
    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uqt
    from litert_quantizer.algorithms.utils import common_utils

    granularity = getattr(qtyping.QuantGranularity, granularity_name)
    tcfg = qtyping.TensorQuantizationConfig(
        num_bits=num_bits,
        symmetric=True,
        granularity=granularity,
        dtype=qtyping.TensorDataType.INT,
        quantized_dimensions=(0, 1),
    )
    op_info = qtyping.OpInfo(
        op=None,
        op_name=qtyping.TFLOperationName.CUSTOM_OP,
        subgraph_op_index=0,
        op_quant_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=tcfg,
            compute_precision=qtyping.ComputePrecision.INTEGER,
            explicit_dequantize=False,
        ),
    )
    tensor_min_max = common_quantize.init_tensor_min_max(w, op_info)
    signed = tcfg.dtype != qtyping.TensorDataType.UINT
    zp, scale = uqt.tensor_zp_scale_from_min_max(
        tensor_min_max["min"],
        tensor_min_max["max"],
        tcfg.num_bits,
        tcfg.symmetric,
        tcfg.granularity,
        None,
        signed=signed,
    )
    if floor_zero_scales > 0 and scale is not None:
        scale = np.maximum(scale, np.array(floor_zero_scales, dtype=scale.dtype))

    quantized_dim = common_utils.get_weight_quantized_dim(op_info, w, tcfg.granularity)
    is_multi_axis = isinstance(quantized_dim, (list, tuple))
    params = qtyping.UniformQuantParams(
        scale=scale,
        zero_point=zp,
        num_bits=tcfg.num_bits,
        symmetric=tcfg.symmetric,
        quantized_dimension=(quantized_dim if not is_multi_axis else None),
        quantized_dimensions=(quantized_dim if is_multi_axis else None),
        block_size=uqt.extract_block_size_from_granularity(tcfg.granularity),
        signed=signed,
    )
    quantized_vars = uqt.uniform_quantize(
        w,
        params,
        uqt.is_blockwise(tcfg.granularity),
    )
    return dataclasses.replace(params, quantized_data=quantized_vars)


def graft_moe_weights(
    stub_tflite_path: Path,
    dst_tflite_path: Path,
    weight_loader,
    config: UnlimitedSVGDecoderConfig,
    *,
    num_bits: int | None = 8,
    granularity_name: str = "CHANNELWISE",
    floor_zero_scales: float = 2.0**-14,
) -> dict[str, Any]:
    """Replaces 4-element float placeholder markers inside CUSTOM 'moe' ops with quantized/FP32 weights.

    Adapted from `john-rocky/hf-to-litertlm/unlimitedocr2_work/moeop/graft.py` (Apache-2.0) and
    extended to support FP32, INT8 channelwise, and INT4 channelwise / blockwise-32 / blockwise-128
    with shared buffers across all prefill/decode subgraphs.

    `weight_loader(layer_idx: int, proj_name: str) -> np.ndarray` must return float32 OHWI weights:
      - gate_proj / up_proj: `[moe_intermediate_size, n_routed_experts, 1, hidden_size]`
      - down_proj:           `[hidden_size, n_routed_experts, 1, moe_intermediate_size]`
    """
    from litert_quantizer import model_modifier as mm
    from litert_quantizer.transformations import quantize_tensor as qt
    from litert_quantizer.transformations import transformation_utils as tu
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfu

    validate_decoder_config(config)
    projections = ("gate_proj", "up_proj", "down_proj")
    model = tfu.read_model(tfu.get_model_content(str(stub_tflite_path)))

    # Locate all placeholder sites across all subgraphs
    sites: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for si, sg in enumerate(model.subgraphs):
        for op in sg.operators:
            if tfu.get_custom_code(model.operatorCodes[op.opcodeIndex]) != "moe":
                continue
            if len(op.inputs) != 7:
                raise ValueError(f"Expected 7 inputs on stub CUSTOM 'moe' op in subgraph {si}, got {len(op.inputs)}")
            for slot in range(3):
                ti = int(op.inputs[3 + slot])
                data = tfu.get_tensor_data(sg.tensors[ti], model.buffers)
                if data is None or data.size != 4 or not np.all(data == data.reshape(-1)[0]):
                    raise ValueError(f"Expected 4-element marker on input {3 + slot} in subgraph {si}")
                val = float(data.reshape(-1)[0])
                layer = int(round(val)) // 1000
                if abs(val - (layer * 1000 + slot * 10)) > 1e-2:
                    raise ValueError(f"Marker value {val} does not match layer={layer}, slot={slot}")
                sites.setdefault((layer, slot), []).append((si, ti))

    expected_layers = [li for li in range(config.num_hidden_layers) if is_moe_layer(li, config)]
    expected_keys = {(li, s) for li in expected_layers for s in range(3)}
    if set(sites.keys()) != expected_keys:
        raise ValueError(f"Placeholder mismatch: found {sorted(sites.keys())}, expected {sorted(expected_keys)}")

    seen_buffers: set[int] = set()
    grafted_summary: list[dict[str, Any]] = []

    for (layer, slot), uses in sorted(sites.items()):
        proj = projections[slot]
        w = np.ascontiguousarray(weight_loader(layer, proj), dtype=np.float32)
        expected_shape = (
            (config.hidden_size, config.n_routed_experts, 1, config.moe_intermediate_size)
            if slot == 2
            else (config.moe_intermediate_size, config.n_routed_experts, 1, config.hidden_size)
        )
        if tuple(w.shape) != expected_shape:
            raise ValueError(f"Layer {layer} {proj}: shape {w.shape} != expected {expected_shape}")

        if num_bits is None:
            params = None
        else:
            params = _quantize_moe_weight(
                w,
                num_bits=num_bits,
                granularity_name=granularity_name,
                floor_zero_scales=floor_zero_scales,
            )

        origin: dict[int, int] = {}
        buf_ids: set[int] = set()
        for si, ti in uses:
            sg = model.subgraphs[si]
            t = sg.tensors[ti]
            t.shape = list(w.shape)
            buf_ids.add(int(t.buffer))
            if num_bits is None:
                if int(t.buffer) not in seen_buffers:
                    model.buffers[t.buffer].data = w.reshape(-1).view(np.uint8).copy()
            else:
                qt.quantize_tensor(
                    tu.TransformationInput(
                        tensor_id=ti,
                        model=model,
                        subgraph=sg,
                        producer=-1,
                        consumers=[],
                        quant_params=params,
                        buffer_origin=origin,
                    )
                )
        seen_buffers.update(buf_ids)
        grafted_summary.append({"layer": layer, "proj": proj, "shape": list(w.shape), "uses": uses, "shared_buffers": sorted(buf_ids)})
        del w, params, origin

    modifier = mm.ModelModifier(model)
    if num_bits is not None:
        model = modifier._update_quantized_moe_ops(model)
    dst_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    modifier._serialize_model(model, mm._PackedBufferData(model), serialize_to_path=str(dst_tflite_path))
    return {
        "dst": str(dst_tflite_path),
        "size_bytes": dst_tflite_path.stat().st_size,
        "num_bits": num_bits,
        "granularity": granularity_name if num_bits is not None else "FP32",
        "grafted_sites": len(grafted_summary),
    }


def make_safetensors_moe_loader(safetensors_path: Path, config: UnlimitedSVGDecoderConfig):
    """Returns a lazy loader `(layer, proj) -> float32 OHWI numpy array` from a single safetensors file."""
    f = safe_open(str(safetensors_path), framework="pt", device="cpu")

    def _load(layer: int, proj: str) -> np.ndarray:
        prefix = f"model.layers.{layer}.mlp.experts."
        stacked = torch.stack(
            [f.get_tensor(f"{prefix}{e}.{proj}.weight").float() for e in range(config.n_routed_experts)],
            dim=1,
        )  # [out, E, in]
        return stacked.unsqueeze(2).contiguous().numpy()  # [out, E, 1, in]

    return _load, f
