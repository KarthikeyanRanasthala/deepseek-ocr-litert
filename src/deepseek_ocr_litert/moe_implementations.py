"""Four mathematically equivalent Unlimited-SVG MoE layer implementations for Milestone 2.

1. BaiduReferenceMoE: Faithful PyTorch reproduction of baidu/Unlimited-SVG/modeling_deepseekv2.py.
2. DenseAllExpertsMoE: Mathematically equivalent dense 64-expert implementation (exportable to LiteRT).
3. ExplicitSparseMoE: Pure-PyTorch explicit top-6 sparse expert selection reference.
4. LiteRTNativeSparseMoE: LiteRT-Torch 0.11.1 native `CUSTOM "moe"` (`activation="silu"`) implementation.

All four load identical weights from a single `MoELayerWeights` bundle extracted directly
from `baidu/Unlimited-SVG/model-00001-of-000001.safetensors` (or synthetic test weights).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import litert_torch  # noqa: F401  # Import litert_torch before torch/transformers (macOS dyld rule)
from litert_torch.generative.layers import moe as litert_moe
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig


@dataclasses.dataclass
class MoELayerWeights:
    """Exact checkpoint tensors for one Unlimited-SVG MoE layer (layers 1..11)."""

    layer_idx: int
    router_weight: torch.Tensor        # [64, 1280]
    routed_gate_weight: torch.Tensor   # [64, 896, 1280]
    routed_up_weight: torch.Tensor     # [64, 896, 1280]
    routed_down_weight: torch.Tensor   # [64, 1280, 896]
    shared_gate_weight: torch.Tensor   # [1792, 1280]
    shared_up_weight: torch.Tensor     # [1792, 1280]
    shared_down_weight: torch.Tensor   # [1280, 1792]

    @classmethod
    def from_safetensors(
        cls,
        safetensors_path: Path,
        layer_idx: int,
        config: UnlimitedSVGDecoderConfig = UnlimitedSVGDecoderConfig(),
        dtype: torch.dtype = torch.float32,
    ) -> MoELayerWeights:
        prefix = f"model.layers.{layer_idx}.mlp"
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            router_w = f.get_tensor(f"{prefix}.gate.weight").to(dtype).contiguous()
            gate_list = []
            up_list = []
            down_list = []
            for e in range(config.n_routed_experts):
                gate_list.append(f.get_tensor(f"{prefix}.experts.{e}.gate_proj.weight").to(dtype))
                up_list.append(f.get_tensor(f"{prefix}.experts.{e}.up_proj.weight").to(dtype))
                down_list.append(f.get_tensor(f"{prefix}.experts.{e}.down_proj.weight").to(dtype))
            shared_gate = f.get_tensor(f"{prefix}.shared_experts.gate_proj.weight").to(dtype).contiguous()
            shared_up = f.get_tensor(f"{prefix}.shared_experts.up_proj.weight").to(dtype).contiguous()
            shared_down = f.get_tensor(f"{prefix}.shared_experts.down_proj.weight").to(dtype).contiguous()

        return cls(
            layer_idx=layer_idx,
            router_weight=router_w,
            routed_gate_weight=torch.stack(gate_list, dim=0).contiguous(),
            routed_up_weight=torch.stack(up_list, dim=0).contiguous(),
            routed_down_weight=torch.stack(down_list, dim=0).contiguous(),
            shared_gate_weight=shared_gate,
            shared_up_weight=shared_up,
            shared_down_weight=shared_down,
        )

    @classmethod
    def synthetic(
        cls,
        config: UnlimitedSVGDecoderConfig,
        *,
        seed: int = 42,
        std: float = 0.02,
        dtype: torch.dtype = torch.float32,
    ) -> MoELayerWeights:
        g = torch.Generator().manual_seed(seed)
        d = config.hidden_size
        e = config.n_routed_experts
        h = config.moe_intermediate_size
        hs = config.shared_intermediate_size
        return cls(
            layer_idx=1,
            router_weight=torch.randn((e, d), generator=g, dtype=dtype) * std,
            routed_gate_weight=torch.randn((e, h, d), generator=g, dtype=dtype) * std,
            routed_up_weight=torch.randn((e, h, d), generator=g, dtype=dtype) * std,
            routed_down_weight=torch.randn((e, d, h), generator=g, dtype=dtype) * std,
            shared_gate_weight=torch.randn((hs, d), generator=g, dtype=dtype) * std,
            shared_up_weight=torch.randn((hs, d), generator=g, dtype=dtype) * std,
            shared_down_weight=torch.randn((d, hs), generator=g, dtype=dtype) * std,
        )


def validate_decoder_config(config: UnlimitedSVGDecoderConfig) -> None:
    """Explicitly validates UnlimitedSVGDecoderConfig invariants and rejects unsupported options."""
    if config.use_mla:
        raise ValueError(
            "use_mla=True is not supported; Unlimited-SVG/DeepSeek-OCR decoder uses standard Llama MHA (use_mla=False)."
        )
    if config.scoring_func != "softmax":
        raise ValueError(f"Unsupported scoring_func={config.scoring_func!r}; only 'softmax' is supported.")
    if config.topk_method != "greedy":
        raise ValueError(f"Unsupported topk_method={config.topk_method!r}; only 'greedy' is supported.")
    if config.moe_layer_freq < 1:
        raise ValueError(f"moe_layer_freq must be >= 1, got {config.moe_layer_freq}.")
    if config.num_key_value_heads <= 0 or config.num_attention_heads % config.num_key_value_heads != 0:
        raise ValueError(
            f"num_attention_heads ({config.num_attention_heads}) must be a positive multiple of "
            f"num_key_value_heads ({config.num_key_value_heads})."
        )
    if config.num_experts_per_tok <= 0 or config.num_experts_per_tok > config.n_routed_experts:
        raise ValueError(
            f"num_experts_per_tok ({config.num_experts_per_tok}) must be in [1, {config.n_routed_experts}]."
        )


def _swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return F.linear(F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), w_down)


class BaiduReferenceMoE(nn.Module):
    """Implementation 1: Original PyTorch reference matching modeling_deepseekv2.py.

    Matches `MoEGate` + `DeepseekV2MoE`:
    - Router logits & softmax strictly in FP32, no bias (`scoring_func="softmax"`, `topk_method="greedy"`).
    - Top-k selection (`k=6`), `norm_topk_prob=False`, `routed_scaling_factor=1.0`.
    - Routed experts: SwiGLU (`silu`), FP32 weighted sum, cast back to input dtype.
    - Shared experts: single fused SwiGLU MLP of width `2 * 896 = 1792`, added unconditionally.
    """

    def __init__(self, weights: MoELayerWeights, config: UnlimitedSVGDecoderConfig):
        super().__init__()
        validate_decoder_config(config)
        self.config = config
        self.register_buffer("router_weight", weights.router_weight)
        self.register_buffer("routed_gate_weight", weights.routed_gate_weight)
        self.register_buffer("routed_up_weight", weights.routed_up_weight)
        self.register_buffer("routed_down_weight", weights.routed_down_weight)
        self.register_buffer("shared_gate_weight", weights.shared_gate_weight)
        self.register_buffer("shared_up_weight", weights.shared_up_weight)
        self.register_buffer("shared_down_weight", weights.shared_down_weight)

    def route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hdim)
        logits = F.linear(x_flat.to(torch.float32), self.router_weight.to(torch.float32), None)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=True)
        if self.config.norm_topk_prob and self.config.num_experts_per_tok > 1:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.config.routed_scaling_factor
        return topk_weight.reshape(bsz, seq_len, -1), topk_idx.reshape(bsz, seq_len, -1)

    def forward_routed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        bsz, seq_len, hdim = hidden_states.shape
        topk_weight, topk_idx = self.route(hidden_states)
        x_flat = hidden_states.reshape(-1, hdim)
        w_flat = topk_weight.reshape(-1, self.config.num_experts_per_tok)
        idx_flat = topk_idx.reshape(-1, self.config.num_experts_per_tok)

        # Match modeling_deepseekv2.py `moe_infer`: group tokens by expert, accumulate in fp32.
        out = torch.zeros_like(x_flat, dtype=torch.float32)
        for e in range(self.config.n_routed_experts):
            tok_pos, slot_pos = torch.where(idx_flat == e)
            if tok_pos.numel() == 0:
                continue
            y_e = _swiglu(
                x_flat[tok_pos],
                self.routed_gate_weight[e],
                self.routed_up_weight[e],
                self.routed_down_weight[e],
            )
            out.index_add_(0, tok_pos, y_e.to(torch.float32) * w_flat[tok_pos, slot_pos].unsqueeze(-1))
        return out.to(orig_dtype).reshape(bsz, seq_len, hdim)

    def forward_shared(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _swiglu(hidden_states, self.shared_gate_weight, self.shared_up_weight, self.shared_down_weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_routed(hidden_states) + self.forward_shared(hidden_states)


class ExplicitSparseMoE(nn.Module):
    """Implementation 3: Pure-PyTorch per-token explicit sparse top-6 evaluation."""

    def __init__(self, weights: MoELayerWeights, config: UnlimitedSVGDecoderConfig):
        super().__init__()
        validate_decoder_config(config)
        self.config = config
        self.register_buffer("router_weight", weights.router_weight)
        self.register_buffer("routed_gate_weight", weights.routed_gate_weight)
        self.register_buffer("routed_up_weight", weights.routed_up_weight)
        self.register_buffer("routed_down_weight", weights.routed_down_weight)
        self.register_buffer("shared_gate_weight", weights.shared_gate_weight)
        self.register_buffer("shared_up_weight", weights.shared_up_weight)
        self.register_buffer("shared_down_weight", weights.shared_down_weight)

    def forward_routed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hdim)
        scores = F.linear(x_flat.float(), self.router_weight.float()).softmax(dim=-1)
        topk_w, topk_i = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=True)
        if self.config.norm_topk_prob and self.config.num_experts_per_tok > 1:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.routed_scaling_factor != 1.0:
            topk_w = topk_w * float(self.config.routed_scaling_factor)
        out = torch.zeros_like(x_flat, dtype=torch.float32)
        for t in range(x_flat.shape[0]):
            xt = x_flat[t : t + 1]
            acc = torch.zeros((1, hdim), dtype=torch.float32, device=xt.device)
            for j in range(self.config.num_experts_per_tok):
                e = int(topk_i[t, j].item())
                ye = _swiglu(
                    xt,
                    self.routed_gate_weight[e],
                    self.routed_up_weight[e],
                    self.routed_down_weight[e],
                )
                acc = acc + ye.float() * topk_w[t, j]
            out[t] = acc[0]
        return out.to(hidden_states.dtype).reshape(bsz, seq_len, hdim)

    def forward_shared(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _swiglu(hidden_states, self.shared_gate_weight, self.shared_up_weight, self.shared_down_weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_routed(hidden_states) + self.forward_shared(hidden_states)


class DenseAllExpertsMoE(nn.Module):
    """Implementation 2: Dense all-64-experts implementation (exportable to LiteRT).

    Matches the `uocr_decoder.FusedMoE` / `mlboydaisuke` dense strategy:
    fuses all 64 experts into `experts_gate_up` (`[64*2*896, 1280]`) and
    `experts_down` (`[1280, 64*896]`), using `torch.ops.tfl.topk_v2` + `EQUAL`
    masking so every token evaluates all 64 experts.
    """

    def __init__(
        self,
        weights: MoELayerWeights,
        config: UnlimitedSVGDecoderConfig,
        *,
        include_routed: bool = True,
        include_shared: bool = True,
    ):
        super().__init__()
        validate_decoder_config(config)
        self.config = config
        self.include_routed = include_routed
        self.include_shared = include_shared
        self.n_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.h_moe = config.moe_intermediate_size

        self.router = nn.Linear(config.hidden_size, config.n_routed_experts, bias=False)
        self.router.weight.data.copy_(weights.router_weight)

        # Interleave [gate_e, up_e] or stack [all_gates, all_ups] into [E * 2 * H, D]
        gate_up = torch.cat([weights.routed_gate_weight, weights.routed_up_weight], dim=1)  # [E, 2H, D]
        self.experts_gate_up = nn.Linear(config.hidden_size, self.n_experts * 2 * self.h_moe, bias=False)
        self.experts_gate_up.weight.data.copy_(gate_up.reshape(self.n_experts * 2 * self.h_moe, config.hidden_size))

        # Down projection: [D, E * H] from [E, D, H] -> permute(1, 0, 2).reshape(D, E * H)
        down_mat = weights.routed_down_weight.permute(1, 0, 2).contiguous().reshape(config.hidden_size, self.n_experts * self.h_moe)
        self.experts_down = nn.Linear(self.n_experts * self.h_moe, config.hidden_size, bias=False)
        self.experts_down.weight.data.copy_(down_mat)

        self.shared_gate = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
        self.shared_up = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
        self.shared_down = nn.Linear(config.shared_intermediate_size, config.hidden_size, bias=False)
        self.shared_gate.weight.data.copy_(weights.shared_gate_weight)
        self.shared_up.weight.data.copy_(weights.shared_up_weight)
        self.shared_down.weight.data.copy_(weights.shared_down_weight)

        self.register_buffer("expert_arange", torch.arange(self.n_experts, dtype=torch.int32).reshape(1, self.n_experts, 1))

    def _route_dense_mask(self, x_flat: torch.Tensor) -> torch.Tensor:
        # x_flat: [T, D] -> dense weights [T, E, 1]
        scores = torch.softmax(self.router(x_flat), dim=-1)  # [T, E]
        top_w, top_i = torch.ops.tfl.topk_v2(scores, self.top_k)  # [T, K] f32, [T, K] i32
        if self.config.norm_topk_prob and self.top_k > 1:
            top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.routed_scaling_factor != 1.0:
            top_w = top_w * float(self.config.routed_scaling_factor)
        # Build [T, E] sparse-to-dense mask using rank-3 broadcast EQUAL (no scatter/gather_nd)
        # top_i: [T, 1, K], expert_arange: [1, E, 1] -> eq: [T, E, K]
        eq = (top_i.unsqueeze(1) == self.expert_arange).to(torch.float32)
        dense_w = (eq * top_w.unsqueeze(1)).sum(dim=-1, keepdim=True)  # [T, E, 1]
        return dense_w

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [1, S, D]
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(bsz * seq_len, hdim)
        out = None
        if self.include_routed:
            dense_w = self._route_dense_mask(x_flat)  # [T, E, 1]
            gu = self.experts_gate_up(x_flat).reshape(bsz * seq_len, self.n_experts, 2 * self.h_moe)
            g, u = torch.split(gu, self.h_moe, dim=-1)
            act = (F.silu(g) * u) * dense_w  # [T, E, H]
            routed = self.experts_down(act.reshape(bsz * seq_len, self.n_experts * self.h_moe))
            out = routed
        if self.include_shared:
            shared = self.shared_down(F.silu(self.shared_gate(x_flat)) * self.shared_up(x_flat))
            out = shared if out is None else (out + shared)
        return out.reshape(bsz, seq_len, hdim)


class LiteRTNativeSparseMoE(nn.Module):
    """Implementation 4: LiteRT-Torch 0.11.1 native sparse `CUSTOM "moe"` implementation.

    Uses:
    - FP32 router linear (`nn.Linear`, excluded from quantization in quantizer recipe)
    - FP32 softmax + `torch.ops.tfl.topk_v2(scores, 6)` emitting `INT32` indices
    - `litert_torch.generative.layers.moe.moe_experts(..., activation="silu", weight_type="fp32")`
      with OHWI weights `[out, E, 1, in]` and `per_expert_scale = ones([1, 1, 1, E])`
    - Parallel bias-free fused shared expert SwiGLU MLP (`1792` width)
    - Optional `two_consumer_guard` (from Apache-2.0 `john-rocky/hf-to-litertlm` moeop)
    - Optional `return_routing=True` mode to inspect router outputs directly from the exported graph
    """

    def __init__(
        self,
        weights: MoELayerWeights,
        config: UnlimitedSVGDecoderConfig,
        *,
        include_routed: bool = True,
        include_shared: bool = True,
        two_consumer_guard: bool = False,
        return_routing: bool = False,
    ):
        super().__init__()
        validate_decoder_config(config)
        self.config = config
        self.include_routed = include_routed
        self.include_shared = include_shared
        self.two_consumer_guard = two_consumer_guard
        self.return_routing = return_routing

        self.router = nn.Linear(config.hidden_size, config.n_routed_experts, bias=False)
        self.router.weight.data.copy_(weights.router_weight)

        # OHWI layout expected by litert_torch.generative.layers.moe.moe_experts:
        #   gate/up: [moe_intermediate_size, n_routed_experts, 1, hidden_size]
        #   down:    [hidden_size, n_routed_experts, 1, moe_intermediate_size]
        self.register_buffer("ff_gate_weight", litert_moe.flatten_expert_weight(weights.routed_gate_weight))
        self.register_buffer("ff1_weight", litert_moe.flatten_expert_weight(weights.routed_up_weight))
        self.register_buffer("linear_weight", litert_moe.flatten_expert_weight(weights.routed_down_weight))
        self.register_buffer(
            "per_expert_scale",
            torch.full((1, 1, 1, config.n_routed_experts), float(config.routed_scaling_factor), dtype=torch.float32),
        )

        self.shared_gate = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
        self.shared_up = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
        self.shared_down = nn.Linear(config.shared_intermediate_size, config.hidden_size, bias=False)
        self.shared_gate.weight.data.copy_(weights.shared_gate_weight)
        self.shared_up.weight.data.copy_(weights.shared_up_weight)
        self.shared_down.weight.data.copy_(weights.shared_down_weight)

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: [1, S, D]
        bsz, seq_len, hdim = hidden_states.shape
        x_flat = hidden_states.reshape(bsz * seq_len, hdim)

        top_w = None
        top_i = None
        routed = None
        if self.include_routed or self.return_routing:
            scores = torch.softmax(self.router(x_flat), dim=-1)  # [S, E] fp32
            top_w_2d, top_i_2d = torch.ops.tfl.topk_v2(scores, self.config.num_experts_per_tok)
            if self.config.norm_topk_prob and self.config.num_experts_per_tok > 1:
                top_w_2d = top_w_2d / (top_w_2d.sum(dim=-1, keepdim=True) + 1e-20)
            top_w = top_w_2d.reshape(bsz, seq_len, self.config.num_experts_per_tok)
            top_i = top_i_2d.reshape(bsz, seq_len, self.config.num_experts_per_tok)

        if self.include_routed:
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

        shared = None
        if self.include_shared:
            shared = self.shared_down(
                F.silu(self.shared_gate(x_flat)) * self.shared_up(x_flat)
            ).reshape(bsz, seq_len, hdim)

        if routed is not None and shared is not None:
            if self.two_consumer_guard:
                half = routed * 0.5
                out = shared + (half + (routed - half))
            else:
                out = routed + shared
        elif routed is not None:
            out = routed
        else:
            out = shared

        if self.return_routing:
            ret_w = (
                top_w * float(self.config.routed_scaling_factor)
                if self.config.routed_scaling_factor != 1.0
                else top_w
            )
            return out, ret_w, top_i
        return out
