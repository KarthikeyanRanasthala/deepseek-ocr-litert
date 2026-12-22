"""End-to-end synthetic multi-signature test for Milestone 3 SparseUnlimitedSVGDecoder + placeholder grafting."""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import litert_torch
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from litert_quantizer import qtyping

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_sparse_decoder import validate_exported_decoder_graph  # noqa: E402

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import (
    inspect_tflite_graph,
    quantize_tflite,
)
from deepseek_ocr_litert.moe_implementations import BaiduReferenceMoE, MoELayerWeights
from deepseek_ocr_litert.parity import compute_parity_metrics, compute_routing_agreement
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    RMSNorm,
    SparseUnlimitedSVGDecoder,
    _quantize_moe_weight,
    graft_moe_weights,
    is_moe_layer,
    make_sample_kwargs,
)


TINY_CFG = UnlimitedSVGDecoderConfig(
    vocab_size=256,
    hidden_size=128,
    num_hidden_layers=2,  # Layer 0 dense, Layer 1 sparse MoE
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=32,
    intermediate_size=192,
    moe_intermediate_size=64,
    n_routed_experts=8,
    n_shared_experts=2,
    num_experts_per_tok=2,
    first_k_dense_replace=1,
    export_max_seq_len=32,
)


class IndependentLlamaMoEDecoderOracle:
    """Completely independent Llama NeoX MHA/GQA + BaiduReferenceMoE reference oracle.

    Shares ZERO forward-pass code with `SparseUnlimitedSVGDecoder` (computes RMSNorm,
    NeoX half-split RoPE, causal attention, KV cache updates, SwiGLU dense MLP, and
    BaiduReferenceMoE from raw state_dict weight tensors). Also supports negative mutation
    flags to prove our parity checks catch architectural regressions.
    """

    def __init__(
        self,
        config: UnlimitedSVGDecoderConfig,
        state_dict: dict[str, torch.Tensor],
        moe_weights_by_layer: dict[int, MoELayerWeights],
        *,
        max_seq_len: int = 32,
    ):
        self.cfg = config
        self.sd = {k: v.detach().clone().float() for k, v in state_dict.items()}
        self.moe_oracles = {
            li: BaiduReferenceMoE(mw, config).eval() for li, mw in moe_weights_by_layer.items()
        }
        self.max_seq_len = max_seq_len

    @staticmethod
    def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_f32 = x.float()
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        return (x_f32 * torch.rsqrt(var + eps)).to(x.dtype) * weight.to(x.dtype)

    def _neox_rope(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        disable_rope: bool = False,
        flip_rope_sin: bool = False,
    ) -> torch.Tensor:
        if disable_rope:
            return x
        d = self.cfg.head_dim
        inv_freq = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        freqs = torch.outer(positions.float(), inv_freq)  # [T, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, D]
        cos = emb.cos().reshape(1, 1, -1, d)
        sin = emb.sin().reshape(1, 1, -1, d)
        if flip_rope_sin:
            sin = -sin
        x1 = x[..., : d // 2]
        x2 = x[..., d // 2 :]
        rot_half = torch.cat([-x2, x1], dim=-1)
        return x * cos + rot_half * sin

    @torch.no_grad()
    def forward_step(
        self,
        embeddings: torch.Tensor,
        input_pos: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        *,
        drop_routed_experts: bool = False,
        drop_shared_experts: bool = False,
        disable_rope: bool = False,
        flip_rope_sin: bool = False,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = embeddings.shape
        h = embeddings.float()
        out_k: list[torch.Tensor] = []
        out_v: list[torch.Tensor] = []
        n_q = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        n_rep = n_q // n_kv
        hd = self.cfg.head_dim
        pos_start = int(input_pos[0].item())

        for li in range(self.cfg.num_hidden_layers):
            p = f"layers.{li}"
            hn = self._rmsnorm(h, self.sd[f"{p}.input_layernorm.weight"], self.cfg.rms_norm_eps)
            qb = self.sd.get(f"{p}.self_attn.q_proj.bias")
            kb = self.sd.get(f"{p}.self_attn.k_proj.bias")
            vb = self.sd.get(f"{p}.self_attn.v_proj.bias")
            ob = self.sd.get(f"{p}.self_attn.o_proj.bias")

            q = F.linear(hn, self.sd[f"{p}.self_attn.q_proj.weight"], qb).reshape(bsz, seq_len, n_q, hd).transpose(1, 2)
            k = F.linear(hn, self.sd[f"{p}.self_attn.k_proj.weight"], kb).reshape(bsz, seq_len, n_kv, hd).transpose(1, 2)
            v = F.linear(hn, self.sd[f"{p}.self_attn.v_proj.weight"], vb).reshape(bsz, seq_len, n_kv, hd).transpose(1, 2)

            q = self._neox_rope(q, input_pos, disable_rope=disable_rope, flip_rope_sin=flip_rope_sin)
            k = self._neox_rope(k, input_pos, disable_rope=disable_rope, flip_rope_sin=flip_rope_sin)

            kc = k_caches[li].clone().float()
            vc = v_caches[li].clone().float()
            kc[:, :, pos_start : pos_start + seq_len, :] = k
            vc[:, :, :, pos_start : pos_start + seq_len] = v.transpose(-1, -2)
            out_k.append(kc)
            out_v.append(vc)

            k_attn = kc.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kc
            v_attn = vc.repeat_interleave(n_rep, dim=1).transpose(-1, -2) if n_rep > 1 else vc.transpose(-1, -2)

            cache_pos = torch.arange(self.max_seq_len, dtype=torch.int32).reshape(1, 1, 1, self.max_seq_len)
            causal_mask = torch.where(cache_pos <= input_pos.reshape(1, 1, -1, 1), 0.0, -1e9)
            scores = torch.matmul(q, k_attn.transpose(-1, -2)) / math.sqrt(hd) + causal_mask
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v_attn).transpose(1, 2).reshape(bsz, seq_len, n_q * hd)
            h = h + F.linear(attn, self.sd[f"{p}.self_attn.o_proj.weight"], ob)

            hn2 = self._rmsnorm(h, self.sd[f"{p}.post_attention_layernorm.weight"], self.cfg.rms_norm_eps)
            if not is_moe_layer(li, self.cfg):
                gate = F.linear(hn2, self.sd[f"{p}.mlp.gate_proj.weight"])
                up = F.linear(hn2, self.sd[f"{p}.mlp.up_proj.weight"])
                mlp_out = F.linear(F.silu(gate) * up, self.sd[f"{p}.mlp.down_proj.weight"])
            else:
                moe = self.moe_oracles[li]
                routed = torch.zeros_like(hn2) if drop_routed_experts else moe.forward_routed(hn2)
                shared = torch.zeros_like(hn2) if drop_shared_experts else moe.forward_shared(hn2)
                mlp_out = routed + shared
            h = h + mlp_out

        last_h = self._rmsnorm(h[:, -1:, :], self.sd["norm.weight"], self.cfg.rms_norm_eps)
        logits = F.linear(last_h, self.sd["lm_head.weight"])
        res: dict[str, torch.Tensor] = {"logits": logits}
        for li in range(self.cfg.num_hidden_layers):
            res[f"kv_cache_k_{li}"] = out_k[li]
            res[f"kv_cache_v_{li}"] = out_v[li]
        return res


def _build_tiny_decoder_and_oracle(seed: int = 42, cfg: UnlimitedSVGDecoderConfig = TINY_CFG):
    torch.manual_seed(seed)
    ref_dec = SparseUnlimitedSVGDecoder(cfg, max_seq_len=cfg.export_max_seq_len, placeholder_moe=False, use_gpu_sdpa_composites=False).eval()
    moe_by_layer: dict[int, MoELayerWeights] = {}
    for li, layer in enumerate(ref_dec.layers):
        if layer.is_moe:
            mw = MoELayerWeights.synthetic(cfg, seed=100 + li, std=0.05)
            moe_by_layer[li] = mw
            layer.mlp.router.weight.data.copy_(mw.router_weight)
            layer.mlp.shared_experts.gate_proj.weight.data.copy_(mw.shared_gate_weight)
            layer.mlp.shared_experts.up_proj.weight.data.copy_(mw.shared_up_weight)
            layer.mlp.shared_experts.down_proj.weight.data.copy_(mw.shared_down_weight)
            layer.mlp.ff_gate_weight.copy_(mw.routed_gate_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
            layer.mlp.ff1_weight.copy_(mw.routed_up_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
            layer.mlp.linear_weight.copy_(mw.routed_down_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
    oracle = IndependentLlamaMoEDecoderOracle(cfg, ref_dec.state_dict(), moe_by_layer, max_seq_len=cfg.export_max_seq_len)
    return ref_dec, moe_by_layer, oracle


def _run_sig(compiled, sig_name: str, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    sig_idx = compiled.get_signature_index(sig_name)
    in_det = compiled.get_input_tensor_details(sig_name)
    out_det = compiled.get_output_tensor_details(sig_name)
    in_bufs = compiled.create_input_buffers(sig_idx)
    out_bufs = compiled.create_output_buffers(sig_idx)
    for buf, name in zip(in_bufs, in_det.keys()):
        buf.write(np.ascontiguousarray(feed[name]))
    compiled.run_by_index(sig_idx, in_bufs, out_bufs)
    return {
        name: buf.read(int(np.prod(det["shape"])), np.dtype(det["dtype"])).reshape(det["shape"])
        for buf, (name, det) in zip(out_bufs, out_det.items())
    }


@pytest.mark.parametrize(
    "moe_bits,gran,use_gpu_sdpa",
    [
        (None, "FP32", False),
        (8, "CHANNELWISE", False),
        (4, "BLOCKWISE_32", False),
        (8, "CHANNELWISE", True),
        (4, "BLOCKWISE_32", True),
    ],
)
def test_multi_signature_stub_graft_and_gpu_parity(tmp_path: Path, moe_bits, gran, use_gpu_sdpa):
    ref_dec, moe_by_layer, oracle = _build_tiny_decoder_and_oracle(seed=42, cfg=TINY_CFG)
    moe_w = moe_by_layer[1]

    # Build stub decoder sharing identical non-MoE weights, but placeholder MoE weights
    stub_dec = SparseUnlimitedSVGDecoder(
        TINY_CFG, max_seq_len=32, placeholder_moe=True, use_gpu_sdpa_composites=use_gpu_sdpa
    ).eval()
    sd = {k: v for k, v in ref_dec.state_dict().items() if not any(s in k for s in ("ff_gate_weight", "ff1_weight", "linear_weight"))}
    stub_dec.load_state_dict(sd, strict=False)

    prefill_wrap = DecoderSignatureWrapper(stub_dec, return_logits=not use_gpu_sdpa).eval()
    decode_wrap = DecoderSignatureWrapper(stub_dec, return_logits=True).eval()
    prefill_kw = make_sample_kwargs(TINY_CFG, seq_len=8, max_seq_len=32, use_gpu_sdpa_composites=use_gpu_sdpa)
    decode_kw = make_sample_kwargs(TINY_CFG, seq_len=1, max_seq_len=32, use_gpu_sdpa_composites=use_gpu_sdpa)

    stub_path = tmp_path / "stub.tflite"
    edge = (
        litert_torch.signature("prefill_8", prefill_wrap, sample_kwargs=prefill_kw)
        .signature("decode", decode_wrap, sample_kwargs=decode_kw)
        .convert()
    )
    edge.export(str(stub_path))

    if moe_bits is not None:
        from litert_quantizer import recipe as recipe_lib, recipe_manager

        rm = recipe_manager.RecipeManager()
        rm.add_dynamic_config(regex=".*", operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED, num_bits=8)
        rm.add_quantization_config(
            regex=".*",
            operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
            algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
            op_config=qtyping.OpQuantizationConfig(),
        )
        rm.add_quantization_config(
            regex=r".*router.*",
            operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
            algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
            op_config=qtyping.OpQuantizationConfig(),
        )
        quant_stub = tmp_path / "stub_fc_int8.tflite"
        quantize_tflite(stub_path, quant_stub, rm.get_quantization_recipe())
        graft_src = quant_stub
    else:
        graft_src = stub_path

    def loader(layer: int, proj: str) -> np.ndarray:
        assert layer == 1
        t = {"gate_proj": moe_w.routed_gate_weight, "up_proj": moe_w.routed_up_weight, "down_proj": moe_w.routed_down_weight}[proj]
        return t.permute(1, 0, 2).unsqueeze(2).contiguous().numpy()

    final_path = tmp_path / f"decoder_{moe_bits}_{gran}.tflite"
    graft_moe_weights(graft_src, final_path, loader, TINY_CFG, num_bits=moe_bits, granularity_name=gran)

    info = inspect_tflite_graph(final_path)
    assert info["num_subgraphs"] >= 2
    expected_moe = 1 if use_gpu_sdpa else 2
    assert info["moe_op_count"] == expected_moe

    # Run mandatory post-export graph validator on quantized exports
    if moe_bits is not None:
        mq_key = "int8_ch" if moe_bits == 8 else "int4_b32"
        val = validate_exported_decoder_graph(
            final_path,
            config=TINY_CFG,
            moe_quant=mq_key,
            vocab_quant="int8_ch",
            max_seq_len=32,
            use_gpu_sdpa_composites=use_gpu_sdpa,
        )
        assert val["total_moe_ops"] == expected_moe

    # Compute independent oracle ground truth across prefill (8 tokens) + 3 sequential decode steps (pos=8,9,10)
    g = torch.Generator().manual_seed(77)
    emb_p = torch.randn((1, 8, TINY_CFG.hidden_size), generator=g, dtype=torch.float32) * 0.5
    pos_p = torch.arange(8, dtype=torch.int32)
    k0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]
    v0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]

    oracle_p = oracle.forward_step(emb_p, pos_p, k0, v0)
    dec_embs = [torch.randn((1, 1, TINY_CFG.hidden_size), generator=g, dtype=torch.float32) * 0.5 for _ in range(3)]
    oracle_steps = []
    cur_k = [oracle_p["kv_cache_k_0"], oracle_p["kv_cache_k_1"]]
    cur_v = [oracle_p["kv_cache_v_0"], oracle_p["kv_cache_v_1"]]
    for step_idx, emb_step in enumerate(dec_embs):
        pos_step = torch.tensor([8 + step_idx], dtype=torch.int32)
        o_step = oracle.forward_step(emb_step, pos_step, cur_k, cur_v)
        oracle_steps.append(o_step)
        cur_k = [o_step["kv_cache_k_0"], o_step["kv_cache_k_1"]]
        cur_v = [o_step["kv_cache_v_0"], o_step["kv_cache_v_1"]]

    # Verify tightened bounds per precision tier
    if moe_bits is None:
        min_cos, max_rel_l2, max_abs, kv_rel_l2 = 0.999999, 1e-4, 1e-3, 1e-4
    elif moe_bits == 8:
        min_cos, max_rel_l2, max_abs, kv_rel_l2 = 0.995, 0.08, 0.15, 0.05
    else:
        min_cos, max_rel_l2, max_abs, kv_rel_l2 = 0.975, 0.25, 0.40, 0.08

    from ai_edge_litert import compiled_model as cm

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(enforce_f32=True, constant_tensor_sharing=True),
    )
    compiled = cm.CompiledModel.from_file(str(final_path), options=opts)
    try:
        assert compiled.is_fully_accelerated() is True

        # For use_gpu_sdpa=True, cross-signature in-place GPU KV aliasing is configured by litert-lm;
        # verify 100% GPU compilation above and run multi-step numerical + KV cache parity via CPU decomposition.
        runner = (
            cm.CompiledModel.from_file(
                str(final_path), options=cm.Options(hardware_accelerators=cm.HardwareAccelerator.CPU)
            )
            if use_gpu_sdpa
            else compiled
        )
        try:
            cache_pos = np.arange(32, dtype=np.int32).reshape(1, 1, 1, 32)
            p_feed = {
                "embeddings": emb_p.numpy(),
                "input_pos": pos_p.numpy(),
                "kv_cache_k_0": k0[0].numpy(),
                "kv_cache_k_1": k0[1].numpy(),
                "kv_cache_v_0": v0[0].numpy(),
                "kv_cache_v_1": v0[1].numpy(),
            }
            if use_gpu_sdpa:
                p_feed["mask"] = (cache_pos > pos_p.numpy().reshape(1, 1, 8, 1)).astype(np.float32) * (-10000.0)
                p_feed["param_tensor"] = np.array([[[[0, 8, 8, 8, 0, 0, 0]]]], dtype=np.int32)
            p_outs = _run_sig(runner, "prefill_8", p_feed)

            # Explicit KV-cache equality checks on populated prefill slots [0:8]
            for li in range(2):
                pm_k = compute_parity_metrics(oracle_p[f"kv_cache_k_{li}"][:, :, :8, :].numpy(), p_outs[f"kv_cache_k_{li}"][:, :, :8, :])
                pm_v = compute_parity_metrics(oracle_p[f"kv_cache_v_{li}"][:, :, :, :8].numpy(), p_outs[f"kv_cache_v_{li}"][:, :, :, :8])
                assert pm_k.rel_l2_err < kv_rel_l2, f"Prefill kv_cache_k_{li} mismatch: {pm_k}"
                assert pm_v.rel_l2_err < kv_rel_l2, f"Prefill kv_cache_v_{li} mismatch: {pm_v}"
                if moe_bits is None:
                    assert pm_k.max_abs_err < 1e-4 and pm_v.max_abs_err < 1e-4

            if not use_gpu_sdpa:
                pm_p = compute_parity_metrics(oracle_p["logits"].numpy(), p_outs["logits"])
                assert pm_p.nan_count == 0 and pm_p.inf_count == 0
                assert pm_p.cosine_sim > min_cos and pm_p.rel_l2_err < max_rel_l2 and pm_p.max_abs_err < max_abs, (
                    f"Prefill logits parity failed: {pm_p}"
                )

            # Multi-step sequential decode (pos=8, 9, 10) carrying KV caches forward!
            kv_state = {
                f"kv_cache_{kv}_{li}": p_outs[f"kv_cache_{kv}_{li}"]
                for li in range(2)
                for kv in ("k", "v")
            }
            for step_idx, (emb_step, o_step) in enumerate(zip(dec_embs, oracle_steps)):
                pos_val = 8 + step_idx
                pos_arr = np.array([pos_val], dtype=np.int32)
                d_feed = {"embeddings": emb_step.numpy(), "input_pos": pos_arr, **kv_state}
                if use_gpu_sdpa:
                    d_feed["mask"] = (cache_pos > pos_arr.reshape(1, 1, 1, 1)).astype(np.float32) * (-10000.0)
                    d_feed["param_tensor"] = np.array([[[[pos_val, pos_val + 1, pos_val + 4, 1, 0, 0, 0]]]], dtype=np.int32)
                d_outs = _run_sig(runner, "decode", d_feed)

                # Verify logits against independent oracle at every decode step
                pm_d = compute_parity_metrics(o_step["logits"].numpy(), d_outs["logits"])
                assert pm_d.nan_count == 0 and pm_d.inf_count == 0
                assert pm_d.cosine_sim > min_cos and pm_d.rel_l2_err < max_rel_l2 and pm_d.max_abs_err < max_abs, (
                    f"Decode step {step_idx} (pos={pos_val}) logits parity failed: {pm_d}"
                )

                # Verify updated KV cache slots [0 : pos_val + 1] at every decode step
                valid_len = pos_val + 1
                for li in range(2):
                    pm_k = compute_parity_metrics(
                        o_step[f"kv_cache_k_{li}"][:, :, :valid_len, :].numpy(),
                        d_outs[f"kv_cache_k_{li}"][:, :, :valid_len, :],
                    )
                    pm_v = compute_parity_metrics(
                        o_step[f"kv_cache_v_{li}"][:, :, :, :valid_len].numpy(),
                        d_outs[f"kv_cache_v_{li}"][:, :, :, :valid_len],
                    )
                    assert pm_k.rel_l2_err < kv_rel_l2, f"Step {step_idx} kv_cache_k_{li} mismatch: {pm_k}"
                    assert pm_v.rel_l2_err < kv_rel_l2, f"Step {step_idx} kv_cache_v_{li} mismatch: {pm_v}"
                    if moe_bits is None:
                        assert pm_k.max_abs_err < 1e-4 and pm_v.max_abs_err < 1e-4

                kv_state = {
                    f"kv_cache_{kv}_{li}": d_outs[f"kv_cache_{kv}_{li}"]
                    for li in range(2)
                    for kv in ("k", "v")
                }
        finally:
            if runner is not compiled:
                runner.close()
    finally:
        compiled.close()


def test_negative_mutations_fail_independent_oracle_parity():
    """Negative mutation tests proving parity catches dropped routed/shared experts, disabled RoPE, and flipped RoPE sin."""
    ref_dec, _, oracle = _build_tiny_decoder_and_oracle(seed=99, cfg=TINY_CFG)
    g = torch.Generator().manual_seed(123)
    emb = torch.randn((1, 8, TINY_CFG.hidden_size), generator=g, dtype=torch.float32) * 0.8
    pos = torch.arange(8, dtype=torch.int32)
    k0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]
    v0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]

    with torch.no_grad():
        actual = ref_dec.forward_core(emb, pos, k0, v0, return_logits=True)["logits"].numpy()
        baseline = oracle.forward_step(emb, pos, k0, v0)["logits"].numpy()

    # Sanity: unmutated oracle matches SparseUnlimitedSVGDecoder to machine precision
    pm_ok = compute_parity_metrics(baseline, actual)
    assert pm_ok.max_abs_err < 1e-5 and pm_ok.rel_l2_err < 1e-5

    # Every negative mutation MUST cause a clear parity failure (rel_l2_err >> 1e-3)
    for mut_name, mut_kw in (
        ("drop_routed_experts", {"drop_routed_experts": True}),
        ("drop_shared_experts", {"drop_shared_experts": True}),
        ("disable_rope", {"disable_rope": True}),
        ("flip_rope_sin", {"flip_rope_sin": True}),
    ):
        mut_logits = oracle.forward_step(emb, pos, k0, v0, **mut_kw)["logits"].numpy()
        pm_mut = compute_parity_metrics(mut_logits, actual)
        assert pm_mut.rel_l2_err > 1e-2, f"Mutation {mut_name} was NOT detected (rel_l2={pm_mut.rel_l2_err})!"


@pytest.mark.parametrize("num_bits,gran", [(4, "BLOCKWISE_32"), (8, "CHANNELWISE")])
def test_quantize_moe_weight_scale_floor_requantization(num_bits: int, gran: str):
    """Verify _quantize_moe_weight floors scales BEFORE quantizing with zero warnings and accurate tiny/zero blocks."""
    # Shape: [out=8, E=4, 1, in=128] -> 4 blocks of 32 along axis=3
    w = np.zeros((8, 4, 1, 128), dtype=np.float32)
    rng = np.random.default_rng(7)
    # Block 0 (0:32): all zeros
    # Block 1 (32:64): tiny values (1e-5 < 0.5 * 2^-14)
    w[:, :, :, 32:64] = 1e-5
    # Block 2 (64:96): sub-floor values (~4e-5 -> rounds to +/-1 at scale=2^-14)
    w[:, :, :, 64:96] = 4e-5
    # Block 3 (96:128): normal weights (std=0.05)
    w[:, :, :, 96:128] = rng.normal(0.0, 0.05, size=(8, 4, 1, 32)).astype(np.float32)

    floor = 2.0**-14
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        params = _quantize_moe_weight(w, num_bits=num_bits, granularity_name=gran, floor_zero_scales=floor)

    assert params.scale is not None and params.quantized_data is not None
    assert np.all(np.isfinite(params.scale))
    assert np.all(params.scale >= floor - 1e-12)
    q = np.asarray(params.quantized_data)
    assert q.shape == w.shape

    if gran == "BLOCKWISE_32":
        # All-zero block and 1e-5 block must quantize cleanly to 0 (NO 43x blowup to +/-7!)
        np.testing.assert_array_equal(q[:, :, :, 0:32], 0)
        np.testing.assert_array_equal(q[:, :, :, 32:64], 0)
        # 4e-5 / 2^-14 = 0.655 -> rounds to 1 (dequant = 6.1e-5, error 2.1e-5 << old 4.3e-4)
        np.testing.assert_array_equal(q[:, :, :, 64:96], 1)
        scale_b = np.repeat(params.scale, 32, axis=-1)
        deq = q.astype(np.float32) * scale_b
        assert float(np.max(np.abs(deq[:, :, :, :96] - w[:, :, :, :96]))) <= floor

    # Pure all-zero tensor across all channels/blocks must also work with zero warnings
    w_zero = np.zeros((4, 2, 1, 64), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p_zero = _quantize_moe_weight(w_zero, num_bits=num_bits, granularity_name=gran, floor_zero_scales=floor)
    assert np.all(p_zero.scale >= floor - 1e-12)
    np.testing.assert_array_equal(p_zero.quantized_data, 0)


def test_parity_compute_routing_agreement_strict_validation():
    """compute_routing_agreement rejects mismatched shapes, NaN/Inf weights, negative/float/duplicate indices."""
    r_ids = np.array([[1, 3], [0, 2]], dtype=np.int32)
    t_ids = np.array([[3, 1], [0, 2]], dtype=np.int32)
    r_w = np.array([[0.4, 0.2], [0.5, 0.1]], dtype=np.float32)
    t_w = np.array([[0.2, 0.4], [0.5, 0.1]], dtype=np.float32)
    ok = compute_routing_agreement(r_ids, t_ids, r_w, t_w)
    assert ok["exact_set_match_rate"] == 1.0
    assert ok["exact_ordered_match_rate"] == 0.5
    assert ok["max_weight_abs_err_aligned"] < 1e-6

    # Shape mismatch must NOT broadcast to match_rate=2.0
    with pytest.raises(ValueError, match="identical shapes"):
        compute_routing_agreement(r_ids[:1], t_ids, r_w[:1], t_w)
    # NaN weight must NOT silently yield 0.0 error
    bad_w = t_w.copy()
    bad_w[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_routing_agreement(r_ids, t_ids, r_w, bad_w)
    # Inf weight rejected
    inf_w = t_w.copy()
    inf_w[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        compute_routing_agreement(r_ids, t_ids, r_w, inf_w)
    # Negative expert ID rejected
    neg_ids = t_ids.copy()
    neg_ids[1, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        compute_routing_agreement(r_ids, neg_ids, r_w, t_w)
    # Float expert IDs rejected
    with pytest.raises(ValueError, match="integer dtype"):
        compute_routing_agreement(r_ids.astype(np.float32), t_ids, r_w, t_w)
    # Duplicate expert IDs within a single token's top-k rejected
    dup_ids = np.array([[1, 1], [0, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="Duplicate expert indices"):
        compute_routing_agreement(r_ids, dup_ids, r_w, t_w)


def test_rmsnorm_fp32_variance_and_config_field_enforcement():
    """Verify RMSNorm computes FP32 variance (preventing FP16 overflow) and config fields are honored/validated."""
    # 1. RMSNorm FP32 variance prevents FP16 overflow when |x| > 256 (x^2 > 65504)
    rn = RMSNorm(16, eps=1e-6).eval()
    x_f32 = torch.full((1, 2, 16), 300.0, dtype=torch.float32)
    x_f16 = x_f32.to(torch.float16)
    with torch.no_grad():
        y_f32 = rn(x_f32)
        y_f16 = rn(x_f16)
    assert y_f16.dtype == torch.float16
    assert torch.isfinite(y_f16).all(), "RMSNorm overflowed FP16 because variance was not computed in FP32!"
    torch.testing.assert_close(y_f16.float(), y_f32, atol=1e-2, rtol=1e-2)

    # 2. Unsupported config fields MUST raise ValueError
    with pytest.raises(ValueError, match="use_mla"):
        SparseUnlimitedSVGDecoder(UnlimitedSVGDecoderConfig(use_mla=True))
    with pytest.raises(ValueError, match="scoring_func"):
        SparseUnlimitedSVGDecoder(UnlimitedSVGDecoderConfig(scoring_func="sigmoid"))
    with pytest.raises(ValueError, match="topk_method"):
        SparseUnlimitedSVGDecoder(UnlimitedSVGDecoderConfig(topk_method="noaux_tc"))

    # 3. moe_layer_freq=2, GQA num_key_value_heads=2, attention_bias=True match independent oracle!
    gqa_cfg = UnlimitedSVGDecoderConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,  # layer 0 dense, layer 1 dense (1%2!=0), layer 2 MoE, layer 3 dense
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=96,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        moe_layer_freq=2,
        attention_bias=True,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        export_max_seq_len=16,
    )
    dec, _, oracle = _build_tiny_decoder_and_oracle(seed=17, cfg=gqa_cfg)
    assert [layer.is_moe for layer in dec.layers] == [False, False, True, False]
    assert dec.layers[0].self_attn.k_proj.out_features == 2 * 16
    assert dec.layers[0].self_attn.q_proj.bias is not None
    # Give non-zero biases so bias omission would break parity
    with torch.no_grad():
        for layer in dec.layers:
            layer.self_attn.q_proj.bias.fill_(0.05)
            layer.self_attn.k_proj.bias.fill_(-0.03)
            layer.self_attn.v_proj.bias.fill_(0.04)
            layer.self_attn.o_proj.bias.fill_(0.02)
    # Rebuild oracle with updated bias state_dict
    oracle.sd = {k: v.detach().clone().float() for k, v in dec.state_dict().items()}

    emb = torch.randn(1, 4, 64)
    pos = torch.arange(4, dtype=torch.int32)
    k0 = [torch.zeros(1, 2, 16, 16) for _ in range(4)]
    v0 = [torch.zeros(1, 2, 16, 16) for _ in range(4)]
    with torch.no_grad():
        out_dec = dec.forward_core(emb, pos, k0, v0, return_logits=True)
        out_ora = oracle.forward_step(emb, pos, k0, v0)
    pm = compute_parity_metrics(out_ora["logits"].numpy(), out_dec["logits"].numpy())
    assert pm.max_abs_err < 1e-4 and pm.cosine_sim > 0.999999
