"""End-to-end synthetic multi-signature test for Milestone 3 SparseUnlimitedSVGDecoder + placeholder grafting."""

from __future__ import annotations

from pathlib import Path

import litert_torch
import numpy as np
import pytest
import torch
from litert_quantizer import qtyping

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import (
    build_moe_quantization_recipe,
    inspect_tflite_graph,
    quantize_tflite,
    run_compiled_model,
)
from deepseek_ocr_litert.moe_implementations import MoELayerWeights
from deepseek_ocr_litert.parity import compute_parity_metrics
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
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
    torch.manual_seed(42)
    # 1. Build reference decoder with real weights (no placeholder, unfused PyTorch math)
    ref_dec = SparseUnlimitedSVGDecoder(TINY_CFG, max_seq_len=32, placeholder_moe=False, use_gpu_sdpa_composites=False).eval()
    moe_w = MoELayerWeights.synthetic(TINY_CFG, seed=101, std=0.05)
    l1 = ref_dec.layers[1].mlp
    l1.router.weight.data.copy_(moe_w.router_weight)
    l1.shared_experts.gate_proj.weight.data.copy_(moe_w.shared_gate_weight)
    l1.shared_experts.up_proj.weight.data.copy_(moe_w.shared_up_weight)
    l1.shared_experts.down_proj.weight.data.copy_(moe_w.shared_down_weight)
    l1.ff_gate_weight.copy_(moe_w.routed_gate_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
    l1.ff1_weight.copy_(moe_w.routed_up_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
    l1.linear_weight.copy_(moe_w.routed_down_weight.permute(1, 0, 2).unsqueeze(2).contiguous())

    # 2. Build stub decoder sharing identical non-MoE weights, but placeholder MoE weights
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

    # Quantize non-MoE FCs to INT8 (leaving CUSTOM_OP placeholders + router FP32) when moe_bits is set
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

    # 3. Graft real MoE weights shared across both subgraphs
    def loader(layer: int, proj: str) -> np.ndarray:
        assert layer == 1
        t = {"gate_proj": moe_w.routed_gate_weight, "up_proj": moe_w.routed_up_weight, "down_proj": moe_w.routed_down_weight}[proj]
        return t.permute(1, 0, 2).unsqueeze(2).contiguous().numpy()

    final_path = tmp_path / f"decoder_{moe_bits}_{gran}.tflite"
    graft_moe_weights(graft_src, final_path, loader, TINY_CFG, num_bits=moe_bits, granularity_name=gran)

    info = inspect_tflite_graph(final_path)
    assert info["num_subgraphs"] >= 2
    expected_moe = 1 if use_gpu_sdpa else 2  # layer 1 MLP is DCE'd in prefill when return_logits=False
    assert info["moe_op_count"] == expected_moe

    # 4. Run BOTH prefill_8 AND decode on Metal GPU (enforce_f32=True, constant_tensor_sharing=True)
    #    and verify parity against PyTorch ref_dec!
    g = torch.Generator().manual_seed(77)
    emb_p = torch.randn((1, 8, TINY_CFG.hidden_size), generator=g, dtype=torch.float32) * 0.5
    pos_p = torch.arange(8, dtype=torch.int32)
    k0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]
    v0 = [torch.zeros((1, 4, 32, 32), dtype=torch.float32) for _ in range(2)]
    with torch.no_grad():
        ref_out_p = ref_dec.forward_core(emb_p, pos_p, k0, v0, return_logits=True)
        emb_d = torch.randn((1, 1, TINY_CFG.hidden_size), generator=g, dtype=torch.float32) * 0.5
        pos_d = torch.tensor([8], dtype=torch.int32)
        ref_out_d = ref_dec.forward_core(
            emb_d,
            pos_d,
            [ref_out_p["kv_cache_k_0"], ref_out_p["kv_cache_k_1"]],
            [ref_out_p["kv_cache_v_0"], ref_out_p["kv_cache_v_1"]],
            return_logits=True,
        )

    from ai_edge_litert import compiled_model as cm

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(enforce_f32=True, constant_tensor_sharing=True),
    )
    compiled = cm.CompiledModel.from_file(str(final_path), options=opts)
    try:
        assert compiled.is_fully_accelerated() is True

        # Verify GPU compilation succeeds with 100% GPU acceleration (zero CPU fallback).
        # Note: `odml.cache_update` requires `AddBufferStorageTensorPattern("kv_cache_")` for
        # cross-signature in-place GPU KV aliasing (configured automatically by `litert-lm`,
        # not yet exposed in Python `ai_edge_litert.GpuOptions`), so for `use_gpu_sdpa=True`
        # we verify full GPU delegation here and verify cross-signature prefill->decode numerical
        # parity on CPU (composite decomposition) + end-to-end in `litert-lm`.
        if use_gpu_sdpa:
            c_cpu = cm.CompiledModel.from_file(
                str(final_path), options=cm.Options(hardware_accelerators=cm.HardwareAccelerator.CPU)
            )
            try:
                ps = c_cpu.get_signature_index("prefill_8")
                ds = c_cpu.get_signature_index("decode")
                pi = c_cpu.get_input_tensor_details("prefill_8")
                po = c_cpu.get_output_tensor_details("prefill_8")
                di = c_cpu.get_input_tensor_details("decode")
                do = c_cpu.get_output_tensor_details("decode")
                pib = c_cpu.create_input_buffers(ps)
                pob = c_cpu.create_output_buffers(ps)
                cache_pos = np.arange(32, dtype=np.int32).reshape(1, 1, 1, 32)
                p_mask = (cache_pos > pos_p.numpy().reshape(1, 1, 8, 1)).astype(np.float32) * (-10000.0)
                p_param = np.array([[[[0, 8, 8, 8, 0, 0, 0]]]], dtype=np.int32)
                p_feed = {
                    "embeddings": emb_p.numpy(),
                    "input_pos": pos_p.numpy(),
                    "mask": p_mask,
                    "param_tensor": p_param,
                    "kv_cache_k_0": k0[0].numpy(),
                    "kv_cache_k_1": k0[1].numpy(),
                    "kv_cache_v_0": v0[0].numpy(),
                    "kv_cache_v_1": v0[1].numpy(),
                }
                for buf, name in zip(pib, pi.keys()):
                    buf.write(np.ascontiguousarray(p_feed[name]))
                c_cpu.run_by_index(ps, pib, pob)
                p_outs = {
                    name: buf.read(int(np.prod(det["shape"])), np.dtype(det["dtype"])).reshape(det["shape"])
                    for buf, (name, det) in zip(pob, po.items())
                }
                dib = c_cpu.create_input_buffers(ds)
                dob = c_cpu.create_output_buffers(ds)
                d_mask = (cache_pos > pos_d.numpy().reshape(1, 1, 1, 1)).astype(np.float32) * (-10000.0)
                d_param = np.array([[[[8, 9, 12, 1, 0, 0, 0]]]], dtype=np.int32)
                d_feed = {
                    "embeddings": emb_d.numpy(),
                    "input_pos": pos_d.numpy(),
                    "mask": d_mask,
                    "param_tensor": d_param,
                    "kv_cache_k_0": p_outs["kv_cache_k_0"],
                    "kv_cache_k_1": p_outs["kv_cache_k_1"],
                    "kv_cache_v_0": p_outs["kv_cache_v_0"],
                    "kv_cache_v_1": p_outs["kv_cache_v_1"],
                }
                for buf, name in zip(dib, di.keys()):
                    buf.write(np.ascontiguousarray(d_feed[name]))
                c_cpu.run_by_index(ds, dib, dob)
                d_outs = {
                    name: buf.read(int(np.prod(det["shape"])), np.dtype(det["dtype"])).reshape(det["shape"])
                    for buf, (name, det) in zip(dob, do.items())
                }
                min_cos = 0.995 if moe_bits == 8 else 0.975
                pm_d = compute_parity_metrics(ref_out_d["logits"].numpy(), d_outs["logits"])
                assert pm_d.nan_count == 0 and pm_d.inf_count == 0
                assert pm_d.cosine_sim > min_cos, f"SDPA composite decode parity too low: {pm_d}"
            finally:
                c_cpu.close()
            return

        p_sig_idx = compiled.get_signature_index("prefill_8")
        p_in_details = compiled.get_input_tensor_details("prefill_8")
        p_out_details = compiled.get_output_tensor_details("prefill_8")
        p_in_bufs = compiled.create_input_buffers(p_sig_idx)
        p_out_bufs = compiled.create_output_buffers(p_sig_idx)
        p_feed = {
            "embeddings": emb_p.numpy(),
            "input_pos": pos_p.numpy(),
            "kv_cache_k_0": k0[0].numpy(),
            "kv_cache_k_1": k0[1].numpy(),
            "kv_cache_v_0": v0[0].numpy(),
            "kv_cache_v_1": v0[1].numpy(),
        }
        for buf, name in zip(p_in_bufs, p_in_details.keys()):
            buf.write(np.ascontiguousarray(p_feed[name]))
        compiled.run_by_index(p_sig_idx, p_in_bufs, p_out_bufs)
        p_outs = {}
        for buf, (name, det) in zip(p_out_bufs, p_out_details.items()):
            shape = tuple(det["shape"])
            p_outs[name] = buf.read(int(np.prod(shape)), np.dtype(det["dtype"])).reshape(shape)

        min_cos = 0.99999 if moe_bits is None else (0.995 if moe_bits == 8 else 0.975)
        pm_p = compute_parity_metrics(ref_out_p["logits"].numpy(), p_outs["logits"])
        assert pm_p.nan_count == 0 and pm_p.inf_count == 0
        assert pm_p.cosine_sim > min_cos, f"Prefill parity too low: {pm_p}"

        # Feed prefill KV caches into decode signature at pos=8!
        d_sig_idx = compiled.get_signature_index("decode")
        d_in_details = compiled.get_input_tensor_details("decode")
        d_out_details = compiled.get_output_tensor_details("decode")
        d_in_bufs = compiled.create_input_buffers(d_sig_idx)
        d_out_bufs = compiled.create_output_buffers(d_sig_idx)
        d_feed = {
            "embeddings": emb_d.numpy(),
            "input_pos": pos_d.numpy(),
            "kv_cache_k_0": p_outs["kv_cache_k_0"],
            "kv_cache_k_1": p_outs["kv_cache_k_1"],
            "kv_cache_v_0": p_outs["kv_cache_v_0"],
            "kv_cache_v_1": p_outs["kv_cache_v_1"],
        }
        for buf, name in zip(d_in_bufs, d_in_details.keys()):
            buf.write(np.ascontiguousarray(d_feed[name]))
        compiled.run_by_index(d_sig_idx, d_in_bufs, d_out_bufs)
        d_outs = {}
        for buf, (name, det) in zip(d_out_bufs, d_out_details.items()):
            shape = tuple(det["shape"])
            d_outs[name] = buf.read(int(np.prod(shape)), np.dtype(det["dtype"])).reshape(shape)

        pm_d = compute_parity_metrics(ref_out_d["logits"].numpy(), d_outs["logits"])
        assert pm_d.nan_count == 0 and pm_d.inf_count == 0
        assert pm_d.cosine_sim > min_cos, f"Decode parity too low: {pm_d}"
    finally:
        compiled.close()
