"""Automated Milestone 2 numerical parity and GPU sparse MoE tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from litert_quantizer import qtyping

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import (
    build_moe_quantization_recipe,
    export_module_to_tflite,
    inspect_tflite_graph,
    quantize_tflite,
    run_compiled_model,
)
from deepseek_ocr_litert.moe_implementations import (
    BaiduReferenceMoE,
    DenseAllExpertsMoE,
    ExplicitSparseMoE,
    LiteRTNativeSparseMoE,
    MoELayerWeights,
)
from deepseek_ocr_litert.parity import compute_parity_metrics, compute_routing_agreement


SMALL_CFG = UnlimitedSVGDecoderConfig(
    hidden_size=128,
    moe_intermediate_size=64,
    n_routed_experts=16,
    num_experts_per_tok=4,
    n_shared_experts=2,
)


def test_four_way_pytorch_equivalence_and_unnormalized_routing():
    weights = MoELayerWeights.synthetic(SMALL_CFG, seed=7, std=0.05)
    g = torch.Generator().manual_seed(11)
    x = torch.randn((1, 8, SMALL_CFG.hidden_size), generator=g, dtype=torch.float32)

    ref = BaiduReferenceMoE(weights, SMALL_CFG).eval()
    dense = DenseAllExpertsMoE(weights, SMALL_CFG).eval()
    exp_sparse = ExplicitSparseMoE(weights, SMALL_CFG).eval()
    native = LiteRTNativeSparseMoE(weights, SMALL_CFG).eval()

    with torch.no_grad():
        tw, ti = ref.route(x)
        # Verify norm_topk_prob=False: top-4 of 16 softmax weights sum strictly below 1.0
        assert float(tw.sum(dim=-1).max().item()) < 0.75
        y_ref = ref(x).numpy()
        for mod in (dense, exp_sparse, native):
            pm = compute_parity_metrics(y_ref, mod(x).numpy())
            assert pm.nan_count == 0 and pm.inf_count == 0
            assert pm.max_abs_err < 1e-5
            assert pm.cosine_sim > 0.999999


def test_four_way_moe_and_sparse_block_honor_norm_topk_and_scaling_factor():
    """All 4 MoE implementations + SparseMoEBlock honor norm_topk_prob=True and routed_scaling_factor!=1.0 identically."""
    from deepseek_ocr_litert.sparse_decoder import SparseMoEBlock

    norm_scaled_cfg = UnlimitedSVGDecoderConfig(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_shared_experts=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    weights = MoELayerWeights.synthetic(norm_scaled_cfg, seed=31, std=0.05)
    g = torch.Generator().manual_seed(37)
    x = torch.randn((1, 6, norm_scaled_cfg.hidden_size), generator=g, dtype=torch.float32)

    ref = BaiduReferenceMoE(weights, norm_scaled_cfg).eval()
    dense = DenseAllExpertsMoE(weights, norm_scaled_cfg).eval()
    exp_sparse = ExplicitSparseMoE(weights, norm_scaled_cfg).eval()
    native = LiteRTNativeSparseMoE(weights, norm_scaled_cfg, return_routing=True).eval()

    blk = SparseMoEBlock(1, norm_scaled_cfg, placeholder_moe=False).eval()
    blk.router.weight.data.copy_(weights.router_weight)
    blk.shared_experts.gate_proj.weight.data.copy_(weights.shared_gate_weight)
    blk.shared_experts.up_proj.weight.data.copy_(weights.shared_up_weight)
    blk.shared_experts.down_proj.weight.data.copy_(weights.shared_down_weight)
    blk.ff_gate_weight.copy_(weights.routed_gate_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
    blk.ff1_weight.copy_(weights.routed_up_weight.permute(1, 0, 2).unsqueeze(2).contiguous())
    blk.linear_weight.copy_(weights.routed_down_weight.permute(1, 0, 2).unsqueeze(2).contiguous())

    with torch.no_grad():
        tw_ref, ti_ref = ref.route(x)
        # Normalized top-4 probabilities scaled by 2.5 MUST sum to 2.5
        torch.testing.assert_close(tw_ref.sum(dim=-1), torch.full((1, 6), 2.5), atol=1e-5, rtol=1e-5)
        y_ref = ref(x).numpy()
        y_nat, tw_nat, ti_nat = native(x)
        ra = compute_routing_agreement(ti_ref.numpy(), ti_nat.numpy(), tw_ref.numpy(), tw_nat.numpy())
        assert ra["exact_set_match_rate"] == 1.0
        assert ra["max_weight_abs_err_aligned"] < 1e-5

        for name, y_test in (
            ("dense", dense(x).numpy()),
            ("explicit_sparse", exp_sparse(x).numpy()),
            ("native", y_nat.numpy()),
            ("sparse_block", blk(x).numpy()),
        ):
            pm = compute_parity_metrics(y_ref, y_test)
            assert pm.max_abs_err < 1e-5, f"{name} diverged with norm_topk_prob=True, scale=2.5: {pm}"
            assert pm.cosine_sim > 0.999999

    # Unsupported MoE config options must raise ValueError across MoE classes
    bad_scoring = UnlimitedSVGDecoderConfig(scoring_func="sigmoid")
    bad_topk = UnlimitedSVGDecoderConfig(topk_method="noaux_tc")
    for bad_cfg in (bad_scoring, bad_topk):
        with pytest.raises(ValueError):
            BaiduReferenceMoE(weights, bad_cfg)
        with pytest.raises(ValueError):
            DenseAllExpertsMoE(weights, bad_cfg)
        with pytest.raises(ValueError):
            ExplicitSparseMoE(weights, bad_cfg)
        with pytest.raises(ValueError):
            LiteRTNativeSparseMoE(weights, bad_cfg)


@pytest.mark.parametrize("seq_len", [1, 8])
def test_native_sparse_moe_gpu_fp32_int8_int4_parity(tmp_path: Path, seq_len: int):
    weights = MoELayerWeights.synthetic(SMALL_CFG, seed=19, std=0.05)
    g = torch.Generator().manual_seed(23 + seq_len)
    x = torch.randn((1, seq_len, SMALL_CFG.hidden_size), generator=g, dtype=torch.float32)

    ref = BaiduReferenceMoE(weights, SMALL_CFG).eval()
    native = LiteRTNativeSparseMoE(weights, SMALL_CFG, return_routing=True).eval()

    with torch.no_grad():
        y_ref = ref(x).numpy()
        tw_ref, ti_ref = ref.route(x)

    fp32_path = export_module_to_tflite(native, (x,), tmp_path / f"moe_s{seq_len}_fp32.tflite")
    info = inspect_tflite_graph(fp32_path)
    assert info["moe_op_count"] == 1
    assert info["moe_ops"][0]["options"]["activation"] == "silu"
    assert info["moe_ops"][0]["options"]["renormalized_top_weights"] is True

    # 1. FP32 on Metal GPU (enforce_f32=True)
    res_fp32 = run_compiled_model(fp32_path, [x.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
    assert res_fp32.is_fully_accelerated is True
    pm_fp32 = compute_parity_metrics(y_ref, res_fp32.outputs[0])
    assert pm_fp32.nan_count == 0 and pm_fp32.inf_count == 0
    assert pm_fp32.rel_l2_err < 1e-4
    assert pm_fp32.cosine_sim > 0.999999
    ra = compute_routing_agreement(ti_ref.numpy(), res_fp32.outputs[2], tw_ref.numpy(), res_fp32.outputs[1])
    assert ra["exact_set_match_rate"] == 1.0
    assert ra["max_weight_abs_err_aligned"] < 1e-5
    assert ra["test_weight_sum_max"] < 0.75  # Proves unnormalized top_weights preserved!

    # 2. INT8 channelwise on Metal GPU (router kept FP32)
    i8_path = quantize_tflite(
        fp32_path,
        tmp_path / f"moe_s{seq_len}_int8.tflite",
        build_moe_quantization_recipe(moe_bits=8, moe_granularity=qtyping.QuantGranularity.CHANNELWISE, dense_bits=8, keep_router_fp32=True),
    )
    i8_info = inspect_tflite_graph(i8_path)
    assert i8_info["moe_ops"][0]["options"]["weight_type"] == "int8"
    assert any(fc["dtype"] == "FLOAT32" and "router" in fc["name"] for fc in i8_info["fc_weights"])
    res_i8 = run_compiled_model(i8_path, [x.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
    assert res_i8.is_fully_accelerated is True
    pm_i8 = compute_parity_metrics(y_ref, res_i8.outputs[0])
    assert pm_i8.nan_count == 0 and pm_i8.inf_count == 0
    assert pm_i8.rel_l2_err < 0.05
    assert pm_i8.cosine_sim > 0.9985

    # 3. INT4 blockwise-32 on Metal GPU
    i4_path = quantize_tflite(
        fp32_path,
        tmp_path / f"moe_s{seq_len}_int4_b32.tflite",
        build_moe_quantization_recipe(moe_bits=4, moe_granularity=qtyping.QuantGranularity.BLOCKWISE_32, dense_bits=8, keep_router_fp32=True),
    )
    i4_info = inspect_tflite_graph(i4_path)
    assert i4_info["moe_ops"][0]["options"]["weight_type"] == "int4"
    res_i4 = run_compiled_model(i4_path, [x.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
    assert res_i4.is_fully_accelerated is True
    pm_i4 = compute_parity_metrics(y_ref, res_i4.outputs[0])
    assert pm_i4.nan_count == 0 and pm_i4.inf_count == 0
    assert pm_i4.rel_l2_err < 0.15
    assert pm_i4.cosine_sim > 0.985


@pytest.mark.skipif(
    not (Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors").exists()
         and Path("artifacts/captured_real_activations.pt").exists()),
    reason="Real baidu/Unlimited-SVG checkpoint and captured activations required",
)
def test_real_checkpoint_layer1_sparse_moe_gpu_parity(tmp_path: Path):
    cfg = UnlimitedSVGDecoderConfig()
    st_path = Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors")
    cap = torch.load("artifacts/captured_real_activations.pt", map_location="cpu", weights_only=False)
    weights = MoELayerWeights.from_safetensors(st_path, 1, cfg, dtype=torch.float32)

    x_dec = cap["captures"]["decode"][1][0]["input"].float().contiguous()
    ref = BaiduReferenceMoE(weights, cfg).eval()
    native = LiteRTNativeSparseMoE(weights, cfg, return_routing=True).eval()

    with torch.no_grad():
        y_ref = ref(x_dec).numpy()
        tw_ref, ti_ref = ref.route(x_dec)

    fp_path = export_module_to_tflite(native, (x_dec,), tmp_path / "real_l1_fp32.tflite")
    res_fp = run_compiled_model(fp_path, [x_dec.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
    assert res_fp.is_fully_accelerated is True
    pm_fp = compute_parity_metrics(y_ref, res_fp.outputs[0])
    assert pm_fp.cosine_sim > 0.999999
    assert pm_fp.rel_l2_err < 1e-4
    ra = compute_routing_agreement(ti_ref.numpy(), res_fp.outputs[2], tw_ref.numpy(), res_fp.outputs[1])
    assert ra["exact_set_match_rate"] == 1.0

    i8_path = quantize_tflite(
        fp_path,
        tmp_path / "real_l1_int8.tflite",
        build_moe_quantization_recipe(moe_bits=8, moe_granularity=qtyping.QuantGranularity.CHANNELWISE, dense_bits=8, keep_router_fp32=True),
    )
    res_i8 = run_compiled_model(i8_path, [x_dec.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
    assert res_i8.is_fully_accelerated is True
    pm_i8 = compute_parity_metrics(y_ref, res_i8.outputs[0])
    assert pm_i8.cosine_sim > 0.9985
    assert pm_i8.rel_l2_err < 0.05
