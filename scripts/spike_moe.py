#!/usr/bin/env python3
"""Milestone 2: Sparse MoE correctness spike, GPU validation, and dense-vs-sparse benchmark.

Uses actual `baidu/Unlimited-SVG` checkpoint weights (Layers 1, 6, 11) and real captured
prefill & decode activations from `scripts/capture_real_activations.py`.

Outputs machine-readable JSON reports:
- artifacts/milestone2_parity_results.json
- artifacts/milestone2_graph_inspection.json
- artifacts/milestone2_benchmark_results.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import litert_torch  # noqa: F401
import numpy as np
import torch
from litert_quantizer import qtyping

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import (
    build_dense_moe_quantization_recipe,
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


# Explicit pre-declared numerical tolerances (Task 3)
TOLERANCES = {
    "pytorch_equivalence": {"max_abs": 1e-4, "rel_l2": 1e-5, "min_cos": 0.999999},
    "litert_fp32": {"max_abs": 5e-4, "rel_l2": 1e-4, "min_cos": 0.999999},
    "litert_int8": {"rel_l2": 0.05, "min_cos": 0.9985},
    "litert_int4": {"rel_l2": 0.15, "min_cos": 0.985},
}


def build_near_tie_activation(
    base_x: torch.Tensor, router_weight: torch.Tensor, gap: float = 1e-4
) -> torch.Tensor:
    """Perturbs `base_x` along `W_r[e6] - W_r[e5]` so 6th and 7th router logits differ by `gap`."""
    x = base_x.clone().float().reshape(1, -1)
    w = router_weight.float()
    logits = x @ w.T  # [1, 64]
    vals, idx = torch.topk(logits[0], k=7, sorted=True)
    e5, e6 = int(idx[5].item()), int(idx[6].item())
    diff_dir = w[e6] - w[e5]
    denom = float(torch.dot(diff_dir, diff_dir).item())
    cur_diff = float((vals[5] - vals[6]).item())  # > 0
    if denom > 1e-12 and cur_diff > gap:
        alpha = (cur_diff - gap) / denom
        x = x + alpha * diff_dir.unsqueeze(0)
    return x.reshape_as(base_x)


def build_diverse_activations(
    router_weight: torch.Tensor, real_pool: torch.Tensor, count: int = 64
) -> torch.Tensor:
    """Builds 64 activations seeded from real activations + router column nudges covering all 64 experts."""
    scale = float(real_pool.std().item())
    w_unit = router_weight.float() / (router_weight.float().norm(dim=-1, keepdim=True) + 1e-8)
    xs = []
    n_real = real_pool.shape[1]
    for e in range(count):
        base = real_pool[0, e % n_real]
        xs.append(base + (2.5 * scale) * w_unit[e % w_unit.shape[0]])
    return torch.stack(xs, dim=0).unsqueeze(0).contiguous()  # [1, 64, D]


def run_benchmark_subprocess(
    tflite_path: Path,
    input_npy_path: Path,
    backend: str,
    warmup: int = 5,
    iters: int = 40,
) -> dict[str, Any]:
    """Runs one isolated process benchmark so cold init, peak RSS, and phys_footprint are uncontaminated."""
    code = r"""
import json, sys
from pathlib import Path
import numpy as np
from deepseek_ocr_litert.litert_runner import run_compiled_model

tflite_path, inp_path, backend, warmup, iters = sys.argv[1:6]
x = np.load(inp_path)
try:
    res = run_compiled_model(
        Path(tflite_path),
        [x],
        backend=backend,
        enforce_f32=True,
        constant_tensor_sharing=True,
        warmup=int(warmup),
        iters=int(iters),
    )
    out_data = {
        "status": "ok",
        "is_fully_accelerated": res.is_fully_accelerated,
        "init_s": res.init_s,
        "latency_ms_median": round(res.latency_ms_median, 4),
        "latency_ms_mean": round(res.latency_ms_mean, 4),
        "latency_ms_p95": round(res.latency_ms_p95, 4),
        "tokens_per_sec": round((x.shape[1] * 1000.0) / res.latency_ms_median, 2) if res.latency_ms_median > 0 else 0.0,
        "memory": res.memory,
        "output_norm": float(np.linalg.norm(res.outputs[0])),
    }
    np.save(inp_path + ".out.npy", res.outputs[0])
except Exception as e:
    out_data = {"status": f"FAILED: {type(e).__name__}: {e}"}
print("BENCH_JSON:" + json.dumps(out_data))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tflite_path), str(input_npy_path), backend, str(warmup), str(iters)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:") :])
    return {
        "status": f"PROCESS_ERROR rc={proc.returncode}",
        "stderr_tail": proc.stderr[-800:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baidu-unlimited-svg"))
    parser.add_argument("--activations", type=Path, default=Path("artifacts/captured_real_activations.pt"))
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    cfg = UnlimitedSVGDecoderConfig()
    st_path = args.checkpoint / "model-00001-of-000001.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing safetensors checkpoint: {st_path}")
    if not args.activations.exists():
        raise FileNotFoundError(f"Missing captured activations: {args.activations}. Run scripts/capture_real_activations.py first.")

    print(f"Loading real Layer {args.layer} weights from {st_path} ...")
    weights = MoELayerWeights.from_safetensors(st_path, args.layer, cfg, dtype=torch.float32)
    cap = torch.load(args.activations, map_location="cpu", weights_only=False)
    layer_prefill = cap["captures"]["prefill"][args.layer]
    layer_decodes = cap["captures"]["decode"][args.layer]

    # Construct all required test cases (Task 3)
    x_decode_1 = layer_decodes[0]["input"].float().contiguous()  # [1, 1, 1280]
    x_decode_8 = torch.cat([d["input"].float() for d in layer_decodes[:8]], dim=1).contiguous()  # [1, 8, 1280]
    x_prefill_64 = layer_prefill["input"].float().contiguous()  # [1, 64, 1280]
    x_diverse_64 = build_diverse_activations(weights.router_weight, x_prefill_64, count=64)
    x_repeated_16 = x_decode_1.repeat(1, 16, 1).contiguous()
    x_neartie_4 = torch.cat(
        [
            build_near_tie_activation(x_decode_1, weights.router_weight, gap=1e-5),
            build_near_tie_activation(x_decode_1, weights.router_weight, gap=1e-4),
            build_near_tie_activation(x_decode_1, weights.router_weight, gap=1e-3),
            build_near_tie_activation(x_prefill_64[:, -1:, :], weights.router_weight, gap=1e-4),
        ],
        dim=1,
    ).contiguous()
    x_small_1 = (x_decode_1 * 1e-3).contiguous()
    x_large_1 = (x_decode_1 * 20.0).contiguous()

    test_cases: dict[str, torch.Tensor] = {
        "real_decode_s1": x_decode_1,
        "real_decode_s8": x_decode_8,
        "real_prefill_s64": x_prefill_64,
        "diverse_experts_s64": x_diverse_64,
        "repeated_experts_s16": x_repeated_16,
        "near_ties_s4": x_neartie_4,
        "small_magnitude_s1": x_small_1,
        "large_magnitude_s1": x_large_1,
    }

    # Build all 4 PyTorch implementations
    ref_mod = BaiduReferenceMoE(weights, cfg).eval()
    dense_mod = DenseAllExpertsMoE(weights, cfg).eval()
    exp_sparse_mod = ExplicitSparseMoE(weights, cfg).eval()
    native_mod = LiteRTNativeSparseMoE(weights, cfg, two_consumer_guard=False).eval()

    parity_report: dict[str, Any] = {
        "layer_idx": args.layer,
        "config": {
            "hidden_size": cfg.hidden_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_intermediate_size": cfg.shared_intermediate_size,
            "n_routed_experts": cfg.n_routed_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "n_shared_experts": cfg.n_shared_experts,
            "scoring_func": cfg.scoring_func,
            "topk_method": cfg.topk_method,
            "norm_topk_prob": cfg.norm_topk_prob,
            "routed_scaling_factor": cfg.routed_scaling_factor,
        },
        "tolerances": TOLERANCES,
        "pytorch_four_way_parity": {},
        "isolated_component_parity": {},
        "litert_execution_parity": {},
        "cross_layer_spot_checks": {},
    }

    print("\n=== 1. Four-Way PyTorch Equivalence on Real Checkpoint Weights ===")
    with torch.no_grad():
        for cname, x_in in test_cases.items():
            y_ref = ref_mod(x_in).numpy()
            tw_ref, ti_ref = ref_mod.route(x_in)
            unique_experts = len(set(ti_ref.reshape(-1).tolist()))
            case_res: dict[str, Any] = {
                "seq_len": int(x_in.shape[1]),
                "unique_routed_experts_activated": unique_experts,
                "router_weight_sum_min": float(tw_ref.sum(dim=-1).min().item()),
                "router_weight_sum_max": float(tw_ref.sum(dim=-1).max().item()),
            }
            for impl_name, mod in [
                ("dense_all_experts_pt", dense_mod),
                ("explicit_sparse_pt", exp_sparse_mod),
                ("litert_native_sparse_pt", native_mod),
            ]:
                pm = compute_parity_metrics(y_ref, mod(x_in).numpy())
                case_res[impl_name] = pm.to_dict()
            parity_report["pytorch_four_way_parity"][cname] = case_res
            print(
                f"  {cname:22s} (S={x_in.shape[1]:2d}, uniq_E={unique_experts:2d}, w_sum=[{case_res['router_weight_sum_min']:.3f},{case_res['router_weight_sum_max']:.3f}]): "
                f"dense_max={case_res['dense_all_experts_pt']['max_abs_err']:.2e} "
                f"sparse_max={case_res['explicit_sparse_pt']['max_abs_err']:.2e} "
                f"native_max={case_res['litert_native_sparse_pt']['max_abs_err']:.2e}"
            )

    graph_report: dict[str, Any] = {"layer_idx": args.layer, "models": {}}
    bench_report: dict[str, Any] = {"layer_idx": args.layer, "runs": {}}

    with tempfile.TemporaryDirectory(prefix="m2_moe_spike_") as tmp:
        tdir = Path(tmp)

        # === 2. Isolated Components: Routed-only, Shared-only, and Routing output on GPU ===
        print("\n=== 2. Isolated Component & Routing Parity on Metal GPU (enforce_f32=True) ===")
        for comp_name, inc_r, inc_s, ret_r in [
            ("routed_only_with_routing", True, False, True),
            ("shared_only", False, True, False),
            ("combined", True, True, False),
        ]:
            mod_c = LiteRTNativeSparseMoE(
                weights, cfg, include_routed=inc_r, include_shared=inc_s, return_routing=ret_r
            ).eval()
            comp_results: dict[str, Any] = {}
            for cname in ("real_decode_s1", "real_prefill_s64", "repeated_experts_s16", "near_ties_s4", "small_magnitude_s1", "large_magnitude_s1"):
                x_in = test_cases[cname]
                with torch.no_grad():
                    if inc_r and inc_s:
                        y_ref = ref_mod(x_in).numpy()
                    elif inc_r:
                        y_ref = ref_mod.forward_routed(x_in).numpy()
                    else:
                        y_ref = ref_mod.forward_shared(x_in).numpy()
                    tw_ref, ti_ref = ref_mod.route(x_in)

                fp_p = export_module_to_tflite(mod_c, (x_in,), tdir / f"{comp_name}_{cname}_fp32.tflite")
                res_gpu = run_compiled_model(fp_p, [x_in.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
                pm_fp32 = compute_parity_metrics(y_ref, res_gpu.outputs[0])
                entry: dict[str, Any] = {
                    "fp32_gpu": {"is_fully_accelerated": res_gpu.is_fully_accelerated, "parity": pm_fp32.to_dict()}
                }
                if ret_r and len(res_gpu.outputs) >= 3:
                    entry["fp32_gpu"]["routing_agreement"] = compute_routing_agreement(
                        ti_ref.numpy(), res_gpu.outputs[2], tw_ref.numpy(), res_gpu.outputs[1]
                    )

                # INT8 GPU check for this component
                i8_p = quantize_tflite(
                    fp_p,
                    tdir / f"{comp_name}_{cname}_int8.tflite",
                    build_moe_quantization_recipe(moe_bits=8, moe_granularity=qtyping.QuantGranularity.CHANNELWISE, dense_bits=8, keep_router_fp32=True),
                )
                res_i8 = run_compiled_model(i8_p, [x_in.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=1, iters=3)
                pm_i8 = compute_parity_metrics(y_ref, res_i8.outputs[0])
                entry["int8_gpu"] = {"is_fully_accelerated": res_i8.is_fully_accelerated, "parity": pm_i8.to_dict()}
                if ret_r and len(res_i8.outputs) >= 3:
                    entry["int8_gpu"]["routing_agreement"] = compute_routing_agreement(
                        ti_ref.numpy(), res_i8.outputs[2], tw_ref.numpy(), res_i8.outputs[1]
                    )
                comp_results[cname] = entry
                r_str = ""
                if "routing_agreement" in entry["fp32_gpu"]:
                    ra = entry["fp32_gpu"]["routing_agreement"]
                    r_str = f" route_set={ra['exact_set_match_rate']:.2f} w_err={ra['max_weight_abs_err_aligned']:.2e}"
                print(
                    f"  {comp_name:24s} {cname:20s}: "
                    f"FP32(full={res_gpu.is_fully_accelerated}, rel={pm_fp32.rel_l2_err:.2e}, cos={pm_fp32.cosine_sim:.6f}{r_str}) | "
                    f"INT8(full={res_i8.is_fully_accelerated}, rel={pm_i8.rel_l2_err:.2e}, cos={pm_i8.cosine_sim:.6f})"
                )
            parity_report["isolated_component_parity"][comp_name] = comp_results

        # === 3. Full Precision Ladder (FP32 -> INT8 -> INT4-ch / INT4-b32 / INT4-b128) + Controlled Dense vs Sparse Benchmark ===
        print("\n=== 3. Precision Ladder & Controlled Dense-vs-Sparse GPU Benchmarks ===")
        for seq_label, x_in in [("decode_s1", x_decode_1), ("prefill_s64", x_prefill_64)]:
            with torch.no_grad():
                y_ref = ref_mod(x_in).numpy()

            inp_npy = tdir / f"inp_{seq_label}.npy"
            np.save(inp_npy, x_in.numpy())

            # Export Sparse FP32 & Dense FP32
            sp_fp32 = export_module_to_tflite(native_mod, (x_in,), tdir / f"sparse_{seq_label}_fp32.tflite")
            dn_fp32 = export_module_to_tflite(dense_mod, (x_in,), tdir / f"dense_{seq_label}_fp32.tflite")

            variant_specs: list[tuple[str, Path]] = [
                (f"sparse_{seq_label}_fp32", sp_fp32),
                (f"dense_{seq_label}_fp32", dn_fp32),
            ]
            # Quantize Sparse variants
            for qname, bits, gran in [
                ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE),
                ("int4_ch", 4, qtyping.QuantGranularity.CHANNELWISE),
                ("int4_b32", 4, qtyping.QuantGranularity.BLOCKWISE_32),
                ("int4_b128", 4, qtyping.QuantGranularity.BLOCKWISE_128),
            ]:
                qp = quantize_tflite(
                    sp_fp32,
                    tdir / f"sparse_{seq_label}_{qname}.tflite",
                    build_moe_quantization_recipe(moe_bits=bits, moe_granularity=gran, dense_bits=8, keep_router_fp32=True),
                )
                variant_specs.append((f"sparse_{seq_label}_{qname}", qp))

            # Quantize Dense comparable variants (INT8-ch, INT4-b128 matching Milestone 1, INT4-b32)
            for qname, bits, gran in [
                ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE),
                ("int4_b32", 4, qtyping.QuantGranularity.BLOCKWISE_32),
                ("int4_b128", 4, qtyping.QuantGranularity.BLOCKWISE_128),
            ]:
                qp = quantize_tflite(
                    dn_fp32,
                    tdir / f"dense_{seq_label}_{qname}.tflite",
                    build_dense_moe_quantization_recipe(expert_bits=bits, expert_granularity=gran, dense_bits=8, keep_router_fp32=True),
                )
                variant_specs.append((f"dense_{seq_label}_{qname}", qp))

            for vkey, vpath in variant_specs:
                ginfo = inspect_tflite_graph(vpath)
                graph_report["models"][vkey] = ginfo
                # Isolated GPU benchmark (and CPU check on sparse variants)
                for be in (("gpu", "cpu") if vkey.startswith("sparse_decode_s1") else ("gpu",)):
                    bres = run_benchmark_subprocess(vpath, inp_npy, backend=be, warmup=5, iters=30)
                    out_file = Path(str(inp_npy) + ".out.npy")
                    if bres.get("status") == "ok" and out_file.exists():
                        out_arr = np.load(out_file)
                        pm = compute_parity_metrics(y_ref, out_arr)
                        bres["parity"] = pm.to_dict()
                        out_file.unlink(missing_ok=True)
                    run_key = f"{vkey}__{be}"
                    bench_report["runs"][run_key] = bres
                    if bres.get("status") == "ok":
                        pm_d = bres["parity"]
                        mem = bres["memory"]
                        print(
                            f"  {run_key:32s}: full={str(bres['is_fully_accelerated']):5s} "
                            f"size={ginfo['size_bytes']/1e6:6.1f}MB init={bres['init_s']:5.2f}s "
                            f"med={bres['latency_ms_median']:7.3f}ms ({bres['tokens_per_sec']:8.1f} tok/s) "
                            f"rel_l2={pm_d['rel_l2_err']:.2e} cos={pm_d['cosine_sim']:.6f} "
                            f"rss={mem['peak_host_rss_gb']:.2f}GB foot={mem['phys_footprint_gb']:.2f}GB"
                        )
                    else:
                        print(f"  {run_key:32s}: {bres.get('status')}")

        # === 4. Cross-layer spot-checks (Layers 6 and 11 on real decode + prefill) ===
        print("\n=== 4. Cross-Layer Spot Checks (Layers 6 & 11, INT8 & INT4-b128 on GPU) ===")
        for li in (6, 11):
            w_li = MoELayerWeights.from_safetensors(st_path, li, cfg, dtype=torch.float32)
            ref_li = BaiduReferenceMoE(w_li, cfg).eval()
            nat_li = LiteRTNativeSparseMoE(w_li, cfg).eval()
            x_d = cap["captures"]["decode"][li][0]["input"].float().contiguous()
            with torch.no_grad():
                y_d = ref_li(x_d).numpy()
            fp_li = export_module_to_tflite(nat_li, (x_d,), tdir / f"l{li}_fp32.tflite")
            layer_res: dict[str, Any] = {}
            for qname, bits, gran in [
                ("fp32", None, None),
                ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE),
                ("int4_b128", 4, qtyping.QuantGranularity.BLOCKWISE_128),
            ]:
                p_use = (
                    fp_li
                    if bits is None
                    else quantize_tflite(
                        fp_li,
                        tdir / f"l{li}_{qname}.tflite",
                        build_moe_quantization_recipe(moe_bits=bits, moe_granularity=gran, dense_bits=8, keep_router_fp32=True),
                    )
                )
                r_g = run_compiled_model(p_use, [x_d.numpy()], backend="gpu", enforce_f32=True, constant_tensor_sharing=True, warmup=2, iters=10)
                pm = compute_parity_metrics(y_d, r_g.outputs[0])
                layer_res[qname] = {
                    "is_fully_accelerated": r_g.is_fully_accelerated,
                    "latency_ms_median": round(r_g.latency_ms_median, 4),
                    "parity": pm.to_dict(),
                }
                print(
                    f"  Layer {li:2d} {qname:9s} GPU: full={r_g.is_fully_accelerated} "
                    f"med={r_g.latency_ms_median:6.3f}ms rel_l2={pm.rel_l2_err:.2e} cos={pm.cosine_sim:.6f}"
                )
            parity_report["cross_layer_spot_checks"][f"layer_{li}"] = layer_res

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "milestone2_parity_results.json").write_text(json.dumps(parity_report, indent=2) + "\n")
    (args.out_dir / "milestone2_graph_inspection.json").write_text(json.dumps(graph_report, indent=2) + "\n")
    (args.out_dir / "milestone2_benchmark_results.json").write_text(json.dumps(bench_report, indent=2) + "\n")
    print("\nWrote Milestone 2 JSON reports to", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
