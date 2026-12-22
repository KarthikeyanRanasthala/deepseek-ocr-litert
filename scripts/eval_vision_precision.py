#!/usr/bin/env python3
"""Milestone 4 Steps 2–4: Full 2048x2048 DeepEncoder precision & intermediate parity evaluation.

Tests full end-to-end DeepEncoder exported directly from `baidu/Unlimited-SVG` safetensors on
Apple M4 Pro Metal GPU across:
- FP32 weights + FP32 compute
- FP16 weights + FP32 compute (`enforce_f32=True`)
- FP16 weights + FP16 compute (`enforce_f32=False`) WITHOUT K-tiled P@V (`pv_tiles=1`)
- FP16 weights + FP16 compute (`enforce_f32=False`) WITH K-tiled P@V (`pv_tiles=128`)

Also evaluates intermediate tensor parity (SAM flat, CLIP output, Projector output, Adapter 1057
embeddings) against Baidu's original PyTorch `deepencoder.py` reference.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from deepseek_ocr_litert.litert_runner import export_module_to_tflite, inspect_tflite_graph, quantize_tflite
from deepseek_ocr_litert.parity import compute_parity_metrics
from deepseek_ocr_litert.vision_encoder import DeepEncoderVisionAdapter, DeepEncoderVisionEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_vision_stages import build_fp16_weight_only_recipe, load_test_image_nhwc_01  # noqa: E402


WORKER = r"""
import json, sys, time
from pathlib import Path
import numpy as np
from deepseek_ocr_litert.litert_runner import run_compiled_model

tflite_path, img_npy, out_prefix, enforce_f32_s, iters_s = sys.argv[1:6]
img = np.load(img_npy)
enforce_f32 = enforce_f32_s == "1"
iters = int(iters_s)
r = run_compiled_model(
    Path(tflite_path),
    [img],
    backend="gpu",
    enforce_f32=enforce_f32,
    constant_tensor_sharing=True,
    warmup=1,
    iters=iters,
)
out_paths = []
for idx, arr in enumerate(r.outputs):
    op = f"{out_prefix}_{idx}.npy"
    np.save(op, arr)
    out_paths.append(op)
print("VIS_RES:" + json.dumps({
    "full_accel": r.is_fully_accelerated,
    "init_s": r.init_s,
    "median_ms": round(r.latency_ms_median, 2),
    "p95_ms": round(r.latency_ms_p95, 2),
    "memory": r.memory,
    "out_paths": out_paths,
}))
"""


class DeepEncoderIntermediates(nn.Module):
    """Exports full DeepEncoder returning (sam_flat, clip_out, projector_output) for parity verification."""

    def __init__(self, enc: DeepEncoderVisionEncoder):
        super().__init__()
        self.enc = enc

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.enc.forward_with_intermediates(images)
        return d["sam_flat"], d["clip_out"], d["projector_output"]


def run_isolated(tflite_path: Path, img_npy: Path, out_prefix: Path, enforce_f32: bool, iters: int = 3) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-c", WORKER, str(tflite_path), str(img_npy), str(out_prefix), "1" if enforce_f32 else "0", str(iters)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("VIS_RES:"):
            return json.loads(line[len("VIS_RES:") :])
    raise RuntimeError(f"Worker failed rc={proc.returncode}:\n{proc.stderr[-1500:]}\n{proc.stdout[-500:]}")


def main() -> int:
    st_path = Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors")
    img_np = load_test_image_nhwc_01(Path("tests/fixtures/play_icon.png"), size=2048)

    # 1. Exact FP32 PyTorch intermediates + Baidu reference embeddings
    print("=== Computing FP32 PyTorch reference intermediates ===", flush=True)
    ref_enc = DeepEncoderVisionEncoder(
        image_size=2048, global_chunk_h=8, use_clip_sdpa=False, pv_tiles=1, fp16_pos_embed=False
    ).eval()
    ref_enc.load_from_safetensors(st_path)
    adp = DeepEncoderVisionAdapter(grid_size=32, hidden_size=1280).eval()
    adp.load_from_safetensors(st_path)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ref_enc_d = ref_enc.to(dev)
    with torch.no_grad():
        inter = ref_enc_d.forward_with_intermediates(torch.from_numpy(img_np).to(dev))
        ref_sam = inter["sam_flat"].cpu().numpy()
        ref_clip = inter["clip_out"].cpu().numpy()
        ref_proj = inter["projector_output"].cpu().numpy()
        ref_adp = adp(inter["projector_output"].cpu()).numpy()
    del ref_enc, ref_enc_d
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    cap = torch.load("artifacts/captured_real_activations.pt", map_location="cpu", weights_only=False)
    ref_baidu_1057 = cap["vision_embeddings"].numpy()
    print(f"Baidu deepencoder.py vs our PyTorch adapter: cos={compute_parity_metrics(ref_baidu_1057, ref_adp).cosine_sim:.9f}", flush=True)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="full_vis_eval_") as td:
        wdir = Path(td)
        img_npy = wdir / "img.npy"
        np.save(img_npy, img_np)

        # Export adapter once
        adp_tfl = wdir / "adapter.tflite"
        export_module_to_tflite(adp, (torch.from_numpy(ref_proj),), adp_tfl)

        configs = [
            # (tag, chunk_h, pv_tiles, use_clip_sdpa, fp16_pos_embed, quant_w_fp16, run_modes)
            ("fp32_baseline_ch4", 4, 1, False, False, False, [("w_fp32_c_fp32", True)]),
            ("opt_untiled_ch8_fp16pos", 8, 1, True, True, True, [("w_fp16_c_fp16_untiled", False)]),
            ("opt_tiled128_ch8_fp16pos", 8, 128, True, True, True, [("w_fp16_c_fp32", True), ("w_fp16_c_fp16", False)]),
            ("opt_tiled128_ch4_fp16pos", 4, 128, True, True, True, [("w_fp16_c_fp32", True), ("w_fp16_c_fp16", False)]),
            ("opt_tiled128_ch8_bmmclip", 8, 128, False, True, True, [("w_fp16_c_fp32", True), ("w_fp16_c_fp16", False)]),
        ]

        for tag, ch, pvt, clip_sdpa, fp16_pos, do_quant, modes in configs:
            print(f"\n=== Exporting {tag} (ch={ch}, pv_tiles={pvt}, clip_sdpa={clip_sdpa}, fp16_pos={fp16_pos}) ===", flush=True)
            t0 = time.perf_counter()
            m = DeepEncoderVisionEncoder(
                image_size=2048,
                global_chunk_h=ch,
                use_clip_sdpa=clip_sdpa,
                pv_tiles=pvt,
                fp16_pos_embed=fp16_pos,
            ).eval()
            m.load_from_safetensors(st_path)
            raw_p = wdir / f"{tag}_raw.tflite"
            export_module_to_tflite(DeepEncoderIntermediates(m).eval(), (torch.from_numpy(img_np),), raw_p)
            del m

            if do_quant:
                tfl_p = wdir / f"{tag}.tflite"
                quantize_tflite(raw_p, tfl_p, build_fp16_weight_only_recipe())
                raw_p.unlink(missing_ok=True)
            else:
                tfl_p = raw_p

            exp_s = round(time.perf_counter() - t0, 2)
            size_mb = round(tfl_p.stat().st_size / 1e6, 2)
            ginfo = inspect_tflite_graph(tfl_p)
            print(f"  Model size: {size_mb:.2f} MB (export+quant {exp_s}s), total ops: {sum(ginfo['operator_counts'].values())}", flush=True)

            for mode_name, enforce_f32 in modes:
                try:
                    res = run_isolated(tfl_p, img_npy, wdir / f"out_{tag}_{mode_name}", enforce_f32=enforce_f32, iters=3)
                    o_sam = np.load(res["out_paths"][0])
                    o_clip = np.load(res["out_paths"][1])
                    o_proj = np.load(res["out_paths"][2])
                    # Run adapter on GPU for final 1057 embeddings!
                    proj_npy = wdir / f"proj_{tag}_{mode_name}.npy"
                    np.save(proj_npy, o_proj)
                    adp_res = run_isolated(adp_tfl, proj_npy, wdir / f"adp_{tag}_{mode_name}", enforce_f32=enforce_f32, iters=3)
                    o_1057 = np.load(adp_res["out_paths"][0])

                    pm_sam = compute_parity_metrics(ref_sam, o_sam)
                    pm_clip = compute_parity_metrics(ref_clip, o_clip)
                    pm_proj = compute_parity_metrics(ref_proj, o_proj)
                    pm_1057 = compute_parity_metrics(ref_baidu_1057, o_1057)

                    entry = {
                        "tag": tag,
                        "mode": mode_name,
                        "status": "ok",
                        "chunk_h": ch,
                        "pv_tiles": pvt,
                        "clip_sdpa": clip_sdpa,
                        "fp16_pos_embed": fp16_pos,
                        "enforce_f32": enforce_f32,
                        "size_mb": size_mb,
                        "export_s": exp_s,
                        "full_accel": res["full_accel"],
                        "adapter_full_accel": adp_res["full_accel"],
                        "init_s": res["init_s"],
                        "median_ms": res["median_ms"],
                        "p95_ms": res["p95_ms"],
                        "adapter_ms": adp_res["median_ms"],
                        "memory": res["memory"],
                        "parity": {
                            "sam_flat": {"cos": pm_sam.cosine_sim, "rel_l2": pm_sam.rel_l2_err, "max_abs": pm_sam.max_abs_err, "nans": pm_sam.nan_count},
                            "clip_out": {"cos": pm_clip.cosine_sim, "rel_l2": pm_clip.rel_l2_err, "max_abs": pm_clip.max_abs_err, "nans": pm_clip.nan_count},
                            "projector": {"cos": pm_proj.cosine_sim, "rel_l2": pm_proj.rel_l2_err, "max_abs": pm_proj.max_abs_err, "nans": pm_proj.nan_count},
                            "final_1057_vs_baidu": {"cos": pm_1057.cosine_sim, "rel_l2": pm_1057.rel_l2_err, "max_abs": pm_1057.max_abs_err, "nans": pm_1057.nan_count},
                        },
                    }
                    print(
                        f"  -> [{mode_name:22s}] {size_mb:6.1f}MB accel={res['full_accel']} "
                        f"med={res['median_ms']:7.1f}ms phys={res['memory']['phys_footprint_gb']:5.2f}GB | "
                        f"SAM cos={pm_sam.cosine_sim:.6f} CLIP cos={pm_clip.cosine_sim:.6f} "
                        f"FINAL(1057) cos={pm_1057.cosine_sim:.6f} rel_l2={pm_1057.rel_l2_err:.5f} max={pm_1057.max_abs_err:.4f}",
                        flush=True,
                    )
                except Exception as exc:
                    entry = {"tag": tag, "mode": mode_name, "status": f"FAILED: {exc}", "size_mb": size_mb}
                    print(f"  -> [{mode_name:22s}] {entry['status']}", flush=True)
                results.append(entry)
            tfl_p.unlink(missing_ok=True)

    out_p = Path("artifacts/milestone4_full_vision_eval.json")
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full vision evaluation to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
