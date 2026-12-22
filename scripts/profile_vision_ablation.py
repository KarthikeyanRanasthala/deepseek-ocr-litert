#!/usr/bin/env python3
"""Focused Milestone 4 ablation: SAMLocal (rank<=4), SAMGlobal (sdpa_aug zero-mask Flash Attention
+ FP16 error root-cause), and CLIP-24 (rank<=4 BMM vs bidirectional_sdpa + FP16)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
import torch

from deepseek_ocr_litert.litert_runner import (
    export_module_to_tflite,
    quantize_tflite,
    run_compiled_model,
)
from deepseek_ocr_litert.parity import compute_parity_metrics
from deepseek_ocr_litert.vision_encoder import (
    CLIPVisionStage,
    DeepEncoderVisionEncoder,
    SAMGlobalBlock,
    SAMLocalBlock,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_vision_stages import build_fp16_weight_only_recipe, load_test_image_nhwc_01  # noqa: E402


def run_ablation_case(
    name: str,
    mod: torch.nn.Module,
    inp: np.ndarray,
    ref: np.ndarray,
    wdir: Path,
    *,
    warmup: int = 1,
    iters: int = 4,
    run_fp32_w: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fp32_p = wdir / f"{name}_fp32.tflite"
    fp16_p = wdir / f"{name}_wfp16.tflite"
    export_module_to_tflite(mod.eval(), (torch.from_numpy(inp),), fp32_p)
    quantize_tflite(fp32_p, fp16_p, build_fp16_weight_only_recipe())

    variants: list[tuple[str, Path, bool]] = []
    if run_fp32_w:
        variants.append(("w_fp32_c_fp32", fp32_p, True))
    variants.append(("w_fp16_c_fp32", fp16_p, True))
    variants.append(("w_fp16_c_fp16", fp16_p, False))

    for vtag, path, enforce_f32 in variants:
        try:
            r = run_compiled_model(
                path,
                [inp],
                backend="gpu",
                enforce_f32=enforce_f32,
                constant_tensor_sharing=True,
                warmup=warmup,
                iters=iters,
            )
            pm = compute_parity_metrics(ref, r.outputs[0])
            row = {
                "case": name,
                "variant": vtag,
                "status": "ok",
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "full_accel": r.is_fully_accelerated,
                "init_s": r.init_s,
                "median_ms": round(r.latency_ms_median, 2),
                "p95_ms": round(r.latency_ms_p95, 2),
                "cos": pm.cosine_sim,
                "rel_l2": pm.rel_l2_err,
                "max_abs": pm.max_abs_err,
                "nans": pm.nan_count,
                "phys_gb": r.memory.get("phys_footprint_gb", -1.0),
            }
        except Exception as exc:
            row = {
                "case": name,
                "variant": vtag,
                "status": f"FAILED: {type(exc).__name__}: {exc}",
                "size_mb": round(path.stat().st_size / 1e6, 2),
            }
        rows.append(row)
        if row["status"] == "ok":
            print(
                f"  [{name:24s} | {vtag:13s}] {row['size_mb']:6.1f}MB accel={str(row['full_accel']):5s} "
                f"med={row['median_ms']:7.2f}ms phys={row['phys_gb']:5.2f}GB "
                f"cos={row['cos']:.7f} rel_l2={row['rel_l2']:.6f} max_abs={row['max_abs']:.5f} nans={row['nans']}",
                flush=True,
            )
        else:
            print(f"  [{name:24s} | {vtag:13s}] {row['status']}", flush=True)
    return rows


def main() -> int:
    st_path = Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors")
    img_np = load_test_image_nhwc_01(Path("tests/fixtures/play_icon.png"), size=2048)

    enc = DeepEncoderVisionEncoder(image_size=2048, global_chunk_h=8, use_clip_sdpa=False).eval()
    enc.load_from_safetensors(st_path)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc_dev = enc.to(device)
    with torch.no_grad():
        x = enc_dev.sam_patch(torch.from_numpy(img_np).to(device))
        x_b0_in = x.cpu().numpy()
        x = enc_dev.sam_blocks[0](x)
        x_b0_out = x.cpu().numpy()
        x = enc_dev.sam_blocks[1](x)
        x_b2_in = x.cpu().numpy()
        x = enc_dev.sam_blocks[2](x)
        x_b2_out = x.cpu().numpy()
        for bi in range(3, 12):
            x = enc_dev.sam_blocks[bi](x)
        sam_flat = enc_dev.sam_neck(x)
        x_sam_flat = sam_flat.cpu().numpy()
        clip_out = enc_dev.clip(sam_flat)
        x_clip_out = clip_out.cpu().numpy()
    enc = enc_dev.cpu()

    # Load rel_pos for block 0 and block 2
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        b0_rph = sf.get_tensor("model.sam_model.blocks.0.attn.rel_pos_h").float()
        b0_rpw = sf.get_tensor("model.sam_model.blocks.0.attn.rel_pos_w").float()
        b2_rph = sf.get_tensor("model.sam_model.blocks.2.attn.rel_pos_h").float()
        b2_rpw = sf.get_tensor("model.sam_model.blocks.2.attn.rel_pos_w").float()

    all_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="vis_abl_") as td:
        wdir = Path(td)

        print("=== A. SAM Local Block 0 (1 of 8 window-14 blocks, rank <= 4) ===", flush=True)
        for mode in ("bmm", "sdpa_mask", "sdpa_aug"):
            blk = SAMLocalBlock(dim=768, num_heads=12, window_size=14, grid_size=128, attn_mode=mode).eval()
            blk.load_state_dict(enc.sam_blocks[0].state_dict(), strict=False)
            blk.set_rel_pos(b0_rph, b0_rpw)
            all_rows += run_ablation_case(f"sam_local_{mode}", blk, x_b0_in, x_b0_out, wdir, run_fp32_w=(mode == "bmm"))

        print("\n=== B. SAM Global Block 2 (1 of 4 128x128 blocks, 16,384 tokens): sdpa_aug & FP16 diagnosis ===", flush=True)
        gb_aug = SAMGlobalBlock(dim=768, num_heads=12, grid_size=128, chunk_h=8, attn_mode="sdpa_aug").eval()
        gb_aug.load_state_dict(enc.sam_blocks[2].state_dict(), strict=False)
        gb_aug.set_rel_pos(b2_rph, b2_rpw)
        all_rows += run_ablation_case("sam_glob_sdpa_aug", gb_aug, x_b2_in, x_b2_out, wdir, warmup=1, iters=3, run_fp32_w=True)

        # Also test SAM Global Block 2 with var_scale=1/64 to check whether LayerNorm or Softmax causes FP16 error!
        gb_vs = SAMGlobalBlock(dim=768, num_heads=12, grid_size=128, chunk_h=8, var_scale=1.0 / 64.0, attn_mode="bmm").eval()
        gb_vs.load_state_dict(enc.sam_blocks[2].state_dict(), strict=False)
        gb_vs.set_rel_pos(b2_rph, b2_rpw)
        all_rows += run_ablation_case("sam_glob_bmm_vscale", gb_vs, x_b2_in, x_b2_out, wdir, warmup=1, iters=3)

        # Also test SAM Global Block 2 MLP-only in FP16 vs Attn-only in FP16 to pinpoint the FP16 error source!
        class _Norm1AttnOnly(torch.nn.Module):
            def __init__(self, b):
                super().__init__()
                self.n1 = b.norm1
                self.mlp = b.mlp
            def forward(self, z):
                return self.mlp(self.n1(z))

        mlp_mod = _Norm1AttnOnly(enc.sam_blocks[2]).eval()
        with torch.no_grad():
            ref_mlp = mlp_mod(torch.from_numpy(x_b2_in)).numpy()
        all_rows += run_ablation_case("sam_glob_norm_mlp_only", mlp_mod, x_b2_in, ref_mlp, wdir, warmup=1, iters=3)

        print("\n=== C. CLIP-L 24 Blocks (rank <= 4: BMM vs bidirectional_sdpa, var_scale) ===", flush=True)
        for label, use_sdpa, vs in (
            ("clip24_bmm", False, 1.0),
            ("clip24_sdpa", True, 1.0),
            ("clip24_sdpa_vscale", True, 1.0 / 64.0),
        ):
            cm_mod = CLIPVisionStage(
                num_layers=24, dim=1024, num_heads=16, mlp_dim=4096, grid_size=32, var_scale=vs, use_sdpa=use_sdpa
            ).eval()
            cm_mod.load_state_dict(enc.clip.state_dict(), strict=True)
            all_rows += run_ablation_case(label, cm_mod, x_sam_flat, x_clip_out, wdir, warmup=1, iters=4, run_fp32_w=(label == "clip24_sdpa"))

    out_p = Path("artifacts/milestone4_stage_ablation.json")
    out_p.write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\nSaved ablation results to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
