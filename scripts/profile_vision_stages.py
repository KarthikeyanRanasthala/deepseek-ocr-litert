#!/usr/bin/env python3
"""Milestone 4 Step 1 & Step 3: Stage-by-stage DeepEncoder profiling & FP16 precision diagnostics.

Exports each DeepEncoder stage directly from `baidu/Unlimited-SVG/model-00001-of-000001.safetensors`
and measures on actual Apple M4 Pro Metal GPU (`ai-edge-litert`):
1. Exact PyTorch parity vs Baidu's original `deepencoder.py` (SAM, CLIP, projector, adapter).
2. Per-stage Metal GPU latency (ms), cold init, unified memory, `is_fully_accelerated`, and
   numerical parity across:
   - FP32 weights + FP32 compute (`enforce_f32=True`)
   - FP16 weights (`FLOAT_CASTING`) + FP32 compute (`enforce_f32=True`)
   - FP16 weights (`FLOAT_CASTING`) + FP16 compute (`enforce_f32=False`)
3. Targeted ablation of:
   - SAM global attention `chunk_h` (2, 4, 8), `compact_rel_pos` (True vs False), BMM vs SDPA
   - SAM local attention BMM vs SDPA
   - CLIP 24 blocks BMM vs `bidirectional_sdpa` and `var_scale` (1.0 vs 1/64) for FP16 safety
   - GPU-native `DeepEncoderVisionAdapter` (zero `BROADCAST_TO` CPU fallback)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import litert_torch
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from litert_quantizer import qtyping
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

from deepseek_ocr_litert.litert_runner import (
    export_module_to_tflite,
    inspect_tflite_graph,
    quantize_tflite,
    run_compiled_model,
)
from deepseek_ocr_litert.parity import compute_parity_metrics
from deepseek_ocr_litert.vision_encoder import (
    CLIPVisionStage,
    DeepEncoderVisionAdapter,
    DeepEncoderVisionEncoder,
    SAMGlobalBlock,
    SAMLocalBlock,
    SAMNeckAndDownsampler,
    SAMPatchEmbed,
)


def build_fp16_weight_only_recipe() -> list[dict[str, Any]]:
    """Weight-only FLOAT16 casting for FULLY_CONNECTED and CONV_2D via litert-quantizer."""
    rm = recipe_manager.RecipeManager()
    for op_name in (recipe_lib.TFLOperationName.FULLY_CONNECTED, recipe_lib.TFLOperationName.CONV_2D):
        rm.add_weight_only_config(
            regex=".*",
            operation_name=op_name,
            num_bits=16,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_key=recipe_lib.AlgorithmName.FLOAT_CASTING,
        )
    return rm.get_quantization_recipe()


def load_test_image_nhwc_01(img_path: Path, size: int = 2048) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(img_path))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        image = bg
    else:
        image = image.convert("RGB")
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    return (np.asarray(image, dtype=np.float32) / 255.0)[None, ...].copy()


def bench_stage(
    name: str,
    mod: nn.Module,
    inp: np.ndarray,
    ref_out: np.ndarray,
    work_dir: Path,
    *,
    quant_fp16: bool = True,
    test_f16_compute: bool = True,
    warmup: int = 2,
    iters: int = 6,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fp32_path = work_dir / f"{name}_fp32.tflite"
    t_exp = time.perf_counter()
    export_module_to_tflite(mod.eval(), (torch.from_numpy(inp),), fp32_path)
    exp_s = time.perf_counter() - t_exp

    variants: list[tuple[str, Path, bool]] = [("w_fp32_c_fp32", fp32_path, True)]
    if quant_fp16:
        fp16_path = work_dir / f"{name}_wfp16.tflite"
        quantize_tflite(fp32_path, fp16_path, build_fp16_weight_only_recipe())
        variants.append(("w_fp16_c_fp32", fp16_path, True))
        if test_f16_compute:
            variants.append(("w_fp16_c_fp16", fp16_path, False))
    elif test_f16_compute:
        variants.append(("w_fp32_c_fp16", fp32_path, False))

    for vtag, tfl_path, enforce_f32 in variants:
        try:
            r = run_compiled_model(
                tfl_path,
                [inp],
                backend="gpu",
                enforce_f32=enforce_f32,
                constant_tensor_sharing=True,
                warmup=warmup,
                iters=iters,
            )
            pm = compute_parity_metrics(ref_out, r.outputs[0])
            row = {
                "stage": name,
                "variant": vtag,
                "status": "ok",
                "size_mb": round(tfl_path.stat().st_size / 1e6, 2),
                "export_s": round(exp_s, 2),
                "full_accel": r.is_fully_accelerated,
                "init_s": r.init_s,
                "median_ms": round(r.latency_ms_median, 2),
                "p95_ms": round(r.latency_ms_p95, 2),
                "max_abs": pm.max_abs_err,
                "rel_l2": pm.rel_l2_err,
                "cos": pm.cosine_sim,
                "nans": pm.nan_count,
                "infs": pm.inf_count,
                "phys_gb": r.memory.get("phys_footprint_gb", -1.0),
            }
        except Exception as exc:
            row = {
                "stage": name,
                "variant": vtag,
                "status": f"FAILED: {type(exc).__name__}: {exc}",
                "size_mb": round(tfl_path.stat().st_size / 1e6, 2),
            }
        rows.append(row)
        if row["status"] == "ok":
            print(
                f"  [{name:24s} | {vtag:13s}] {row['size_mb']:6.1f}MB "
                f"accel={str(row['full_accel']):5s} med={row['median_ms']:7.2f}ms "
                f"cos={row['cos']:.7f} rel_l2={row['rel_l2']:.6f} max_abs={row['max_abs']:.5f} nans={row['nans']}",
                flush=True,
            )
        else:
            print(f"  [{name:24s} | {vtag:13s}] {row['status']}", flush=True)
    return rows


def main() -> int:
    st_path = Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors")
    img_path = Path("tests/fixtures/play_icon.png")
    img_np = load_test_image_nhwc_01(img_path, size=2048)

    print("=== Step 1: Load DeepEncoder directly from Baidu safetensors & verify PyTorch parity ===", flush=True)
    enc = DeepEncoderVisionEncoder(
        image_size=2048, global_chunk_h=4, use_clip_sdpa=False, compact_rel_pos=True
    ).eval()
    enc.load_from_safetensors(st_path)
    adp = DeepEncoderVisionAdapter(grid_size=32, hidden_size=1280).eval()
    adp.load_from_safetensors(st_path)

    # Capture real intermediate activations using our exact FP32 PyTorch implementation on MPS/CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc_dev = enc.to(device)
    with torch.no_grad():
        t0 = time.perf_counter()
        x = enc_dev.sam_patch(torch.from_numpy(img_np).to(device))
        x_patch = x.cpu().numpy()
        # Capture input/output of first local block (blk 0) and first global block (blk 2)
        x_blk0_in = x_patch
        x = enc_dev.sam_blocks[0](x)
        x_blk0_out = x.cpu().numpy()
        x = enc_dev.sam_blocks[1](x)
        x_blk2_in = x.cpu().numpy()
        x = enc_dev.sam_blocks[2](x)
        x_blk2_out = x.cpu().numpy()
        for bi in range(3, 12):
            x = enc_dev.sam_blocks[bi](x)
        x_sam_blocks_out = x.cpu().numpy()
        sam_flat = enc_dev.sam_neck(x)
        x_sam_flat = sam_flat.cpu().numpy()
        clip_out = enc_dev.clip(sam_flat)
        x_clip_out = clip_out.cpu().numpy()
        combined = torch.cat([clip_out[:, 1:, :], sam_flat], dim=-1)
        proj_out = enc_dev.projector(combined.reshape(-1, 2048)).reshape(1, -1, 1280)
        x_proj_out = proj_out.cpu().numpy()
        x_adp_out = adp(proj_out.cpu()).numpy()
        print(f"PyTorch DeepEncoder forward on {device} took {time.perf_counter() - t0:.2f}s", flush=True)

    enc = enc_dev.cpu()
    # Compare against Baidu's verbatim deepencoder.py output saved in captured_real_activations.pt!
    cap = torch.load("artifacts/captured_real_activations.pt", map_location="cpu", weights_only=False)
    ref_baidu_1057 = cap["vision_embeddings"].numpy()
    pm_pt = compute_parity_metrics(ref_baidu_1057, x_adp_out)
    print(
        f"PyTorch DeepEncoderVisionEncoder+Adapter vs Baidu deepencoder.py: "
        f"max_abs={pm_pt.max_abs_err:.7f} rel_l2={pm_pt.rel_l2_err:.7f} cos={pm_pt.cosine_sim:.9f}",
        flush=True,
    )
    print(
        f"Activation magnitude audit (for FP16 safety): "
        f"sam_patch=[{x_patch.min():.2f}, {x_patch.max():.2f}] "
        f"sam_blk2=[{x_blk2_out.min():.2f}, {x_blk2_out.max():.2f}] "
        f"sam_flat=[{x_sam_flat.min():.2f}, {x_sam_flat.max():.2f}] "
        f"clip_out=[{x_clip_out.min():.2f}, {x_clip_out.max():.2f}] "
        f"proj_out=[{x_proj_out.min():.2f}, {x_proj_out.max():.2f}]",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="vis_prof_") as td:
        wdir = Path(td)

        print("\n=== Stage 1: SAM Patch Embed (2048x2048 -> 128x128x768) ===", flush=True)
        all_rows += bench_stage("sam_patch", enc.sam_patch, img_np, x_patch, wdir)

        print("\n=== Stage 2: SAM Local Block 0 (1 of 8 window-14 blocks) ===", flush=True)
        all_rows += bench_stage("sam_local_b0_bmm", enc.sam_blocks[0], x_blk0_in, x_blk0_out, wdir)
        # Test SDPA for SAM Local Block 0
        blk0_sdpa = SAMLocalBlock(dim=768, num_heads=12, window_size=14, grid_size=128, use_sdpa=True).eval()
        blk0_sdpa.load_state_dict(enc.sam_blocks[0].state_dict(), strict=True)
        all_rows += bench_stage("sam_local_b0_sdpa", blk0_sdpa, x_blk0_in, x_blk0_out, wdir, quant_fp16=True)

        print("\n=== Stage 3: SAM Global Block 2 (1 of 4 128x128 blocks, 16,384 tokens) ===", flush=True)
        for ch in (2, 4, 8):
            for compact in (True, False):
                if ch != 4 and not compact:
                    continue
                gb = SAMGlobalBlock(
                    dim=768, num_heads=12, grid_size=128, chunk_h=ch, compact_rel_pos=compact, use_sdpa=False
                ).eval()
                gb.norm1.load_state_dict(enc.sam_blocks[2].norm1.state_dict())
                gb.qkv.load_state_dict(enc.sam_blocks[2].qkv.state_dict())
                gb.proj.load_state_dict(enc.sam_blocks[2].proj.state_dict())
                gb.norm2.load_state_dict(enc.sam_blocks[2].norm2.state_dict())
                gb.mlp.load_state_dict(enc.sam_blocks[2].mlp.state_dict())
                # Load rel_pos directly from safetensors
                from safetensors import safe_open
                with safe_open(str(st_path), framework="pt", device="cpu") as sf:
                    gb.set_rel_pos(
                        sf.get_tensor("model.sam_model.blocks.2.attn.rel_pos_h").float(),
                        sf.get_tensor("model.sam_model.blocks.2.attn.rel_pos_w").float(),
                    )
                tag = f"sam_glob_b2_ch{ch}_{'cmp' if compact else 'tbl'}"
                all_rows += bench_stage(tag, gb, x_blk2_in, x_blk2_out, wdir, warmup=1, iters=3)

        # Also test SAM Global Block 2 with bidirectional_sdpa!
        gb_sdpa = SAMGlobalBlock(
            dim=768, num_heads=12, grid_size=128, chunk_h=8, compact_rel_pos=True, use_sdpa=True
        ).eval()
        gb_sdpa.load_state_dict(enc.sam_blocks[2].state_dict(), strict=True)
        all_rows += bench_stage("sam_glob_b2_ch8_sdpa", gb_sdpa, x_blk2_in, x_blk2_out, wdir, warmup=1, iters=3)

        print("\n=== Stage 4: SAM Neck + net_2 + net_3 Downsampler (128x128x768 -> 1024x1024) ===", flush=True)
        all_rows += bench_stage("sam_neck_down", enc.sam_neck, x_sam_blocks_out, x_sam_flat, wdir)

        print("\n=== Stage 5: CLIP-L 24 Blocks (BMM vs bidirectional_sdpa, var_scale=1.0 vs 1/64) ===", flush=True)
        all_rows += bench_stage("clip_24_bmm", enc.clip, x_sam_flat, x_clip_out, wdir, warmup=1, iters=4)

        clip_sdpa = CLIPVisionStage(num_layers=24, dim=1024, num_heads=16, mlp_dim=4096, grid_size=32, var_scale=1.0, use_sdpa=True).eval()
        clip_sdpa.load_state_dict(enc.clip.state_dict(), strict=True)
        all_rows += bench_stage("clip_24_sdpa", clip_sdpa, x_sam_flat, x_clip_out, wdir, warmup=1, iters=4)

        clip_sdpa_vs = CLIPVisionStage(num_layers=24, dim=1024, num_heads=16, mlp_dim=4096, grid_size=32, var_scale=1.0 / 64.0, use_sdpa=True).eval()
        clip_sdpa_vs.load_state_dict(enc.clip.state_dict(), strict=True)
        all_rows += bench_stage("clip_24_sdpa_vscale", clip_sdpa_vs, x_sam_flat, x_clip_out, wdir, warmup=1, iters=4)

        print("\n=== Stage 6: Projector + GPU-native Vision Adapter ===", flush=True)
        class _Proj(nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p
            def forward(self, z):
                return self.p(z.reshape(-1, 2048)).reshape(1, -1, 1280)

        comb_np = np.concatenate([x_clip_out[:, 1:, :], x_sam_flat], axis=-1).astype(np.float32)
        all_rows += bench_stage("projector", _Proj(enc.projector), comb_np, x_proj_out, wdir)
        all_rows += bench_stage("vision_adapter_gpu", adp, x_proj_out, x_adp_out, wdir, quant_fp16=False)

    out_json = Path("artifacts/milestone4_stage_profile.json")
    out_json.write_text(
        json.dumps(
            {
                "pytorch_vs_baidu_deepencoder": pm_pt.to_dict(),
                "stages": all_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved stage profile to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
