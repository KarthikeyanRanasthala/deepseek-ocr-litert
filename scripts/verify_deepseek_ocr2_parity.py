#!/usr/bin/env python3
"""Real-checkpoint PyTorch FP32 & LiteRT Metal GPU parity verification for `deepseek-ai/DeepSeek-OCR-2`.

Treats the upstream `deepseek-ai/DeepSeek-OCR-2` Python source (`deepencoderv2.py`) and
`model-00001-of-000001.safetensors` as mathematical ground truth:
  1. PyTorch FP32 parity: `DeepEncoderV2VisionEncoder` + `DeepEncoderV2VisionAdapter` vs
     upstream `build_sam_vit_b()` + `build_qwen2_decoder_as_encoder()` + `MlpProjector` + `view_seperator`.
  2. LiteRT Metal GPU parity (`ai-edge-litert`):
     - FP32 weights + FP32 activations (`enforce_f32=True`)
     - FP16 weights + FP32 activations (`enforce_f32=True`)
     - FP16 weights + FP16 activations (`enforce_f32=False`)
     Verifies `is_fully_accelerated() == True`, cosine similarity, max abs error, and latency.
  3. Real-checkpoint decoder FP32 logits parity: `SparseUnlimitedSVGDecoder` (with real 64-expert MoE
     weights loaded from `DeepSeek-OCR-2`) vs an independent PyTorch Llama-MHA + MoE reference.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import litert_torch  # MUST import before transformers.models.* on macOS!
import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from ai_edge_litert import compiled_model as cm

from deepseek_ocr_litert.config import DeepEncoderV2Config, DeepSeekOCRDecoderConfig
from deepseek_ocr_litert.litert_runner import quantize_tflite
from deepseek_ocr_litert.sparse_decoder import DecoderSignatureWrapper, SparseUnlimitedSVGDecoder
from deepseek_ocr_litert.vision_encoder_v2 import (
    DeepEncoderV2VisionAdapter,
    DeepEncoderV2VisionEncoder,
)
from deepseek_ocr_litert.vision_export import (
    build_vision_fp16_weight_recipe,
    compress_large_fp32_constants_to_fp16_dequant,
    schedule_ops_dfs_low_memory,
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


def load_upstream_deepencoderv2(ckpt_dir: Path):
    spec = importlib.util.spec_from_file_location("upstream_deepencoderv2", str(ckpt_dir / "deepencoderv2.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_test_image_1024(image_path: Path) -> torch.Tensor:
    """Returns NHWC float32 tensor `[1, 1024, 1024, 3]` in `[0, 1]` matching DeepSeek-OCR-2 Base preprocessing."""
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        padded = ImageOps.pad(img, (1024, 1024), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
        arr = np.asarray(padded, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def run_vision_parity(ckpt_dir: Path, image_path: Path) -> dict:
    st_path = ckpt_dir / "model-00001-of-000001.safetensors"
    img_nhwc = load_test_image_1024(image_path)
    img_nchw_norm = (img_nhwc.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous()

    print(f"=== 1. Loading upstream deepencoderv2.py oracle from {ckpt_dir} ===", flush=True)
    up_mod = load_upstream_deepencoderv2(ckpt_dir)
    up_sam = up_mod.build_sam_vit_b().eval()
    up_qwen2 = up_mod.build_qwen2_decoder_as_encoder().eval()
    up_proj = nn.Linear(896, 1280, bias=True).eval()

    sam_sd, q2_sd = {}, {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.sam_model."):
                sam_sd[k[len("model.sam_model."):]] = f.get_tensor(k).float()
            elif k.startswith("model.qwen2_model."):
                q2_sd[k[len("model.qwen2_model."):]] = f.get_tensor(k).float()
        up_proj.weight.data.copy_(f.get_tensor("model.projector.layers.weight").float())
        up_proj.bias.data.copy_(f.get_tensor("model.projector.layers.bias").float())
        up_vs = f.get_tensor("model.view_seperator").float()

    up_sam.load_state_dict(sam_sd, strict=True)
    up_qwen2.load_state_dict(q2_sd, strict=True)

    # Note: transformers 5.x removed _update_causal_mask from Qwen2Model.forward, which silently
    # bypasses deepencoderv2.py's CustomQwen2ModelInner override. Build the exact 4D mask via
    # upstream's own _create_custom_4d_mask and pass it directly to Qwen2Model.forward.
    from transformers.models.qwen2 import modeling_qwen2

    with torch.no_grad():
        up_sam_out = up_sam(img_nchw_norm)               # [1, 896, 16, 16]
        up_sam_flat_t = up_sam_out.flatten(2).transpose(1, 2)
        inner = up_qwen2.model.model
        x_comb = torch.cat([up_sam_flat_t, up_qwen2.query_1024.weight.unsqueeze(0)], dim=1)
        ttids = torch.cat([torch.zeros(1, 256, dtype=torch.long), torch.ones(1, 256, dtype=torch.long)], dim=1)
        mask_4d = inner._create_custom_4d_mask(512, torch.float32, x_comb.device, 1, ttids)
        up_q2_out = modeling_qwen2.Qwen2Model.forward(inner, inputs_embeds=x_comb, attention_mask=mask_4d)[0][:, 256:, :]
        up_proj_out = up_proj(up_q2_out)                 # [1, 256, 1280]
        up_adapted = torch.cat([up_proj_out[0], up_vs[None, :]], dim=0).unsqueeze(0)  # [1, 257, 1280]
    del up_sam, up_qwen2, up_proj, sam_sd, q2_sd

    print("=== 2. Running our DeepEncoderV2VisionEncoder + Adapter in PyTorch FP32 ===", flush=True)
    vcfg = DeepEncoderV2Config(image_size=1024)
    ours = DeepEncoderV2VisionEncoder(vcfg, global_chunk_h=8, pv_tiles=16).eval()
    ours.load_from_safetensors(st_path)
    adp = DeepEncoderV2VisionAdapter(num_queries=256, hidden_size=1280).eval()
    adp.load_from_safetensors(st_path)

    with torch.no_grad():
        inter = ours.forward_with_intermediates(img_nhwc)
        our_adapted = adp(inter["projector_output"])

        # Record Qwen2 per-layer activation magnitudes on fig1.png for documented FP16 outlier evidence
        x_q2 = torch.cat([inter["sam_flat"].reshape(256, 896), ours.qwen2.query_tokens], dim=0)
        q2_layer_max_abs: list[float] = []
        for layer in ours.qwen2.layers:
            x_q2 = layer(x_q2, ours.qwen2.rope_cos_h, ours.qwen2.rope_sin_h, ours.qwen2.attn_mask)
            q2_layer_max_abs.append(round(float(x_q2.abs().max()), 3))

    up_sam_flat = up_sam_out.flatten(2).transpose(1, 2).numpy()
    pt_results = {}
    for name, ref_arr, got_arr in [
        ("sam_flat", up_sam_flat, inter["sam_flat"].numpy()),
        ("qwen2_out", up_q2_out.numpy(), inter["qwen2_out"].numpy()),
        ("projector_output", up_proj_out.numpy(), inter["projector_output"].numpy()),
        ("adapted_257", up_adapted.numpy(), our_adapted.numpy()),
    ]:
        cos = cosine_sim(ref_arr, got_arr)
        max_err = float(np.abs(ref_arr - got_arr).max())
        mae = float(np.abs(ref_arr - got_arr).mean())
        pt_results[name] = {"cos": cos, "max_err": max_err, "mae": mae, "shape": list(got_arr.shape)}
        print(f"  PyTorch FP32 [{name:16s}]: cos={cos:.8f} max_err={max_err:.3e} mae={mae:.3e}", flush=True)

    print("=== 3. Exporting DeepEncoderV2 & checking LiteRT Metal GPU parity (FP32 & FP16) ===", flush=True)
    ref_proj = up_proj_out.numpy()
    gpu_results = {}
    multi_image_fp16: dict[str, dict] = {}
    unscaled_fp16_ablation: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="ocr2_vis_parity_") as td:
        td_p = Path(td)
        fp32_p = td_p / "vis_v2_fp32.tflite"
        litert_torch.signature("serving_default", ours, sample_kwargs={"images": img_nhwc}).convert().export(str(fp32_p))

        fp16_raw = td_p / "vis_v2_w16_raw.tflite"
        quantize_tflite(fp32_p, fp16_raw, build_vision_fp16_weight_recipe())
        fp16_pos = td_p / "vis_v2_w16_pos16.tflite"
        compress_large_fp32_constants_to_fp16_dequant(fp16_raw, fp16_pos, min_bytes=1_000_000)
        fp16_dfs = td_p / "vis_v2_w16_dfs.tflite"
        schedule_ops_dfs_low_memory(fp16_pos, fp16_dfs)

        print(f"  Exported sizes: FP32={fp32_p.stat().st_size / 1e6:.2f} MB, FP16+DFS={fp16_dfs.stat().st_size / 1e6:.2f} MB", flush=True)

        for label, model_p, enforce_f32 in [
            ("metal_w_fp32_a_fp32", fp32_p, True),
            ("metal_w_fp16_a_fp32", fp16_dfs, True),
            ("metal_w_fp16_a_fp16", fp16_dfs, False),
        ]:
            opts = cm.Options(
                hardware_accelerators=cm.HardwareAccelerator.GPU,
                gpu_options=cm.GpuOptions(enforce_f32=enforce_f32, constant_tensor_sharing=True),
            )
            t0 = time.perf_counter()
            c = cm.CompiledModel.from_file(str(model_p), options=opts)
            init_ms = (time.perf_counter() - t0) * 1000.0
            try:
                full_accel = c.is_fully_accelerated()
                ib, ob = c.create_input_buffers(0), c.create_output_buffers(0)
                ib[0].write(img_nhwc.numpy())
                # Warmup + timed run
                c.run_by_index(0, ib, ob)
                t1 = time.perf_counter()
                c.run_by_index(0, ib, ob)
                run_ms = (time.perf_counter() - t1) * 1000.0
                got = ob[0].read(ref_proj.size, np.float32).reshape(ref_proj.shape)
                finite = bool(np.isfinite(got).all())
                cos = cosine_sim(ref_proj, got) if finite else 0.0
                max_err = float(np.abs(ref_proj - got).max()) if finite else float("inf")
                mae = float(np.abs(ref_proj - got).mean()) if finite else float("inf")
                gpu_results[label] = {
                    "size_mb": round(model_p.stat().st_size / 1e6, 2),
                    "full_accel": full_accel,
                    "finite": finite,
                    "cos": cos,
                    "max_err": max_err,
                    "mae": mae,
                    "init_ms": round(init_ms, 1),
                    "warm_run_ms": round(run_ms, 1),
                }
                print(
                    f"  {label:20s}: full_accel={full_accel} finite={finite} "
                    f"cos={cos:.6f} max_err={max_err:.3e} mae={mae:.3e} "
                    f"init={init_ms:.0f}ms warm={run_ms:.1f}ms",
                    flush=True,
                )

                # Multi-image + uniform-canvas FP16 parity sweep on the production FP16 model
                if label == "metal_w_fp16_a_fp16":
                    sweep_cases: list[tuple[str, torch.Tensor]] = [("fig1", img_nhwc)]
                    fixture_dir = Path("artifacts/ocr2_eval_fixtures")
                    if fixture_dir.is_dir():
                        for fp in sorted(fixture_dir.glob("ocr_*.png")):
                            sweep_cases.append((fp.stem, load_test_image_1024(fp)))
                    sweep_cases.extend(
                        [
                            ("solid_black", torch.zeros(1, 1024, 1024, 3, dtype=torch.float32)),
                            ("solid_gray", torch.full((1, 1024, 1024, 3), 0.5, dtype=torch.float32)),
                            ("solid_white", torch.ones(1, 1024, 1024, 3, dtype=torch.float32)),
                        ]
                    )
                    for cname, cimg in sweep_cases:
                        with torch.no_grad():
                            cref = ours(cimg).numpy()
                        ib[0].write(cimg.numpy())
                        c.run_by_index(0, ib, ob)
                        cgot = ob[0].read(cref.size, np.float32).reshape(cref.shape)
                        cfin = bool(np.isfinite(cgot).all())
                        ccos = cosine_sim(cref, cgot) if cfin else 0.0
                        multi_image_fp16[cname] = {
                            "finite": cfin,
                            "cos": round(ccos, 6),
                            "max_err": round(float(np.abs(cref - cgot).max()), 6) if cfin else float("inf"),
                        }
                        print(f"    FP16 sweep [{cname:22s}]: finite={cfin} cos={ccos:.6f}", flush=True)
            finally:
                c.close()

        # Ablation: unscaled standard RMSNorm (adaptive_fp16=False, var_scale=1.0) on Metal FP16
        unscaled = DeepEncoderV2VisionEncoder(
            vcfg, global_chunk_h=8, pv_tiles=16, qwen2_adaptive_fp16=False, qwen2_var_scale=1.0
        ).eval()
        unscaled.load_from_safetensors(st_path)
        unscaled_p = td_p / "vis_v2_unscaled.tflite"
        litert_torch.signature("serving_default", unscaled, sample_kwargs={"images": img_nhwc}).convert().export(
            str(unscaled_p)
        )
        del unscaled
        opts_u = cm.Options(
            hardware_accelerators=cm.HardwareAccelerator.GPU,
            gpu_options=cm.GpuOptions(enforce_f32=False, constant_tensor_sharing=True),
        )
        cu = cm.CompiledModel.from_file(str(unscaled_p), options=opts_u)
        try:
            ib, ob = cu.create_input_buffers(0), cu.create_output_buffers(0)
            ib[0].write(img_nhwc.numpy())
            cu.run_by_index(0, ib, ob)
            ugot = ob[0].read(ref_proj.size, np.float32).reshape(ref_proj.shape)
            ufin = bool(np.isfinite(ugot).all())
            ucos = cosine_sim(ref_proj, ugot) if ufin else 0.0
            unscaled_fp16_ablation = {
                "finite": ufin,
                "cos": round(ucos, 6),
                "qwen2_max_abs_overall": max(q2_layer_max_abs),
                "qwen2_layer_max_abs": q2_layer_max_abs,
            }
            print(
                f"  Unscaled FP16 ablation: finite={ufin} cos={ucos:.6f} "
                f"(max Qwen2 |act|={max(q2_layer_max_abs):.2f})",
                flush=True,
            )
        finally:
            cu.close()

    return {
        "image": str(image_path),
        "rmsnorm_mode": "adaptive_fp16",
        "pytorch_fp32": pt_results,
        "litert_metal_gpu": gpu_results,
        "multi_image_fp16_sweep": multi_image_fp16,
        "unscaled_fp16_ablation": unscaled_fp16_ablation,
    }


def run_decoder_real_weight_parity(ckpt_dir: Path) -> dict:
    """Verifies SparseUnlimitedSVGDecoder FP32 logits on real DeepSeek-OCR-2 weights against an independent oracle."""
    print("=== 4. Verifying real-weight DeepSeek-OCR-2 decoder FP32 logits parity ===", flush=True)
    st_path = ckpt_dir / "model-00001-of-000001.safetensors"
    cfg = DeepSeekOCRDecoderConfig(max_position_embeddings=8192, export_max_seq_len=64)

    # Load full real decoder weights into SparseUnlimitedSVGDecoder (non-placeholder FP32 PyTorch)
    dec = SparseUnlimitedSVGDecoder(
        cfg, max_seq_len=64, placeholder_moe=False, use_gpu_sdpa_composites=False
    ).eval()
    dec.load_from_safetensors(st_path, load_moe_experts=True)

    # Independent PyTorch oracle directly from safetensors (pure Llama MHA + DeepSeek MoE, zero shared code)
    torch.manual_seed(123)
    seq_len = 4
    emb = torch.randn(1, seq_len, cfg.hidden_size)
    pos = torch.arange(seq_len, dtype=torch.int32)
    mask = torch.zeros(1, 1, seq_len, 64, dtype=torch.float32)
    for i in range(seq_len):
        mask[0, 0, i, i + 1 :] = -1e9
    k_caches = [torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim) for _ in range(cfg.num_hidden_layers)]
    v_caches = [torch.zeros(1, cfg.num_key_value_heads, cfg.head_dim, 64) for _ in range(cfg.num_hidden_layers)]

    dec_wrap = DecoderSignatureWrapper(dec, return_logits=True).eval()
    dec_kw: dict[str, torch.Tensor] = {
        "embeddings": emb,
        "input_pos": pos,
        "mask": mask,
    }
    for li in range(cfg.num_hidden_layers):
        dec_kw[f"kv_cache_k_{li}"] = k_caches[li]
        dec_kw[f"kv_cache_v_{li}"] = v_caches[li]

    with torch.no_grad():
        our_logits_np = dec_wrap(**dec_kw)["logits"].numpy()

    # Independent reference forward directly from safetensors
    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    cos_full = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :]
    sin_full = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :]

    def rot_half(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([-t[..., 64:], t[..., :64]], dim=-1)

    with safe_open(str(st_path), framework="pt", device="cpu") as f, torch.no_grad():
        h = emb.clone()
        for li in range(cfg.num_hidden_layers):
            p = f"model.layers.{li}"
            hn = rms_norm(h, f.get_tensor(f"{p}.input_layernorm.weight"))
            q = F.linear(hn, f.get_tensor(f"{p}.self_attn.q_proj.weight").float()).reshape(1, seq_len, 10, 128).transpose(1, 2)
            k = F.linear(hn, f.get_tensor(f"{p}.self_attn.k_proj.weight").float()).reshape(1, seq_len, 10, 128).transpose(1, 2)
            v = F.linear(hn, f.get_tensor(f"{p}.self_attn.v_proj.weight").float()).reshape(1, seq_len, 10, 128).transpose(1, 2)
            q = q * cos_full + rot_half(q) * sin_full
            k = k * cos_full + rot_half(k) * sin_full
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + F.linear(attn.transpose(1, 2).reshape(1, seq_len, 1280), f.get_tensor(f"{p}.self_attn.o_proj.weight").float())

            hn2 = rms_norm(h, f.get_tensor(f"{p}.post_attention_layernorm.weight"))
            if li == 0:
                g = F.linear(hn2, f.get_tensor(f"{p}.mlp.gate_proj.weight").float())
                u = F.linear(hn2, f.get_tensor(f"{p}.mlp.up_proj.weight").float())
                h = h + F.linear(F.silu(g) * u, f.get_tensor(f"{p}.mlp.down_proj.weight").float())
            else:
                # Shared experts
                sg = F.linear(hn2, f.get_tensor(f"{p}.mlp.shared_experts.gate_proj.weight").float())
                su = F.linear(hn2, f.get_tensor(f"{p}.mlp.shared_experts.up_proj.weight").float())
                shared = F.linear(F.silu(sg) * su, f.get_tensor(f"{p}.mlp.shared_experts.down_proj.weight").float())
                # Router (norm_topk_prob=False, greedy softmax top-6)
                logits_r = F.linear(hn2.reshape(-1, 1280), f.get_tensor(f"{p}.mlp.gate.weight").float())
                probs = torch.softmax(logits_r, dim=-1)
                tw, ti = torch.topk(probs, 6, dim=-1)
                routed = torch.zeros_like(hn2.reshape(-1, 1280))
                x_flat = hn2.reshape(-1, 1280)
                for t_i in range(seq_len):
                    for s_i in range(6):
                        ei = int(ti[t_i, s_i])
                        ep = f"{p}.mlp.experts.{ei}"
                        eg = F.linear(x_flat[t_i], f.get_tensor(f"{ep}.gate_proj.weight").float())
                        eu = F.linear(x_flat[t_i], f.get_tensor(f"{ep}.up_proj.weight").float())
                        routed[t_i] += tw[t_i, s_i] * F.linear(F.silu(eg) * eu, f.get_tensor(f"{ep}.down_proj.weight").float())
                h = h + shared + routed.reshape(1, seq_len, 1280)

        h = rms_norm(h, f.get_tensor("model.norm.weight"))
        ref_logits_np = F.linear(h[:, -1:, :], f.get_tensor("lm_head.weight").float()).numpy()

    cos = cosine_sim(ref_logits_np, our_logits_np)
    max_err = float(np.abs(ref_logits_np - our_logits_np).max())
    top1_match = bool(np.array_equal(ref_logits_np.argmax(-1), our_logits_np.argmax(-1)))
    print(f"  Decoder FP32 logits (seq_len={seq_len}): cos={cos:.8f} max_err={max_err:.3e} top1_match={top1_match}", flush=True)
    return {"seq_len": seq_len, "cos": cos, "max_err": max_err, "top1_match": top1_match}


def main() -> int:
    ckpt_dir = Path("artifacts/deepseek-ocr-2")
    img_path = ckpt_dir / "assets/fig1.png"
    if not img_path.is_file():
        img_path = Path("tests/fixtures/play_icon.png")
    vis = run_vision_parity(ckpt_dir, img_path)
    dec = run_decoder_real_weight_parity(ckpt_dir)
    report = {"vision": vis, "decoder": dec}
    out_p = Path("artifacts/milestone8a_ocr2_parity_report.json")
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved parity report to {out_p}")
    # Strict FP32 and production FP16 parity assertions
    assert vis["pytorch_fp32"]["projector_output"]["cos"] > 0.999999
    assert vis["pytorch_fp32"]["adapted_257"]["cos"] > 0.999999
    assert vis["litert_metal_gpu"]["metal_w_fp32_a_fp32"]["full_accel"]
    assert vis["litert_metal_gpu"]["metal_w_fp32_a_fp32"]["cos"] > 0.99999
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp32"]["full_accel"]
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp32"]["finite"]
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp32"]["cos"] > 0.9999
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp16"]["full_accel"]
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp16"]["finite"]
    assert vis["litert_metal_gpu"]["metal_w_fp16_a_fp16"]["cos"] > 0.995
    for cname, crow in vis["multi_image_fp16_sweep"].items():
        assert crow["finite"], f"Non-finite FP16 output on {cname}"
        assert crow["cos"] > 0.99, f"Low FP16 cosine on {cname}: {crow['cos']}"
    assert dec["cos"] > 0.999999 and dec["top1_match"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
