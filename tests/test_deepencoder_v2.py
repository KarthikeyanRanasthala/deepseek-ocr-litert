"""Unit and numerical parity tests for DeepSeek-OCR-2 (`DeepEncoderV2`, adapter, presets, and real weights)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import litert_torch  # noqa: F401  (must import before transformers.models.*)
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from ai_edge_litert import compiled_model as cm

from deepseek_ocr_litert.config import (
    DeepEncoderV2Config,
    MODEL_PROFILES,
    detect_checkpoint_profile,
)
from deepseek_ocr_litert.vision_encoder_v2 import (
    DeepEncoderV2VisionAdapter,
    DeepEncoderV2VisionEncoder,
    Qwen2Decoder2EncoderExport,
    Qwen2VisualAttention,
    Qwen2VisualRMSNorm,
    build_causal_flow_mask,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from benchmark_deepseek_ocr2 import benchmark_model, compute_ocr_metrics, normalize_ocr_text  # noqa: E402
from build_deepseek_ocr2 import (  # noqa: E402
    DEFAULT_SOURCE_DATE_EPOCH,
    EXPORTER_CACHE_VER,
    resolve_ocr2_preset_options,
)


def test_causal_flow_mask_quadrants():
    n = 8
    mask = build_causal_flow_mask(n, neg_inf=-1e4)
    assert tuple(mask.shape) == (1, 2 * n, 2 * n)
    m = mask[0]
    # Top-left: bidirectional image <-> image (all 0.0)
    assert torch.all(m[:n, :n] == 0.0)
    # Top-right: image cannot attend to query tokens
    assert torch.all(m[:n, n:] == -1e4)
    # Bottom-left: query tokens attend to all image tokens
    assert torch.all(m[n:, :n] == 0.0)
    # Bottom-right: strictly lower-triangular causal among queries
    for i in range(n):
        for j in range(n):
            expected = 0.0 if j <= i else -1e4
            assert float(m[n + i, n + j]) == expected


def test_qwen2_visual_attention_gqa_parity():
    torch.manual_seed(7)
    n_query = 12
    seq_len = 2 * n_query
    attn = Qwen2VisualAttention(dim=896, num_heads=14, num_kv_heads=2).eval()
    x = torch.randn(seq_len, 896)
    head_dim = 64
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    cos_h, sin_h = freqs.cos().unsqueeze(0), freqs.sin().unsqueeze(0)
    mask = build_causal_flow_mask(n_query, neg_inf=-1e9)

    with torch.no_grad():
        y_export = attn(x, cos_h, sin_h, mask)

        # Independent reference mirroring transformers Qwen2Attention
        q = attn.q_proj(x).reshape(1, seq_len, 14, 64).transpose(1, 2)
        k = attn.k_proj(x).reshape(1, seq_len, 2, 64).transpose(1, 2)
        v = attn.v_proj(x).reshape(1, seq_len, 2, 64).transpose(1, 2)
        cos_full = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :]
        sin_full = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :]

        def _rot_half(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([-t[..., 32:], t[..., :32]], dim=-1)

        q_r = q * cos_full + _rot_half(q) * sin_full
        k_r = k * cos_full + _rot_half(k) * sin_full
        y_ref = F.scaled_dot_product_attention(
            q_r,
            k_r.repeat_interleave(7, dim=1),
            v.repeat_interleave(7, dim=1),
            attn_mask=mask.unsqueeze(0),
        )
        y_ref = attn.o_proj(y_ref.transpose(1, 2).reshape(seq_len, 896))

    assert float((y_export - y_ref).abs().max()) < 1e-5
    assert float(F.cosine_similarity(y_export.flatten(), y_ref.flatten(), dim=0)) > 0.999999


def test_qwen2_and_adapter_v2_gpu_delegation(tmp_path: Path):
    torch.manual_seed(0)
    tiny_cfg = DeepEncoderV2Config(image_size=1024, qwen2_num_layers=2)
    q2 = Qwen2Decoder2EncoderExport(tiny_cfg).eval()
    sam_flat = torch.randn(1, 256, 896)
    with torch.no_grad():
        ref = q2(sam_flat).numpy()

    p_q2 = tmp_path / "tiny_q2.tflite"
    litert_torch.convert(q2, (sam_flat,)).export(str(p_q2))

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(enforce_f32=True, constant_tensor_sharing=True),
    )
    c = cm.CompiledModel.from_file(str(p_q2), options=opts)
    try:
        assert c.is_fully_accelerated()
        ib, ob = c.create_input_buffers(0), c.create_output_buffers(0)
        ib[0].write(sam_flat.numpy())
        c.run_by_index(0, ib, ob)
        got = ob[0].read(ref.size, np.float32).reshape(ref.shape)
        assert float(np.abs(ref - got).max()) < 1e-4
    finally:
        c.close()

    adp = DeepEncoderV2VisionAdapter(num_queries=256, hidden_size=1280).eval()
    adp.view_seperator_tok.copy_(torch.randn(1, 1, 1280))
    v_in = torch.randn(1, 256, 1280)
    with torch.no_grad():
        adp_ref = adp(v_in).numpy()
    p_adp = tmp_path / "adp_v2.tflite"
    litert_torch.convert(adp, (v_in,)).export(str(p_adp))
    ca = cm.CompiledModel.from_file(str(p_adp), options=opts)
    try:
        assert ca.is_fully_accelerated()
        ib, ob = ca.create_input_buffers(0), ca.create_output_buffers(0)
        ib[0].write(v_in.numpy())
        ca.run_by_index(0, ib, ob)
        got_adp = ob[0].read(adp_ref.size, np.float32).reshape(adp_ref.shape)
        assert tuple(got_adp.shape) == (1, 257, 1280)
        assert float(np.abs(adp_ref - got_adp).max()) < 1e-5
    finally:
        ca.close()


def test_detect_checkpoint_profile(tmp_path: Path):
    for arch, vis, expected in [
        (["DeepseekOCR2ForCausalLM"], "deepencoderv2", "deepseek_ocr_2"),
        (["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"], "deeplip_b_l", "unlimited_svg"),
        (["DeepseekOCRForCausalLM"], "deeplip_b_l", "deepseek_ocr_v1"),
    ]:
        d = tmp_path / expected
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"architectures": arch, "vision_config": {"model_name": vis}})
        )
        assert detect_checkpoint_profile(d).name == expected
    assert MODEL_PROFILES["deepseek_ocr_2"].vision_tokens == 257


def test_ocr2_preset_resolver_and_128mib_guards():
    d = resolve_ocr2_preset_options(preset="desktop")
    assert (d["moe_quant"], d["max_seq_len"], d["prefill_len"], d["vocab_quant"], d["weights_layout"]) == (
        "int4_b32",
        8192,
        256,
        "int8_ch",
        "external",
    )
    b = resolve_ocr2_preset_options(preset="browser")
    assert (b["weights_layout"], b["vocab_quant"], b["enforce_max_buffer_128mib"]) == (
        "all_inline",
        "int4_b32",
        True,
    )
    m = resolve_ocr2_preset_options(preset="mobile")
    assert (m["max_seq_len"], m["vocab_quant"], m["enforce_max_buffer_128mib"]) == (
        4096,
        "int4_b32",
        True,
    )
    with pytest.raises(ValueError, match="128 MiB"):
        resolve_ocr2_preset_options(preset="mobile", vocab_quant="int8_ch")
    with pytest.raises(ValueError, match="2 GiB"):
        resolve_ocr2_preset_options(preset="browser", moe_quant="int8_ch")
    with pytest.raises(ValueError, match="prefill-len"):
        resolve_ocr2_preset_options(preset="desktop", prefill_len=0)
    with pytest.raises(ValueError, match="vision-chunk-h"):
        resolve_ocr2_preset_options(preset="desktop", vision_chunk_h=0)
    with pytest.raises(ValueError, match="vision-chunk-h"):
        resolve_ocr2_preset_options(preset="desktop", vision_chunk_h=-4)
    with pytest.raises(ValueError, match="vision-pv-tiles"):
        resolve_ocr2_preset_options(preset="desktop", vision_pv_tiles=-1)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        resolve_ocr2_preset_options(preset="desktop", max_seq_len=16384)
    ext = resolve_ocr2_preset_options(
        preset="desktop", max_seq_len=16384, allow_context_extrapolation=True
    )
    assert ext["max_seq_len"] == 16384


def test_qwen2_encoder_checkpoint_free_reference_parity():
    """Checkpoint-free oracle test catching RoPE theta, query slice, causal mask, and RMSNorm regressions."""
    torch.manual_seed(42)
    cfg = DeepEncoderV2Config(
        image_size=768,
        qwen2_num_layers=2,
        qwen2_hidden_size=128,
        qwen2_num_attention_heads=4,
        qwen2_num_key_value_heads=2,
        qwen2_intermediate_size=256,
        qwen2_rope_theta=1_000_000.0,
        qwen2_rms_norm_eps=1e-6,
    )
    enc = Qwen2Decoder2EncoderExport(cfg).eval()
    enc.query_tokens.copy_(torch.randn_like(enc.query_tokens))
    sam_flat = torch.randn(1, cfg.num_queries, cfg.qwen2_hidden_size)

    with torch.no_grad():
        got = enc(sam_flat)

        # Independent reference matching Qwen2Decoder2Encoder math
        n = cfg.num_queries
        s = 2 * n
        h_dim = cfg.qwen2_hidden_size // cfg.qwen2_num_attention_heads
        inv_freq = 1.0 / (cfg.qwen2_rope_theta ** (torch.arange(0, h_dim, 2, dtype=torch.float32) / h_dim))
        freqs = torch.outer(torch.arange(s, dtype=torch.float32), inv_freq)
        cos_f = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :]
        sin_f = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :]
        mask_4d = torch.full((1, 1, s, s), -1e9)
        mask_4d[:, :, :n, :n] = 0.0
        mask_4d[:, :, n:, :n] = 0.0
        mask_4d[:, :, n:, n:] = torch.where(
            torch.tril(torch.ones((n, n), dtype=torch.bool)), 0.0, -1e9
        )

        def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + cfg.qwen2_rms_norm_eps) * w

        def _rot(t: torch.Tensor) -> torch.Tensor:
            half = t.shape[-1] // 2
            return torch.cat([-t[..., half:], t[..., :half]], dim=-1)

        h = torch.cat([sam_flat[0], enc.query_tokens], dim=0)
        for layer in enc.layers:
            hn = _rms(h, layer.input_layernorm.weight)
            q = layer.self_attn.q_proj(hn).reshape(1, s, 4, h_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(hn).reshape(1, s, 2, h_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(hn).reshape(1, s, 2, h_dim).transpose(1, 2)
            q = q * cos_f + _rot(q) * sin_f
            k = k * cos_f + _rot(k) * sin_f
            a = F.scaled_dot_product_attention(
                q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask_4d
            )
            h = h + layer.self_attn.o_proj(a.transpose(1, 2).reshape(s, cfg.qwen2_hidden_size))
            hn2 = _rms(h, layer.post_attention_layernorm.weight)
            h = h + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn2)) * layer.mlp.up_proj(hn2))
        ref = _rms(h, enc.norm.weight)[n:, :].unsqueeze(0)

    assert tuple(got.shape) == (1, 144, 128)
    assert float((got - ref).abs().max()) < 1e-5
    assert float(F.cosine_similarity(got.flatten(), ref.flatten(), dim=0)) > 0.999999


def test_qwen2_rmsnorm_metal_fp16_extremes_and_overflow_regression(tmp_path: Path):
    """Regression test: Metal FP16 adaptive RMSNorm stays finite & accurate from 0.0 through 10,000.0,
    while unscaled standard RMSNorm overflows on large activations (~649.25).
    """
    norm_safe = Qwen2VisualRMSNorm(dim=896, eps=1e-6, adaptive_fp16=True).eval()
    norm_raw = Qwen2VisualRMSNorm(dim=896, eps=1e-6, adaptive_fp16=False, var_scale=1.0).eval()
    sample = torch.ones(64, 896, dtype=torch.float32)

    p_safe = tmp_path / "rmsnorm_adaptive.tflite"
    p_raw = tmp_path / "rmsnorm_unscaled.tflite"
    litert_torch.convert(norm_safe, (sample,)).export(str(p_safe))
    litert_torch.convert(norm_raw, (sample,)).export(str(p_raw))

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(enforce_f32=False, constant_tensor_sharing=True),
    )
    cs = cm.CompiledModel.from_file(str(p_safe), options=opts)
    try:
        assert cs.is_fully_accelerated()
        ib, ob = cs.create_input_buffers(0), cs.create_output_buffers(0)
        cases = [
            torch.zeros(64, 896),
            torch.full((64, 896), 1e-6),
            torch.full((64, 896), 1e-4),
            torch.full((64, 896), 1e-3),
            torch.full((64, 896), 1e-2),
            torch.full((64, 896), 649.25),
            torch.full((64, 896), -649.25),
            torch.full((64, 896), 10000.0),
            torch.cat([torch.full((64, 1), 649.25), torch.zeros(64, 895)], dim=-1),
            torch.cat([torch.full((64, 1), -649.25), torch.zeros(64, 895)], dim=-1),
            torch.cat([torch.full((64, 1), 1e-4), torch.zeros(64, 895)], dim=-1),
        ]
        for x in cases:
            with torch.no_grad():
                ref = (x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)).numpy()
            ib[0].write(x.numpy())
            cs.run_by_index(0, ib, ob)
            got = ob[0].read(x.numel(), np.float32).reshape(x.shape)
            assert np.isfinite(got).all(), f"Non-finite adaptive RMSNorm output for max={float(x.max())}"
            assert float(np.abs(got - ref).max()) < 1e-2
    finally:
        cs.close()

    # Confirm unscaled RMSNorm fails/degrades at 649.25 in FP16 (649.25^2 > 65504 -> Inf -> 0/NaN)
    cr = cm.CompiledModel.from_file(str(p_raw), options=opts)
    try:
        ib, ob = cr.create_input_buffers(0), cr.create_output_buffers(0)
        x_big = torch.full((64, 896), 649.25, dtype=torch.float32)
        ib[0].write(x_big.numpy())
        cr.run_by_index(0, ib, ob)
        got_raw = ob[0].read(x_big.numel(), np.float32).reshape(x_big.shape)
        assert (not np.isfinite(got_raw).all()) or float(np.abs(got_raw - 1.0).max()) > 0.5
    finally:
        cr.close()


def test_symmetric_ocr_normalizer_identity_and_literal_preservation():
    samples = [
        "INVOICE #INV-2026-0842\nSubtotal: $6,420.00\nGrand Total: $7,575.60",
        "def apply_neox_rope(x, cos_h, sin_h):\n    return torch.cat([x1 * cos_h - x2 * sin_h], dim=-1)",
        "Verification tolerance: max_abs_err < 1.0e-5, cosine_similarity >= 0.999999.",
    ]
    for s in samples:
        m = compute_ocr_metrics(s, s)
        assert m["cer"] == 0.0 and m["wer"] == 0.0 and m["char_similarity"] == 1.0

    # Grounding + HTML table stripping preserves literal #INV-2026-0842 and cell values
    grounded = (
        "<|ref|>sub_title<|/ref|><|det|>[[49, 48, 478, 79]]<|/det|>\n"
        "## INVOICE #INV-2026-0842\n"
        "<table><tr><td>Item</td><td>Qty</td></tr><tr><td>M4 Pro</td><td>2</td></tr></table>"
    )
    assert normalize_ocr_text(grounded) == "INVOICE #INV-2026-0842 Item Qty M4 Pro 2"
    assert normalize_ocr_text("def apply_neox_rope(x): return x1 * cos_h") == "def apply_neox_rope(x): return x1 * cos_h"
    manifest_p = REPO_ROOT / "artifacts" / "ocr2_eval_fixtures" / "manifest.json"
    if manifest_p.is_file():
        for item in json.loads(manifest_p.read_text(encoding="utf-8")):
            gt = item["ground_truth_text"]
            m = compute_ocr_metrics(gt, gt)
            assert m["cer"] == 0.0 and m["wer"] == 0.0, f"Identity failed on {item['id']}: {m}"


def test_ocr2_invariants_defaults_and_prompt_stripping():
    """Catches accidental regressions in prompt stripping, RoPE theta, RMSNorm defaults, and cache versioning."""
    import inspect

    assert not MODEL_PROFILES["deepseek_ocr_2"].default_prompt.endswith(" ")
    assert not MODEL_PROFILES["deepseek_ocr_v1"].default_prompt.endswith(" ")
    sig = inspect.signature(benchmark_model)
    assert not str(sig.parameters["prompt_suffix"].default).endswith(" ")
    assert DeepEncoderV2Config().qwen2_rope_theta == 1_000_000.0
    assert EXPORTER_CACHE_VER == "ocr2_v2"
    assert isinstance(DEFAULT_SOURCE_DATE_EPOCH, int) and DEFAULT_SOURCE_DATE_EPOCH > 0
    tiny_enc = DeepEncoderV2VisionEncoder(DeepEncoderV2Config(image_size=1024, sam_num_layers=1, qwen2_num_layers=1))
    assert tiny_enc.qwen2.norm.adaptive_fp16 is True
    assert tiny_enc.qwen2.norm.var_scale is None


OCR2_CKPT = REPO_ROOT / "artifacts" / "deepseek-ocr-2"


@pytest.mark.skipif(
    not (OCR2_CKPT / "model-00001-of-000001.safetensors").is_file(),
    reason="Requires local deepseek-ai/DeepSeek-OCR-2 safetensors checkpoint.",
)
def test_real_deepseek_ocr2_vision_fp32_parity():
    """Verifies real-weight DeepEncoderV2VisionEncoder + Adapter FP32 parity against upstream deepencoderv2.py."""
    import importlib.util
    from safetensors import safe_open
    from transformers.models.qwen2 import modeling_qwen2
    from deepseek_ocr_litert.vision_encoder_v2 import DeepEncoderV2VisionEncoder

    st_path = OCR2_CKPT / "model-00001-of-000001.safetensors"
    spec = importlib.util.spec_from_file_location("up_de2_test", str(OCR2_CKPT / "deepencoderv2.py"))
    assert spec is not None and spec.loader is not None
    up_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up_mod)

    torch.manual_seed(0)
    img_nhwc = torch.rand(1, 1024, 1024, 3, dtype=torch.float32)
    img_nchw_norm = (img_nhwc.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous()

    up_sam = up_mod.build_sam_vit_b().eval()
    up_q2 = up_mod.build_qwen2_decoder_as_encoder().eval()
    up_proj = torch.nn.Linear(896, 1280, bias=True).eval()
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
    up_q2.load_state_dict(q2_sd, strict=True)

    with torch.no_grad():
        up_sam_out = up_sam(img_nchw_norm)
        up_sam_flat = up_sam_out.flatten(2).transpose(1, 2)
        inner = up_q2.model.model
        x_comb = torch.cat([up_sam_flat, up_q2.query_1024.weight.unsqueeze(0)], dim=1)
        ttids = torch.cat([torch.zeros(1, 256, dtype=torch.long), torch.ones(1, 256, dtype=torch.long)], dim=1)
        mask_4d = inner._create_custom_4d_mask(512, torch.float32, x_comb.device, 1, ttids)
        up_q2_out = modeling_qwen2.Qwen2Model.forward(inner, inputs_embeds=x_comb, attention_mask=mask_4d)[0][:, 256:, :]
        up_proj_out = up_proj(up_q2_out)
        up_adapted = torch.cat([up_proj_out[0], up_vs[None, :]], dim=0).unsqueeze(0)
    del up_sam, up_q2, up_proj, sam_sd, q2_sd

    ours = DeepEncoderV2VisionEncoder(DeepEncoderV2Config(image_size=1024), global_chunk_h=8, pv_tiles=16).eval()
    ours.load_from_safetensors(st_path)
    adp = DeepEncoderV2VisionAdapter(num_queries=256, hidden_size=1280).eval()
    adp.load_from_safetensors(st_path)
    with torch.no_grad():
        our_proj = ours(img_nhwc)
        our_adapted = adp(our_proj)

    cos = float(F.cosine_similarity(up_adapted.flatten(), our_adapted.flatten(), dim=0))
    max_err = float((up_adapted - our_adapted).abs().max())
    assert cos > 0.999999, f"Expected cos > 0.999999, got {cos}"
    assert max_err < 5e-4, f"Expected max_err < 5e-4, got {max_err}"


@pytest.mark.skipif(
    not (OCR2_CKPT / "model-00001-of-000001.safetensors").is_file(),
    reason="Requires local deepseek-ai/DeepSeek-OCR-2 safetensors checkpoint.",
)
def test_real_deepseek_ocr2_vision_768px_fp32_parity():
    """Verifies real-weight 768px DeepEncoderV2 (`query_768`, 145 tokens) FP32 parity against upstream."""
    import importlib.util
    from safetensors import safe_open
    from transformers.models.qwen2 import modeling_qwen2
    from deepseek_ocr_litert.vision_encoder_v2 import DeepEncoderV2VisionEncoder

    st_path = OCR2_CKPT / "model-00001-of-000001.safetensors"
    spec = importlib.util.spec_from_file_location("up_de2_test_768", str(OCR2_CKPT / "deepencoderv2.py"))
    assert spec is not None and spec.loader is not None
    up_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up_mod)

    torch.manual_seed(1)
    img_nhwc = torch.rand(1, 768, 768, 3, dtype=torch.float32)
    img_nchw_norm = (img_nhwc.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous()

    up_sam = up_mod.build_sam_vit_b().eval()
    up_q2 = up_mod.build_qwen2_decoder_as_encoder().eval()
    up_proj = torch.nn.Linear(896, 1280, bias=True).eval()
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
    up_q2.load_state_dict(q2_sd, strict=True)

    with torch.no_grad():
        up_sam_out = up_sam(img_nchw_norm)
        up_sam_flat = up_sam_out.flatten(2).transpose(1, 2)
        inner = up_q2.model.model
        x_comb = torch.cat([up_sam_flat, up_q2.query_768.weight.unsqueeze(0)], dim=1)
        ttids = torch.cat([torch.zeros(1, 144, dtype=torch.long), torch.ones(1, 144, dtype=torch.long)], dim=1)
        mask_4d = inner._create_custom_4d_mask(288, torch.float32, x_comb.device, 1, ttids)
        up_q2_out = modeling_qwen2.Qwen2Model.forward(inner, inputs_embeds=x_comb, attention_mask=mask_4d)[0][:, 144:, :]
        up_proj_out = up_proj(up_q2_out)
        up_adapted = torch.cat([up_proj_out[0], up_vs[None, :]], dim=0).unsqueeze(0)
    del up_sam, up_q2, up_proj, sam_sd, q2_sd

    ours = DeepEncoderV2VisionEncoder(DeepEncoderV2Config(image_size=768), global_chunk_h=6, pv_tiles=9).eval()
    ours.load_from_safetensors(st_path)
    adp = DeepEncoderV2VisionAdapter(num_queries=144, hidden_size=1280).eval()
    adp.load_from_safetensors(st_path)
    with torch.no_grad():
        our_adapted = adp(ours(img_nhwc))

    assert tuple(our_adapted.shape) == (1, 145, 1280)
    cos = float(F.cosine_similarity(up_adapted.flatten(), our_adapted.flatten(), dim=0))
    max_err = float((up_adapted - our_adapted).abs().max())
    assert cos > 0.999999, f"Expected 768px cos > 0.999999, got {cos}"
    assert max_err < 5e-4, f"Expected 768px max_err < 5e-4, got {max_err}"

