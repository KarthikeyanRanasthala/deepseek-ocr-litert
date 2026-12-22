"""Automated unit & numerical parity tests for Milestone 4 standalone DeepEncoder export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from litert_lm_builder.runtime.proto import llm_metadata_pb2, sampler_params_pb2

from deepseek_ocr_litert.litert_runner import export_module_to_tflite, inspect_tflite_graph, run_compiled_model
from deepseek_ocr_litert.parity import compute_parity_metrics
from deepseek_ocr_litert.vision_encoder import (
    DeepEncoderVisionAdapter,
    DeepEncoderVisionEncoder,
    SAMGlobalBlock,
    SAMLocalBlock,
    UnlimitedSVGEmbedder,
    compute_sam_rel_pos_1d,
    compute_sam_rel_pos_table,
    interpolate_clip_abs_pos,
    interpolate_sam_abs_pos,
    quick_gelu,
)
from deepseek_ocr_litert.vision_export import (
    compress_large_fp32_constants_to_fp16_dequant,
    schedule_ops_dfs_low_memory,
    write_unlimited_svg_llm_metadata,
)

CHECKPOINT_ST = Path("artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors")
CAPTURED_REF = Path("artifacts/captured_real_activations.pt")
CACHED_VIS_FP16 = Path("artifacts/m4_vision_cache/vis_fp16_ch4_t64_sdpa1_dfs1.tflite")


def test_positional_interpolation_shapes_and_invariants():
    sam_pos = torch.randn(1, 64, 64, 768)
    sam_128 = interpolate_sam_abs_pos(sam_pos, tgt_grid=128)
    assert sam_128.shape == (1, 128, 128, 768)
    assert torch.isfinite(sam_128).all()

    clip_pos = torch.randn(257, 1024)
    clip_32 = interpolate_clip_abs_pos(clip_pos, tgt_grid=32)
    assert clip_32.shape == (1, 1025, 1024)
    # CLS token at index 0 must be preserved verbatim
    assert torch.equal(clip_32[0, 0], clip_pos[0])

    rp_win = torch.randn(27, 64)
    tbl_win = compute_sam_rel_pos_table(rp_win, 14)
    assert tbl_win.shape == (14, 14, 64)
    rp_glob = torch.randn(127, 64)
    rp_1d = compute_sam_rel_pos_1d(rp_glob, 128)
    tbl_glob = compute_sam_rel_pos_table(rp_glob, 128)
    assert rp_1d.shape == (255, 64)
    assert tbl_glob.shape == (128, 128, 64)
    # Compact 1D gather must match 2D table bit-for-bit
    q_c = torch.arange(128)[:, None]
    k_c = torch.arange(128)[None, :]
    assert torch.equal(rp_1d[(q_c - k_c) + 127], tbl_glob)


def test_gpu_native_vision_adapter_no_broadcast_to_and_exact_parity():
    adp = DeepEncoderVisionAdapter(grid_size=32, hidden_size=1280).eval()
    rng = torch.Generator().manual_seed(7)
    nl = torch.randn(1280, generator=rng)
    vs = torch.randn(1280, generator=rng)
    adp.image_newline_col.copy_(nl.reshape(1, 1, 1, 1280).repeat(1, 32, 1, 1))
    adp.view_seperator_tok.copy_(vs.reshape(1, 1, 1280))

    x = torch.randn(1, 1024, 1280, generator=rng)
    with torch.no_grad():
        ref = adp(x).numpy()

    # Verify exact 2D layout: row r ends at index r*33 + 32 with image_newline, last token is view_seperator
    for r in range(32):
        np.testing.assert_allclose(ref[0, r * 33 + 32], nl.numpy(), atol=0.0)
    np.testing.assert_allclose(ref[0, 1056], vs.numpy(), atol=0.0)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "adapter.tflite"
        export_module_to_tflite(adp, (x,), p)
        ginfo = inspect_tflite_graph(p)
        assert "BROADCAST_TO" not in ginfo["operator_counts"], "Adapter must not emit unsupported BROADCAST_TO"
        res = run_compiled_model(p, [x.numpy()], backend="gpu", enforce_f32=True, warmup=1, iters=2)
        assert res.is_fully_accelerated
        pm = compute_parity_metrics(ref, res.outputs[0])
        assert pm.max_abs_err < 1e-6
        assert pm.cosine_sim > 0.9999999


def test_fp16_dequant_constant_compression_and_dfs_schedule():
    class TinyAdd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("big_pos", torch.randn(1, 64, 64, 128))
        def forward(self, x):
            return x + self.big_pos

    m = TinyAdd().eval()
    x = torch.randn(1, 64, 64, 128)
    with torch.no_grad():
        ref = m(x).numpy()

    with tempfile.TemporaryDirectory() as td:
        p32 = Path(td) / "m32.tflite"
        p16 = Path(td) / "m16.tflite"
        export_module_to_tflite(m, (x,), p32)
        cinfo = compress_large_fp32_constants_to_fp16_dequant(p32, p16, min_bytes=500_000)
        assert cinfo["converted_count"] == 1
        assert p16.stat().st_size < p32.stat().st_size * 0.6
        ginfo = inspect_tflite_graph(p16)
        assert "CAST" not in ginfo["operator_counts"]
        assert ginfo["operator_counts"].get("DEQUANTIZE", 0) == 1
        res = run_compiled_model(p16, [x.numpy()], backend="gpu", enforce_f32=True, warmup=0, iters=1)
        assert res.is_fully_accelerated
        pm = compute_parity_metrics(ref, res.outputs[0])
        assert pm.cosine_sim > 0.999999

    # Multi-branch interleaved graph guarantees DFS scheduler actually reorders ops (moved_ops > 0)
    # while preserving exact numerical output.
    class MultiBranchInterleaved(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(13)
            self.register_buffer("c0", torch.randn((1, 16, 16), generator=g))
            self.register_buffer("c1", torch.randn((1, 16, 16), generator=g))
            self.register_buffer("c2", torch.randn((1, 16, 16), generator=g))

        def forward(self, inp):
            a0 = inp + self.c0
            b0 = inp * self.c1
            d0 = inp - self.c2
            a1 = torch.relu(a0)
            b1 = torch.relu(b0)
            d1 = torch.relu(d0)
            a2 = a1 * 2.0
            b2 = b1 + 3.0
            d2 = d1 * 4.0
            return a2 + b2 + d2

    mb = MultiBranchInterleaved().eval()
    xm = torch.randn(1, 16, 16)
    with torch.no_grad():
        ref_mb = mb(xm).numpy()

    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "mb.tflite"
        p_dfs = Path(td) / "mb_dfs.tflite"
        export_module_to_tflite(mb, (xm,), p_in)
        sinfo = schedule_ops_dfs_low_memory(p_in, p_dfs)
        assert sinfo["moved_ops"] > 0, f"Expected DFS scheduler to reorder multi-branch ops, got {sinfo}"
        res_mb = run_compiled_model(p_dfs, [xm.numpy()], backend="gpu", enforce_f32=True, warmup=0, iters=1)
        assert res_mb.is_fully_accelerated
        pm_mb = compute_parity_metrics(ref_mb, res_mb.outputs[0])
        assert pm_mb.max_abs_err < 1e-5
        assert pm_mb.cosine_sim > 0.9999999


def test_fp16_dequant_restricts_consumers_and_rejects_overflow(tmp_path: Path):
    """Non-elementwise consumers (CONV_2D, EMBEDDING_LOOKUP) are skipped, and FP16 overflow raises ValueError."""
    # 1. EMBEDDING_LOOKUP constant MUST NOT be converted
    class TinyEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.randn(512, 128))
        def forward(self, idx):
            return torch.nn.functional.embedding(idx, self.table)

    em = TinyEmbed().eval()
    e_in = torch.tensor([[0, 1]], dtype=torch.int32)
    p_em = tmp_path / "embed.tflite"
    p_em_out = tmp_path / "embed_c.tflite"
    export_module_to_tflite(em, (e_in,), p_em)
    c_em = compress_large_fp32_constants_to_fp16_dequant(p_em, p_em_out, min_bytes=100_000)
    assert c_em["converted_count"] == 0, f"EMBEDDING_LOOKUP constant should never be converted: {c_em}"

    # 2. CONV_2D filter constant MUST NOT be converted
    class TinyConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        def forward(self, x):
            return self.conv(x)

    cm_mod = TinyConv().eval()
    c_in = torch.randn(1, 32, 8, 8)
    p_cv = tmp_path / "conv.tflite"
    p_cv_out = tmp_path / "conv_c.tflite"
    export_module_to_tflite(cm_mod, (c_in,), p_cv)
    c_cv = compress_large_fp32_constants_to_fp16_dequant(p_cv, p_cv_out, min_bytes=16_000)
    assert c_cv["converted_count"] == 0, f"CONV_2D constant should never be converted: {c_cv}"

    # 3. Elementwise ADD constant overflowing FP16 (>65504) MUST raise ValueError
    class OverflowAdd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            buf = torch.randn(1, 32, 32, 64)
            buf[0, 0, 0, 0] = 1e5
            self.register_buffer("big_pos", buf)
        def forward(self, x):
            return x + self.big_pos

    om = OverflowAdd().eval()
    o_in = torch.randn(1, 32, 32, 64)
    p_ov = tmp_path / "overflow.tflite"
    export_module_to_tflite(om, (o_in,), p_ov)
    with pytest.raises(ValueError, match="non-finite"):
        compress_large_fp32_constants_to_fp16_dequant(p_ov, tmp_path / "overflow_c.tflite", min_bytes=100_000)


def test_synthetic_deepencoder_embedder_fp32_parity_and_sam_modes():
    """Fast (<2s) zero-artifact unit test of DeepEncoderVisionEncoder, UnlimitedSVGEmbedder,
    and exact mathematical equivalence of all 3 SAM attention modes (bmm, sdpa_mask, sdpa_aug).
    """
    torch.manual_seed(2026)

    # 1. All 3 SAM attention modes must agree on BOTH padded SAMLocalBlock and SAMGlobalBlock
    h_loc = torch.randn(1, 6, 6, 64)  # grid=6 with window=4 exercises non-zero padding (pad=2)
    rp_loc_h = torch.randn(7, 32) * 0.1
    rp_loc_w = torch.randn(7, 32) * 0.1
    loc_bmm = SAMLocalBlock(dim=64, num_heads=2, window_size=4, grid_size=6, attn_mode="bmm").eval()
    loc_bmm.set_rel_pos(rp_loc_h, rp_loc_w)
    loc_sd = {k: v for k, v in loc_bmm.state_dict().items() if k in ("norm1.weight", "norm1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias", "norm2.weight", "norm2.bias", "mlp.lin1.weight", "mlp.lin1.bias", "mlp.lin2.weight", "mlp.lin2.bias")}
    with torch.no_grad():
        ref_loc = loc_bmm(h_loc).numpy()
    for mode in ("sdpa_mask", "sdpa_aug"):
        alt = SAMLocalBlock(dim=64, num_heads=2, window_size=4, grid_size=6, attn_mode=mode).eval()
        alt.load_state_dict(loc_sd, strict=False)
        alt.set_rel_pos(rp_loc_h, rp_loc_w)
        with torch.no_grad():
            pm = compute_parity_metrics(ref_loc, alt(h_loc).numpy())
        assert pm.max_abs_err < 1e-5, f"SAMLocalBlock mode={mode} diverged from bmm: {pm}"

    h_glob = torch.randn(1, 4, 4, 64)
    rp_glob_h = torch.randn(7, 32) * 0.1
    rp_glob_w = torch.randn(7, 32) * 0.1
    glob_bmm = SAMGlobalBlock(dim=64, num_heads=2, grid_size=4, chunk_h=2, attn_mode="bmm", pv_tiles=4).eval()
    glob_bmm.set_rel_pos(rp_glob_h, rp_glob_w)
    glob_sd = {k: v for k, v in glob_bmm.state_dict().items() if k in ("norm1.weight", "norm1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias", "norm2.weight", "norm2.bias", "mlp.lin1.weight", "mlp.lin1.bias", "mlp.lin2.weight", "mlp.lin2.bias")}
    with torch.no_grad():
        ref_glob = glob_bmm(h_glob).numpy()
    for mode in ("sdpa_mask", "sdpa_aug"):
        alt = SAMGlobalBlock(dim=64, num_heads=2, grid_size=4, chunk_h=2, attn_mode=mode, pv_tiles=4).eval()
        alt.load_state_dict(glob_sd, strict=False)
        alt.set_rel_pos(rp_glob_h, rp_glob_w)
        with torch.no_grad():
            pm = compute_parity_metrics(ref_glob, alt(h_glob).numpy())
        assert pm.max_abs_err < 1e-5, f"SAMGlobalBlock mode={mode} diverged from bmm: {pm}"

    # 2. Full DeepEncoderVisionEncoder(image_size=64) vs independent pure-PyTorch reference
    enc = DeepEncoderVisionEncoder(image_size=64, global_chunk_h=2, pv_tiles=4, use_clip_sdpa=True).eval()
    with torch.no_grad():
        for p in enc.parameters():
            p.normal_(0.0, 0.02)
        enc.sam_patch.pos_embed.normal_(0.0, 0.02)
        enc.clip.class_embedding.normal_(0.0, 0.02)
        enc.clip.pos_embed.normal_(0.0, 0.02)
        for i, blk in enumerate(enc.sam_blocks):
            if i in enc.GLOBAL_ATTN_INDEXES:
                blk.set_rel_pos(torch.randn(7, 64) * 0.02, torch.randn(7, 64) * 0.02)
            else:
                blk.set_rel_pos(torch.randn(27, 64) * 0.02, torch.randn(27, 64) * 0.02)

    img = torch.rand(1, 64, 64, 3)

    # Independent pure-PyTorch reference forward using raw F.* ops (not calling enc.forward)
    with torch.no_grad():
        out_enc = enc(img).numpy()
        # Independent check of SAM patch -> SAM blocks -> SAM neck -> CLIP (no SDPA) -> concat -> projector
        x_in = (img * 2.0 - 1.0).permute(0, 3, 1, 2)
        h = torch.nn.functional.conv2d(x_in, enc.sam_patch.proj.weight, enc.sam_patch.proj.bias, stride=16)
        h = h.permute(0, 2, 3, 1) + enc.sam_patch.pos_embed
        for blk in enc.sam_blocks:
            h = blk(h)
        # Independent SAM neck (NCHW convs + channel LN)
        hn = torch.nn.functional.conv2d(h.permute(0, 3, 1, 2), enc.sam_neck.neck_0.weight).permute(0, 2, 3, 1)
        hn = torch.nn.functional.layer_norm(hn, (256,), enc.sam_neck.neck_1.norm.weight, enc.sam_neck.neck_1.norm.bias, 1e-6)
        hn = torch.nn.functional.conv2d(hn.permute(0, 3, 1, 2), enc.sam_neck.neck_2.weight, padding=1).permute(0, 2, 3, 1)
        hn = torch.nn.functional.layer_norm(hn, (256,), enc.sam_neck.neck_3.norm.weight, enc.sam_neck.neck_3.norm.bias, 1e-6)
        hn = torch.nn.functional.conv2d(hn.permute(0, 3, 1, 2), enc.sam_neck.net_2.weight, stride=2, padding=1)
        hn = torch.nn.functional.conv2d(hn, enc.sam_neck.net_3.weight, stride=2, padding=1)
        sam_flat_ref = hn.permute(0, 2, 3, 1).reshape(1, -1, 1024)

        # Independent CLIP forward (explicit matmul attention + quick_gelu)
        xc = torch.cat([enc.clip.class_embedding, sam_flat_ref], dim=1) + enc.clip.pos_embed
        xc = torch.nn.functional.layer_norm(xc, (1024,), enc.clip.pre_layrnorm.weight, enc.clip.pre_layrnorm.bias, 1e-5)
        for cl in enc.clip.layers:
            ln1 = torch.nn.functional.layer_norm(xc, (1024,), cl.layer_norm1.weight, cl.layer_norm1.bias, 1e-5)
            qkv = torch.nn.functional.linear(ln1, cl.qkv_proj.weight, cl.qkv_proj.bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(1, -1, 16, 64).permute(0, 2, 1, 3)
            k = k.reshape(1, -1, 16, 64).permute(0, 2, 1, 3)
            v = v.reshape(1, -1, 16, 64).permute(0, 2, 1, 3)
            attn = torch.softmax((q @ k.transpose(-1, -2)) * (64**-0.5), dim=-1) @ v
            attn = attn.permute(0, 2, 1, 3).reshape(1, -1, 1024)
            xc = xc + torch.nn.functional.linear(attn, cl.out_proj.weight, cl.out_proj.bias)
            ln2 = torch.nn.functional.layer_norm(xc, (1024,), cl.layer_norm2.weight, cl.layer_norm2.bias, 1e-5)
            mlp_h = quick_gelu(torch.nn.functional.linear(ln2, cl.fc1.weight, cl.fc1.bias))
            xc = xc + torch.nn.functional.linear(mlp_h, cl.fc2.weight, cl.fc2.bias)
        comb_ref = torch.cat([xc[:, 1:, :], sam_flat_ref], dim=-1)
        ref_out = torch.nn.functional.linear(comb_ref, enc.projector.weight, enc.projector.bias).numpy()

    assert out_enc.shape == (1, 1, 1280)
    pm_enc = compute_parity_metrics(ref_out, out_enc)
    assert pm_enc.nan_count == 0 and pm_enc.inf_count == 0
    assert pm_enc.max_abs_err < 1e-4, f"DeepEncoder synthetic FP32 mismatch: {pm_enc}"
    assert pm_enc.cosine_sim > 0.999999

    # 3. UnlimitedSVGEmbedder exact parity against F.embedding
    emb = UnlimitedSVGEmbedder(vocab_size=32, hidden_size=1280).eval()
    with torch.no_grad():
        emb.embed_tokens.weight.normal_(0.0, 0.05)
        toks = torch.tensor([[0, 5, 17, 31]], dtype=torch.int32)
        y_emb = emb(toks).numpy()
        y_ref = torch.nn.functional.embedding(toks.long(), emb.embed_tokens.weight).numpy()
    np.testing.assert_array_equal(y_emb, y_ref)


def test_llm_metadata_proto_builder_context_profiles():
    with tempfile.TemporaryDirectory() as td:
        for ctx in (8192, 16384, 32768):
            pb = write_unlimited_svg_llm_metadata(Path(td) / f"meta_{ctx}.pb", max_num_tokens=ctx, image_size=2048)
            msg = llm_metadata_pb2.LlmMetadata()
            msg.ParseFromString(pb.read_bytes())
            assert msg.max_num_tokens == ctx
            assert list(msg.start_token.token_ids.ids) == [0]
            assert list(msg.stop_tokens[0].token_ids.ids) == [1]
            assert msg.sampler_params.type == sampler_params_pb2.SamplerParameters.GREEDY
            assert msg.llm_model_type.fast_vlm.image_tensor_height == 2048
            assert msg.llm_model_type.fast_vlm.image_tensor_width == 2048


@pytest.mark.skipif(
    not (CHECKPOINT_ST.exists() and CAPTURED_REF.exists() and CACHED_VIS_FP16.exists()),
    reason="Requires Baidu checkpoint, captured reference, and exported FP16 vision encoder.",
)
def test_exported_fp16_vision_encoder_parity_against_baidu_reference():
    from PIL import Image, ImageOps

    with Image.open("tests/fixtures/play_icon.png") as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
    img = ImageOps.pad(img, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    img01 = (np.asarray(img, dtype=np.float32) / 255.0)[None, ...].copy()

    cap = torch.load(CAPTURED_REF, map_location="cpu", weights_only=False)
    ref_baidu = cap["vision_embeddings"].numpy()

    adp = DeepEncoderVisionAdapter(grid_size=32, hidden_size=1280).eval()
    adp.load_from_safetensors(CHECKPOINT_ST)

    assert CACHED_VIS_FP16.stat().st_size <= 845_000_000, f"Vision encoder too large: {CACHED_VIS_FP16.stat().st_size}"

    # 1. FP16 weights (including FP16 DEQUANTIZE pos_embed) + FP32 compute must match Baidu FP32 ref (cos >= 0.999995)
    r32 = run_compiled_model(CACHED_VIS_FP16, [img01], backend="gpu", enforce_f32=True, warmup=0, iters=1)
    assert r32.is_fully_accelerated
    emb32 = adp(torch.from_numpy(r32.outputs[0])).numpy()
    pm32 = compute_parity_metrics(ref_baidu, emb32)
    assert pm32.nan_count == 0 and pm32.inf_count == 0
    assert pm32.cosine_sim >= 0.999995, f"FP32 compute parity degraded: cos={pm32.cosine_sim}"
    assert pm32.rel_l2_err <= 0.002, f"FP32 compute rel_l2 degraded: rel_l2={pm32.rel_l2_err}"

    # 2. FP16 weights + FP16 compute (K-tiled P@V) must avoid the untiled 0.894 collapse (cos >= 0.99)
    r16 = run_compiled_model(CACHED_VIS_FP16, [img01], backend="gpu", enforce_f32=False, warmup=0, iters=1)
    assert r16.is_fully_accelerated
    emb16 = adp(torch.from_numpy(r16.outputs[0])).numpy()
    pm16 = compute_parity_metrics(ref_baidu, emb16)
    assert pm16.nan_count == 0 and pm16.inf_count == 0
    assert pm16.cosine_sim >= 0.990, f"FP16 compute parity degraded: cos={pm16.cosine_sim}"


def test_visual_eval_metrics_and_text_fidelity():
    from deepseek_ocr_litert.visual_eval import compute_ssim, compute_text_fidelity, evaluate_svg_visual_similarity

    arr = np.full((64, 64, 3), 180, dtype=np.uint8)
    assert compute_ssim(arr, arr) > 0.9999

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<rect width="200" height="200" fill="#2563eb"/>'
        '<text x="20" y="100" fill="#ffffff">Sparse MoE</text>'
        '<text x="20" y="140" fill="#ffffff">DeepEncoder</text>'
        "</svg>"
    )
    tf = compute_text_fidelity(svg, ["Sparse MoE", "DeepEncoder", "Missing Label"])
    assert tf["expected_count"] == 3
    assert tf["matched_count"] == 2
    assert tf["recall"] == round(2 / 3, 4)

    # Smoke-test Chrome rasterization & SSIM against play_icon.png
    res = evaluate_svg_visual_similarity(Path("tests/fixtures/play_icon.png"), svg, expected_labels=["Sparse MoE"])
    assert -1.0 <= res.ssim <= 1.0
    assert res.text_fidelity["recall"] == 1.0


@pytest.mark.parametrize(
    ("path_str", "expected_ctx"),
    [
        ("artifacts/unlimited-svg-m4-8k-int8_ch.litertlm", 8192),
        ("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm", 8192),
        ("artifacts/unlimited-svg-m5-16k-int8_ch.litertlm", 16384),
        ("artifacts/unlimited-svg-m5-16k-int4_b32.litertlm", 16384),
        ("artifacts/unlimited-svg-m5-32k-int8_ch.litertlm", 32768),
        ("artifacts/unlimited-svg-m5-32k-int4_b32.litertlm", 32768),
    ],
)
def test_standalone_litertlm_section_precision_and_context_invariants(path_str: str, expected_ctx: int):
    import mmap, struct
    from litert_lm_builder import litertlm_header_schema_py_generated as schema

    p = Path(path_str)
    if not p.exists():
        pytest.skip(f"Artifact not present locally: {p}")

    with p.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            header_end = struct.unpack_from("<Q", mm, 24)[0]
            meta = schema.LiteRTLMMetaData.GetRootAs(bytes(mm[32:header_end]), 0)
            sm = meta.SectionMetadata()
            sections: dict[str, dict[str, object]] = {}
            llm_proto_bytes = None
            for i in range(sm.ObjectsLength()):
                obj = sm.Objects(i)
                items: dict[str, str] = {}
                for j in range(obj.ItemsLength()):
                    kv = obj.Items(j)
                    if kv.ValueType() == schema.VData.StringValue:
                        sv = schema.StringValue()
                        sv.Init(kv.Value().Bytes, kv.Value().Pos)
                        items[kv.Key().decode()] = sv.Value().decode()
                size = obj.EndOffset() - obj.BeginOffset()
                if obj.DataType() == schema.AnySectionDataType.LlmMetadataProto:
                    llm_proto_bytes = bytes(mm[obj.BeginOffset():obj.EndOffset()])
                elif obj.DataType() == schema.AnySectionDataType.TFLiteModel:
                    sections[items.get("model_type", "")] = {"size": size, "items": items}
        finally:
            mm.close()

    assert llm_proto_bytes is not None
    llm_meta = llm_metadata_pb2.LlmMetadata()
    llm_meta.ParseFromString(llm_proto_bytes)
    assert llm_meta.max_num_tokens == expected_ctx
    assert llm_meta.llm_model_type.fast_vlm.image_tensor_height == 2048
    assert llm_meta.llm_model_type.fast_vlm.image_tensor_width == 2048

    # Critical safety invariant: decoder MUST keep fp32 activations; vision encoder uses fp16 & <= 845 MB.
    assert sections["tf_lite_prefill_decode"]["items"]["prefer_activation_type"] == "fp32"
    assert sections["tf_lite_vision_encoder"]["items"]["prefer_activation_type"] == "fp16"
    assert int(sections["tf_lite_vision_encoder"]["size"]) <= 845_000_000
    assert "tf_lite_vision_adapter" in sections
    assert "tf_lite_embedder" in sections


def test_fp16_dequant_consumer_allowlists_preserve_v1_and_v2_sizes(tmp_path: Path) -> None:
    """Behavioral test: v1 compresses ADD + BATCH_MATMUL constants while v2 keeps elementwise-only, and both skip forbidden/mixed consumers."""
    from litert_lm_builder import tflite_schema_py_generated as tfl_s
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfu
    from deepseek_ocr_litert.vision_export import (
        _FP16_DEQUANT_ALLOWED_CONSUMERS,
        _FP16_DEQUANT_ALLOWED_CONSUMERS_V1,
        compress_large_fp32_constants_to_fp16_dequant,
    )

    forbidden = {
        tfl_s.BuiltinOperator.EMBEDDING_LOOKUP,
        tfl_s.BuiltinOperator.CONV_2D,
        tfl_s.BuiltinOperator.FULLY_CONNECTED,
        tfl_s.BuiltinOperator.CUSTOM,
    }
    assert tfl_s.BuiltinOperator.BATCH_MATMUL in _FP16_DEQUANT_ALLOWED_CONSUMERS_V1
    assert tfl_s.BuiltinOperator.BATCH_MATMUL not in _FP16_DEQUANT_ALLOWED_CONSUMERS
    assert forbidden.isdisjoint(_FP16_DEQUANT_ALLOWED_CONSUMERS_V1)
    assert forbidden.isdisjoint(_FP16_DEQUANT_ALLOWED_CONSUMERS)

    # Build a tiny real TFLite FlatBuffer with three >= 64 KB FP32 constants:
    #   c_add   -> ADD only (allowed in v1 & v2)
    #   c_bmm   -> BATCH_MATMUL only (allowed in v1 only)
    #   c_mixed -> ADD + EMBEDDING_LOOKUP (forbidden in both v1 & v2)
    m = tfl_s.ModelT()
    m.version = 3
    m.description = b"fp16_dequant_allowlist_test"
    m.buffers = [tfl_s.BufferT()]  # index 0 empty sentinel

    def add_buf(arr: np.ndarray | None) -> int:
        b = tfl_s.BufferT()
        if arr is not None:
            b.data = np.frombuffer(arr.astype(np.float32).tobytes(), dtype=np.uint8).copy()
        m.buffers.append(b)
        return len(m.buffers) - 1

    def make_oc(bc: int) -> tfl_s.OperatorCodeT:
        oc = tfl_s.OperatorCodeT()
        oc.builtinCode = bc
        oc.deprecatedBuiltinCode = bc if bc < 127 else 127
        oc.version = 1
        return oc

    m.operatorCodes = [
        make_oc(tfl_s.BuiltinOperator.ADD),
        make_oc(tfl_s.BuiltinOperator.BATCH_MATMUL),
        make_oc(tfl_s.BuiltinOperator.EMBEDDING_LOOKUP),
    ]

    sg = tfl_s.SubGraphT()
    sg.name = b"main"
    sg.tensors = []

    def add_tensor(name: str, shape: list[int], dtype: int, buf_idx: int) -> int:
        t = tfl_s.TensorT()
        t.name = name.encode("utf-8")
        t.shape = shape
        t.type = dtype
        t.buffer = buf_idx
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    rng = np.random.default_rng(7)
    vals = rng.uniform(-0.3, 0.3, size=(128, 128)).astype(np.float32)  # 65,536 B
    x_in = add_tensor("x_in", [128, 128], tfl_s.TensorType.FLOAT32, 0)
    idx_in = add_tensor("idx_in", [1], tfl_s.TensorType.INT32, 0)
    c_add = add_tensor("c_add", [128, 128], tfl_s.TensorType.FLOAT32, add_buf(vals))
    c_bmm = add_tensor("c_bmm", [128, 128], tfl_s.TensorType.FLOAT32, add_buf(vals))
    c_mixed = add_tensor("c_mixed", [128, 128], tfl_s.TensorType.FLOAT32, add_buf(vals))
    y1 = add_tensor("y1", [128, 128], tfl_s.TensorType.FLOAT32, 0)
    y2 = add_tensor("y2", [128, 128], tfl_s.TensorType.FLOAT32, 0)
    y3 = add_tensor("y3", [128, 128], tfl_s.TensorType.FLOAT32, 0)
    y4 = add_tensor("y4", [1, 128], tfl_s.TensorType.FLOAT32, 0)

    def make_op(oc_idx: int, inputs: list[int], outputs: list[int]) -> tfl_s.OperatorT:
        op = tfl_s.OperatorT()
        op.opcodeIndex = oc_idx
        op.inputs = np.array(inputs, dtype=np.int32)
        op.outputs = np.array(outputs, dtype=np.int32)
        return op

    sg.inputs = np.array([x_in, idx_in], dtype=np.int32)
    sg.outputs = np.array([y2, y3, y4], dtype=np.int32)
    sg.operators = [
        make_op(0, [x_in, c_add], [y1]),
        make_op(1, [y1, c_bmm], [y2]),
        make_op(0, [y2, c_mixed], [y3]),
        make_op(2, [idx_in, c_mixed], [y4]),
    ]
    m.subgraphs = [sg]

    src = tmp_path / "synthetic_bmm.tflite"
    tfu.write_model(m, str(src))

    out_v2 = tmp_path / "out_v2.tflite"
    info_v2 = compress_large_fp32_constants_to_fp16_dequant(src, out_v2, min_bytes=32_768)
    assert [c["name"] for c in info_v2["converted"]] == ["c_add"]

    out_v1 = tmp_path / "out_v1.tflite"
    info_v1 = compress_large_fp32_constants_to_fp16_dequant(
        src,
        out_v1,
        min_bytes=32_768,
        allowed_consumers=_FP16_DEQUANT_ALLOWED_CONSUMERS_V1,
    )
    assert [c["name"] for c in info_v1["converted"]] == ["c_add", "c_bmm"]
