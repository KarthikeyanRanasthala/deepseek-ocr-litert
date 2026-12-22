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
    UnlimitedSVGEmbedder,
    compute_sam_rel_pos_1d,
    compute_sam_rel_pos_table,
    interpolate_clip_abs_pos,
    interpolate_sam_abs_pos,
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
        pdfs = Path(td) / "mdfs.tflite"
        export_module_to_tflite(m, (x,), p32)
        cinfo = compress_large_fp32_constants_to_fp16_dequant(p32, p16, min_bytes=500_000)
        assert cinfo["converted_count"] == 1
        assert p16.stat().st_size < p32.stat().st_size * 0.6
        schedule_ops_dfs_low_memory(p16, pdfs)
        ginfo = inspect_tflite_graph(pdfs)
        assert "CAST" not in ginfo["operator_counts"]
        assert ginfo["operator_counts"].get("DEQUANTIZE", 0) == 1
        res = run_compiled_model(pdfs, [x.numpy()], backend="gpu", enforce_f32=True, warmup=0, iters=1)
        assert res.is_fully_accelerated
        pm = compute_parity_metrics(ref, res.outputs[0])
        assert pm.cosine_sim > 0.999999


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

    img = ImageOps.exif_transpose(Image.open("tests/fixtures/play_icon.png")).convert("RGB")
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
