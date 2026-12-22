"""Milestone 7 regression tests for reproducible exporter presets, split lm_head,
all-inline browser packaging, and strict <=128 MiB mobile/browser GPU buffer audits.
"""

from __future__ import annotations

import mmap
import struct
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_unlimited_svg as builder_mod  # noqa: E402
from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig  # noqa: E402
from deepseek_ocr_litert.sparse_decoder import SparseUnlimitedSVGDecoder, make_sample_kwargs  # noqa: E402

from litert_lm_builder import litertlm_header_schema_py_generated as schema  # noqa: E402
from litert_lm_builder import tflite_schema_py_generated as tfl  # noqa: E402
from litert_lm_builder.runtime.proto import llm_metadata_pb2  # noqa: E402

BYTES_PER_ELEMENT = {
    tfl.TensorType.FLOAT32: 4.0,
    tfl.TensorType.FLOAT16: 2.0,
    tfl.TensorType.INT32: 4.0,
    tfl.TensorType.INT64: 8.0,
    tfl.TensorType.INT16: 2.0,
    tfl.TensorType.INT8: 1.0,
    tfl.TensorType.UINT8: 1.0,
    tfl.TensorType.INT4: 0.5,
    tfl.TensorType.BOOL: 1.0,
}


def _audit_litertlm(path: Path) -> dict:
    """Audits every section and active tensor buffer size in a `.litertlm` bundle."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert mm[:8] == b"LITERTLM", f"Bad magic in {path}"
        hdr_end = struct.unpack_from("<Q", mm, 24)[0]
        hdr = schema.LiteRTLMMetaData.GetRootAs(mm[32:hdr_end], 0)
        smeta = hdr.SectionMetadata()

        sections: list[tuple[str, str, int, int, dict[str, str]]] = []
        max_active_bytes = 0
        max_active_desc = ""
        over_128mib: list[tuple[str, float]] = []
        tflite_model_sizes: dict[str, int] = {}
        tflite_weights_sections: list[str] = []
        llm_max_num_tokens: int | None = None
        decoder_pref_act: str | None = None

        for i in range(smeta.ObjectsLength()):
            sec = smeta.Objects(i)
            dtype = sec.DataType()
            begin = sec.BeginOffset()
            end = sec.EndOffset()
            kv: dict[str, str] = {}
            for j in range(sec.ItemsLength()):
                item = sec.Items(j)
                k = item.Key().decode("utf-8", errors="replace")
                if item.ValueType() == schema.VData.StringValue:
                    sv = schema.StringValue()
                    sv.Init(item.Value().Bytes, item.Value().Pos)
                    kv[k] = sv.Value().decode("utf-8", errors="replace")
            mtype = kv.get("model_type", "")
            sections.append((str(dtype), mtype, begin, end, kv))

            if dtype == schema.AnySectionDataType.LlmMetadataProto:
                proto = llm_metadata_pb2.LlmMetadata()
                proto.ParseFromString(bytes(mm[begin:end]))
                llm_max_num_tokens = proto.max_num_tokens
            elif dtype == schema.AnySectionDataType.TFLiteWeights:
                tflite_weights_sections.append(mtype)
            elif dtype == schema.AnySectionDataType.TFLiteModel:
                size = end - begin
                tflite_model_sizes[mtype] = size
                pref_act = kv.get("prefer_activation_type", "fp32")
                if mtype == "tf_lite_prefill_decode":
                    decoder_pref_act = pref_act

                model = tfl.Model.GetRootAs(mm[begin:end], 0)
                # Only signature-entry subgraphs allocate GPU buffers; nested subgraphs
                # inside STABLEHLO_COMPOSITE (e.g., odml.sdpa_transposed) are fused by
                # GPU delegates and never materialized as standalone GPU storage buffers.
                sig_sgs = {
                    model.SignatureDefs(s_i).SubgraphIndex()
                    for s_i in range(model.SignatureDefsLength())
                } or {0}
                for sg_i in sorted(sig_sgs):
                    sg = model.Subgraphs(sg_i)
                    # Determine tensors actively used by at least one operator or I/O
                    used: set[int] = set()
                    for k in range(sg.InputsLength()):
                        used.add(sg.Inputs(k))
                    for k in range(sg.OutputsLength()):
                        used.add(sg.Outputs(k))
                    for o_i in range(sg.OperatorsLength()):
                        op = sg.Operators(o_i)
                        for k in range(op.InputsLength()):
                            ti = op.Inputs(k)
                            if ti >= 0:
                                used.add(ti)
                        for k in range(op.OutputsLength()):
                            ti = op.Outputs(k)
                            if ti >= 0:
                                used.add(ti)
                    for ti in used:
                        t = sg.Tensors(ti)
                        bpe = BYTES_PER_ELEMENT.get(t.Type(), 4.0)
                        numel = 1
                        for d_i in range(t.ShapeLength()):
                            dim = t.Shape(d_i)
                            if dim > 0:
                                numel *= dim
                        # Actual stored buffer bytes when inline constant; for externalized
                        # constants (`offset > 0` or `size > 0`), use stored size; for dynamic
                        # FP32 activations in a `prefer_activation_type=fp16` section, GPU
                        # allocates FP16 (2 B/el).
                        buf = model.Buffers(t.Buffer())
                        buf_len = buf.DataLength() if buf is not None else 0
                        ext_len = buf.Size() if buf is not None else 0
                        is_const = buf_len > 0 or ext_len > 0
                        if buf_len > 0:
                            nbytes = buf_len
                        elif ext_len > 0:
                            nbytes = ext_len
                        else:
                            if pref_act == "fp16" and t.Type() == tfl.TensorType.FLOAT32:
                                bpe = 2.0
                            nbytes = int(numel * bpe)
                        if nbytes > max_active_bytes:
                            max_active_bytes = nbytes
                            max_active_desc = f"{mtype}:sg{sg_i}:{t.Name().decode(errors='replace')}"
                        if nbytes > 128 * 1024 * 1024:
                            over_128mib.append(
                                (
                                    f"{mtype}:sg{sg_i}:{t.Name().decode(errors='replace')}(const={is_const})",
                                    round(nbytes / (1024 * 1024), 2),
                                )
                            )

        return {
            "max_active_mib": max_active_bytes / (1024 * 1024),
            "max_active_desc": max_active_desc,
            "over_128mib": over_128mib,
            "tflite_model_sizes": tflite_model_sizes,
            "tflite_weights_sections": tflite_weights_sections,
            "llm_max_num_tokens": llm_max_num_tokens,
            "decoder_pref_act": decoder_pref_act,
        }


def test_build_presets_definitions_and_2gib_guard(tmp_path: Path) -> None:
    assert set(builder_mod.BUILD_PRESETS.keys()) == {"desktop", "browser", "mobile"}

    browser = builder_mod.BUILD_PRESETS["browser"]
    assert browser["weights_layout"] == "all_inline"
    assert browser["vocab_quant"] == "int4_b32"
    assert browser["vision_chunk_h"] == 2

    mobile = builder_mod.BUILD_PRESETS["mobile"]
    assert mobile["max_seq_len"] == 4096
    assert mobile["weights_layout"] == "external"
    assert mobile["vocab_quant"] == "int4_b32"
    assert mobile["vision_chunk_h"] == 2

    # all_inline + int8_ch exceeds 2 GiB FlatBuffer limit and must fail fast
    with pytest.raises(ValueError, match="2 GiB FlatBuffer"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            moe_quant="int8_ch",
            weights_layout="all_inline",
        )


def test_split_lm_head_matches_standard_lm_head() -> None:
    torch.manual_seed(0)
    tiny_cfg = UnlimitedSVGDecoderConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        export_max_seq_len=32,
    )
    ref = SparseUnlimitedSVGDecoder(tiny_cfg, max_seq_len=32, placeholder_moe=False, split_lm_head=False).eval()
    split = SparseUnlimitedSVGDecoder(tiny_cfg, max_seq_len=32, placeholder_moe=False, split_lm_head=True).eval()

    # Copy shared parameters and split lm_head weight verbatim
    ref_sd = ref.state_dict()
    split_sd = split.state_dict()
    for k, v in ref_sd.items():
        if k == "lm_head.weight":
            split_sd["lm_head_0.weight"].copy_(v[:128])
            split_sd["lm_head_1.weight"].copy_(v[128:])
        elif k in split_sd:
            split_sd[k].copy_(v)
    split.load_state_dict(split_sd)

    x = torch.randn(1, 3, 64)
    pos = torch.tensor([0, 1, 2], dtype=torch.int32)
    k_ref = [torch.zeros(1, 4, 32, 16) for _ in range(2)]
    v_ref = [torch.zeros(1, 4, 16, 32) for _ in range(2)]
    k_sp = [torch.zeros(1, 4, 32, 16) for _ in range(2)]
    v_sp = [torch.zeros(1, 4, 16, 32) for _ in range(2)]

    with torch.no_grad():
        out_ref = ref.forward_core(x, pos, k_ref, v_ref, return_logits=True)
        out_sp = split.forward_core(x, pos, k_sp, v_sp, return_logits=True)

    max_diff = (out_ref["logits"] - out_sp["logits"]).abs().max().item()
    assert max_diff < 1e-5, f"split_lm_head diverged from standard lm_head: max_diff={max_diff}"


@pytest.mark.parametrize(
    ("artifact_name", "expected_ctx", "expect_all_inline"),
    [
        ("unlimited-svg-m7-mobile-4k-int4_b32.litertlm", 4096, False),
        ("unlimited-svg-m7-browser-8k-int4_b32.litertlm", 8192, True),
        ("unlimited-svg-m7-browser-4k-int4_b32.litertlm", 4096, True),
        ("unlimited-svg-m7-browser-4k-int4_b128.litertlm", 4096, True),
    ],
)
def test_m7_preset_artifacts_respect_128mib_and_layout_invariants(
    artifact_name: str, expected_ctx: int, expect_all_inline: bool
) -> None:
    artifact = REPO_ROOT / "artifacts" / artifact_name
    if not artifact.exists():
        pytest.skip(f"Artifact not present locally: {artifact}")

    audit = _audit_litertlm(artifact)
    assert audit["llm_max_num_tokens"] == expected_ctx
    assert audit["decoder_pref_act"] == "fp32", "Decoder must never override prefer_activation_type to fp16"
    assert audit["over_128mib"] == [], f"Buffers > 128 MiB found: {audit['over_128mib']}"
    assert audit["max_active_mib"] <= 128.0

    for mtype, sz in audit["tflite_model_sizes"].items():
        assert sz < builder_mod.FLATBUFFER_MAX_BYTES, f"{mtype} exceeds 2 GiB FlatBuffer ceiling ({sz} B)"

    if expect_all_inline:
        assert audit["tflite_weights_sections"] == [], f"Browser all-inline artifact must not have TFLiteWeights: {audit['tflite_weights_sections']}"
    else:
        assert len(audit["tflite_weights_sections"]) > 0, "External mobile artifact should contain TFLiteWeights"
