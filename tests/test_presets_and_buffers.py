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
    """Static logical active-buffer audit over every section in a `.litertlm` bundle.

    Assumptions of this static estimate:
      - Inspects signature-entry subgraphs only (nested subgraphs inside `STABLEHLO_COMPOSITE`
        such as `odml.sdpa_transposed` fuse on GPU delegates and do not allocate standalone
        GPU storage buffers).
      - Externalized constants are sized directly via `model.ExternalBuffers(...)` so they
        never fall through to dynamic activation FP16 halving.
      - Inline and appended constants use their stored buffer byte lengths.
      - Dynamic FP32 activations inside a `prefer_activation_type='fp16'` section are estimated
        at 2 bytes/element (FP16 GPU storage).
    """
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
                eb_len_by_id = {
                    int(model.ExternalBuffers(eb_i).Id()): int(model.ExternalBuffers(eb_i).Length())
                    for eb_i in range(model.ExternalBuffersLength())
                }
                sig_sgs = {
                    model.SignatureDefs(s_i).SubgraphIndex()
                    for s_i in range(model.SignatureDefsLength())
                } or {0}
                for sg_i in sorted(sig_sgs):
                    sg = model.Subgraphs(sg_i)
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
                        ext_id = int(t.ExternalBuffer())
                        buf = model.Buffers(t.Buffer())
                        buf_len = buf.DataLength() if buf is not None else 0
                        app_len = buf.Size() if buf is not None else 0

                        if ext_id != 0 and ext_id in eb_len_by_id:
                            nbytes = eb_len_by_id[ext_id]
                            is_const = True
                        elif buf_len > 0:
                            nbytes = buf_len
                            is_const = True
                        elif app_len > 0:
                            nbytes = app_len
                            is_const = True
                        else:
                            is_const = False
                            bpe = BYTES_PER_ELEMENT.get(t.Type(), 4.0)
                            if pref_act == "fp16" and t.Type() == tfl.TensorType.FLOAT32:
                                bpe = 2.0
                            numel = 1
                            for d_i in range(t.ShapeLength()):
                                dim = t.Shape(d_i)
                                if dim > 0:
                                    numel *= dim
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


def test_shared_preset_resolver_and_128mib_enforcement(tmp_path: Path) -> None:
    """Shared resolve_preset_options applies browser/mobile defaults and rejects >128 MiB overrides."""
    # Python API preset='browser' applies all browser defaults consistently
    b_opts = builder_mod.resolve_preset_options(preset="browser")
    assert b_opts["weights_layout"] == "all_inline"
    assert b_opts["vocab_quant"] == "int4_b32"
    assert b_opts["vision_chunk_h"] == 2
    assert b_opts["enforce_max_buffer_128mib"] is True

    # Calling build_standalone_unlimited_svg(..., preset="browser", ...) enforces 128 MiB rules BEFORE touching checkpoint
    with pytest.raises(ValueError, match="128 MiB"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            preset="browser",
            max_seq_len=32768,
        )
    with pytest.raises(ValueError, match="128 MiB"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            enforce_max_buffer_128mib=True,
            max_seq_len=32768,
        )
    with pytest.raises(ValueError, match="128 MiB"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            enforce_max_buffer_128mib=True,
            vision_act_dtype="fp32",
        )
    with pytest.raises(ValueError, match="128 MiB"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            preset="mobile",
            vocab_quant="int8_ch",
        )
    with pytest.raises(ValueError, match="128 MiB"):
        builder_mod.build_standalone_unlimited_svg(
            tmp_path,
            tmp_path / "out.litertlm",
            enforce_max_buffer_128mib=True,
            vision_chunk_h=4,
        )

    # split_int8 is compatible with 128 MiB (lm_head split INT8 <=79 MiB, embed_tokens INT4-b32 <=79 MiB)
    sp_opts = builder_mod.resolve_preset_options(preset="mobile", vocab_quant="split_int8")
    assert sp_opts["vocab_quant"] == "split_int8"
    assert sp_opts["enforce_max_buffer_128mib"] is True


def test_checkpoint_fingerprinted_atomic_cache_isolation_and_sidecar_verification(tmp_path: Path) -> None:
    """Two distinct synthetic checkpoints get distinct cache namespaces and detect sidecar tampering."""
    from safetensors.torch import save_file

    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    ckpt_c = tmp_path / "ckpt_c"
    for d in (ckpt_a, ckpt_b, ckpt_c):
        d.mkdir()

    # Same schema & size, different weight contents ONLY in interior of a >512 KiB payload
    # (catches any regression back to boundary-only sampling)
    w_a = torch.zeros((200_000,), dtype=torch.float32)  # 800 KiB payload
    w_b = w_a.clone()
    w_b[60_000] = 1.0  # Byte offset ~240 KiB: outside head/mid/tail 64 KiB windows
    st_a = ckpt_a / "model-00001-of-000001.safetensors"
    st_b = ckpt_b / "model-00001-of-000001.safetensors"
    st_c = ckpt_c / "model-00001-of-000001.safetensors"
    save_file({"w": w_a}, str(st_a))
    save_file({"w": w_b}, str(st_b))
    # Different schema/shape
    save_file({"w_other": torch.zeros((8, 8), dtype=torch.float32)}, str(st_c))

    fp_a = builder_mod.compute_checkpoint_fingerprint(st_a)
    fp_b = builder_mod.compute_checkpoint_fingerprint(st_b)
    fp_c = builder_mod.compute_checkpoint_fingerprint(st_c)
    assert fp_a != fp_b, "Distinct weight payloads with identical schema collided in checkpoint fingerprint"
    assert fp_a != fp_c and fp_b != fp_c
    # Deterministic on repeated call
    assert builder_mod.compute_checkpoint_fingerprint(st_a) == fp_a

    # Verify atomic cache commit + sidecar isolation under <fp[:16]>_<EXPORTER_CACHE_VER>
    cache_root = tmp_path / "cache"
    ns_a = cache_root / f"{fp_a[:16]}_{builder_mod.EXPORTER_CACHE_VER}"
    ns_b = cache_root / f"{fp_b[:16]}_{builder_mod.EXPORTER_CACHE_VER}"
    assert ns_a != ns_b

    stage_a = tmp_path / "stage_a.tflite"
    stage_b = tmp_path / "stage_b.tflite"
    stage_a.write_bytes(b"TFL3_PAYLOAD_A")
    stage_b.write_bytes(b"TFL3_PAYLOAD_B")

    dst_a = ns_a / "vision_adapter.tflite"
    dst_b = ns_b / "vision_adapter.tflite"
    builder_mod._commit_atomic_cache_file(stage_a, dst_a)
    builder_mod._commit_atomic_cache_file(stage_b, dst_b)

    assert builder_mod._verify_cached_file(dst_a) is True
    assert builder_mod._verify_cached_file(dst_b) is True
    assert dst_a.read_bytes() == b"TFL3_PAYLOAD_A"
    assert dst_b.read_bytes() == b"TFL3_PAYLOAD_B"

    # Tampering with cached file MUST fail sidecar verification
    dst_a.write_bytes(b"CORRUPTED_DATA")
    assert builder_mod._verify_cached_file(dst_a) is False
    # Missing sidecar MUST fail verification
    builder_mod._sidecar_sha256_path(dst_b).unlink()
    assert builder_mod._verify_cached_file(dst_b) is False


def test_audit_tflite_active_buffers_counts_external_buffers_without_fp16_halving(tmp_path: Path) -> None:
    """Externalized FP32 constants in an fp16-activation section must be audited at full ExternalBuffer.Length()."""
    import flatbuffers

    model = tfl.ModelT()
    model.version = 3
    oc = tfl.OperatorCodeT()
    oc.builtinCode = tfl.BuiltinOperator.ADD
    oc.deprecatedBuiltinCode = tfl.BuiltinOperator.ADD
    model.operatorCodes = [oc]
    model.buffers = [tfl.BufferT()]
    g0 = tfl.ExternalBufferGroupT(); g0.name = ""
    g1 = tfl.ExternalBufferGroupT(); g1.name = "tflite_weights"
    model.externalBufferGroups = [g0, g1]
    eb = tfl.ExternalBufferT()
    eb.id = (1 << 31) | 1
    eb.group = 1
    eb.offset = 0
    eb.length = 4096  # Exact externalized byte length (NOT halved to 2048!)
    eb.packing = "unpacked"
    model.externalBuffers = [eb]

    sg = tfl.SubGraphT()
    t_in = tfl.TensorT(); t_in.name = "x"; t_in.shape = [1024]; t_in.type = tfl.TensorType.FLOAT32; t_in.buffer = 0
    t_ext = tfl.TensorT(); t_ext.name = "ext_const"; t_ext.shape = [1024]; t_ext.type = tfl.TensorType.FLOAT32; t_ext.buffer = 0; t_ext.externalBuffer = eb.id
    t_out = tfl.TensorT(); t_out.name = "y"; t_out.shape = [1024]; t_out.type = tfl.TensorType.FLOAT32; t_out.buffer = 0
    sg.tensors = [t_in, t_ext, t_out]
    sg.inputs = [0]; sg.outputs = [2]
    op = tfl.OperatorT(); op.opcodeIndex = 0; op.inputs = [0, 1]; op.outputs = [2]
    sg.operators = [op]
    model.subgraphs = [sg]

    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    p = tmp_path / "ext_test.tflite"
    p.write_bytes(bytes(b.Output()))

    # Even with prefer_activation_type='fp16', externalized constant MUST report 4096 B (not 2048 B)
    aud = builder_mod.audit_tflite_active_buffers(
        p, model_type="tf_lite_vision_encoder", prefer_activation_type="fp16", max_buffer_bytes=3000
    )
    assert aud["max_active_bytes"] == 4096
    assert len(aud["violations"]) == 1 and "const=True" in aud["violations"][0][0]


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
    assert audit["max_active_mib"] <= 96.0, (
        f"Static active-tensor ceiling exceeded 96.0 MiB: {audit['max_active_mib']:.2f} MiB ({audit['max_active_desc']})"
    )

    for mtype, sz in audit["tflite_model_sizes"].items():
        assert sz < builder_mod.FLATBUFFER_MAX_BYTES, f"{mtype} exceeds 2 GiB FlatBuffer ceiling ({sz} B)"

    if expect_all_inline:
        assert audit["tflite_weights_sections"] == [], f"Browser all-inline artifact must not have TFLiteWeights: {audit['tflite_weights_sections']}"
    else:
        assert len(audit["tflite_weights_sections"]) > 0, "External mobile artifact should contain TFLiteWeights"
