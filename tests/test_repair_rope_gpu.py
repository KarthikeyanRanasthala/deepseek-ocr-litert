"""Milestone 1 verification and regression tests for scripts/repair_rope_gpu.py."""

from __future__ import annotations

import hashlib
import json
import mmap
import struct
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import tflite_schema_py_generated as tfl

# Make scripts/ importable in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repair_rope_gpu  # noqa: E402

SRC_MODEL = Path("artifacts/mlboydaisuke-unlimited-svg-litert/unlimited-svg.litertlm")
REPAIRED_MODEL = Path("artifacts/unlimited-svg-dense-gpu.litertlm")
CHECKSUMS_JSON = Path("artifacts/milestone1_baseline_checksums.json")


def _make_synthetic_tflite(
    *,
    externalize_f32: bool = True,
    externalize_i8: bool = True,
    include_second_subgraph: bool = True,
) -> tuple[bytes, bytes, np.ndarray]:
    """Builds a minimal 2-subgraph TFL3 model with FLOAT32 + INT8 EMBEDDING_LOOKUP ops."""
    rope_arr = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    rope_bytes = rope_arr.tobytes()
    i8_bytes = np.arange(16 * 8, dtype=np.int8).tobytes()
    weights_blob = rope_bytes + i8_bytes

    model = tfl.ModelT()
    model.version = 3
    model.description = "synthetic_test"

    oc_embed = tfl.OperatorCodeT()
    oc_embed.builtinCode = tfl.BuiltinOperator.EMBEDDING_LOOKUP
    oc_embed.deprecatedBuiltinCode = tfl.BuiltinOperator.EMBEDDING_LOOKUP
    model.operatorCodes = [oc_embed]

    # Buffer 0 is always empty sentinel; buffer 1/2 for inline when not externalized
    buf0 = tfl.BufferT()
    model.buffers = [buf0]

    grp0 = tfl.ExternalBufferGroupT()
    grp0.name = ""
    grp1 = tfl.ExternalBufferGroupT()
    grp1.name = "tflite_weights"
    model.externalBufferGroups = [grp0, grp1]
    model.externalBuffers = []

    def add_ext(eb_id: int, offset: int, length: int) -> None:
        eb = tfl.ExternalBufferT()
        eb.id = eb_id
        eb.group = 1
        eb.offset = offset
        eb.length = length
        eb.packing = "unpacked"
        model.externalBuffers.append(eb)

    def make_sg(sg_idx: int) -> tfl.SubGraphT:
        sg = tfl.SubGraphT()
        sg.name = f"sg_{sg_idx}"

        t_idx = tfl.TensorT()
        t_idx.name = f"pos_{sg_idx}"
        t_idx.shape = [2]
        t_idx.type = tfl.TensorType.INT32
        t_idx.buffer = 0

        t_rope = tfl.TensorT()
        t_rope.name = f"rope_table_{sg_idx}"
        t_rope.shape = [16, 8]
        t_rope.type = tfl.TensorType.FLOAT32
        if externalize_f32:
            eb_id = (1 << 31) | (sg_idx * 2 + 1)
            add_ext(eb_id, 0, len(rope_bytes))
            t_rope.buffer = 0
            t_rope.externalBuffer = eb_id
        else:
            b = tfl.BufferT()
            b.data = np.frombuffer(rope_bytes, dtype=np.uint8).copy()
            model.buffers.append(b)
            t_rope.buffer = len(model.buffers) - 1
            t_rope.externalBuffer = 0

        t_out_f32 = tfl.TensorT()
        t_out_f32.name = f"rope_out_{sg_idx}"
        t_out_f32.shape = [2, 8]
        t_out_f32.type = tfl.TensorType.FLOAT32
        t_out_f32.buffer = 0

        t_i8 = tfl.TensorT()
        t_i8.name = f"i8_table_{sg_idx}"
        t_i8.shape = [16, 8]
        t_i8.type = tfl.TensorType.INT8
        if externalize_i8:
            eb_id = (1 << 31) | (sg_idx * 2 + 2)
            add_ext(eb_id, len(rope_bytes), len(i8_bytes))
            t_i8.buffer = 0
            t_i8.externalBuffer = eb_id
        else:
            b = tfl.BufferT()
            b.data = np.frombuffer(i8_bytes, dtype=np.uint8).copy()
            model.buffers.append(b)
            t_i8.buffer = len(model.buffers) - 1
            t_i8.externalBuffer = 0

        t_out_i8 = tfl.TensorT()
        t_out_i8.name = f"i8_out_{sg_idx}"
        t_out_i8.shape = [2, 8]
        t_out_i8.type = tfl.TensorType.FLOAT32
        t_out_i8.buffer = 0

        sg.tensors = [t_idx, t_rope, t_out_f32, t_i8, t_out_i8]
        sg.inputs = [0]
        sg.outputs = [2, 4]

        op0 = tfl.OperatorT()
        op0.opcodeIndex = 0
        op0.inputs = [0, 1]
        op0.outputs = [2]

        op1 = tfl.OperatorT()
        op1.opcodeIndex = 0
        op1.inputs = [0, 3]
        op1.outputs = [4]

        sg.operators = [op0, op1]
        return sg

    model.subgraphs = [make_sg(0)] + ([make_sg(1)] if include_second_subgraph else [])
    bldr = flatbuffers.Builder(4096)
    root = model.Pack(bldr)
    bldr.Finish(root, file_identifier=b"TFL3")
    return bytes(bldr.Output()), weights_blob, rope_arr


def test_synthetic_inline_dedup_preserves_int8_and_is_idempotent():
    tflite_bytes, weights_blob, expected_rope = _make_synthetic_tflite()
    mv = memoryview(weights_blob)
    try:
        repaired, n_unique, names = repair_rope_gpu.inline_float_embedding_lookup_weights(tflite_bytes, mv)
        assert n_unique == 1  # Both subgraphs deduplicated to ONE shared buffer
        assert len(names) == 2

        m = tfl.Model.GetRootAs(repaired, 0)
        buf_ids = set()
        for sg_idx in range(2):
            sg = m.Subgraphs(sg_idx)
            # FLOAT32 tensor repaired inline with exact payload
            t_f32 = sg.Tensors(1)
            assert t_f32.ExternalBuffer() == 0
            assert t_f32.Buffer() > 0
            buf_ids.add(t_f32.Buffer())
            raw = bytes(m.Buffers(t_f32.Buffer()).DataAsNumpy().tobytes())
            np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.float32).reshape(16, 8), expected_rope)
            # INT8 EMBEDDING_LOOKUP tensor MUST remain untouched (still externalized)
            t_i8 = sg.Tensors(3)
            assert t_i8.ExternalBuffer() != 0
            assert t_i8.Buffer() == 0
        assert len(buf_ids) == 1
        # Only the 2 INT8 ExternalBuffer entries remain
        assert m.ExternalBuffersLength() == 2

        # Idempotency: running a second time returns exact same bytes and n_unique == 0
        repaired_2, n_unique_2, names_2 = repair_rope_gpu.inline_float_embedding_lookup_weights(repaired, mv)
        assert n_unique_2 == 0
        assert names_2 == []
        assert repaired_2 == repaired
    finally:
        mv.release()


def test_synthetic_unexpected_inputs_raise_clean_errors(tmp_path: Path):
    # Invalid TFL3 magic
    with pytest.raises(ValueError, match="TFL3"):
        repair_rope_gpu.inline_float_embedding_lookup_weights(b"NOT_A_TFLITE", memoryview(b""))

    # Truncated external weights blob
    tflite_bytes, weights_blob, _ = _make_synthetic_tflite()
    with pytest.raises(ValueError, match="exceeds weights blob"):
        repair_rope_gpu.inline_float_embedding_lookup_weights(tflite_bytes, memoryview(weights_blob[:16]))

    # Invalid .litertlm magic
    bad_file = tmp_path / "bad.litertlm"
    bad_file.write_bytes(b"NOT_LITERTLM_AT_ALL_01234567890123456789")
    with pytest.raises(ValueError, match="Not a valid .litertlm"):
        repair_rope_gpu.repair_litertlm(bad_file, tmp_path / "out.litertlm")

    # Missing source file
    with pytest.raises(FileNotFoundError):
        repair_rope_gpu.repair_litertlm(tmp_path / "missing.litertlm", tmp_path / "out.litertlm")


def test_shared_external_buffer_preserved_when_referenced_by_other_tensor():
    """If another non-EMBEDDING_LOOKUP tensor shares the same ExternalBuffer ID, inlining RoPE must NOT delete it."""
    rope_arr = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    rope_bytes = rope_arr.tobytes()

    model = tfl.ModelT()
    model.version = 3
    model.description = "shared_ext_buf_test"

    oc_embed = tfl.OperatorCodeT()
    oc_embed.builtinCode = tfl.BuiltinOperator.EMBEDDING_LOOKUP
    oc_embed.deprecatedBuiltinCode = tfl.BuiltinOperator.EMBEDDING_LOOKUP
    oc_add = tfl.OperatorCodeT()
    oc_add.builtinCode = tfl.BuiltinOperator.ADD
    oc_add.deprecatedBuiltinCode = tfl.BuiltinOperator.ADD
    model.operatorCodes = [oc_embed, oc_add]
    model.buffers = [tfl.BufferT()]

    grp0 = tfl.ExternalBufferGroupT()
    grp0.name = ""
    grp1 = tfl.ExternalBufferGroupT()
    grp1.name = "tflite_weights"
    model.externalBufferGroups = [grp0, grp1]

    shared_eb_id = (1 << 31) | 7
    eb = tfl.ExternalBufferT()
    eb.id = shared_eb_id
    eb.group = 1
    eb.offset = 0
    eb.length = len(rope_bytes)
    eb.packing = "unpacked"
    model.externalBuffers = [eb]

    # Subgraph 0: FLOAT32 EMBEDDING_LOOKUP referencing shared_eb_id
    sg0 = tfl.SubGraphT()
    sg0.name = "sg0"
    t0_idx = tfl.TensorT(); t0_idx.name = "pos"; t0_idx.shape = [2]; t0_idx.type = tfl.TensorType.INT32; t0_idx.buffer = 0
    t0_w = tfl.TensorT(); t0_w.name = "rope_w"; t0_w.shape = [16, 8]; t0_w.type = tfl.TensorType.FLOAT32; t0_w.buffer = 0; t0_w.externalBuffer = shared_eb_id
    t0_out = tfl.TensorT(); t0_out.name = "out0"; t0_out.shape = [2, 8]; t0_out.type = tfl.TensorType.FLOAT32; t0_out.buffer = 0
    sg0.tensors = [t0_idx, t0_w, t0_out]
    sg0.inputs = [0]; sg0.outputs = [2]
    op0 = tfl.OperatorT(); op0.opcodeIndex = 0; op0.inputs = [0, 1]; op0.outputs = [2]
    sg0.operators = [op0]

    # Subgraph 1: ADD op referencing the SAME shared_eb_id (must NOT be left dangling!)
    sg1 = tfl.SubGraphT()
    sg1.name = "sg1"
    t1_x = tfl.TensorT(); t1_x.name = "x"; t1_x.shape = [16, 8]; t1_x.type = tfl.TensorType.FLOAT32; t1_x.buffer = 0
    t1_c = tfl.TensorT(); t1_c.name = "shared_const"; t1_c.shape = [16, 8]; t1_c.type = tfl.TensorType.FLOAT32; t1_c.buffer = 0; t1_c.externalBuffer = shared_eb_id
    t1_out = tfl.TensorT(); t1_out.name = "out1"; t1_out.shape = [16, 8]; t1_out.type = tfl.TensorType.FLOAT32; t1_out.buffer = 0
    sg1.tensors = [t1_x, t1_c, t1_out]
    sg1.inputs = [0]; sg1.outputs = [2]
    op1 = tfl.OperatorT(); op1.opcodeIndex = 1; op1.inputs = [0, 1]; op1.outputs = [2]
    sg1.operators = [op1]

    model.subgraphs = [sg0, sg1]
    bldr = flatbuffers.Builder(4096)
    bldr.Finish(model.Pack(bldr), file_identifier=b"TFL3")
    tflite_bytes = bytes(bldr.Output())

    mv = memoryview(rope_bytes)
    try:
        repaired, n_unique, _ = repair_rope_gpu.inline_float_embedding_lookup_weights(tflite_bytes, mv)
        assert n_unique == 1
        m = tfl.Model.GetRootAs(repaired, 0)
        # sg0 RoPE tensor is now inline
        assert m.Subgraphs(0).Tensors(1).ExternalBuffer() == 0
        assert m.Subgraphs(0).Tensors(1).Buffer() > 0
        # sg1 ADD constant still references shared_eb_id AND descriptor MUST still exist!
        assert m.Subgraphs(1).Tensors(1).ExternalBuffer() == shared_eb_id
        eb_ids = {m.ExternalBuffers(i).Id() for i in range(m.ExternalBuffersLength())}
        assert shared_eb_id in eb_ids, "Shared ExternalBuffer descriptor was erroneously deleted (dangling reference)!"
    finally:
        mv.release()


def test_truncated_external_payload_length_rejected():
    """Descriptor with length < numel * 4 bytes must raise ValueError even when weights blob is large enough."""
    tflite_bytes, weights_blob, _ = _make_synthetic_tflite(externalize_f32=True, externalize_i8=False, include_second_subgraph=False)
    # Corrupt ExternalBuffer length from 512 B down to 64 B while keeping weights_blob >= 512 B
    mt = tfl.ModelT.InitFromPackedBuf(tflite_bytes, 0)
    mt.externalBuffers[0].length = 64
    bldr = flatbuffers.Builder(4096)
    bldr.Finish(mt.Pack(bldr), file_identifier=b"TFL3")
    bad_tflite = bytes(bldr.Output())

    mv = memoryview(weights_blob)
    try:
        with pytest.raises(ValueError, match="payload length 64 B != expected 512 B"):
            repair_rope_gpu.inline_float_embedding_lookup_weights(bad_tflite, mv)
    finally:
        mv.release()


def test_repair_litertlm_deterministic_with_source_date_epoch(tmp_path: Path):
    """Two repairs of the same synthetic .litertlm with fixed SOURCE_DATE_EPOCH produce identical SHA-256."""
    from litert_lm_builder import litertlm_builder
    from deepseek_ocr_litert.vision_export import write_unlimited_svg_llm_metadata

    tflite_bytes, weights_blob, _ = _make_synthetic_tflite()
    src_tflite = tmp_path / "pd.tflite"
    src_weights = tmp_path / "pd.weights"
    meta_pb = write_unlimited_svg_llm_metadata(tmp_path / "meta.pb", max_num_tokens=4096)
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text('{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}', encoding="utf-8")
    src_tflite.write_bytes(tflite_bytes)
    src_weights.write_bytes(weights_blob)

    src_bundle = tmp_path / "src.litertlm"
    b = litertlm_builder.LitertLmFileBuilder()
    b.add_llm_metadata(str(meta_pb))
    b.add_hf_tokenizer(str(tok_json))
    b.add_tflite_model(str(src_tflite), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
    b.add_tflite_weights(str(src_weights), model_type="tf_lite_prefill_decode")
    with src_bundle.open("wb") as f:
        b.build(f, weights_in_model_graph=True)

    out1 = tmp_path / "repaired_1.litertlm"
    out2 = tmp_path / "repaired_2.litertlm"
    assert repair_rope_gpu.repair_litertlm(src_bundle, out1, source_date_epoch=1700000000) is True
    assert repair_rope_gpu.repair_litertlm(src_bundle, out2, source_date_epoch=1700000000) is True
    sha1 = hashlib.sha256(out1.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(out2.read_bytes()).hexdigest()
    assert sha1 == sha2, "Deterministic repair_litertlm with fixed SOURCE_DATE_EPOCH produced different SHA-256!"


def _iter_sections(mv: memoryview):
    header_end = struct.unpack_from("<Q", mv, 24)[0]
    meta = schema.LiteRTLMMetaData.GetRootAs(bytes(mv[32:header_end]), 0)
    sec_meta = meta.SectionMetadata()
    sections = {}
    for i in range(sec_meta.ObjectsLength()):
        obj = sec_meta.Objects(i)
        items = {}
        for j in range(obj.ItemsLength()):
            kv = obj.Items(j)
            k = kv.Key().decode("utf-8", errors="replace")
            if kv.ValueType() == schema.VData.StringValue:
                sv = schema.StringValue()
                sv.Init(kv.Value().Bytes, kv.Value().Pos)
                items[k] = sv.Value().decode("utf-8", errors="replace")
        sections[(obj.DataType(), items.get("model_type", ""))] = (obj.BeginOffset(), obj.EndOffset(), items)
    return sections


def _sha256_slice(mv: memoryview, start: int, end: int) -> str:
    h = hashlib.sha256()
    pos = start
    chunk = 16 * 1024 * 1024
    while pos < end:
        nxt = min(pos + chunk, end)
        h.update(mv[pos:nxt])
        pos = nxt
    return h.hexdigest()


@pytest.mark.skipif(not (SRC_MODEL.exists() and REPAIRED_MODEL.exists()), reason="Local Milestone 1 artifacts required")
def test_repaired_bundle_inlines_rope_and_preserves_all_weights_and_baseline_checksums(tmp_path: Path):
    # Verify immutable Milestone 1 baseline checksums file matches disk
    if CHECKSUMS_JSON.exists():
        manifest = json.loads(CHECKSUMS_JSON.read_text())
        assert manifest["source_artifact"]["size_bytes"] == SRC_MODEL.stat().st_size
        assert manifest["repaired_dense_gpu_baseline"]["size_bytes"] == REPAIRED_MODEL.stat().st_size

    with SRC_MODEL.open("rb") as sf, REPAIRED_MODEL.open("rb") as df:
        smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        dmm = mmap.mmap(df.fileno(), 0, access=mmap.ACCESS_READ)
        smv, dmv = memoryview(smm), memoryview(dmm)
        try:
            s_sec = _iter_sections(smv)
            d_sec = _iter_sections(dmv)
            assert set(s_sec.keys()) == set(d_sec.keys())

            # Every unchanged section (including all 3 TFLiteWeights sections & tokenizer) must be byte-identical.
            for key in s_sec:
                if key == (schema.AnySectionDataType.TFLiteModel, "tf_lite_prefill_decode"):
                    continue
                sb, se, sitems = s_sec[key]
                db, de, ditems = d_sec[key]
                assert (se - sb) == (de - db), f"Size mismatch on section {key}"
                assert _sha256_slice(smv, sb, se) == _sha256_slice(dmv, db, de), f"Byte mismatch on section {key}"
                if "prefer_activation_type" in sitems:
                    assert ditems.get("prefer_activation_type") == sitems["prefer_activation_type"]

            wb, we, _ = s_sec[(schema.AnySectionDataType.TFLiteWeights, "tf_lite_prefill_decode")]
            expected_rope_sha = _sha256_slice(smv, wb, wb + 8_388_608)

            db, de, _ = d_sec[(schema.AnySectionDataType.TFLiteModel, "tf_lite_prefill_decode")]
            sub = dmv[db:de]
            try:
                m = tfl.Model.GetRootAs(sub, 0)
                embed_opcodes = {
                    idx
                    for idx in range(m.OperatorCodesLength())
                    if (m.OperatorCodes(idx).BuiltinCode() or m.OperatorCodes(idx).DeprecatedBuiltinCode())
                    == tfl.BuiltinOperator.EMBEDDING_LOOKUP
                }
                found_rope = 0
                buf_indices = set()
                for sg_idx in range(m.SubgraphsLength()):
                    sg = m.Subgraphs(sg_idx)
                    for oi in range(sg.OperatorsLength()):
                        op = sg.Operators(oi)
                        if op.OpcodeIndex() not in embed_opcodes:
                            continue
                        w_tensor = sg.Tensors(op.Inputs(1))
                        assert w_tensor.Type() == tfl.TensorType.FLOAT32
                        assert w_tensor.ExternalBuffer() == 0
                        buf_idx = w_tensor.Buffer()
                        buf_indices.add(buf_idx)
                        buf_bytes = bytes(m.Buffers(buf_idx).DataAsNumpy().tobytes())
                        assert len(buf_bytes) == 8_388_608
                        assert hashlib.sha256(buf_bytes).hexdigest() == expected_rope_sha
                        found_rope += 1
                assert found_rope == 2
                assert len(buf_indices) == 1
            finally:
                sub.release()
        finally:
            smv.release()
            dmv.release()
            smm.close()
            dmm.close()

    # End-to-end idempotency on the real 3.47 GB repaired artifact (without copying 3.47 GB by passing same path)
    changed = repair_rope_gpu.repair_litertlm(REPAIRED_MODEL, REPAIRED_MODEL)
    assert changed is False
    with pytest.raises(RuntimeError, match="No externalized FLOAT32 EMBEDDING_LOOKUP"):
        repair_rope_gpu.repair_litertlm(REPAIRED_MODEL, tmp_path / "strict.litertlm", strict=True)
