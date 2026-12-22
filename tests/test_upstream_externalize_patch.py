"""Unit tests verifying `docs/upstream/externalize_tflite_flatbuffer.patch`.

Applies the patch to an isolated temporary copy of the installed
`litert_lm_builder.externalize_tflite_flatbuffer` module (without mutating `.venv`)
and tests the exact patched selector and `externalize()` behavior across synthetic
TFLite FlatBuffers.
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import shutil
import subprocess
import sys
from typing import Any, Iterator

import flatbuffers
import numpy as np
import pytest

from litert_lm_builder import externalize_tflite_flatbuffer as upstream_ext
from litert_lm_builder import tflite_schema_py_generated as schema

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCH_PATH = REPO_ROOT / "docs" / "upstream" / "externalize_tflite_flatbuffer.patch"
INSTALLED_EXT_PATH = pathlib.Path(inspect.getfile(upstream_ext))


@pytest.fixture(scope="module")
def patched_ext(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """Returns the installed externalizer module with the upstream patch applied in a temp dir."""
    assert PATCH_PATH.is_file(), f"Missing patch file: {PATCH_PATH}"
    work_dir = tmp_path_factory.mktemp("patched_externalize")
    patched_file = work_dir / "externalize_tflite_flatbuffer.py"
    shutil.copyfile(INSTALLED_EXT_PATH, patched_file)

    proc = subprocess.run(
        ["patch", "--fuzz=0", str(patched_file)],
        input=PATCH_PATH.read_bytes(),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"patch failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout.decode(errors='replace')}\n"
        f"stderr: {proc.stderr.decode(errors='replace')}"
    )

    mod_name = "patched_externalize_tflite_flatbuffer"
    spec = importlib.util.spec_from_file_location(mod_name, patched_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(mod_name, None)


def _pack_model(model: schema.ModelT) -> bytes:
    builder = flatbuffers.Builder(1024)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    return bytes(builder.Output())


class _SyntheticModelBuilder:
    """Lightweight helper for constructing multi-subgraph TFLite `ModelT` FlatBuffers."""

    def __init__(self) -> None:
        self.model = schema.ModelT()
        self.model.version = 3
        self.model.operatorCodes = []
        self.model.subgraphs = []
        empty_buf = schema.BufferT()
        self.model.buffers = [empty_buf]
        self._opcode_map: dict[int, int] = {}

    def add_buffer(self, data: bytes | np.ndarray) -> int:
        buf = schema.BufferT()
        if isinstance(data, np.ndarray):
            buf.data = data.view(np.uint8).reshape(-1).copy()
        else:
            buf.data = np.frombuffer(data, dtype=np.uint8).copy()
        self.model.buffers.append(buf)
        return len(self.model.buffers) - 1

    def opcode_index(self, builtin_code: int) -> int:
        if builtin_code not in self._opcode_map:
            oc = schema.OperatorCodeT()
            oc.builtinCode = builtin_code
            oc.deprecatedBuiltinCode = builtin_code if builtin_code < 127 else 127
            oc.version = 1
            self.model.operatorCodes.append(oc)
            self._opcode_map[builtin_code] = len(self.model.operatorCodes) - 1
        return self._opcode_map[builtin_code]

    def add_subgraph(self, name: str) -> tuple[int, schema.SubGraphT]:
        sg = schema.SubGraphT()
        sg.name = name
        sg.tensors = []
        sg.inputs = []
        sg.outputs = []
        sg.operators = []
        self.model.subgraphs.append(sg)
        return len(self.model.subgraphs) - 1, sg

    def add_tensor(
        self,
        sg: schema.SubGraphT,
        name: str,
        shape: list[int],
        tensor_type: int,
        buffer_idx: int = 0,
        *,
        is_variable: bool = False,
        external_buffer: int = 0,
    ) -> int:
        t = schema.TensorT()
        t.name = name
        t.shape = list(shape)
        t.type = tensor_type
        t.buffer = buffer_idx
        t.isVariable = is_variable
        t.externalBuffer = external_buffer
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def add_op(
        self,
        sg: schema.SubGraphT,
        builtin_code: int,
        inputs: list[int],
        outputs: list[int],
        *,
        depth_multiplier: int | None = None,
    ) -> None:
        op = schema.OperatorT()
        op.opcodeIndex = self.opcode_index(builtin_code)
        op.inputs = list(inputs)
        op.outputs = list(outputs)
        if depth_multiplier is not None:
            opts = schema.DepthwiseConv2DOptionsT()
            opts.depthMultiplier = depth_multiplier
            op.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
            op.builtinOptions = opts
        sg.operators.append(op)


def _tensor_by_name(model: schema.ModelT, sg_idx: int, name: str) -> schema.TensorT:
    for t in model.subgraphs[sg_idx].tensors:
        tname = t.name.decode("utf-8") if isinstance(t.name, bytes) else t.name
        if tname == name:
            return t
    raise KeyError(f"Tensor {name!r} not found in subgraph {sg_idx}")


def test_patch_applies_cleanly_dry_run_and_exposes_new_api(patched_ext: Any) -> None:
    """Dry-runs the patch directly against the installed file (no mutation) and checks API."""
    dry_run = subprocess.run(
        ["patch", "--dry-run", "--fuzz=0", str(INSTALLED_EXT_PATH)],
        input=PATCH_PATH.read_bytes(),
        capture_output=True,
        check=False,
    )
    assert dry_run.returncode == 0, dry_run.stdout.decode() + dry_run.stderr.decode()
    assert patched_ext._DEFAULT_MAX_INLINE_FLOAT_EMBEDDING_BYTES == 64 * 1024 * 1024

    sig_sel = inspect.signature(patched_ext._shareable_weight_tensor_indices)
    assert sig_sel.parameters["externalize_float_embedding_lookup"].default is False
    assert (
        sig_sel.parameters["max_inline_float_embedding_bytes"].default
        == 64 * 1024 * 1024
    )

    sig_ext = inspect.signature(patched_ext.externalize)
    assert sig_ext.parameters["externalize_float_embedding_lookup"].default is False
    assert (
        sig_ext.parameters["max_inline_float_embedding_bytes"].default
        == 64 * 1024 * 1024
    )


def test_small_fp32_embedding_lookup_rope_stays_inline(
    patched_ext: Any, tmp_path: pathlib.Path
) -> None:
    """(a) Small untied FP32 EMBEDDING_LOOKUP (e.g. RoPE table) stays inline while FC externalizes."""
    mb = _SyntheticModelBuilder()
    _, sg = mb.add_subgraph("decode")

    idx_t = mb.add_tensor(sg, "pos_ids", [4], schema.TensorType.INT32)
    sg.inputs.append(idx_t)

    # Small untied FP32 RoPE table: [512, 64] = 32,768 elements (> 256), 128 KiB (<= 64 MiB).
    rope_data = np.linspace(-1.0, 1.0, 512 * 64, dtype=np.float32)
    rope_buf = mb.add_buffer(rope_data)
    rope_t = mb.add_tensor(sg, "rope_table_fp32", [512, 64], schema.TensorType.FLOAT32, rope_buf)
    emb_out = mb.add_tensor(sg, "rope_out", [4, 64], schema.TensorType.FLOAT32)
    mb.add_op(sg, schema.BuiltinOperator.EMBEDDING_LOOKUP, [idx_t, rope_t], [emb_out])

    # Companion FULLY_CONNECTED weight: [64, 64] = 4,096 elements (> 256) -> must externalize.
    fc_data = np.ones((64, 64), dtype=np.float32) * 0.25
    fc_buf = mb.add_buffer(fc_data)
    fc_w = mb.add_tensor(sg, "fc_weight", [64, 64], schema.TensorType.FLOAT32, fc_buf)
    fc_out = mb.add_tensor(sg, "fc_out", [4, 64], schema.TensorType.FLOAT32)
    mb.add_op(sg, schema.BuiltinOperator.FULLY_CONNECTED, [emb_out, fc_w], [fc_out])
    sg.outputs.append(fc_out)

    # Also check an 8 MiB RoPE table [8192, 256] directly via selector (without allocating 8 MiB).
    rope_8m_t = mb.add_tensor(sg, "rope_8m", [8192, 256], schema.TensorType.FLOAT32, 0)
    rope_8m_out = mb.add_tensor(sg, "rope_8m_out", [4, 256], schema.TensorType.FLOAT32)
    mb.add_op(sg, schema.BuiltinOperator.EMBEDDING_LOOKUP, [idx_t, rope_8m_t], [rope_8m_out])

    selected = patched_ext._shareable_weight_tensor_indices(mb.model)
    assert (0, rope_t) not in selected
    assert (0, rope_8m_t) not in selected
    assert (0, fc_w) in selected

    # Full externalize() round-trip on disk.
    in_model = tmp_path / "rope_and_fc.tflite"
    in_model.write_bytes(_pack_model(mb.model))
    out_dir = tmp_path / "ext"
    patched_ext.externalize(
        input_model=in_model,
        output_dir=out_dir,
        group_name="tflite_weights",
        num_elements_threshold=256,
    )

    out_fb = schema.ModelT.InitFromPackedBuf((out_dir / "model.tflite").read_bytes(), 0)
    out_rope = _tensor_by_name(out_fb, 0, "rope_table_fp32")
    out_fc = _tensor_by_name(out_fb, 0, "fc_weight")

    assert int(out_rope.externalBuffer) == 0
    assert int(out_rope.buffer) > 0
    np.testing.assert_array_equal(
        np.frombuffer(bytes(out_fb.buffers[out_rope.buffer].data), dtype=np.float32),
        rope_data,
    )
    assert int(out_fc.externalBuffer) != 0
    assert int(out_fc.buffer) == 0
    assert (out_dir / "tflite_weights").stat().st_size == fc_data.nbytes


@pytest.mark.parametrize(
    ("type_name", "payload_bytes"),
    [
        ("INT2", 512 * 8 // 4),   # 4,096 elements (> 256), packed 2-bit
        ("INT4", 512 * 8 // 2),   # 4,096 elements (> 256), packed 4-bit
        ("INT8", 512 * 8),        # 4,096 elements (> 256), 1 byte/elem
        ("FLOAT16", 512 * 8 * 2), # Not inlined (ML Drift GPU rejects inline FP16 too)
    ],
)
def test_non_fp32_embedding_lookup_still_externalizes(
    patched_ext: Any,
    tmp_path: pathlib.Path,
    type_name: str,
    payload_bytes: int,
) -> None:
    """(b) Quantized {INT2, INT4, INT8} (and FLOAT16) EMBEDDING_LOOKUP still externalizes."""
    mb = _SyntheticModelBuilder()
    _, sg = mb.add_subgraph("embedder")

    idx_t = mb.add_tensor(sg, "tokens", [4], schema.TensorType.INT32)
    sg.inputs.append(idx_t)

    tensor_type = int(getattr(schema.TensorType, type_name))
    raw = bytes((i % 251) + 1 for i in range(payload_bytes))
    buf_idx = mb.add_buffer(raw)
    w_t = mb.add_tensor(sg, f"emb_{type_name.lower()}", [512, 8], tensor_type, buf_idx)
    out_t = mb.add_tensor(sg, "emb_out", [4, 8], schema.TensorType.FLOAT32)
    mb.add_op(sg, schema.BuiltinOperator.EMBEDDING_LOOKUP, [idx_t, w_t], [out_t])
    sg.outputs.append(out_t)

    assert (0, w_t) in patched_ext._shareable_weight_tensor_indices(mb.model)

    in_model = tmp_path / f"emb_{type_name.lower()}.tflite"
    in_model.write_bytes(_pack_model(mb.model))
    out_dir = tmp_path / f"ext_{type_name.lower()}"
    patched_ext.externalize(
        input_model=in_model,
        output_dir=out_dir,
        group_name="tflite_weights",
        num_elements_threshold=256,
    )

    out_fb = schema.ModelT.InitFromPackedBuf((out_dir / "model.tflite").read_bytes(), 0)
    out_w = _tensor_by_name(out_fb, 0, f"emb_{type_name.lower()}")
    assert int(out_w.externalBuffer) != 0
    assert int(out_w.buffer) == 0
    assert (out_dir / "tflite_weights").read_bytes() == raw


def test_tied_fp32_embedding_and_fc_weight_still_externalizes(
    patched_ext: Any, tmp_path: pathlib.Path
) -> None:
    """(c1) FP32 weight tied between EMBEDDING_LOOKUP and FULLY_CONNECTED still externalizes."""
    # Case 1: Same tensor index in the same subgraph (small: 64 KiB <= 64 MiB).
    mb_same = _SyntheticModelBuilder()
    _, sg = mb_same.add_subgraph("tied_same_tensor")
    tok_t = mb_same.add_tensor(sg, "tokens", [4], schema.TensorType.INT32)
    sg.inputs.append(tok_t)

    tied_data = np.arange(1024 * 16, dtype=np.float32) * 0.01
    tied_buf = mb_same.add_buffer(tied_data)
    tied_w = mb_same.add_tensor(sg, "tied_vocab_fp32", [1024, 16], schema.TensorType.FLOAT32, tied_buf)
    hidden = mb_same.add_tensor(sg, "hidden", [4, 16], schema.TensorType.FLOAT32)
    logits = mb_same.add_tensor(sg, "logits", [4, 1024], schema.TensorType.FLOAT32)
    mb_same.add_op(sg, schema.BuiltinOperator.EMBEDDING_LOOKUP, [tok_t, tied_w], [hidden])
    mb_same.add_op(sg, schema.BuiltinOperator.FULLY_CONNECTED, [hidden, tied_w], [logits])
    sg.outputs.append(logits)

    assert (0, tied_w) in patched_ext._shareable_weight_tensor_indices(mb_same.model)

    in_same = tmp_path / "tied_same.tflite"
    in_same.write_bytes(_pack_model(mb_same.model))
    out_same = tmp_path / "ext_tied_same"
    patched_ext.externalize(in_same, out_same, "tflite_weights", num_elements_threshold=256)
    fb_same = schema.ModelT.InitFromPackedBuf((out_same / "model.tflite").read_bytes(), 0)
    assert int(_tensor_by_name(fb_same, 0, "tied_vocab_fp32").externalBuffer) != 0

    # Case 2: Different tensor objects across subgraphs sharing the SAME underlying buffer index.
    mb_xsg = _SyntheticModelBuilder()
    shared_buf = mb_xsg.add_buffer(tied_data)

    _, sg0 = mb_xsg.add_subgraph("prefill")
    tok0 = mb_xsg.add_tensor(sg0, "tokens", [4], schema.TensorType.INT32)
    sg0.inputs.append(tok0)
    w_emb = mb_xsg.add_tensor(sg0, "emb_weight", [1024, 16], schema.TensorType.FLOAT32, shared_buf)
    h0 = mb_xsg.add_tensor(sg0, "h0", [4, 16], schema.TensorType.FLOAT32)
    mb_xsg.add_op(sg0, schema.BuiltinOperator.EMBEDDING_LOOKUP, [tok0, w_emb], [h0])
    sg0.outputs.append(h0)

    _, sg1 = mb_xsg.add_subgraph("decode")
    h1 = mb_xsg.add_tensor(sg1, "h1", [1, 16], schema.TensorType.FLOAT32)
    sg1.inputs.append(h1)
    w_head = mb_xsg.add_tensor(sg1, "lm_head_weight", [1024, 16], schema.TensorType.FLOAT32, shared_buf)
    logits1 = mb_xsg.add_tensor(sg1, "logits1", [1, 1024], schema.TensorType.FLOAT32)
    mb_xsg.add_op(sg1, schema.BuiltinOperator.FULLY_CONNECTED, [h1, w_head], [logits1])
    sg1.outputs.append(logits1)

    selected_xsg = patched_ext._shareable_weight_tensor_indices(mb_xsg.model)
    assert (0, w_emb) in selected_xsg
    assert (1, w_head) in selected_xsg

    in_xsg = tmp_path / "tied_xsg.tflite"
    in_xsg.write_bytes(_pack_model(mb_xsg.model))
    out_xsg = tmp_path / "ext_tied_xsg"
    patched_ext.externalize(in_xsg, out_xsg, "tflite_weights", num_elements_threshold=256)
    fb_xsg = schema.ModelT.InitFromPackedBuf((out_xsg / "model.tflite").read_bytes(), 0)
    t_emb = _tensor_by_name(fb_xsg, 0, "emb_weight")
    t_head = _tensor_by_name(fb_xsg, 1, "lm_head_weight")
    assert int(t_emb.externalBuffer) != 0
    assert int(t_head.externalBuffer) != 0
    # Deduplicated: single copy in tflite_weights!
    assert (out_xsg / "tflite_weights").stat().st_size == tied_data.nbytes


def test_huge_fp32_embedder_and_explicit_opt_in_externalize(
    patched_ext: Any, tmp_path: pathlib.Path
) -> None:
    """(c2) Huge > 64 MiB FP32 embedders and opt-in callers externalize without breaking redirect."""
    # Shape-only check for a 1 GiB (256K x 1024) FP32 CPU embedder (> 64 MiB default cap).
    mb_huge = _SyntheticModelBuilder()
    _, sg_h = mb_huge.add_subgraph("cpu_embedder")
    tok_h = mb_huge.add_tensor(sg_h, "tokens", [1], schema.TensorType.INT32)
    sg_h.inputs.append(tok_h)
    huge_w = mb_huge.add_tensor(sg_h, "vocab_256k_fp32", [262144, 1024], schema.TensorType.FLOAT32, 0)
    out_h = mb_huge.add_tensor(sg_h, "emb", [1, 1024], schema.TensorType.FLOAT32)
    mb_huge.add_op(sg_h, schema.BuiltinOperator.EMBEDDING_LOOKUP, [tok_h, huge_w], [out_h])
    assert (0, huge_w) in patched_ext._shareable_weight_tensor_indices(mb_huge.model)

    # Exact byte-size boundary test on disk with custom cap = 4096 bytes.
    mb_cap = _SyntheticModelBuilder()
    _, sg_c = mb_cap.add_subgraph("cap_boundary")
    tok_c = mb_cap.add_tensor(sg_c, "tokens", [1], schema.TensorType.INT32)
    sg_c.inputs.append(tok_c)

    at_cap = np.ones((1024, 1), dtype=np.float32)       # 4,096 B == cap -> stays inline
    over_cap = np.ones((1025, 1), dtype=np.float32) * 2 # 4,100 B > cap  -> externalizes
    w_at = mb_cap.add_tensor(sg_c, "at_cap_fp32", [1024, 1], schema.TensorType.FLOAT32, mb_cap.add_buffer(at_cap))
    w_over = mb_cap.add_tensor(sg_c, "over_cap_fp32", [1025, 1], schema.TensorType.FLOAT32, mb_cap.add_buffer(over_cap))
    o1 = mb_cap.add_tensor(sg_c, "o1", [1, 1], schema.TensorType.FLOAT32)
    o2 = mb_cap.add_tensor(sg_c, "o2", [1, 1], schema.TensorType.FLOAT32)
    mb_cap.add_op(sg_c, schema.BuiltinOperator.EMBEDDING_LOOKUP, [tok_c, w_at], [o1])
    mb_cap.add_op(sg_c, schema.BuiltinOperator.EMBEDDING_LOOKUP, [tok_c, w_over], [o2])

    in_cap = tmp_path / "cap_boundary.tflite"
    in_cap.write_bytes(_pack_model(mb_cap.model))
    out_cap = tmp_path / "ext_cap"
    patched_ext.externalize(
        in_cap,
        out_cap,
        "tflite_weights",
        num_elements_threshold=256,
        max_inline_float_embedding_bytes=4096,
    )
    fb_cap = schema.ModelT.InitFromPackedBuf((out_cap / "model.tflite").read_bytes(), 0)
    assert int(_tensor_by_name(fb_cap, 0, "at_cap_fp32").externalBuffer) == 0
    assert int(_tensor_by_name(fb_cap, 0, "over_cap_fp32").externalBuffer) != 0

    # Explicit opt-in `externalize_float_embedding_lookup=True` externalizes BOTH and supports redirect.
    out_opt_in = tmp_path / "ext_opt_in"
    patched_ext.externalize(
        in_cap,
        out_opt_in,
        "tflite_weights",
        num_elements_threshold=256,
        externalize_float_embedding_lookup=True,
    )
    fb_opt = schema.ModelT.InitFromPackedBuf((out_opt_in / "model.tflite").read_bytes(), 0)
    assert int(_tensor_by_name(fb_opt, 0, "at_cap_fp32").externalBuffer) != 0
    assert int(_tensor_by_name(fb_opt, 0, "over_cap_fp32").externalBuffer) != 0

    digests = patched_ext.collect_external_weight_digests(
        out_opt_in / "model.tflite", out_opt_in / "tflite_weights", "tflite_weights"
    )
    assert len(digests) == 2
    redirects = {
        digest: ("tflite_weights:tf_lite_embedder", off, length)
        for digest, (off, length) in digests.items()
    }
    redir_res = patched_ext.redirect_external_weights(
        out_opt_in / "model.tflite",
        out_opt_in / "tflite_weights",
        tmp_path / "redirected",
        "tflite_weights",
        redirects,
    )
    assert redir_res.redirected_buffers == 2
    assert (tmp_path / "redirected" / "tflite_weights").stat().st_size == 0


def test_num_elements_threshold_256_preserved(
    patched_ext: Any, tmp_path: pathlib.Path
) -> None:
    """(d) `<= 256`-element threshold stays inline; 257 elements externalizes."""
    mb = _SyntheticModelBuilder()
    _, sg = mb.add_subgraph("threshold")
    idx_t = mb.add_tensor(sg, "idx", [1], schema.TensorType.INT32)
    x_t = mb.add_tensor(sg, "x", [1, 1], schema.TensorType.FLOAT32)
    sg.inputs.extend([idx_t, x_t])

    # INT8 EMBEDDING_LOOKUP: 256 elements (inline) vs 257 elements (external).
    e256 = mb.add_tensor(sg, "emb_i8_256", [256, 1], schema.TensorType.INT8, mb.add_buffer(bytes([1] * 256)))
    e257 = mb.add_tensor(sg, "emb_i8_257", [257, 1], schema.TensorType.INT8, mb.add_buffer(bytes([2] * 257)))
    # FULLY_CONNECTED: 256 elements (inline) vs 257 elements (external).
    fc256 = mb.add_tensor(sg, "fc_256", [256, 1], schema.TensorType.FLOAT32, mb.add_buffer(np.ones(256, np.float32)))
    fc257 = mb.add_tensor(sg, "fc_257", [257, 1], schema.TensorType.FLOAT32, mb.add_buffer(np.ones(257, np.float32)))
    # Opt-in FP32 EMBEDDING_LOOKUP: 256 elements must still stay inline even with opt-in=True.
    f256 = mb.add_tensor(sg, "emb_f32_256", [256, 1], schema.TensorType.FLOAT32, mb.add_buffer(np.ones(256, np.float32)))

    for name, op_code, inp0, w_t in [
        ("o_e256", schema.BuiltinOperator.EMBEDDING_LOOKUP, idx_t, e256),
        ("o_e257", schema.BuiltinOperator.EMBEDDING_LOOKUP, idx_t, e257),
        ("o_fc256", schema.BuiltinOperator.FULLY_CONNECTED, x_t, fc256),
        ("o_fc257", schema.BuiltinOperator.FULLY_CONNECTED, x_t, fc257),
        ("o_f256", schema.BuiltinOperator.EMBEDDING_LOOKUP, idx_t, f256),
    ]:
        out_t = mb.add_tensor(sg, name, [1, 1], schema.TensorType.FLOAT32)
        mb.add_op(sg, op_code, [inp0, w_t], [out_t])

    in_path = tmp_path / "threshold.tflite"
    in_path.write_bytes(_pack_model(mb.model))

    # Default mode
    out_def = tmp_path / "ext_def"
    patched_ext.externalize(in_path, out_def, "tflite_weights", num_elements_threshold=256)
    fb_def = schema.ModelT.InitFromPackedBuf((out_def / "model.tflite").read_bytes(), 0)
    assert int(_tensor_by_name(fb_def, 0, "emb_i8_256").externalBuffer) == 0
    assert int(_tensor_by_name(fb_def, 0, "emb_i8_257").externalBuffer) != 0
    assert int(_tensor_by_name(fb_def, 0, "fc_256").externalBuffer) == 0
    assert int(_tensor_by_name(fb_def, 0, "fc_257").externalBuffer) != 0
    assert int(_tensor_by_name(fb_def, 0, "emb_f32_256").externalBuffer) == 0

    # Opt-in mode: 256-element FP32 table STILL stays inline because <= threshold.
    out_opt = tmp_path / "ext_opt"
    patched_ext.externalize(
        in_path,
        out_opt,
        "tflite_weights",
        num_elements_threshold=256,
        externalize_float_embedding_lookup=True,
    )
    fb_opt = schema.ModelT.InitFromPackedBuf((out_opt / "model.tflite").read_bytes(), 0)
    assert int(_tensor_by_name(fb_opt, 0, "emb_f32_256").externalBuffer) == 0


def test_multi_subgraph_and_unaffected_fc_conv_depthwise(
    patched_ext: Any, tmp_path: pathlib.Path
) -> None:
    """(e) Multi-subgraph RoPE stays inline; FC, CONV_2D, DEPTHWISE_CONV_2D behave identically."""
    mb = _SyntheticModelBuilder()
    rope_buf = mb.add_buffer(np.linspace(-0.5, 0.5, 512 * 16, dtype=np.float32))
    fc_buf = mb.add_buffer(np.ones((32, 32), dtype=np.float32) * 0.5)
    bias_buf = mb.add_buffer(np.ones((300,), dtype=np.float32) * 0.1)  # > 256 elems, bias stays inline
    conv_buf = mb.add_buffer(np.ones((16, 3, 3, 4), dtype=np.float32))
    dw1_buf = mb.add_buffer(np.ones((1, 3, 3, 32), dtype=np.float32))  # 288 > 256, dm=1 -> external
    dw2_buf = mb.add_buffer(np.ones((1, 3, 3, 32), dtype=np.float32))  # 288 > 256, dm=2 -> inline
    var_buf = mb.add_buffer(np.ones((32, 32), dtype=np.float32))

    # Subgraph 0 (prefill)
    _, sg0 = mb.add_subgraph("prefill")
    p0 = mb.add_tensor(sg0, "pos", [4], schema.TensorType.INT32)
    x0 = mb.add_tensor(sg0, "x", [1, 8, 8, 4], schema.TensorType.FLOAT32)
    x_fc0 = mb.add_tensor(sg0, "x_fc", [4, 32], schema.TensorType.FLOAT32)
    sg0.inputs.extend([p0, x0, x_fc0])

    rope0 = mb.add_tensor(sg0, "rope_sg0", [512, 16], schema.TensorType.FLOAT32, rope_buf)
    mb.add_op(sg0, schema.BuiltinOperator.EMBEDDING_LOOKUP, [p0, rope0], [mb.add_tensor(sg0, "r0", [4, 16], schema.TensorType.FLOAT32)])

    fc0 = mb.add_tensor(sg0, "fc_sg0", [32, 32], schema.TensorType.FLOAT32, fc_buf)
    bias0 = mb.add_tensor(sg0, "fc_bias", [300], schema.TensorType.FLOAT32, bias_buf)
    mb.add_op(sg0, schema.BuiltinOperator.FULLY_CONNECTED, [x_fc0, fc0, bias0], [mb.add_tensor(sg0, "f0", [4, 32], schema.TensorType.FLOAT32)])

    var_w = mb.add_tensor(sg0, "var_fc_w", [32, 32], schema.TensorType.FLOAT32, var_buf, is_variable=True)
    mb.add_op(sg0, schema.BuiltinOperator.FULLY_CONNECTED, [x_fc0, var_w], [mb.add_tensor(sg0, "v0", [4, 32], schema.TensorType.FLOAT32)])

    conv_w = mb.add_tensor(sg0, "conv_w", [16, 3, 3, 4], schema.TensorType.FLOAT32, conv_buf)
    mb.add_op(sg0, schema.BuiltinOperator.CONV_2D, [x0, conv_w], [mb.add_tensor(sg0, "c0", [1, 8, 8, 16], schema.TensorType.FLOAT32)])

    dw1_w = mb.add_tensor(sg0, "dw_dm1", [1, 3, 3, 32], schema.TensorType.FLOAT32, dw1_buf)
    dw2_w = mb.add_tensor(sg0, "dw_dm2", [1, 3, 3, 32], schema.TensorType.FLOAT32, dw2_buf)
    mb.add_op(sg0, schema.BuiltinOperator.DEPTHWISE_CONV_2D, [x0, dw1_w], [mb.add_tensor(sg0, "d1", [1, 8, 8, 32], schema.TensorType.FLOAT32)], depth_multiplier=1)
    mb.add_op(sg0, schema.BuiltinOperator.DEPTHWISE_CONV_2D, [x0, dw2_w], [mb.add_tensor(sg0, "d2", [1, 8, 8, 32], schema.TensorType.FLOAT32)], depth_multiplier=2)

    # Subgraph 1 (decode) sharing the same untied RoPE buffer and FC buffer.
    _, sg1 = mb.add_subgraph("decode")
    p1 = mb.add_tensor(sg1, "pos", [1], schema.TensorType.INT32)
    x_fc1 = mb.add_tensor(sg1, "x_fc", [1, 32], schema.TensorType.FLOAT32)
    sg1.inputs.extend([p1, x_fc1])
    rope1 = mb.add_tensor(sg1, "rope_sg1", [512, 16], schema.TensorType.FLOAT32, rope_buf)
    mb.add_op(sg1, schema.BuiltinOperator.EMBEDDING_LOOKUP, [p1, rope1], [mb.add_tensor(sg1, "r1", [1, 16], schema.TensorType.FLOAT32)])
    fc1 = mb.add_tensor(sg1, "fc_sg1", [32, 32], schema.TensorType.FLOAT32, fc_buf)
    mb.add_op(sg1, schema.BuiltinOperator.FULLY_CONNECTED, [x_fc1, fc1], [mb.add_tensor(sg1, "f1", [1, 32], schema.TensorType.FLOAT32)])

    in_path = tmp_path / "multi_sg.tflite"
    in_path.write_bytes(_pack_model(mb.model))
    out_dir = tmp_path / "ext_multi"
    patched_ext.externalize(in_path, out_dir, "tflite_weights", num_elements_threshold=256)

    fb = schema.ModelT.InitFromPackedBuf((out_dir / "model.tflite").read_bytes(), 0)
    # Both RoPE copies stay inline!
    assert int(_tensor_by_name(fb, 0, "rope_sg0").externalBuffer) == 0
    assert int(_tensor_by_name(fb, 1, "rope_sg1").externalBuffer) == 0
    # Unaffected ops behave identically to upstream!
    assert int(_tensor_by_name(fb, 0, "fc_sg0").externalBuffer) != 0
    assert int(_tensor_by_name(fb, 1, "fc_sg1").externalBuffer) != 0
    assert int(_tensor_by_name(fb, 0, "conv_w").externalBuffer) != 0
    assert int(_tensor_by_name(fb, 0, "dw_dm1").externalBuffer) != 0
    assert int(_tensor_by_name(fb, 0, "dw_dm2").externalBuffer) == 0
    assert int(_tensor_by_name(fb, 0, "fc_bias").externalBuffer) == 0
    assert int(_tensor_by_name(fb, 0, "var_fc_w").externalBuffer) == 0
