#!/usr/bin/env python3
"""Milestone 1 surgical repair: inline externalized Float32 EMBEDDING_LOOKUP weights.

Takes an existing Unlimited-SVG .litertlm artifact (e.g. mlboydaisuke/Unlimited-SVG-LiteRT,
MIT License, Copyright (c) 2026 Baidu / DeepSeek) and moves ONLY the externalized Float32
RoPE table tensor(s) consumed by EMBEDDING_LOOKUP back inline into tf_lite_prefill_decode.

Preserves all weight bytes, tokenizer bytes, metadata, and upstream licenses verbatim.
Idempotent: if the source bundle already has zero externalized Float32 EMBEDDING_LOOKUP
weights, writes a clean byte-identical copy (unless --strict is passed).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import math
import mmap
import os
import shutil
import struct
import sys
import tempfile
import uuid
from pathlib import Path

import flatbuffers
import numpy as np
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import litertlm_builder
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import tflite_schema_py_generated as tfl


LITERTLM_MAGIC = b"LITERTLM"


@contextlib.contextmanager
def _source_date_epoch_env(source_date_epoch: int | None):
    if source_date_epoch is None:
        yield
        return
    prev = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = str(int(source_date_epoch))
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = prev


def _atomic_tmp_path(dst: Path) -> Path:
    return dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _read_sections(mv: memoryview) -> list[tuple[int, int, int, dict[str, str]]]:
    if len(mv) < 32 or bytes(mv[:8]) != LITERTLM_MAGIC:
        raise ValueError(f"Not a valid .litertlm file (magic={bytes(mv[:8])!r}).")
    header_end = struct.unpack_from("<Q", mv, 24)[0]
    if header_end <= 32 or header_end > len(mv):
        raise ValueError(f"Invalid .litertlm header_end={header_end} for file length {len(mv)}.")
    meta = schema.LiteRTLMMetaData.GetRootAs(bytes(mv[32:header_end]), 0)
    sec_meta = meta.SectionMetadata()
    if sec_meta is None:
        raise ValueError("Missing SectionMetadata in .litertlm header.")
    out = []
    for i in range(sec_meta.ObjectsLength()):
        obj = sec_meta.Objects(i)
        b, e = int(obj.BeginOffset()), int(obj.EndOffset())
        if b < 0 or e < b or e > len(mv):
            raise ValueError(f"Invalid section [{i}] byte range {b}..{e} (file len {len(mv)}).")
        items: dict[str, str] = {}
        for j in range(obj.ItemsLength()):
            kv = obj.Items(j)
            k = kv.Key().decode("utf-8", errors="replace")
            if kv.ValueType() == schema.VData.StringValue:
                sv = schema.StringValue()
                sv.Init(kv.Value().Bytes, kv.Value().Pos)
                items[k] = sv.Value().decode("utf-8", errors="replace")
        out.append((obj.DataType(), b, e, items))
    return out


def inline_float_embedding_lookup_weights(
    tflite_bytes: bytes,
    weights_mv: memoryview,
) -> tuple[bytes, int, list[str]]:
    """Moves externalized FLOAT32 EMBEDDING_LOOKUP weights inline into the TFLite FlatBuffer.

    Returns (repaired_bytes, unique_buffers_added, repaired_descriptions).
    If no externalized FLOAT32 EMBEDDING_LOOKUP weights exist, returns (tflite_bytes, 0, []).
    """
    if len(tflite_bytes) < 8 or tflite_bytes[4:8] != b"TFL3":
        raise ValueError("Input buffer is not a valid TFL3 FlatBuffer.")
    model = tfl.ModelT.InitFromPackedBuf(tflite_bytes, 0)
    # Materialize any appended TFLite buffers (e.g. FP16 blockwise scales) so they survive re-pack.
    ext_mod._materialize_appended_buffer_data(model, tflite_bytes)
    ext_mod._materialize_appended_custom_options(model, tflite_bytes)

    eb_by_id = {int(eb.id): eb for eb in (model.externalBuffers or [])}
    embed_opcode_indices = {
        idx
        for idx, oc in enumerate(model.operatorCodes or [])
        if ext_mod._builtin_code(oc) == tfl.BuiltinOperator.EMBEDDING_LOOKUP
    }

    # First pass: check if any repair is actually needed (preserves byte-identity when idempotent).
    candidates: list[tuple[int, int, int, object]] = []
    for sg_idx, sg in enumerate(model.subgraphs or []):
        for op in sg.operators or []:
            if op.opcodeIndex not in embed_opcode_indices:
                continue
            if op.inputs is None or len(op.inputs) < 2:
                continue
            weight_ti = int(op.inputs[1])
            if weight_ti < 0 or weight_ti >= len(sg.tensors or []):
                raise ValueError(f"Invalid EMBEDDING_LOOKUP weight tensor index {weight_ti} in sg{sg_idx}.")
            tensor = sg.tensors[weight_ti]
            ext_id = int(getattr(tensor, "externalBuffer", 0) or 0)
            if ext_id == 0:
                continue
            if tensor.type != tfl.TensorType.FLOAT32:
                continue
            if ext_id not in eb_by_id:
                raise ValueError(f"External buffer id {ext_id} referenced by sg{sg_idx}:t{weight_ti} not found.")
            candidates.append((sg_idx, weight_ti, ext_id, tensor))

    if not candidates:
        return tflite_bytes, 0, []

    # Convert existing non-empty buffers to np.ndarray so FlatBuffers uses the fast vector pack.
    for buf in model.buffers or []:
        if buf.data is not None and not isinstance(buf.data, np.ndarray):
            buf.data = np.frombuffer(bytes(buf.data), dtype=np.uint8)

    payload_to_buf_idx: dict[str, int] = {}
    removed_eb_ids: set[int] = set()
    repaired_names: list[str] = []

    for sg_idx, weight_ti, ext_id, tensor in candidates:
        eb = eb_by_id[ext_id]
        off = int(eb.offset)
        length = int(eb.length)
        if off < 0 or length <= 0 or off + length > len(weights_mv):
            raise ValueError(
                f"External buffer {ext_id} range [{off}, {off + length}) exceeds weights blob ({len(weights_mv)} B)."
            )
        packing = eb.packing.decode("utf-8", errors="replace") if isinstance(eb.packing, (bytes, bytearray)) else str(eb.packing or "")
        if packing not in ("", "unpacked"):
            raise ValueError(f"External buffer {ext_id} has unsupported packing {packing!r}; expected 'unpacked'.")
        shape = [int(d) for d in (tensor.shape if tensor.shape is not None else [])]
        if any(d <= 0 for d in shape):
            raise ValueError(f"Invalid non-positive shape {shape} for FLOAT32 tensor sg{sg_idx}:t{weight_ti}.")
        numel = math.prod(shape) if shape else 1
        expected_bytes = numel * 4  # FLOAT32 = 4 bytes/element
        if length != expected_bytes:
            raise ValueError(
                f"External buffer {ext_id} payload length {length} B != expected {expected_bytes} B "
                f"for FLOAT32 tensor shape {shape}."
            )
        raw = bytes(weights_mv[off : off + length])
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in payload_to_buf_idx:
            new_buf = tfl.BufferT()
            new_buf.data = np.frombuffer(raw, dtype=np.uint8).copy()
            model.buffers.append(new_buf)
            payload_to_buf_idx[digest] = len(model.buffers) - 1
        tensor.buffer = payload_to_buf_idx[digest]
        tensor.externalBuffer = 0
        removed_eb_ids.add(ext_id)
        tname = tensor.name.decode("utf-8", errors="replace") if isinstance(tensor.name, bytes) else str(tensor.name)
        repaired_names.append(f"sg{sg_idx}:t{weight_ti}:{tname} (ext_id={ext_id}, {length:,}B, sha256={digest[:12]})")

    # Count remaining references across ALL subgraphs before pruning any ExternalBuffer descriptor
    # so shared external buffers still referenced by another tensor are never left dangling.
    still_referenced_eb_ids = {
        int(getattr(t, "externalBuffer", 0) or 0)
        for sg in (model.subgraphs or [])
        for t in (sg.tensors or [])
        if int(getattr(t, "externalBuffer", 0) or 0) != 0
    }
    prunable_eb_ids = removed_eb_ids - still_referenced_eb_ids
    model.externalBuffers = [
        eb for eb in (model.externalBuffers or []) if int(eb.id) not in prunable_eb_ids
    ]

    builder = flatbuffers.Builder(1024 * 1024)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    return bytes(builder.Output()), len(payload_to_buf_idx), repaired_names


def repair_litertlm(
    src_path: Path,
    dst_path: Path,
    *,
    strict: bool = False,
    source_date_epoch: int | None = None,
) -> bool:
    """Repairs `src_path` into `dst_path`. Returns True if modified, False if already clean (no-op)."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source bundle not found: {src_path}")
    print(f"Source: {src_path} ({src_path.stat().st_size:,} bytes)")
    with src_path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(mm)
        pd_weights_slice = None
        try:
            sections = _read_sections(mv)
            pd_model_entry = None
            for dt, b, e, items in sections:
                if dt == schema.AnySectionDataType.TFLiteModel and items.get("model_type") == "tf_lite_prefill_decode":
                    pd_model_entry = (b, e, items)
                elif dt == schema.AnySectionDataType.TFLiteWeights and items.get("model_type") == "tf_lite_prefill_decode":
                    pd_weights_slice = mv[b:e]
            if pd_model_entry is None:
                raise ValueError("Missing TFLiteModel section for tf_lite_prefill_decode.")

            pd_b, pd_e, _ = pd_model_entry
            weights_view = pd_weights_slice if pd_weights_slice is not None else memoryview(b"")
            try:
                repaired_bytes, n_unique, repaired_names = inline_float_embedding_lookup_weights(
                    bytes(mv[pd_b:pd_e]), weights_view
                )
            finally:
                if pd_weights_slice is None:
                    weights_view.release()

            if n_unique == 0:
                if strict:
                    raise RuntimeError("No externalized FLOAT32 EMBEDDING_LOOKUP weight tensors found to repair.")
                print("Source bundle already has zero externalized FLOAT32 EMBEDDING_LOOKUP tensors (idempotent no-op).")
                if src_path.resolve() != dst_path.resolve():
                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_copy = _atomic_tmp_path(dst_path)
                    try:
                        shutil.copyfile(src_path, tmp_copy)
                        os.replace(tmp_copy, dst_path)
                    except BaseException:
                        tmp_copy.unlink(missing_ok=True)
                        raise
                    print(f"Copied unchanged bundle to: {dst_path}")
                return False

            print(
                f"Repaired tf_lite_prefill_decode: {(pd_e - pd_b)/1e6:.2f} MB -> {len(repaired_bytes)/1e6:.2f} MB "
                f"({n_unique} unique inline buffer(s)):"
            )
            for rn in repaired_names:
                print(f"  - {rn}")

            repaired_sha = hashlib.sha256(repaired_bytes).hexdigest()
            sec_sig = "|".join(
                f"{dt}:{e - b}:{items.get('model_type', '')}:{items.get('sha256', '')}"
                for dt, b, e, items in sections
            )
            det_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"unlimited-svg:repair_rope:{repaired_sha}:{sec_sig}"))

            with tempfile.TemporaryDirectory(prefix="repair_rope_") as tmp:
                tmp_dir = Path(tmp)
                builder = litertlm_builder.LitertLmFileBuilder()
                builder.add_system_metadata(
                    litertlm_builder.Metadata(
                        key="uuid",
                        value=det_uuid,
                        dtype=litertlm_builder.DType.STRING,
                    )
                )
                builder.add_system_metadata(
                    litertlm_builder.Metadata(
                        key="RepairedFrom",
                        value="mlboydaisuke/Unlimited-SVG-LiteRT (inlined RopeTable_rope for GPU delegation)",
                        dtype=litertlm_builder.DType.STRING,
                    )
                )

                for idx, (dt, b, e, items) in enumerate(sections):
                    mtype = items.get("model_type", "")
                    if dt == schema.AnySectionDataType.LlmMetadataProto:
                        meta_path = tmp_dir / "llm_metadata.pb"
                        meta_path.write_bytes(bytes(mv[b:e]))
                        builder.add_llm_metadata(str(meta_path))
                    elif dt == schema.AnySectionDataType.HF_Tokenizer_Zlib:
                        tok_path = tmp_dir / "tokenizer.zlib"
                        tok_path.write_bytes(bytes(mv[b:e]))
                        builder.add_hf_tokenizer(str(tok_path))
                    elif dt == schema.AnySectionDataType.TFLiteModel:
                        model_path = tmp_dir / f"{mtype or idx}.tflite"
                        if mtype == "tf_lite_prefill_decode":
                            model_path.write_bytes(repaired_bytes)
                        else:
                            model_path.write_bytes(bytes(mv[b:e]))
                        builder.add_tflite_model(
                            str(model_path),
                            model_type=mtype,
                            backend_constraint=items.get("backend_constraint"),
                            prefer_activation_type=items.get("prefer_activation_type"),
                        )
                    elif dt == schema.AnySectionDataType.TFLiteWeights:
                        w_path = tmp_dir / f"{mtype or idx}.weights"
                        with w_path.open("wb") as wf:
                            chunk = 32 * 1024 * 1024
                            pos = b
                            while pos < e:
                                nxt = min(pos + chunk, e)
                                wf.write(mv[pos:nxt])
                                pos = nxt
                        builder.add_tflite_weights(str(w_path), model_type=mtype)
                    else:
                        raise ValueError(f"Unexpected section type {dt} with items={items}")

                dst_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = _atomic_tmp_path(dst_path)
                try:
                    with _source_date_epoch_env(source_date_epoch):
                        with tmp_out.open("wb") as out_f:
                            builder.build(out_f, weights_in_model_graph=True)
                    os.replace(tmp_out, dst_path)
                except BaseException:
                    tmp_out.unlink(missing_ok=True)
                    raise
        finally:
            if pd_weights_slice is not None:
                pd_weights_slice.release()
            mv.release()
            mm.close()

    print(f"Wrote repaired bundle: {dst_path} ({dst_path.stat().st_size:,} bytes)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("artifacts/mlboydaisuke-unlimited-svg-litert/unlimited-svg.litertlm"),
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("artifacts/unlimited-svg-dense-gpu.litertlm"),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of performing an idempotent no-op if no externalized Float32 EMBEDDING_LOOKUP weights exist.",
    )
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=None,
        help="Fixed Unix timestamp for deterministic whole-file .litertlm output (also honors SOURCE_DATE_EPOCH env var).",
    )
    args = parser.parse_args()
    repair_litertlm(args.src, args.dst, strict=args.strict, source_date_epoch=args.source_date_epoch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
