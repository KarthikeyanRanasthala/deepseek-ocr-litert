#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic metadata-only `.litertlm` Jinja prompt template patcher.

Updates ONLY Section 0 (`LlmMetadataProto`'s `jinja_prompt_template`), Section 0's
header `endOffset`/`sha256`, and optionally `system_metadata["uuid"]` inside the
first 32 KiB header + metadata slot (`[0, sec1_begin)`).

Every payload section from `sec1_begin` (`32,768`) to EOF — `HF_Tokenizer_Zlib`,
all `TFLiteModel` graphs, and all `TFLiteWeights` — stays **100% bit-for-bit identical**
and total file size stays unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import flatbuffers
from litert_lm_builder import litertlm_builder, litertlm_core, litertlm_peek
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder.runtime.proto import llm_metadata_pb2

from deepseek_ocr_litert.vision_export import build_deepseek_ocr_jinja_template


_KVP_DTYPE_MAP: dict[str, litertlm_builder.DType] = {
    "UInt8": litertlm_builder.DType.UINT8,
    "Int8": litertlm_builder.DType.INT8,
    "UInt16": litertlm_builder.DType.UINT16,
    "Int16": litertlm_builder.DType.INT16,
    "UInt32": litertlm_builder.DType.UINT32,
    "Int32": litertlm_builder.DType.INT32,
    "UInt64": litertlm_builder.DType.UINT64,
    "Int64": litertlm_builder.DType.INT64,
    "Float32": litertlm_builder.DType.FLOAT32,
    "Double": litertlm_builder.DType.DOUBLE,
    "Bool": litertlm_builder.DType.BOOL,
    "String": litertlm_builder.DType.STRING,
}

_STREAM_CHUNK = 8 * 1024 * 1024


def _sha256_range(path: Path, start: int = 0, end: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(start)
        remaining = None if end is None else (end - start)
        while True:
            to_read = _STREAM_CHUNK if remaining is None else min(_STREAM_CHUNK, remaining)
            if to_read == 0:
                break
            chunk = f.read(to_read)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def _clone_or_copy(src: Path, dst: Path) -> None:
    """Clones `src` -> `dst` using macOS APFS CoW when available, else streaming copy."""
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if res.returncode == 0:
            dst.chmod(0o644)
            return
    shutil.copyfile(src, dst)
    dst.chmod(0o644)


def patch_litertlm_jinja(
    src_path: Path,
    dst_path: Path,
    *,
    image_separator: str,
    new_uuid: str | None = None,
    preserve_uuid: bool = False,
    uuid_namespace_tag: str = "litertlm-jinja-patch",
    save_orig_header_path: Path | None = None,
    verify_tail: bool = True,
    readonly_output: bool = False,
) -> dict[str, Any]:
    """Patches `LlmMetadata.jinja_prompt_template` inside a `.litertlm` container.

    Guarantees:
    - Exact total file size is preserved.
    - Every field of `LlmMetadata` other than `jinja_prompt_template` is preserved.
    - Every section after `LlmMetadataProto` (`[slot_end:]`, typically `[32768:]`) is
      byte-for-byte identical to `src_path`.
    - Atomic replacement via temporary sibling file (`os.replace`) so partial writes
      never corrupt `dst_path`.
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source .litertlm not found: {src_path}")
    if new_uuid is not None and preserve_uuid:
        raise ValueError("Cannot specify both new_uuid and preserve_uuid=True")

    target_template = build_deepseek_ocr_jinja_template(image_separator=image_separator)
    orig_size = src_path.stat().st_size

    with src_path.open("rb") as f:
        magic = f.read(8)
        if magic != litertlm_core.HEADER_MAGIC_BYTES:
            raise ValueError(f"Invalid .litertlm magic in {src_path}: {magic!r}")
        ver_bytes = f.read(12)
        f.seek(litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET)
        hdr_end = struct.unpack("<Q", f.read(8))[0]
        if hdr_end <= litertlm_core.HEADER_BEGIN_BYTE_OFFSET:
            raise ValueError(f"Invalid header_end_offset={hdr_end} in {src_path}")
        f.seek(litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
        hdr_bytes = f.read(hdr_end - litertlm_core.HEADER_BEGIN_BYTE_OFFSET)

        root = schema.LiteRTLMMetaData.GetRootAs(hdr_bytes, 0)
        secs = root.SectionMetadata()
        if secs is None or secs.ObjectsLength() < 1:
            raise ValueError(f"No sections in {src_path}")

        llm_idx: int | None = None
        for i in range(secs.ObjectsLength()):
            so = secs.Objects(i)
            if so is not None and so.DataType() == schema.AnySectionDataType.LlmMetadataProto:
                if llm_idx is not None:
                    raise ValueError(f"Multiple LlmMetadataProto sections in {src_path}")
                llm_idx = i
        if llm_idx is None:
            raise ValueError(f"No LlmMetadataProto section in {src_path}")

        sec_llm = secs.Objects(llm_idx)
        sec_llm_begin = sec_llm.BeginOffset()
        sec_llm_end = sec_llm.EndOffset()
        if llm_idx + 1 < secs.ObjectsLength():
            slot_end = secs.Objects(llm_idx + 1).BeginOffset()
        else:
            slot_end = orig_size

        if sec_llm_begin < litertlm_core.BLOCK_SIZE:
            raise ValueError(f"Unexpected LlmMetadata begin offset {sec_llm_begin} in {src_path}")
        if slot_end <= sec_llm_begin:
            raise ValueError(f"Invalid slot bounds [{sec_llm_begin}, {slot_end}) in {src_path}")

        f.seek(sec_llm_begin)
        old_pb_bytes = f.read(sec_llm_end - sec_llm_begin)
        orig_header_and_meta = None
        if save_orig_header_path is not None:
            if llm_idx != 0:
                raise ValueError("save_orig_header_path only supports LlmMetadataProto at section 0")
            f.seek(0)
            orig_header_and_meta = f.read(slot_end)

    old_meta = llm_metadata_pb2.LlmMetadata()
    old_meta.ParseFromString(old_pb_bytes)
    new_meta = llm_metadata_pb2.LlmMetadata()
    new_meta.CopyFrom(old_meta)
    new_meta.jinja_prompt_template = target_template
    new_pb_bytes = new_meta.SerializeToString()

    # Verify ONLY jinja_prompt_template changed inside LlmMetadata
    check_old = llm_metadata_pb2.LlmMetadata()
    check_old.CopyFrom(old_meta)
    check_old.ClearField("jinja_prompt_template")
    check_new = llm_metadata_pb2.LlmMetadata()
    check_new.CopyFrom(new_meta)
    check_new.ClearField("jinja_prompt_template")
    if check_old.SerializeToString() != check_new.SerializeToString():
        raise AssertionError("Non-Jinja LlmMetadata field changed unexpectedly")

    new_llm_end = sec_llm_begin + len(new_pb_bytes)
    if new_llm_end > slot_end:
        raise ValueError(
            f"Patched LlmMetadataProto ({len(new_pb_bytes)} B) exceeds reserved slot "
            f"[{sec_llm_begin}, {slot_end}) ({slot_end - sec_llm_begin} B) in {src_path}"
        )

    new_pb_sha256 = hashlib.sha256(new_pb_bytes).hexdigest()

    # Rebuild system_metadata (updating uuid deterministically unless preserve_uuid=True)
    sm = root.SystemMetadata()
    sys_meta_objs: list[litertlm_builder.Metadata] = []
    old_uuid: str | None = None
    if sm is not None:
        for i in range(sm.EntriesLength()):
            d = litertlm_peek.kvp_to_dict(sm.Entries(i))
            if d["key"] == "uuid":
                old_uuid = str(d["value"])
            sys_meta_objs.append(
                litertlm_builder.Metadata(d["key"], d["value"], _KVP_DTYPE_MAP[d["value_type"]])
            )

    if preserve_uuid:
        resolved_uuid = old_uuid
    elif new_uuid is not None:
        resolved_uuid = new_uuid
    else:
        seed = f"{uuid_namespace_tag}:{old_uuid or src_path.name}:{new_pb_sha256}"
        resolved_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, seed))

    if resolved_uuid is not None:
        found_uuid = False
        for m in sys_meta_objs:
            if m.key == "uuid":
                m.value = resolved_uuid
                found_uuid = True
        if not found_uuid:
            sys_meta_objs.append(
                litertlm_builder.Metadata("uuid", resolved_uuid, litertlm_builder.DType.STRING)
            )

    # Rebuild section_metadata preserving every other section verbatim
    sec_objs: list[schema.SectionObjectT] = []
    for i in range(secs.ObjectsLength()):
        so = secs.Objects(i)
        items = [
            litertlm_builder.Metadata(d["key"], d["value"], _KVP_DTYPE_MAP[d["value_type"]])
            for d in (litertlm_peek.kvp_to_dict(so.Items(j)) for j in range(so.ItemsLength()))
        ]
        b_off, e_off, dt = so.BeginOffset(), so.EndOffset(), so.DataType()
        if i == llm_idx:
            e_off = new_llm_end
            updated_sha = False
            for m in items:
                if m.key == "sha256":
                    m.value = new_pb_sha256
                    updated_sha = True
            if not updated_sha:
                items.append(
                    litertlm_builder.Metadata("sha256", new_pb_sha256, litertlm_builder.DType.STRING)
                )
        sec_objs.append(
            schema.SectionObjectT(
                items=[m.to_key_value_pair() for m in items],
                dataType=dt,
                beginOffset=b_off,
                endOffset=e_off,
            )
        )

    meta_t = schema.LiteRTLMMetaDataT(
        systemMetadata=schema.SystemMetadataT(entries=[m.to_key_value_pair() for m in sys_meta_objs]),
        sectionMetadata=schema.SectionMetadataT(objects=sec_objs),
    )
    fb = flatbuffers.Builder(litertlm_core.BLOCK_SIZE)
    fb.Finish(meta_t.Pack(fb))
    new_hdr_bytes = bytes(fb.Output())

    first_sec_begin = secs.Objects(0).BeginOffset()
    new_hdr_end = litertlm_core.HEADER_BEGIN_BYTE_OFFSET + len(new_hdr_bytes)
    if new_hdr_end > first_sec_begin:
        raise ValueError(
            f"Rebuilt header ({new_hdr_end} B) exceeds first section begin offset ({first_sec_begin} B)"
        )

    if orig_header_and_meta is not None and save_orig_header_path is not None:
        save_orig_header_path.parent.mkdir(parents=True, exist_ok=True)
        save_orig_header_path.write_bytes(orig_header_and_meta)

    orig_tail_sha = _sha256_range(src_path, slot_end) if verify_tail else None

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_path.with_name(f".{dst_path.name}.patch.{os.getpid()}.tmp")
    try:
        _clone_or_copy(src_path, tmp_dst)
        with tmp_dst.open("r+b") as f:
            # 1. Rewrite header region [0, first_sec_begin)
            f.seek(0)
            f.write(magic)
            f.write(ver_bytes)
            f.write(b"\x00" * (litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET - 20))
            f.write(struct.pack("<Q", new_hdr_end))
            f.write(new_hdr_bytes)
            f.write(b"\x00" * (first_sec_begin - new_hdr_end))
            # 2. Rewrite LlmMetadataProto slot [sec_llm_begin, slot_end)
            f.seek(sec_llm_begin)
            f.write(new_pb_bytes)
            f.write(b"\x00" * (slot_end - new_llm_end))
            f.flush()
            os.fsync(f.fileno())

        new_size = tmp_dst.stat().st_size
        if new_size != orig_size:
            raise AssertionError(f"Size changed unexpectedly: {orig_size} -> {new_size}")

        # Verify patched header parses cleanly and LlmMetadata matches
        verify_root = litertlm_peek.read_litertlm_header(str(tmp_dst), io.StringIO())
        v_sec = verify_root.SectionMetadata().Objects(llm_idx)
        assert v_sec.BeginOffset() == sec_llm_begin
        assert v_sec.EndOffset() == new_llm_end
        with tmp_dst.open("rb") as f:
            f.seek(v_sec.BeginOffset())
            v_pb = f.read(v_sec.EndOffset() - v_sec.BeginOffset())
        v_meta = llm_metadata_pb2.LlmMetadata()
        v_meta.ParseFromString(v_pb)
        if v_meta.jinja_prompt_template != target_template:
            raise AssertionError("Verified patched jinja_prompt_template does not match target")

        if verify_tail:
            new_tail_sha = _sha256_range(tmp_dst, slot_end)
            if new_tail_sha != orig_tail_sha:
                raise AssertionError(
                    f"Payload tail [{slot_end}:] diverged: {orig_tail_sha} != {new_tail_sha}"
                )

        if readonly_output:
            tmp_dst.chmod(0o444)

        os.replace(tmp_dst, dst_path)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise

    new_file_sha = _sha256_range(dst_path, 0)
    return {
        "file": dst_path.name,
        "path": str(dst_path),
        "size_bytes": orig_size,
        "sha256": new_file_sha,
        "old_uuid": old_uuid,
        "new_uuid": resolved_uuid,
        "old_llm_metadata_bytes": len(old_pb_bytes),
        "new_llm_metadata_bytes": len(new_pb_bytes),
        "new_llm_metadata_sha256": new_pb_sha256,
        "untouched_tail_offset": slot_end,
        "untouched_tail_sha256": orig_tail_sha,
        "image_separator": image_separator,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Source .litertlm file")
    parser.add_argument("--dst", type=Path, required=True, help="Destination .litertlm file (may equal --src)")
    parser.add_argument(
        "--family",
        choices=("deepseek-ocr-2", "unlimited-svg"),
        required=True,
        help="Model family (selects '\\n' vs ' ' image separator)",
    )
    parser.add_argument("--new-uuid", type=str, default=None, help="Optional explicit system_metadata uuid")
    parser.add_argument("--preserve-uuid", action="store_true", help="Keep original uuid unchanged")
    parser.add_argument("--save-orig-header", type=Path, default=None, help="Optional backup path for original [0:slot_end) bytes")
    parser.add_argument("--readonly", action="store_true", help="Mark output file read-only (0444)")
    args = parser.parse_args()

    sep = "\n" if args.family == "deepseek-ocr-2" else " "
    result = patch_litertlm_jinja(
        args.src,
        args.dst,
        image_separator=sep,
        new_uuid=args.new_uuid,
        preserve_uuid=args.preserve_uuid,
        save_orig_header_path=args.save_orig_header,
        verify_tail=True,
        readonly_output=args.readonly,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
