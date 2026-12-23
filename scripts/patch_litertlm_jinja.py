#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic metadata-only `.litertlm` Jinja prompt template patcher.

Updates ONLY the `LlmMetadataProto` section's `jinja_prompt_template` (typically
Section 0, bytes `[16,384, 32,768)`), that section's header `endOffset`/`sha256`,
and optionally `system_metadata["uuid"]`.

Every payload section from `slot_end` (typically `32,768`) to EOF — `HF_Tokenizer_Zlib`,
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
import stat
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import flatbuffers
from google.protobuf.message import DecodeError as ProtobufDecodeError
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


def _resolve_kvp_dtype(value_type: Any, src_path: Path) -> litertlm_builder.DType:
    dtype = _KVP_DTYPE_MAP.get(str(value_type))
    if dtype is None:
        raise ValueError(f"Unsupported KVP value_type {value_type!r} in {src_path}")
    return dtype


def _clone_or_copy(src: Path, dst: Path, mode: int = 0o644) -> None:
    """Clones `src` -> `dst` using macOS APFS CoW when available, else streaming copy."""
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if res.returncode == 0:
            dst.chmod(mode)
            return
    shutil.copyfile(src, dst)
    dst.chmod(mode)


def _paths_alias(a: Path, b: Path) -> bool:
    """Returns True if `a` and `b` refer to the same path or inode (including case-insensitive FS)."""
    ra = a.resolve()
    rb = b.resolve()
    if ra == rb:
        return True
    if sys.platform in ("darwin", "win32"):
        if os.path.normcase(str(ra)).lower() == os.path.normcase(str(rb)).lower():
            return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def _section_descriptor_snapshot(root: Any) -> list[tuple[int, int, int, list[tuple[str, str, Any]]]]:
    secs = root.SectionMetadata()
    out: list[tuple[int, int, int, list[tuple[str, str, Any]]]] = []
    if secs is None:
        return out
    for i in range(secs.ObjectsLength()):
        so = secs.Objects(i)
        items = [
            (d["key"], d["value_type"], d["value"])
            for d in (litertlm_peek.kvp_to_dict(so.Items(j)) for j in range(so.ItemsLength()))
        ]
        out.append((int(so.DataType()), int(so.BeginOffset()), int(so.EndOffset()), items))
    return out


def _detect_family_from_standalone_build(standalone_build: str | None) -> str | None:
    if not standalone_build:
        return None
    low = standalone_build.lower()
    if "deepseek-ocr-2" in low or "deepseek_ocr_2" in low:
        return "deepseek-ocr-2"
    if "unlimited-svg" in low or "unlimited_svg" in low:
        return "unlimited-svg"
    return None


def _write_backup_atomic(path: Path, data: bytes, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        tmp = path.with_name(f".{path.name}.bak.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Header backup already exists (refusing to overwrite without --overwrite-orig-header): {path}"
        ) from exc
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def patch_litertlm_jinja(
    src_path: Path,
    dst_path: Path,
    *,
    image_separator: str,
    family: str | None = None,
    force_family: bool = False,
    new_uuid: str | None = None,
    preserve_uuid: bool = False,
    uuid_namespace_tag: str = "litertlm-jinja-patch",
    save_orig_header_path: Path | None = None,
    overwrite_orig_header: bool = False,
    verify_tail: bool = True,
    readonly_output: bool = False,
) -> dict[str, Any]:
    """Patches `LlmMetadata.jinja_prompt_template` inside a `.litertlm` container.

    Guarantees:
    - Exact total file size is preserved.
    - All section bounds, monotonic non-overlapping layout, and alignment are validated
      before writing so malformed containers cannot silently zero payload bytes.
    - Every field of `LlmMetadata` other than `jinja_prompt_template` is preserved.
    - Every non-`LlmMetadataProto` section descriptor (type, offsets, KVPs) and every
      payload byte after `LlmMetadataProto` (`[slot_end:]`, typically `[32768:]`) is
      byte-for-byte identical to `src_path`.
    - Idempotent: if `src_path` already contains the exact target template (and `new_uuid`
      is omitted or equals the existing UUID), no UUID rotation or in-place mutation occurs.
    - Atomic replacement via temporary sibling file (`os.replace`) so partial writes
      never corrupt `dst_path`.
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source .litertlm not found: {src_path}")
    if dst_path.is_symlink():
        raise ValueError(f"Refusing to replace symlink destination: {dst_path}")
    if new_uuid is not None and preserve_uuid:
        raise ValueError("Cannot specify both new_uuid and preserve_uuid=True")
    if new_uuid is not None:
        try:
            new_uuid = str(uuid.UUID(new_uuid))
        except ValueError as exc:
            raise ValueError(f"Invalid UUID syntax for new_uuid: {new_uuid!r}") from exc

    if save_orig_header_path is not None:
        save_orig_header_path = Path(save_orig_header_path)
        if _paths_alias(save_orig_header_path, src_path):
            raise ValueError(
                f"save_orig_header_path aliases source file (would destroy source): {save_orig_header_path}"
            )
        if _paths_alias(save_orig_header_path, dst_path):
            raise ValueError(
                f"save_orig_header_path aliases destination file: {save_orig_header_path}"
            )
        if save_orig_header_path.is_symlink():
            raise ValueError(f"Refusing to write header backup to symlink: {save_orig_header_path}")

    target_template = build_deepseek_ocr_jinja_template(image_separator=image_separator)
    src_stat = src_path.stat()
    orig_size = src_stat.st_size
    orig_mode = stat.S_IMODE(src_stat.st_mode)
    in_place = _paths_alias(src_path, dst_path)

    if orig_size < litertlm_core.HEADER_BEGIN_BYTE_OFFSET:
        raise ValueError(
            f"Truncated .litertlm file ({orig_size} B < {litertlm_core.HEADER_BEGIN_BYTE_OFFSET} B): {src_path}"
        )

    with src_path.open("rb") as f:
        magic = f.read(8)
        if magic != litertlm_core.HEADER_MAGIC_BYTES:
            raise ValueError(f"Invalid .litertlm magic in {src_path}: {magic!r}")
        ver_bytes = f.read(12)
        if len(ver_bytes) != 12:
            raise ValueError(f"Truncated version header in {src_path}")
        f.seek(litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET)
        hdr_end_raw = f.read(8)
        if len(hdr_end_raw) != 8:
            raise ValueError(f"Truncated header_end_offset in {src_path}")
        hdr_end = struct.unpack("<Q", hdr_end_raw)[0]
        if hdr_end <= litertlm_core.HEADER_BEGIN_BYTE_OFFSET or hdr_end > orig_size:
            raise ValueError(f"Invalid header_end_offset={hdr_end} (file size {orig_size}) in {src_path}")
        f.seek(litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
        hdr_bytes = f.read(hdr_end - litertlm_core.HEADER_BEGIN_BYTE_OFFSET)

        try:
            root = schema.LiteRTLMMetaData.GetRootAs(hdr_bytes, 0)
            secs = root.SectionMetadata()
            num_secs = secs.ObjectsLength() if secs is not None else 0
        except Exception as exc:
            raise ValueError(f"Corrupt FlatBuffer header in {src_path}: {exc}") from exc

        if secs is None or num_secs < 1:
            raise ValueError(f"No sections in {src_path}")

        # Validate ALL sections' bounds, strict monotonic non-overlapping order, and block alignment
        llm_idx: int | None = None
        prev_end = litertlm_core.BLOCK_SIZE
        section_bounds: list[tuple[int, int, int]] = []
        try:
            for i in range(num_secs):
                so = secs.Objects(i)
                if so is None:
                    raise ValueError(f"Missing section descriptor at index {i} in {src_path}")
                b_off = int(so.BeginOffset())
                e_off = int(so.EndOffset())
                dt = int(so.DataType())
                if b_off % litertlm_core.BLOCK_SIZE != 0:
                    raise ValueError(
                        f"Invalid or misaligned section {i} beginOffset={b_off} "
                        f"(expected multiple of {litertlm_core.BLOCK_SIZE}) in {src_path}"
                    )
                if b_off < litertlm_core.BLOCK_SIZE or b_off >= e_off or e_off > orig_size:
                    raise ValueError(
                        f"Invalid section {i} bounds [{b_off}, {e_off}) for file size {orig_size} in {src_path}"
                    )
                if b_off < prev_end:
                    raise ValueError(
                        f"Overlapping or out-of-order section {i} beginOffset={b_off} < previous end={prev_end} in {src_path}"
                    )
                prev_end = e_off
                section_bounds.append((dt, b_off, e_off))
                if dt == schema.AnySectionDataType.LlmMetadataProto:
                    if llm_idx is not None:
                        raise ValueError(f"Multiple LlmMetadataProto sections in {src_path}")
                    llm_idx = i
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Corrupt FlatBuffer section table in {src_path}: {exc}") from exc

        if llm_idx is None:
            raise ValueError(f"No LlmMetadataProto section in {src_path}")

        first_sec_begin = section_bounds[0][1]
        if hdr_end > first_sec_begin:
            raise ValueError(
                f"Header end ({hdr_end}) exceeds first section begin ({first_sec_begin}) in {src_path}"
            )

        _, sec_llm_begin, sec_llm_end = section_bounds[llm_idx]
        if llm_idx + 1 < num_secs:
            slot_end = section_bounds[llm_idx + 1][1]
        else:
            slot_end = orig_size

        if not (sec_llm_begin < sec_llm_end <= slot_end <= orig_size):
            raise ValueError(
                f"Invalid LlmMetadata section bounds begin={sec_llm_begin}, end={sec_llm_end}, "
                f"slot_end={slot_end}, file_size={orig_size} in {src_path}"
            )

        aligned_meta_end = (
            (sec_llm_end + litertlm_core.BLOCK_SIZE - 1) // litertlm_core.BLOCK_SIZE
        ) * litertlm_core.BLOCK_SIZE
        if slot_end != aligned_meta_end:
            raise ValueError(
                f"LlmMetadata slot_end={slot_end} does not match block-rounded metadata end "
                f"{aligned_meta_end} (sec_llm_end={sec_llm_end}); refusing to risk zeroing payload bytes in {src_path}"
            )

        try:
            orig_sec_snapshot = _section_descriptor_snapshot(root)
        except Exception as exc:
            raise ValueError(f"Corrupt section KVP metadata in {src_path}: {exc}") from exc

        f.seek(sec_llm_begin)
        old_pb_bytes = f.read(sec_llm_end - sec_llm_begin)
        orig_slot_padding = f.read(slot_end - sec_llm_end)
        if len(orig_slot_padding) != (slot_end - sec_llm_end) or any(orig_slot_padding):
            raise ValueError(
                f"Non-zero bytes detected in LlmMetadata padding [{sec_llm_end}, {slot_end}); "
                f"refusing to zero potentially live payload bytes in {src_path}"
            )
        orig_header_and_meta = None
        if save_orig_header_path is not None:
            if llm_idx != 0:
                raise ValueError("save_orig_header_path only supports LlmMetadataProto at section 0")
            f.seek(0)
            orig_header_and_meta = f.read(slot_end)

    # Extract system_metadata and check optional family consistency
    sys_meta_objs: list[litertlm_builder.Metadata] = []
    old_uuid: str | None = None
    standalone_build: str | None = None
    try:
        sm = root.SystemMetadata()
        if sm is not None:
            for i in range(sm.EntriesLength()):
                d = litertlm_peek.kvp_to_dict(sm.Entries(i))
                if d["key"] == "uuid":
                    old_uuid = str(d["value"])
                elif d["key"] == "StandaloneBuild":
                    standalone_build = str(d["value"])
                sys_meta_objs.append(
                    litertlm_builder.Metadata(
                        d["key"], d["value"], _resolve_kvp_dtype(d["value_type"], src_path)
                    )
                )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupt system_metadata KVP in {src_path}: {exc}") from exc

    if family is not None and not force_family:
        detected = _detect_family_from_standalone_build(standalone_build)
        if detected is not None and detected != family:
            raise ValueError(
                f"Family mismatch: --family {family!r} conflicts with StandaloneBuild "
                f"({standalone_build!r}, detected {detected!r}). Pass --force-family to override."
            )

    old_meta = llm_metadata_pb2.LlmMetadata()
    try:
        old_meta.ParseFromString(old_pb_bytes)
    except ProtobufDecodeError as exc:
        raise ValueError(f"Corrupt LlmMetadataProto protobuf in {src_path}: {exc}") from exc

    # True idempotency: if already patched to target_template and UUID needs no change, avoid mutation/UUID churn
    if old_meta.jinja_prompt_template == target_template and (
        new_uuid is None or new_uuid == old_uuid
    ):
        if save_orig_header_path is not None:
            print(
                f"warning: source is already patched; skipping --save-orig-header ({save_orig_header_path})",
                file=sys.stderr,
            )
        orig_tail_sha = _sha256_range(src_path, slot_end) if verify_tail else None
        if not in_place:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_path.with_name(f".{dst_path.name}.patch.{os.getpid()}.tmp")
            try:
                _clone_or_copy(src_path, tmp_dst, mode=(orig_mode & 0o777) | 0o200)
                if readonly_output:
                    tmp_dst.chmod(0o444)
                os.replace(tmp_dst, dst_path)
            except BaseException:
                tmp_dst.unlink(missing_ok=True)
                raise
        elif readonly_output:
            dst_path.chmod(0o444)
        cur_sha = _sha256_range(dst_path, 0)
        return {
            "file": dst_path.name,
            "path": str(dst_path),
            "size_bytes": orig_size,
            "sha256": cur_sha,
            "old_uuid": old_uuid,
            "new_uuid": old_uuid,
            "old_llm_metadata_bytes": len(old_pb_bytes),
            "new_llm_metadata_bytes": len(old_pb_bytes),
            "new_llm_metadata_sha256": hashlib.sha256(old_pb_bytes).hexdigest(),
            "untouched_tail_offset": slot_end,
            "untouched_tail_sha256": orig_tail_sha,
            "image_separator": image_separator,
            "already_patched": True,
            "orig_header_backup_written": False,
        }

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
    try:
        for i in range(num_secs):
            so = secs.Objects(i)
            items = [
                litertlm_builder.Metadata(
                    d["key"], d["value"], _resolve_kvp_dtype(d["value_type"], src_path)
                )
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
                        litertlm_builder.Metadata(
                            "sha256", new_pb_sha256, litertlm_builder.DType.STRING
                        )
                    )
            sec_objs.append(
                schema.SectionObjectT(
                    items=[m.to_key_value_pair() for m in items],
                    dataType=dt,
                    beginOffset=b_off,
                    endOffset=e_off,
                )
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupt section KVP metadata in {src_path}: {exc}") from exc

    meta_t = schema.LiteRTLMMetaDataT(
        systemMetadata=schema.SystemMetadataT(entries=[m.to_key_value_pair() for m in sys_meta_objs]),
        sectionMetadata=schema.SectionMetadataT(objects=sec_objs),
    )
    fb = flatbuffers.Builder(litertlm_core.BLOCK_SIZE)
    fb.Finish(meta_t.Pack(fb))
    new_hdr_bytes = bytes(fb.Output())

    new_hdr_end = litertlm_core.HEADER_BEGIN_BYTE_OFFSET + len(new_hdr_bytes)
    if new_hdr_end > first_sec_begin:
        raise ValueError(
            f"Rebuilt header ({new_hdr_end} B) exceeds first section begin offset ({first_sec_begin} B)"
        )

    orig_tail_sha = _sha256_range(src_path, slot_end) if verify_tail else None

    if orig_header_and_meta is not None and save_orig_header_path is not None:
        _write_backup_atomic(
            save_orig_header_path,
            orig_header_and_meta,
            overwrite=overwrite_orig_header,
        )
        # Re-check alias against dst_path after backup exists on disk (catches case-insensitive FS)
        if dst_path.exists() and os.path.samefile(save_orig_header_path, dst_path):
            if not overwrite_orig_header:
                save_orig_header_path.unlink(missing_ok=True)
            raise ValueError(
                f"save_orig_header_path aliases destination on this filesystem: {save_orig_header_path}"
            )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_path.with_name(f".{dst_path.name}.patch.{os.getpid()}.tmp")
    backup_written = orig_header_and_meta is not None and save_orig_header_path is not None
    try:
        _clone_or_copy(src_path, tmp_dst, mode=(orig_mode & 0o777) | 0o200)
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

        # Verify patched header parses cleanly, LlmMetadata matches, and ALL other section descriptors match verbatim
        verify_root = litertlm_peek.read_litertlm_header(str(tmp_dst), io.StringIO())
        new_sec_snapshot = _section_descriptor_snapshot(verify_root)
        if len(new_sec_snapshot) != len(orig_sec_snapshot):
            raise AssertionError(
                f"Section count changed: {len(orig_sec_snapshot)} -> {len(new_sec_snapshot)}"
            )
        for i, (orig_s, new_s) in enumerate(zip(orig_sec_snapshot, new_sec_snapshot)):
            if i == llm_idx:
                assert new_s[0] == orig_s[0]
                assert new_s[1] == sec_llm_begin
                assert new_s[2] == new_llm_end
                kv = {k: v for k, _, v in new_s[3]}
                assert kv.get("sha256") == new_pb_sha256
            elif new_s != orig_s:
                raise AssertionError(
                    f"Non-LlmMetadata section {i} descriptor changed unexpectedly: {orig_s} != {new_s}"
                )

        with tmp_dst.open("rb") as f:
            f.seek(sec_llm_begin)
            v_pb = f.read(new_llm_end - sec_llm_begin)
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
        elif in_place:
            # Preserve exact source file permissions when patching in place (e.g., 0600 or 0444)
            tmp_dst.chmod(orig_mode)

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
        "already_patched": False,
        "orig_header_backup_written": backup_written,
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
    parser.add_argument(
        "--force-family",
        action="store_true",
        help="Allow patching even if StandaloneBuild metadata indicates a different model family",
    )
    parser.add_argument("--new-uuid", type=str, default=None, help="Optional explicit system_metadata uuid")
    parser.add_argument("--preserve-uuid", action="store_true", help="Keep original uuid unchanged")
    parser.add_argument(
        "--uuid-namespace-tag",
        type=str,
        default="litertlm-jinja-patch",
        help="Namespace tag used for deterministic UUIDv5 derivation when --new-uuid is not passed",
    )
    parser.add_argument(
        "--save-orig-header",
        type=Path,
        default=None,
        help="Optional backup path for original [0:slot_end) bytes",
    )
    parser.add_argument(
        "--overwrite-orig-header",
        action="store_true",
        help="Allow overwriting an existing --save-orig-header backup file",
    )
    parser.add_argument("--readonly", action="store_true", help="Mark output file read-only (0444)")
    args = parser.parse_args()

    sep = "\n" if args.family == "deepseek-ocr-2" else " "
    try:
        result = patch_litertlm_jinja(
            args.src,
            args.dst,
            image_separator=sep,
            family=args.family,
            force_family=args.force_family,
            new_uuid=args.new_uuid,
            preserve_uuid=args.preserve_uuid,
            uuid_namespace_tag=args.uuid_namespace_tag,
            save_orig_header_path=args.save_orig_header,
            overwrite_orig_header=args.overwrite_orig_header,
            verify_tail=True,
            readonly_output=args.readonly,
        )
    except (FileNotFoundError, FileExistsError, PermissionError, OSError, ValueError, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
