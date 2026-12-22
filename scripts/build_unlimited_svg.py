#!/usr/bin/env python3
"""End-to-end 100% standalone Unlimited-SVG `.litertlm` builder (Milestones 4 & 5).

Exports EVERY component directly from `baidu/Unlimited-SVG` (`model-00001-of-000001.safetensors`
and `tokenizer.json`, MIT License) with ZERO dependency on third-party community `.litertlm` files:
1. `LlmMetadataProto` (`FastVlm 2048x2048`, `GREEDY`, configurable `max_num_tokens` = 8K/16K/32K)
2. `HF_Tokenizer_Zlib` (compressed directly from `baidu/Unlimited-SVG/tokenizer.json`)
3. `tf_lite_embedder` + externalized INT8 `TFLiteWeights` (165.48 MB)
4. `tf_lite_vision_encoder` (`841.25 MB` FP16 weights + FP16 `DEQUANTIZE` pos_embed + compact 1D
   rel-pos + exact K-tiled `P@V` (`chunk_h=4, pv_tiles=64`) + CLIP `odml.scaled_dot_product_attention` +
   DFS low-memory op scheduling; configurable `prefer_activation_type` = `fp16` or `fp32`)
5. `tf_lite_vision_adapter` (GPU-native pre-tiled newline + separator, 0 `BROADCAST_TO`, 0.17 MB)
6. `tf_lite_prefill_decode` (12-layer sparse `CUSTOM "moe"` INT8/INT4-b32/INT4-b128 +
   `odml.cache_update` + `odml.sdpa_transposed` + inline FP32 NeoX RoPE table +
   mandatory `prefer_activation_type: fp32` on the decoder).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import litert_torch
from litert_lm_builder import litertlm_builder
from litert_lm_builder import tflite_schema_py_generated as tfl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sparse_decoder import (  # noqa: E402
    MOE_QUANT_PRESETS,
    build_non_moe_fc_int8_recipe,
    externalize_keeping_float_embeddings_and_moe_inline,
    validate_exported_decoder_graph,
)
from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import quantize_tflite
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
    make_safetensors_moe_loader,
    make_sample_kwargs,
)
from deepseek_ocr_litert.vision_export import (
    export_embedder_standalone,
    export_vision_adapter_standalone,
    export_vision_encoder_standalone,
    write_unlimited_svg_llm_metadata,
)

EXPORTER_CACHE_VER = "v1"
MAX_BUFFER_128MIB_BYTES = 128 * 1024 * 1024
MAX_SEQ_LEN_128MIB = 26214  # [1, 10, C, 128] FP32 KV cache <= 128 MiB -> C <= 26,214

_BYTES_PER_ELEMENT: dict[int, float] = {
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


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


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


def _sidecar_sha256_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def compute_checkpoint_fingerprint(safetensors_path: Path) -> str:
    """Fast (<2 ms) content digest of a safetensors checkpoint.

    Hashes file size, 8-byte header length, full JSON metadata header, and bounded
    payload boundary slices (<= 192 KiB total) so checkpoints differing in either
    schema or weights produce distinct cache namespaces without hashing multi-GB files.
    """
    st_size = safetensors_path.stat().st_size
    if st_size < 8:
        raise ValueError(f"Invalid safetensors file (too small: {st_size} B): {safetensors_path}")
    h = hashlib.sha256()
    h.update(struct.pack("<Q", st_size))
    with safetensors_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        header_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if header_len == 0 or 8 + header_len > st_size:
            raise ValueError(
                f"Invalid safetensors header_len={header_len} for file size {st_size}: {safetensors_path}"
            )
        h.update(hdr_len_bytes)
        h.update(f.read(header_len))

        payload_start = 8 + header_len
        payload_len = st_size - payload_start
        sample_chunk = 64 * 1024
        if payload_len <= 3 * sample_chunk:
            h.update(f.read(payload_len))
        else:
            # First, middle, and last 64 KiB of weight payload (3 seeks, <1 ms)
            h.update(f.read(sample_chunk))
            mid_off = payload_start + (payload_len // 2) - (sample_chunk // 2)
            f.seek(mid_off)
            h.update(f.read(sample_chunk))
            f.seek(st_size - sample_chunk)
            h.update(f.read(sample_chunk))
    return h.hexdigest()


def _commit_atomic_cache_file(src_path: Path, dst_path: Path) -> str:
    """Atomically moves/copies `src_path` to `dst_path` via same-dir temp + os.replace and writes sha256 sidecar."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = _atomic_tmp_path(dst_path)
    try:
        shutil.copyfile(src_path, tmp_dst)
        digest = _sha256_file(tmp_dst)
        os.replace(tmp_dst, dst_path)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise

    sidecar = _sidecar_sha256_path(dst_path)
    tmp_sc = _atomic_tmp_path(sidecar)
    try:
        tmp_sc.write_text(f"{digest}  {dst_path.name}\n", encoding="utf-8")
        os.replace(tmp_sc, sidecar)
    except BaseException:
        tmp_sc.unlink(missing_ok=True)
        raise
    return digest


def _verify_cached_file(path: Path) -> bool:
    """Returns True iff `path` and its `.sha256` sidecar exist and match the file's SHA-256."""
    if not path.is_file():
        return False
    sidecar = _sidecar_sha256_path(path)
    if not sidecar.is_file():
        return False
    raw_sc = sidecar.read_text(encoding="utf-8").strip()
    if not raw_sc:
        return False
    expected = raw_sc.split()[0].lower()
    if len(expected) != 64:
        return False
    actual = _sha256_file(path)
    return actual == expected


def audit_tflite_active_buffers(
    tflite_path: Path,
    *,
    model_type: str,
    prefer_activation_type: str = "fp32",
    max_buffer_bytes: int = MAX_BUFFER_128MIB_BYTES,
) -> dict[str, Any]:
    """Static active-buffer audit over signature-entry subgraphs (including `ExternalBuffers`).

    Notes on static estimate assumptions:
      - Inspects signature-entry subgraphs only (nested `STABLEHLO_COMPOSITE` subgraphs such
        as `odml.sdpa_transposed` fuse on GPU and do not allocate standalone storage buffers).
      - Externalized constants are sized from `model.ExternalBuffers(...)` (never halved).
      - Inline/appended constants use their stored buffer byte length.
      - Dynamic FP32 activations in a `prefer_activation_type='fp16'` section are estimated at
        2 B/element (FP16 GPU storage).
    """
    raw = tflite_path.read_bytes()
    model = tfl.Model.GetRootAs(raw, 0)
    eb_len_by_id = {
        int(model.ExternalBuffers(i).Id()): int(model.ExternalBuffers(i).Length())
        for i in range(model.ExternalBuffersLength())
    }
    sig_sgs = {
        int(model.SignatureDefs(i).SubgraphIndex())
        for i in range(model.SignatureDefsLength())
    } or {0}

    max_bytes = 0
    max_desc = ""
    violations: list[tuple[str, float]] = []

    for sg_i in sorted(sig_sgs):
        sg = model.Subgraphs(sg_i)
        used: set[int] = set()
        for k in range(sg.InputsLength()):
            used.add(int(sg.Inputs(k)))
        for k in range(sg.OutputsLength()):
            used.add(int(sg.Outputs(k)))
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            for k in range(op.InputsLength()):
                ti = int(op.Inputs(k))
                if ti >= 0:
                    used.add(ti)
            for k in range(op.OutputsLength()):
                ti = int(op.Outputs(k))
                if ti >= 0:
                    used.add(ti)

        for ti in used:
            t = sg.Tensors(ti)
            ext_id = int(t.ExternalBuffer())
            buf = model.Buffers(t.Buffer())
            buf_len = int(buf.DataLength()) if buf is not None else 0
            app_len = int(buf.Size()) if buf is not None else 0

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
                bpe = _BYTES_PER_ELEMENT.get(t.Type(), 4.0)
                if prefer_activation_type == "fp16" and t.Type() == tfl.TensorType.FLOAT32:
                    bpe = 2.0
                numel = 1
                for di in range(t.ShapeLength()):
                    dim = int(t.Shape(di))
                    if dim > 0:
                        numel *= dim
                nbytes = int(numel * bpe)

            tname = t.Name().decode("utf-8", errors="replace") if t.Name() else f"t{ti}"
            if nbytes > max_bytes:
                max_bytes = nbytes
                max_desc = f"{model_type}:sg{sg_i}:{tname}"
            if nbytes > max_buffer_bytes:
                violations.append((f"{model_type}:sg{sg_i}:{tname}(const={is_const})", round(nbytes / (1024 * 1024), 2)))

    return {
        "model_type": model_type,
        "max_active_bytes": max_bytes,
        "max_active_mib": round(max_bytes / (1024 * 1024), 2),
        "max_active_desc": max_desc,
        "violations": violations,
    }


BUILD_PRESETS: dict[str, dict[str, object]] = {
    "desktop": {
        "moe_quant": "int4_b32",
        "max_seq_len": 8192,
        "weights_layout": "external",
        "vocab_quant": "int8_ch",
        "vision_chunk_h": 4,
        "vision_pv_tiles": 64,
    },
    "browser": {
        "moe_quant": "int4_b32",
        "max_seq_len": 8192,
        "weights_layout": "all_inline",
        "vocab_quant": "int4_b32",
        "vision_chunk_h": 2,
        "vision_pv_tiles": 64,
    },
    "mobile": {
        "moe_quant": "int4_b32",
        "max_seq_len": 4096,
        "weights_layout": "external",
        "vocab_quant": "int4_b32",
        "vision_chunk_h": 2,
        "vision_pv_tiles": 64,
    },
}

VOCAB_QUANT_CHOICES = ("int8_ch", "int4_b32", "int4_ch", "split_int8")
WEIGHTS_LAYOUT_CHOICES = ("external", "all_inline")
FLATBUFFER_MAX_BYTES = (1 << 31) - 1  # 2,147,483,647 B


def resolve_preset_options(
    *,
    preset: str | None = None,
    moe_quant: str | None = None,
    max_seq_len: int | None = None,
    prefill_len: int = 1060,
    vision_weight_precision: str = "fp16",
    vision_act_dtype: str = "fp16",
    vision_chunk_h: int | None = None,
    vision_pv_tiles: int | None = None,
    weights_layout: str | None = None,
    vocab_quant: str | None = None,
    enforce_max_buffer_128mib: bool = False,
) -> dict[str, Any]:
    """Shared preset & option resolver used by BOTH CLI `main()` and `build_standalone_unlimited_svg(...)`.

    Validates compatibility invariants up front, including the 2 GiB FlatBuffer ceiling
    and strict <= 128 MiB active buffer enforcement for `browser`, `mobile`, and `--max-buffer-128mib`.
    """
    if preset is not None and preset not in BUILD_PRESETS:
        raise ValueError(f"Unknown --preset {preset!r}; choose from {sorted(BUILD_PRESETS)}")

    base = BUILD_PRESETS[preset or "desktop"]
    effective_128mib = bool(enforce_max_buffer_128mib or preset in ("browser", "mobile"))

    r_moe_quant = moe_quant if moe_quant is not None else str(base["moe_quant"])
    r_max_seq_len = int(max_seq_len) if max_seq_len is not None else int(base["max_seq_len"])
    r_weights_layout = weights_layout if weights_layout is not None else str(base["weights_layout"])
    r_vocab_quant = (
        vocab_quant
        if vocab_quant is not None
        else ("int4_b32" if effective_128mib else str(base["vocab_quant"]))
    )
    r_vision_chunk_h = (
        int(vision_chunk_h)
        if vision_chunk_h is not None
        else (2 if effective_128mib else int(base["vision_chunk_h"]))
    )
    r_vision_pv_tiles = int(vision_pv_tiles) if vision_pv_tiles is not None else int(base["vision_pv_tiles"])

    if r_moe_quant not in MOE_QUANT_PRESETS:
        raise ValueError(f"Unknown --moe-quant {r_moe_quant}")
    if vision_weight_precision not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported --vision-weights {vision_weight_precision}")
    if vision_act_dtype not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported --vision-act-dtype {vision_act_dtype}")
    if r_weights_layout not in WEIGHTS_LAYOUT_CHOICES:
        raise ValueError(f"Unsupported --weights-layout {r_weights_layout}")
    if r_vocab_quant not in VOCAB_QUANT_CHOICES:
        raise ValueError(f"Unsupported --vocab-quant {r_vocab_quant}")
    if r_max_seq_len < prefill_len + 256:
        raise ValueError(f"--max-seq-len ({r_max_seq_len}) must exceed prefill_len + 256 ({prefill_len + 256})")
    if r_weights_layout == "all_inline" and r_moe_quant == "int8_ch":
        raise ValueError(
            "weights_layout='all_inline' is incompatible with moe_quant='int8_ch' "
            "(2.79 GB inline decoder exceeds the 2 GiB FlatBuffer 32-bit offset ceiling). "
            "Use --moe-quant int4_b32 or int4_b128 for all-inline browser bundles."
        )

    if effective_128mib:
        if r_max_seq_len > MAX_SEQ_LEN_128MIB:
            raise ValueError(
                f"128 MiB buffer limit violation: max_seq_len={r_max_seq_len} exceeds {MAX_SEQ_LEN_128MIB} "
                f"(FP32 KV cache [1, 10, {r_max_seq_len}, 128] = {r_max_seq_len * 5120 / (1024 * 1024):.2f} MiB > 128 MiB)."
            )
        if vision_act_dtype == "fp32":
            raise ValueError(
                "128 MiB buffer limit violation: vision_act_dtype='fp32' produces >128 MiB SAM attention buffers "
                "at 2048x2048; use --vision-act-dtype fp16."
            )
        if r_vocab_quant == "int8_ch":
            raise ValueError(
                "128 MiB buffer limit violation: vocab_quant='int8_ch' produces 157.81 MiB embed_tokens & lm_head "
                "weights (> 128 MiB); use --vocab-quant int4_b32, int4_ch, or split_int8."
            )
        if r_vision_chunk_h > 2:
            raise ValueError(
                f"128 MiB buffer limit violation: vision_chunk_h={r_vision_chunk_h} produces "
                f"{12 * (r_vision_chunk_h * 128) * 16384 * 2 / (1024 * 1024):.1f} MiB SAM attention score buffers (> 128 MiB); "
                "use --vision-chunk-h 2."
            )

    return {
        "preset": preset,
        "moe_quant": r_moe_quant,
        "max_seq_len": r_max_seq_len,
        "prefill_len": int(prefill_len),
        "vision_weight_precision": vision_weight_precision,
        "vision_act_dtype": vision_act_dtype,
        "vision_chunk_h": r_vision_chunk_h,
        "vision_pv_tiles": r_vision_pv_tiles,
        "weights_layout": r_weights_layout,
        "vocab_quant": r_vocab_quant,
        "enforce_max_buffer_128mib": effective_128mib,
    }


def build_standalone_unlimited_svg(
    checkpoint_dir: Path,
    output_litertlm: Path,
    *,
    moe_quant: str | None = None,
    max_seq_len: int | None = None,
    prefill_len: int = 1060,
    vision_weight_precision: str = "fp16",
    vision_act_dtype: str = "fp16",
    vision_chunk_h: int | None = None,
    vision_pv_tiles: int | None = None,
    vision_clip_sdpa: bool = True,
    vision_dfs_schedule: bool = True,
    use_gpu_sdpa_composites: bool = True,
    weights_layout: str | None = None,
    vocab_quant: str | None = None,
    preset: str | None = None,
    enforce_max_buffer_128mib: bool = False,
    reuse_vision_dir: Path | None = None,
    source_date_epoch: int | None = None,
) -> dict:
    resolved = resolve_preset_options(
        preset=preset,
        moe_quant=moe_quant,
        max_seq_len=max_seq_len,
        prefill_len=prefill_len,
        vision_weight_precision=vision_weight_precision,
        vision_act_dtype=vision_act_dtype,
        vision_chunk_h=vision_chunk_h,
        vision_pv_tiles=vision_pv_tiles,
        weights_layout=weights_layout,
        vocab_quant=vocab_quant,
        enforce_max_buffer_128mib=enforce_max_buffer_128mib,
    )
    moe_quant = str(resolved["moe_quant"])
    max_seq_len = int(resolved["max_seq_len"])
    prefill_len = int(resolved["prefill_len"])
    vision_weight_precision = str(resolved["vision_weight_precision"])
    vision_act_dtype = str(resolved["vision_act_dtype"])
    vision_chunk_h = int(resolved["vision_chunk_h"])
    vision_pv_tiles = int(resolved["vision_pv_tiles"])
    weights_layout = str(resolved["weights_layout"])
    vocab_quant = str(resolved["vocab_quant"])
    effective_128mib = bool(resolved["enforce_max_buffer_128mib"])

    st_path = checkpoint_dir / "model-00001-of-000001.safetensors"
    tok_path = checkpoint_dir / "tokenizer.json"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing safetensors: {st_path}")
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer.json: {tok_path}")

    ckpt_fp = compute_checkpoint_fingerprint(st_path)
    moe_bits, moe_gran = MOE_QUANT_PRESETS[moe_quant]
    cfg = UnlimitedSVGDecoderConfig(export_max_seq_len=max_seq_len)
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"standalone_{moe_quant}_{max_seq_len}_") as td:
        work = Path(td)

        # 1. Checkpoint-fingerprinted atomic cache for vision encoder, adapter, and embedder
        cache_ns: Path | None = None
        if reuse_vision_dir is not None:
            cache_ns = reuse_vision_dir / f"{ckpt_fp[:16]}_{EXPORTER_CACHE_VER}"
            cache_ns.mkdir(parents=True, exist_ok=True)
        v_key = f"vis_{vision_weight_precision}_ch{vision_chunk_h}_t{vision_pv_tiles}_sdpa{int(vision_clip_sdpa)}_dfs{int(vision_dfs_schedule)}"
        vis_enc_path = (cache_ns / f"{v_key}.tflite") if cache_ns else (work / "vision_encoder.tflite")
        vis_adp_path = (cache_ns / "vision_adapter.tflite") if cache_ns else (work / "vision_adapter.tflite")

        embed_quant = "int4_b32" if vocab_quant == "split_int8" else vocab_quant
        externalize_weights = weights_layout == "external"
        emb_subdir = f"embedder_{embed_quant}_{weights_layout}"
        emb_dir = (cache_ns / emb_subdir) if cache_ns else (work / emb_subdir)
        if externalize_weights:
            emb_model_path = emb_dir / "ext" / "model.tflite"
            emb_weights_path: Path | None = emb_dir / "ext" / "tflite_weights"
        else:
            emb_model_path = emb_dir / f"embedder_{embed_quant}.tflite"
            emb_weights_path = None

        t0 = time.perf_counter()
        if cache_ns is not None and _verify_cached_file(vis_enc_path):
            vis_info = {"reused_cache": str(vis_enc_path), "final_bytes": vis_enc_path.stat().st_size}
            print(f"[1/6] Reusing verified cached DeepEncoder: {vis_enc_path} ({vis_enc_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        else:
            print(f"[1/6] Exporting standalone 2048x2048 DeepEncoder ({v_key}) from {st_path.name}...", flush=True)
            vis_stage = work / "vis_export.tflite" if cache_ns is not None else vis_enc_path
            vis_info = export_vision_encoder_standalone(
                st_path,
                vis_stage,
                work / "vis_tmp",
                image_size=2048,
                global_chunk_h=vision_chunk_h,
                pv_tiles=vision_pv_tiles,
                use_clip_sdpa=vision_clip_sdpa,
                weight_precision=vision_weight_precision,
                compress_pos_embed=(vision_weight_precision == "fp16"),
                dfs_schedule=vision_dfs_schedule,
            )
            if cache_ns is not None:
                _commit_atomic_cache_file(vis_stage, vis_enc_path)
            print(f"      Vision encoder: {vis_enc_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

        if cache_ns is not None and _verify_cached_file(vis_adp_path):
            adp_info = {"reused_cache": str(vis_adp_path), "final_bytes": vis_adp_path.stat().st_size}
        else:
            print("[2/6] Exporting GPU-native vision adapter (zero BROADCAST_TO)...", flush=True)
            adp_stage = work / "vis_adp_export.tflite" if cache_ns is not None else vis_adp_path
            adp_info = export_vision_adapter_standalone(st_path, adp_stage)
            if cache_ns is not None:
                _commit_atomic_cache_file(adp_stage, vis_adp_path)

        emb_cached = (
            cache_ns is not None
            and _verify_cached_file(emb_model_path)
            and (emb_weights_path is None or _verify_cached_file(emb_weights_path))
        )
        if emb_cached:
            emb_info = {
                "reused_cache": str(emb_dir),
                "quant": embed_quant,
                "model_bytes": emb_model_path.stat().st_size,
                "weights_bytes": emb_weights_path.stat().st_size if emb_weights_path else 0,
            }
        else:
            print(f"[3/6] Exporting standalone {embed_quant} token embedder (externalize={externalize_weights})...", flush=True)
            emb_stage_dir = work / "emb_stage" if cache_ns is not None else emb_dir
            stage_m, stage_w, emb_info = export_embedder_standalone(
                st_path, emb_stage_dir, quant=embed_quant, externalize=externalize_weights
            )
            if cache_ns is not None:
                _commit_atomic_cache_file(stage_m, emb_model_path)
                if stage_w is not None and emb_weights_path is not None:
                    _commit_atomic_cache_file(stage_w, emb_weights_path)
            else:
                emb_model_path, emb_weights_path = stage_m, stage_w

        # 4. Export multi-signature sparse decoder stub (prefill_1060 + decode, configurable max_seq_len)
        t1 = time.perf_counter()
        split_lm_head = vocab_quant == "split_int8"
        print(
            f"[4/6] Exporting sparse decoder stub (preset={preset or 'custom'}, moe={moe_quant}, "
            f"vocab={vocab_quant}, layout={weights_layout}, max_seq_len={max_seq_len}, "
            f"prefill={prefill_len}, gpu_sdpa={use_gpu_sdpa_composites})...",
            flush=True,
        )
        stub_dec = SparseUnlimitedSVGDecoder(
            cfg,
            max_seq_len=max_seq_len,
            placeholder_moe=True,
            two_consumer_guard=False,
            use_gpu_sdpa_composites=use_gpu_sdpa_composites,
            split_lm_head=split_lm_head,
        ).eval()
        stub_dec.load_from_safetensors(st_path, load_moe_experts=False)

        prefill_wrap = DecoderSignatureWrapper(stub_dec, return_logits=not use_gpu_sdpa_composites).eval()
        decode_wrap = DecoderSignatureWrapper(stub_dec, return_logits=True).eval()
        prefill_kw = make_sample_kwargs(
            cfg, seq_len=prefill_len, max_seq_len=max_seq_len, use_gpu_sdpa_composites=use_gpu_sdpa_composites
        )
        decode_kw = make_sample_kwargs(
            cfg, seq_len=1, max_seq_len=max_seq_len, use_gpu_sdpa_composites=use_gpu_sdpa_composites
        )

        stub_path = work / "decoder_stub_fp32.tflite"
        edge = (
            litert_torch.signature(f"prefill_{prefill_len}", prefill_wrap, sample_kwargs=prefill_kw)
            .signature("decode", decode_wrap, sample_kwargs=decode_kw)
            .convert()
        )
        edge.export(str(stub_path))
        del stub_dec, prefill_wrap, decode_wrap, edge

        quant_stub_path = work / "decoder_stub_fc_quant.tflite"
        quantize_tflite(stub_path, quant_stub_path, build_non_moe_fc_int8_recipe(lm_head_quant=vocab_quant))
        stub_path.unlink(missing_ok=True)
        print(f"      Quantized stub: {quant_stub_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t1:.1f}s", flush=True)

        # 5. Graft 11 MoE layers & optionally externalize non-MoE FCs (keeping MoE + Float32 RopeTable inline)
        t2 = time.perf_counter()
        grafted_path = work / f"decoder_sparse_{moe_quant}.tflite"
        print(f"[5/6] Grafting 11 MoE layers x 64 experts ({moe_bits}-bit {moe_gran})...", flush=True)
        loader, st_handle = make_safetensors_moe_loader(st_path, cfg)
        try:
            graft_info = graft_moe_weights(
                quant_stub_path,
                grafted_path,
                loader,
                cfg,
                num_bits=moe_bits,
                granularity_name=moe_gran,
            )
        finally:
            del st_handle
        quant_stub_path.unlink(missing_ok=True)

        if externalize_weights:
            ext_dir = work / "ext_decoder"
            ext_model_path, ext_weights_path = externalize_keeping_float_embeddings_and_moe_inline(
                grafted_path, ext_dir, group_name="tflite_weights", threshold=256
            )
            grafted_path.unlink(missing_ok=True)
        else:
            # Materialize any appended buffers directly into the FlatBuffer so WebGPU / LiteRT-LM
            # sees a single self-contained all-inline TFLiteModel with zero TFLiteWeights section.
            ext_model_path = work / f"decoder_sparse_{moe_quant}_allinline.tflite"
            import flatbuffers as _fb
            from litert_lm_builder import externalize_tflite_flatbuffer as _ext_mod
            from litert_lm_builder import tflite_schema_py_generated as _tfl_s

            raw_g = grafted_path.read_bytes()
            mt = _tfl_s.ModelT.InitFromPackedBuf(raw_g, 0)
            _ext_mod._materialize_appended_buffer_data(mt, raw_g)
            _ext_mod._materialize_appended_custom_options(mt, raw_g)
            fb_b = _fb.Builder(1024 * 1024)
            fb_off = mt.Pack(fb_b)
            fb_b.Finish(fb_off, file_identifier=b"TFL3")
            packed_bytes = bytes(fb_b.Output())
            if len(packed_bytes) > FLATBUFFER_MAX_BYTES:
                raise ValueError(
                    f"All-inline decoder FlatBuffer size {len(packed_bytes)} exceeds 2 GiB FlatBuffer limit."
                )
            ext_model_path.write_bytes(packed_bytes)
            del raw_g, mt, packed_bytes
            grafted_path.unlink(missing_ok=True)
            ext_weights_path = None

        # 6. Write LlmMetadataProto, run mandatory post-export validation & 128 MiB audit, and pack .litertlm
        meta_pb = write_unlimited_svg_llm_metadata(
            work / "llm_metadata.pb", max_num_tokens=max_seq_len, image_size=2048
        )
        dec_validation = validate_exported_decoder_graph(
            ext_model_path,
            config=cfg,
            moe_quant=moe_quant,
            vocab_quant=vocab_quant,
            max_seq_len=max_seq_len,
            use_gpu_sdpa_composites=use_gpu_sdpa_composites,
            embedder_tflite_path=emb_model_path,
            llm_metadata_pb_path=meta_pb,
        )
        dec_w_bytes = ext_weights_path.stat().st_size if ext_weights_path else 0
        print(
            f"      Decoder validated ({time.perf_counter() - t2:.1f}s): model={ext_model_path.stat().st_size / 1e6:.2f} MB, "
            f"weights={dec_w_bytes / 1e6:.2f} MB, moe_ops={dec_validation['prefill_moe_ops']}+{dec_validation['decode_moe_ops']}",
            flush=True,
        )

        buffer_audits: dict[str, Any] = {}
        if effective_128mib:
            all_violations: list[tuple[str, float]] = []
            for mtype, mpath, pact in (
                ("tf_lite_prefill_decode", ext_model_path, "fp32"),
                ("tf_lite_embedder", emb_model_path, "fp32"),
                ("tf_lite_vision_encoder", vis_enc_path, vision_act_dtype),
                ("tf_lite_vision_adapter", vis_adp_path, "fp32"),
            ):
                aud = audit_tflite_active_buffers(
                    mpath,
                    model_type=mtype,
                    prefer_activation_type=pact,
                    max_buffer_bytes=MAX_BUFFER_128MIB_BYTES,
                )
                buffer_audits[mtype] = aud
                all_violations.extend(aud["violations"])
            if all_violations:
                raise ValueError(
                    f"128 MiB static active-buffer audit failed with {len(all_violations)} violation(s): {all_violations}"
                )

        print(f"[6/6] Packing standalone .litertlm -> {output_litertlm}...", flush=True)
        det_seed = (
            f"unlimited-svg:standalone:{ckpt_fp}:{EXPORTER_CACHE_VER}:{preset or 'custom'}:"
            f"{moe_quant}:{vocab_quant}:{weights_layout}:{max_seq_len}:{prefill_len}:"
            f"{vision_weight_precision}:{vision_act_dtype}:{vision_chunk_h}:{vision_pv_tiles}:"
            f"{vision_clip_sdpa}:{vision_dfs_schedule}:{use_gpu_sdpa_composites}:"
            f"{_sha256_file(tok_path)}:{_sha256_file(meta_pb)}:"
            f"{_sha256_file(ext_model_path)}:{_sha256_file(emb_model_path)}:"
            f"{_sha256_file(vis_enc_path)}:{_sha256_file(vis_adp_path)}"
        )
        det_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, det_seed))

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
                key="StandaloneBuild",
                value=(
                    f"baidu/Unlimited-SVG standalone preset={preset or 'custom'} sparse-moe={moe_quant} "
                    f"vocab={vocab_quant} layout={weights_layout} ctx={max_seq_len} "
                    f"vis_w={vision_weight_precision} vis_act={vision_act_dtype} "
                    f"vis_ch={vision_chunk_h} vis_pvt={vision_pv_tiles} sdpa={use_gpu_sdpa_composites}"
                ),
                dtype=litertlm_builder.DType.STRING,
            )
        )
        builder.add_llm_metadata(str(meta_pb))
        builder.add_hf_tokenizer(str(tok_path))
        # Decoder MUST keep prefer_activation_type="fp32" (Task 2 invariant!)
        builder.add_tflite_model(
            str(ext_model_path),
            model_type="tf_lite_prefill_decode",
            prefer_activation_type="fp32",
        )
        builder.add_tflite_model(
            str(emb_model_path),
            model_type="tf_lite_embedder",
            prefer_activation_type="fp32",
        )
        builder.add_tflite_model(
            str(vis_enc_path),
            model_type="tf_lite_vision_encoder",
            prefer_activation_type=vision_act_dtype,
        )
        builder.add_tflite_model(
            str(vis_adp_path),
            model_type="tf_lite_vision_adapter",
            prefer_activation_type="fp32",
        )
        if ext_weights_path is not None:
            builder.add_tflite_weights(str(ext_weights_path), model_type="tf_lite_prefill_decode")
        if emb_weights_path is not None:
            builder.add_tflite_weights(str(emb_weights_path), model_type="tf_lite_embedder")

        output_litertlm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = _atomic_tmp_path(output_litertlm)
        try:
            with _source_date_epoch_env(source_date_epoch):
                with tmp_out.open("wb") as out_f:
                    builder.build(out_f, weights_in_model_graph=True)
            os.replace(tmp_out, output_litertlm)
        except BaseException:
            tmp_out.unlink(missing_ok=True)
            raise

        summary = {
            "output": str(output_litertlm),
            "size_bytes": output_litertlm.stat().st_size,
            "sha256": _sha256_file(output_litertlm),
            "checkpoint_fingerprint": ckpt_fp,
            "exporter_cache_version": EXPORTER_CACHE_VER,
            "standalone_from_baidu_checkpoint": True,
            "preset": preset or "custom",
            "enforce_max_buffer_128mib": effective_128mib,
            "moe_quant": moe_quant,
            "vocab_quant": vocab_quant,
            "embedder_quant": embed_quant,
            "weights_layout": weights_layout,
            "max_seq_len": max_seq_len,
            "prefill_len": prefill_len,
            "decoder_prefer_activation_type": "fp32",
            "vision_weight_precision": vision_weight_precision,
            "vision_prefer_activation_type": vision_act_dtype,
            "vision_chunk_h": vision_chunk_h,
            "vision_pv_tiles": vision_pv_tiles,
            "vision_clip_sdpa": vision_clip_sdpa,
            "vision_dfs_schedule": vision_dfs_schedule,
            "vision_encoder_bytes": vis_enc_path.stat().st_size,
            "vision_adapter_bytes": vis_adp_path.stat().st_size,
            "embedder_bytes": emb_model_path.stat().st_size + (emb_weights_path.stat().st_size if emb_weights_path else 0),
            "decoder_model_bytes": ext_model_path.stat().st_size,
            "decoder_weights_bytes": dec_w_bytes,
            "decoder_validation": dec_validation,
            "buffer_audits": buffer_audits,
            "vision_export_info": vis_info,
            "total_build_s": round(time.perf_counter() - t_start, 2),
        }
        print(
            f"DONE in {summary['total_build_s']}s: {output_litertlm} "
            f"({summary['size_bytes'] / 1e9:.3f} GB, vis={summary['vision_encoder_bytes'] / 1e6:.1f} MB, "
            f"sha256={summary['sha256'][:16]}...)",
            flush=True,
        )
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baidu-unlimited-svg"))
    parser.add_argument(
        "--preset",
        choices=sorted(BUILD_PRESETS),
        default=None,
        help=(
            "Target deployment preset setting clean defaults (overridable via explicit flags): "
            "'desktop' (8K, external FCs, INT8 vocab, chunk_h=4), "
            "'browser' (8K, all-inline WebGPU, INT4-b32 vocab, chunk_h=2, strict <=128 MiB buffers), "
            "'mobile' (4K, external FCs, INT4-b32 vocab, chunk_h=2, strict <=128 MiB buffers)."
        ),
    )
    parser.add_argument("--moe-quant", choices=sorted(MOE_QUANT_PRESETS), default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--prefill-len", type=int, default=1060)
    parser.add_argument("--weights-layout", choices=WEIGHTS_LAYOUT_CHOICES, default=None)
    parser.add_argument(
        "--vocab-quant",
        choices=VOCAB_QUANT_CHOICES,
        default=None,
        help=(
            "Quantization for vocabulary tables: 'int8_ch' (INT8 channelwise lm_head + embed_tokens), "
            "'int4_b32' (INT4 blockwise-32 lm_head + embed_tokens), 'int4_ch' (INT4 channelwise), "
            "'split_int8' (splits lm_head into two INT8 channelwise halves <=79 MiB each + INT4-b32 embed_tokens)."
        ),
    )
    parser.add_argument(
        "--max-buffer-128mib",
        action="store_true",
        help=(
            "Strictly enforce <= 128 MiB active GPU buffers: defaults vision_chunk_h=2 and vocab_quant=int4_b32, "
            "rejects incompatible overrides (max_seq_len>26214, vision_act_dtype=fp32, vocab_quant=int8_ch), "
            "and runs a mandatory static active-buffer audit before finalizing."
        ),
    )
    parser.add_argument("--vision-weights", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-act-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-chunk-h", type=int, default=None)
    parser.add_argument("--vision-pv-tiles", type=int, default=None)
    parser.add_argument("--no-clip-sdpa", action="store_true")
    parser.add_argument("--no-dfs-schedule", action="store_true")
    parser.add_argument("--reuse-vision-dir", type=Path, default=Path("artifacts/m4_vision_cache"))
    parser.add_argument(
        "--no-vision-cache",
        action="store_true",
        help="Export vision encoder, vision adapter, and embedder completely from scratch (ignores --reuse-vision-dir).",
    )
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=None,
        help="Fixed Unix timestamp for deterministic whole-file .litertlm output (also honors SOURCE_DATE_EPOCH env var).",
    )
    parser.add_argument("--out", "--output", dest="out", type=Path, required=True)
    args = parser.parse_args()

    resolved = resolve_preset_options(
        preset=args.preset,
        moe_quant=args.moe_quant,
        max_seq_len=args.max_seq_len,
        prefill_len=args.prefill_len,
        vision_weight_precision=args.vision_weights,
        vision_act_dtype=args.vision_act_dtype,
        vision_chunk_h=args.vision_chunk_h,
        vision_pv_tiles=args.vision_pv_tiles,
        weights_layout=args.weights_layout,
        vocab_quant=args.vocab_quant,
        enforce_max_buffer_128mib=args.max_buffer_128mib,
    )

    summary = build_standalone_unlimited_svg(
        args.checkpoint,
        args.out,
        moe_quant=resolved["moe_quant"],
        max_seq_len=resolved["max_seq_len"],
        prefill_len=resolved["prefill_len"],
        vision_weight_precision=resolved["vision_weight_precision"],
        vision_act_dtype=resolved["vision_act_dtype"],
        vision_chunk_h=resolved["vision_chunk_h"],
        vision_pv_tiles=resolved["vision_pv_tiles"],
        vision_clip_sdpa=not args.no_clip_sdpa,
        vision_dfs_schedule=not args.no_dfs_schedule,
        weights_layout=resolved["weights_layout"],
        vocab_quant=resolved["vocab_quant"],
        preset=args.preset,
        enforce_max_buffer_128mib=resolved["enforce_max_buffer_128mib"],
        reuse_vision_dir=None if args.no_vision_cache else args.reuse_vision_dir,
        source_date_epoch=args.source_date_epoch,
    )
    args.out.with_suffix(".build.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
