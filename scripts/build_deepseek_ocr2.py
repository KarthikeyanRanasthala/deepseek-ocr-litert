#!/usr/bin/env python3
"""Standalone `deepseek-ai/DeepSeek-OCR-2` `.litertlm` builder (Milestone 8A).

Exports every component directly from `deepseek-ai/DeepSeek-OCR-2` (`model-00001-of-000001.safetensors`
and `tokenizer.json`, Apache License 2.0) with zero dependency on third-party `.litertlm` artifacts:
1. `LlmMetadataProto` (`FastVlm 1024x1024`, `GREEDY`, plain prompt pass-through, configurable `max_num_tokens`)
2. `HF_Tokenizer_Zlib` (compressed directly from `deepseek-ai/DeepSeek-OCR-2/tokenizer.json`)
3. `tf_lite_embedder` (INT8 channelwise or INT4-b32, externalized or all-inline)
4. `tf_lite_vision_encoder` (`DeepEncoderV2`: SAM ViT-B `1024x1024` `net_3=896` + 24-layer
   Qwen2-0.5B visual causal flow + `896->1280` linear projector; FP16 or FP32 weights/activations)
5. `tf_lite_vision_adapter` (`[1, 256, 1280] -> [1, 257, 1280]`, single `view_seperator`, zero `BROADCAST_TO`)
6. `tf_lite_prefill_decode` (12-layer sparse `CUSTOM "moe"` INT8/INT4-b32/INT4-b128 +
   `odml.cache_update` + `odml.sdpa_transposed` + inline FP32 NeoX RoPE table +
   mandatory `prefer_activation_type: fp32` on the decoder).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import litert_torch
from litert_lm_builder import litertlm_builder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sparse_decoder import (  # noqa: E402
    MOE_QUANT_PRESETS,
    build_non_moe_fc_int8_recipe,
    externalize_keeping_float_embeddings_and_moe_inline,
    validate_exported_decoder_graph,
)
from build_unlimited_svg import (  # noqa: E402
    FLATBUFFER_MAX_BYTES,
    MAX_BUFFER_128MIB_BYTES,
    MAX_SEQ_LEN_128MIB,
    VOCAB_QUANT_CHOICES,
    WEIGHTS_LAYOUT_CHOICES,
    _atomic_tmp_path,
    _commit_atomic_cache_file,
    _sha256_file,
    _source_date_epoch_env,
    _verify_cached_file,
    audit_tflite_active_buffers,
    compute_checkpoint_fingerprint,
)
from deepseek_ocr_litert.config import (
    DeepEncoderV2Config,
    DeepSeekOCRDecoderConfig,
    MODEL_PROFILES,
)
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
    export_vision_adapter_v2_standalone,
    export_vision_encoder_v2_standalone,
    write_deepseek_ocr_llm_metadata,
)

EXPORTER_CACHE_VER = "ocr2_v2"
DEFAULT_SOURCE_DATE_EPOCH = 1797897600  # 2026-12-22T00:00:00Z (deterministic reproducible zip/container epoch)
NATIVE_MAX_POSITION_EMBEDDINGS = 8192

OCR2_BUILD_PRESETS: dict[str, dict[str, object]] = {
    "desktop": {
        "moe_quant": "int4_b32",
        "max_seq_len": 8192,
        "prefill_len": 256,
        "weights_layout": "external",
        "vocab_quant": "int8_ch",
        "vision_chunk_h": 8,
        "vision_pv_tiles": 16,
    },
    "browser": {
        "moe_quant": "int4_b32",
        "max_seq_len": 8192,
        "prefill_len": 256,
        "weights_layout": "all_inline",
        "vocab_quant": "int4_b32",
        "vision_chunk_h": 8,
        "vision_pv_tiles": 16,
    },
    "mobile": {
        "moe_quant": "int4_b32",
        "max_seq_len": 4096,
        "prefill_len": 256,
        "weights_layout": "external",
        "vocab_quant": "int4_b32",
        "vision_chunk_h": 8,
        "vision_pv_tiles": 16,
    },
}


def resolve_ocr2_preset_options(
    *,
    preset: str | None = None,
    image_size: int = 1024,
    moe_quant: str | None = None,
    max_seq_len: int | None = None,
    prefill_len: int | None = None,
    vision_weight_precision: str = "fp16",
    vision_act_dtype: str = "fp16",
    vision_chunk_h: int | None = None,
    vision_pv_tiles: int | None = None,
    weights_layout: str | None = None,
    vocab_quant: str | None = None,
    enforce_max_buffer_128mib: bool = False,
    allow_context_extrapolation: bool = False,
) -> dict[str, Any]:
    """Resolves and validates DeepSeek-OCR-2 build options and 128 MiB / 2 GiB invariants."""
    if preset is not None and preset not in OCR2_BUILD_PRESETS:
        raise ValueError(f"Unknown --preset {preset!r}; choose from {sorted(OCR2_BUILD_PRESETS)}")
    if image_size not in (1024, 768):
        raise ValueError(f"DeepSeek-OCR-2 supports --image-size 1024 or 768; got {image_size}")

    base = OCR2_BUILD_PRESETS[preset or "desktop"]
    effective_128mib = bool(enforce_max_buffer_128mib or preset in ("browser", "mobile"))

    r_moe_quant = moe_quant if moe_quant is not None else str(base["moe_quant"])
    r_max_seq_len = int(max_seq_len) if max_seq_len is not None else int(base["max_seq_len"])
    r_prefill_len = int(prefill_len) if prefill_len is not None else int(base["prefill_len"])
    r_weights_layout = weights_layout if weights_layout is not None else str(base["weights_layout"])
    r_vocab_quant = (
        vocab_quant
        if vocab_quant is not None
        else ("int4_b32" if effective_128mib else str(base["vocab_quant"]))
    )

    vcfg = DeepEncoderV2Config(image_size=image_size)
    default_ch = int(base["vision_chunk_h"]) if image_size == 1024 else 6
    default_pvt = int(base["vision_pv_tiles"]) if image_size == 1024 else 9
    r_vision_chunk_h = int(vision_chunk_h) if vision_chunk_h is not None else default_ch
    r_vision_pv_tiles = int(vision_pv_tiles) if vision_pv_tiles is not None else default_pvt

    if r_prefill_len <= 0:
        raise ValueError(f"--prefill-len must be > 0; got {r_prefill_len}")
    if r_max_seq_len <= 0:
        raise ValueError(f"--max-seq-len must be > 0; got {r_max_seq_len}")
    if r_max_seq_len > NATIVE_MAX_POSITION_EMBEDDINGS and not allow_context_extrapolation:
        raise ValueError(
            f"--max-seq-len ({r_max_seq_len}) exceeds DeepSeek-OCR-2 native max_position_embeddings "
            f"({NATIVE_MAX_POSITION_EMBEDDINGS}). Pass --allow-context-extrapolation for experimental runs."
        )
    if r_vision_chunk_h <= 0:
        raise ValueError(f"--vision-chunk-h must be > 0; got {r_vision_chunk_h}")
    if r_vision_pv_tiles <= 0:
        raise ValueError(f"--vision-pv-tiles must be > 0; got {r_vision_pv_tiles}")
    if vcfg.sam_grid % r_vision_chunk_h != 0:
        raise ValueError(
            f"--vision-chunk-h ({r_vision_chunk_h}) must divide SAM grid ({vcfg.sam_grid}) for image_size={image_size}."
        )
    if (vcfg.sam_grid * vcfg.sam_grid) % r_vision_pv_tiles != 0:
        raise ValueError(
            f"--vision-pv-tiles ({r_vision_pv_tiles}) must divide SAM tokens ({vcfg.sam_grid**2})."
        )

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
    if r_max_seq_len < r_prefill_len + 256:
        raise ValueError(f"--max-seq-len ({r_max_seq_len}) must exceed prefill_len + 256 ({r_prefill_len + 256})")
    if r_weights_layout == "all_inline" and r_moe_quant == "int8_ch":
        raise ValueError(
            "weights_layout='all_inline' is incompatible with moe_quant='int8_ch' "
            "(> 2 GiB FlatBuffer 32-bit offset ceiling). Use --moe-quant int4_b32 or int4_b128."
        )

    if effective_128mib:
        if r_max_seq_len > MAX_SEQ_LEN_128MIB:
            raise ValueError(
                f"128 MiB buffer limit violation: max_seq_len={r_max_seq_len} exceeds {MAX_SEQ_LEN_128MIB}."
            )
        if r_vocab_quant == "int8_ch":
            raise ValueError(
                "128 MiB buffer limit violation: vocab_quant='int8_ch' produces 157.81 MiB vocab weights (> 128 MiB); "
                "use --vocab-quant int4_b32, int4_ch, or split_int8."
            )
        bpe = 2 if vision_act_dtype == "fp16" else 4
        sam_scores_bytes = 12 * (r_vision_chunk_h * vcfg.sam_grid) * (vcfg.sam_grid * vcfg.sam_grid) * bpe
        if sam_scores_bytes > MAX_BUFFER_128MIB_BYTES:
            raise ValueError(
                f"128 MiB buffer limit violation: SAM global attention scores with chunk_h={r_vision_chunk_h}, "
                f"act={vision_act_dtype} require {sam_scores_bytes / (1024 * 1024):.1f} MiB (> 128 MiB)."
            )

    return {
        "preset": preset,
        "image_size": image_size,
        "moe_quant": r_moe_quant,
        "max_seq_len": r_max_seq_len,
        "prefill_len": r_prefill_len,
        "vision_weight_precision": vision_weight_precision,
        "vision_act_dtype": vision_act_dtype,
        "vision_chunk_h": r_vision_chunk_h,
        "vision_pv_tiles": r_vision_pv_tiles,
        "weights_layout": r_weights_layout,
        "vocab_quant": r_vocab_quant,
        "enforce_max_buffer_128mib": effective_128mib,
    }


def build_standalone_deepseek_ocr2(
    checkpoint_dir: Path,
    output_litertlm: Path,
    *,
    preset: str | None = None,
    image_size: int = 1024,
    moe_quant: str | None = None,
    max_seq_len: int | None = None,
    prefill_len: int | None = None,
    vision_weight_precision: str = "fp16",
    vision_act_dtype: str = "fp16",
    vision_chunk_h: int | None = None,
    vision_pv_tiles: int | None = None,
    vision_dfs_schedule: bool = True,
    use_gpu_sdpa_composites: bool = True,
    weights_layout: str | None = None,
    vocab_quant: str | None = None,
    enforce_max_buffer_128mib: bool = False,
    allow_context_extrapolation: bool = False,
    sam_var_scale: float = 1.0,
    qwen2_adaptive_fp16: bool = True,
    qwen2_var_scale: float | None = None,
    reuse_vision_dir: Path | None = None,
    source_date_epoch: int | None = DEFAULT_SOURCE_DATE_EPOCH,
) -> dict[str, Any]:
    resolved = resolve_ocr2_preset_options(
        preset=preset,
        image_size=image_size,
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
        allow_context_extrapolation=allow_context_extrapolation,
    )
    image_size = int(resolved["image_size"])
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
    profile = MODEL_PROFILES["deepseek_ocr_2"]
    vcfg = DeepEncoderV2Config(image_size=image_size)
    cfg = DeepSeekOCRDecoderConfig(
        max_position_embeddings=profile.max_position_embeddings,
        export_max_seq_len=max_seq_len,
    )
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"ocr2_{moe_quant}_{max_seq_len}_") as td:
        work = Path(td)

        lt_ver = getattr(litert_torch, "__version__", "unknown").replace("/", "_")
        q2_norm_tag = "adaptfp16" if (qwen2_adaptive_fp16 and qwen2_var_scale is None) else f"vs{qwen2_var_scale}"
        cache_ns: Path | None = None
        if reuse_vision_dir is not None:
            cache_ns = reuse_vision_dir / f"{ckpt_fp[:16]}_{EXPORTER_CACHE_VER}_lt{lt_ver}"
            cache_ns.mkdir(parents=True, exist_ok=True)
        v_key = (
            f"visv2_{image_size}_{vision_weight_precision}_ch{vision_chunk_h}_t{vision_pv_tiles}"
            f"_dfs{int(vision_dfs_schedule)}_svs{sam_var_scale}_q2{q2_norm_tag}"
        )
        vis_enc_path = (cache_ns / f"{v_key}.tflite") if cache_ns else (work / "vision_encoder.tflite")
        vis_adp_path = (
            (cache_ns / f"vision_adapter_v2_q{vcfg.num_queries}.tflite")
            if cache_ns
            else (work / "vision_adapter.tflite")
        )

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
            vis_info: dict[str, Any] = {"reused_cache": str(vis_enc_path), "final_bytes": vis_enc_path.stat().st_size}
            print(f"[1/6] Reusing verified cached DeepEncoderV2: {vis_enc_path} ({vis_enc_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        else:
            print(f"[1/6] Exporting standalone {image_size}x{image_size} DeepEncoderV2 ({v_key})...", flush=True)
            vis_stage = work / "vis_export.tflite" if cache_ns is not None else vis_enc_path
            vis_info = export_vision_encoder_v2_standalone(
                st_path,
                vis_stage,
                work / "vis_tmp",
                image_size=image_size,
                global_chunk_h=vision_chunk_h,
                pv_tiles=vision_pv_tiles,
                sam_var_scale=sam_var_scale,
                qwen2_adaptive_fp16=qwen2_adaptive_fp16,
                qwen2_var_scale=qwen2_var_scale,
                weight_precision=vision_weight_precision,
                compress_pos_embed=(vision_weight_precision == "fp16"),
                dfs_schedule=vision_dfs_schedule,
            )
            if cache_ns is not None:
                _commit_atomic_cache_file(vis_stage, vis_enc_path)
            print(f"      DeepEncoderV2: {vis_enc_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)

        if cache_ns is not None and _verify_cached_file(vis_adp_path):
            adp_info: dict[str, Any] = {"reused_cache": str(vis_adp_path), "final_bytes": vis_adp_path.stat().st_size}
        else:
            print(f"[2/6] Exporting DeepEncoderV2 vision adapter ({vcfg.num_queries} -> {vcfg.num_vision_tokens})...", flush=True)
            adp_stage = work / "vis_adp_export.tflite" if cache_ns is not None else vis_adp_path
            adp_info = export_vision_adapter_v2_standalone(
                st_path, adp_stage, num_queries=vcfg.num_queries, hidden_size=cfg.hidden_size
            )
            if cache_ns is not None:
                _commit_atomic_cache_file(adp_stage, vis_adp_path)

        emb_cached = (
            cache_ns is not None
            and _verify_cached_file(emb_model_path)
            and (emb_weights_path is None or _verify_cached_file(emb_weights_path))
        )
        if emb_cached:
            emb_info: dict[str, Any] = {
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

        # 4. Export multi-signature sparse decoder stub (prefill_256 + decode)
        t1 = time.perf_counter()
        split_lm_head = vocab_quant == "split_int8"
        print(
            f"[4/6] Exporting DeepSeek-OCR-2 sparse decoder stub (preset={preset or 'custom'}, moe={moe_quant}, "
            f"vocab={vocab_quant}, layout={weights_layout}, max_seq_len={max_seq_len}, prefill={prefill_len})...",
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

        # 5. Graft 11 MoE layers x 64 experts
        t2 = time.perf_counter()
        grafted_path = work / f"decoder_sparse_{moe_quant}.tflite"
        print(f"[5/6] Grafting 11 MoE layers x 64 experts ({moe_bits}-bit {moe_gran})...", flush=True)
        loader, st_handle = make_safetensors_moe_loader(st_path, cfg)
        try:
            graft_moe_weights(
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

        # 6. Validate, audit buffers, and pack .litertlm
        meta_pb = write_deepseek_ocr_llm_metadata(
            work / "llm_metadata.pb", max_num_tokens=max_seq_len, image_size=image_size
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

        print(f"[6/6] Packing standalone DeepSeek-OCR-2 .litertlm -> {output_litertlm}...", flush=True)
        det_seed = (
            f"deepseek-ocr-2:standalone:{ckpt_fp}:{EXPORTER_CACHE_VER}:{lt_ver}:{preset or 'custom'}:"
            f"{image_size}:{moe_quant}:{vocab_quant}:{weights_layout}:{max_seq_len}:{prefill_len}:"
            f"{vision_weight_precision}:{vision_act_dtype}:{vision_chunk_h}:{vision_pv_tiles}:"
            f"{sam_var_scale}:{q2_norm_tag}:{vision_dfs_schedule}:{use_gpu_sdpa_composites}:"
            f"{_sha256_file(tok_path)}:{_sha256_file(meta_pb)}:"
            f"{_sha256_file(ext_model_path)}:{_sha256_file(emb_model_path)}:"
            f"{_sha256_file(vis_enc_path)}:{_sha256_file(vis_adp_path)}"
        )
        det_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, det_seed))

        builder = litertlm_builder.LitertLmFileBuilder()
        builder.add_system_metadata(
            litertlm_builder.Metadata(key="uuid", value=det_uuid, dtype=litertlm_builder.DType.STRING)
        )
        builder.add_system_metadata(
            litertlm_builder.Metadata(
                key="StandaloneBuild",
                value=(
                    f"deepseek-ai/DeepSeek-OCR-2 standalone preset={preset or 'custom'} img={image_size} "
                    f"sparse-moe={moe_quant} vocab={vocab_quant} layout={weights_layout} ctx={max_seq_len} "
                    f"prefill={prefill_len} vis_w={vision_weight_precision} vis_act={vision_act_dtype} "
                    f"vis_ch={vision_chunk_h} vis_pvt={vision_pv_tiles}"
                ),
                dtype=litertlm_builder.DType.STRING,
            )
        )
        builder.add_llm_metadata(str(meta_pb))
        builder.add_hf_tokenizer(str(tok_path))
        builder.add_tflite_model(
            str(ext_model_path), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32"
        )
        builder.add_tflite_model(
            str(emb_model_path), model_type="tf_lite_embedder", prefer_activation_type="fp32"
        )
        builder.add_tflite_model(
            str(vis_enc_path), model_type="tf_lite_vision_encoder", prefer_activation_type=vision_act_dtype
        )
        builder.add_tflite_model(
            str(vis_adp_path), model_type="tf_lite_vision_adapter", prefer_activation_type="fp32"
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

        summary: dict[str, Any] = {
            "model_family": "deepseek_ocr_2",
            "upstream_repo": profile.repo_id,
            "upstream_license": profile.license_id,
            "output": str(output_litertlm),
            "size_bytes": output_litertlm.stat().st_size,
            "sha256": _sha256_file(output_litertlm),
            "checkpoint_fingerprint": ckpt_fp,
            "exporter_cache_version": EXPORTER_CACHE_VER,
            "litert_torch_version": lt_ver,
            "source_date_epoch": source_date_epoch,
            "qwen2_rmsnorm_mode": q2_norm_tag,
            "sam_var_scale": sam_var_scale,
            "preset": preset or "custom",
            "image_size": image_size,
            "vision_tokens": vcfg.num_vision_tokens,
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
            "vision_dfs_schedule": vision_dfs_schedule,
            "vision_encoder_bytes": vis_enc_path.stat().st_size,
            "vision_adapter_bytes": vis_adp_path.stat().st_size,
            "embedder_bytes": emb_model_path.stat().st_size + (emb_weights_path.stat().st_size if emb_weights_path else 0),
            "decoder_model_bytes": ext_model_path.stat().st_size,
            "decoder_weights_bytes": dec_w_bytes,
            "decoder_validation": dec_validation,
            "buffer_audits": buffer_audits,
            "vision_export_info": vis_info,
            "vision_adapter_info": adp_info,
            "embedder_export_info": emb_info,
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
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/deepseek-ocr-2"))
    parser.add_argument("--preset", choices=sorted(OCR2_BUILD_PRESETS), default=None)
    parser.add_argument("--image-size", type=int, choices=(1024, 768), default=1024)
    parser.add_argument("--moe-quant", choices=sorted(MOE_QUANT_PRESETS), default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--prefill-len", type=int, default=None)
    parser.add_argument("--weights-layout", choices=WEIGHTS_LAYOUT_CHOICES, default=None)
    parser.add_argument("--vocab-quant", choices=VOCAB_QUANT_CHOICES, default=None)
    parser.add_argument("--max-buffer-128mib", action="store_true")
    parser.add_argument("--allow-context-extrapolation", action="store_true")
    parser.add_argument("--vision-weights", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-act-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-chunk-h", type=int, default=None)
    parser.add_argument("--vision-pv-tiles", type=int, default=None)
    parser.add_argument("--no-dfs-schedule", action="store_true")
    parser.add_argument("--reuse-vision-dir", type=Path, default=Path("artifacts/ocr2_vision_cache"))
    parser.add_argument("--no-vision-cache", action="store_true")
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=DEFAULT_SOURCE_DATE_EPOCH,
        help=f"Deterministic packaging epoch (default: {DEFAULT_SOURCE_DATE_EPOCH}).",
    )
    parser.add_argument("--out", "--output", dest="out", type=Path, required=True)
    args = parser.parse_args()

    resolved = resolve_ocr2_preset_options(
        preset=args.preset,
        image_size=args.image_size,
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
        allow_context_extrapolation=args.allow_context_extrapolation,
    )
    summary = build_standalone_deepseek_ocr2(
        args.checkpoint,
        args.out,
        preset=args.preset,
        image_size=resolved["image_size"],
        moe_quant=resolved["moe_quant"],
        max_seq_len=resolved["max_seq_len"],
        prefill_len=resolved["prefill_len"],
        vision_weight_precision=resolved["vision_weight_precision"],
        vision_act_dtype=resolved["vision_act_dtype"],
        vision_chunk_h=resolved["vision_chunk_h"],
        vision_pv_tiles=resolved["vision_pv_tiles"],
        vision_dfs_schedule=not args.no_dfs_schedule,
        weights_layout=resolved["weights_layout"],
        vocab_quant=resolved["vocab_quant"],
        enforce_max_buffer_128mib=resolved["enforce_max_buffer_128mib"],
        allow_context_extrapolation=args.allow_context_extrapolation,
        reuse_vision_dir=None if args.no_vision_cache else args.reuse_vision_dir,
        source_date_epoch=args.source_date_epoch,
    )
    args.out.with_suffix(".build.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
