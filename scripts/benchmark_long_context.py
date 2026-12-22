#!/usr/bin/env python3
"""Milestone 5: Controlled 8K vs 16K vs 32K long-context GPU benchmark suite.

Tests cold/warm init, prefill tok/s, decode tok/s, unified `phys_footprint` scaling,
zero GPU->CPU fallback, SVG validity, SSIM, and >7,132-token completion on `dense_infographic.png`.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_litertlm  # noqa: E402
from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity  # noqa: E402


PROFILES = [
    ("m4_8k_int8", Path("artifacts/unlimited-svg-m4-8k-int8_ch.litertlm"), 8192, 7000),
    ("m5_16k_int8", Path("artifacts/unlimited-svg-m5-16k-int8_ch.litertlm"), 16384, 15000),
    ("m5_32k_int8", Path("artifacts/unlimited-svg-m5-32k-int8_ch.litertlm"), 32768, 30000),
    ("m4_8k_int4b32", Path("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm"), 8192, 7000),
    ("m5_16k_int4b32", Path("artifacts/unlimited-svg-m5-16k-int4_b32.litertlm"), 16384, 15000),
    ("m5_32k_int4b32", Path("artifacts/unlimited-svg-m5-32k-int4_b32.litertlm"), 32768, 30000),
]

FIXTURES = [
    Path("tests/fixtures/play_icon.png"),
    Path("tests/fixtures/unlimited_svg_logo.png"),
    Path("tests/fixtures/natural_photo_scene.png"),
    Path("tests/fixtures/dense_infographic.png"),
]


def main() -> int:
    svg_dir = Path("artifacts/milestone5_svgs")
    ren_dir = Path("artifacts/milestone5_renders")
    all_rows: list[dict[str, Any]] = []

    for tag, model_path, max_ctx, max_out in PROFILES:
        sz_gb = round(model_path.stat().st_size / 1e9, 3)
        print(f"\n=== [{tag}] {model_path.name} ({sz_gb} GB, ctx={max_ctx}, max_out={max_out}) ===", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"m5_{tag}_") as cdir_s:
            cdir = Path(cdir_s)
            # Cold run on play_icon
            first = FIXTURES[0]
            cold_svg = svg_dir / f"{tag}_{first.stem}_cold.svg"
            rc = benchmark_litertlm.run_one(
                model_path, first, max_ctx=max_ctx, max_out=max_out, cache_dir=cdir, out_svg=cold_svg
            )
            rc.update({"profile": tag, "cache_state": "cold", "model_size_gb": sz_gb, "max_out_cap": max_out})
            if rc.get("status") == "ok":
                rc["non_decoder_ttft_s"] = round(rc["wall_ttft_s"] - rc["decoder_ttft_s"], 3)
                if cold_svg.exists():
                    rc["visual_eval"] = evaluate_svg_visual_similarity(
                        first, cold_svg.read_text(), save_render_path=ren_dir / f"{tag}_{first.stem}_cold.png"
                    ).to_dict()
            all_rows.append(rc)
            _show(tag, rc)
            if rc.get("status") != "ok":
                continue

            # Warm runs across all 4 fixtures including dense_infographic (>8K stress test!)
            for fix in FIXTURES:
                wsvg = svg_dir / f"{tag}_{fix.stem}_warm.svg"
                rw = benchmark_litertlm.run_one(
                    model_path, fix, max_ctx=max_ctx, max_out=max_out, cache_dir=cdir, out_svg=wsvg
                )
                rw.update({"profile": tag, "cache_state": "warm", "model_size_gb": sz_gb, "max_out_cap": max_out})
                if rw.get("status") == "ok":
                    rw["non_decoder_ttft_s"] = round(rw["wall_ttft_s"] - rw["decoder_ttft_s"], 3)
                    if wsvg.exists():
                        rw["visual_eval"] = evaluate_svg_visual_similarity(
                            fix, wsvg.read_text(), save_render_path=ren_dir / f"{tag}_{fix.stem}_warm.png"
                        ).to_dict()
                all_rows.append(rw)
                _show(tag, rw)

    out_p = Path("artifacts/milestone5_long_context_eval.json")
    out_p.write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\nSaved Milestone 5 long-context benchmark report to {out_p}", flush=True)
    return 0


def _show(tag: str, r: dict[str, Any]) -> None:
    if r.get("status") != "ok":
        print(f"  [{tag:14s} | {r.get('cache_state','?'):4s} | {r.get('image','?'):22s}] {r.get('status')}", flush=True)
        return
    mem = r.get("memory", {})
    ve = r.get("visual_eval", {})
    print(
        f"  [{r['cache_state']:4s} | {r['image']:22s}] init={r['init_s']:5.2f}s vis={r['non_decoder_ttft_s']:4.2f}s "
        f"dec_ttft={r['decoder_ttft_s']:4.2f}s prefill={r['prefill_tok_s']:6.1f}t/s "
        f"tok={r['out_tokens']:5d}/{r['max_out_cap']} dec={r['decode_tok_s']:5.1f}t/s "
        f"wall={r['wall_total_s']:5.1f}s phys={mem.get('phys_footprint_gb',-1):4.2f}GB "
        f"valid={str(r['svg_valid']):5s} cap={str(r['hit_output_cap']):5s} fb={r['gpu_cpu_fallback_detected']} "
        f"SSIM={ve.get('ssim', -1):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
