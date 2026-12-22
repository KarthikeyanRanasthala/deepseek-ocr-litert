#!/usr/bin/env python3
"""Milestone 6 Phase A.3: 50-image official `ernie-research/Unlimited-SVG-Bench` benchmark
across all 15 categories for the recommended v0.1 release candidates:
  - `unlimited-svg-m4-8k-int4_b32.litertlm` (default quality/size recommendation)
  - `unlimited-svg-m4-8k-int8_ch.litertlm`  (higher-precision alternative)

Runs all 50 images in a warm resident `lm.Engine` per profile (after cold init + warmup),
measuring per-image latency, prefill/decode tok/s, unified `phys_footprint` stability across
50 sequential runs, strict XML validity, repetition check, output-cap rate, and Chrome-rasterized
SSIM / PSNR / official Unlimited-SVG-Bench PSNR threshold score (`/25`).
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity

PSNR_THRESHOLDS = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0)


def psnr_bench_score(psnr_db: float, valid: bool) -> float:
    """Official Unlimited-SVG-Bench PSNR component score (0..25 points)."""
    if not valid:
        return 0.0
    hits = sum(1 for t in PSNR_THRESHOLDS if psnr_db >= t)
    return round(hits * (25.0 / 9.0), 4)


WORKER_CODE = r"""
import json, re, sys, tempfile, time
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm
from deepseek_ocr_litert.parity import get_macos_memory_snapshot
from deepseek_ocr_litert.svg_validation import validate_svg_generation

model_path, manifest_path, max_ctx, max_out, svg_dir_s, ckpt_path_s = sys.argv[1:7]
max_ctx, max_out = int(max_ctx), int(max_out)
svg_dir = Path(svg_dir_s)
svg_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = Path(ckpt_path_s)
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
manifest = json.loads(Path(manifest_path).read_text())
items = manifest["stratified_50"]
base_dir = Path(manifest_path).parent

done_by_id = {}
if ckpt_path.exists():
    for line in ckpt_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            done_by_id[obj["id"]] = obj

def prep(src: Path, dst: Path) -> Path:
    im = ImageOps.exif_transpose(Image.open(src))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        im = bg
    else:
        im = im.convert("RGB")
    im = ImageOps.pad(im, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    im.save(dst)
    return dst

rows = []
with tempfile.TemporaryDirectory(prefix="bench50_cache_") as cdir, tempfile.TemporaryDirectory(prefix="bench50_img_") as idir:
    t0 = time.perf_counter()
    with lm.Engine(
        model_path,
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=max_ctx,
        cache_dir=cdir,
        enable_benchmark=True,
    ) as engine:
        cold_init_s = round(time.perf_counter() - t0, 3)

        # Warmup on play_icon.png so all 50 benchmark images measure steady-state GPU execution
        wp = prep(Path("tests/fixtures/play_icon.png"), Path(idir) / "warmup.png")
        wmsg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(wp)), "<image_soft_token> SVG:"))
        with engine.create_conversation(max_output_tokens=512) as wchat:
            _ = "".join(str(c) for c in wchat.send_message_stream(wmsg))

        for idx, it in enumerate(items, 1):
            if it["id"] in done_by_id:
                row = done_by_id[it["id"]]
                rows.append(row)
                print(f"  [{idx:02d}/50 | {it['category']:11s} | {it['id']:16s}] RESUMED tok={row['out_tokens']:4d} valid={row['svg_valid']}", flush=True)
                continue
            src = base_dir / it["image"]
            t_img0 = time.perf_counter()
            pp = prep(src, Path(idir) / "cur.png")
            msg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(pp)), "<image_soft_token> SVG:"))
            with engine.create_conversation(max_output_tokens=max_out) as chat:
                t_send = time.perf_counter()
                t_first = None
                chunks = []
                for c in chat.send_message_stream(msg):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(str(c))
                t_end = time.perf_counter()
                bi = chat.get_benchmark_info()
                bdict = {a: getattr(bi, a) for a in dir(bi) if not a.startswith("_") and not callable(getattr(bi, a))}
            mem = get_macos_memory_snapshot()
            txt = "".join(chunks)
            out_tok = int(bdict.get("last_decode_token_count", len(chunks)))
            vrep = validate_svg_generation(txt, output_tokens=out_tok, max_output_tokens=max_out)
            m = re.search(r"<svg\b.*?</svg>", txt, re.DOTALL)
            sp = ""
            if m:
                out_f = svg_dir / f"{it['id']}.svg"
                out_f.write_text(m.group(), encoding="utf-8")
                sp = str(out_f)
            wall_ttft = round((t_first - t_send) if t_first else -1.0, 3)
            dec_ttft = round(float(bdict.get("time_to_first_token_in_second", 0.0)), 3)
            row = {
                "idx": idx,
                "id": it["id"],
                "category": it["category"],
                "sub": it["sub"],
                "image": it["image"],
                "questions": int(it["questions"]),
                "wall_ttft_s": wall_ttft,
                "decoder_ttft_s": dec_ttft,
                "non_decoder_ttft_s": round(wall_ttft - dec_ttft, 3) if wall_ttft >= 0 else -1.0,
                "prefill_tok_s": round(float(bdict.get("last_prefill_tokens_per_second", 0.0)), 1),
                "out_tokens": out_tok,
                "decode_tok_s": round(float(bdict.get("last_decode_tokens_per_second", 0.0)), 2),
                "wall_total_s": round(t_end - t_img0, 3),
                "memory": mem,
                "svg_valid": vrep.valid,
                "xml_valid": vrep.xml_valid,
                "svg_chars": vrep.svg_chars,
                "svg_elements": vrep.element_count,
                "is_repetitive": vrep.is_repetitive,
                "hit_output_cap": vrep.hit_output_cap,
                "validation_errors": list(vrep.errors),
                "svg_path": sp,
            }
            rows.append(row)
            with ckpt_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(row) + "\n")
            print(
                f"  [{idx:02d}/50 | {it['category']:11s} | {it['id']:16s}] "
                f"vis={row['non_decoder_ttft_s']:4.2f}s tok={out_tok:4d} dec={row['decode_tok_s']:5.1f}t/s "
                f"valid={str(vrep.valid):5s} cap={str(vrep.hit_output_cap):5s} rep={str(vrep.is_repetitive):5s} "
                f"phys={mem['phys_footprint_gb']:.2f}GB",
                flush=True,
            )

print("__BENCH50__" + json.dumps({"cold_init_s": cold_init_s, "rows": rows}))
"""


def run_profile(tag: str, model_path: Path, max_ctx: int = 8192, max_out: int = 7000) -> dict[str, Any]:
    manifest_p = Path("artifacts/unlimited_svg_bench_50/manifest.json")
    base_dir = manifest_p.parent
    svg_dir = Path(f"artifacts/milestone6_50img_svgs/{tag}")
    ren_dir = Path(f"artifacts/milestone6_50img_renders/{tag}")
    ckpt_path = Path(f"artifacts/milestone6_50img_ckpt_{tag}.jsonl")

    print(f"\n=== [{tag}] 50-Image Unlimited-SVG-Bench ({model_path.name}, ctx={max_ctx}) ===", flush=True)
    stderr_lines: list[str] = []
    payload = None
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", WORKER_CODE, str(model_path), str(manifest_p), str(max_ctx), str(max_out), str(svg_dir), str(ckpt_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    import threading
    def _drain_stderr():
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("__BENCH50__"):
            payload = json.loads(line[len("__BENCH50__"):])
        elif line.startswith("  ["):
            print(line, flush=True)
    rc = proc.wait(timeout=3600)
    t_err.join(timeout=5)
    stderr_text = "".join(stderr_lines)
    if rc != 0:
        raise RuntimeError(f"50-img worker failed for {tag} (rc={rc}):\nSTDERR:\n{stderr_text[-2000:]}")
    if payload is None:
        raise RuntimeError("Missing __BENCH50__ payload")

    fallback_detected = "will run on the CPU" in stderr_text
    rows = payload["rows"]

    # Rasterize & score all valid SVGs via headless Chrome
    print(f"  Scoring {sum(1 for r in rows if r['svg_path'])} SVGs with Chrome rasterizer (SSIM/PSNR)...", flush=True)
    for r in rows:
        sp = Path(r["svg_path"]) if r.get("svg_path") else None
        if sp and sp.exists() and r["svg_valid"]:
            src = base_dir / r["image"]
            ve = evaluate_svg_visual_similarity(src, sp.read_text(encoding="utf-8"), save_render_path=ren_dir / f"{r['id']}.png")
            r["visual_eval"] = ve.to_dict()
            r["psnr_score_25"] = psnr_bench_score(ve.psnr_db, True)
        else:
            r["visual_eval"] = {}
            r["psnr_score_25"] = 0.0

    # Aggregate overall & per-category summary
    valid_rows = [r for r in rows if r["svg_valid"]]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    cat_summary = {}
    for cat, cr in sorted(by_cat.items()):
        v_cr = [x for x in cr if x["svg_valid"]]
        cat_summary[cat] = {
            "count": len(cr),
            "valid": len(v_cr),
            "capped": sum(1 for x in cr if x["hit_output_cap"]),
            "repetitive": sum(1 for x in cr if x["is_repetitive"]),
            "mean_tokens": round(statistics.mean(x["out_tokens"] for x in cr), 1),
            "mean_ssim_valid": round(statistics.mean(x["visual_eval"]["ssim"] for x in v_cr), 4) if v_cr else 0.0,
            "mean_psnr_valid": round(statistics.mean(x["visual_eval"]["psnr_db"] for x in v_cr), 2) if v_cr else 0.0,
            "mean_psnr_score_25": round(statistics.mean(x["psnr_score_25"] for x in cr), 2),
        }

    phys_list = [r["memory"]["phys_footprint_gb"] for r in rows]
    summary = {
        "profile": tag,
        "model": model_path.name,
        "model_size_gb": round(model_path.stat().st_size / 1e9, 3),
        "max_num_tokens": max_ctx,
        "cold_init_s": payload["cold_init_s"],
        "gpu_cpu_fallback_detected": fallback_detected,
        "total_images": len(rows),
        "valid_xml_count": len(valid_rows),
        "valid_xml_rate": round(len(valid_rows) / len(rows), 4),
        "hit_output_cap_count": sum(1 for r in rows if r["hit_output_cap"]),
        "repetitive_count": sum(1 for r in rows if r["is_repetitive"]),
        "mean_vision_s": round(statistics.mean(r["non_decoder_ttft_s"] for r in rows), 3),
        "mean_decoder_ttft_s": round(statistics.mean(r["decoder_ttft_s"] for r in rows), 3),
        "mean_prefill_tok_s": round(statistics.mean(r["prefill_tok_s"] for r in rows), 1),
        "mean_decode_tok_s": round(statistics.mean(r["decode_tok_s"] for r in rows), 2),
        "median_decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in rows), 2),
        "mean_out_tokens": round(statistics.mean(r["out_tokens"] for r in rows), 1),
        "max_out_tokens_seen": max(r["out_tokens"] for r in rows),
        "mean_wall_total_s": round(statistics.mean(r["wall_total_s"] for r in rows), 2),
        "mean_ssim_valid": round(statistics.mean(r["visual_eval"]["ssim"] for r in valid_rows), 4) if valid_rows else 0.0,
        "mean_psnr_db_valid": round(statistics.mean(r["visual_eval"]["psnr_db"] for r in valid_rows), 2) if valid_rows else 0.0,
        "mean_psnr_score_25_all": round(statistics.mean(r["psnr_score_25"] for r in rows), 2),
        "phys_footprint_min_gb": round(min(phys_list), 3),
        "phys_footprint_max_gb": round(max(phys_list), 3),
        "phys_footprint_drift_gb": round(max(phys_list) - min(phys_list), 3),
        "by_category": cat_summary,
        "rows": rows,
    }
    print(
        f"  ==> [{tag}] valid={summary['valid_xml_count']}/50 cap={summary['hit_output_cap_count']} "
        f"rep={summary['repetitive_count']} fb={fallback_detected} vis={summary['mean_vision_s']}s "
        f"dec={summary['mean_decode_tok_s']}t/s SSIM={summary['mean_ssim_valid']} "
        f"PSNR={summary['mean_psnr_db_valid']}dB (score {summary['mean_psnr_score_25_all']}/25) "
        f"phys={summary['phys_footprint_min_gb']}..{summary['phys_footprint_max_gb']}GB",
        flush=True,
    )
    return summary


def main() -> int:
    report = {
        "dataset": "ernie-research/Unlimited-SVG-Bench (50 stratified images across 15 categories, MIT)",
        "profiles": {
            "m4_8k_int4_b32": run_profile("m4_8k_int4_b32", Path("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm")),
            "m4_8k_int8_ch": run_profile("m4_8k_int8_ch", Path("artifacts/unlimited-svg-m4-8k-int8_ch.litertlm")),
        },
    }
    out_p = Path("artifacts/milestone6_50img_benchmark.json")
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved 50-image benchmark report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
