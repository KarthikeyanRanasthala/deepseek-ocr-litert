#!/usr/bin/env python3
"""Milestone 6 Phase A.4: Verify genuinely long SVG generations (>10,000 output tokens)
on our 32K sparse GPU profiles (`m5-32k-int4_b32` and `m5-32k-int8_ch`), comparing
against 8K and 16K, recording windowed decode throughput (every 2,000 tokens),
memory stability, XML validity, and visual SSIM/PSNR.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity

WORKER_CODE = r"""
import json, re, sys, tempfile, time
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm
from deepseek_ocr_litert.parity import get_macos_memory_snapshot
from deepseek_ocr_litert.svg_validation import validate_svg_generation

model_path, img_path, max_ctx, max_out, cache_dir, out_svg = sys.argv[1:7]
max_ctx, max_out = int(max_ctx), int(max_out)

with tempfile.TemporaryDirectory() as idir:
    im = ImageOps.exif_transpose(Image.open(img_path))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        im = bg
    else:
        im = im.convert("RGB")
    im = ImageOps.pad(im, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    ip = Path(idir) / "prep.png"
    im.save(ip)

    t0 = time.perf_counter()
    with lm.Engine(
        model_path,
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=max_ctx,
        cache_dir=cache_dir,
        enable_benchmark=True,
    ) as engine:
        t_init = time.perf_counter()
        msg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(ip)), "<image_soft_token> SVG:"))
        with engine.create_conversation(max_output_tokens=max_out) as chat:
            t_send = time.perf_counter()
            t_first = None
            chunks = []
            milestones = []
            last_m_t = None
            last_m_c = 0
            for idx, c in enumerate(chat.send_message_stream(msg), 1):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                    last_m_t = now
                chunks.append(str(c))
                if idx % 2000 == 0:
                    dt = max(now - last_m_t, 1e-6)
                    mem = get_macos_memory_snapshot()
                    milestones.append({
                        "chunk_idx": idx,
                        "window_chunks_per_s": round((idx - last_m_c) / dt, 2),
                        "elapsed_gen_s": round(now - t_first, 2),
                        "phys_gb": mem["phys_footprint_gb"],
                    })
                    last_m_t, last_m_c = now, idx
            t_end = time.perf_counter()
            bi = chat.get_benchmark_info()
            bdict = {a: getattr(bi, a) for a in dir(bi) if not a.startswith("_") and not callable(getattr(bi, a))}
        mem_end = get_macos_memory_snapshot()

    txt = "".join(chunks)
    out_tok = int(bdict.get("last_decode_token_count", len(chunks)))
    vrep = validate_svg_generation(txt, output_tokens=out_tok, max_output_tokens=max_out)
    m = re.search(r"<svg\b.*?</svg>", txt, re.DOTALL)
    if m and out_svg:
        Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(out_svg).write_text(m.group(), encoding="utf-8")

    res = {
        "model": Path(model_path).name,
        "image": Path(img_path).name,
        "max_num_tokens": max_ctx,
        "max_out_cap": max_out,
        "init_s": round(t_init - t0, 3),
        "wall_ttft_s": round((t_first - t_send) if t_first else -1.0, 3),
        "decoder_ttft_s": round(float(bdict.get("time_to_first_token_in_second", 0.0)), 3),
        "prefill_tokens": int(bdict.get("last_prefill_token_count", 0)),
        "prefill_tok_s": round(float(bdict.get("last_prefill_tokens_per_second", 0.0)), 2),
        "out_tokens": out_tok,
        "total_tokens": int(bdict.get("last_prefill_token_count", 1060)) + out_tok,
        "decode_tok_s": round(float(bdict.get("last_decode_tokens_per_second", 0.0)), 2),
        "wall_total_s": round(t_end - t0, 3),
        "milestones": milestones,
        "memory": mem_end,
        "svg_valid": vrep.valid,
        "xml_valid": vrep.xml_valid,
        "svg_chars": vrep.svg_chars,
        "svg_elements": vrep.element_count,
        "is_repetitive": vrep.is_repetitive,
        "hit_output_cap": vrep.hit_output_cap,
        "validation_errors": list(vrep.errors),
    }
    print("__LONG32K__" + json.dumps(res))
"""


def run_one(model: Path, img: Path, max_ctx: int, max_out: int, cache_dir: Path, out_svg: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-c", WORKER_CODE, str(model), str(img), str(max_ctx), str(max_out), str(cache_dir), str(out_svg)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        return {"status": "failed", "stderr": proc.stderr[-1500:]}
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("__LONG32K__"):
            payload = json.loads(line[len("__LONG32K__"):])
    if payload is None:
        return {"status": "missing_payload", "stdout": proc.stdout[-1000:]}
    payload["status"] = "ok"
    payload["gpu_cpu_fallback_detected"] = "will run on the CPU" in proc.stderr
    if out_svg.exists():
        ren = Path("artifacts/milestone6_long32k_renders") / f"{out_svg.stem}.png"
        payload["visual_eval"] = evaluate_svg_visual_similarity(img, out_svg.read_text(), save_render_path=ren).to_dict()
    return payload


def main() -> int:
    manifest = json.loads(Path("artifacts/unlimited_svg_bench_50/manifest.json").read_text())
    # Pick the top-complexity candidates from Unlimited-SVG-Bench
    candidates = [
        Path("artifacts/unlimited_svg_bench_50") / it["image"]
        for it in (manifest["extra_complex_candidates"] + [x for x in manifest["stratified_50"] if x["category"] in ("infographic", "scene", "building")][:4])
    ]
    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq_candidates: list[Path] = []
    for c in candidates:
        if c not in seen and c.exists():
            seen.add(c)
            uniq_candidates.append(c)

    svg_dir = Path("artifacts/milestone6_long32k_svgs")
    m32_int4 = Path("artifacts/unlimited-svg-m5-32k-int4_b32.litertlm")
    m32_int8 = Path("artifacts/unlimited-svg-m5-32k-int8_ch.litertlm")
    m16_int4 = Path("artifacts/unlimited-svg-m5-16k-int4_b32.litertlm")
    m8_int4 = Path("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm")

    results: list[dict[str, Any]] = []
    gt10k_images: list[Path] = []

    print("=== Screening top-complexity Unlimited-SVG-Bench images on 32K INT4-b32 ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="m6_32k_int4_") as cdir_s:
        cdir = Path(cdir_s)
        for img in uniq_candidates[:8]:
            out_svg = svg_dir / f"m5_32k_int4b32_{img.stem}.svg"
            r = run_one(m32_int4, img, 32768, 30000, cdir, out_svg)
            r["phase"] = "screen_32k_int4b32"
            results.append(r)
            ve = r.get("visual_eval", {})
            print(
                f"  [32K int4_b32 | {img.name:20s}] tok={r.get('out_tokens',-1):5d} (tot={r.get('total_tokens',-1):5d}) "
                f"dec={r.get('decode_tok_s',0):5.1f}t/s valid={r.get('svg_valid')} rep={r.get('is_repetitive')} "
                f"phys={r.get('memory',{}).get('phys_footprint_gb',-1):.2f}GB SSIM={ve.get('ssim',-1):.4f} PSNR={ve.get('psnr_db',-1):.1f}",
                flush=True,
            )
            if r.get("svg_valid") and r.get("out_tokens", 0) >= 10000:
                gt10k_images.append(img)
                if len(gt10k_images) >= 2:
                    break

    # Cross-validate discovered >10K-token images on 32K INT8-ch, 16K INT4-b32, and 8K INT4-b32!
    for img in gt10k_images[:2]:
        print(f"\n=== Cross-profile verification on >10K-token image: {img.name} ===", flush=True)
        for tag, model, ctx, cap in [
            ("m4_8k_int4b32", m8_int4, 8192, 7000),
            ("m5_16k_int4b32", m16_int4, 16384, 15000),
            ("m5_32k_int8ch", m32_int8, 32768, 30000),
        ]:
            with tempfile.TemporaryDirectory(prefix=f"m6_{tag}_") as cdir_s:
                out_svg = svg_dir / f"{tag}_{img.stem}.svg"
                r = run_one(model, img, ctx, cap, Path(cdir_s), out_svg)
                r["phase"] = f"cross_{tag}"
                results.append(r)
                ve = r.get("visual_eval", {})
                print(
                    f"  [{tag:14s} | {img.name:20s}] tok={r.get('out_tokens',-1):5d}/{cap} (tot={r.get('total_tokens',-1):5d}) "
                    f"dec={r.get('decode_tok_s',0):5.1f}t/s valid={r.get('svg_valid')} cap={r.get('hit_output_cap')} "
                    f"phys={r.get('memory',{}).get('phys_footprint_gb',-1):.2f}GB SSIM={ve.get('ssim',-1):.4f}",
                    flush=True,
                )

    out_p = Path("artifacts/milestone6_long32k_10k_report.json")
    out_p.write_text(json.dumps({"gt10k_images": [p.name for p in gt10k_images], "runs": results}, indent=2) + "\n")
    print(f"\nSaved >10K long-context 32K report to {out_p} (found {len(gt10k_images)} valid >10K-token images)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
