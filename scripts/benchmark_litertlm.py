#!/usr/bin/env python3
"""Controlled head-to-head `.litertlm` benchmark harness for Milestones 1 & 3.

Measures in isolated fresh subprocesses on unmodified upstream `litert-lm`:
- Cold and warm initialization times (separate persistent cache_dir)
- Wall TTFT (vision encode + decoder prefill) and decoder-only TTFT
- Prefill tokens/s (1,060 tokens) and decode tokens/s
- Peak host RSS (`ru_maxrss`) AND macOS `phys_footprint` (unified memory accounting)
- Disk cache size
- Full SVG validation (XML validity, drawable elements, repetition-loop check, cap check)
- Verifies zero CPU fallback on GPU by capturing LiteRT delegate logs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


WORKER_CODE = r"""
import json, re, sys, tempfile, time
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm

from deepseek_ocr_litert.parity import get_macos_memory_snapshot
from deepseek_ocr_litert.svg_validation import validate_svg_generation

model_path, img_path, dec_be, vis_be, threads, max_ctx, max_out, cache_dir, out_svg = sys.argv[1:10]
threads = int(threads)
max_ctx = int(max_ctx)
max_out = int(max_out)

def make_be(kind: str):
    return lm.Backend.GPU() if kind == "gpu" else lm.Backend.CPU(thread_count=threads)

def prepare(path: str, folder: str) -> Path:
    image = ImageOps.exif_transpose(Image.open(path))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        image = bg
    else:
        image = image.convert("RGB")
    image = ImageOps.pad(image, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    out = Path(folder) / "prepared.png"
    image.save(out)
    return out

t0 = time.perf_counter()
res = {
    "model": Path(model_path).name,
    "image": Path(img_path).name,
    "decoder_backend": dec_be,
    "vision_backend": vis_be,
    "threads": threads,
    "max_num_tokens": max_ctx,
}
with tempfile.TemporaryDirectory() as img_tmp:
    prep = prepare(img_path, img_tmp)
    t_prep = time.perf_counter()
    msg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(prep)), "<image_soft_token> SVG:"))
    try:
        with lm.Engine(
            model_path,
            backend=make_be(dec_be),
            vision_backend=make_be(vis_be),
            max_num_images=1,
            max_num_tokens=max_ctx,
            cache_dir=cache_dir,
            enable_benchmark=True,
        ) as engine:
            t_init = time.perf_counter()
            cache_gb = sum(f.stat().st_size for f in Path(cache_dir).rglob("*") if f.is_file()) / 1e9
            with engine.create_conversation(max_output_tokens=max_out) as chat:
                t_send = time.perf_counter()
                t_first = None
                chunks = []
                for c in chat.send_message_stream(msg):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(str(c))
                t_end = time.perf_counter()
                binfo = chat.get_benchmark_info()
                bdict = {a: getattr(binfo, a) for a in dir(binfo) if not a.startswith("_") and not callable(getattr(binfo, a))}
            mem_after_infer = get_macos_memory_snapshot()
            text = "".join(chunks)
            out_tokens = int(bdict.get("last_decode_token_count", len(chunks)))
            vrep = validate_svg_generation(text, output_tokens=out_tokens, max_output_tokens=max_out)
            match = re.search(r"<svg\b.*?</svg>", text, flags=re.DOTALL)
            if match and out_svg:
                Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
                Path(out_svg).write_text(match.group(), encoding="utf-8")
            res.update({
                "status": "ok",
                "init_s": round(t_init - t_prep, 3),
                "cache_gb": round(cache_gb, 3),
                "wall_ttft_s": round((t_first - t_send) if t_first else -1.0, 3),
                "decoder_ttft_s": round(float(bdict.get("time_to_first_token_in_second", 0.0)), 3),
                "gen_s": round((t_end - t_first) if t_first else -1.0, 3),
                "wall_total_s": round(t_end - t0, 3),
                "prefill_tokens": int(bdict.get("last_prefill_token_count", 0)),
                "prefill_tok_s": round(float(bdict.get("last_prefill_tokens_per_second", 0.0)), 2),
                "out_tokens": out_tokens,
                "decode_tok_s": round(float(bdict.get("last_decode_tokens_per_second", 0.0)), 2),
                "memory": mem_after_infer,
                "svg_valid": vrep.valid,
                "xml_valid": vrep.xml_valid,
                "svg_chars": vrep.svg_chars,
                "svg_elements": vrep.element_count,
                "is_repetitive": vrep.is_repetitive,
                "hit_output_cap": vrep.hit_output_cap,
                "validation_errors": list(vrep.errors),
            })
            if not vrep.valid:
                res["raw_tail"] = text[-200:]
    except Exception as e:
        res["status"] = f"FAILED: {type(e).__name__}: {e}"
        res["memory"] = get_macos_memory_snapshot()

print("BENCH_RESULT:" + json.dumps(res, default=str))
"""


def run_one(
    model_path: Path,
    img_path: Path,
    *,
    decoder_backend: str = "gpu",
    vision_backend: str = "gpu",
    threads: int = 10,
    max_ctx: int = 8192,
    max_out: int = 7000,
    cache_dir: Path,
    out_svg: Path | None = None,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_CODE,
            str(model_path),
            str(img_path),
            decoder_backend,
            vision_backend,
            str(threads),
            str(max_ctx),
            str(max_out),
            str(cache_dir),
            str(out_svg) if out_svg else "",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    data: dict[str, Any] = {"status": f"PROCESS_ERROR rc={proc.returncode}"}
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_RESULT:"):
            data = json.loads(line[len("BENCH_RESULT:") :])
            break
    # Check delegate fallback lines in stderr
    err_lines = [
        line
        for line in proc.stderr.splitlines()
        if any(k in line for k in ("not supported by GPU", "will run on the CPU", "ERROR:", "Failed to", "Selected adapter"))
    ]
    data["delegate_diagnostics"] = err_lines[:20]
    data["gpu_cpu_fallback_detected"] = any("will run on the CPU" in l for l in err_lines)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--fixtures",
        type=Path,
        nargs="+",
        default=[
            Path("tests/fixtures/play_icon.png"),
            Path("tests/fixtures/bar_chart.png"),
            Path("tests/fixtures/unlimited_svg_logo.png"),
        ],
    )
    parser.add_argument("--decoder-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--vision-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--max-ctx", type=int, default=8192)
    parser.add_argument("--max-out", type=int, default=7000)
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/milestone3_benchmark_results.json"))
    parser.add_argument("--svg-dir", type=Path, default=Path("artifacts/milestone3_svgs"))
    args = parser.parse_args()

    all_results: list[dict[str, Any]] = []
    for model_path in args.models:
        tag = model_path.stem
        with tempfile.TemporaryDirectory(prefix=f"bench_{tag}_") as cdir_str:
            cdir = Path(cdir_str)
            # 1. Cold run on first fixture
            first_fix = args.fixtures[0]
            print(f"\n>>> [{tag}] COLD {first_fix.name} ({args.decoder_backend}+{args.vision_backend})", flush=True)
            r_cold = run_one(
                model_path,
                first_fix,
                decoder_backend=args.decoder_backend,
                vision_backend=args.vision_backend,
                threads=args.threads,
                max_ctx=args.max_ctx,
                max_out=args.max_out,
                cache_dir=cdir,
                out_svg=args.svg_dir / f"{tag}_{first_fix.stem}_cold.svg",
            )
            r_cold["cache_state"] = "cold"
            all_results.append(r_cold)
            print(json.dumps(r_cold, indent=2), flush=True)
            if r_cold.get("status") != "ok":
                continue

            # 2. Warm runs on all fixtures reusing cache_dir
            for fix in args.fixtures:
                print(f"\n>>> [{tag}] WARM {fix.name} ({args.decoder_backend}+{args.vision_backend})", flush=True)
                r_warm = run_one(
                    model_path,
                    fix,
                    decoder_backend=args.decoder_backend,
                    vision_backend=args.vision_backend,
                    threads=args.threads,
                    max_ctx=args.max_ctx,
                    max_out=args.max_out,
                    cache_dir=cdir,
                    out_svg=args.svg_dir / f"{tag}_{fix.stem}_warm.svg",
                )
                r_warm["cache_state"] = "warm"
                all_results.append(r_warm)
                print(json.dumps(r_warm, indent=2), flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\nSaved benchmark report to {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
