#!/usr/bin/env python3
"""End-to-end OCR quality (CER/WER/edit similarity), latency, and memory benchmark for DeepSeek-OCR-2 `.litertlm`."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import litert_lm as lm
from PIL import Image, ImageOps

from deepseek_ocr_litert.parity import get_macos_memory_snapshot


def normalize_ocr_text(text: str) -> str:
    """Symmetric plain-text normalizer for fair DeepSeek-OCR-2 CER/WER evaluation.

    Strips only DeepSeek grounding tags (`<|ref|>`, `<|det|>`), HTML table/layout tags
    (with tag-name boundaries), ATX markdown heading prefixes at line starts, and fenced
    code block delimiters, while preserving literal symbols (`#`, `_`, `*`, `|`, backticks,
    currency symbols, and identifiers) symmetrically on both reference and hypothesis.
    """
    t = re.sub(r"<\|ref\|>.*?<\|/ref\|>", " ", text, flags=re.DOTALL)
    t = re.sub(r"<\|det\|>.*?<\|/det\|>", " ", t, flags=re.DOTALL)
    t = re.sub(
        r"</?(?:table|thead|tbody|tr|th|td|br|p|div|span|b|i|em|strong|code|pre|sup|sub)(?:\s[^>]*)?>",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"(?m)^\s*#{1,6}\s+", "", t)
    t = re.sub(r"(?m)^\s*```[a-zA-Z0-9_-]*\s*$", " ", t)
    t = t.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    t = re.sub(r"\s+", " ", t).strip()
    return t


# Backwards-compatible alias
strip_grounding_and_markdown = normalize_ocr_text


def _edit_distance(a: list, b: list) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_ocr_metrics(ref_raw: str, hyp_raw: str) -> dict[str, float | int]:
    ref = normalize_ocr_text(ref_raw)
    hyp = normalize_ocr_text(hyp_raw)
    ref_chars = list(ref)
    hyp_chars = list(hyp)
    c_dist = _edit_distance(ref_chars, hyp_chars)
    cer = c_dist / max(1, len(ref_chars))
    norm_sim = max(0.0, 1.0 - c_dist / max(1, len(ref_chars), len(hyp_chars)))

    ref_words = ref.split()
    hyp_words = hyp.split()
    w_dist = _edit_distance(ref_words, hyp_words)
    wer = w_dist / max(1, len(ref_words))
    return {
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_similarity": round(norm_sim, 4),
        "ref_chars": len(ref_chars),
        "hyp_chars": len(hyp_chars),
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
    }


def prepare_canvas(image_path: Path, out_png: Path, image_size: int = 1024) -> Path:
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        if image_size == 768:
            canvas = img.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
        else:
            canvas = ImageOps.pad(
                img, (image_size, image_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
            )
        canvas.save(out_png)
    return out_png


def benchmark_model(
    model_path: Path,
    manifest_path: Path,
    *,
    backend: str = "gpu",
    image_size: int = 1024,
    max_num_tokens: int = 8192,
    max_output_tokens: int = 2048,
    prompt_suffix: str = "\n<|grounding|>Convert the document to markdown.",
) -> dict:
    fixtures = json.loads(manifest_path.read_text(encoding="utf-8"))
    be = lm.Backend.GPU() if backend == "gpu" else lm.Backend.CPU(thread_count=8)

    results = []
    with tempfile.TemporaryDirectory(prefix="ocr2_bench_cache_") as cdir, tempfile.TemporaryDirectory(
        prefix="ocr2_bench_img_"
    ) as idir:
        # Cold init
        t0 = time.perf_counter()
        with lm.Engine(
            str(model_path),
            backend=be,
            vision_backend=be,
            max_num_images=1,
            max_num_tokens=max_num_tokens,
            cache_dir=cdir,
            enable_benchmark=True,
        ) as engine:
            cold_init_s = time.perf_counter() - t0
            for item in fixtures:
                prep = prepare_canvas(Path(item["image"]), Path(idir) / f"{item['id']}.png", image_size)
                msg = lm.Message.user(
                    lm.Contents.of(lm.Content.ImageFile(str(prep)), f"<image_soft_token>{prompt_suffix}")
                )
                tg0 = time.perf_counter()
                t_first = None
                chunks: list[str] = []
                with engine.create_conversation(max_output_tokens=max_output_tokens) as chat:
                    for ch in chat.send_message_stream(msg):
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(str(ch))
                    binfo = chat.get_benchmark_info()
                tg1 = time.perf_counter()
                out_text = "".join(chunks)
                metrics = compute_ocr_metrics(item["ground_truth_text"], out_text)
                mem = get_macos_memory_snapshot()
                row = {
                    "id": item["id"],
                    "ttft_s": round((t_first - tg0) if t_first else (tg1 - tg0), 3),
                    "wall_s": round(tg1 - tg0, 3),
                    "prefill_tok_s": round(float(getattr(binfo, "last_prefill_tokens_per_second", 0.0)), 1),
                    "decode_tok_s": round(float(getattr(binfo, "last_decode_tokens_per_second", 0.0)), 1),
                    "out_tokens": int(getattr(binfo, "last_decode_token_count", len(chunks))),
                    "phys_footprint_gb": mem["phys_footprint_gb"],
                    "peak_rss_gb": mem["peak_host_rss_gb"],
                    "has_grounding_tags": "<|ref|>" in out_text and "<|det|>" in out_text,
                    **metrics,
                    "output_preview": out_text[:300],
                    "full_output": out_text,
                }
                results.append(row)
                print(
                    f"  {item['id']:22s}: CER={row['cer']:.4f} WER={row['wer']:.4f} "
                    f"sim={row['char_similarity']:.4f} ttft={row['ttft_s']:.2f}s "
                    f"prefill={row['prefill_tok_s']:.1f} decode={row['decode_tok_s']:.1f} t/s "
                    f"out={row['out_tokens']} phys={row['phys_footprint_gb']:.2f}GiB",
                    flush=True,
                )

        # Warm init check
        tw0 = time.perf_counter()
        with lm.Engine(
            str(model_path),
            backend=be,
            vision_backend=be,
            max_num_images=1,
            max_num_tokens=max_num_tokens,
            cache_dir=cdir,
            enable_benchmark=True,
        ):
            warm_init_s = time.perf_counter() - tw0

    mean_cer = sum(r["cer"] for r in results) / len(results)
    mean_wer = sum(r["wer"] for r in results) / len(results)
    mean_sim = sum(r["char_similarity"] for r in results) / len(results)
    mean_ttft = sum(r["ttft_s"] for r in results) / len(results)
    warm_rows = results[1:] if len(results) > 1 else results
    warm_mean_ttft = sum(r["ttft_s"] for r in warm_rows) / len(warm_rows)
    mean_prefill = sum(r["prefill_tok_s"] for r in results) / len(results)
    mean_decode = sum(r["decode_tok_s"] for r in results) / len(results)
    max_post_conv_phys = max(r["phys_footprint_gb"] for r in results)
    peak_host_rss = max(r["peak_rss_gb"] for r in results)

    return {
        "model": str(model_path),
        "model_size_gb": round(model_path.stat().st_size / 1e9, 3),
        "backend": backend,
        "image_size": image_size,
        "max_num_tokens": max_num_tokens,
        "prompt_suffix": prompt_suffix,
        "cold_init_s": round(cold_init_s, 3),
        "warm_init_s": round(warm_init_s, 3),
        "summary": {
            "fixtures": len(results),
            "mean_cer": round(mean_cer, 4),
            "mean_wer": round(mean_wer, 4),
            "mean_char_similarity": round(mean_sim, 4),
            "mean_ttft_s": round(mean_ttft, 3),
            "warm_mean_ttft_s": round(warm_mean_ttft, 3),
            "mean_prefill_tok_s": round(mean_prefill, 1),
            "mean_decode_tok_s": round(mean_decode, 1),
            "max_post_conv_phys_footprint_gb": round(max_post_conv_phys, 3),
            "peak_host_rss_gb": round(peak_host_rss, 3),
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/ocr2_eval_fixtures/manifest.json"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--max-num-tokens", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    print(f"=== Benchmarking {args.model.name} ({args.backend}) ===", flush=True)
    rep = benchmark_model(
        args.model,
        args.manifest,
        backend=args.backend,
        image_size=args.image_size,
        max_num_tokens=args.max_num_tokens,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
