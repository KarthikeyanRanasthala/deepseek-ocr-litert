#!/usr/bin/env python3
"""Milestone 7 Workstream 6: Complete 50-image official `ernie-research/Unlimited-SVG-Bench`
evaluation by rerunning the 29 capped 8K images on 16K (`max_out=15000`) and escalating any
16K-capped images to 32K (`max_out=30000`) for BOTH `int4_b32` and `int8_ch`.

Reports complete all-50 metrics (never excluding failed or truncated outputs from the denominator):
  - Overall valid XML completion rate across 8K, 8K->16K, and 8K->16K->32K
  - Per-category breakdown across all 15 official categories
  - Mean SSIM (all-50 with 0 for failed/truncated AND valid-only), mean PSNR dB, official `/25` PSNR score
  - Mean vision latency, prefill tok/s, decode tok/s, peak unified memory
"""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity

PSNR_THRESHOLDS = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def resolve_manifest_and_image_dir() -> tuple[Path, Path]:
    """Resolves the 50-image benchmark manifest, preferring committed benchmarks/ manifest when artifacts/ copy is absent."""
    artifacts_dir = Path("artifacts/unlimited_svg_bench_50")
    artifacts_manifest = artifacts_dir / "manifest.json"
    committed_manifest = Path("benchmarks/unlimited_svg_bench_50_manifest.json")
    if artifacts_manifest.exists():
        return artifacts_manifest, artifacts_dir
    if committed_manifest.exists():
        img_dir = committed_manifest.parent if (committed_manifest.parent / "images").is_dir() else artifacts_dir
        return committed_manifest, img_dir
    raise FileNotFoundError(
        f"Benchmark manifest not found at {artifacts_manifest} or {committed_manifest}."
    )


def psnr_bench_score(psnr_db: float, valid: bool) -> float:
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

model_path, manifest_path, image_base_s, ids_json, max_ctx, max_out, svg_dir_s, ckpt_path_s, model_sha256 = sys.argv[1:10]
max_ctx, max_out = int(max_ctx), int(max_out)
target_ids = set(json.loads(ids_json))
svg_dir = Path(svg_dir_s)
svg_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = Path(ckpt_path_s)
ckpt_path.parent.mkdir(parents=True, exist_ok=True)

manifest = json.loads(Path(manifest_path).read_text())
items = [it for it in manifest["stratified_50"] if it["id"] in target_ids]
base_dir = Path(image_base_s)

done_by_id = {}
if ckpt_path.exists():
    for line in ckpt_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            if obj.get("model_sha256") == model_sha256 and obj.get("max_out") == max_out:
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
pending = [it for it in items if it["id"] not in done_by_id]
cold_init_s = 0.0

if pending:
    with tempfile.TemporaryDirectory(prefix="bench50_lc_cache_") as cdir, tempfile.TemporaryDirectory(prefix="bench50_lc_img_") as idir:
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

            # Warmup
            wp = prep(Path("tests/fixtures/play_icon.png"), Path(idir) / "warmup.png")
            wmsg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(wp)), "<image_soft_token> SVG:"))
            with engine.create_conversation(max_output_tokens=512) as wchat:
                _ = "".join(str(c) for c in wchat.send_message_stream(wmsg))

            for idx, it in enumerate(items, 1):
                if it["id"] in done_by_id:
                    rows.append(done_by_id[it["id"]])
                    print(f"  [{idx:02d}/{len(items):02d} | {it['category']:11s} | {it['id']:16s}] RESUMED tok={done_by_id[it['id']]['out_tokens']:5d} valid={done_by_id[it['id']]['svg_valid']}", flush=True)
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
                m = re.search(r"<svg\b.*</svg\s*>", txt, re.DOTALL | re.IGNORECASE)
                sp = ""
                if m:
                    out_f = svg_dir / f"{it['id']}.svg"
                    out_f.write_text(m.group(), encoding="utf-8")
                    sp = str(out_f)
                wall_ttft = round((t_first - t_send) if t_first else -1.0, 3)
                dec_ttft = round(float(bdict.get("time_to_first_token_in_second", 0.0)), 3)
                row = {
                    "id": it["id"],
                    "category": it["category"],
                    "sub": it["sub"],
                    "image": it["image"],
                    "questions": int(it["questions"]),
                    "context_profile": max_ctx,
                    "max_out": max_out,
                    "model_sha256": model_sha256,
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
                    f"  [{idx:02d}/{len(items):02d} | {it['category']:11s} | {it['id']:16s}] "
                    f"ctx={max_ctx} vis={row['non_decoder_ttft_s']:4.2f}s tok={out_tok:5d} dec={row['decode_tok_s']:5.1f}t/s "
                    f"valid={str(vrep.valid):5s} cap={str(vrep.hit_output_cap):5s} rep={str(vrep.is_repetitive):5s} "
                    f"phys={mem['phys_footprint_gb']:.2f}GB",
                    flush=True,
                )
else:
    rows = [done_by_id[it["id"]] for it in items]

print("__BENCH50_LC__" + json.dumps({"cold_init_s": cold_init_s, "rows": rows}))
"""


def run_subset(tag: str, model_path: Path, ids: list[str], max_ctx: int, max_out: int) -> tuple[list[dict[str, Any]], bool, float]:
    if not ids:
        return [], False, 0.0
    manifest_p, image_base_dir = resolve_manifest_and_image_dir()
    svg_dir = Path(f"artifacts/milestone7_50img_svgs/{tag}")
    ckpt_path = Path(f"artifacts/milestone7_50img_ckpt_{tag}.jsonl")
    model_sha256 = _sha256_file(model_path)

    print(
        f"\n=== [{tag}] Running {len(ids)} images on {model_path.name} "
        f"(ctx={max_ctx}, max_out={max_out}, sha256={model_sha256[:12]}) ===",
        flush=True,
    )
    stderr_lines: list[str] = []
    payload = None
    proc = subprocess.Popen(
        [
            sys.executable, "-u", "-c", WORKER_CODE,
            str(model_path), str(manifest_p), str(image_base_dir), json.dumps(ids),
            str(max_ctx), str(max_out), str(svg_dir), str(ckpt_path), model_sha256,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def _drain():
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln)

    t_err = threading.Thread(target=_drain, daemon=True)
    t_err.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("__BENCH50_LC__"):
            payload = json.loads(line[len("__BENCH50_LC__"):])
        elif line.startswith("  ["):
            print(line, flush=True)
    rc = proc.wait(timeout=7200)
    t_err.join(timeout=5)
    stderr_text = "".join(stderr_lines)
    if rc != 0 or payload is None:
        raise RuntimeError(f"Worker failed for {tag} (rc={rc}):\n{stderr_text[-2000:]}")
    fb = "will run on the CPU" in stderr_text
    return payload["rows"], fb, float(payload["cold_init_s"])


def score_rows(tag: str, rows: list[dict[str, Any]]) -> None:
    _, base_dir = resolve_manifest_and_image_dir()
    ren_dir = Path(f"artifacts/milestone7_50img_renders/{tag}")
    to_score = [r for r in rows if r.get("svg_valid") and r.get("svg_path") and not r.get("visual_eval")]
    if to_score:
        print(f"  Scoring {len(to_score)} newly valid SVGs for {tag} via Chrome rasterizer...", flush=True)
    for r in rows:
        if r.get("svg_valid") and r.get("svg_path"):
            if not r.get("visual_eval"):
                sp = Path(r["svg_path"])
                ve = evaluate_svg_visual_similarity(base_dir / r["image"], sp.read_text(encoding="utf-8"), save_render_path=ren_dir / f"{r['id']}.png")
                r["visual_eval"] = ve.to_dict()
            r["psnr_score_25"] = psnr_bench_score(float(r["visual_eval"]["psnr_db"]), True)
        else:
            r["visual_eval"] = r.get("visual_eval") or {}
            r["psnr_score_25"] = 0.0


def aggregate_50(label: str, rows: list[dict[str, Any]], fallback: bool) -> dict[str, Any]:
    assert len(rows) == 50, f"Expected 50 rows, got {len(rows)}"
    valid_rows = [r for r in rows if r["svg_valid"]]
    capped_rows = [r for r in rows if r["hit_output_cap"]]
    rep_rows = [r for r in rows if r["is_repetitive"]]

    by_ctx = defaultdict(int)
    for r in rows:
        by_ctx[str(r.get("context_profile", 8192))] += 1

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    cat_summary = {}
    for cat, cr in sorted(by_cat.items()):
        v_cr = [x for x in cr if x["svg_valid"]]
        cat_summary[cat] = {
            "count": len(cr),
            "valid": len(v_cr),
            "valid_rate": round(len(v_cr) / len(cr), 4),
            "capped": sum(1 for x in cr if x["hit_output_cap"]),
            "repetitive": sum(1 for x in cr if x["is_repetitive"]),
            "mean_tokens": round(statistics.mean(x["out_tokens"] for x in cr), 1),
            "max_tokens": max(x["out_tokens"] for x in cr),
            "mean_ssim_all50": round(statistics.mean(x["visual_eval"]["ssim"] if x["svg_valid"] else 0.0 for x in cr), 4),
            "mean_ssim_valid": round(statistics.mean(x["visual_eval"]["ssim"] for x in v_cr), 4) if v_cr else 0.0,
            "mean_psnr_valid": round(statistics.mean(x["visual_eval"]["psnr_db"] for x in v_cr), 2) if v_cr else 0.0,
            "mean_psnr_score_25_all": round(statistics.mean(x["psnr_score_25"] for x in cr), 2),
        }

    return {
        "profile": label,
        "total_images": 50,
        "valid_xml_count": len(valid_rows),
        "valid_xml_rate": round(len(valid_rows) / 50.0, 4),
        "hit_output_cap_count": len(capped_rows),
        "repetitive_count": len(rep_rows),
        "gpu_cpu_fallback_detected": fallback,
        "context_distribution": dict(sorted(by_ctx.items())),
        "mean_vision_s": round(statistics.mean(r["non_decoder_ttft_s"] for r in rows), 3),
        "mean_prefill_tok_s": round(statistics.mean(r["prefill_tok_s"] for r in rows), 1),
        "mean_decode_tok_s": round(statistics.mean(r["decode_tok_s"] for r in rows), 2),
        "mean_out_tokens": round(statistics.mean(r["out_tokens"] for r in rows), 1),
        "max_out_tokens": max(r["out_tokens"] for r in rows),
        "mean_wall_total_s": round(statistics.mean(r["wall_total_s"] for r in rows), 2),
        "mean_ssim_all50": round(statistics.mean(r["visual_eval"]["ssim"] if r["svg_valid"] else 0.0 for r in rows), 4),
        "mean_ssim_valid": round(statistics.mean(r["visual_eval"]["ssim"] for r in valid_rows), 4) if valid_rows else 0.0,
        "mean_psnr_db_valid": round(statistics.mean(r["visual_eval"]["psnr_db"] for r in valid_rows), 2) if valid_rows else 0.0,
        "mean_psnr_score_25_all50": round(statistics.mean(r["psnr_score_25"] for r in rows), 2),
        "mean_psnr_score_25_valid": round(statistics.mean(r["psnr_score_25"] for r in valid_rows), 2) if valid_rows else 0.0,
        "peak_phys_footprint_gb": round(max(r["memory"]["phys_footprint_gb"] for r in rows), 3),
        "by_category": cat_summary,
        "rows": rows,
    }


def evaluate_quant_family(qtag: str, m6_key: str, model_16k: Path, model_32k: Path, m6_data: dict) -> dict[str, Any]:
    rows_8k = [dict(r, context_profile=8192) for r in m6_data["profiles"][m6_key]["rows"]]
    capped_8k_ids = [r["id"] for r in rows_8k if r["hit_output_cap"]]

    # Stage 1: Rerun all 8K-capped images on 16K
    rows_16k_sub, fb_16k, init_16k = run_subset(f"{qtag}_16k", model_16k, capped_8k_ids, 16384, 15000)
    score_rows(f"{qtag}_16k", rows_16k_sub)
    map_16k = {r["id"]: r for r in rows_16k_sub}

    merged_up_to_16k = [map_16k.get(r["id"], r) for r in rows_8k]
    capped_16k_ids = [r["id"] for r in rows_16k_sub if r["hit_output_cap"]]

    # Stage 2: Escalate any 16K-capped images to 32K
    rows_32k_sub, fb_32k, init_32k = run_subset(f"{qtag}_32k", model_32k, capped_16k_ids, 32768, 30000)
    score_rows(f"{qtag}_32k", rows_32k_sub)
    map_32k = {r["id"]: r for r in rows_32k_sub}

    merged_up_to_32k = [map_32k.get(r["id"], map_16k.get(r["id"], r)) for r in rows_8k]

    fb_8k = bool(m6_data["profiles"][m6_key]["gpu_cpu_fallback_detected"])
    s8 = aggregate_50(f"{qtag}_8k_only", rows_8k, fb_8k)
    s16 = aggregate_50(f"{qtag}_up_to_16k", merged_up_to_16k, fb_8k or fb_16k)
    s32 = aggregate_50(f"{qtag}_up_to_32k", merged_up_to_32k, fb_8k or fb_16k or fb_32k)

    for s in (s8, s16, s32):
        print(
            f"  ==> [{s['profile']:18s}] valid={s['valid_xml_count']:2d}/50 ({100*s['valid_xml_rate']:5.1f}%) "
            f"cap={s['hit_output_cap_count']:2d} rep={s['repetitive_count']} fb={s['gpu_cpu_fallback_detected']} "
            f"SSIM(all50/val)={s['mean_ssim_all50']:.4f}/{s['mean_ssim_valid']:.4f} "
            f"PSNR={s['mean_psnr_db_valid']:5.2f}dB score(all50)={s['mean_psnr_score_25_all50']:5.2f}/25 "
            f"dec={s['mean_decode_tok_s']:5.1f}t/s peak_phys={s['peak_phys_footprint_gb']:.2f}GB",
            flush=True,
        )
    return {
        "cold_init_16k_s": init_16k,
        "cold_init_32k_s": init_32k,
        "capped_8k_count": len(capped_8k_ids),
        "capped_16k_count": len(capped_16k_ids),
        "stages": {"8k_only": s8, "up_to_16k": s16, "up_to_32k": s32},
    }


def main() -> int:
    m6_data = json.loads(Path("artifacts/milestone6_50img_benchmark.json").read_text())
    report = {
        "dataset": "ernie-research/Unlimited-SVG-Bench (all 50 stratified images across 15 categories, MIT)",
        "methodology": "All 50 images evaluated on 8K (max_out=7000); all 8K-capped images rerun on 16K (max_out=15000); any 16K-capped images escalated to 32K (max_out=30000). All 50 images remain in every denominator (failed/truncated count as 0).",
        "families": {
            "int4_b32": evaluate_quant_family(
                "int4_b32",
                "m4_8k_int4_b32",
                Path("artifacts/unlimited-svg-m5-16k-int4_b32.litertlm"),
                Path("artifacts/unlimited-svg-m5-32k-int4_b32.litertlm"),
                m6_data,
            ),
            "int8_ch": evaluate_quant_family(
                "int8_ch",
                "m4_8k_int8_ch",
                Path("artifacts/unlimited-svg-m5-16k-int8_ch.litertlm"),
                Path("artifacts/unlimited-svg-m5-32k-int8_ch.litertlm"),
                m6_data,
            ),
        },
    }
    out_p = Path("artifacts/milestone7_50img_complete_benchmark.json")
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved complete 50-image 8K->16K->32K benchmark report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
