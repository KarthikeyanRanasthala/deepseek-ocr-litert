#!/usr/bin/env python3
"""Rescore all existing saved SVGs under `artifacts/` with the aligned letterbox-cropped
visual similarity evaluator and strict `<text>`/`<tspan>` fidelity scorer.

Never modifies original raw milestone JSONs; writes a single consolidated report to
`artifacts/aligned_rescore_summary.json`.
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity

PSNR_THRESHOLDS = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0)

HEAD_TO_HEAD_5 = (
    "play_icon.png",
    "bar_chart.png",
    "unlimited_svg_logo.png",
    "gradient_badge.png",
    "flowchart_diagram.png",
)


def psnr_bench_score(psnr_db: float, valid: bool) -> float:
    if not valid:
        return 0.0
    hits = sum(1 for t in PSNR_THRESHOLDS if psnr_db >= t)
    return round(hits * (25.0 / 9.0), 4)


def _eval_task(task: tuple[str, str, tuple[str, ...]]) -> tuple[tuple[str, str, tuple[str, ...]], dict[str, Any]]:
    img_s, svg_s, labels = task
    svg_text = Path(svg_s).read_text(encoding="utf-8")
    res = evaluate_svg_visual_similarity(
        Path(img_s),
        svg_text,
        expected_labels=list(labels),
    )
    return task, res.to_dict()


def _batch_evaluate(
    tasks: set[tuple[str, str, tuple[str, ...]]],
    max_workers: int = 4,
) -> dict[tuple[str, str, tuple[str, ...]], dict[str, Any]]:
    results: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
    ordered = sorted(tasks)
    t0 = time.perf_counter()
    print(f"Rescoring {len(ordered)} unique (image, svg) pairs with {max_workers} Chrome workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (key, val) in enumerate(pool.map(_eval_task, ordered), 1):
            results[key] = val
            if idx % 25 == 0 or idx == len(ordered):
                elapsed = time.perf_counter() - t0
                print(f"  [{idx:3d}/{len(ordered):3d}] elapsed={elapsed:5.1f}s", flush=True)
    return results


def _aggregate_50_stage(
    rows: list[dict[str, Any]],
    old_stage: dict[str, Any],
    cache: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]],
    base_dir: Path,
    include_rows: bool = False,
) -> dict[str, Any]:
    assert len(rows) == 50, f"Expected 50 rows, got {len(rows)}"
    scored_rows: list[dict[str, Any]] = []
    for r in rows:
        valid = bool(r["svg_valid"])
        sp = r.get("svg_path", "")
        old_ve = r.get("visual_eval") or {}
        if valid and sp:
            key = (str(base_dir / r["image"]), str(Path(sp)), ())
            aligned_ve = cache[key]
            aligned_psnr_25 = psnr_bench_score(float(aligned_ve["psnr_db"]), True)
        else:
            aligned_ve = {}
            aligned_psnr_25 = 0.0
        scored_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "image": r["image"],
                "context_profile": r.get("context_profile", 8192),
                "out_tokens": r["out_tokens"],
                "svg_valid": valid,
                "hit_output_cap": bool(r["hit_output_cap"]),
                "is_repetitive": bool(r["is_repetitive"]),
                "svg_path": sp,
                "old_visual_eval": old_ve,
                "old_psnr_score_25": float(r.get("psnr_score_25", 0.0)),
                "aligned_visual_eval": aligned_ve,
                "aligned_psnr_score_25": aligned_psnr_25,
            }
        )

    valid_rows = [x for x in scored_rows if x["svg_valid"]]

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in scored_rows:
        by_cat[x["category"]].append(x)

    cat_summary: dict[str, Any] = {}
    old_by_cat = old_stage.get("by_category", {})
    for cat, cr in sorted(by_cat.items()):
        v_cr = [x for x in cr if x["svg_valid"]]
        oc = old_by_cat.get(cat, {})
        cat_summary[cat] = {
            "count": len(cr),
            "valid": len(v_cr),
            "valid_rate": round(len(v_cr) / len(cr), 4),
            "old_mean_ssim_all50": oc.get("mean_ssim_all50", 0.0),
            "old_mean_ssim_valid": oc.get("mean_ssim_valid", 0.0),
            "old_mean_psnr_valid": oc.get("mean_psnr_valid", 0.0),
            "old_mean_psnr_score_25_all": oc.get("mean_psnr_score_25_all", 0.0),
            "mean_ssim_all50": round(
                statistics.mean(x["aligned_visual_eval"]["ssim"] if x["svg_valid"] else 0.0 for x in cr), 4
            ),
            "mean_ssim_valid": round(
                statistics.mean(x["aligned_visual_eval"]["ssim"] for x in v_cr), 4
            )
            if v_cr
            else 0.0,
            "mean_psnr_valid": round(
                statistics.mean(x["aligned_visual_eval"]["psnr_db"] for x in v_cr), 2
            )
            if v_cr
            else 0.0,
            "mean_psnr_score_25_all": round(statistics.mean(x["aligned_psnr_score_25"] for x in cr), 2),
            "mean_psnr_score_25_valid": round(statistics.mean(x["aligned_psnr_score_25"] for x in v_cr), 2)
            if v_cr
            else 0.0,
        }

    old_metrics = {
        "mean_ssim_all50": old_stage["mean_ssim_all50"],
        "mean_ssim_valid": old_stage["mean_ssim_valid"],
        "mean_psnr_db_valid": old_stage["mean_psnr_db_valid"],
        "mean_psnr_score_25_all50": old_stage["mean_psnr_score_25_all50"],
        "mean_psnr_score_25_valid": old_stage["mean_psnr_score_25_valid"],
    }
    aligned_metrics = {
        "mean_ssim_all50": round(
            statistics.mean(x["aligned_visual_eval"]["ssim"] if x["svg_valid"] else 0.0 for x in scored_rows), 4
        ),
        "mean_ssim_valid": round(
            statistics.mean(x["aligned_visual_eval"]["ssim"] for x in valid_rows), 4
        )
        if valid_rows
        else 0.0,
        "mean_psnr_db_valid": round(
            statistics.mean(x["aligned_visual_eval"]["psnr_db"] for x in valid_rows), 2
        )
        if valid_rows
        else 0.0,
        "mean_psnr_score_25_all50": round(
            statistics.mean(x["aligned_psnr_score_25"] for x in scored_rows), 2
        ),
        "mean_psnr_score_25_valid": round(
            statistics.mean(x["aligned_psnr_score_25"] for x in valid_rows), 2
        )
        if valid_rows
        else 0.0,
        "mean_pixel_mae_valid": round(
            statistics.mean(x["aligned_visual_eval"]["pixel_mae"] for x in valid_rows), 4
        )
        if valid_rows
        else 0.0,
    }
    delta = {
        k: round(aligned_metrics[k] - old_metrics[k], 4)
        for k in old_metrics
    }

    out: dict[str, Any] = {
        "profile": old_stage["profile"],
        "total_images": 50,
        "valid_xml_count": len(valid_rows),
        "valid_xml_rate": round(len(valid_rows) / 50.0, 4),
        "hit_output_cap_count": old_stage["hit_output_cap_count"],
        "repetitive_count": old_stage["repetitive_count"],
        "old": old_metrics,
        "aligned": aligned_metrics,
        "delta": delta,
        "by_category": cat_summary,
    }
    if include_rows:
        out["rows"] = scored_rows
    return out


def _m6_long32k_svg_path(run: dict[str, Any]) -> Path:
    img_stem = Path(run["image"]).stem
    phase = run["phase"]
    if phase == "screen_32k_int4b32":
        return Path("artifacts/milestone6_long32k_svgs") / f"m5_32k_int4b32_{img_stem}.svg"
    tag = phase.removeprefix("cross_")
    return Path("artifacts/milestone6_long32k_svgs") / f"{tag}_{img_stem}.svg"


def _m5_svg_tag(model_name: str) -> str:
    stem = Path(model_name).stem.removeprefix("unlimited-svg-")
    return stem.replace("-", "_").replace("int8_ch", "int8").replace("int4_b32", "int4b32")


def main() -> int:
    eval_manifest = json.loads(Path("tests/fixtures/eval_manifest.json").read_text(encoding="utf-8"))
    expected_labels_map: dict[str, tuple[str, ...]] = {
        item["file"]: tuple(item.get("expected_labels", [])) for item in eval_manifest
    }

    bench50_dir = Path("artifacts/unlimited_svg_bench_50")
    fixtures_dir = Path("tests/fixtures")

    m7_data = json.loads(Path("artifacts/milestone7_50img_complete_benchmark.json").read_text(encoding="utf-8"))
    m6_long_data = json.loads(Path("artifacts/milestone6_long32k_10k_report.json").read_text(encoding="utf-8"))
    m4_data = json.loads(Path("artifacts/milestone4_expanded_eval.json").read_text(encoding="utf-8"))
    mlx_data = json.loads(Path("artifacts/bench_mlx_results.json").read_text(encoding="utf-8"))
    onnx_data = json.loads(Path("artifacts/bench_onnx_webgpu_scored.json").read_text(encoding="utf-8"))
    m5_path = Path("artifacts/milestone5_long_context_eval.json")
    m5_data = json.loads(m5_path.read_text(encoding="utf-8")) if m5_path.exists() else []

    # 1. Collect all unique (source_image, svg_path, expected_labels) tasks across every suite
    tasks: set[tuple[str, str, tuple[str, ...]]] = set()

    # 50-image benchmark
    for fdata in m7_data["families"].values():
        for sdata in fdata["stages"].values():
            for r in sdata["rows"]:
                if r.get("svg_valid") and r.get("svg_path") and Path(r["svg_path"]).exists():
                    tasks.add((str(bench50_dir / r["image"]), str(Path(r["svg_path"])), ()))

    # M6 long-context >10K / >18K
    for r in m6_long_data["runs"]:
        svg_p = _m6_long32k_svg_path(r)
        if svg_p.exists():
            tasks.add((str(bench50_dir / "images" / r["image"]), str(svg_p), ()))

    # M4 expanded 8-fixture
    for r in m4_data:
        tag = Path(r["model"]).stem
        img_p = fixtures_dir / r["image"]
        svg_p = Path("artifacts/milestone4_svgs") / f"{tag}_{img_p.stem}_{r['cache_state']}.svg"
        if svg_p.exists():
            tasks.add((str(img_p), str(svg_p), expected_labels_map.get(r["image"], ())))

    # MLX
    for prec in ("q8", "bf16"):
        for r in mlx_data[prec]["rows"]:
            svg_p = Path(r["svg_path"])
            if svg_p.exists():
                img_p = fixtures_dir / r["image"]
                tasks.add((str(img_p), str(svg_p), expected_labels_map.get(r["image"], ())))

    # ONNX
    for r in onnx_data["results"]:
        svg_p = Path(r["svg_path"])
        if svg_p.exists():
            img_p = fixtures_dir / r["image"]
            tasks.add((str(img_p), str(svg_p), expected_labels_map.get(r["image"], ())))

    # M5 long-context (completeness)
    for r in m5_data:
        tag = _m5_svg_tag(r["model"])
        img_p = fixtures_dir / r["image"]
        svg_p = Path("artifacts/milestone5_svgs") / f"{tag}_{img_p.stem}_{r['cache_state']}.svg"
        if svg_p.exists():
            tasks.add((str(img_p), str(svg_p), expected_labels_map.get(r["image"], ())))

    # 2. Execute all evaluations in parallel
    cache = _batch_evaluate(tasks, max_workers=4)

    # 3. Assemble 50-image benchmark results
    bench50_out: dict[str, Any] = {}
    for fam in ("int4_b32", "int8_ch"):
        fdata = m7_data["families"][fam]
        stages_out: dict[str, Any] = {}
        for stage in ("8k_only", "up_to_16k", "up_to_32k"):
            sdata = fdata["stages"][stage]
            stages_out[stage] = _aggregate_50_stage(
                sdata["rows"],
                sdata,
                cache,
                bench50_dir,
                include_rows=(stage == "up_to_32k"),
            )
        bench50_out[fam] = {
            "capped_8k_count": fdata["capped_8k_count"],
            "capped_16k_count": fdata["capped_16k_count"],
            "stages": stages_out,
        }

    # 4. Assemble M6 long-context >10K / >18K results
    m6_runs_out: list[dict[str, Any]] = []
    m6_highlights: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in m6_long_data["runs"]:
        svg_p = _m6_long32k_svg_path(r)
        img_p = bench50_dir / "images" / r["image"]
        raw_ve = r.get("visual_eval") or {}
        aligned_ve = cache.get((str(img_p), str(svg_p), ()), {}) if svg_p.exists() else {}
        entry = {
            "phase": r["phase"],
            "model": r["model"],
            "image": r["image"],
            "max_num_tokens": r["max_num_tokens"],
            "out_tokens": r["out_tokens"],
            "total_tokens": r["total_tokens"],
            "svg_valid": bool(r["svg_valid"]),
            "hit_output_cap": bool(r["hit_output_cap"]),
            "svg_path": str(svg_p) if svg_p.exists() else "",
            "raw_json_visual_eval": raw_ve,
            "aligned_visual_eval": aligned_ve,
            "raw_psnr_score_25": psnr_bench_score(float(raw_ve["psnr_db"]), bool(r["svg_valid"]))
            if raw_ve
            else 0.0,
            "aligned_psnr_score_25": psnr_bench_score(float(aligned_ve["psnr_db"]), bool(r["svg_valid"]))
            if aligned_ve
            else 0.0,
        }
        m6_runs_out.append(entry)
        if r["image"] in ("scene-052.jpg", "anime-083.jpg"):
            m6_highlights[r["image"]].append(entry)

    # 5. Assemble M4 expanded 8-fixture results
    m4_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in m4_data:
        tag = Path(r["model"]).stem
        img_p = fixtures_dir / r["image"]
        svg_p = Path("artifacts/milestone4_svgs") / f"{tag}_{img_p.stem}_{r['cache_state']}.svg"
        labels = expected_labels_map.get(r["image"], ())
        aligned_ve = cache.get((str(img_p), str(svg_p), labels), {}) if svg_p.exists() else {}
        m4_by_model[r["model"]].append(
            {
                "image": r["image"],
                "cache_state": r["cache_state"],
                "category": r.get("category", ""),
                "svg_valid": bool(r["svg_valid"]),
                "out_tokens": r["out_tokens"],
                "svg_path": str(svg_p) if svg_p.exists() else "",
                "old_visual_eval": r.get("visual_eval") or {},
                "aligned_visual_eval": aligned_ve,
            }
        )

    def _summarize_fixture_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [x for x in rows if x["svg_valid"] and x["aligned_visual_eval"]]
        old_text = {
            x["image"]: x["old_visual_eval"].get("text_fidelity", {}).get("recall")
            for x in rows
            if x["old_visual_eval"].get("text_fidelity", {}).get("expected_count", 0) > 0
        }
        aligned_text = {
            x["image"]: x["aligned_visual_eval"].get("text_fidelity", {}).get("recall")
            for x in rows
            if x["aligned_visual_eval"].get("text_fidelity", {}).get("expected_count", 0) > 0
        }
        return {
            "count": len(rows),
            "valid_count": len(valid),
            "old_mean_ssim": round(statistics.mean(x["old_visual_eval"]["ssim"] for x in valid), 4) if valid else 0.0,
            "aligned_mean_ssim": round(statistics.mean(x["aligned_visual_eval"]["ssim"] for x in valid), 4)
            if valid
            else 0.0,
            "old_mean_psnr_db": round(statistics.mean(x["old_visual_eval"]["psnr_db"] for x in valid), 2)
            if valid
            else 0.0,
            "aligned_mean_psnr_db": round(statistics.mean(x["aligned_visual_eval"]["psnr_db"] for x in valid), 2)
            if valid
            else 0.0,
            "old_mean_pixel_mae": round(statistics.mean(x["old_visual_eval"]["pixel_mae"] for x in valid), 4)
            if valid
            else 0.0,
            "aligned_mean_pixel_mae": round(statistics.mean(x["aligned_visual_eval"]["pixel_mae"] for x in valid), 4)
            if valid
            else 0.0,
            "old_text_recall_by_fixture": old_text,
            "aligned_text_recall_by_fixture": aligned_text,
        }

    m4_out: dict[str, Any] = {}
    for model_name, rows in m4_by_model.items():
        warm_8 = [x for x in rows if x["cache_state"] == "warm"]
        warm_5 = [x for x in warm_8 if x["image"] in HEAD_TO_HEAD_5]
        m4_out[model_name] = {
            "warm_8fixture_summary": _summarize_fixture_rows(warm_8),
            "warm_5fixture_summary": _summarize_fixture_rows(warm_5),
            "rows": rows,
        }

    # 6. Assemble MLX 5-fixture results (plus q8 dense_infographic row)
    mlx_out: dict[str, Any] = {}
    for prec in ("q8", "bf16"):
        rows_out = []
        for r in mlx_data[prec]["rows"]:
            img_p = fixtures_dir / r["image"]
            svg_p = Path(r["svg_path"])
            labels = expected_labels_map.get(r["image"], ())
            aligned_ve = cache.get((str(img_p), str(svg_p), labels), {}) if svg_p.exists() else {}
            rows_out.append(
                {
                    "image": r["image"],
                    "cache_state": r["cache_state"],
                    "svg_valid": bool(r["svg_valid"]),
                    "out_tokens": r["out_tokens"],
                    "svg_path": str(svg_p),
                    "old_visual_eval": r.get("visual_eval") or {},
                    "aligned_visual_eval": aligned_ve,
                }
            )
        warm_5 = [x for x in rows_out if x["cache_state"] == "warm" and x["image"] in HEAD_TO_HEAD_5]
        mlx_out[prec] = {
            "warm_5fixture_summary": _summarize_fixture_rows(warm_5),
            "rows": rows_out,
        }

    # 7. Assemble ONNX 5-fixture results (BOTH valid-only AND invalid-scored-zero!)
    onnx_rows_out = []
    for r in onnx_data["results"]:
        img_p = fixtures_dir / r["image"]
        svg_p = Path(r["svg_path"])
        labels = expected_labels_map.get(r["image"], ())
        aligned_ve = cache.get((str(img_p), str(svg_p), labels), {}) if svg_p.exists() else {}
        onnx_rows_out.append(
            {
                "image": r["image"],
                "cache_state": r["cache_state"],
                "svg_valid": bool(r["svg_valid"]),
                "xml_valid": bool(r["xml_valid"]),
                "validation_errors": r.get("validation_errors", []),
                "out_tokens": r["out_tokens"],
                "svg_path": str(svg_p),
                "old_visual_eval": r.get("visual_eval") or {},
                "aligned_visual_eval": aligned_ve,
            }
        )
    onnx_warm_5 = [x for x in onnx_rows_out if x["cache_state"] == "warm" and x["image"] in HEAD_TO_HEAD_5]
    onnx_valid = [x for x in onnx_warm_5 if x["svg_valid"]]
    onnx_invalid = [x["image"] for x in onnx_warm_5 if not x["svg_valid"]]
    onnx_out = {
        "warm_5fixture_summary": {
            "total_fixtures": len(onnx_warm_5),
            "valid_count": len(onnx_valid),
            "invalid_fixtures": onnx_invalid,
            "old_mean_ssim_valid_only": round(
                statistics.mean(x["old_visual_eval"]["ssim"] for x in onnx_valid), 4
            ),
            "aligned_mean_ssim_valid_only": round(
                statistics.mean(x["aligned_visual_eval"]["ssim"] for x in onnx_valid), 4
            ),
            "old_mean_ssim_invalid_zero": round(
                statistics.mean(x["old_visual_eval"]["ssim"] if x["svg_valid"] else 0.0 for x in onnx_warm_5), 4
            ),
            "aligned_mean_ssim_invalid_zero": round(
                statistics.mean(x["aligned_visual_eval"]["ssim"] if x["svg_valid"] else 0.0 for x in onnx_warm_5), 4
            ),
            "old_mean_ssim_all5_raw_unfiltered": round(
                statistics.mean(x["old_visual_eval"]["ssim"] for x in onnx_warm_5), 4
            ),
            "old_mean_psnr_db_valid_only": round(
                statistics.mean(x["old_visual_eval"]["psnr_db"] for x in onnx_valid), 2
            ),
            "aligned_mean_psnr_db_valid_only": round(
                statistics.mean(x["aligned_visual_eval"]["psnr_db"] for x in onnx_valid), 2
            ),
            "old_mean_psnr_db_invalid_zero": round(
                statistics.mean(x["old_visual_eval"]["psnr_db"] if x["svg_valid"] else 0.0 for x in onnx_warm_5), 2
            ),
            "aligned_mean_psnr_db_invalid_zero": round(
                statistics.mean(x["aligned_visual_eval"]["psnr_db"] if x["svg_valid"] else 0.0 for x in onnx_warm_5),
                2,
            ),
            "old_text_recall_by_fixture": {
                x["image"]: x["old_visual_eval"].get("text_fidelity", {}).get("recall")
                for x in onnx_warm_5
                if x["old_visual_eval"].get("text_fidelity", {}).get("expected_count", 0) > 0
            },
            "aligned_text_recall_by_fixture": {
                x["image"]: x["aligned_visual_eval"].get("text_fidelity", {}).get("recall")
                for x in onnx_warm_5
                if x["aligned_visual_eval"].get("text_fidelity", {}).get("expected_count", 0) > 0
            },
        },
        "rows": onnx_rows_out,
    }

    # 8. Assemble M5 long-context results (completeness)
    m5_rows_out = []
    for r in m5_data:
        tag = _m5_svg_tag(r["model"])
        img_p = fixtures_dir / r["image"]
        svg_p = Path("artifacts/milestone5_svgs") / f"{tag}_{img_p.stem}_{r['cache_state']}.svg"
        labels = expected_labels_map.get(r["image"], ())
        aligned_ve = cache.get((str(img_p), str(svg_p), labels), {}) if svg_p.exists() else {}
        m5_rows_out.append(
            {
                "model": r["model"],
                "image": r["image"],
                "cache_state": r["cache_state"],
                "svg_valid": bool(r["svg_valid"]),
                "out_tokens": r["out_tokens"],
                "svg_path": str(svg_p) if svg_p.exists() else "",
                "old_visual_eval": r.get("visual_eval") or {},
                "aligned_visual_eval": aligned_ve,
            }
        )

    # 9. Spot-check summary for play_icon (sq), bar_chart (4:3), unlimited_svg_logo (5.4:1), building-022 (1280x797)
    m4_int4_warm = {
        x["image"]: x
        for x in m4_out["unlimited-svg-m4-8k-int4_b32.litertlm"]["rows"]
        if x["cache_state"] == "warm"
    }
    b022_row = next(
        x for x in bench50_out["int4_b32"]["stages"]["up_to_32k"]["rows"] if x["id"] == "building-022"
    )
    spot_checks = {
        "play_icon_m4_int4_b32": {
            "old": m4_int4_warm["play_icon.png"]["old_visual_eval"],
            "aligned": m4_int4_warm["play_icon.png"]["aligned_visual_eval"],
        },
        "bar_chart_m4_int4_b32": {
            "old": m4_int4_warm["bar_chart.png"]["old_visual_eval"],
            "aligned": m4_int4_warm["bar_chart.png"]["aligned_visual_eval"],
        },
        "unlimited_svg_logo_m4_int4_b32": {
            "old": m4_int4_warm["unlimited_svg_logo.png"]["old_visual_eval"],
            "aligned": m4_int4_warm["unlimited_svg_logo.png"]["aligned_visual_eval"],
        },
        "building_022_int4_b32_16k": {
            "old": b022_row["old_visual_eval"],
            "aligned": b022_row["aligned_visual_eval"],
        },
    }

    consolidated = {
        "methodology": (
            "Aligned letterbox-cropped evaluation: every SVG is rasterized onto an SxS square canvas "
            "via sandboxed headless Chrome (CSP-hardened base64 <img> data URI, no --no-sandbox), "
            "cropped to the exact PIL.ImageOps.pad content box matching the source aspect ratio, and "
            "compared pixel-for-pixel against the source image. Text fidelity strictly matches extracted "
            "XML <text>/<tspan> elements only."
        ),
        "unique_pairs_rescored": len(cache),
        "verification_spot_checks": spot_checks,
        "benchmark_50img": bench50_out,
        "m6_long32k_10k": {
            "gt10k_images": m6_long_data["gt10k_images"],
            "gt10k_highlights": dict(m6_highlights),
            "runs": m6_runs_out,
        },
        "m4_expanded_8fixture": m4_out,
        "mlx_5fixture": mlx_out,
        "onnx_5fixture": onnx_out,
        "m5_long_context": m5_rows_out,
    }

    out_path = Path("artifacts/aligned_rescore_summary.json")
    out_path.write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")

    # Print crisp terminal summary
    print("\n================ ALIGNED RESCORE SUMMARY ================")
    print("\n[1] 50-Image Benchmark (Unlimited-SVG-Bench):")
    for fam in ("int4_b32", "int8_ch"):
        for stage in ("8k_only", "up_to_16k", "up_to_32k"):
            s = bench50_out[fam]["stages"][stage]
            o, a = s["old"], s["aligned"]
            print(
                f"  {fam:8s} {stage:9s} ({s['valid_xml_count']:2d}/50): "
                f"SSIM(all50) {o['mean_ssim_all50']:.4f}->{a['mean_ssim_all50']:.4f} | "
                f"SSIM(val) {o['mean_ssim_valid']:.4f}->{a['mean_ssim_valid']:.4f} | "
                f"PSNR(val) {o['mean_psnr_db_valid']:5.2f}->{a['mean_psnr_db_valid']:5.2f} dB | "
                f"Score25(all50/val) {o['mean_psnr_score_25_all50']:5.2f}/{o['mean_psnr_score_25_valid']:5.2f}"
                f"->{a['mean_psnr_score_25_all50']:5.2f}/{a['mean_psnr_score_25_valid']:5.2f}"
            )

    print("\n[2] M6 Long-Context >10K / >18K (scene-052 & anime-083):")
    for img_name in ("scene-052.jpg", "anime-083.jpg"):
        for e in m6_highlights[img_name]:
            rv = e["raw_json_visual_eval"]
            av = e["aligned_visual_eval"]
            print(
                f"  {img_name:13s} {e['phase']:20s} tok={e['out_tokens']:5d} valid={str(e['svg_valid']):5s} "
                f"raw={rv.get('ssim')}/{rv.get('psnr_db')} -> aligned={av.get('ssim')}/{av.get('psnr_db')}"
            )

    print("\n[3] M4 Expanded 8-Fixture (warm 8-fixture & 5-fixture means):")
    for model_name, md in m4_out.items():
        s8 = md["warm_8fixture_summary"]
        s5 = md["warm_5fixture_summary"]
        print(
            f"  {model_name:46s} | 8-fix SSIM {s8['old_mean_ssim']:.4f}->{s8['aligned_mean_ssim']:.4f} "
            f"PSNR {s8['old_mean_psnr_db']:5.2f}->{s8['aligned_mean_psnr_db']:5.2f} | "
            f"5-fix SSIM {s5['old_mean_ssim']:.4f}->{s5['aligned_mean_ssim']:.4f} "
            f"PSNR {s5['old_mean_psnr_db']:5.2f}->{s5['aligned_mean_psnr_db']:5.2f}"
        )

    print("\n[4] MLX 5-Fixture (warm):")
    for prec in ("q8", "bf16"):
        s5 = mlx_out[prec]["warm_5fixture_summary"]
        print(
            f"  MLX-{prec:4s} | 5-fix SSIM {s5['old_mean_ssim']:.4f}->{s5['aligned_mean_ssim']:.4f} "
            f"PSNR {s5['old_mean_psnr_db']:5.2f}->{s5['aligned_mean_psnr_db']:5.2f}"
        )

    print("\n[5] ONNX WebGPU 5-Fixture (warm):")
    os5 = onnx_out["warm_5fixture_summary"]
    print(
        f"  ONNX ({os5['valid_count']}/{os5['total_fixtures']} valid) | "
        f"valid-only SSIM {os5['old_mean_ssim_valid_only']:.4f}->{os5['aligned_mean_ssim_valid_only']:.4f} "
        f"PSNR {os5['old_mean_psnr_db_valid_only']:5.2f}->{os5['aligned_mean_psnr_db_valid_only']:5.2f} | "
        f"invalid=0 SSIM {os5['old_mean_ssim_invalid_zero']:.4f}->{os5['aligned_mean_ssim_invalid_zero']:.4f} "
        f"PSNR {os5['old_mean_psnr_db_invalid_zero']:5.2f}->{os5['aligned_mean_psnr_db_invalid_zero']:5.2f}"
    )

    print(f"\nSaved consolidated aligned rescore summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
