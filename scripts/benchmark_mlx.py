#!/usr/bin/env python3
"""Head-to-head MLX benchmark (`unlimited-svg-mlx` + `mlx-vlm`) on Apple M4 Pro.

Materializes a local native MLX affine Q8 checkpoint from `artifacts/baidu-unlimited-svg`
(zero extra network downloads, giving MLX Q8 a fair native cold-start weight load),
then benchmarks both `q8` and `bf16` in isolated subprocesses using `artifacts/bench_mlx_venv`
across identical fixtures, greedy decoding (`temperature=0.0`), and `max_tokens=7000` (matching 8K
LiteRT-LM) plus optional 32K check on `dense_infographic.png`.

Clears `model.cached_key` before every timed run so vision encoding is always genuinely executed.
Measures cold process init + Metal JIT vs warm resident inference, `vision_s`, `decoder_ttft_s`,
`wall_ttft_s`, `decode_tok_s`, `peak_host_rss_gb`, macOS `phys_footprint_gb`, and `mlx_peak_gb`,
then scores all saved SVGs with `validate_svg_generation` and `evaluate_svg_visual_similarity`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from deepseek_ocr_litert.svg_validation import validate_svg_generation
from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity


MLX_PYTHON = Path("artifacts/bench_mlx_venv/bin/python")
BAIDU_DIR = Path("artifacts/baidu-unlimited-svg")
MLX_Q8_DIR = Path("artifacts/mlx_unlimited_svg_q8")
SVG_DIR = Path("artifacts/bench_mlx_svgs")
RENDER_DIR = Path("artifacts/bench_mlx_renders")
OUT_JSON = Path("artifacts/bench_mlx_results.json")

FIXTURES_5 = [
    Path("tests/fixtures/play_icon.png"),
    Path("tests/fixtures/bar_chart.png"),
    Path("tests/fixtures/unlimited_svg_logo.png"),
    Path("tests/fixtures/gradient_badge.png"),
    Path("tests/fixtures/flowchart_diagram.png"),
]

PREP_Q8_CODE = r"""
import json, shutil, sys, time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm.models.deepseekocr import Model, ModelConfig
from unlimited_svg_mlx.weights import load_official, quantize

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
cfg_dict = json.loads((src / "config.json").read_text())
config = ModelConfig.from_dict(cfg_dict)
config.vision_config.layer_norm_eps = 1e-5
model = Model(config)
load_official(model, src)
quantize(model)
mx.eval(model.parameters())

flat = dict(tree_flatten(model.parameters()))
shard_name = "model.safetensors"
mx.save_safetensors(str(dst / shard_name), flat)
index = {"metadata": {}, "weight_map": {k: shard_name for k in sorted(flat.keys())}}
(dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

cfg_dict["unlimited_svg_mlx"] = {"format_version": 1, "precision": "q8"}
(dst / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
shutil.copy2(src / "tokenizer.json", dst / "tokenizer.json")
sz = (dst / shard_name).stat().st_size
print(json.dumps({"shard_bytes": sz, "shard_gb": round(sz / 1e9, 3), "elapsed_s": round(time.perf_counter() - t0, 2)}))
"""

WORKER_CODE = r"""
import ctypes, json, re, resource, sys, time
from pathlib import Path
import mlx.core as mx
from unlimited_svg_mlx.model import UnlimitedSVG, load_canvas

precision = sys.argv[1]
model_dir = sys.argv[2]
fixtures = json.loads(sys.argv[3])
max_tokens = int(sys.argv[4])
svg_dir = Path(sys.argv[5])
svg_dir.mkdir(parents=True, exist_ok=True)


def get_macos_mem():
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    phys_gb = -1.0
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        mach_task_self = libc.mach_task_self
        mach_task_self.restype = ctypes.c_uint32

        class TaskVmInfo(ctypes.Structure):
            _fields_ = [
                ("virtual_size", ctypes.c_uint64),
                ("region_count", ctypes.c_int32),
                ("page_size", ctypes.c_int32),
                ("resident_size", ctypes.c_uint64),
                ("resident_size_peak", ctypes.c_uint64),
                ("device", ctypes.c_uint64),
                ("device_peak", ctypes.c_uint64),
                ("internal", ctypes.c_uint64),
                ("internal_peak", ctypes.c_uint64),
                ("external", ctypes.c_uint64),
                ("external_peak", ctypes.c_uint64),
                ("reusable", ctypes.c_uint64),
                ("reusable_peak", ctypes.c_uint64),
                ("purgeable_volatile_pmap", ctypes.c_uint64),
                ("purgeable_volatile_resident", ctypes.c_uint64),
                ("purgeable_volatile_virtual", ctypes.c_uint64),
                ("compressed", ctypes.c_uint64),
                ("compressed_peak", ctypes.c_uint64),
                ("compressed_lifetime", ctypes.c_uint64),
                ("phys_footprint", ctypes.c_uint64),
                ("_pad", ctypes.c_uint64 * 32),
            ]

        info = TaskVmInfo()
        count = ctypes.c_uint32(87)
        if libc.task_info(mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count)) == 0:
            phys_gb = info.phys_footprint / (1024**3)
    except Exception:
        pass
    return {
        "peak_host_rss_gb": round(rss_gb, 3),
        "phys_footprint_gb": round(phys_gb, 3),
        "mlx_peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "mlx_active_gb": round(mx.get_active_memory() / (1024**3), 3),
    }


t_init0 = time.perf_counter()
model = UnlimitedSVG(precision=precision, model_dir=model_dir, screened_head=True)
init_s = time.perf_counter() - t_init0


def run_once(img_path: str, cache_state: str, cap: int):
    mx.reset_peak_memory()
    # CRITICAL: clear embedding cache so vision encoder always executes cleanly!
    model.cached_key = None
    model.cached_embeds = None

    t0 = time.perf_counter()
    canvas = load_canvas(img_path)
    t_prep = time.perf_counter()

    embeddings = model._embed(canvas)
    t_vis = time.perf_counter()

    ids = []
    t_first = None
    for _, (val,) in model._decode(embeddings, temperature=0.0, max_tokens=cap, seed=None):
        if t_first is None:
            t_first = time.perf_counter()
        if val == model.eos:
            break
        ids.append(val)
    t_end = time.perf_counter()

    raw = model.tokenizer.decode(ids, skip_special_tokens=False)
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    stem = Path(img_path).stem
    svg_path = ""
    if m:
        sp = svg_dir / f"mlx_{precision}_{stem}_{cache_state}.svg"
        sp.write_text(m.group(), encoding="utf-8")
        svg_path = str(sp)

    out_tok = len(ids)
    dec_s = max((t_end - t_first) if t_first is not None else 1e-6, 1e-6)
    dec_tok_s = (out_tok - 1) / dec_s if out_tok > 1 else 0.0
    dec_ttft_s = (t_first - t_vis) if t_first is not None else (t_end - t_vis)
    prefill_tok_s = len(model.ids) / max(dec_ttft_s, 1e-6)

    mem = get_macos_mem()
    mx.clear_cache()
    return {
        "precision": precision,
        "image": Path(img_path).name,
        "cache_state": cache_state,
        "max_out_cap": cap,
        "init_s": round(init_s, 3) if cache_state == "cold" else 0.0,
        "prep_ms": round((t_prep - t0) * 1000, 1),
        "vision_s": round(t_vis - t_prep, 3),
        "decoder_ttft_s": round(dec_ttft_s, 3),
        "prefill_tokens": len(model.ids),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "wall_ttft_s": round(((t_first or t_end) - t_prep), 3),
        "out_tokens": out_tok,
        "decode_tok_s": round(dec_tok_s, 2),
        "wall_total_s": round(t_end - t0, 3),
        "memory": mem,
        "svg_path": svg_path,
        "raw_text": raw if not svg_path else "",
    }


rows = []
# Cold run on first fixture (includes Metal pipeline JIT on first run)
rows.append(run_once(fixtures[0]["path"], "cold", fixtures[0]["max_tokens"]))
# Warm runs on all fixtures
for fx in fixtures:
    rows.append(run_once(fx["path"], "warm", fx["max_tokens"]))

print("__MLX_RESULT__" + json.dumps({
    "precision": precision,
    "mlx_version": mx.__version__,
    "init_s": round(init_s, 3),
    "rows": rows,
}))
"""


def ensure_q8_checkpoint() -> dict[str, Any]:
    shard = MLX_Q8_DIR / "model.safetensors"
    if shard.exists() and (MLX_Q8_DIR / "config.json").exists():
        sz = shard.stat().st_size
        return {"shard_bytes": sz, "shard_gb": round(sz / 1e9, 3), "cached": True}
    print(f"Materializing native MLX Q8 checkpoint into {MLX_Q8_DIR} ...", flush=True)
    proc = subprocess.run(
        [str(MLX_PYTHON), "-c", PREP_Q8_CODE, str(BAIDU_DIR), str(MLX_Q8_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    info["cached"] = False
    print(f"Materialized MLX Q8 checkpoint: {info}", flush=True)
    return info


def run_precision(precision: str, model_dir: Path, fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    print(f"\n=== Running MLX {precision.upper()} ({model_dir}) ===", flush=True)
    proc = subprocess.run(
        [
            str(MLX_PYTHON),
            "-c",
            WORKER_CODE,
            precision,
            str(model_dir),
            json.dumps(fixtures),
            "7000",
            str(SVG_DIR),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MLX {precision} worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("__MLX_RESULT__"):
            payload = json.loads(line[len("__MLX_RESULT__"):])
    if payload is None:
        raise RuntimeError(f"Missing MLX result line:\n{proc.stdout}\n{proc.stderr}")

    # Score SVGs in main environment (Chrome rasterizer + SSIM/PSNR + text recall)
    eval_manifest = json.loads(Path("tests/fixtures/eval_manifest.json").read_text())
    expected_labels = {f["file"]: f.get("expected_labels", []) for f in eval_manifest}

    disk_gb = round(sum(p.stat().st_size for p in model_dir.glob("*.safetensors")) / 1e9, 3)
    payload["model_size_gb"] = disk_gb

    for r in payload["rows"]:
        r["model_size_gb"] = disk_gb
        sp = Path(r["svg_path"]) if r.get("svg_path") else None
        text = sp.read_text(encoding="utf-8") if sp and sp.exists() else r.get("raw_text", "")
        r.pop("raw_text", None)
        vrep = validate_svg_generation(text, output_tokens=r["out_tokens"], max_output_tokens=r["max_out_cap"])
        r["svg_valid"] = vrep.valid
        r["xml_valid"] = vrep.xml_valid
        r["svg_chars"] = vrep.svg_chars
        r["svg_elements"] = vrep.element_count
        r["is_repetitive"] = vrep.is_repetitive
        r["hit_output_cap"] = vrep.hit_output_cap
        r["validation_errors"] = list(vrep.errors)

        if sp and sp.exists():
            img_path = Path("tests/fixtures") / r["image"]
            ren_p = RENDER_DIR / f"mlx_{precision}_{img_path.stem}_{r['cache_state']}.png"
            ve = evaluate_svg_visual_similarity(
                img_path, text, expected_labels=expected_labels.get(r["image"], []), save_render_path=ren_p
            )
            r["visual_eval"] = ve.to_dict()
        else:
            r["visual_eval"] = {}

        mem = r["memory"]
        ve_d = r["visual_eval"]
        print(
            f"  [MLX-{precision:4s} | {r['cache_state']:4s} | {r['image']:22s}] "
            f"init={r['init_s']:5.2f}s vis={r['vision_s']:4.2f}s dec_ttft={r['decoder_ttft_s']:4.2f}s "
            f"prefill={r['prefill_tok_s']:6.1f}t/s tok={r['out_tokens']:5d} dec={r['decode_tok_s']:5.1f}t/s "
            f"wall={r['wall_total_s']:5.1f}s phys={mem['phys_footprint_gb']:4.2f}GB mlx_pk={mem['mlx_peak_gb']:4.2f}GB "
            f"valid={str(r['svg_valid']):5s} SSIM={ve_d.get('ssim', -1):.4f}",
            flush=True,
        )

    return payload


def main() -> int:
    q8_info = ensure_q8_checkpoint()
    q8_fixtures = [{"path": str(p), "max_tokens": 7000} for p in FIXTURES_5] + [
        {"path": "tests/fixtures/dense_infographic.png", "max_tokens": 30000}
    ]
    bf16_fixtures = [{"path": str(p), "max_tokens": 7000} for p in FIXTURES_5]

    report = {
        "q8_checkpoint": q8_info,
        "q8": run_precision("q8", MLX_Q8_DIR, q8_fixtures),
        "bf16": run_precision("bf16", BAIDU_DIR, bf16_fixtures),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved MLX head-to-head benchmark report to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
