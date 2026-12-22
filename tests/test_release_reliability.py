"""Phase A.5 release-readiness reliability, memory stability, and error-handling tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from deepseek_ocr_litert.svg_validation import validate_svg_generation

RELEASE_MODEL = Path("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm")


def test_predictable_error_handling_bad_model_and_inputs():
    """Stock litert-lm and our builder/validator fail predictably on invalid inputs."""
    import litert_lm as lm

    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "does_not_exist.litertlm"
        with pytest.raises(Exception):
            with lm.Engine(str(missing), backend=lm.Backend.GPU(), max_num_tokens=8192):
                pass

        corrupt = Path(td) / "corrupt.litertlm"
        corrupt.write_bytes(b"NOT_A_VALID_LITERTLM_HEADER_0000000000000000")
        with pytest.raises(Exception):
            with lm.Engine(str(corrupt), backend=lm.Backend.GPU(), max_num_tokens=8192):
                pass

    # Builder rejects invalid moe_quant cleanly
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from build_unlimited_svg import build_standalone_unlimited_svg

    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="Unknown --moe-quant"):
            build_standalone_unlimited_svg(
                Path("artifacts/baidu-unlimited-svg"),
                Path(td) / "out.litertlm",
                moe_quant="invalid_quant",
            )
        with pytest.raises(ValueError, match="Unsupported --vision-act-dtype"):
            build_standalone_unlimited_svg(
                Path("artifacts/baidu-unlimited-svg"),
                Path(td) / "out.litertlm",
                vision_act_dtype="int8",
            )
        with pytest.raises(FileNotFoundError, match="Missing safetensors"):
            build_standalone_unlimited_svg(
                Path(td) / "empty_ckpt",
                Path(td) / "out.litertlm",
            )


@pytest.mark.skipif(
    not RELEASE_MODEL.exists(),
    reason="Requires immutable Milestone 4 INT4-b32 release candidate artifact.",
)
def test_repeated_inference_memory_stability_and_lifecycle_cleanup():
    """Verifies cold->warm init, 6 repeated conversations without memory growth,
    clean engine teardown/re-init, and predictable low max_output_tokens truncation.
    Runs in an isolated subprocess so Metal GPU memory accounting is exact.
    """
    worker = r"""
import json, tempfile, time
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm
from deepseek_ocr_litert.parity import get_macos_memory_snapshot
from deepseek_ocr_litert.svg_validation import validate_svg_generation

model_path = Path("artifacts/unlimited-svg-m4-8k-int4_b32.litertlm")
fixtures = [
    Path("tests/fixtures/play_icon.png"),
    Path("tests/fixtures/bar_chart.png"),
    Path("tests/fixtures/gradient_badge.png"),
]

def prep_image(src: Path, dst: Path) -> Path:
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

report = {"repeated_runs": [], "lifecycle_cycles": []}
with tempfile.TemporaryDirectory(prefix="rel_cache_") as cdir, tempfile.TemporaryDirectory(prefix="rel_img_") as idir:
    prepped = [prep_image(f, Path(idir) / f"{f.stem}.png") for f in fixtures]

    # Cycle 1 (cold init) + 6 consecutive conversations on one resident engine
    t0 = time.perf_counter()
    with lm.Engine(
        str(model_path),
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=8192,
        cache_dir=cdir,
        enable_benchmark=True,
    ) as engine:
        cold_init_s = time.perf_counter() - t0
        report["cold_init_s"] = round(cold_init_s, 3)

        for idx in range(6):
            p = prepped[idx % len(prepped)]
            msg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(p)), "<image_soft_token> SVG:"))
            with engine.create_conversation(max_output_tokens=2000) as chat:
                chunks = [str(c) for c in chat.send_message_stream(msg)]
                binfo = chat.get_benchmark_info()
            txt = "".join(chunks)
            out_tok = int(getattr(binfo, "last_decode_token_count", len(chunks)))
            vrep = validate_svg_generation(txt, output_tokens=out_tok, max_output_tokens=2000)
            mem = get_macos_memory_snapshot()
            report["repeated_runs"].append({
                "iter": idx,
                "fixture": fixtures[idx % len(fixtures)].name,
                "out_tokens": out_tok,
                "valid": vrep.valid,
                "phys_gb": mem["phys_footprint_gb"],
                "rss_gb": mem["peak_host_rss_gb"],
            })

        # Predictable low output-cap truncation check (max_output_tokens=32)
        msg_cap = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(prepped[0])), "<image_soft_token> SVG:"))
        with engine.create_conversation(max_output_tokens=32) as chat:
            cap_txt = "".join(str(c) for c in chat.send_message_stream(msg_cap))
            cap_binfo = chat.get_benchmark_info()
        cap_tok = int(getattr(cap_binfo, "last_decode_token_count", 32))
        cap_rep = validate_svg_generation(cap_txt, output_tokens=cap_tok, max_output_tokens=32)
        report["cap_test"] = {
            "out_tokens": cap_tok,
            "valid": cap_rep.valid,
            "hit_output_cap": cap_rep.hit_output_cap,
            "errors": list(cap_rep.errors),
        }

    # Cycles 2 & 3: Warm re-init after full engine teardown
    for cyc in range(2):
        t_w = time.perf_counter()
        with lm.Engine(
            str(model_path),
            backend=lm.Backend.GPU(),
            vision_backend=lm.Backend.GPU(),
            max_num_images=1,
            max_num_tokens=8192,
            cache_dir=cdir,
        ) as engine:
            warm_init_s = time.perf_counter() - t_w
            msg = lm.Message.user(lm.Contents.of(lm.Content.ImageFile(str(prepped[0])), "<image_soft_token> SVG:"))
            with engine.create_conversation(max_output_tokens=512) as chat:
                txt = "".join(str(c) for c in chat.send_message_stream(msg))
            vrep = validate_svg_generation(txt, output_tokens=242, max_output_tokens=512)
            mem = get_macos_memory_snapshot()
            report["lifecycle_cycles"].append({
                "cycle": cyc + 2,
                "warm_init_s": round(warm_init_s, 3),
                "valid": vrep.valid,
                "phys_gb": mem["phys_footprint_gb"],
            })

print("__RELIABILITY__" + json.dumps(report))
"""
    proc = subprocess.run([sys.executable, "-c", worker], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"Reliability worker failed:\n{proc.stdout}\n{proc.stderr}"
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("__RELIABILITY__"):
            payload = json.loads(line[len("__RELIABILITY__"):])
    assert payload is not None, proc.stdout

    # Save machine-readable evidence
    Path("artifacts/milestone6_reliability_report.json").write_text(json.dumps(payload, indent=2) + "\n")

    # 1. All 6 repeated inferences must produce valid XML SVGs
    runs = payload["repeated_runs"]
    assert len(runs) == 6
    assert all(r["valid"] for r in runs), f"Invalid SVG in repeated run: {runs}"

    # 2. Memory plateau check: no leak across repeated conversations (run 5 vs run 0 delta < 0.35 GB)
    phys_vals = [r["phys_gb"] for r in runs]
    assert max(phys_vals) - min(phys_vals) < 0.35, f"Potential memory growth across repeated runs: {phys_vals}"

    # 3. Output-cap exhaustion must be cleanly flagged
    assert payload["cap_test"]["hit_output_cap"] is True
    assert payload["cap_test"]["valid"] is False

    # 4. Warm re-init must succeed across teardown cycles and stay faster than cold init
    cycles = payload["lifecycle_cycles"]
    assert all(c["valid"] for c in cycles)
    assert all(c["warm_init_s"] < payload["cold_init_s"] for c in cycles), (
        f"Expected warm init < cold init ({payload['cold_init_s']}s): {cycles}"
    )
    assert max(c["phys_gb"] for c in cycles) < 4.5
