"""Task 2 regression tests for SVG output validity, repetition loops, premature stop, and cap exhaustion."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepseek_ocr_litert.svg_validation import validate_svg_generation


def test_detects_fp16_repetitive_token_loops():
    fp16_loop_1 = " ".join(["1"] * 300)
    rep1 = validate_svg_generation(fp16_loop_1, output_tokens=7000, max_output_tokens=7000)
    assert not rep1.valid
    assert rep1.is_repetitive
    assert rep1.hit_output_cap
    assert not rep1.has_svg_root

    fp16_loop_80 = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 ' + " ".join(["80"] * 200) + '"/></svg>'
    rep2 = validate_svg_generation(fp16_loop_80)
    assert not rep2.valid
    assert rep2.is_repetitive


def test_detects_invalid_xml_and_premature_termination():
    truncated = '<svg xmlns="http://www.w3.org/2000/svg" width="1024"><g id="bg"><path d="M0 0H10"/>'
    rep_trunc = validate_svg_generation(truncated, output_tokens=7000, max_output_tokens=7000)
    assert not rep_trunc.valid
    assert rep_trunc.hit_output_cap
    assert not rep_trunc.has_svg_root
    assert any("Premature termination" in e for e in rep_trunc.errors)

    bad_xml = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"><unclosed></svg>'
    rep_xml = validate_svg_generation(bad_xml)
    assert not rep_xml.valid
    assert not rep_xml.xml_valid

    empty_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024"></svg>'
    rep_empty = validate_svg_generation(empty_svg)
    assert not rep_empty.valid
    assert not rep_empty.has_drawable_elements


@pytest.mark.parametrize(
    "svg_path",
    [
        Path("artifacts/m1_play_gpu_warm.svg"),
        Path("artifacts/m1_bar_gpu_warm.svg"),
        Path("artifacts/m1_logo_gpu_warm.svg"),
        Path("artifacts/play_icon_cpu10_clean.svg"),
    ],
)
def test_milestone1_captured_svgs_pass_validation(svg_path: Path):
    if not svg_path.exists():
        pytest.skip(f"Fixture output {svg_path} not present locally")
    rep = validate_svg_generation(svg_path.read_text(encoding="utf-8"), output_tokens=1800, max_output_tokens=7000)
    assert rep.valid, f"Unexpected validation errors for {svg_path}: {rep.errors}"
    assert rep.xml_valid
    assert rep.has_drawable_elements
    assert not rep.is_repetitive
    assert not rep.hit_output_cap
