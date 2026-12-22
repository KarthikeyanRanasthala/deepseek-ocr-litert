"""Task 2 regression tests for SVG output validity, repetition loops, premature stop, and cap exhaustion."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepseek_ocr_litert.svg_validation import detect_repetition, validate_svg_generation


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


def test_detects_periodic_multi_token_and_element_loops():
    # Period-2 cycle ("1 0 " * 200)
    loop_p2 = "1 0 " * 200
    is_rep2, ratio2 = detect_repetition(loop_p2)
    assert is_rep2 and ratio2 >= 0.90
    rep_p2 = validate_svg_generation(f'<svg xmlns="http://www.w3.org/2000/svg"><path d="M {loop_p2}"/></svg>')
    assert not rep_p2.valid and rep_p2.is_repetitive

    # Period-3 cycle ("L 1 2 " * 200)
    loop_p3 = "L 1 2 " * 200
    is_rep3, ratio3 = detect_repetition(loop_p3)
    assert is_rep3 and ratio3 >= 0.90
    rep_p3 = validate_svg_generation(f'<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 {loop_p3}"/></svg>')
    assert not rep_p3.valid and rep_p3.is_repetitive

    # Repeated <rect .../> element loop
    rect_loop = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        + '<rect x="10" y="20" width="30" height="40" fill="#ffffff"/>' * 25
        + "</svg>"
    )
    rep_rect = validate_svg_generation(rect_loop)
    assert not rep_rect.valid and rep_rect.is_repetitive

    # Repeated <path .../> element loop (period ~20 tokens)
    path_loop = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        + '<path d="M 10 20 L 30 40 C 50 60 70 80 90 100 Z" fill="#ff0000" stroke="#000000"/>' * 20
        + "</svg>"
    )
    rep_path = validate_svg_generation(path_loop)
    assert not rep_path.valid and rep_path.is_repetitive

    # Longer multi-element cycles (period 60 and period 100 tokens)
    cycle_60 = " ".join(f"t{i}" for i in range(60))
    is_rep60, ratio60 = detect_repetition(" ".join([cycle_60] * 12))
    assert is_rep60 and ratio60 >= 0.80

    cycle_100 = " ".join(f"u{i}" for i in range(100))
    is_rep100, ratio100 = detect_repetition(" ".join([cycle_100] * 8))
    assert is_rep100 and ratio100 >= 0.80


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


def test_nested_svg_doctype_rejection_and_defs_only_handling():
    # Valid nested <svg> must extract from first <svg> to last </svg> and pass cleanly
    nested_svg = (
        'Here is the SVG:\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<svg x="10" y="10" width="80" height="80" viewBox="0 0 80 80">'
        '<rect x="0" y="0" width="80" height="80" fill="#2563eb"/>'
        "</svg>"
        '<circle cx="150" cy="150" r="30" fill="#ef4444"/>'
        "</svg>\nDone."
    )
    rep_nested = validate_svg_generation(nested_svg)
    assert rep_nested.valid, f"Valid nested <svg> rejected: {rep_nested.errors}"
    assert rep_nested.xml_valid
    assert rep_nested.has_drawable_elements

    # <!DOCTYPE and <!ENTITY must be rejected BEFORE ET.fromstring
    doctype_svg = (
        '<!DOCTYPE svg [<!ENTITY lol "lololololol">]>'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<rect x="0" y="0" width="100" height="100" fill="#000000"/>'
        "</svg>"
    )
    rep_doctype = validate_svg_generation(doctype_svg)
    assert not rep_doctype.valid
    assert not rep_doctype.xml_valid
    assert any("DOCTYPE" in e or "ENTITY" in e for e in rep_doctype.errors)

    entity_inside_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<!ENTITY xxe SYSTEM "file:///etc/passwd">'
        '<rect width="100" height="100"/>'
        "</svg>"
    )
    rep_entity = validate_svg_generation(entity_inside_svg)
    assert not rep_entity.valid
    assert not rep_entity.xml_valid

    # Drawable tags ONLY inside <defs> must NOT satisfy has_drawable_elements
    defs_only = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        "<defs>"
        '<g id="tmpl"><path d="M 0 0 L 100 100"/><rect x="10" y="10" width="50" height="50"/></g>'
        "</defs>"
        "</svg>"
    )
    rep_defs_only = validate_svg_generation(defs_only)
    assert not rep_defs_only.valid
    assert rep_defs_only.xml_valid
    assert not rep_defs_only.has_drawable_elements

    # <defs> + <use> outside <defs> IS drawable and valid
    defs_with_use = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<defs><path id="p1" d="M 0 0 L 100 100"/></defs>'
        '<use href="#p1" x="10" y="10"/>'
        "</svg>"
    )
    rep_use = validate_svg_generation(defs_with_use)
    assert rep_use.valid
    assert rep_use.has_drawable_elements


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


def test_zero_false_positives_on_saved_benchmark_svgs():
    svg_dirs = [Path("artifacts/milestone6_50img_svgs"), Path("artifacts/milestone7_50img_svgs")]
    svg_files = sorted(p for d in svg_dirs if d.is_dir() for p in d.rglob("*.svg"))
    if not svg_files:
        pytest.skip("Saved Milestone 6/7 benchmark SVGs not present locally")
    false_positives = []
    for p in svg_files:
        is_rep, ratio = detect_repetition(p.read_text(encoding="utf-8", errors="replace"))
        if is_rep:
            false_positives.append((str(p), ratio))
    assert false_positives == [], f"False positive repetition flags on real benchmark SVGs: {false_positives}"
