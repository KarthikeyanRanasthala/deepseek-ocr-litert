"""SVG output validation and degenerate-generation regression detectors (Task 2)."""

from __future__ import annotations

import dataclasses
import re
import xml.etree.ElementTree as ET


@dataclasses.dataclass(frozen=True)
class SvgValidationReport:
    valid: bool
    has_svg_root: bool
    xml_valid: bool
    has_drawable_elements: bool
    is_repetitive: bool
    hit_output_cap: bool
    svg_chars: int
    element_count: int
    max_ngram_repeat_ratio: float
    errors: tuple[str, ...]


_DRAWABLE_TAGS = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "use", "image"}
)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _has_drawable_outside_defs(el: ET.Element) -> bool:
    """Returns True if `el` or any descendant outside `<defs>` is a drawable SVG tag."""
    tag = _strip_ns(el.tag)
    if tag == "defs":
        return False
    if tag in _DRAWABLE_TAGS:
        return True
    return any(_has_drawable_outside_defs(child) for child in el)


def detect_repetition(
    text: str,
    window_tokens: int = 80,
    ngram_size: int = 4,
    threshold: float = 0.80,
) -> tuple[bool, float]:
    """Detects degenerate periodic repetition loops (periods P = 1..100 tokens).

    Uses unique n-gram coverage (`repeat_ratio = 1 - unique_ngrams / total_ngrams`) over
    multi-scale sliding windows (including the exact tail window where degeneration locks in).
    Catches 1-token (`"1 1 ..."`), 2-token (`"1 0 1 0 ..."`), 3-token (`"L 1 2 L 1 2 ..."`),
    and long multi-element loops (up to period ~100 tokens over a 520-token window) while
    preserving 0 false positives on legitimate complex SVGs whose coordinates vary across shapes.

    Returns (is_repetitive, max_repeat_ratio).
    """
    tokens = re.findall(r"[A-Za-z0-9_#.<>/-]+", text)
    if len(tokens) < max(window_tokens, ngram_size * 4):
        return False, 0.0

    # Multi-scale windows catch short token cycles (P=1..12 over w=80), element cycles
    # (P=12..48 over w=160..240), and long multi-element cycles (P=48..100 over w=520).
    raw_specs = [
        (window_tokens, ngram_size),
        (max(window_tokens, 160), max(ngram_size, 4)),
        (max(window_tokens, 240), max(ngram_size, 5)),
        (max(window_tokens, 520), max(ngram_size, 5)),
    ]
    window_specs: list[tuple[int, int]] = []
    for spec in raw_specs:
        if spec not in window_specs and len(tokens) >= max(spec[0], spec[1] * 4):
            window_specs.append(spec)

    max_ratio = 0.0
    n_tok = len(tokens)
    for w, n in window_specs:
        stride = max(1, w // 2)
        starts = list(range(0, n_tok - w + 1, stride))
        tail_start = n_tok - w
        if not starts or starts[-1] != tail_start:
            starts.append(tail_start)
        for s in starts:
            seg = tokens[s : s + w]
            total_ngrams = w - n + 1
            unique_ngrams = len({tuple(seg[i : i + n]) for i in range(total_ngrams)})
            repeat_ratio = 1.0 - (unique_ngrams / total_ngrams)
            if repeat_ratio > max_ratio:
                max_ratio = repeat_ratio

    return max_ratio >= threshold, round(max_ratio, 4)


def validate_svg_generation(
    raw_text: str,
    *,
    output_tokens: int | None = None,
    max_output_tokens: int | None = None,
    min_svg_chars: int = 64,
) -> SvgValidationReport:
    """Validates generated SVG text against XML, completeness, cap-exhaustion, and repetition checks."""
    errors: list[str] = []
    is_rep, rep_ratio = detect_repetition(raw_text)
    if is_rep:
        errors.append(f"Degenerate repetitive output detected (repeat ratio={rep_ratio:.3f}).")

    hit_cap = False
    if output_tokens is not None and max_output_tokens is not None and output_tokens >= max_output_tokens:
        hit_cap = True
        errors.append(f"Output hit max_output_tokens cap ({output_tokens}/{max_output_tokens}).")

    # Match from first `<svg\b` to last `</svg>` so valid nested `<svg>` elements are preserved intact.
    match = re.search(r"<svg\b.*</svg\s*>", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        if re.search(r"<svg\b", raw_text, flags=re.IGNORECASE):
            errors.append("Premature termination: found '<svg' without closing '</svg>'.")
        else:
            errors.append("Missing '<svg>...</svg>' root element.")
        return SvgValidationReport(
            valid=False,
            has_svg_root=False,
            xml_valid=False,
            has_drawable_elements=False,
            is_repetitive=is_rep,
            hit_output_cap=hit_cap,
            svg_chars=0,
            element_count=0,
            max_ngram_repeat_ratio=rep_ratio,
            errors=tuple(errors),
        )

    svg = match.group()
    if len(svg) < min_svg_chars:
        errors.append(f"Premature/trivial SVG output ({len(svg)} < {min_svg_chars} chars).")

    xml_valid = False
    has_drawable = False
    elem_count = 0
    if re.search(r"<!\s*(DOCTYPE|ENTITY)\b", raw_text, flags=re.IGNORECASE):
        errors.append("Disallowed XML declaration (<!DOCTYPE / <!ENTITY>) rejected.")
    else:
        try:
            root = ET.fromstring(svg)
            if _strip_ns(root.tag) != "svg":
                errors.append(f"XML root tag is '{root.tag}', expected 'svg'.")
            else:
                xml_valid = True
            elem_count = sum(1 for _ in root.iter())
            has_drawable = _has_drawable_outside_defs(root)
            if not has_drawable:
                errors.append("SVG contains no drawable elements outside <defs> (path/rect/circle/etc.).")
        except ET.ParseError as exc:
            errors.append(f"Invalid XML: {exc}")

    return SvgValidationReport(
        valid=(len(errors) == 0),
        has_svg_root=True,
        xml_valid=xml_valid,
        has_drawable_elements=has_drawable,
        is_repetitive=is_rep,
        hit_output_cap=hit_cap,
        svg_chars=len(svg),
        element_count=elem_count,
        max_ngram_repeat_ratio=rep_ratio,
        errors=tuple(errors),
    )
