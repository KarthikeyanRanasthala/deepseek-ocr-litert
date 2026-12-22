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


def detect_repetition(text: str, window_tokens: int = 80, ngram_size: int = 3) -> tuple[bool, float]:
    """Detects degenerate token repetition loops (e.g., FP16 '"1 1 1..."' or '"80 80..."').

    Returns (is_repetitive, max_repeat_ratio).
    """
    tokens = re.findall(r"[A-Za-z0-9_#.<>/-]+", text)
    if len(tokens) < max(window_tokens, ngram_size * 4):
        return False, 0.0

    # Check tail window (where degeneration typically locks in) as well as full sequence.
    segments = [tokens[-window_tokens:], tokens]
    max_ratio = 0.0
    for seg in segments:
        if len(seg) < ngram_size * 3:
            continue
        # 1-gram dominance (e.g. "1 1 1 1 ..." or "80 80 80 ...")
        counts_1: dict[str, int] = {}
        for tok in seg:
            counts_1[tok] = counts_1.get(tok, 0) + 1
        top1_ratio = max(counts_1.values()) / len(seg)
        max_ratio = max(max_ratio, top1_ratio)

        # N-gram dominance (catches 2-token or 3-token cycles like "1 0 1 0 ..." or "L 0 0 L 0 0 ...")
        ngrams = [tuple(seg[i : i + ngram_size]) for i in range(len(seg) - ngram_size + 1)]
        counts_n: dict[tuple[str, ...], int] = {}
        for ng in ngrams:
            counts_n[ng] = counts_n.get(ng, 0) + 1
        topn_ratio = max(counts_n.values()) / len(ngrams)
        max_ratio = max(max_ratio, topn_ratio)

    # Normal SVGs have low single-token/3-gram dominance; degenerate loops exceed 0.60+.
    return max_ratio >= 0.55, round(max_ratio, 4)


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
        errors.append(f"Degenerate repetitive output detected (dominance ratio={rep_ratio:.3f}).")

    hit_cap = False
    if output_tokens is not None and max_output_tokens is not None and output_tokens >= max_output_tokens:
        hit_cap = True
        errors.append(f"Output hit max_output_tokens cap ({output_tokens}/{max_output_tokens}).")

    match = re.search(r"<svg\b.*?</svg>", raw_text, flags=re.DOTALL)
    if not match:
        if "<svg" in raw_text:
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
    try:
        root = ET.fromstring(svg)
        if _strip_ns(root.tag) != "svg":
            errors.append(f"XML root tag is '{root.tag}', expected 'svg'.")
        else:
            xml_valid = True
        all_elems = list(root.iter())
        elem_count = len(all_elems)
        has_drawable = any(_strip_ns(el.tag) in _DRAWABLE_TAGS for el in all_elems)
        if not has_drawable:
            errors.append("SVG contains no drawable elements (path/rect/circle/etc.).")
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
