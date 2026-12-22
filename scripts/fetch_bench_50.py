#!/usr/bin/env python3
"""Downloads and SHA-256 verifies the 50-image stratified subset of `ernie-research/Unlimited-SVG-Bench`.

Reads the committed machine-independent manifest at `benchmarks/unlimited_svg_bench_50_manifest.json`,
fetches each pinned image from Hugging Face (`ernie-research/Unlimited-SVG-Bench` at revision
`7e733a76600e90c486d8f28321a4b925bcfa9369`) into `artifacts/unlimited_svg_bench_50/`, verifies all
50 SHA-256 digests, and optionally writes a compatible `manifest.json` inside the target directory
for `scripts/benchmark_50img_bench.py` and `scripts/benchmark_50img_longctx.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("benchmarks/unlimited_svg_bench_50_manifest.json")
DEFAULT_OUT_DIR = Path("artifacts/unlimited_svg_bench_50")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _materialize_local_manifest(manifest: dict[str, Any], out_dir: Path) -> None:
    """Writes `artifacts/unlimited_svg_bench_50/manifest.json` in the schema expected by 50-img scripts."""
    local_manifest_path = out_dir / "manifest.json"
    if local_manifest_path.exists():
        return
    stratified = []
    for item in manifest["items"]:
        entry: dict[str, Any] = {
            "id": item["id"],
            "order": item["order"],
            "category": item["category"],
            "image": item["filename"],
            "sha256": item["sha256"],
        }
        for src_k, dst_k in (
            ("source", "source"),
            ("sub", "sub"),
            ("width", "W"),
            ("height", "H"),
            ("questions", "questions"),
            ("scored_questions", "scored_questions"),
        ):
            if src_k in item:
                entry[dst_k] = item[src_k]
        stratified.append(entry)
    payload = {
        "dataset": manifest["dataset"],
        "revision": manifest["revision"],
        "license": manifest.get("license_note", "MIT (Copyright (c) 2026 Baidu)"),
        "stratified_50": stratified,
    }
    local_manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def fetch_and_verify(
    manifest_path: Path,
    out_dir: Path,
    *,
    force: bool = False,
    verify_only: bool = False,
    write_local_manifest: bool = True,
) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = manifest["dataset"]
    revision = manifest["revision"]
    items = manifest["items"]

    if not verify_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    hf_download = None
    verified = 0
    downloaded = 0
    failures: list[str] = []

    for idx, item in enumerate(items, 1):
        rel = Path(item["filename"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Refusing unsafe relative filename in manifest: {item['filename']!r}")
        expected_sha = item["sha256"]
        dest = out_dir / rel

        if dest.exists() and not force:
            actual = sha256_file(dest)
            if actual == expected_sha:
                verified += 1
                continue
            if verify_only:
                failures.append(f"{item['id']} ({rel}): SHA-256 mismatch {actual} != {expected_sha}")
                continue

        if verify_only:
            failures.append(f"{item['id']} ({rel}): missing at {dest}")
            continue

        if hf_download is None:
            try:
                from huggingface_hub import hf_hub_download as hf_download
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface-hub is required to download benchmark images. Run inside `uv run python ...`."
                ) from exc

        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_download(
                repo_id=dataset,
                repo_type="dataset",
                revision=revision,
                filename=item["filename"],
            )
        )
        tmp = dest.with_suffix(dest.suffix + ".part")
        shutil.copyfile(cached, tmp)
        actual = sha256_file(tmp)
        if actual != expected_sha:
            tmp.unlink(missing_ok=True)
            failures.append(f"{item['id']} ({rel}): downloaded SHA-256 mismatch {actual} != {expected_sha}")
            continue
        tmp.replace(dest)
        downloaded += 1
        verified += 1
        print(f"[{idx:02d}/{len(items)}] Downloaded & verified {item['filename']} ({item['category']})", flush=True)

    if failures:
        print(f"ERROR: {len(failures)} / {len(items)} benchmark image(s) failed verification:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    if write_local_manifest and not verify_only:
        _materialize_local_manifest(manifest, out_dir)

    print(
        f"Verified {verified}/{len(items)} images from {dataset}@{revision[:8]} "
        f"(downloaded={downloaded}, cached={verified - downloaded}) in {out_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to committed 50-image manifest JSON.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for downloaded images.")
    parser.add_argument("--force", action="store_true", help="Re-download all 50 images even if already present and valid.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files against manifest SHA-256 without downloading.")
    parser.add_argument(
        "--no-write-local-manifest",
        action="store_true",
        help="Do not create a local manifest.json inside --out-dir.",
    )
    args = parser.parse_args(argv)
    return fetch_and_verify(
        args.manifest,
        args.out_dir,
        force=args.force,
        verify_only=args.verify_only,
        write_local_manifest=not args.no_write_local_manifest,
    )


if __name__ == "__main__":
    raise SystemExit(main())
