# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LiteRT-LM Jinja prompt templates and metadata-only container patching."""

from __future__ import annotations

import hashlib
import io
import os
import random
import stat
import struct
import subprocess
import sys
from pathlib import Path

import jinja2
import pytest
from litert_lm_builder import litertlm_builder, litertlm_core, litertlm_peek
from litert_lm_builder.runtime.proto import llm_metadata_pb2, sampler_params_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from patch_litertlm_jinja import patch_litertlm_jinja  # noqa: E402

from deepseek_ocr_litert.vision_export import (
    build_deepseek_ocr_jinja_template,
    write_deepseek_ocr_llm_metadata,
    write_unlimited_svg_llm_metadata,
)


def _render_strict(template_str: str, messages: list[dict]) -> str:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    return env.from_string(template_str).render(messages=messages)


def _build_synthetic_litertlm(
    tmp_path: Path,
    name: str = "sample.litertlm",
    *,
    standalone_build: str | None = None,
    template: str | None = None,
    tok_bytes: bytes | None = None,
) -> Path:
    legacy_meta = llm_metadata_pb2.LlmMetadata()
    legacy_meta.start_token.token_ids.ids.append(0)
    legacy_meta.stop_tokens.add().token_ids.ids.append(1)
    legacy_meta.sampler_params.type = sampler_params_pb2.SamplerParameters.GREEDY
    legacy_meta.max_num_tokens = 4096
    legacy_meta.llm_model_type.fast_vlm.image_tensor_height = 1024
    legacy_meta.llm_model_type.fast_vlm.image_tensor_width = 1024
    legacy_meta.jinja_prompt_template = template or (
        "{%- for message in messages -%}\n"
        "{%- if message['content'] is string -%}{{ message['content'] }}\n"
        "{%- else -%}\n"
        "{%- for item in message['content'] -%}\n"
        "{%- if item['type'] == 'text' -%}{{ item['text'] }}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- endif -%}\n"
        "{%- endfor -%}\n"
    )
    legacy_meta.min_runtime_version = "0.19.0"

    meta_pb = tmp_path / f"{name}.meta.pb"
    meta_pb.write_bytes(legacy_meta.SerializeToString())

    fake_tok = tmp_path / f"{name}.tokenizer.json"
    if tok_bytes is not None:
        fake_tok.write_bytes(tok_bytes)
    else:
        fake_tok.write_text('{"version": "1.0"}', encoding="utf-8")
    fake_blob = tmp_path / f"{name}.payload.bin"
    fake_blob.write_bytes(b"PAYLOAD_SENTINEL_" * 4096)

    out_file = tmp_path / name
    b = litertlm_builder.LitertLmFileBuilder()
    b.add_system_metadata(
        litertlm_builder.Metadata(
            key="uuid",
            value="11111111-2222-4333-8444-555555555555",
            dtype=litertlm_builder.DType.STRING,
        )
    )
    b.add_system_metadata(
        litertlm_builder.Metadata(
            key="creation_timestamp",
            value="2026-12-22T00:00:00+00:00",
            dtype=litertlm_builder.DType.STRING,
        )
    )
    if standalone_build is not None:
        b.add_system_metadata(
            litertlm_builder.Metadata(
                key="StandaloneBuild",
                value=standalone_build,
                dtype=litertlm_builder.DType.STRING,
            )
        )
    b.add_llm_metadata(str(meta_pb))
    b.add_hf_tokenizer(str(fake_tok))
    b.add_generic_binary_data(str(fake_blob))
    with out_file.open("wb") as f:
        b.build(f, weights_in_model_graph=True)
    return out_file


class TestJinjaPromptTemplate:
    def test_invalid_separator_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unsupported image_separator"):
            build_deepseek_ocr_jinja_template("\t")

    def test_template_uses_list_before_length_for_minja_compat(self) -> None:
        """litert-lm 0.19.0 and 0.20.x return an iterator from str.split(), requiring | list | length."""
        for sep in ("\n", " "):
            tmpl = build_deepseek_ocr_jinja_template(sep)
            assert ".split('<image_soft_token>') | list | length" in tmpl

    @pytest.mark.parametrize(
        "messages,expected",
        [
            # Plain string content passes through unchanged
            (
                [{"role": "user", "content": "<image_soft_token>\nFree OCR."}],
                "<image_soft_token>\nFree OCR.",
            ),
            # Legacy explicit <image_soft_token> in structured content: 100% identical to v0.2.0
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "<image_soft_token>\n<|grounding|>Convert the document to markdown."},
                        ],
                    }
                ],
                "<image_soft_token>\n<|grounding|>Convert the document to markdown.",
            ),
            # Gallery-style implicit image + text (no <image_soft_token> typed)
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "<|grounding|>Convert the document to markdown."},
                        ],
                    }
                ],
                "<image_soft_token>\n<|grounding|>Convert the document to markdown.",
            ),
            # Reversed item order [text, image] still emits <image_soft_token> FIRST
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Free OCR."},
                            {"type": "image"},
                        ],
                    }
                ],
                "<image_soft_token>\nFree OCR.",
            ),
            # Leading LF already in text does not double into \n\n
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "\nFree OCR."},
                        ],
                    }
                ],
                "<image_soft_token>\nFree OCR.",
            ),
            # Leading CRLF already in text does not gain an extra leading \n
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "\r\nFree OCR."},
                        ],
                    }
                ],
                "<image_soft_token>\r\nFree OCR.",
            ),
            # Image-only message emits placeholder without trailing newline
            (
                [{"role": "user", "content": [{"type": "image"}]}],
                "<image_soft_token>",
            ),
            # Text-only structured message emits text unchanged
            (
                [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
                "Hello",
            ),
            # Multiple images without explicit markers emit one placeholder per image
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "image"},
                            {"type": "text", "text": "Compare pages."},
                        ],
                    }
                ],
                "<image_soft_token>\n<image_soft_token>\nCompare pages.",
            ),
            # Multiple images with 1 explicit marker prepend only the 1 missing marker
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "image"},
                            {"type": "text", "text": "<image_soft_token>\nPage 2"},
                        ],
                    }
                ],
                "<image_soft_token>\n<image_soft_token>\nPage 2",
            ),
            # Multi-turn: explicit placeholder on turn 1 does NOT suppress implicit image on turn 2
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "<image_soft_token>\nTurn 1"},
                        ],
                    },
                    {"role": "assistant", "content": "Answer 1"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "Turn 2"},
                        ],
                    },
                ],
                "<image_soft_token>\nTurn 1Answer 1<image_soft_token>\nTurn 2",
            ),
            # Defensive handling: missing content, None content, missing text key, unknown item type
            (
                [
                    {"role": "system"},
                    {"role": "system", "content": None},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text"},
                            {"type": "audio"},
                            {"type": "image"},
                            {"type": "text", "text": "Free OCR."},
                        ],
                    },
                ],
                "<image_soft_token>\nFree OCR.",
            ),
        ],
    )
    def test_deepseek_ocr2_newline_separator_cases(self, messages: list[dict], expected: str) -> None:
        tmpl = build_deepseek_ocr_jinja_template("\n")
        assert _render_strict(tmpl, messages) == expected

    @pytest.mark.parametrize(
        "messages,expected",
        [
            # Legacy explicit <image_soft_token> SVG:
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "<image_soft_token> SVG:"},
                        ],
                    }
                ],
                "<image_soft_token> SVG:",
            ),
            # Gallery implicit image + "SVG:"
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "SVG:"},
                        ],
                    }
                ],
                "<image_soft_token> SVG:",
            ),
            # Leading space in text does not double into two spaces
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": " SVG:"},
                        ],
                    }
                ],
                "<image_soft_token> SVG:",
            ),
            # Reversed order [text, image] emits image first
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "SVG:"},
                            {"type": "image"},
                        ],
                    }
                ],
                "<image_soft_token> SVG:",
            ),
            # CRLF-prefixed text with space separator still gets the space separator
            (
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "\r\nSVG:"},
                        ],
                    }
                ],
                "<image_soft_token> \r\nSVG:",
            ),
        ],
    )
    def test_unlimited_svg_space_separator_cases(self, messages: list[dict], expected: str) -> None:
        tmpl = build_deepseek_ocr_jinja_template(" ")
        assert _render_strict(tmpl, messages) == expected

    def test_metadata_writers_select_per_family_separators(self, tmp_path: Path) -> None:
        pb_ocr = write_deepseek_ocr_llm_metadata(tmp_path / "ocr.pb", max_num_tokens=4096, image_size=1024)
        pb_svg = write_unlimited_svg_llm_metadata(tmp_path / "svg.pb", max_num_tokens=8192, image_size=2048)

        m_ocr = llm_metadata_pb2.LlmMetadata()
        m_ocr.ParseFromString(pb_ocr.read_bytes())
        assert m_ocr.jinja_prompt_template == build_deepseek_ocr_jinja_template("\n")
        assert m_ocr.max_num_tokens == 4096
        assert m_ocr.llm_model_type.fast_vlm.image_tensor_width == 1024
        assert m_ocr.sampler_params.type == sampler_params_pb2.SamplerParameters.GREEDY

        m_svg = llm_metadata_pb2.LlmMetadata()
        m_svg.ParseFromString(pb_svg.read_bytes())
        assert m_svg.jinja_prompt_template == build_deepseek_ocr_jinja_template(" ")
        assert m_svg.max_num_tokens == 8192
        assert m_svg.llm_model_type.fast_vlm.image_tensor_width == 2048

    def test_live_litert_lm_minja_matches_jinja2(self, tmp_path: Path) -> None:
        """Exercises C++ MiniJinja via litert_lm Conversation.render_message_to_string when artifact exists."""
        model = Path(__file__).resolve().parents[1] / "artifacts" / "deepseek-ocr-2-mobile-4k-int4_b32.litertlm"
        if not model.is_file():
            pytest.skip("Local mobile .litertlm artifact not present")

        import litert_lm as lm

        cases = [
            {"role": "user", "content": "<image_soft_token>\nFree OCR."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Free OCR."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<image_soft_token>\nFree OCR."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "\nFree OCR."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "\r\nFree OCR."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": " SVG:"}]},
            {"role": "user", "content": [{"type": "text", "text": "Free OCR."}, {"type": "image"}]},
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Compare"}]},
            {"role": "user", "content": [{"type": "text"}, {"type": "audio"}, {"type": "image"}, {"type": "text", "text": "OK"}]},
        ]
        cache_dir = tmp_path / "litert_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        with lm.Engine(str(model), backend=lm.Backend.CPU(), max_num_tokens=4096, cache_dir=str(cache_dir)) as eng:
            for sep in ("\n", " "):
                tmpl = build_deepseek_ocr_jinja_template(sep)
                with eng.create_conversation(chat_template=tmpl) as conv:
                    for msg in cases:
                        assert conv.render_message_to_string(msg) == _render_strict(tmpl, [msg])


class TestPatchLitertlmJinja:
    def test_preserves_size_tail_and_default_idempotency(self, tmp_path: Path) -> None:
        orig_file = _build_synthetic_litertlm(
            tmp_path,
            standalone_build="deepseek-ai/DeepSeek-OCR-2 standalone preset=mobile",
        )
        orig_bytes = orig_file.read_bytes()
        header_backup = tmp_path / "orig_header.bin"
        patched_file = tmp_path / "sample_patched.litertlm"

        res = patch_litertlm_jinja(
            orig_file,
            patched_file,
            image_separator="\n",
            family="deepseek-ocr-2",
            save_orig_header_path=header_backup,
            verify_tail=True,
        )

        patched_bytes = patched_file.read_bytes()
        assert len(patched_bytes) == len(orig_bytes)
        assert res["untouched_tail_offset"] == 32768
        assert patched_bytes[32768:] == orig_bytes[32768:]
        assert header_backup.read_bytes() == orig_bytes[:32768]
        assert res["new_uuid"] != res["old_uuid"]
        assert res["already_patched"] is False

        # Inspect patched header and verify section 0 sha256 + every non-Jinja field
        hdr = litertlm_peek.read_litertlm_header(str(patched_file), io.StringIO())
        sec0 = hdr.SectionMetadata().Objects(0)
        sec0_pb = patched_bytes[sec0.BeginOffset() : sec0.EndOffset()]
        sec0_kv = {
            litertlm_peek.kvp_to_dict(sec0.Items(j))["key"]: litertlm_peek.kvp_to_dict(sec0.Items(j))["value"]
            for j in range(sec0.ItemsLength())
        }
        assert sec0_kv["sha256"] == hashlib.sha256(sec0_pb).hexdigest()

        parsed = llm_metadata_pb2.LlmMetadata()
        parsed.ParseFromString(sec0_pb)
        assert parsed.jinja_prompt_template == build_deepseek_ocr_jinja_template("\n")
        assert parsed.max_num_tokens == 4096
        assert parsed.llm_model_type.fast_vlm.image_tensor_height == 1024
        assert parsed.min_runtime_version == "0.19.0"

        # Default re-patch in place (new_uuid=None) is truly idempotent: no UUID churn, no SHA change
        res2 = patch_litertlm_jinja(
            patched_file,
            patched_file,
            image_separator="\n",
            family="deepseek-ocr-2",
            verify_tail=True,
        )
        assert res2["already_patched"] is True
        assert res2["new_uuid"] == res["new_uuid"]
        assert res2["sha256"] == res["sha256"]

    def test_rejects_backup_path_aliasing_source_or_dest(self, tmp_path: Path) -> None:
        src = _build_synthetic_litertlm(tmp_path)
        orig_bytes = src.read_bytes()
        dst = tmp_path / "out.litertlm"

        with pytest.raises(ValueError, match="aliases source"):
            patch_litertlm_jinja(src, dst, image_separator="\n", save_orig_header_path=src)
        assert src.read_bytes() == orig_bytes

        # Hard link to source must also be rejected
        hardlink = tmp_path / "src_hardlink.litertlm"
        os.link(src, hardlink)
        with pytest.raises(ValueError, match="aliases source"):
            patch_litertlm_jinja(src, dst, image_separator="\n", save_orig_header_path=hardlink)
        assert src.read_bytes() == orig_bytes

        # Aliasing destination must also be rejected
        with pytest.raises(ValueError, match="aliases destination"):
            patch_litertlm_jinja(src, dst, image_separator="\n", save_orig_header_path=dst)

    def test_refuses_to_overwrite_existing_header_backup_by_default(self, tmp_path: Path) -> None:
        src = _build_synthetic_litertlm(tmp_path)
        backup = tmp_path / "orig.hdr32k"
        backup.write_bytes(b"KEEP_ME")
        dst = tmp_path / "out.litertlm"

        with pytest.raises(FileExistsError, match="Header backup already exists"):
            patch_litertlm_jinja(src, dst, image_separator="\n", save_orig_header_path=backup)
        assert backup.read_bytes() == b"KEEP_ME"

        # Explicit overwrite succeeds
        patch_litertlm_jinja(
            src,
            dst,
            image_separator="\n",
            save_orig_header_path=backup,
            overwrite_orig_header=True,
        )
        assert len(backup.read_bytes()) == 32768

    def test_validation_guards_uuid_family_symlink_and_alignment(self, tmp_path: Path) -> None:
        src = _build_synthetic_litertlm(
            tmp_path,
            standalone_build="baidu/Unlimited-SVG standalone preset=mobile",
        )
        dst = tmp_path / "out.litertlm"

        # Invalid UUID rejected
        with pytest.raises(ValueError, match="Invalid UUID syntax"):
            patch_litertlm_jinja(src, dst, image_separator=" ", new_uuid="not-a-uuid")

        # Family mismatch against StandaloneBuild rejected unless force_family=True
        with pytest.raises(ValueError, match="Family mismatch"):
            patch_litertlm_jinja(src, dst, image_separator="\n", family="deepseek-ocr-2")
        res_forced = patch_litertlm_jinja(
            src, dst, image_separator="\n", family="deepseek-ocr-2", force_family=True
        )
        assert res_forced["already_patched"] is False

        # Symlink destination rejected
        sym_dst = tmp_path / "symlink.litertlm"
        sym_dst.symlink_to(dst)
        with pytest.raises(ValueError, match="Refusing to replace symlink"):
            patch_litertlm_jinja(src, sym_dst, image_separator=" ")

        # Read-only source patched in-place preserves 0444 permissions
        ro_src = _build_synthetic_litertlm(tmp_path, name="readonly.litertlm")
        ro_src.chmod(0o444)
        patch_litertlm_jinja(ro_src, ro_src, image_separator=" ")
        assert stat.S_IMODE(ro_src.stat().st_mode) == 0o444

        # Misaligned section 0 beginOffset (16385) rejected
        bad_align = tmp_path / "misaligned.litertlm"
        raw = bytearray(src.read_bytes())
        # Corrupt the uint64 value 16384 in FlatBuffer header table to 16385
        needle = struct.pack("<Q", 16384)
        idx = raw.find(needle, litertlm_core.HEADER_BEGIN_BYTE_OFFSET, 16384)
        assert idx > 0
        raw[idx : idx + 8] = struct.pack("<Q", 16385)
        bad_align.write_bytes(raw)
        with pytest.raises(ValueError, match="misaligned"):
            patch_litertlm_jinja(bad_align, tmp_path / "bad_out.litertlm", image_separator=" ")

    def test_cli_uuid_namespace_tag_and_clean_error_exit(self, tmp_path: Path) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "patch_litertlm_jinja.py"
        src = _build_synthetic_litertlm(
            tmp_path,
            standalone_build="baidu/Unlimited-SVG standalone preset=mobile",
        )
        out1 = tmp_path / "cli_out1.litertlm"
        out2 = tmp_path / "cli_out2.litertlm"

        p1 = subprocess.run(
            [
                sys.executable,
                str(script),
                "--src",
                str(src),
                "--dst",
                str(out1),
                "--family",
                "unlimited-svg",
                "--uuid-namespace-tag",
                "unlimited-svg:v0.1.1",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        p2 = subprocess.run(
            [
                sys.executable,
                str(script),
                "--src",
                str(src),
                "--dst",
                str(out2),
                "--family",
                "unlimited-svg",
                "--uuid-namespace-tag",
                "unlimited-svg:v0.1.1",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert p1.stdout and p2.stdout
        assert out1.read_bytes() == out2.read_bytes()

        # Missing file returns exit code 2 with concise stderr (no Python traceback)
        p_err = subprocess.run(
            [
                sys.executable,
                str(script),
                "--src",
                str(tmp_path / "nonexistent.litertlm"),
                "--dst",
                str(tmp_path / "x.litertlm"),
                "--family",
                "unlimited-svg",
            ],
            capture_output=True,
            text=True,
        )
        assert p_err.returncode == 2
        assert "Traceback" not in p_err.stderr
        assert "error:" in p_err.stderr

        # Corrupt LlmMetadataProto returns exit code 2 with no traceback
        corrupt_pb = tmp_path / "corrupt_pb.litertlm"
        raw_pb = bytearray(src.read_bytes())
        raw_pb[16384:16400] = b"\xff" * 16
        corrupt_pb.write_bytes(raw_pb)
        p_corrupt = subprocess.run(
            [
                sys.executable,
                str(script),
                "--src",
                str(corrupt_pb),
                "--dst",
                str(tmp_path / "corrupt_out.litertlm"),
                "--family",
                "unlimited-svg",
            ],
            capture_output=True,
            text=True,
        )
        assert p_corrupt.returncode == 2
        assert "Traceback" not in p_corrupt.stderr
        assert "error:" in p_corrupt.stderr

    def test_rejects_malformed_section_offsets_truncated_payload_and_case_alias(self, tmp_path: Path) -> None:
        src = _build_synthetic_litertlm(tmp_path, name="base.litertlm")
        orig_bytes = src.read_bytes()

        # 1. Misaligned next section beginOffset (32768 -> 32769) must fail before writing
        unaligned_next = tmp_path / "unaligned_next.litertlm"
        raw = bytearray(orig_bytes)
        idx32k = raw.find(struct.pack("<Q", 32768), litertlm_core.HEADER_BEGIN_BYTE_OFFSET, 16384)
        assert idx32k > 0
        raw[idx32k : idx32k + 8] = struct.pack("<Q", 32769)
        unaligned_next.write_bytes(raw)
        with pytest.raises(ValueError, match="misaligned|Invalid section"):
            patch_litertlm_jinja(unaligned_next, tmp_path / "out_unaligned.litertlm", image_separator=" ")

        # 2. Out-of-order / overlapping section 1 beginOffset (32768 -> 65536 > sec1 end) must fail before writing
        out_of_order = tmp_path / "out_of_order.litertlm"
        raw2 = bytearray(orig_bytes)
        raw2[idx32k : idx32k + 8] = struct.pack("<Q", 65536)
        out_of_order.write_bytes(raw2)
        with pytest.raises(ValueError, match="Invalid section|Overlapping|out-of-order"):
            patch_litertlm_jinja(out_of_order, tmp_path / "out_ooo.litertlm", image_separator=" ")

        # 3. Truncated payload file (section end > file size) must be rejected
        trunc = tmp_path / "truncated.litertlm"
        trunc.write_bytes(orig_bytes[:-1024])
        with pytest.raises(ValueError, match="Invalid section"):
            patch_litertlm_jinja(trunc, tmp_path / "out_trunc.litertlm", image_separator=" ")

        # 4. In-place patch preserves exact 0600 mode and canonicalizes non-canonical UUID input
        priv = _build_synthetic_litertlm(tmp_path, name="priv.litertlm")
        priv.chmod(0o600)
        res_priv = patch_litertlm_jinja(
            priv,
            priv,
            image_separator=" ",
            new_uuid="{B2A82C12-FFA2-52D5-9005-7BE0E20FCAC8}",
        )
        assert stat.S_IMODE(priv.stat().st_mode) == 0o600
        assert res_priv["new_uuid"] == "b2a82c12-ffa2-52d5-9005-7be0e20fcac8"

        # 5. Case-insensitive nonexistent backup alias on macOS/Windows must be rejected
        if sys.platform in ("darwin", "win32"):
            with pytest.raises(ValueError, match="aliases destination"):
                patch_litertlm_jinja(
                    src,
                    tmp_path / "NewModel.litertlm",
                    image_separator=" ",
                    save_orig_header_path=tmp_path / "newmodel.litertlm",
                )

    def test_rejects_shifted_aligned_slot_nonzero_padding_later_misalignment_and_section_count_truncation(
        self, tmp_path: Path
    ) -> None:
        # Build a fixture with an incompressible tokenizer (> 16 KiB after zlib) spanning [32768, 65536)
        big = _build_synthetic_litertlm(
            tmp_path,
            name="big_tok.litertlm",
            tok_bytes=random.Random(123).randbytes(24000),
        )
        big_bytes = big.read_bytes()
        hdr_root = litertlm_peek.read_litertlm_header(str(big), io.StringIO())
        assert hdr_root.SectionMetadata().Objects(1).BeginOffset() == 32768
        assert hdr_root.SectionMetadata().Objects(1).EndOffset() > 49152
        assert hdr_root.SectionMetadata().Objects(2).BeginOffset() == 65536

        # 1. Aligned shift of tokenizer beginOffset (32768 -> 49152) must NOT zero [32768, 49152)
        shifted = tmp_path / "shifted_aligned.litertlm"
        raw_shift = bytearray(big_bytes)
        idx32k = raw_shift.find(struct.pack("<Q", 32768), litertlm_core.HEADER_BEGIN_BYTE_OFFSET, 16384)
        assert idx32k > 0
        raw_shift[idx32k : idx32k + 8] = struct.pack("<Q", 49152)
        shifted.write_bytes(raw_shift)
        with pytest.raises(ValueError, match="block-rounded metadata end"):
            patch_litertlm_jinja(shifted, shifted, image_separator=" ")
        assert shifted.read_bytes() == bytes(raw_shift)

        # 2. Non-zero byte in LlmMetadata padding [sec_llm_end, 32768) must be rejected
        dirty_pad = tmp_path / "dirty_pad.litertlm"
        raw_pad = bytearray(big_bytes)
        raw_pad[32760] = 0xAB
        dirty_pad.write_bytes(raw_pad)
        with pytest.raises(ValueError, match="Non-zero bytes detected"):
            patch_litertlm_jinja(dirty_pad, tmp_path / "out_pad.litertlm", image_separator=" ")

        # 3. Misaligned later section (section 2 beginOffset 65536 -> 65537) must be rejected
        later_mis = tmp_path / "later_misaligned.litertlm"
        raw_later = bytearray(big_bytes)
        idx64k = raw_later.find(struct.pack("<Q", 65536), litertlm_core.HEADER_BEGIN_BYTE_OFFSET, 16384)
        assert idx64k > 0
        raw_later[idx64k : idx64k + 8] = struct.pack("<Q", 65537)
        later_mis.write_bytes(raw_later)
        with pytest.raises(ValueError, match="misaligned section 2"):
            patch_litertlm_jinja(later_mis, tmp_path / "out_later.litertlm", image_separator=" ")

        # 4. Section vector length corrupted 3 -> 1 (dropping trailing sections) must be rejected
        sec_trunc = tmp_path / "sec_count_1.litertlm"
        raw_cnt = bytearray(big_bytes)
        # Find the FlatBuffer vector length uint32 == 3 in header metadata
        hdr_root = litertlm_peek.read_litertlm_header(str(big), io.StringIO())
        assert hdr_root.SectionMetadata().ObjectsLength() == 3
        vec_pos = litertlm_core.HEADER_BEGIN_BYTE_OFFSET + hdr_root.SectionMetadata()._tab.Vector(
            hdr_root.SectionMetadata()._tab.Offset(4)
        ) - 4
        assert struct.unpack_from("<I", raw_cnt, vec_pos)[0] == 3
        struct.pack_into("<I", raw_cnt, vec_pos, 1)
        sec_trunc.write_bytes(raw_cnt)
        with pytest.raises(ValueError, match="block-rounded metadata end"):
            patch_litertlm_jinja(sec_trunc, sec_trunc, image_separator=" ")
        assert sec_trunc.read_bytes() == bytes(raw_cnt)

        # 5. Copying a 0600 source to a new --out path preserves 0600 (does not widen to 0644)
        priv_src = _build_synthetic_litertlm(tmp_path, name="priv_copy_src.litertlm")
        priv_src.chmod(0o600)
        priv_dst = tmp_path / "priv_copy_dst.litertlm"
        patch_litertlm_jinja(priv_src, priv_dst, image_separator=" ")
        assert stat.S_IMODE(priv_dst.stat().st_mode) == 0o600
