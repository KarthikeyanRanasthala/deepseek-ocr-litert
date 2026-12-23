# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LiteRT-LM Jinja prompt templates and metadata-only container patching."""

from __future__ import annotations

import hashlib
import io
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


class TestJinjaPromptTemplate:
    def test_invalid_separator_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unsupported image_separator"):
            build_deepseek_ocr_jinja_template("\t")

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
            # Leading newline already in text does not double into \n\n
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


def test_patch_litertlm_jinja_preserves_size_and_payload_tail(tmp_path: Path) -> None:
    """Builds a minimal synthetic .litertlm with legacy Jinja, patches it, and asserts exact invariants."""
    legacy_meta = llm_metadata_pb2.LlmMetadata()
    legacy_meta.start_token.token_ids.ids.append(0)
    legacy_meta.stop_tokens.add().token_ids.ids.append(1)
    legacy_meta.sampler_params.type = sampler_params_pb2.SamplerParameters.GREEDY
    legacy_meta.max_num_tokens = 4096
    legacy_meta.llm_model_type.fast_vlm.image_tensor_height = 1024
    legacy_meta.llm_model_type.fast_vlm.image_tensor_width = 1024
    legacy_meta.jinja_prompt_template = (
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

    meta_pb = tmp_path / "legacy_meta.pb"
    meta_pb.write_bytes(legacy_meta.SerializeToString())

    fake_tok = tmp_path / "tokenizer.json"
    fake_tok.write_text('{"version": "1.0"}', encoding="utf-8")
    fake_blob = tmp_path / "payload.bin"
    fake_blob.write_bytes(b"PAYLOAD_SENTINEL_" * 4096)

    orig_file = tmp_path / "sample.litertlm"
    b = litertlm_builder.LitertLmFileBuilder()
    b.add_system_metadata(
        litertlm_builder.Metadata(key="uuid", value="11111111-2222-4333-8444-555555555555", dtype=litertlm_builder.DType.STRING)
    )
    b.add_system_metadata(
        litertlm_builder.Metadata(key="creation_timestamp", value="2026-12-22T00:00:00+00:00", dtype=litertlm_builder.DType.STRING)
    )
    b.add_llm_metadata(str(meta_pb))
    b.add_hf_tokenizer(str(fake_tok))
    b.add_generic_binary_data(str(fake_blob))
    with orig_file.open("wb") as f:
        b.build(f, weights_in_model_graph=True)

    orig_bytes = orig_file.read_bytes()
    header_backup = tmp_path / "orig_header.bin"
    patched_file = tmp_path / "sample_patched.litertlm"

    res = patch_litertlm_jinja(
        orig_file,
        patched_file,
        image_separator="\n",
        save_orig_header_path=header_backup,
        verify_tail=True,
    )

    patched_bytes = patched_file.read_bytes()
    assert len(patched_bytes) == len(orig_bytes)
    assert res["untouched_tail_offset"] == 32768
    assert patched_bytes[32768:] == orig_bytes[32768:]
    assert header_backup.read_bytes() == orig_bytes[:32768]
    assert res["new_uuid"] != res["old_uuid"]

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

    # Re-patching in place with explicit uuid is idempotent
    res2 = patch_litertlm_jinja(
        patched_file,
        patched_file,
        image_separator="\n",
        new_uuid=res["new_uuid"],
        verify_tail=True,
    )
    assert res2["sha256"] == res["sha256"]
