#!/usr/bin/env python3
"""Captures real Unlimited-SVG activations and reference outputs from baidu/Unlimited-SVG.

Runs Baidu's original Unlimited-SVG architecture directly in PyTorch on an actual image-prefill
(2048x2048 global view -> DeepEncoder -> 1,060 prompt tokens) and 5 greedy decode steps,
recording real pre-MoE input activations, router logits/indices/weights, routed/shared/combined
outputs for MoE layers (1, 6, 11), plus full-decoder prefill & decode logits.

Saves to `artifacts/captured_real_activations.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.moe_implementations import BaiduReferenceMoE, MoELayerWeights


def preprocess_image_official(img_path: Path, size: int = 2048) -> torch.Tensor:
    """Matches baidu/Unlimited-SVG/infer_hf.py preprocessing bit-for-bit."""
    image = ImageOps.exif_transpose(Image.open(img_path))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        image = bg
    else:
        image = image.convert("RGB")
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [-1, 1]
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, 3, 2048, 2048]


def run_existing_vision_encoder_embeddings(
    litertlm_path: Path,
    img_path: Path,
) -> np.ndarray:
    """Optionally extracts exact [1, 1057, 1280] vision embeddings via the FP32 vision TFLite graph."""
    import mmap, struct, tempfile
    from ai_edge_litert import compiled_model as cm
    from litert_lm_builder import litertlm_header_schema_py_generated as schema

    # Prepare exact 2048x2048 RGB [0, 1] NHWC tensor matching FastVlm input
    image = ImageOps.exif_transpose(Image.open(img_path))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        image = bg
    else:
        image = image.convert("RGB")
    image = ImageOps.pad(image, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    img01 = (np.asarray(image, dtype=np.float32) / 255.0)[None, ...]  # [1, 2048, 2048, 3]

    # Note: vision encoder uses external weights in mlboydaisuke artifact, so we prefer PyTorch
    # DeepEncoder directly from baidu/Unlimited-SVG checkpoint when available!
    raise NotImplementedError("Use PyTorch DeepEncoder directly from baidu/Unlimited-SVG.")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig = x.dtype
    x_f32 = x.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    y = x_f32 * torch.rsqrt(var + eps)
    return (weight.float() * y).to(orig)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def compute_rope_cos_sin(positions: torch.Tensor, head_dim: int = 128, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(positions.float(), inv_freq)  # [S, 64]
    emb = torch.cat((freqs, freqs), dim=-1)  # [S, 128]
    return emb.cos(), emb.sin()


def run_deepencoder_pytorch(checkpoint_dir: Path, img_nchw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Runs Baidu's exact deepencoder.py SAM ViT-B + CLIP-L + projector + 2D layout with chunked global attn."""
    import types

    if "easydict" not in sys.modules:
        class _EasyDict(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc
            def __setattr__(self, name, value):
                self[name] = value
        ed_mod = types.ModuleType("easydict")
        ed_mod.EasyDict = _EasyDict
        sys.modules["easydict"] = ed_mod

    sys.path.insert(0, str(checkpoint_dir))
    import deepencoder  # noqa: E402

    st_path = checkpoint_dir / "model-00001-of-000001.safetensors"
    sam = deepencoder.build_sam_vit_b().eval()
    clip = deepencoder.build_clip_l().eval()
    proj = nn.Linear(2048, 1280, bias=True).eval()

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        sam_sd = {k[len("model.sam_model."):]: f.get_tensor(k).float() for k in f.keys() if k.startswith("model.sam_model.")}
        clip_sd = {k[len("model.vision_model."):]: f.get_tensor(k).float() for k in f.keys() if k.startswith("model.vision_model.")}
        proj.weight.data.copy_(f.get_tensor("model.projector.layers.weight").float())
        proj.bias.data.copy_(f.get_tensor("model.projector.layers.bias").float())
        image_newline = f.get_tensor("model.image_newline").float()
        view_seperator = f.get_tensor("model.view_seperator").float()

    sam.load_state_dict(sam_sd, strict=True)
    clip.load_state_dict(clip_sd, strict=False)

    # Monkey-patch SAM Attention.forward to use memory-safe query-chunked decomposed rel-pos SDPA
    # for 128x128 (16,384 token) global blocks — mathematically identical to deepencoder.py!
    def _chunked_sam_attn_forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        if not self.use_rel_pos or H * W <= 256:
            # Small window blocks (14x14=196) run directly
            rel_h = rel_w = None
            if self.use_rel_pos:
                Rh = deepencoder.get_rel_pos(H, H, self.rel_pos_h)
                Rw = deepencoder.get_rel_pos(W, W, self.rel_pos_w)
                r_q = q.reshape(B * self.num_heads, H, W, -1)
                rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh).reshape(B * self.num_heads, H * W, H, 1)
                rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw).reshape(B * self.num_heads, H * W, 1, W)
                attn_bias = (rel_h + rel_w).reshape(B, self.num_heads, H * W, H * W)
            else:
                attn_bias = None
            q4 = q.view(B, self.num_heads, H * W, -1)
            k4 = k.view(B, self.num_heads, H * W, -1)
            v4 = v.view(B, self.num_heads, H * W, -1)
            out = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=attn_bias)
            return self.proj(out.transpose(1, 2).reshape(B, H, W, C))

        # Global block (H=W=128, L=16384): chunk over query rows (chunk_h = 8 rows -> 1024 queries)
        Rh = deepencoder.get_rel_pos(H, H, self.rel_pos_h)  # [H, H, D]
        Rw = deepencoder.get_rel_pos(W, W, self.rel_pos_w)  # [W, W, D]
        q4 = q.view(B, self.num_heads, H, W, -1)
        k4 = k.view(B, self.num_heads, H * W, -1)
        v4 = v.view(B, self.num_heads, H * W, -1)
        out_chunks = []
        chunk_h = 8
        for h0 in range(0, H, chunk_h):
            h1 = min(h0 + chunk_h, H)
            qc = q4[:, :, h0:h1, :, :]  # [B, nh, ch, W, D]
            qc_flat = qc.reshape(B * self.num_heads, h1 - h0, W, -1)
            rh_c = torch.einsum("bhwc,hkc->bhwk", qc_flat, Rh[h0:h1]).reshape(B, self.num_heads, (h1 - h0) * W, H, 1)
            rw_c = torch.einsum("bhwc,wkc->bhwk", qc_flat, Rw).reshape(B, self.num_heads, (h1 - h0) * W, 1, W)
            bias_c = (rh_c + rw_c).reshape(B, self.num_heads, (h1 - h0) * W, H * W)
            oc = F.scaled_dot_product_attention(
                qc.reshape(B, self.num_heads, (h1 - h0) * W, -1), k4, v4, attn_mask=bias_c
            )
            out_chunks.append(oc)
        out = torch.cat(out_chunks, dim=2)  # [B, nh, H*W, D]
        return self.proj(out.transpose(1, 2).reshape(B, H, W, C))

    for blk in sam.blocks:
        blk.attn.forward = _chunked_sam_attn_forward.__get__(blk.attn, type(blk.attn))

    dtype = torch.float32
    sam = sam.to(device=device, dtype=dtype)
    clip = clip.to(device=device, dtype=dtype)
    proj = proj.to(device=device, dtype=dtype)
    img_nchw = img_nchw.to(device=device, dtype=dtype)

    with torch.no_grad():
        sam_feat = sam(img_nchw)                                    # [1, 1024, 32, 32]
        clip_feat = clip(img_nchw, sam_feat)                        # [1, 1025, 1024]
        combined = torch.cat([clip_feat[:, 1:], sam_feat.flatten(2).transpose(1, 2)], dim=-1)  # [1, 1024, 2048]
        vis = proj(combined).cpu()                                  # [1, 1024, 1280]

    # Exact 2D layout from modeling_unlimitedsvg.py
    h = w = int(math.isqrt(vis.shape[1]))
    vis_2d = vis[0].reshape(h, w, -1)  # [32, 32, 1280]
    nl = image_newline.reshape(1, 1, -1).expand(h, 1, -1)
    vis_rows = torch.cat([vis_2d, nl], dim=1).reshape(-1, 1280)     # [1056, 1280]
    vis_tokens = torch.cat([vis_rows, view_seperator.reshape(1, 1280)], dim=0)  # [1057, 1280]
    return vis_tokens.unsqueeze(0).contiguous()                     # [1, 1057, 1280]


def run_decoder_and_capture(
    checkpoint_dir: Path,
    vis_embeddings: torch.Tensor,
    capture_layers: tuple[int, ...] = (1, 6, 11),
    decode_steps: int = 5,
) -> dict:
    """Runs the exact 12-layer FP32 PyTorch decoder on prefill (1,060 tokens) + decode steps."""
    cfg = UnlimitedSVGDecoderConfig()
    st_path = checkpoint_dir / "model-00001-of-000001.safetensors"
    tok = Tokenizer.from_file(str(checkpoint_dir / "tokenizer.json"))

    # Exact prompt for "<image> SVG:": [0] + [128815]*1057 + encode(" SVG:")
    suffix_ids = tok.encode(" SVG:", add_special_tokens=False).ids
    print(f"Prompt suffix ' SVG:' token IDs: {suffix_ids}")
    prompt_ids = [cfg.bos_token_id] + [128815] * vis_embeddings.shape[1] + suffix_ids
    assert len(prompt_ids) == 1060, f"Expected 1060 prompt tokens, got {len(prompt_ids)}"

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        embed_w = f.get_tensor("model.embed_tokens.weight").float()
        lm_head_w = f.get_tensor("lm_head.weight").float()
        final_norm_w = f.get_tensor("model.norm.weight").float()

        layers = []
        for li in range(cfg.num_hidden_layers):
            p = f"model.layers.{li}"
            layer_d = {
                "in_norm": f.get_tensor(f"{p}.input_layernorm.weight").float(),
                "post_norm": f.get_tensor(f"{p}.post_attention_layernorm.weight").float(),
                "wq": f.get_tensor(f"{p}.self_attn.q_proj.weight").float(),
                "wk": f.get_tensor(f"{p}.self_attn.k_proj.weight").float(),
                "wv": f.get_tensor(f"{p}.self_attn.v_proj.weight").float(),
                "wo": f.get_tensor(f"{p}.self_attn.o_proj.weight").float(),
            }
            if li < cfg.first_k_dense_replace:
                layer_d["mlp_type"] = "dense"
                layer_d["wg"] = f.get_tensor(f"{p}.mlp.gate_proj.weight").float()
                layer_d["wu"] = f.get_tensor(f"{p}.mlp.up_proj.weight").float()
                layer_d["wd"] = f.get_tensor(f"{p}.mlp.down_proj.weight").float()
            else:
                layer_d["mlp_type"] = "moe"
                layer_d["moe"] = BaiduReferenceMoE(
                    MoELayerWeights.from_safetensors(st_path, li, cfg, dtype=torch.float32),
                    cfg,
                ).eval()
            layers.append(layer_d)

    # Build initial prompt embeddings [1, 1060, 1280]
    prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
    x = F.embedding(prompt_t, embed_w).unsqueeze(0)  # [1, 1060, 1280]
    x[0, 1 : 1 + vis_embeddings.shape[1]] = vis_embeddings[0]

    k_caches: list[torch.Tensor | None] = [None] * cfg.num_hidden_layers
    v_caches: list[torch.Tensor | None] = [None] * cfg.num_hidden_layers
    captures: dict[str, dict] = {
        "prefill": {},
        "decode": {li: [] for li in capture_layers},
    }

    def forward_step(h: torch.Tensor, pos: torch.Tensor, phase: str) -> torch.Tensor:
        cos, sin = compute_rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta)
        cos = cos[None, None, :, :]  # [1, 1, S, 128]
        sin = sin[None, None, :, :]
        bsz, slen, _ = h.shape
        for li, ld in enumerate(layers):
            res = h
            hn = rms_norm(h, ld["in_norm"], cfg.rms_norm_eps)
            q = F.linear(hn, ld["wq"]).view(bsz, slen, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
            k = F.linear(hn, ld["wk"]).view(bsz, slen, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            v = F.linear(hn, ld["wv"]).view(bsz, slen, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            if k_caches[li] is None:
                k_caches[li], v_caches[li] = k, v
            else:
                k_caches[li] = torch.cat([k_caches[li], k], dim=2)
                v_caches[li] = torch.cat([v_caches[li], v], dim=2)
            attn_out = F.scaled_dot_product_attention(
                q, k_caches[li], v_caches[li], is_causal=(slen > 1)
            )
            attn_out = attn_out.transpose(1, 2).reshape(bsz, slen, cfg.hidden_size)
            h = res + F.linear(attn_out, ld["wo"])

            res2 = h
            hn2 = rms_norm(h, ld["post_norm"], cfg.rms_norm_eps)
            if ld["mlp_type"] == "dense":
                mlp_out = F.linear(F.silu(F.linear(hn2, ld["wg"])) * F.linear(hn2, ld["wu"]), ld["wd"])
            else:
                moe: BaiduReferenceMoE = ld["moe"]
                if li in capture_layers:
                    tw, ti = moe.route(hn2)
                    y_routed = moe.forward_routed(hn2)
                    y_shared = moe.forward_shared(hn2)
                    mlp_out = y_routed + y_shared
                    if phase == "prefill":
                        # Save representative prefill slices (first 64 tokens + last 64 tokens including text prompt)
                        # so we capture both vision tokens and text tokens!
                        idx_sample = list(range(0, 32)) + list(range(500, 516)) + list(range(slen - 16, slen))
                        captures["prefill"][li] = {
                            "input": hn2[:, idx_sample, :].detach().cpu(),
                            "topk_weights": tw[:, idx_sample, :].detach().cpu(),
                            "topk_indices": ti[:, idx_sample, :].detach().cpu(),
                            "routed_out": y_routed[:, idx_sample, :].detach().cpu(),
                            "shared_out": y_shared[:, idx_sample, :].detach().cpu(),
                            "combined_out": mlp_out[:, idx_sample, :].detach().cpu(),
                        }
                    else:
                        captures["decode"][li].append(
                            {
                                "input": hn2.detach().cpu(),
                                "topk_weights": tw.detach().cpu(),
                                "topk_indices": ti.detach().cpu(),
                                "routed_out": y_routed.detach().cpu(),
                                "shared_out": y_shared.detach().cpu(),
                                "combined_out": mlp_out.detach().cpu(),
                            }
                        )
                else:
                    mlp_out = moe(hn2)
            h = res2 + mlp_out

        h_final = rms_norm(h[:, -1:, :], final_norm_w, cfg.rms_norm_eps)
        return F.linear(h_final, lm_head_w)  # [1, 1, vocab]

    with torch.no_grad():
        t0 = time.perf_counter()
        logits = forward_step(x, torch.arange(len(prompt_ids), dtype=torch.long), phase="prefill")
        print(f"Prefill (1060 tokens) FP32 PyTorch took {time.perf_counter() - t0:.2f}s")
        generated_ids = [int(torch.argmax(logits[0, 0]).item())]
        prefill_logits = logits.detach().cpu()

        decode_logits = []
        cur_pos = len(prompt_ids)
        for step in range(decode_steps):
            tok_emb = F.embedding(torch.tensor([[generated_ids[-1]]], dtype=torch.long), embed_w)
            logits = forward_step(tok_emb, torch.tensor([cur_pos], dtype=torch.long), phase="decode")
            decode_logits.append(logits.detach().cpu())
            next_id = int(torch.argmax(logits[0, 0]).item())
            generated_ids.append(next_id)
            cur_pos += 1

    decoded_text = tok.decode(generated_ids)
    print(f"Captured {len(generated_ids)} greedy tokens: {generated_ids} -> {decoded_text!r}")

    return {
        "prompt_ids": prompt_ids,
        "vision_embeddings": vis_embeddings.detach().cpu(),
        "prefill_logits": prefill_logits,
        "decode_logits": decode_logits,
        "generated_ids": generated_ids,
        "decoded_prefix": decoded_text,
        "captures": captures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baidu-unlimited-svg"))
    parser.add_argument("--image", type=Path, default=Path("tests/fixtures/play_icon.png"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/captured_real_activations.pt"))
    parser.add_argument("--decode-steps", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running PyTorch DeepEncoder on device={device} for {args.image}")
    t0 = time.perf_counter()
    img_nchw = preprocess_image_official(args.image, size=2048)
    vis_emb = run_deepencoder_pytorch(args.checkpoint, img_nchw, device=device)
    print(f"DeepEncoder finished in {time.perf_counter() - t0:.2f}s -> shape={tuple(vis_emb.shape)}")

    payload = run_decoder_and_capture(
        args.checkpoint, vis_emb, capture_layers=(1, 6, 11), decode_steps=args.decode_steps
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"Saved captured real activations to {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
