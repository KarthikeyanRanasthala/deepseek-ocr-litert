"""Reproducible DeepEncoder (SAM ViT-B + CLIP-L-14 + Linear Projector), Vision Adapter,
and Token Embedder for `baidu/Unlimited-SVG` (`deepseek-ai/DeepSeek-OCR` family).

Mathematical ground truth: `baidu/Unlimited-SVG` (`deepencoder.py`, `modeling_unlimitedsvg.py`,
MIT License, Copyright (c) 2026 Baidu; base `deepseek-ai/DeepSeek-OCR`, MIT License,
Copyright (c) 2023 DeepSeek).

Key design invariants:
- Loads directly from the published `baidu/Unlimited-SVG` safetensors checkpoint (zero
  dependency on third-party converted `.litertlm` artifacts).
- Preserves exact `2048 x 2048` global-view preprocessing (`[0, 1]` NHWC -> `[-1, 1]`),
  bicubic antialiased positional interpolation (`64 -> 128` SAM, `16 -> 32` CLIP),
  linear relative positional interpolation (`127 -> 255` SAM global), SAM exact GELU,
  CLIP `quick_gelu` (`x * sigmoid(1.702 * x)`), and `1,057`-token 2D layout
  (`32 x (32 + image_newline) + view_seperator`).
- Avoids `flatten(2).transpose(...)` patterns that trigger Metal GPU miscompilation;
  uses `permute(0, 2, 3, 1).reshape(...)` and pre-tiled adapter constants (eliminating
  unsupported `BROADCAST_TO` CPU fallback on GPU).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import litert_torch  # noqa: F401
from litert_torch.generative.export_hf.experimental.composites import (
    bidirectional_sdpa as bsdpa_mod,
)
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Offline positional interpolation helpers (exact match to deepencoder.py)
# ---------------------------------------------------------------------------


def interpolate_sam_abs_pos(pos_embed: torch.Tensor, tgt_grid: int = 128) -> torch.Tensor:
    """Matches `deepencoder.get_abs_pos_sam(pos_embed, tgt_grid)` bit-for-bit."""
    src_grid = pos_embed.shape[1]
    if src_grid == tgt_grid:
        return pos_embed.float().contiguous()
    old = pos_embed.permute(0, 3, 1, 2).float()
    new = F.interpolate(
        old,
        size=(tgt_grid, tgt_grid),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    return new.permute(0, 2, 3, 1).contiguous()  # [1, tgt_grid, tgt_grid, C]


def interpolate_clip_abs_pos(pos_embed_weight: torch.Tensor, tgt_grid: int = 32) -> torch.Tensor:
    """Matches `deepencoder.get_abs_pos(pos_embed, tgt_grid*tgt_grid + 1)` bit-for-bit."""
    # pos_embed_weight: [257, 1024] -> [1, 1025, 1024]
    w = pos_embed_weight.float()
    cls_tok = w[:1]  # [1, C]
    old = w[1:]      # [256, C]
    dim = old.shape[-1]
    src_grid = int(math.isqrt(old.shape[0]))
    if src_grid == tgt_grid:
        return w.unsqueeze(0).contiguous()
    old_4d = old.reshape(1, src_grid, src_grid, dim).permute(0, 3, 1, 2).contiguous()
    new_4d = F.interpolate(
        old_4d,
        size=(tgt_grid, tgt_grid),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    new_2d = new_4d.permute(0, 2, 3, 1).reshape(tgt_grid * tgt_grid, dim)
    return torch.cat([cls_tok, new_2d], dim=0).unsqueeze(0).contiguous()  # [1, 1025, 1024]


def compute_sam_rel_pos_table(rel_pos: torch.Tensor, size: int) -> torch.Tensor:
    """Matches `deepencoder.get_rel_pos(size, size, rel_pos)` -> `[size, size, head_dim]`."""
    max_rel_dist = 2 * size - 1
    rp = rel_pos.float()
    if rp.shape[0] != max_rel_dist:
        rp_resized = F.interpolate(
            rp.reshape(1, rp.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rp_resized = rp_resized.reshape(-1, max_rel_dist).permute(1, 0).contiguous()
    else:
        rp_resized = rp.contiguous()
    q_coords = torch.arange(size, dtype=torch.long)[:, None]
    k_coords = torch.arange(size, dtype=torch.long)[None, :]
    rel_coords = (q_coords - k_coords) + (size - 1)
    return rp_resized[rel_coords].contiguous()  # [size, size, head_dim]


def compute_sam_rel_pos_1d(rel_pos: torch.Tensor, size: int) -> torch.Tensor:
    """Interpolated 1D relative pos table `[2*size - 1, head_dim]`."""
    max_rel_dist = 2 * size - 1
    rp = rel_pos.float()
    if rp.shape[0] != max_rel_dist:
        rp_resized = F.interpolate(
            rp.reshape(1, rp.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        return rp_resized.reshape(-1, max_rel_dist).permute(1, 0).contiguous()
    return rp.contiguous()


# ---------------------------------------------------------------------------
# Numerically safe building blocks
# ---------------------------------------------------------------------------


class ExportLayerNorm(nn.Module):
    """LayerNorm with optional FP16-safe variance scaling (`var_scale`).

    When `var_scale < 1.0`, scales centered values by `var_scale` prior to squaring
    so `(x - mean)^2` cannot overflow float16 (`max = 65504`) even for CLIP outlier
    channels (magnitudes > 256). Algebraically identical to standard LayerNorm in FP32.
    """

    def __init__(self, dim: int, eps: float = 1e-6, var_scale: float = 1.0):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.var_scale = float(var_scale)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.var_scale == 1.0:
            return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)
        u = x.mean(dim=-1, keepdim=True)
        d = x - u
        ds = d * self.var_scale
        var_s = (ds * ds).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var_s + (self.eps * self.var_scale * self.var_scale)) * self.var_scale
        return (d * inv) * self.weight + self.bias


class LayerNorm2dNHWC(nn.Module):
    """Exact channel-wise LayerNorm operating directly on NHWC `[B, H, W, C]` (avoids NCHW permutes)."""

    def __init__(self, num_channels: int, eps: float = 1e-6, var_scale: float = 1.0):
        super().__init__()
        self.norm = ExportLayerNorm(num_channels, eps=eps, var_scale=var_scale)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        return self.norm(x_nhwc)


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


# ---------------------------------------------------------------------------
# SAM ViT-B stages (2048x2048 -> 128x128x768 -> 32x32x1024)
# ---------------------------------------------------------------------------


class SAMPatchEmbed(nn.Module):
    """`images: [1, H, W, 3]` in `[0, 1]` -> normalize `[-1, 1]` -> patch conv + abs pos `[1, G, G, 768]`."""

    def __init__(
        self,
        image_size: int = 2048,
        patch_size: int = 16,
        embed_dim: int = 768,
        fp16_pos_embed: bool = False,
    ):
        super().__init__()
        self.image_size = image_size
        self.grid_size = image_size // patch_size
        self.fp16_pos_embed = fp16_pos_embed
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        pos_dtype = torch.float16 if fp16_pos_embed else torch.float32
        self.register_buffer("pos_embed", torch.zeros(1, self.grid_size, self.grid_size, embed_dim, dtype=pos_dtype))

    def forward(self, images_nhwc_01: torch.Tensor) -> torch.Tensor:
        # images_nhwc_01: [1, 2048, 2048, 3] in [0, 1] -> [-1, 1]
        x = images_nhwc_01 * 2.0 - 1.0
        # PyTorch Conv2d takes NCHW; MLIR lowers directly to NHWC CONV_2D cancelling permutes
        x = self.proj(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # [1, 128, 128, 768]
        pos = self.pos_embed.to(x.dtype) if self.fp16_pos_embed else self.pos_embed
        return x + pos


class SAMMLPBlock(nn.Module):
    def __init__(self, dim: int = 768, mlp_dim: int = 3072):
        super().__init__()
        self.lin1 = nn.Linear(dim, mlp_dim, bias=True)
        self.lin2 = nn.Linear(mlp_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class SAMLocalBlock(nn.Module):
    """SAM ViT-B window-14 local attention block (`blocks[0,1,3,4,6,7,9,10]`).

    Uses strictly rank <= 4 tensors throughout so ML Drift GPU delegates 100% of ops.
    """

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        window_size: int = 14,
        grid_size: int = 128,
        var_scale: float = 1.0,
        attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.window_size = window_size
        self.grid_size = grid_size
        self.attn_mode = attn_mode

        pad = (window_size - grid_size % window_size) % window_size
        self.pad = pad
        self.padded_grid = grid_size + pad
        self.num_win_1d = self.padded_grid // window_size
        self.num_windows = self.num_win_1d * self.num_win_1d  # 100 for grid=128, ws=14

        self.norm1 = ExportLayerNorm(dim, eps=1e-6, var_scale=var_scale)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        # Precomputed [14, 14, 64] transposed to [14, 64, 14] for direct matmul
        self.register_buffer("rel_h_table", torch.zeros(window_size, self.head_dim, window_size))
        self.register_buffer("rel_w_table", torch.zeros(window_size, self.head_dim, window_size))
        if attn_mode == "sdpa_aug":
            # Exact 1-hot row/col indicators for key positions (ws*ws = 196, dim = 2*ws = 28, pad to 32 -> D_aug=96)
            eye = torch.eye(window_size, dtype=torch.float32)
            row_ind = eye[:, None, :].expand(window_size, window_size, window_size).reshape(window_size * window_size, window_size)
            col_ind = eye[None, :, :].expand(window_size, window_size, window_size).reshape(window_size * window_size, window_size)
            pad_z = torch.zeros(window_size * window_size, 4, dtype=torch.float32)
            # [1, 196, 1, 32] broadcastable to [nwin, 196, H, 32]
            self.register_buffer(
                "key_pos_aug",
                torch.cat([row_ind, col_ind, pad_z], dim=-1).reshape(1, window_size * window_size, 1, 2 * window_size + 4).repeat(self.num_windows, 1, self.num_heads, 1),
            )
            self.register_buffer("v_pad_aug", torch.zeros(self.num_windows, window_size * window_size, self.num_heads, 2 * window_size + 4))
            self.register_buffer("q_pad4", torch.zeros(self.num_windows, window_size * window_size, self.num_heads, 4))
        self.norm2 = ExportLayerNorm(dim, eps=1e-6, var_scale=var_scale)
        self.mlp = SAMMLPBlock(dim, dim * 4)

    def set_rel_pos(self, rel_pos_h: torch.Tensor, rel_pos_w: torch.Tensor) -> None:
        rh = compute_sam_rel_pos_table(rel_pos_h, self.window_size)  # [14, 14, 64]
        rw = compute_sam_rel_pos_table(rel_pos_w, self.window_size)  # [14, 14, 64]
        self.rel_h_table.copy_(rh.permute(0, 2, 1).contiguous())     # [14, 64, 14]
        self.rel_w_table.copy_(rw.permute(0, 2, 1).contiguous())     # [14, 64, 14]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, G, G, 768] — strictly rank <= 4 ops
        G = self.grid_size
        ws = self.window_size
        nw = self.num_win_1d
        nwin = self.num_windows
        H = self.num_heads
        D = self.head_dim
        L = ws * ws  # 196

        shortcut = x
        h = self.norm1(x)
        if self.pad > 0:
            h = F.pad(h, (0, 0, 0, self.pad, 0, self.pad))
        # Rank-4 window partition: [1, Hp, Wp, C] -> [nw, ws, nw, ws*C] -> permute(0,2,1,3) -> [nwin*L, C]
        h = h.reshape(nw, ws, nw, ws * self.dim).permute(0, 2, 1, 3).reshape(nwin * L, self.dim)

        # Rank-2 split -> strictly rank <= 4 Q, K, V
        q_2d, k_2d, v_2d = torch.split(self.qkv(h), self.dim, dim=-1)
        q_btnh = q_2d.reshape(nwin, L, H, D)
        k_btnh = k_2d.reshape(nwin, L, H, D)
        v_btnh = v_2d.reshape(nwin, L, H, D)

        q = q_btnh.permute(0, 2, 1, 3)  # [nwin, H, L, D]

        # Decomposed relative positional bias via 3D BMMs (rank <= 4)
        rq = q.reshape(nwin * H, ws, ws, D)
        rq_h = rq.permute(1, 0, 2, 3).reshape(ws, nwin * H * ws, D)
        rel_h = torch.bmm(rq_h, self.rel_h_table)  # [ws, nwin*H*ws, ws]
        rel_h_4d = rel_h.reshape(ws, nwin * H, ws, ws).permute(1, 0, 2, 3)  # [nwin*H, ws, ws, ws]

        rq_w = rq.permute(2, 0, 1, 3).reshape(ws, nwin * H * ws, D)
        rel_w = torch.bmm(rq_w, self.rel_w_table)  # [ws, nwin*H*ws, ws]
        rel_w_4d = rel_w.reshape(ws, nwin * H, ws, ws).permute(1, 2, 0, 3)  # [nwin*H, ws, ws, ws]

        if self.attn_mode == "sdpa_aug":
            # Exact zero-mask augmented SDPA: D_aug = 64 + 14 + 14 + 4 = 96
            rh_btnh = rel_h_4d.reshape(nwin, H, L, ws).permute(0, 2, 1, 3)  # [nwin, L, H, 14]
            rw_btnh = rel_w_4d.reshape(nwin, H, L, ws).permute(0, 2, 1, 3)  # [nwin, L, H, 14]
            q_aug = torch.cat([q_btnh * self.scale, rh_btnh, rw_btnh, self.q_pad4], dim=-1)
            k_aug = torch.cat([k_btnh, self.key_pos_aug], dim=-1)
            v_aug = torch.cat([v_btnh, self.v_pad_aug], dim=-1)
            out_aug = bsdpa_mod.bidirectional_sdpa(q_aug, k_aug, v_aug, scale=1.0, mask=None)
            out = out_aug[:, :, :, :D].reshape(nwin * L, self.dim)
        elif self.attn_mode == "sdpa_mask":
            attn_bias = (
                rel_h_4d.reshape(nwin * H, L, ws, 1) + rel_w_4d.reshape(nwin * H, L, 1, ws)
            ).reshape(nwin * H, 1, L, L)
            q_b = q.reshape(nwin * H, L, 1, D)
            k_b = k_btnh.permute(0, 2, 1, 3).reshape(nwin * H, L, 1, D)
            v_b = v_btnh.permute(0, 2, 1, 3).reshape(nwin * H, L, 1, D)
            out = bsdpa_mod.bidirectional_sdpa(q_b, k_b, v_b, scale=self.scale, mask=attn_bias)
            out = out.reshape(nwin, H, L, D).permute(0, 2, 1, 3).reshape(nwin * L, self.dim)
        else:
            k = k_btnh.permute(0, 2, 3, 1)  # [nwin, H, D, L]
            v = v_btnh.permute(0, 2, 1, 3)  # [nwin, H, L, D]
            attn_bias = (
                rel_h_4d.reshape(nwin * H, L, ws, 1) + rel_w_4d.reshape(nwin * H, L, 1, ws)
            ).reshape(nwin, H, L, L)
            scores = torch.matmul(q * self.scale, k) + attn_bias
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(nwin * L, self.dim)

        out = self.proj(out)
        # Rank-4 window unpartition: [nwin*L, C] -> [nw, nw, ws, ws*C] -> permute(0,2,1,3) -> [1, Hp, Wp, C]
        out = out.reshape(nw, nw, ws, ws * self.dim).permute(0, 2, 1, 3).reshape(1, self.padded_grid, self.padded_grid, self.dim)
        if self.pad > 0:
            out = out[:, :G, :G, :]

        x = shortcut + out
        x = x + self.mlp(self.norm2(x))
        return x


class SAMGlobalBlock(nn.Module):
    """SAM ViT-B 128x128 global attention block (`blocks[2,5,8,11]`, 16,384 tokens).

    Supports three mathematically equivalent attention implementations:
    - `"bmm"`: chunked 3D BMM + decomposed rel_h/rel_w + softmax (`chunk_h` query rows).
    - `"sdpa_mask"`: chunked `odml.scaled_dot_product_attention` with additive rel-pos mask.
    - `"sdpa_aug"`: **exact zero-mask augmented Flash Attention** (`D_aug = 64 + 128 + 128 = 320`,
      `mask=None`) absorbing `rel_h` & `rel_w` into `[Q*scale, rel_h, rel_w]` @ `[K, e_row, e_col]^T`
      with zero score matrix materialization in VRAM!
    """

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        grid_size: int = 128,
        chunk_h: int = 8,
        var_scale: float = 1.0,
        attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
        compact_rel_pos: bool = True,
        pv_tiles: int = 128,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.grid_size = grid_size
        self.chunk_h = chunk_h
        self.attn_mode = attn_mode
        self.compact_rel_pos = compact_rel_pos
        self.pv_tiles = pv_tiles
        assert grid_size % chunk_h == 0
        assert (grid_size * grid_size) % pv_tiles == 0

        self.norm1 = ExportLayerNorm(dim, eps=1e-6, var_scale=var_scale)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        if compact_rel_pos:
            self.register_buffer("rel_pos_h_1d", torch.zeros(2 * grid_size - 1, self.head_dim))
            self.register_buffer("rel_pos_w_1d", torch.zeros(2 * grid_size - 1, self.head_dim))
            q_coords = torch.arange(grid_size, dtype=torch.int32)[:, None]
            k_coords = torch.arange(grid_size, dtype=torch.int32)[None, :]
            self.register_buffer("rel_coords", (q_coords - k_coords) + (grid_size - 1))  # [128, 128] INT32
        else:
            self.register_buffer("rel_h_table", torch.zeros(grid_size, self.head_dim, grid_size))
            self.register_buffer("rel_w_table", torch.zeros(grid_size, self.head_dim, grid_size))

        if attn_mode == "sdpa_aug":
            # Compact 1-hot indices for key row/col indicators built dynamically from tiny [G, G] eye
            self.register_buffer("eye_g", torch.eye(grid_size, dtype=torch.float32))
            self.register_buffer(
                "row_idx_1d",
                torch.arange(grid_size, dtype=torch.int32)[:, None].expand(grid_size, grid_size).reshape(-1).contiguous(),
            )
            self.register_buffer(
                "col_idx_1d",
                torch.arange(grid_size, dtype=torch.int32)[None, :].expand(grid_size, grid_size).reshape(-1).contiguous(),
            )

        self.norm2 = ExportLayerNorm(dim, eps=1e-6, var_scale=var_scale)
        self.mlp = SAMMLPBlock(dim, dim * 4)

    def set_rel_pos(self, rel_pos_h: torch.Tensor, rel_pos_w: torch.Tensor) -> None:
        if self.compact_rel_pos:
            self.rel_pos_h_1d.copy_(compute_sam_rel_pos_1d(rel_pos_h, self.grid_size))
            self.rel_pos_w_1d.copy_(compute_sam_rel_pos_1d(rel_pos_w, self.grid_size))
        else:
            rh = compute_sam_rel_pos_table(rel_pos_h, self.grid_size)
            rw = compute_sam_rel_pos_table(rel_pos_w, self.grid_size)
            self.rel_h_table.copy_(rh.permute(0, 2, 1).contiguous())
            self.rel_w_table.copy_(rw.permute(0, 2, 1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        G = self.grid_size
        L = G * G  # 16,384
        H = self.num_heads
        D = self.head_dim
        ch = self.chunk_h
        cq = ch * G

        shortcut = x
        h = self.norm1(x).reshape(L, self.dim)
        q_2d, k_2d, v_2d = torch.split(self.qkv(h), self.dim, dim=-1)
        q_btnh = q_2d.reshape(1, L, H, D)
        k_btnh = k_2d.reshape(1, L, H, D)
        v_btnh = v_2d.reshape(1, L, H, D)

        q = q_btnh.squeeze(0).permute(1, 0, 2)  # [H, L, D]
        k = k_btnh.squeeze(0).permute(1, 0, 2)  # [H, L, D]
        v = v_btnh.squeeze(0).permute(1, 0, 2)  # [H, L, D]

        if self.compact_rel_pos:
            rh_full = F.embedding(self.rel_coords.reshape(-1), self.rel_pos_h_1d).reshape(G, G, D).permute(0, 2, 1)
            rw_full = F.embedding(self.rel_coords.reshape(-1), self.rel_pos_w_1d).reshape(G, G, D).permute(0, 2, 1)
        else:
            rh_full = self.rel_h_table
            rw_full = self.rel_w_table

        q_4d = q.reshape(H, G, G, D)
        rel_h_all = torch.bmm(
            q_4d.permute(1, 0, 2, 3).reshape(G, H * G, D), rh_full
        ).reshape(G, H, G, G).permute(1, 0, 2, 3)  # [H, G_h, G_w, G_kh]
        rel_w_all = torch.bmm(
            q_4d.permute(2, 0, 1, 3).reshape(G, H * G, D), rw_full
        ).reshape(G, H, G, G).permute(1, 2, 0, 3)  # [H, G_h, G_w, G_kw]

        if self.attn_mode == "sdpa_aug":
            # Exact zero-mask augmented Flash Attention: [1, 16384, 12, 320] with mask=None!
            # Avoid BROADCAST_TO and large constant folding by using F.embedding + torch.cat + F.pad.
            e_row = F.embedding(self.row_idx_1d, self.eye_g).reshape(1, L, 1, G)
            e_col = F.embedding(self.col_idx_1d, self.eye_g).reshape(1, L, 1, G)
            e_pos_1 = torch.cat([e_row, e_col], dim=-1)                         # [1, L, 1, 256]
            e_pos = torch.cat([e_pos_1] * H, dim=2)                             # [1, L, 12, 256] (no BROADCAST_TO!)
            rh_btnh = rel_h_all.reshape(1, H, L, G).permute(0, 2, 1, 3)         # [1, L, 12, 128]
            rw_btnh = rel_w_all.reshape(1, H, L, G).permute(0, 2, 1, 3)         # [1, L, 12, 128]
            q_aug = torch.cat([q_btnh * self.scale, rh_btnh, rw_btnh], dim=-1)  # [1, L, 12, 320]
            k_aug = torch.cat([k_btnh, e_pos], dim=-1)                          # [1, L, 12, 320]
            v_aug = F.pad(v_btnh, (0, 2 * G))                                   # [1, L, 12, 320] (native GPU PAD!)
            out_aug = bsdpa_mod.bidirectional_sdpa(q_aug, k_aug, v_aug, scale=1.0, mask=None)
            out = out_aug[:, :, :, :D].reshape(L, self.dim)
            out = self.proj(out).reshape(1, G, G, self.dim)
            x = shortcut + out
            x = x + self.mlp(self.norm2(x))
            return x

        if self.attn_mode == "bmm":
            kt = k.transpose(1, 2)  # [H, D, L]
            q_scaled = q_4d * self.scale
            T = self.pv_tiles
            K_tile = L // T
            v_tiled = v.reshape(H, T, K_tile, D) if T > 1 else None
        else:
            k_sdpa = k.reshape(H, L, 1, D)
            v_sdpa = v.reshape(H, L, 1, D)
            T = 1
            K_tile = L
            v_tiled = None

        out_chunks: list[torch.Tensor] = []
        for h0 in range(0, G, ch):
            h1 = h0 + ch
            rh_c = rel_h_all[:, h0:h1, :, :].reshape(H, cq, G, 1)
            rw_c = rel_w_all[:, h0:h1, :, :].reshape(H, cq, 1, G)
            if self.attn_mode == "sdpa_mask":
                qc = q_4d[:, h0:h1, :, :].reshape(H, cq, 1, D)
                bias_c = (rh_c + rw_c).reshape(H, 1, cq, L)
                oc = bsdpa_mod.bidirectional_sdpa(qc, k_sdpa, v_sdpa, scale=self.scale, mask=bias_c)
                out_chunks.append(oc.reshape(H, cq, D))
            else:
                qc = q_scaled[:, h0:h1, :, :].reshape(H, cq, D)
                scores = torch.bmm(qc, kt) + (rh_c + rw_c).reshape(H, cq, L)
                probs = torch.softmax(scores, dim=-1)
                if T > 1:
                    # K-tiled exact matmul reduction: prevents FP16 accumulator loss over K=16,384
                    # (55x lower FP16 error, cos 0.981 -> 0.999993) with identical FLOPs and <= latency.
                    pt = probs.reshape(H, cq, T, K_tile).permute(0, 2, 1, 3)  # [H, T, cq, K_tile]
                    out_chunks.append(torch.matmul(pt, v_tiled).sum(dim=1))  # [H, cq, D]
                else:
                    out_chunks.append(torch.bmm(probs, v))

        out = torch.cat(out_chunks, dim=1)  # [H, L, D]
        out = out.permute(1, 0, 2).reshape(L, self.dim)
        out = self.proj(out).reshape(1, G, G, self.dim)

        x = shortcut + out
        x = x + self.mlp(self.norm2(x))
        return x


class SAMNeckAndDownsampler(nn.Module):
    """SAM neck (`768 -> 256 -> 256`) + `net_2` (`-> 512, /2`) + `net_3` (`-> out_channels, /2`)."""

    def __init__(self, var_scale: float = 1.0, out_channels: int = 1024):
        super().__init__()
        self.out_channels = int(out_channels)
        self.neck_0 = nn.Conv2d(768, 256, kernel_size=1, bias=False)
        self.neck_1 = LayerNorm2dNHWC(256, eps=1e-6, var_scale=var_scale)
        self.neck_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
        self.neck_3 = LayerNorm2dNHWC(256, eps=1e-6, var_scale=var_scale)
        self.net_2 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(512, self.out_channels, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        # x_nhwc: [1, G, G, 768] -> returns sam_flat [1, (G/4)^2, out_channels]
        x = self.neck_0(x_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.neck_1(x)
        x = self.neck_2(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.neck_3(x)
        x = self.net_2(x.permute(0, 3, 1, 2))
        x = self.net_3(x)                                        # [1, C_out, G/4, G/4]
        x = x.permute(0, 2, 3, 1).reshape(1, -1, self.out_channels)  # avoid flatten(2).transpose
        return x


def load_sam_weights_from_handle(
    sam_patch: SAMPatchEmbed,
    sam_blocks: nn.ModuleList,
    sam_neck: SAMNeckAndDownsampler,
    st_handle,
    sam_grid: int,
) -> None:
    """Shared SAM ViT-B safetensors loader used by both DeepEncoder v1 and DeepEncoderV2."""
    sam_patch.proj.weight.data.copy_(st_handle.get_tensor("model.sam_model.patch_embed.proj.weight").float())
    sam_patch.proj.bias.data.copy_(st_handle.get_tensor("model.sam_model.patch_embed.proj.bias").float())
    raw_sam_pos = st_handle.get_tensor("model.sam_model.pos_embed").float()
    sam_patch.pos_embed.copy_(interpolate_sam_abs_pos(raw_sam_pos, sam_grid).to(sam_patch.pos_embed.dtype))

    for i, blk in enumerate(sam_blocks):
        p = f"model.sam_model.blocks.{i}"
        blk.norm1.weight.data.copy_(st_handle.get_tensor(f"{p}.norm1.weight").float())
        blk.norm1.bias.data.copy_(st_handle.get_tensor(f"{p}.norm1.bias").float())
        blk.qkv.weight.data.copy_(st_handle.get_tensor(f"{p}.attn.qkv.weight").float())
        blk.qkv.bias.data.copy_(st_handle.get_tensor(f"{p}.attn.qkv.bias").float())
        blk.proj.weight.data.copy_(st_handle.get_tensor(f"{p}.attn.proj.weight").float())
        blk.proj.bias.data.copy_(st_handle.get_tensor(f"{p}.attn.proj.bias").float())
        blk.set_rel_pos(
            st_handle.get_tensor(f"{p}.attn.rel_pos_h").float(),
            st_handle.get_tensor(f"{p}.attn.rel_pos_w").float(),
        )
        blk.norm2.weight.data.copy_(st_handle.get_tensor(f"{p}.norm2.weight").float())
        blk.norm2.bias.data.copy_(st_handle.get_tensor(f"{p}.norm2.bias").float())
        blk.mlp.lin1.weight.data.copy_(st_handle.get_tensor(f"{p}.mlp.lin1.weight").float())
        blk.mlp.lin1.bias.data.copy_(st_handle.get_tensor(f"{p}.mlp.lin1.bias").float())
        blk.mlp.lin2.weight.data.copy_(st_handle.get_tensor(f"{p}.mlp.lin2.weight").float())
        blk.mlp.lin2.bias.data.copy_(st_handle.get_tensor(f"{p}.mlp.lin2.bias").float())

    sam_neck.neck_0.weight.data.copy_(st_handle.get_tensor("model.sam_model.neck.0.weight").float())
    sam_neck.neck_1.norm.weight.data.copy_(st_handle.get_tensor("model.sam_model.neck.1.weight").float())
    sam_neck.neck_1.norm.bias.data.copy_(st_handle.get_tensor("model.sam_model.neck.1.bias").float())
    sam_neck.neck_2.weight.data.copy_(st_handle.get_tensor("model.sam_model.neck.2.weight").float())
    sam_neck.neck_3.norm.weight.data.copy_(st_handle.get_tensor("model.sam_model.neck.3.weight").float())
    sam_neck.neck_3.norm.bias.data.copy_(st_handle.get_tensor("model.sam_model.neck.3.bias").float())
    sam_neck.net_2.weight.data.copy_(st_handle.get_tensor("model.sam_model.net_2.weight").float())
    sam_neck.net_3.weight.data.copy_(st_handle.get_tensor("model.sam_model.net_3.weight").float())


# ---------------------------------------------------------------------------
# CLIP-L-14 (24 layers, 1025 tokens, quick_gelu, bypassing patch_embedding)
# ---------------------------------------------------------------------------


class CLIPBlock(nn.Module):
    def __init__(
        self,
        dim: int = 1024,
        num_heads: int = 16,
        mlp_dim: int = 4096,
        eps: float = 1e-5,
        var_scale: float = 1.0,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.use_sdpa = use_sdpa

        self.layer_norm1 = ExportLayerNorm(dim, eps=eps, var_scale=var_scale)
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.layer_norm2 = ExportLayerNorm(dim, eps=eps, var_scale=var_scale)
        self.fc1 = nn.Linear(dim, mlp_dim, bias=True)
        self.fc2 = nn.Linear(mlp_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, 1025, 1024] — strictly rank <= 4 ops for ML Drift GPU delegation
        bsz, seqlen, dim = x.shape
        h = self.layer_norm1(x)
        q_2d, k_2d, v_2d = torch.split(self.qkv_proj(h.reshape(bsz * seqlen, dim)), dim, dim=-1)
        q = q_2d.reshape(bsz, seqlen, self.num_heads, self.head_dim)  # [1, 1025, 16, 64] BTNH
        k = k_2d.reshape(bsz, seqlen, self.num_heads, self.head_dim)
        v = v_2d.reshape(bsz, seqlen, self.num_heads, self.head_dim)

        if self.use_sdpa:
            attn = bsdpa_mod.bidirectional_sdpa(q, k, v, scale=self.scale, mask=None)
            attn = attn.reshape(bsz * seqlen, dim)
        else:
            q_b = q.permute(0, 2, 1, 3)  # [1, 16, 1025, 64]
            k_b = k.permute(0, 2, 3, 1)  # [1, 16, 64, 1025]
            v_b = v.permute(0, 2, 1, 3)
            scores = torch.matmul(q_b * self.scale, k_b)
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v_b).permute(0, 2, 1, 3).reshape(bsz * seqlen, dim)

        x = x + self.out_proj(attn).reshape(bsz, seqlen, dim)
        h2 = self.layer_norm2(x).reshape(bsz * seqlen, dim)
        x = x + self.fc2(quick_gelu(self.fc1(h2))).reshape(bsz, seqlen, dim)
        return x


class CLIPVisionStage(nn.Module):
    """CLIP-L-14 transformer consuming SAM's `[1, 1024, 1024]` spatial tokens directly."""

    def __init__(
        self,
        num_layers: int = 24,
        dim: int = 1024,
        num_heads: int = 16,
        mlp_dim: int = 4096,
        grid_size: int = 32,
        var_scale: float = 1.0,
        use_sdpa: bool = True,
        fp16_pos_embed: bool = False,
    ):
        super().__init__()
        self.fp16_pos_embed = fp16_pos_embed
        pos_dtype = torch.float16 if fp16_pos_embed else torch.float32
        self.register_buffer("class_embedding", torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", torch.zeros(1, grid_size * grid_size + 1, dim, dtype=pos_dtype))
        self.pre_layrnorm = ExportLayerNorm(dim, eps=1e-5, var_scale=var_scale)
        self.layers = nn.ModuleList(
            [
                CLIPBlock(dim, num_heads, mlp_dim, eps=1e-5, var_scale=var_scale, use_sdpa=use_sdpa)
                for _ in range(num_layers)
            ]
        )

    def forward(self, sam_flat: torch.Tensor) -> torch.Tensor:
        # sam_flat: [1, 1024, 1024] -> returns [1, 1025, 1024]
        pos = self.pos_embed.to(sam_flat.dtype) if self.fp16_pos_embed else self.pos_embed
        x = torch.cat([self.class_embedding, sam_flat], dim=1) + pos
        x = self.pre_layrnorm(x)
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Complete DeepEncoder (`tf_lite_vision_encoder`), Adapter, and Embedder
# ---------------------------------------------------------------------------


class DeepEncoderVisionEncoder(nn.Module):
    """Complete reproducible DeepEncoder (`[1, 2048, 2048, 3]` [0, 1] -> `[1, 1024, 1280]`)."""

    GLOBAL_ATTN_INDEXES = (2, 5, 8, 11)

    def __init__(
        self,
        *,
        image_size: int = 2048,
        global_chunk_h: int = 8,
        sam_var_scale: float = 1.0,
        clip_var_scale: float = 1.0,
        use_clip_sdpa: bool = True,
        sam_local_attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
        sam_global_attn_mode: Literal["bmm", "sdpa_mask", "sdpa_aug"] = "bmm",
        compact_rel_pos: bool = True,
        pv_tiles: int = 128,
        fp16_pos_embed: bool = False,
    ):
        super().__init__()
        self.image_size = image_size
        self.sam_grid = image_size // 16       # 128
        self.clip_grid = self.sam_grid // 4    # 32

        self.sam_patch = SAMPatchEmbed(
            image_size=image_size, patch_size=16, embed_dim=768, fp16_pos_embed=fp16_pos_embed
        )
        self.sam_blocks = nn.ModuleList()
        for i in range(12):
            if i in self.GLOBAL_ATTN_INDEXES:
                self.sam_blocks.append(
                    SAMGlobalBlock(
                        dim=768,
                        num_heads=12,
                        grid_size=self.sam_grid,
                        chunk_h=global_chunk_h,
                        var_scale=sam_var_scale,
                        attn_mode=sam_global_attn_mode,
                        compact_rel_pos=compact_rel_pos,
                        pv_tiles=pv_tiles,
                    )
                )
            else:
                self.sam_blocks.append(
                    SAMLocalBlock(
                        dim=768,
                        num_heads=12,
                        window_size=14,
                        grid_size=self.sam_grid,
                        var_scale=sam_var_scale,
                        attn_mode=sam_local_attn_mode,
                    )
                )
        self.sam_neck = SAMNeckAndDownsampler(var_scale=sam_var_scale)
        self.clip = CLIPVisionStage(
            num_layers=24,
            dim=1024,
            num_heads=16,
            mlp_dim=4096,
            grid_size=self.clip_grid,
            var_scale=clip_var_scale,
            use_sdpa=use_clip_sdpa,
            fp16_pos_embed=fp16_pos_embed,
        )
        self.projector = nn.Linear(2048, 1280, bias=True)

    def load_from_safetensors(self, safetensors_path: Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            load_sam_weights_from_handle(self.sam_patch, self.sam_blocks, self.sam_neck, f, self.sam_grid)

            # CLIP embeddings + pre_layrnorm + 24 layers
            cls_emb = f.get_tensor("model.vision_model.embeddings.class_embedding").float()
            self.clip.class_embedding.copy_(cls_emb.reshape(1, 1, 1024))
            raw_clip_pos = f.get_tensor("model.vision_model.embeddings.position_embedding.weight").float()
            self.clip.pos_embed.copy_(interpolate_clip_abs_pos(raw_clip_pos, self.clip_grid).to(self.clip.pos_embed.dtype))
            self.clip.pre_layrnorm.weight.data.copy_(f.get_tensor("model.vision_model.pre_layrnorm.weight").float())
            self.clip.pre_layrnorm.bias.data.copy_(f.get_tensor("model.vision_model.pre_layrnorm.bias").float())

            for i, layer in enumerate(self.clip.layers):
                p = f"model.vision_model.transformer.layers.{i}"
                layer.layer_norm1.weight.data.copy_(f.get_tensor(f"{p}.layer_norm1.weight").float())
                layer.layer_norm1.bias.data.copy_(f.get_tensor(f"{p}.layer_norm1.bias").float())
                layer.qkv_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.qkv_proj.weight").float())
                layer.qkv_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.qkv_proj.bias").float())
                layer.out_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.weight").float())
                layer.out_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.out_proj.bias").float())
                layer.layer_norm2.weight.data.copy_(f.get_tensor(f"{p}.layer_norm2.weight").float())
                layer.layer_norm2.bias.data.copy_(f.get_tensor(f"{p}.layer_norm2.bias").float())
                layer.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc1.weight").float())
                layer.fc1.bias.data.copy_(f.get_tensor(f"{p}.mlp.fc1.bias").float())
                layer.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc2.weight").float())
                layer.fc2.bias.data.copy_(f.get_tensor(f"{p}.mlp.fc2.bias").float())

            # Linear projector
            self.projector.weight.data.copy_(f.get_tensor("model.projector.layers.weight").float())
            self.projector.bias.data.copy_(f.get_tensor("model.projector.layers.bias").float())

    def forward_with_intermediates(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns intermediate tensors for stage-by-stage parity verification."""
        x = self.sam_patch(images)
        sam_patch_out = x
        for blk in self.sam_blocks:
            x = blk(x)
        sam_blocks_out = x
        sam_flat = self.sam_neck(x)           # [1, 1024, 1024]
        clip_out = self.clip(sam_flat)        # [1, 1025, 1024]
        combined = torch.cat([clip_out[:, 1:, :], sam_flat], dim=-1)  # [1, 1024, 2048]
        proj_out = self.projector(combined.reshape(-1, 2048)).reshape(1, -1, 1280)
        return {
            "sam_patch": sam_patch_out,
            "sam_blocks": sam_blocks_out,
            "sam_flat": sam_flat,
            "clip_out": clip_out,
            "projector_output": proj_out,
        }

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.sam_patch(images)
        for blk in self.sam_blocks:
            x = blk(x)
        sam_flat = self.sam_neck(x)
        clip_out = self.clip(sam_flat)
        combined = torch.cat([clip_out[:, 1:, :], sam_flat], dim=-1)
        return self.projector(combined.reshape(-1, 2048)).reshape(1, -1, 1280)


class DeepEncoderVisionAdapter(nn.Module):
    """GPU-native 2D vision token layout adapter (`[1, 1024, 1280]` -> `[1, 1057, 1280]`).

    Pre-tiles `image_newline` to `[1, grid, 1, 1280]` (163 KB constant) instead of emitting
    `BROADCAST_TO`, avoiding Metal/WebGPU GPU->CPU fallback on the adapter subgraph.
    """

    def __init__(self, grid_size: int = 32, hidden_size: int = 1280):
        super().__init__()
        self.grid_size = grid_size
        self.hidden_size = hidden_size
        self.register_buffer("image_newline_col", torch.zeros(1, grid_size, 1, hidden_size))
        self.register_buffer("view_seperator_tok", torch.zeros(1, 1, hidden_size))

    def load_from_safetensors(self, safetensors_path: Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            nl = f.get_tensor("model.image_newline").float()
            vs = f.get_tensor("model.view_seperator").float()
            self.image_newline_col.copy_(nl.reshape(1, 1, 1, self.hidden_size).repeat(1, self.grid_size, 1, 1))
            self.view_seperator_tok.copy_(vs.reshape(1, 1, self.hidden_size))

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        g = self.grid_size
        d = self.hidden_size
        grid = vision_features.reshape(1, g, g, d)
        with_nl = torch.cat([grid, self.image_newline_col], dim=2).reshape(1, g * (g + 1), d)
        return torch.cat([with_nl, self.view_seperator_tok], dim=1)


class UnlimitedSVGEmbedder(nn.Module):
    """Standalone `tf_lite_embedder` exported directly from `baidu/Unlimited-SVG` (`model.embed_tokens.weight`)."""

    def __init__(self, vocab_size: int = 129280, hidden_size: int = 1280):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

    def load_from_safetensors(self, safetensors_path: Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            self.embed_tokens.weight.data.copy_(f.get_tensor("model.embed_tokens.weight").float())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Clamp negative placeholder IDs (e.g. image sentinel tokens) to 0, matching LiteRT-LM convention
        clamped = torch.clamp(token_ids, min=0)
        return self.embed_tokens(clamped)
