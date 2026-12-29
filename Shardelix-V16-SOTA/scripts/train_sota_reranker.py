#!/usr/bin/env python3
"""Train SOTA CrossAttentionSeamNet V2 Edge Reranker and export to ONNX for Shardelix-Hybrid.

Multi-domain self-supervised training across natural 2K images (DIV2K), ancient
frescoes (DAFNE), and document scans (LSU Dev):
  - Simulates 3 physical domains:
      (1) Natural & Jigsaw grids (clean + sensor noise + JPEG)
      (2) DAFNE frescoes / physical scans (asymmetric 0-3px edge erosion, lighting/tint shift, blur)
      (3) Document thin strips (tall aspect ratios where sparse text strokes cross white paper)
  - Mines adjacent-neighborhood hard negatives (1-3 cells away in same paragraph/sky/fresco).
  - Trains CrossAttentionSeamNet V2:
      * Explicit ONNX-embedded Multi-Depth Seam Physics branch (0px, 1px MGC, 4px LS, 6px erosion-bridging LS, along-seam stroke derivative correlation)
      * Siamese 2D ConvNeXt (dim=128) with learned depth projection (1x6 kernel)
      * 1D Learnable Positional Encoding + 2-layer Bidirectional Cross-Attention + Aligned Conv1D interaction
      * Exact mathematical symmetry: score(A, B) == score(B, A)
  - Uses AMP FP16 + Exponential Moving Average (EMA) + Focal Label-Smoothed BCE Loss.
  - Exports `weights/sota_reranker.onnx` matching `ONNXEdgeReranker` `(B, 6, 32, 12) -> (B, 1)`.
"""
from __future__ import annotations

import argparse
import copy
import io
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _extract_strip(arr: np.ndarray, side: int, band: int = 12) -> np.ndarray:
    """Exact same clockwise strip convention as shardelix.hybrid.reranker."""
    if side == 0:
        z = arr.transpose(1, 0, 2)
    elif side == 1:
        z = arr[:, ::-1]
    elif side == 2:
        z = arr[::-1, ::-1].transpose(1, 0, 2)
    else:
        z = arr[::-1]
    d = min(band, z.shape[1])
    s = z[:, :d, :]
    if d < band:
        s = np.concatenate([s, np.repeat(s[:, -1:, :], band - d, axis=1)], axis=1)
    return np.ascontiguousarray(s)


def _resize_strip(s: np.ndarray, target_len: int = 32) -> np.ndarray:
    if s.shape[0] == target_len:
        return s.astype(np.float32, copy=False)
    idx = np.linspace(0.0, s.shape[0] - 1, target_len, dtype=np.float32)
    i0 = np.floor(idx).astype(np.int32)
    i1 = np.minimum(i0 + 1, s.shape[0] - 1)
    w = (idx - i0)[:, None, None]
    return (s[i0] * (1.0 - w) + s[i1] * w).astype(np.float32, copy=False)


def _degrade_crop(arr_u8: np.ndarray, rng: np.random.Generator, clean_prob: float = 0.25) -> np.ndarray:
    if rng.random() < clean_prob:
        return arr_u8.astype(np.float32) * (1.0 / 255.0)
    im = None
    # Slight optical blur (15% chance - scan / out-of-focus)
    if rng.random() < 0.15:
        im = Image.fromarray(arr_u8).filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.1))))
    # JPEG block artifacts (40% chance)
    if rng.random() < 0.40:
        if im is None:
            im = Image.fromarray(arr_u8)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(rng.integers(28, 93)))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    if im is not None:
        return np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    return arr_u8.astype(np.float32) * (1.0 / 255.0)


def _degrade_strip_pair(
    sa: np.ndarray,
    sb: np.ndarray,
    rng: np.random.Generator,
    fresco_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    # Subtle independent per-fragment exposure/tint shift on physical scans & frescoes
    if fresco_mode and rng.random() < 0.55:
        gain_a = rng.uniform(0.965, 1.035, size=(1, 1, 3)).astype(np.float32)
        gain_b = rng.uniform(0.965, 1.035, size=(1, 1, 3)).astype(np.float32)
        bias_a = rng.uniform(-0.02, 0.02, size=(1, 1, 3)).astype(np.float32)
        bias_b = rng.uniform(-0.02, 0.02, size=(1, 1, 3)).astype(np.float32)
        sa = np.clip(sa * gain_a + bias_a, 0.0, 1.0)
        sb = np.clip(sb * gain_b + bias_b, 0.0, 1.0)
    # Sensor Gaussian noise sigma in [2, 38] (70% chance)
    if rng.random() < 0.70:
        sigma = float(rng.uniform(2.0, 38.0)) / 255.0
        sa = np.clip(sa + rng.normal(0.0, sigma, size=sa.shape).astype(np.float32), 0.0, 1.0)
        sb = np.clip(sb + rng.normal(0.0, sigma, size=sb.shape).astype(np.float32), 0.0, 1.0)
    return sa, sb


def build_training_components():
    """Import PyTorch lazily so syntax/CLI checks work anywhere."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    class SelfSupervisedSeamDataset(Dataset):
        """Multi-domain self-supervised dataset (Natural + Fresco/DAFNE + Document Strips)."""

        def __init__(
            self,
            image_paths: List[Path],
            samples_per_epoch: int = 30000,
            strip_len: int = 32,
            band: int = 12,
            cell_range: Tuple[int, int] = (24, 68),
            preload: bool = True,
            deterministic_seed: Optional[int] = None,
        ) -> None:
            self.paths = image_paths
            self.samples_per_epoch = samples_per_epoch
            self.strip_len = strip_len
            self.band = band
            self.cell_range = cell_range
            self.deterministic_seed = deterministic_seed
            self._cache: List[np.ndarray] = []
            if preload and len(image_paths) <= 300:
                for p in image_paths:
                    with Image.open(p) as im:
                        self._cache.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())

        def __len__(self) -> int:
            return self.samples_per_epoch

        def _load_array(self, idx: int) -> np.ndarray:
            if self._cache:
                return self._cache[idx]
            with Image.open(self.paths[idx]) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

        def _sample_grid_strips(self, img_idx: int, rng: np.random.Generator):
            full = self._load_array(img_idx)
            h, w = full.shape[:2]
            mode_roll = rng.random()
            # Mode 1 (25%): Document / elongated strip cuts
            if mode_roll < 0.25:
                cell_h = int(rng.integers(64, 180))
                cell_w = int(rng.integers(18, 48))
                rows = max(2, min(3, h // max(1, cell_h)))
                cols = max(3, min(6, w // max(1, cell_w)))
                fresco_mode = False
            # Mode 2 (35%): DAFNE fresco / physical eroded scan cuts
            elif mode_roll < 0.60:
                cell_h = int(rng.integers(32, 84))
                cell_w = int(rng.integers(32, 84))
                rows = max(2, min(4, h // max(1, cell_h)))
                cols = max(2, min(4, w // max(1, cell_w)))
                fresco_mode = True
            # Mode 3 (40%): Standard square jigsaw/grid tiles (e.g. 28x28 Cho 432 up to 64x64)
            else:
                cell_h = cell_w = int(rng.integers(self.cell_range[0], self.cell_range[1] + 1))
                rows = max(2, min(4, h // max(1, cell_h)))
                cols = max(2, min(4, w // max(1, cell_w)))
                fresco_mode = False

            crop_h, crop_w = rows * cell_h, cols * cell_w
            if h < crop_h or w < crop_w:
                im = Image.fromarray(full).resize((max(w, crop_w), max(h, crop_h)), Image.Resampling.BICUBIC)
                crop_u8 = np.asarray(im, dtype=np.uint8)[:crop_h, :crop_w]
            else:
                y0 = int(rng.integers(0, max(1, h - crop_h + 1)))
                x0 = int(rng.integers(0, max(1, w - crop_w + 1)))
                crop_u8 = full[y0 : y0 + crop_h, x0 : x0 + crop_w]

            arr = _degrade_crop(crop_u8, rng, clean_prob=0.15 if fresco_mode else 0.30)
            tiles = []
            for r in range(rows):
                for c in range(cols):
                    patch = arr[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
                    # Asymmetric per-piece boundary erosion (0..3 px on fresco/scan, 0..1 px otherwise)
                    if fresco_mode:
                        er = int(rng.choice([0, 0, 1, 1, 2, 2, 3]))
                    else:
                        er = int(rng.choice([0, 0, 0, 0, 1]))
                    if er > 0 and min(patch.shape[:2]) > 2 * er + 6:
                        patch = patch[er:-er, er:-er]
                    tiles.append(patch)
            return tiles, rows, cols, fresco_mode

        def __getitem__(self, idx: int):
            seed = (self.deterministic_seed + idx * 7919) if self.deterministic_seed is not None else (idx + random.randint(0, 10**8))
            rng = np.random.default_rng(seed)
            img_idx = int(rng.integers(0, len(self.paths)))
            tiles, rows, cols, fresco_mode = self._sample_grid_strips(img_idx, rng)
            r = int(rng.integers(0, rows))
            c = int(rng.integers(0, cols))
            horizontal = bool(rng.integers(0, 2))
            if horizontal and c + 1 < cols:
                u, v = r * cols + c, r * cols + (c + 1)
                side_a, side_b = 1, 3
            elif r + 1 < rows:
                u, v = r * cols + c, (r + 1) * cols + c
                side_a, side_b = 2, 0
            elif c + 1 < cols:
                u, v = r * cols + c, r * cols + (c + 1)
                side_a, side_b = 1, 3
            else:
                u, v = 0, 1
                side_a, side_b = 1, 3

            sa = _resize_strip(_extract_strip(tiles[u], side_a, self.band), self.strip_len)
            sb_pos = _resize_strip(_extract_strip(tiles[v], side_b, self.band), self.strip_len)[::-1]

            is_pos = bool(rng.random() < 0.5)
            if is_pos:
                sb = sb_pos
                label = 1.0
            else:
                neg_roll = rng.random()
                # Hardest negative (45%): parallel seam in same local neighborhood (e.g. next column/row!)
                if neg_roll < 0.45 and len(tiles) > 2:
                    cands = [k for k in range(len(tiles)) if k not in (u, v)]
                    neg_idx = int(cands[int(rng.integers(0, len(cands)))])
                    sb = _resize_strip(_extract_strip(tiles[neg_idx], side_b, self.band), self.strip_len)[::-1]
                # Medium-hard negative (35%): same image, arbitrary piece & rotated side
                elif neg_roll < 0.80 and len(tiles) > 2:
                    cands = [k for k in range(len(tiles)) if k not in (u, v)]
                    neg_idx = int(cands[int(rng.integers(0, len(cands)))])
                    neg_side = int(rng.integers(0, 4))
                    sb = _resize_strip(_extract_strip(tiles[neg_idx], neg_side, self.band), self.strip_len)[::-1]
                # Cross-image negative (20%)
                else:
                    other_idx = int(rng.integers(0, len(self.paths)))
                    otiles, _, _, _ = self._sample_grid_strips(other_idx, rng)
                    sb = _resize_strip(_extract_strip(otiles[0], int(rng.integers(0, 4)), self.band), self.strip_len)[::-1]
                label = 0.0

            sa, sb = _degrade_strip_pair(sa, sb, rng, fresco_mode=fresco_mode)

            # Random flip along seam direction & random A<->B swap (enforces symmetry)
            if rng.random() < 0.5:
                sa = sa[::-1].copy()
                sb = sb[::-1].copy()
            if rng.random() < 0.5:
                sa, sb = sb.copy(), sa.copy()
            pair = np.concatenate([sa.transpose(2, 0, 1), sb.transpose(2, 0, 1)], axis=0).astype(np.float32)
            return torch.from_numpy(pair), torch.tensor([label], dtype=torch.float32)

    class ConvNeXtBlock2d(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
            self.norm = nn.GroupNorm(8, dim)
            self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
            self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw(x)
            h = self.norm(h)
            h = F.gelu(self.pw1(h))
            h = self.pw2(h)
            return x + h

    class CrossAttentionBlock1d(nn.Module):
        """Symmetric Pre-Norm Bidirectional Cross-Attention + FFN block."""

        def __init__(self, dim: int, heads: int = 4) -> None:
            super().__init__()
            self.norm_q = nn.LayerNorm(dim)
            self.norm_kv = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.norm_ffn = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward_pair(self, fa: torch.Tensor, fb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            qa, qb = self.norm_q(fa), self.norm_q(fb)
            kva, kvb = self.norm_kv(fa), self.norm_kv(fb)
            ca, _ = self.attn(qa, kvb, kvb, need_weights=False)
            cb, _ = self.attn(qb, kva, kva, need_weights=False)
            fa = fa + ca
            fb = fb + cb
            fa = fa + self.ffn(self.norm_ffn(fa))
            fb = fb + self.ffn(self.norm_ffn(fb))
            return fa, fb

    class CrossAttentionSeamNet(nn.Module):
        """SOTA V2 Physics-Guided Siamese ConvNeXt + Positional Bidirectional Cross-Attention.

        Input:  (B, 6, 32, 12) concatenated [strip_A, reversed_strip_B] in [0, 1]
        Output: (B, 1) adjacency logit (1-to-1 drop-in compatible with ONNXEdgeReranker)
        """

        def __init__(self, dim: int = 128, heads: int = 4) -> None:
            super().__init__()
            # 9 channels per side: RGB(3) + Opponent(3) + Depth-Gradient(3)
            self.stem = nn.Sequential(
                nn.Conv2d(9, dim // 2, kernel_size=3, padding=1),
                nn.GroupNorm(4, dim // 2),
                nn.GELU(),
                nn.Conv2d(dim // 2, dim, kernel_size=3, stride=(2, 2), padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(
                ConvNeXtBlock2d(dim),
                ConvNeXtBlock2d(dim),
                ConvNeXtBlock2d(dim),
                ConvNeXtBlock2d(dim),
            )
            # Learned depth weighting across the 6 downsampled depth columns (prioritizes boundary vs interior)
            self.depth_proj = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=(1, 6), groups=dim),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size=1),
            )
            self.pos_emb = nn.Parameter(torch.zeros(1, 16, dim))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)

            self.xattn1 = CrossAttentionBlock1d(dim, heads)
            self.xattn2 = CrossAttentionBlock1d(dim, heads)

            # Aligned pointwise seam comparison conv across the 16 spatial positions
            self.align_conv = nn.Sequential(
                nn.Conv1d(dim * 3, dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
            )

            # Full-resolution (L=32) explicit seam-physics 1D branch (18 symmetric channels)
            self.phys_net = nn.Sequential(
                nn.Conv1d(18, dim // 2, kernel_size=3, padding=1),
                nn.GroupNorm(4, dim // 2),
                nn.GELU(),
                nn.Conv1d(dim // 2, dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
            )

            self.head = nn.Sequential(
                nn.Linear(dim * 6, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(dim * 2, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, 1),
            )

        @staticmethod
        def _to_opponent(rgb: torch.Tensor) -> torch.Tensor:
            r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            rg = 0.5 * (r - g)
            by = 0.5 * (0.5 * (r + g) - b)
            return torch.cat([y, rg, by], dim=1)

        def _enrich_side(self, rgb: torch.Tensor, opp: torch.Tensor) -> torch.Tensor:
            # Perpendicular inward gradient (suppresses constant lighting offset)
            dx = opp - torch.cat([opp[:, :, :, 1:], opp[:, :, :, -1:]], dim=-1)
            return torch.cat([rgb, opp, dx], dim=1)

        def _seam_physics(self, oa: torch.Tensor, ob: torch.Tensor) -> torch.Tensor:
            # oa, ob: (B, 3, 32, 12) in opponent space; col 0 is exact seam boundary
            # 1. Exact 0-px contact residual
            d0 = torch.abs(oa[:, :, :, 0] - ob[:, :, :, 0])
            # 2. 1-px MGC midpoint extrapolation residual (t = -0.5 from cols 0, 1)
            pa1 = 1.5 * oa[:, :, :, 0] - 0.5 * oa[:, :, :, 1]
            pb1 = 1.5 * ob[:, :, :, 0] - 0.5 * ob[:, :, :, 1]
            d1 = torch.abs(pa1 - pb1)
            # 3. 4-px least-squares extrapolation to t=-0.5 (denoises sigma=24..36 & JPEG)
            pa4 = 0.85 * oa[:, :, :, 0] + 0.45 * oa[:, :, :, 1] + 0.05 * oa[:, :, :, 2] - 0.35 * oa[:, :, :, 3]
            pb4 = 0.85 * ob[:, :, :, 0] + 0.45 * ob[:, :, :, 1] + 0.05 * ob[:, :, :, 2] - 0.35 * ob[:, :, :, 3]
            d4 = torch.abs(pa4 - pb4)
            # 4. Erosion-bridging extrapolation from cols 2..5 to t=-0.5 (survives 1-3px DAFNE rim erosion!)
            pa_er = 1.15 * oa[:, :, :, 2] + 0.45 * oa[:, :, :, 3] - 0.25 * oa[:, :, :, 4] - 0.35 * oa[:, :, :, 5]
            pb_er = 1.15 * ob[:, :, :, 2] + 0.45 * ob[:, :, :, 3] - 0.25 * ob[:, :, :, 4] - 0.35 * ob[:, :, :, 5]
            d_er = torch.abs(pa_er - pb_er)
            # 5. Macro band continuity over 8 px
            d_mac = torch.abs(oa[:, :, :, :8].mean(dim=-1) - ob[:, :, :, :8].mean(dim=-1))
            # 6. Along-seam derivative product (captures text strokes & fresco contours crossing cut)
            near_a = oa[:, :, :, :3].mean(dim=-1)
            near_b = ob[:, :, :, :3].mean(dim=-1)
            dya = near_a[:, :, 1:] - near_a[:, :, :-1]
            dyb = near_b[:, :, 1:] - near_b[:, :, :-1]
            dya = F.pad(dya, (0, 1))
            dyb = F.pad(dyb, (0, 1))
            stroke_corr = dya * dyb
            return torch.cat([d0, d1, d4, d_er, d_mac, stroke_corr], dim=1)  # (B, 18, 32)

        def _encode_side(self, x9: torch.Tensor) -> torch.Tensor:
            # x9: (B, 9, 32, 12) -> (B, dim, 16, 6) -> depth_proj -> (B, dim, 16, 1) -> (B, 16, dim)
            f = self.blocks(self.stem(x9))
            f = self.depth_proj(f).squeeze(-1).transpose(1, 2)
            return f + self.pos_emb

        def forward(self, pair_strips: torch.Tensor) -> torch.Tensor:
            a = pair_strips[:, :3, :, :]
            b = pair_strips[:, 3:, :, :]
            oa = self._to_opponent(a)
            ob = self._to_opponent(b)

            # Branch 1: Full-res L=32 symmetric seam physics
            phys = self.phys_net(self._seam_physics(oa, ob))  # (B, D, 32)
            phys_feat = torch.cat([phys.mean(dim=-1), phys.max(dim=-1).values], dim=-1)  # (B, 2D)

            # Branch 2: Deep 2D ConvNeXt + 2x Positional Bidirectional Cross-Attention
            fa = self._encode_side(self._enrich_side(a, oa))
            fb = self._encode_side(self._enrich_side(b, ob))
            fa, fb = self.xattn1.forward_pair(fa, fb)
            fa, fb = self.xattn2.forward_pair(fa, fb)

            # Pointwise aligned comparison along the 16 seam tokens
            aligned_in = torch.cat([0.5 * (fa + fb), torch.abs(fa - fb), fa * fb], dim=-1).transpose(1, 2)
            aligned = self.align_conv(aligned_in)  # (B, D, 16)
            align_feat = torch.cat([aligned.mean(dim=-1), aligned.max(dim=-1).values], dim=-1)  # (B, 2D)

            # Global symmetric summary
            pa = fa.mean(dim=1)
            pb = fb.mean(dim=1)
            glob_feat = torch.cat([torch.abs(pa - pb), pa * pb], dim=-1)  # (B, 2D)

            feat = torch.cat([phys_feat, align_feat, glob_feat], dim=-1)  # (B, 6D)
            return self.head(feat)

    return SelfSupervisedSeamDataset, CrossAttentionSeamNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Shardelix SOTA V2 Cross-Attention Edge Reranker")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of training images (recursive)")
    parser.add_argument("--val-dir", type=Path, default=None, help="Optional folder of validation images")
    parser.add_argument("--val-samples", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples-per-epoch", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--export-onnx", type=Path, default=Path("weights/sota_reranker.onnx"))
    parser.add_argument("--save-pt", type=Path, default=Path("weights/sota_reranker_best.pt"))
    args = parser.parse_args()

    image_paths = sorted(p for p in args.data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if len(image_paths) < 2:
        raise SystemExit(f"Need at least 2 images in {args.data_dir}, found {len(image_paths)}")

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    DatasetCls, ModelCls = build_training_components()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CrossAttentionSeamNet V2 (dim={args.dim}) on {device} | {len(image_paths)} source images", flush=True)

    ds = DatasetCls(image_paths, samples_per_epoch=args.samples_per_epoch)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"))

    val_loader = None
    if args.val_dir is not None:
        val_paths = sorted(p for p in args.val_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if val_paths:
            # Deterministic validation pairs across epochs for jitter-free model selection!
            val_ds = DatasetCls(val_paths, samples_per_epoch=args.val_samples, deterministic_seed=20261229)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
            print(f"Validation on {len(val_paths)} unseen images ({args.val_samples} fixed deterministic pairs)", flush=True)

    model = ModelCls(dim=args.dim).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best_val_loss = float("inf")
    best_state = None

    def focal_smooth_loss(logits: torch.Tensor, y: torch.Tensor, smooth: float = 0.01) -> torch.Tensor:
        y_sm = y * (1.0 - smooth) + 0.5 * smooth
        bce = F.binary_cross_entropy_with_logits(logits, y_sm, reduction="none")
        p = torch.sigmoid(logits)
        pt = y * p + (1.0 - y) * (1.0 - p)
        return (((1.0 - pt) ** 1.5) * bce).mean()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = tot_acc = n_batches = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(x)
                loss = focal_smooth_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                    ep_p.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                acc = ((torch.sigmoid(logits) >= 0.5).float() == y).float().mean().item()
            tot_loss += loss.item()
            tot_acc += acc
            n_batches += 1
        sched.step()

        msg = f"Epoch {ep:02d}/{args.epochs} | loss={tot_loss/max(1,n_batches):.4f} | acc={100*tot_acc/max(1,n_batches):.2f}% | lr={sched.get_last_lr()[0]:.2e}"
        if val_loader is not None:
            eval_net = ema_model if ep >= 4 else model
            eval_net.eval()
            v_loss = v_acc = v_n = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        logits = eval_net(x)
                        loss = focal_smooth_loss(logits, y, smooth=0.0)
                    v_loss += loss.item()
                    v_acc += ((torch.sigmoid(logits) >= 0.5).float() == y).float().mean().item()
                    v_n += 1
            mean_vloss = v_loss / max(1, v_n)
            mean_vacc = 100 * v_acc / max(1, v_n)
            msg += f" | val_loss={mean_vloss:.4f} | val_acc={mean_vacc:.2f}%"
            if mean_vloss < best_val_loss:
                best_val_loss = mean_vloss
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                msg += " [BEST]"
        print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best EMA checkpoint (val_loss={best_val_loss:.4f})", flush=True)

    if args.save_pt is not None:
        args.save_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save_pt)
        print(f"Saved PyTorch weights -> {args.save_pt}", flush=True)

    args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    # Verify exact symmetry before exporting
    with torch.no_grad():
        t_a = torch.rand(2, 3, 32, 12)
        t_b = torch.rand(2, 3, 32, 12)
        sym_err = float((model(torch.cat([t_a, t_b], dim=1)) - model(torch.cat([t_b, t_a], dim=1))).abs().max())
        print(f"Symmetry check max |score(A,B) - score(B,A)| = {sym_err:.2e}", flush=True)
    dummy = torch.randn(2, 6, 32, 12)
    torch.onnx.export(
        model,
        dummy,
        str(args.export_onnx),
        input_names=["pair_strips"],
        output_names=["logits"],
        dynamic_axes={"pair_strips": {0: "B"}, "logits": {0: "B"}},
        opset_version=17,
    )
    print(f"Exported SOTA V2 ONNX reranker -> {args.export_onnx}", flush=True)


if __name__ == "__main__":
    main()
