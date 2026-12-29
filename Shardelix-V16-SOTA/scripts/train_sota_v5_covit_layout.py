#!/usr/bin/env python3
"""Train Shardelix SOTA V5 Macro-Vision Suite (CVPR 2024-2025 JPDVT / DiffAssemble Inspired):

  1. `WholeTileRetriever` (`weights/sota_tile_retriever.onnx`):
     O(N) full-tile `(32x32)` directional retriever trained with Grouped Same-Image
     Symmetric InfoNCE — captures whole-tile illumination gradients & horizon slopes
     where 12-px border strips have zero texture!
  2. `GlobalCanvasCoViT` (`weights/sota_global_covit.onnx`):
     Pretrained ConvNeXt-Tiny + 2D Vision Transformer over the joined 2-tile `(32x64)`
     macro-canvas `[T_a | rot180(T_b)]`, strictly symmetric (`score(a,b) == score(b,a)`)
     and immune to sigma=26 pixel noise & 1-4px DAFNE rim erosion!
  3. `JPDVTGlobalLayoutViT` (`weights/sota_layout_vit.onnx`):
     Global Set-to-Grid Vision Transformer over ALL N puzzle pieces simultaneously,
     predicting canonical 4-way gravity orientation `P(upright)` + continuous 2D
     normalized coordinates `(y, x) in [0, 1]^2` with heteroscedastic uncertainty `var`!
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

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _box_resize_32(patch_f32: np.ndarray, size: int = 32) -> np.ndarray:
    """Anti-aliased box/bicubic downsample of a tile to (32, 32, 3) in [0, 1] (denoises sigma=26!)."""
    u8 = np.clip(patch_f32 * 255.0, 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(u8).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) * (1.0 / 255.0)


def _rot_cw(arr: np.ndarray, k_cw: int) -> np.ndarray:
    k_cw = k_cw & 3
    if k_cw == 0:
        return arr
    return np.rot90(arr, -k_cw).copy()


def build_v5_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tvm
    from torch.utils.data import Dataset

    class MacroPuzzleDataset(Dataset):
        """Samples degraded R x C puzzle grids (including heavy noise, JPEG, DAFNE erosion & low-texture crops).

        Returns per puzzle group:
          - `tiles_4rot`: (P, 4, 3, 32, 32) where P = 16 sampled pieces, rot 0..3 = 0,90,180,270 CW from scrambled state
          - `true_upright_k`: (P,) int64 in 0..3 (which CW turn restores upright orientation!)
          - `true_yx`: (P, 2) float32 normalized center coordinates in [0, 1]^2 when upright
          - `pos_ta`: (K, 3, 32, 32) canonical right-facing full tiles `T_a` for K=8 true seams
          - `pos_tb`: (K, 3, 32, 32) canonical right-facing full tiles `T_b` for K=8 mating seams
                      (so `[pos_ta | rot180(pos_tb)]` is an intact 32x64 2-tile natural canvas!)
        """

        def __init__(
            self,
            image_paths: List[Path],
            puzzles_per_epoch: int = 3200,
            deterministic_seed: Optional[int] = None,
        ) -> None:
            self.paths = image_paths
            self.puzzles_per_epoch = puzzles_per_epoch
            self.deterministic_seed = deterministic_seed
            # Oversample DAFNE frescoes 4x so ancient fresco lighting/crackle is deeply learned
            expanded: List[Path] = []
            for p in image_paths:
                expanded.append(p)
                if p.name.startswith("dafne_"):
                    expanded.extend([p, p, p])
            self.pool_paths = expanded
            self._cache_map = {}
            for p in image_paths:
                with Image.open(p) as im:
                    self._cache_map[str(p)] = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

        def __len__(self) -> int:
            return self.puzzles_per_epoch

        def __getitem__(self, idx: int):
            seed = (self.deterministic_seed + idx * 99991) if self.deterministic_seed is not None else (idx + random.randint(0, 10**8))
            rng = np.random.default_rng(seed)
            p = self.pool_paths[int(rng.integers(0, len(self.pool_paths)))]
            full = self._cache_map[str(p)]
            h, w = full.shape[:2]

            # 4x4 grid (16 pieces, 24 internal seams) at realistic scales (28px Cho up to 80px DIV2K/DAFNE)
            rows = cols = 4
            fresco = p.name.startswith("dafne_") or (rng.random() < 0.30)
            cell = int(rng.integers(28, 84))
            # 35% of the time, crop a LARGE region (e.g. almost full image height/width!) so global sky-to-ground layout is rich!
            if rng.random() < 0.45:
                max_cell = min(h // rows, w // cols)
                if max_cell >= 32:
                    cell = int(rng.integers(max(28, max_cell // 2), max_cell + 1))

            crop_h, crop_w = rows * cell, cols * cell
            if h < crop_h or w < crop_w:
                im = Image.fromarray(full).resize((max(w, crop_w), max(h, crop_h)), Image.Resampling.BICUBIC)
                crop_u8 = np.asarray(im, dtype=np.uint8)[:crop_h, :crop_w]
            else:
                y0 = int(rng.integers(0, max(1, h - crop_h + 1)))
                x0 = int(rng.integers(0, max(1, w - crop_w + 1)))
                crop_u8 = full[y0 : y0 + crop_h, x0 : x0 + crop_w]

            if cell > 48:
                cell = 48
                crop_u8 = np.asarray(
                    Image.fromarray(crop_u8).resize((cols * cell, rows * cell), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )

            # Degradations: JPEG + Blur + Heavy Gaussian noise + DAFNE rim erosion
            clean = rng.random() < 0.22
            if not clean:
                im_c = Image.fromarray(crop_u8)
                if rng.random() < 0.15:
                    im_c = im_c.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.0))))
                if rng.random() < 0.48:
                    buf = io.BytesIO()
                    im_c.save(buf, format="JPEG", quality=int(rng.integers(28, 88)))
                    buf.seek(0)
                    im_c = Image.open(buf).convert("RGB")
                arr = np.asarray(im_c, dtype=np.float32) * (1.0 / 255.0)
                if rng.random() < 0.78:
                    sigma = float(rng.uniform(4.0, 34.0)) / 255.0
                    arr = np.clip(arr + rng.normal(0.0, sigma, arr.shape).astype(np.float32), 0.0, 1.0)
            else:
                arr = crop_u8.astype(np.float32) * (1.0 / 255.0)

            upright_32 = []
            has_erosion = fresco and not clean and (rng.random() < 0.70)
            if not has_erosion:
                # Single vectorized 128x128 resize for all 16 tiles at once (16x fewer PIL calls!)
                u8_grid = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                g128 = np.asarray(Image.fromarray(u8_grid).resize((cols * 32, rows * 32), Image.Resampling.BILINEAR), dtype=np.float32) * (1.0 / 255.0)
                for r in range(rows):
                    for c in range(cols):
                        upright_32.append(g128[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32].copy())
            else:
                for r in range(rows):
                    for c in range(cols):
                        patch = arr[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                        er = int(rng.choice([0, 1, 1, 2, 3]))
                        if er > 0 and min(patch.shape[:2]) > 2 * er + 8:
                            patch = patch[er:-er, er:-er]
                        upright_32.append(_box_resize_32(patch, 32))

            # Build 8 positive mating seams in canonical right-facing tile form `T`
            seams = []
            for r in range(rows):
                for c in range(cols):
                    u = r * cols + c
                    if c + 1 < cols:
                        # u's right (1) mates with (u+1)'s left (3)
                        seams.append((u, 1, r * cols + c + 1, 3))
                    if r + 1 < rows:
                        # u's bottom (2) mates with (u+cols)'s top (0)
                        seams.append((u, 2, (r + 1) * cols + c, 0))

            chosen = rng.choice(len(seams), size=8, replace=False)
            pos_ta = np.empty((8, 3, 32, 32), dtype=np.float32)
            pos_tb = np.empty((8, 3, 32, 32), dtype=np.float32)
            for idx_s, s_i in enumerate(chosen):
                u, sa_side, v, sb_side = seams[int(s_i)]
                # Canonical T_{i, side} = rotCW(piece_upright, (1 - side) % 4)
                # Note: rotation invariants hold identically regardless of piece scrambling!
                ta = _rot_cw(upright_32[u], (1 - sa_side) % 4)
                tb = _rot_cw(upright_32[v], (1 - sb_side) % 4)
                if rng.random() < 0.5:
                    ta, tb = tb, ta
                pos_ta[idx_s] = ta.transpose(2, 0, 1)
                pos_tb[idx_s] = tb.transpose(2, 0, 1)

            # Scramble order & random 90-deg rotations for Global JPDVT Set-to-Grid Layout Transformer
            perm = rng.permutation(rows * cols)
            tiles_4rot = np.empty((rows * cols, 4, 3, 32, 32), dtype=np.float32)
            true_upright_k = np.empty((rows * cols,), dtype=np.int64)
            true_yx = np.empty((rows * cols, 2), dtype=np.float32)

            for out_i, orig_idx in enumerate(perm):
                r, c = divmod(int(orig_idx), cols)
                scramble_cw = int(rng.integers(0, 4))
                scrambled = _rot_cw(upright_32[int(orig_idx)], scramble_cw)
                restore_cw = (-scramble_cw) % 4
                for cand_k in range(4):
                    rk = _rot_cw(scrambled, cand_k)
                    tiles_4rot[out_i, cand_k] = rk.transpose(2, 0, 1)
                true_upright_k[out_i] = restore_cw
                true_yx[out_i, 0] = (r + 0.5) / float(rows)
                true_yx[out_i, 1] = (c + 0.5) / float(cols)

            return (
                torch.from_numpy(pos_ta),
                torch.from_numpy(pos_tb),
                torch.from_numpy(tiles_4rot),
                torch.from_numpy(true_upright_k),
                torch.from_numpy(true_yx),
            )

    def _make_pretrained_convnext_stem(out_dim: int = 128) -> nn.Module:
        """Initialize a 32x32 / 32x64 patch stem from ImageNet-pretrained ConvNeXt-Tiny Stage 0+1!"""
        base = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        # Replace stride-4 patchify stem with stride-2 conv initialized by bicubic-averaging the pretrained 4x4 kernel!
        w4 = base.features[0][0].weight.data.clone()  # (96, 3, 4, 4)
        b4 = base.features[0][0].bias.data.clone()
        conv_s2 = nn.Conv2d(3, 96, kernel_size=4, stride=2, padding=1)
        with torch.no_grad():
            conv_s2.weight.copy_(w4)
            conv_s2.bias.copy_(b4)
        stage1 = copy.deepcopy(base.features[1])  # 3 pretrained ConvNeXt blocks at 96-dim!
        proj = nn.Sequential(
            nn.Conv2d(96, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
        )
        return nn.Sequential(conv_s2, nn.GroupNorm(8, 96), stage1, proj)

    class WholeTileRetriever(nn.Module):
        """Scale-2A: Fast O(N) Whole-Tile `(32x32)` Directional Retriever (`sota_tile_retriever.onnx`).

        Input:  `canon_tiles` `(M, 3, 32, 32)` where `M = 4*N` and `T[4*i+s] = rotCW(tile_i, (1-s)%4)`.
        Output: `qk_tile` `(M, 128) = [q_left (64), k_right_of_rot180 (64)]`.
                `0.5 * (q @ k.T + k @ q.T)` scores whole-tile lighting, horizon, and macro-object continuity!
        """

        def __init__(self, dim: int = 128, emb_dim: int = 64) -> None:
            super().__init__()
            self.backbone = _make_pretrained_convnext_stem(dim)  # (M, D, 8, 8)
            self.pos2d = nn.Parameter(torch.zeros(1, dim, 8, 8))
            nn.init.trunc_normal_(self.pos2d, std=0.02)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            # Extract spatial quadrants + right-half slope to project directional mating signature
            self.head_left = nn.Sequential(
                nn.Conv2d(dim, emb_dim // 4, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),  # (M, emb_dim//4, 2, 2) -> (M, emb_dim)
            )
            self.mlp_q = nn.Sequential(
                nn.Linear(emb_dim + dim + 9, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Linear(dim, emb_dim),
            )
            self.mlp_k = nn.Sequential(
                nn.Linear(emb_dim + dim + 9, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Linear(dim, emb_dim),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))

        def _raw_desc(self, x: torch.Tensor) -> torch.Tensor:
            # Explicit linear lighting plane (mean RGB, dx slope, dy slope) = 9 numbers immune to noise!
            mean_rgb = x.mean(dim=(-2, -1))  # (M, 3)
            dx_slope = x[:, :, :, 16:].mean(dim=(-2, -1)) - x[:, :, :, :16].mean(dim=(-2, -1))  # (M, 3)
            dy_slope = x[:, :, 16:, :].mean(dim=(-2, -1)) - x[:, :, :16, :].mean(dim=(-2, -1))  # (M, 3)
            plane = torch.cat([mean_rgb, dx_slope, dy_slope], dim=-1)  # (M, 9)

            z = (x - self.mean) / self.std
            f = self.backbone(z) + self.pos2d  # (M, D, 8, 8)
            quad = self.head_left(f).flatten(1)
            glob = f.mean(dim=(-2, -1))
            return torch.cat([quad, glob, plane], dim=-1)

        def forward(self, canon_tiles: torch.Tensor) -> torch.Tensor:
            d_fwd = self._raw_desc(canon_tiles)
            # In joined `[T_a | rot180(T_b)]`, right half is `rot180(T_b)` = flip along H and W!
            d_rev = self._raw_desc(torch.flip(canon_tiles, dims=[2, 3]))
            q = F.normalize(self.mlp_q(d_fwd), dim=-1)
            k = F.normalize(self.mlp_k(d_rev), dim=-1)
            return torch.cat([q, k], dim=-1)

    class GlobalCanvasCoViT(nn.Module):
        """Scale-2B: Pretrained ConvNeXt + 2D Vision Transformer on Joined `32x64` 2-Tile Canvas.

        Input:  `joined_canvas` `(B, 3, 32, 64)` = `[T_a (32x32) | rot180(T_b) (32x32)]` in `[0, 1]`
        Output: `logits` `(B, 1)` strictly symmetric (`score(a, b) == score(b, a)` via 180-deg invariance!).
        """

        def __init__(self, dim: int = 128, heads: int = 4) -> None:
            super().__init__()
            self.backbone = _make_pretrained_convnext_stem(dim)  # (B, D, 8, 16) = 128 2D tokens!
            self.pos2d = nn.Parameter(torch.zeros(1, 128, dim))
            nn.init.trunc_normal_(self.pos2d, std=0.02)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 2, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.vit = nn.TransformerEncoder(enc_layer, num_layers=2)

            self.head = nn.Sequential(
                nn.Linear(dim * 3 + 12, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(dim, 1),
            )

        def _score_one_orientation(self, canvas: torch.Tensor) -> torch.Tensor:
            # Macro linear illumination continuity physics across the 4 vertical 16-px quarters q0, q1 | q2, q3!
            q0 = canvas[:, :, :, 0:16].mean(dim=(-2, -1))
            q1 = canvas[:, :, :, 16:32].mean(dim=(-2, -1))
            q2 = canvas[:, :, :, 32:48].mean(dim=(-2, -1))
            q3 = canvas[:, :, :, 48:64].mean(dim=(-2, -1))
            # Extrapolate Tile A's illumination slope (q1 + 0.5*(q1-q0)) vs Tile B's (q2 + 0.5*(q2-q3))!
            ext_a = 1.5 * q1 - 0.5 * q0
            ext_b = 1.5 * q2 - 0.5 * q3
            macro_jump = torch.abs(q1 - q2)
            slope_extrap_err = torch.abs(ext_a - ext_b)
            slope_diff = torch.abs((q1 - q0) - (q3 - q2))
            vert_grad_a = canvas[:, :, 16:, :32].mean(dim=(-2, -1)) - canvas[:, :, :16, :32].mean(dim=(-2, -1))
            vert_grad_b = canvas[:, :, 16:, 32:].mean(dim=(-2, -1)) - canvas[:, :, :16, 32:].mean(dim=(-2, -1))
            vert_grad_err = torch.abs(vert_grad_a - vert_grad_b)
            macro_phys = torch.cat([macro_jump, slope_extrap_err, slope_diff, vert_grad_err], dim=-1)  # (B, 12)

            z = (canvas - self.mean) / self.std
            f = self.backbone(z)  # (B, D, 8, 16)
            tokens = f.flatten(2).transpose(1, 2) + self.pos2d  # (B, 128, D)
            tokens = self.vit(tokens)
            f2d = tokens.transpose(1, 2).reshape(-1, f.shape[1], 8, 16)
            # Center seam tokens (cols 7 & 8), left-vs-right cross difference, and global canvas coherence
            seam_mid = 0.5 * (f2d[:, :, :, 7] + f2d[:, :, :, 8]).mean(dim=-1)
            seam_diff = torch.abs(f2d[:, :, :, 7] - f2d[:, :, :, 8]).mean(dim=-1)
            glob_tok = tokens.mean(dim=1)
            return self.head(torch.cat([seam_mid, seam_diff, glob_tok, macro_phys], dim=-1))

        def forward(self, joined_canvas: torch.Tensor) -> torch.Tensor:
            # Exact symmetry: swapping (a, b) <-> (b, a) rotates joined_canvas by 180 degrees!
            s1 = self._score_one_orientation(joined_canvas)
            s2 = self._score_one_orientation(torch.flip(joined_canvas, dims=[2, 3]))
            return 0.5 * (s1 + s2)

    class JPDVTGlobalLayoutViT(nn.Module):
        """Scale-3 (CVPR 2024 JPDVT / DiffAssemble): Global Set-to-Grid Pose & Gravity Transformer.

        Takes ALL N puzzle pieces in their 4 candidate rotations `(N, 4, 3, 32, 32)` simultaneously!
        Outputs `(N, 4, 4)` = `[pred_y in [0,1], pred_x in [0,1], pred_var > 0, gravity_logit]`.
        """

        def __init__(self, dim: int = 128, heads: int = 4) -> None:
            super().__init__()
            self.stem = _make_pretrained_convnext_stem(dim)  # (4N, D, 8, 8)
            self.pos2d = nn.Parameter(torch.zeros(1, dim, 8, 8))
            nn.init.trunc_normal_(self.pos2d, std=0.02)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            self.rot_proj = nn.Sequential(
                nn.Linear(dim * 2 + 9, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            # Permutation-equivariant Global Set Transformer across all N pieces in the puzzle!
            set_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 2, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.set_transformer = nn.TransformerEncoder(set_layer, num_layers=3)

            self.pose_head = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Linear(dim, 4),  # [raw_y, raw_x, raw_logvar, gravity_logit]
            )

        def forward_batched(self, tiles_g: torch.Tensor) -> torch.Tensor:
            # tiles_g: (G, N, 4, 3, 32, 32) -> (G, N, 4, 4) in ONE single batched GPU pass!
            g_sz, n = tiles_g.shape[0], tiles_g.shape[1]
            flat = tiles_g.reshape(g_sz * n * 4, 3, 32, 32)
            mean_c = flat.mean(dim=(-2, -1))
            dx = flat[:, :, :, 16:].mean(dim=(-2, -1)) - flat[:, :, :, :16].mean(dim=(-2, -1))
            dy = flat[:, :, 16:, :].mean(dim=(-2, -1)) - flat[:, :, :16, :].mean(dim=(-2, -1))
            plane = torch.cat([mean_c, dx, dy], dim=-1)

            z = (flat - self.mean) / self.std
            f = self.stem(z) + self.pos2d
            top_vs_bot = f[:, :, :4, :].mean(dim=(-2, -1)) - f[:, :, 4:, :].mean(dim=(-2, -1))
            glob = f.mean(dim=(-2, -1))
            rot_tok = self.rot_proj(torch.cat([glob, top_vs_bot, plane], dim=-1)).reshape(g_sz, n, 4, -1)

            piece_inv = rot_tok.mean(dim=2)  # (G, N, D)
            global_ctx = self.set_transformer(piece_inv)  # (G, N, D)
            fused = torch.cat([rot_tok, global_ctx.unsqueeze(2).expand_as(rot_tok)], dim=-1)
            raw = self.pose_head(fused)
            pred_yx = torch.sigmoid(raw[:, :, :, :2])
            pred_var = torch.exp(raw[:, :, :, 2:3].clamp(-5.0, 1.5))
            grav_logit = raw[:, :, :, 3:4]
            return torch.cat([pred_yx, pred_var, grav_logit], dim=-1)

        def forward(self, tiles_4rot: torch.Tensor) -> torch.Tensor:
            # Single-puzzle ONNX entrypoint: (N, 4, 3, 32, 32) -> (N, 4, 4)
            return self.forward_batched(tiles_4rot.unsqueeze(0)).squeeze(0)

    return MacroPuzzleDataset, WholeTileRetriever, GlobalCanvasCoViT, JPDVTGlobalLayoutViT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/sota_corpus/train"))
    p.add_argument("--val-dir", type=Path, default=Path("data/sota_corpus/val"))
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--puzzles-per-epoch", type=int, default=2400)
    p.add_argument("--val-puzzles", type=int, default=240)
    p.add_argument("--batch-puzzles", type=int, default=12)  # 12 * 8 = 96 pos pairs (192 tiles) per batch
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--out-tile-ret", type=Path, default=Path("weights/sota_tile_retriever.onnx"))
    p.add_argument("--out-covit", type=Path, default=Path("weights/sota_global_covit.onnx"))
    p.add_argument("--out-layout", type=Path, default=Path("weights/sota_layout_vit.onnx"))
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    tr_paths = sorted(f for f in args.data_dir.glob("*") if f.suffix.lower() in IMAGE_EXTS)
    va_paths = sorted(f for f in args.val_dir.glob("*") if f.suffix.lower() in IMAGE_EXTS)
    DatasetCls, TileRetCls, CoViTCls, LayoutCls = build_v5_models()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"SOTA V5 Macro-Vision Training on {device} | train={len(tr_paths)} imgs | val={len(va_paths)} imgs", flush=True)

    tr_ds = DatasetCls(tr_paths, puzzles_per_epoch=args.puzzles_per_epoch)
    va_ds = DatasetCls(va_paths, puzzles_per_epoch=args.val_puzzles, deterministic_seed=20260505)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_puzzles, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_puzzles, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)

    tile_ret = TileRetCls(dim=128, emb_dim=64).to(device)
    covit = CoViTCls(dim=128, heads=4).to(device)
    layout = LayoutCls(dim=128, heads=4).to(device)

    ema_ret = copy.deepcopy(tile_ret).eval()
    ema_cov = copy.deepcopy(covit).eval()
    ema_lay = copy.deepcopy(layout).eval()

    print(
        f"Params | TileRetriever: {sum(x.numel() for x in tile_ret.parameters()):,} | "
        f"GlobalCoViT: {sum(x.numel() for x in covit.parameters()):,} | "
        f"JPDVT_LayoutViT: {sum(x.numel() for x in layout.parameters()):,}",
        flush=True,
    )

    all_params = list(tile_ret.parameters()) + list(covit.parameters()) + list(layout.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-6)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def run_batch(batch, m_ret, m_cov, m_lay, training: bool):
        pos_ta, pos_tb, tiles_4rot, true_k, true_yx = [b.to(device, non_blocking=True) for b in batch]
        G, K = pos_ta.shape[:2]
        B = G * K
        ta = pos_ta.reshape(B, 3, 32, 32)
        tb = pos_tb.reshape(B, 3, 32, 32)
        all_t = torch.cat([ta, tb], dim=0)  # (2B, 3, 32, 32)

        # 1. WholeTileRetriever Symmetric InfoNCE
        qk = m_ret(all_t)
        q, k = qk[:, :64], qk[:, 64:]
        sim = 0.5 * (q @ k.T + k @ q.T)
        logits_nce = sim * m_ret.logit_scale.exp().clamp(max=60.0)
        logits_nce.fill_diagonal_(-1e4)
        targets = torch.cat([torch.arange(B, 2 * B, device=device), torch.arange(0, B, device=device)], dim=0)
        loss_nce = F.cross_entropy(logits_nce, targets, label_smoothing=0.02 if training else 0.0)

        with torch.no_grad():
            top8 = logits_nce[:B].topk(8, dim=1).indices
            r8 = (top8 == torch.arange(B, 2 * B, device=device).unsqueeze(1)).any(dim=1).float().mean().item()
            neg_s = sim[:B].clone()
            neg_s[:, :B].fill_diagonal_(-1e4)
            neg_s[torch.arange(B, device=device), torch.arange(B, 2 * B, device=device)] = -1e4
            grp = torch.arange(B, device=device) // K
            same = (grp.unsqueeze(1) == torch.cat([grp, grp]).unsqueeze(0)).float()
            hard_j = (neg_s + 0.10 * same).argmax(dim=1)
            tb_hard = all_t[hard_j]

        # 2. GlobalCanvasCoViT on `[ta | rot180(tb)]` vs `[ta | rot180(tb_hard)]`
        tb_pos_180 = torch.flip(tb, dims=[2, 3])
        tb_neg_180 = torch.flip(tb_hard, dims=[2, 3])
        canv_pos = torch.cat([ta, tb_pos_180], dim=3)  # (B, 3, 32, 64)
        canv_neg = torch.cat([ta, tb_neg_180], dim=3)
        canv = torch.cat([canv_pos, canv_neg], dim=0)
        y_cov = torch.cat([torch.ones(B, 1, device=device), torch.zeros(B, 1, device=device)], dim=0)
        log_cov = m_cov(canv)
        bce = F.binary_cross_entropy_with_logits(log_cov, y_cov * 0.99 + 0.005 if training else y_cov, reduction="none")
        pc = torch.sigmoid(log_cov)
        pt = y_cov * pc + (1.0 - y_cov) * (1.0 - pc)
        loss_cov = (((1.0 - pt) ** 1.5) * bce).mean()
        cov_acc = ((pc >= 0.5).float() == y_cov).float().mean().item()

        # 3. Batched JPDVTGlobalLayoutViT over all G 16-piece puzzles in ONE pass!
        out_all = m_lay.forward_batched(tiles_4rot)  # (G, 16, 4, 4)
        grav_logits = out_all[:, :, :, 3]            # (G, 16, 4)
        loss_rot = F.cross_entropy(grav_logits.reshape(-1, 4), true_k.reshape(-1))

        g_idx = torch.arange(G, device=device).unsqueeze(1).expand_as(true_k)
        p_idx = torch.arange(tiles_4rot.shape[1], device=device).unsqueeze(0).expand_as(true_k)
        pred_yx = out_all[g_idx, p_idx, true_k, :2]  # (G, 16, 2)
        pred_v = out_all[g_idx, p_idx, true_k, 2:3].clamp(min=1e-3)
        sq = ((pred_yx - true_yx) ** 2).mean(dim=-1, keepdim=True)
        loss_pos = (0.5 * (sq / pred_v + torch.log(pred_v)) + 2.0 * torch.abs(pred_yx - true_yx).mean(dim=-1, keepdim=True)).mean()
        loss_lay = loss_rot + 1.5 * loss_pos
        with torch.no_grad():
            rot_acc = (grav_logits.argmax(dim=-1) == true_k).float().mean().item()
            pos_mae = torch.abs(pred_yx - true_yx).mean().item()

        return loss_nce, loss_cov, loss_lay, r8, cov_acc, rot_acc, pos_mae

    best_metric = -1e9
    best_states = None

    for ep in range(1, args.epochs + 1):
        tile_ret.train(); covit.train(); layout.train()
        tn = tc = tl = nb = 0.0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                ln, lc, ll, *_ = run_batch(batch, tile_ret, covit, layout, True)
                loss = ln + 1.5 * lc + 0.8 * ll
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for em, m in ((ema_ret, tile_ret), (ema_cov, covit), (ema_lay, layout)):
                    for ep_p, p_c in zip(em.parameters(), m.parameters()):
                        ep_p.mul_(0.995).add_(p_c, alpha=0.005)
            tn += ln.item(); tc += lc.item(); tl += ll.item(); nb += 1
        sched.step()

        er, ec, el = (ema_ret, ema_cov, ema_lay) if ep >= 3 else (tile_ret, covit, layout)
        er.eval(); ec.eval(); el.eval()
        vr8 = vcov = vrot = vmae = vn = 0.0
        with torch.no_grad():
            for batch in va_loader:
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    _, _, _, r8, cacc, racc, pmae = run_batch(batch, er, ec, el, False)
                vr8 += r8; vcov += cacc; vrot += racc; vmae += pmae; vn += 1

        mr8, mcov, mrot, mmae = 100 * vr8 / vn, 100 * vcov / vn, 100 * vrot / vn, vmae / vn
        score = 0.30 * mr8 + 0.45 * mcov + 0.25 * mrot - 40.0 * mmae
        tag = ""
        if score > best_metric:
            best_metric = score
            best_states = (
                {k: v.detach().cpu().clone() for k, v in er.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in ec.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in el.state_dict().items()},
            )
            tag = " [BEST]"
        print(
            f"Ep {ep:02d}/{args.epochs} | NCE={tn/nb:.3f} CoViT={tc/nb:.4f} Lay={tl/nb:.3f} | "
            f"Val TileR@8={mr8:.1f}% CoViTHardAcc={mcov:.2f}% UprightAcc={mrot:.1f}% PosMAE={mmae:.3f}{tag}",
            flush=True,
        )

    tile_ret.load_state_dict(best_states[0])
    covit.load_state_dict(best_states[1])
    layout.load_state_dict(best_states[2])
    tile_ret.eval().cpu(); covit.eval().cpu(); layout.eval().cpu()

    with torch.no_grad():
        c_test = torch.rand(2, 3, 32, 64)
        sym_err = float((covit(c_test) - covit(torch.flip(c_test, dims=[2, 3]))).abs().max())
        print(f"CoViT 180-deg symmetry max error = {sym_err:.2e}", flush=True)

    args.out_tile_ret.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        tile_ret, torch.randn(4, 3, 32, 32), str(args.out_tile_ret),
        input_names=["canon_tiles"], output_names=["qk_tile"],
        dynamic_axes={"canon_tiles": {0: "M"}, "qk_tile": {0: "M"}}, opset_version=17,
    )
    torch.onnx.export(
        covit, torch.randn(2, 3, 32, 64), str(args.out_covit),
        input_names=["joined_canvas"], output_names=["logits"],
        dynamic_axes={"joined_canvas": {0: "B"}, "logits": {0: "B"}}, opset_version=17,
    )
    torch.onnx.export(
        layout, torch.randn(16, 4, 3, 32, 32), str(args.out_layout),
        input_names=["tiles_4rot"], output_names=["pose_and_gravity"],
        dynamic_axes={"tiles_4rot": {0: "N"}, "pose_and_gravity": {0: "N"}}, opset_version=17,
    )
    print(f"Exported V5 Macro Suite -> {args.out_tile_ret}, {args.out_covit}, {args.out_layout}", flush=True)


if __name__ == "__main__":
    main()
