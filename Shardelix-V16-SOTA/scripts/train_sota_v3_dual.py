#!/usr/bin/env python3
"""Train Shardelix SOTA V3 Dual-Stage System:
  1. SeamDualEncoder (`weights/sota_edge_encoder.onnx`): O(N) single-edge embedding
     trained with Grouped Same-Image Symmetric InfoNCE (255 negatives per positive,
     including 15 hard same-image impostors in every batch).
  2. CrossAttentionSeamNet (`weights/sota_reranker.onnx`): Physics-guided 2-layer
     Positional Bidirectional Cross-Attention Reranker fine-tuned with Live Online
     Hard-Negative Mining (mining the exact impostor edges that fool Stage-1!).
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

from scripts.train_sota_reranker import (
    IMAGE_EXTS,
    _degrade_crop,
    _extract_strip,
    _resize_strip,
    build_training_components,
)


def build_v3_components():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    _, CrossAttentionSeamNet = build_training_components()

    class GroupedMultiDomainSeamDataset(Dataset):
        """Each item returns K=8 true mating seam pairs from ONE degraded multi-domain crop.

        Batching G=16 items yields B=128 positive pairs (256 strips) with dense
        in-image hard negatives for Symmetric InfoNCE + Online Hard-Negative Mining.
        """

        def __init__(
            self,
            image_paths: List[Path],
            groups_per_epoch: int = 3200,
            pairs_per_group: int = 8,
            strip_len: int = 32,
            band: int = 12,
            deterministic_seed: Optional[int] = None,
        ) -> None:
            self.paths = image_paths
            self.groups_per_epoch = groups_per_epoch
            self.pairs_per_group = pairs_per_group
            self.strip_len = strip_len
            self.band = band
            self.deterministic_seed = deterministic_seed
            self._cache: List[np.ndarray] = []
            for p in image_paths:
                with Image.open(p) as im:
                    self._cache.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())

        def __len__(self) -> int:
            return self.groups_per_epoch

        def __getitem__(self, idx: int):
            seed = (self.deterministic_seed + idx * 104729) if self.deterministic_seed is not None else (idx + random.randint(0, 10**8))
            rng = np.random.default_rng(seed)
            full = self._cache[int(rng.integers(0, len(self._cache)))]
            h, w = full.shape[:2]

            roll = rng.random()
            if roll < 0.25:
                # Document / thin vertical strip grid (3x5 = 15 tiles -> 22 internal seams)
                cell_h, cell_w = int(rng.integers(56, 150)), int(rng.integers(18, 46))
                rows, cols = 3, 5
                fresco = False
            elif roll < 0.60:
                # DAFNE fresco / physical eroded grid (4x4 = 16 tiles -> 24 internal seams)
                cell_h = cell_w = int(rng.integers(30, 76))
                rows, cols = 4, 4
                fresco = True
            else:
                # Natural / Cho-432 / DIV2K grid (4x4 = 16 tiles, includes 28x28 small tiles!)
                cell_h = cell_w = int(rng.integers(24, 64))
                rows, cols = 4, 4
                fresco = False

            crop_h, crop_w = rows * cell_h, cols * cell_w
            if h < crop_h or w < crop_w:
                im = Image.fromarray(full).resize((max(w, crop_w), max(h, crop_h)), Image.Resampling.BICUBIC)
                crop_u8 = np.asarray(im, dtype=np.uint8)[:crop_h, :crop_w]
            else:
                y0 = int(rng.integers(0, max(1, h - crop_h + 1)))
                x0 = int(rng.integers(0, max(1, w - crop_w + 1)))
                crop_u8 = full[y0 : y0 + crop_h, x0 : x0 + crop_w]

            arr = _degrade_crop(crop_u8, rng, clean_prob=0.18 if fresco else 0.30)
            tiles = []
            for r in range(rows):
                for c in range(cols):
                    patch = arr[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
                    er = int(rng.choice([0, 0, 1, 1, 2, 2, 3])) if fresco else int(rng.choice([0, 0, 0, 0, 1]))
                    if er > 0 and min(patch.shape[:2]) > 2 * er + 6:
                        patch = patch[er:-er, er:-er]
                    tiles.append(patch)

            seams = []
            for r in range(rows):
                for c in range(cols):
                    u = r * cols + c
                    if c + 1 < cols:
                        seams.append((u, 1, r * cols + c + 1, 3))
                    if r + 1 < rows:
                        seams.append((u, 2, (r + 1) * cols + c, 0))

            chosen = rng.choice(len(seams), size=self.pairs_per_group, replace=len(seams) < self.pairs_per_group)
            has_noise = rng.random() < 0.72
            sigma = float(rng.uniform(3.0, 36.0)) / 255.0 if has_noise else 0.0

            strips_a = np.empty((self.pairs_per_group, 3, self.strip_len, self.band), dtype=np.float32)
            strips_b = np.empty((self.pairs_per_group, 3, self.strip_len, self.band), dtype=np.float32)

            for k_i, s_idx in enumerate(chosen):
                u, sa_side, v, sb_side = seams[int(s_idx)]
                sa = _resize_strip(_extract_strip(tiles[u], sa_side, self.band), self.strip_len)
                sb = _resize_strip(_extract_strip(tiles[v], sb_side, self.band), self.strip_len)
                if fresco and rng.random() < 0.50:
                    sa = np.clip(sa * rng.uniform(0.965, 1.035, (1, 1, 3)).astype(np.float32) + rng.uniform(-0.02, 0.02, (1, 1, 3)).astype(np.float32), 0.0, 1.0)
                    sb = np.clip(sb * rng.uniform(0.965, 1.035, (1, 1, 3)).astype(np.float32) + rng.uniform(-0.02, 0.02, (1, 1, 3)).astype(np.float32), 0.0, 1.0)
                if sigma > 0.0:
                    sa = np.clip(sa + rng.normal(0.0, sigma, sa.shape).astype(np.float32), 0.0, 1.0)
                    sb = np.clip(sb + rng.normal(0.0, sigma, sb.shape).astype(np.float32), 0.0, 1.0)
                if rng.random() < 0.5:
                    sa, sb = sb, sa
                strips_a[k_i] = sa.transpose(2, 0, 1)
                strips_b[k_i] = sb.transpose(2, 0, 1)

            return torch.from_numpy(strips_a), torch.from_numpy(strips_b)

    class SeamDualEncoder(nn.Module):
        """Fast O(N) Single-Edge Retriever for 1000+ piece puzzles.

        Input:  `edge_strips` (M, 3, 32, 12) in clockwise traversal (NOT reversed).
        Output: `qk` (M, 128) = concat([q_fwd (M, 64), k_rev (M, 64)]), both L2-normalized.
                Symmetric compatibility matrix across all M edges is:
                `S = 0.5 * (q @ k.T + k @ q.T)` in [-1, 1].
        """

        def __init__(self, dim: int = 96, emb_dim: int = 64) -> None:
            super().__init__()
            # 12 channels: RGB(3) + Opponent(3) + 1px extrap(3) + 4px LS extrap(3)
            self.stem = nn.Sequential(
                nn.Conv2d(12, dim // 2, kernel_size=3, padding=1),
                nn.GroupNorm(4, dim // 2),
                nn.GELU(),
                nn.Conv2d(dim // 2, dim, kernel_size=3, stride=(2, 2), padding=1),
                nn.GroupNorm(8, dim),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size=1),
                nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size=1),
            )
            self.depth_collapse = nn.Conv2d(dim, dim, kernel_size=(1, 6))
            self.pos_emb = nn.Parameter(torch.zeros(1, dim, 16))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
            # Keep spatial profile along 4 segments (4 x 16 = 64-D!) so position along seam is preserved!
            self.seg_proj = nn.Sequential(
                nn.Conv1d(dim, emb_dim // 4, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),  # (M, emb_dim//4, 4) -> flatten -> (M, emb_dim)
            )
            self.out_proj = nn.Sequential(
                nn.Linear(emb_dim + dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Linear(dim, emb_dim),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))

        def _features(self, rgb: torch.Tensor) -> torch.Tensor:
            r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
            opp = torch.cat([0.299 * r + 0.587 * g + 0.114 * b, 0.5 * (r - g), 0.5 * (0.5 * (r + g) - b)], dim=1)
            # Broadcast extrapolated boundary profiles across depth as explicit boundary anchors
            p1 = (1.5 * opp[:, :, :, 0:1] - 0.5 * opp[:, :, :, 1:2]).expand_as(opp)
            p4 = (0.85 * opp[:, :, :, 0:1] + 0.45 * opp[:, :, :, 1:2] + 0.05 * opp[:, :, :, 2:3] - 0.35 * opp[:, :, :, 3:4]).expand_as(opp)
            x12 = torch.cat([rgb, opp, p1, p4], dim=1)
            h = self.blocks(self.stem(x12))
            seq = self.depth_collapse(h).squeeze(-1) + self.pos_emb  # (M, D, 16)
            seg = self.seg_proj(seq).flatten(1)  # (M, emb_dim) preserving 4 spatial quadrants along the edge!
            glob = seq.mean(dim=-1)  # (M, D)
            e = self.out_proj(torch.cat([seg, glob], dim=-1))
            return F.normalize(e, dim=-1)

        def forward(self, edge_strips: torch.Tensor) -> torch.Tensor:
            q = self._features(edge_strips)
            k = self._features(torch.flip(edge_strips, dims=[2]))
            return torch.cat([q, k], dim=-1)

    return GroupedMultiDomainSeamDataset, SeamDualEncoder, CrossAttentionSeamNet


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/sota_corpus/train"))
    p.add_argument("--val-dir", type=Path, default=Path("data/sota_corpus/val"))
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--groups-per-epoch", type=int, default=3200)  # 3200 * 8 = 25,600 pos + 25,600 hard-neg = 51,200 pairs/ep!
    p.add_argument("--val-groups", type=int, default=320)         # 2,560 pos + 2,560 hard-neg
    p.add_argument("--batch-groups", type=int, default=16)        # 16 * 8 = 128 pos pairs (256 edges) per batch
    p.add_argument("--lr-enc", type=float, default=8e-4)
    p.add_argument("--lr-rerank", type=float, default=2.5e-4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--resume-reranker", type=Path, default=Path("weights/sota_reranker_best.pt"))
    p.add_argument("--export-encoder-onnx", type=Path, default=Path("weights/sota_edge_encoder.onnx"))
    p.add_argument("--export-reranker-onnx", type=Path, default=Path("weights/sota_reranker.onnx"))
    p.add_argument("--save-reranker-pt", type=Path, default=Path("weights/sota_reranker_best.pt"))
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    train_paths = sorted(f for f in args.data_dir.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
    val_paths = sorted(f for f in args.val_dir.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
    DatasetCls, DualEncoderCls, RerankerCls = build_v3_components()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"SOTA V3 Joint Training on {device} | train={len(train_paths)} imgs | val={len(val_paths)} imgs", flush=True)

    train_ds = DatasetCls(train_paths, groups_per_epoch=args.groups_per_epoch)
    val_ds = DatasetCls(val_paths, groups_per_epoch=args.val_groups, deterministic_seed=20261230)
    train_loader = DataLoader(train_ds, batch_size=args.batch_groups, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_groups, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)

    encoder = DualEncoderCls(dim=96, emb_dim=64).to(device)
    reranker = RerankerCls(dim=args.dim).to(device)
    if args.resume_reranker and args.resume_reranker.is_file():
        reranker.load_state_dict(torch.load(args.resume_reranker, map_location=device, weights_only=True))
        print(f"Warm-started CrossAttentionSeamNet from {args.resume_reranker}", flush=True)

    ema_enc = copy.deepcopy(encoder).eval()
    ema_rer = copy.deepcopy(reranker).eval()
    print(f"Params | DualEncoder: {sum(p.numel() for p in encoder.parameters()):,} | Reranker: {sum(p.numel() for p in reranker.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": args.lr_enc},
            {"params": reranker.parameters(), "lr": args.lr_rerank},
        ],
        weight_decay=1.5e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-6)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_score = -1.0
    best_enc_state = None
    best_rer_state = None

    def step_batch(sa_g: torch.Tensor, sb_g: torch.Tensor, enc_m, rer_m, training: bool):
        # sa_g, sb_g: (G, K, 3, 32, 12) -> flatten to B = G*K
        G, K = sa_g.shape[:2]
        B = G * K
        sa = sa_g.reshape(B, 3, 32, 12)
        sb = sb_g.reshape(B, 3, 32, 12)
        all_edges = torch.cat([sa, sb], dim=0)  # (2B, 3, 32, 12)

        qk = enc_m(all_edges)  # (2B, 128)
        q, k = qk[:, :64], qk[:, 64:]
        sim_raw = 0.5 * (q @ k.T + k @ q.T)  # (2B, 2B) symmetric cosine similarity
        scale = enc_m.logit_scale.exp().clamp(max=60.0)
        logits_nce = sim_raw * scale
        logits_nce.fill_diagonal_(-1e4)
        targets = torch.cat([torch.arange(B, 2 * B, device=sa.device), torch.arange(0, B, device=sa.device)], dim=0)
        loss_nce = F.cross_entropy(logits_nce, targets, label_smoothing=0.02 if training else 0.0)

        with torch.no_grad():
            # Top-8 retrieval recall over 255 candidates in batch!
            top8 = logits_nce[:B].topk(8, dim=1).indices
            true_j = torch.arange(B, 2 * B, device=sa.device).unsqueeze(1)
            r_at_8 = (top8 == true_j).any(dim=1).float().mean().item()
            r_at_1 = (top8[:, :1] == true_j).any(dim=1).float().mean().item()

            # Mine the hardest negative edge for each `sa[i]` from `sim_raw[:B]`!
            neg_scores = sim_raw[:B].clone()
            neg_scores[:, :B].fill_diagonal_(-1e4)
            neg_scores[torch.arange(B, device=sa.device), torch.arange(B, 2 * B, device=sa.device)] = -1e4
            # Slight bonus to same-image impostors so reranker masters intra-image disambiguation!
            grp_id = torch.arange(B, device=sa.device) // K
            all_grp = torch.cat([grp_id, grp_id], dim=0)
            same_img = (grp_id.unsqueeze(1) == all_grp.unsqueeze(0)).float()
            hard_idx = (neg_scores + 0.08 * same_img).argmax(dim=1)
            sb_hard = all_edges[hard_idx]

        # Reranker expects [strip_A, reversed_strip_B]!
        sb_pos_rev = torch.flip(sb, dims=[2])
        sb_neg_rev = torch.flip(sb_hard, dims=[2])
        pos_pairs = torch.cat([sa, sb_pos_rev], dim=1)
        neg_pairs = torch.cat([sa, sb_neg_rev], dim=1)
        pairs = torch.cat([pos_pairs, neg_pairs], dim=0)  # (2B, 6, 32, 12)
        y = torch.cat([torch.ones(B, 1, device=sa.device), torch.zeros(B, 1, device=sa.device)], dim=0)

        logits_rer = rer_m(pairs)
        y_sm = y * 0.99 + 0.005 if training else y
        bce = F.binary_cross_entropy_with_logits(logits_rer, y_sm, reduction="none")
        pr = torch.sigmoid(logits_rer)
        pt = y * pr + (1.0 - y) * (1.0 - pr)
        loss_rer = (((1.0 - pt) ** 1.5) * bce).mean()
        hard_acc = ((pr >= 0.5).float() == y).float().mean().item()
        return loss_nce, loss_rer, r_at_1, r_at_8, hard_acc

    for ep in range(1, args.epochs + 1):
        encoder.train()
        reranker.train()
        t_nce = t_rer = t_r1 = t_r8 = t_hacc = n_b = 0.0
        for sa_g, sb_g in train_loader:
            sa_g, sb_g = sa_g.to(device, non_blocking=True), sb_g.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                l_nce, l_rer, r1, r8, hacc = step_batch(sa_g, sb_g, encoder, reranker, True)
                loss = l_nce + 1.5 * l_rer
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(reranker.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for ep_p, p_cur in zip(ema_enc.parameters(), encoder.parameters()):
                    ep_p.mul_(0.995).add_(p_cur, alpha=0.005)
                for ep_p, p_cur in zip(ema_rer.parameters(), reranker.parameters()):
                    ep_p.mul_(0.996).add_(p_cur, alpha=0.004)
            t_nce += l_nce.item(); t_rer += l_rer.item()
            t_r1 += r1; t_r8 += r8; t_hacc += hacc; n_b += 1
        sched.step()

        e_enc = ema_enc if ep >= 3 else encoder
        e_rer = ema_rer if ep >= 3 else reranker
        e_enc.eval(); e_rer.eval()
        v_r1 = v_r8 = v_hacc = v_rer = v_n = 0.0
        with torch.no_grad():
            for sa_g, sb_g in val_loader:
                sa_g, sb_g = sa_g.to(device, non_blocking=True), sb_g.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    _, l_rer, r1, r8, hacc = step_batch(sa_g, sb_g, e_enc, e_rer, False)
                v_rer += l_rer.item(); v_r1 += r1; v_r8 += r8; v_hacc += hacc; v_n += 1

        mr8 = 100 * v_r8 / max(1, v_n)
        mr1 = 100 * v_r1 / max(1, v_n)
        mhacc = 100 * v_hacc / max(1, v_n)
        mrer = v_rer / max(1, v_n)
        combo = 0.45 * mr8 + 0.55 * mhacc - 10.0 * mrer
        tag = ""
        if combo > best_score:
            best_score = combo
            best_enc_state = {k: v.detach().cpu().clone() for k, v in e_enc.state_dict().items()}
            best_rer_state = {k: v.detach().cpu().clone() for k, v in e_rer.state_dict().items()}
            tag = " [BEST]"
        print(
            f"Ep {ep:02d}/{args.epochs} | NCE={t_nce/n_b:.3f} Rer={t_rer/n_b:.4f} | "
            f"Val R@1={mr1:.1f}% R@8={mr8:.1f}% HardNegAcc={mhacc:.2f}% ValRer={mrer:.4f}{tag}",
            flush=True,
        )

    encoder.load_state_dict(best_enc_state)
    reranker.load_state_dict(best_rer_state)
    args.save_reranker_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reranker.state_dict(), args.save_reranker_pt)

    encoder.eval().cpu()
    reranker.eval().cpu()
    args.export_encoder_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        encoder,
        torch.randn(4, 3, 32, 12),
        str(args.export_encoder_onnx),
        input_names=["edge_strips"],
        output_names=["qk_embeddings"],
        dynamic_axes={"edge_strips": {0: "M"}, "qk_embeddings": {0: "M"}},
        opset_version=17,
    )
    torch.onnx.export(
        reranker,
        torch.randn(2, 6, 32, 12),
        str(args.export_reranker_onnx),
        input_names=["pair_strips"],
        output_names=["logits"],
        dynamic_axes={"pair_strips": {0: "B"}, "logits": {0: "B"}},
        opset_version=17,
    )
    print(f"Exported DualEncoder -> {args.export_encoder_onnx}", flush=True)
    print(f"Exported HardMined Reranker -> {args.export_reranker_onnx}", flush=True)


if __name__ == "__main__":
    main()
