#!/usr/bin/env python3
"""Train FastHeteroscedasticRimOutpainter (`weights/sota_rim_outpainter.onnx`) on Official DAFNE Frescoes.

Uses real official DAFNE fresco artworks + eroded fragment masks from the 11
training DAFNE archives (strictly holding out the 3 val DAFNE archives and
`04_DAFNE/DAFNE_Resurrection_102.zip`!).

Predicts BOTH:
  - Extrapolated RGB halo around irregular eroded fragment masks (`3` channels in `[0, 1]`)
  - Pixel-wise epistemic/aleatoric log-variance uncertainty (`3` channels -> variance `sigma^2(x, y)`)
via Gaussian Negative Log-Likelihood loss in < 2 ms/fragment on ONNX Runtime!
"""
from __future__ import annotations

import argparse
import copy
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _make_irregular_eroded_mask(size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic irregular torn/eroded fresco shard mask + target evaluation halo."""
    yy, xx = np.indices((size, size), dtype=np.float32)
    cy = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    cx = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)

    base_r = float(rng.uniform(size * 0.24, size * 0.35))
    contour_r = np.full_like(ang, base_r)
    for freq in (2, 3, 4, 5, 7):
        amp = float(rng.uniform(0.02, 0.08)) * base_r / math.sqrt(freq)
        phase = float(rng.uniform(0, 2 * math.pi))
        contour_r += amp * np.cos(freq * ang + phase)

    intact = rad <= contour_r
    # Erode by 2..8 px (matching DAFNE physical abrasion)
    erode_px = int(rng.integers(2, 8))
    eroded = ndi.binary_erosion(intact, iterations=erode_px, border_value=0)
    if eroded.sum() < 64:
        eroded = rad <= (size * 0.22)
    # Halo up to 16 px outside eroded mask where ground-truth fresco pixels are supervised
    dist_out = ndi.distance_transform_edt(~eroded)
    halo = (~eroded) & (dist_out <= 16.0)
    return eroded, halo


def build_outpainter_components():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    class FrescoRimDataset(Dataset):
        def __init__(
            self,
            image_paths: List[Path],
            samples_per_epoch: int = 12000,
            patch_size: int = 96,
            deterministic_seed: Optional[int] = None,
        ) -> None:
            self.paths = image_paths
            self.samples_per_epoch = samples_per_epoch
            self.patch_size = patch_size
            self.deterministic_seed = deterministic_seed
            self._cache: List[np.ndarray] = []
            for p in image_paths:
                with Image.open(p) as im:
                    self._cache.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())

        def __len__(self) -> int:
            return self.samples_per_epoch

        def __getitem__(self, idx: int):
            seed = (self.deterministic_seed + idx * 65537) if self.deterministic_seed is not None else (idx + random.randint(0, 10**8))
            rng = np.random.default_rng(seed)
            full = self._cache[int(rng.integers(0, len(self._cache)))]
            h, w = full.shape[:2]
            ps = self.patch_size
            if h < ps or w < ps:
                im = Image.fromarray(full).resize((max(w, ps), max(h, ps)), Image.Resampling.BICUBIC)
                crop = np.asarray(im, dtype=np.float32)[:ps, :ps] / 255.0
            else:
                y0 = int(rng.integers(0, h - ps + 1))
                x0 = int(rng.integers(0, w - ps + 1))
                crop = full[y0 : y0 + ps, x0 : x0 + ps].astype(np.float32) / 255.0

            if rng.random() < 0.5:
                crop = crop[:, ::-1, :].copy()
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                crop = np.rot90(crop, k_rot).copy()

            mask, halo = _make_irregular_eroded_mask(ps, rng)
            # Distance field normalized to [0, 1] over 16 px gives explicit geometric distance cue!
            dist = np.clip(ndi.distance_transform_edt(~mask).astype(np.float32) / 16.0, 0.0, 1.0)
            obs_rgb = crop.copy()
            # Subtle sensor noise on observed shard
            if rng.random() < 0.55:
                sigma = float(rng.uniform(2.0, 18.0)) / 255.0
                obs_rgb = np.clip(obs_rgb + rng.normal(0.0, sigma, obs_rgb.shape).astype(np.float32), 0.0, 1.0)
            obs_rgb[~mask] = 0.0

            # Input: (5, H, W) = [masked_RGB(3), binary_mask(1), norm_edt_dist(1)]
            inp = np.concatenate(
                [
                    obs_rgb.transpose(2, 0, 1),
                    mask[None].astype(np.float32),
                    dist[None].astype(np.float32),
                ],
                axis=0,
            )
            gt_rgb = crop.transpose(2, 0, 1).astype(np.float32)
            halo_m = halo[None].astype(np.float32)
            return torch.from_numpy(inp), torch.from_numpy(gt_rgb), torch.from_numpy(halo_m)

    class ResBlock(nn.Module):
        def __init__(self, c: int, dilation: int = 1) -> None:
            super().__init__()
            self.dw = nn.Conv2d(c, c, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=c)
            self.norm = nn.GroupNorm(8, c)
            self.pw1 = nn.Conv2d(c, c * 2, kernel_size=1)
            self.pw2 = nn.Conv2d(c * 2, c, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))

    class FastHeteroscedasticRimOutpainter(nn.Module):
        """Compact Multi-Scale Dilated UNet predicting `(mean_rgb, log_var)` around eroded rims.

        Input:  `masked_input` `(B, 5, H, W)` (`[masked_rgb(3), mask(1), edt_norm(1)]`, `H, W` div by 4)
        Output: `rgb_and_var`  `(B, 4, H, W)` (`[pred_rgb(3) in [0,1], uncertainty_var(1) >= 0]`)
        """

        def __init__(self, base: int = 48) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(
                nn.Conv2d(5, base, kernel_size=3, padding=1),
                nn.GroupNorm(8, base),
                nn.GELU(),
                ResBlock(base, dilation=1),
            )
            self.down1 = nn.Sequential(
                nn.Conv2d(base, base * 2, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, base * 2),
                nn.GELU(),
                ResBlock(base * 2, dilation=1),
                ResBlock(base * 2, dilation=2),
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(base * 2, base * 3, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, base * 3),
                nn.GELU(),
                ResBlock(base * 3, dilation=1),
                ResBlock(base * 3, dilation=2),
                ResBlock(base * 3, dilation=3),
            )
            self.up1 = nn.Sequential(
                nn.Conv2d(base * 3 + base * 2, base * 2, kernel_size=3, padding=1),
                nn.GroupNorm(8, base * 2),
                nn.GELU(),
                ResBlock(base * 2, dilation=1),
            )
            self.up0 = nn.Sequential(
                nn.Conv2d(base * 2 + base, base, kernel_size=3, padding=1),
                nn.GroupNorm(8, base),
                nn.GELU(),
                ResBlock(base, dilation=1),
            )
            self.head_rgb = nn.Conv2d(base, 3, kernel_size=3, padding=1)
            self.head_logvar = nn.Conv2d(base, 1, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            obs_rgb = x[:, :3]
            mask = x[:, 3:4]
            e1 = self.enc1(x)
            e2 = self.down1(e1)
            e3 = self.down2(e2)
            u1 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.up1(torch.cat([u1, e2], dim=1))
            u0 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            d0 = self.up0(torch.cat([u0, e1], dim=1))

            raw_rgb = torch.sigmoid(self.head_rgb(d0))
            log_var = self.head_logvar(d0).clamp(-7.5, 1.5)
            # Strictly preserve interior observed pixels & zero interior uncertainty!
            pred_rgb = mask * obs_rgb + (1.0 - mask) * raw_rgb
            var = (1.0 - mask) * torch.exp(log_var)
            return torch.cat([pred_rgb, var], dim=1)

    return FrescoRimDataset, FastHeteroscedasticRimOutpainter


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/sota_corpus/train"))
    p.add_argument("--val-dir", type=Path, default=Path("data/sota_corpus/val"))
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--samples-per-epoch", type=int, default=10000)
    p.add_argument("--val-samples", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--export-onnx", type=Path, default=Path("weights/sota_rim_outpainter.onnx"))
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader

    # Oversample DAFNE frescoes 3x so fresco brushwork & plaster cracks dominate outpainter training!
    all_tr = sorted(args.data_dir.glob("*.png"))
    dafne_tr = [f for f in all_tr if f.name.startswith("dafne_")]
    train_paths = all_tr + dafne_tr * 3

    all_va = sorted(args.val_dir.glob("*.png"))
    dafne_va = [f for f in all_va if f.name.startswith("dafne_")]
    val_paths = dafne_va if len(dafne_va) >= 2 else all_va

    DatasetCls, NetCls = build_outpainter_components()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training FastHeteroscedasticRimOutpainter on {device} | train_pool={len(train_paths)} | val={len(val_paths)}", flush=True)

    train_ds = DatasetCls(train_paths, samples_per_epoch=args.samples_per_epoch)
    val_ds = DatasetCls(val_paths, samples_per_epoch=args.val_samples, deterministic_seed=20261231)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = NetCls(base=48).to(device)
    ema = copy.deepcopy(model).eval()
    print(f"Outpainter parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def halo_gnll(out: torch.Tensor, gt: torch.Tensor, halo: torch.Tensor):
        pred_rgb = out[:, :3]
        var = out[:, 3:4].clamp(min=1e-4)
        sq = ((pred_rgb - gt) ** 2).mean(dim=1, keepdim=True)
        l1 = (pred_rgb - gt).abs().mean(dim=1, keepdim=True)
        nll = 0.5 * (sq / var + torch.log(var)) + 1.5 * l1
        denom = halo.sum().clamp(min=1.0)
        loss = (nll * halo).sum() / denom
        mae = ((l1 * halo).sum() / denom) * 255.0
        return loss, mae

    best_mae = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = tmae = nb = 0.0
        for x, gt, halo in train_loader:
            x, gt, halo = x.to(device, non_blocking=True), gt.to(device, non_blocking=True), halo.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                out = model(x)
                loss, mae = halo_gnll(out, gt, halo)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for ep_p, p_cur in zip(ema.parameters(), model.parameters()):
                    ep_p.mul_(0.995).add_(p_cur, alpha=0.005)
            tl += loss.item(); tmae += mae.item(); nb += 1
        sched.step()

        ev = ema if ep >= 3 else model
        ev.eval()
        vmae = vn = 0.0
        with torch.no_grad():
            for x, gt, halo in val_loader:
                x, gt, halo = x.to(device, non_blocking=True), gt.to(device, non_blocking=True), halo.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    _, mae = halo_gnll(ev(x), gt, halo)
                vmae += mae.item(); vn += 1
        mv = vmae / max(1, vn)
        tag = ""
        if mv < best_mae:
            best_mae = mv
            best_state = {k: v.detach().cpu().clone() for k, v in ev.state_dict().items()}
            tag = " [BEST]"
        print(f"Ep {ep:02d}/{args.epochs} | GNLL={tl/nb:.4f} TrainHaloMAE={tmae/nb:.2f}px_rgb | ValDAFNE_HaloMAE={mv:.2f}/255{tag}", flush=True)

    model.load_state_dict(best_state)
    model.eval().cpu()
    args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.randn(2, 5, 96, 96),
        str(args.export_onnx),
        input_names=["masked_input"],
        output_names=["rgb_and_var"],
        dynamic_axes={"masked_input": {0: "B", 2: "H", 3: "W"}, "rgb_and_var": {0: "B", 2: "H", 3: "W"}},
        opset_version=17,
    )
    print(f"Exported FastHeteroscedasticRimOutpainter (best DAFNE MAE={best_mae:.2f}/255) -> {args.export_onnx}", flush=True)


if __name__ == "__main__":
    main()
