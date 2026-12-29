#!/usr/bin/env python3
"""End-to-end Holdout Benchmark: Classical V16 vs SOTA V16-Hybrid (CrossAttentionSeamNet V2 ONNX).

Evaluates strictly on UNSEEN holdout images (zero overlap with data/sota_corpus/train):
  1. Unseen Official DAFNE Frescoes (eroded + noisy + JPEG rotated assembly)
  2. Unseen DIV2K 2K Photos (noisy + JPEG rotated assembly)
  3. Shardelix_Benchmark_Dataset Holdout Cho MIT 2010 (odd cases cho_01..19, 432 rotated pieces: clean & noisy)
  4. Shardelix_Benchmark_Dataset 08_Automatic_and_degraded / grid_lowtexture_432
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

from shardelix.reconstruction.common import Fragment, Pose
from shardelix.reconstruction.evaluation import evaluate
from shardelix.reconstruction.solver import solve


def _make_degraded_grid_case(
    rgb: np.ndarray,
    rows: int,
    cols: int,
    cell: int,
    *,
    seed: int,
    noise_sigma: float = 22.0,
    jpeg_q: int = 58,
    erode_px: int = 0,
):
    rng = np.random.default_rng(seed)
    H, W = rows * cell, cols * cell
    im = Image.fromarray(rgb)
    if im.size[0] < W or im.size[1] < H:
        im = im.resize((max(im.size[0], W), max(im.size[1], H)), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.uint8)[:H, :W]
    if jpeg_q < 100:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    f = arr.astype(np.float32)
    if noise_sigma > 0:
        f = np.clip(f + rng.normal(0.0, noise_sigma, size=f.shape), 0.0, 255.0)
    u8 = f.astype(np.uint8)

    eff_cell = cell - 2 * erode_px
    shape = (rows * eff_cell, cols * eff_cell)
    raw_tiles = []
    for r in range(rows):
        for c in range(cols):
            patch = u8[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            if erode_px > 0:
                patch = patch[erode_px:-erode_px, erode_px:-erode_px]
            rgba = np.dstack([patch, np.full((eff_cell, eff_cell), 255, np.uint8)])
            raw_tiles.append(((r, c), rgba))

    perm = rng.permutation(len(raw_tiles))
    pieces = []
    truth = {}
    for idx in perm:
        (r, c), rgba = raw_tiles[int(idx)]
        k = int(rng.integers(0, 4))
        pid = f"p_{rng.bytes(8).hex()}"
        rot_rgba = np.rot90(rgba, -k).copy()  # Fragment.rotated(1) is 90 deg CW
        pieces.append(Fragment(pid, rot_rgba))
        truth[pid] = Pose(c * eff_cell, r * eff_cell, (-k) % 4)
    return pieces, truth, shape, (rows, cols)


def _load_benchmark_grid_zip(inp_zip: Path, gt_zip: Path, *, noise_sigma: float = 0.0, seed: int = 777):
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(inp_zip) as zi:
        meta = json.loads(zi.read("case.json").decode("utf-8"))
        pnames = sorted(n for n in zi.namelist() if n.startswith("pieces/") and n.endswith(".png"))
        pieces = []
        for n in pnames:
            pid = Path(n).stem
            im = Image.open(io.BytesIO(zi.read(n))).convert("RGBA")
            arr = np.asarray(im, dtype=np.uint8).copy()
            if noise_sigma > 0:
                rgb = np.clip(arr[:, :, :3].astype(np.float32) + rng.normal(0.0, noise_sigma, arr[:, :, :3].shape), 0, 255).astype(np.uint8)
                arr[:, :, :3] = rgb
            pieces.append(Fragment(pid, arr))
    with zipfile.ZipFile(gt_zip) as zg:
        gt_data = json.loads(zg.read("evaluation/ground_truth.json").decode("utf-8"))
    poses_raw = gt_data.get("poses") or gt_data.get("pieces")
    truth = {}
    if isinstance(poses_raw, dict):
        for pid, p in poses_raw.items():
            truth[pid] = Pose(int(p["x"]), int(p["y"]), int(p.get("k", 0)))
    else:
        for p in poses_raw:
            pid = p.get("id") or p.get("piece_id")
            truth[pid] = Pose(int(p["x"]), int(p["y"]), int(p.get("k", 0)))
    if "height" in meta and "width" in meta:
        shape = (int(meta["height"]), int(meta["width"]))
    elif "canvas_size" in meta:
        shape = tuple(meta["canvas_size"][::-1])
    else:
        shape = tuple(meta["shape"])
    grid = tuple(meta["grid"])
    rotations = bool(meta.get("rotations", False))
    return pieces, truth, shape, grid, rotations


def _eval_pair(pieces, truth, shape, grid, rotations=True):
    # 1. Pure Classical V16
    os.environ["SHARDELIX_ONNX_RERANKER"] = "off"
    t0 = time.perf_counter()
    poses_cls, _ = solve(pieces, shape, "grid", grid, rotations, auto_tune=True)
    dt_cls = time.perf_counter() - t0
    m_cls = evaluate(pieces, poses_cls, truth, shape, allow_global_rotation=rotations, allow_translation=False)

    # 2. SOTA V16 Auto-Hybrid (with CrossAttentionSeamNet V2 ONNX)
    os.environ.pop("SHARDELIX_ONNX_RERANKER", None)
    t1 = time.perf_counter()
    poses_hyb, diag_hyb = solve(pieces, shape, "grid", grid, rotations, auto_tune=True)
    dt_hyb = time.perf_counter() - t1
    m_hyb = evaluate(pieces, poses_hyb, truth, shape, allow_global_rotation=rotations, allow_translation=False)

    # 3. Forced Hybrid (explicit strategy="hybrid") for comparison when auto-gate is conservative
    t2 = time.perf_counter()
    poses_fhyb, _ = solve(pieces, shape, "grid", grid, rotations, auto_tune=True, params={"strategy": "hybrid"})
    dt_fhyb = time.perf_counter() - t2
    m_fhyb = evaluate(pieces, poses_fhyb, truth, shape, allow_global_rotation=rotations, allow_translation=False)

    return (
        (m_cls["direct_position_accuracy"], m_cls["adjacency_f1"], dt_cls),
        (m_hyb["direct_position_accuracy"], m_hyb["adjacency_f1"], dt_hyb, diag_hyb.get("algorithm", "")),
        (m_fhyb["direct_position_accuracy"], m_fhyb["adjacency_f1"], dt_fhyb),
    )


def main() -> None:
    val_dir = Path("data/sota_corpus/val")
    bm_root = Path(r"C:\Users\vomin\Downloads\Shardelix_Benchmark_Dataset")
    report = {}

    # Suite 1: Unseen Official DAFNE Frescoes (1-px eroded + noisy + JPEG 6x6=36 rotated pieces)
    dafne_vals = sorted(val_dir.glob("dafne_*.png"))
    print(f"\n=== SUITE 1: Unseen Official DAFNE Frescoes ({len(dafne_vals)} images, 6x6 rotated, erode=1px, sigma=22, JPEG=55) ===", flush=True)
    s1_cls, s1_auto, s1_hyb = [], [], []
    for i, p in enumerate(dafne_vals):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        pieces, truth, shape, grid = _make_degraded_grid_case(rgb, 6, 6, 52, seed=100 + i, noise_sigma=22.0, jpeg_q=55, erode_px=1)
        c, a, h = _eval_pair(pieces, truth, shape, grid, True)
        s1_cls.append(c); s1_auto.append(a); s1_hyb.append(h)
        print(f"  {p.name:18s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% | AutoHybrid F1={100*a[1]:6.2f}% DPA={100*a[0]:6.2f}% | PureHybrid F1={100*h[1]:6.2f}% DPA={100*h[0]:6.2f}%", flush=True)
    report["suite1_dafne_eroded"] = {
        "classical_f1": float(np.mean([x[1] for x in s1_cls])),
        "autohybrid_f1": float(np.mean([x[1] for x in s1_auto])),
        "purehybrid_f1": float(np.mean([x[1] for x in s1_hyb])),
        "classical_dpa": float(np.mean([x[0] for x in s1_cls])),
        "autohybrid_dpa": float(np.mean([x[0] for x in s1_auto])),
        "purehybrid_dpa": float(np.mean([x[0] for x in s1_hyb])),
    }

    # Suite 2: Unseen DIV2K 2K Photos (8x8=64 rotated pieces, sigma=26, JPEG=50)
    div2k_vals = sorted(val_dir.glob("div2k_*.png"))[:8]
    print(f"\n=== SUITE 2: Unseen DIV2K 2K Photos ({len(div2k_vals)} images, 8x8=64 rotated, sigma=26, JPEG=50) ===", flush=True)
    s2_cls, s2_auto, s2_hyb = [], [], []
    for i, p in enumerate(div2k_vals):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        pieces, truth, shape, grid = _make_degraded_grid_case(rgb, 8, 8, 48, seed=200 + i, noise_sigma=26.0, jpeg_q=50, erode_px=0)
        c, a, h = _eval_pair(pieces, truth, shape, grid, True)
        s2_cls.append(c); s2_auto.append(a); s2_hyb.append(h)
        print(f"  {p.name:18s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% | AutoHybrid F1={100*a[1]:6.2f}% DPA={100*a[0]:6.2f}% | PureHybrid F1={100*h[1]:6.2f}% DPA={100*h[0]:6.2f}%", flush=True)
    report["suite2_div2k_noisy"] = {
        "classical_f1": float(np.mean([x[1] for x in s2_cls])),
        "autohybrid_f1": float(np.mean([x[1] for x in s2_auto])),
        "purehybrid_f1": float(np.mean([x[1] for x in s2_hyb])),
        "classical_dpa": float(np.mean([x[0] for x in s2_cls])),
        "autohybrid_dpa": float(np.mean([x[0] for x in s2_auto])),
        "purehybrid_dpa": float(np.mean([x[0] for x in s2_hyb])),
    }

    # Suite 3: Official Shardelix_Benchmark_Dataset Holdout Cho MIT 2010 (odd cases, 432 pieces, noisy scan sigma=18)
    if bm_root.exists():
        odd_cho = [f"cho_{k:02d}_432.zip" for k in (1, 3, 5, 7, 9)]
        print(f"\n=== SUITE 3: Official Holdout Cho-432 (5 unseen odd cases x 432 rotated tiles, noisy sigma=18) ===", flush=True)
        s3_cls, s3_auto, s3_hyb = [], [], []
        for idx, zname in enumerate(odd_cho):
            iz = bm_root / "inputs" / "01_Cho_MIT_2010" / zname
            gz = bm_root / "ground_truth" / "01_Cho_MIT_2010" / zname
            if not iz.exists():
                continue
            pieces, truth, shape, grid, rot = _load_benchmark_grid_zip(iz, gz, noise_sigma=18.0, seed=300 + idx)
            c, a, h = _eval_pair(pieces, truth, shape, grid, rot)
            s3_cls.append(c); s3_auto.append(a); s3_hyb.append(h)
            print(f"  {zname:18s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% | AutoHybrid F1={100*a[1]:6.2f}% DPA={100*a[0]:6.2f}% | PureHybrid F1={100*h[1]:6.2f}% DPA={100*h[0]:6.2f}%", flush=True)
        report["suite3_cho432_holdout_noisy"] = {
            "classical_f1": float(np.mean([x[1] for x in s3_cls])),
            "autohybrid_f1": float(np.mean([x[1] for x in s3_auto])),
            "purehybrid_f1": float(np.mean([x[1] for x in s3_hyb])),
            "classical_dpa": float(np.mean([x[0] for x in s3_cls])),
            "autohybrid_dpa": float(np.mean([x[0] for x in s3_auto])),
            "purehybrid_dpa": float(np.mean([x[0] for x in s3_hyb])),
        }

        # Suite 4: Clean Official Holdout Cho-432 + Hard Degraded grid_lowtexture_432
        print("\n=== SUITE 4: Official Clean Holdout Cho-432 & Degraded grid_lowtexture_432 ===", flush=True)
        s4_rows = []
        for rel_i, rel_g in [
            ("inputs/01_Cho_MIT_2010/cho_01_432.zip", "ground_truth/01_Cho_MIT_2010/cho_01_432.zip"),
            ("inputs/01_Cho_MIT_2010/cho_03_432.zip", "ground_truth/01_Cho_MIT_2010/cho_03_432.zip"),
            ("inputs/08_Automatic_and_degraded/grid_lowtexture_432.zip", "ground_truth/08_Automatic_and_degraded/grid_lowtexture_432.zip"),
        ]:
            iz, gz = bm_root / rel_i, bm_root / rel_g
            if not iz.exists():
                continue
            pieces, truth, shape, grid, rot = _load_benchmark_grid_zip(iz, gz, noise_sigma=0.0)
            c, a, h = _eval_pair(pieces, truth, shape, grid, rot)
            s4_rows.append((iz.name, c, a, h))
            print(f"  {iz.name:24s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% | AutoHybrid F1={100*a[1]:6.2f}% DPA={100*a[0]:6.2f}% | PureHybrid F1={100*h[1]:6.2f}% DPA={100*h[0]:6.2f}%", flush=True)
        report["suite4_official_zips"] = [
            {"case": n, "classical_f1": c[1], "autohybrid_f1": a[1], "purehybrid_f1": h[1], "classical_dpa": c[0], "autohybrid_dpa": a[0], "purehybrid_dpa": h[0]}
            for n, c, a, h in s4_rows
        ]

    Path("reports/sota_v16_holdout_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY (Mean Adjacency F1 / Direct Position Accuracy) ===", flush=True)
    for k, v in report.items():
        if isinstance(v, dict):
            print(
                f"  {k:28s} | Classical: F1={100*v['classical_f1']:6.2f}% DPA={100*v['classical_dpa']:6.2f}% "
                f"-> AutoHybrid: F1={100*v['autohybrid_f1']:6.2f}% DPA={100*v['autohybrid_dpa']:6.2f}% "
                f"| PureHybrid: F1={100*v['purehybrid_f1']:6.2f}% DPA={100*v['purehybrid_dpa']:6.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
