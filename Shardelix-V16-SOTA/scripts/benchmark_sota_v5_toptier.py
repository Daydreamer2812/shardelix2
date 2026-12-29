#!/usr/bin/env python3
"""Comprehensive Top-Tier Benchmark for Shardelix V16-SOTA (V5 3-Scale Pyramid Edition).

Evaluates Classical V16 vs SOTA V5 across 6 strictly UNSEEN Holdout Suites:
  1. Unseen Official DAFNE Frescoes (eroded 1px + sigma=22 + JPEG 55, 6x6 rotated)
  2. Unseen DIV2K 2K Photos (all 12 unseen val images, 8x8=64 rotated, sigma=26 + JPEG 50)
  3. Official Holdout Cho-432 NOISY (5 unseen odd 432-piece benchmarks, sigma=18)
  4. Official Holdout Cho-432 CLEAN (5 unseen odd 432-piece benchmarks, sigma=0 — verifying 0.00% clean regression!)
  5. Official Holdout LSU Document Strips (degraded sigma=28 + JPEG 35 + 1px jitter & clean digital)
  6. Official Holdout DAFNE Resurrection_102 (Pretrained ConvNeXt + Pigment Distractor AUROC & Outpainter Halo MAE)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image

from shardelix.reconstruction.evaluation import evaluate
from shardelix.reconstruction.solver import solve
from scripts.benchmark_sota_holdout import _load_benchmark_grid_zip, _make_degraded_grid_case
from scripts.benchmark_sota_v3_all3 import _eval_dafne_pillar2, _eval_lsu_holdout


def _cmp(pieces, truth, shape, grid, rot=True):
    os.environ["SHARDELIX_ONNX_RERANKER"] = "off"
    t0 = time.perf_counter()
    p_c, _ = solve(pieces, shape, "grid", grid, rot, auto_tune=True)
    dt_c = time.perf_counter() - t0
    m_c = evaluate(pieces, p_c, truth, shape, allow_global_rotation=rot, allow_translation=False)

    os.environ.pop("SHARDELIX_ONNX_RERANKER", None)
    t1 = time.perf_counter()
    p_v5, d_v5 = solve(pieces, shape, "grid", grid, rot, auto_tune=True)
    dt_v5 = time.perf_counter() - t1
    m_v5 = evaluate(pieces, p_v5, truth, shape, allow_global_rotation=rot, allow_translation=False)
    return (
        (m_c["direct_position_accuracy"], m_c["adjacency_f1"], dt_c),
        (m_v5["direct_position_accuracy"], m_v5["adjacency_f1"], dt_v5, d_v5.get("algorithm", ""), d_v5.get("blind_sigma_hat")),
    )


def main() -> None:
    val_dir = Path("data/sota_corpus/val")
    bm_root = Path(r"C:\Users\vomin\Downloads\Shardelix_Benchmark_Dataset")
    report = {}

    # 1. Unseen Official DAFNE Frescoes
    print("=== [SUITE 1] Unseen Official DAFNE Frescoes (6x6 rotated, erode=1px, sigma=22, JPEG=55) ===", flush=True)
    s1_c, s1_v = [], []
    for i, p in enumerate(sorted(val_dir.glob("dafne_*.png"))):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        c, v = _cmp(*_make_degraded_grid_case(rgb, 6, 6, 52, seed=100 + i, noise_sigma=22.0, jpeg_q=55, erode_px=1), True)
        s1_c.append(c); s1_v.append(v)
        print(f"  {p.name:16s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% -> SOTA V5 F1={100*v[1]:6.2f}% DPA={100*v[0]:6.2f}% ({v[2]:.2f}s)", flush=True)

    # 2. All 12 Unseen DIV2K 2K Photos
    div_files = sorted(val_dir.glob("div2k_*.png"))
    print(f"\n=== [SUITE 2] Unseen DIV2K 2K Photos ({len(div_files)} unseen 2K images, 8x8=64 rotated, sigma=26, JPEG=50) ===", flush=True)
    s2_c, s2_v = [], []
    for idx, p in enumerate(div_files):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        c, v = _cmp(*_make_degraded_grid_case(rgb, 8, 8, 48, seed=200 + idx, noise_sigma=26.0, jpeg_q=50, erode_px=0), True)
        s2_c.append(c); s2_v.append(v)
        print(f"  {p.name:16s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% -> SOTA V5 F1={100*v[1]:6.2f}% DPA={100*v[0]:6.2f}% ({v[2]:.2f}s)", flush=True)

    # 3. Official Holdout Cho-432 NOISY (5 odd cases x 432 pieces)
    print("\n=== [SUITE 3] Official Holdout Cho-432 NOISY (5 unseen odd cases x 432 tiles, sigma=18) ===", flush=True)
    s3_c, s3_v = [], []
    for k_i, num in enumerate((1, 3, 5, 7, 9)):
        zname = f"cho_{num:02d}_432.zip"
        pieces, truth, shape, grid, rot = _load_benchmark_grid_zip(bm_root / "inputs/01_Cho_MIT_2010" / zname, bm_root / "ground_truth/01_Cho_MIT_2010" / zname, noise_sigma=18.0, seed=300 + k_i)
        c, v = _cmp(pieces, truth, shape, grid, rot)
        s3_c.append(c); s3_v.append(v)
        print(f"  {zname:16s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% -> SOTA V5 F1={100*v[1]:6.2f}% DPA={100*v[0]:6.2f}% ({v[2]:.2f}s)", flush=True)

    # 4. Official Holdout Cho-432 CLEAN (5 odd cases x 432 pieces — 0% regression test!)
    print("\n=== [SUITE 4] Official Holdout Cho-432 CLEAN (5 unseen odd cases x 432 tiles, sigma=0) ===", flush=True)
    s4_c, s4_v = [], []
    for num in (1, 3, 5, 7, 9):
        zname = f"cho_{num:02d}_432.zip"
        pieces, truth, shape, grid, rot = _load_benchmark_grid_zip(bm_root / "inputs/01_Cho_MIT_2010" / zname, bm_root / "ground_truth/01_Cho_MIT_2010" / zname, noise_sigma=0.0)
        c, v = _cmp(pieces, truth, shape, grid, rot)
        s4_c.append(c); s4_v.append(v)
        print(f"  {zname:16s} | Classical F1={100*c[1]:6.2f}% DPA={100*c[0]:6.2f}% -> SOTA V5 F1={100*v[1]:6.2f}% DPA={100*v[0]:6.2f}% [sigma_hat={v[4]}]", flush=True)

    report["dafne_eroded"] = {
        "classical_f1": float(np.mean([x[1] for x in s1_c])), "v5_f1": float(np.mean([x[1] for x in s1_v])),
        "classical_dpa": float(np.mean([x[0] for x in s1_c])), "v5_dpa": float(np.mean([x[0] for x in s1_v])),
    }
    report["div2k_12_noisy"] = {
        "classical_f1": float(np.mean([x[1] for x in s2_c])), "v5_f1": float(np.mean([x[1] for x in s2_v])),
        "classical_dpa": float(np.mean([x[0] for x in s2_c])), "v5_dpa": float(np.mean([x[0] for x in s2_v])),
        "first8_v5_f1": float(np.mean([x[1] for x in s2_v[:8]])), "first8_v5_dpa": float(np.mean([x[0] for x in s2_v[:8]])),
    }
    report["cho432_noisy5"] = {
        "classical_f1": float(np.mean([x[1] for x in s3_c])), "v5_f1": float(np.mean([x[1] for x in s3_v])),
        "classical_dpa": float(np.mean([x[0] for x in s3_c])), "v5_dpa": float(np.mean([x[0] for x in s3_v])),
        "mean_v5_sec": float(np.mean([x[2] for x in s3_v])),
    }
    report["cho432_clean5"] = {
        "classical_f1": float(np.mean([x[1] for x in s4_c])), "v5_f1": float(np.mean([x[1] for x in s4_v])),
        "classical_dpa": float(np.mean([x[0] for x in s4_c])), "v5_dpa": float(np.mean([x[0] for x in s4_v])),
    }
    report["lsu_strips"] = _eval_lsu_holdout(bm_root)
    report["dafne_irregular"] = _eval_dafne_pillar2(val_dir, bm_root)

    Path("reports/sota_v5_toptier_holdout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n================ FINAL SOTA V5 TOP-TIER SUMMARY ================", flush=True)
    for name, d in [
        ("DAFNE Eroded Frescoes (3)", report["dafne_eroded"]),
        ("DIV2K 2K Noisy (All 12)  ", report["div2k_12_noisy"]),
        ("Cho-432 Noisy Holdout (5)", report["cho432_noisy5"]),
        ("Cho-432 Clean Holdout (5)", report["cho432_clean5"]),
    ]:
        print(
            f"  {name} | Classical: F1={100*d['classical_f1']:6.2f}% DPA={100*d['classical_dpa']:6.2f}% "
            f"-> SOTA V5: F1={100*d['v5_f1']:6.2f}% DPA={100*d['v5_dpa']:6.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
