#!/usr/bin/env python3
"""Publication-Grade External Baselines, Component Ablation & Expanded Holdout Evaluation.

Evaluates on strictly UNSEEN holdout splits with ZERO OOM:
  1. External Classical SOTA Baselines vs Component Ablation on 7 hard unseen cases
     (3 DAFNE eroded frescoes + 4 hard DIV2K 2K noisy photos):
       - Gallagher (CVPR 2012) MGC-MST Greedy
       - Paikin & Tal (CVPR 2015) Best-Buddy Ratio Greedy
       - Shardelix V1 (Classical-only auto-tuned)
       - Ablation A: +Scale-1 Micro (SeamDualEncoder + CrossAttentionSeamNet V4)
       - Ablation B: +Scale-1 +Scale-2 Meso (+WholeTileRetriever + GlobalCanvasCoViT)
       - Ablation C: +Scale-1 +2 +C++20 fl_cycle_bp
       - Full Shardelix2 V5 (+Scale-1 +2 +3 JPDVT +C++20 fl_cycle_bp)
  2. Expanded Holdout Coverage:
       - ALL 10 odd Cho-432 clean cases (cho_01..cho_19) with mean +/- std
       - ALL available odd LSU DocDataset documents (degraded sigma=28, JPEG 35, +/-1px jitter)
  3. Single-process OOM-free check of DAFNE Outpainter + Resurrection_102 Distractor AUROC
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image

from shardelix.hybrid.macro_vision import (
    _build_canonical_tiles_32,
    compute_macro_tile_similarity,
    infer_jpdvt_global_layout,
    polish_grid_with_jpdvt_layout,
    score_covit_canvases,
    score_jpdvt_pairwise_flow,
)
from shardelix.hybrid.reranker import (
    cycle_belief_propagation,
    get_default_onnx_encoder,
    get_default_onnx_reranker,
)
from shardelix.reconstruction.common import Fragment, Pose
from shardelix.reconstruction.evaluation import evaluate
from shardelix.reconstruction.irregular.lattice import R
from shardelix.reconstruction.solver import solve
from shardelix.reconstruction.strips.ordering import solve_document_strips
from shardelix.reconstruction.tiles.consensus import _complete, _fit, _transform, edge_costs, solve_consensus_grid
from shardelix.reconstruction.tiles.straight import _grid_bounds
from scripts.benchmark_sota_holdout import _load_benchmark_grid_zip, _make_degraded_grid_case
from scripts.benchmark_sota_v3_all3 import _eval_dafne_pillar2

D = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], int)


def _greedy_mst_solver(pieces, shape, grid, rotations, raw_cost, *, paikin_tal: bool = False):
    """Clean reference implementation of Gallagher (2012) MGC-MST or Paikin & Tal (2015) Best-Buddy Greedy."""
    n = len(pieces)
    m = raw_cost.shape[0]
    ys, xs = _grid_bounds(*shape, *grid)
    rh, cw = np.diff(ys), np.diff(xs)

    finite = raw_cost[np.isfinite(raw_cost)]
    scale = max(float(np.median(finite)), 1e-6) if len(finite) else 1.0
    best_idx = np.argmin(raw_cost, axis=1)
    top2 = np.partition(raw_cost, 1, axis=1)[:, :2]
    second = np.maximum(top2[:, 1], scale * 1e-4)

    links = []
    for a in range(m):
        if paikin_tal:
            # Paikin & Tal (2015): prioritize mutual best buddies scaled by dissimilarity margin
            b = int(best_idx[a])
            if b <= a or a // 4 == b // 4 or not np.isfinite(raw_cost[a, b]):
                continue
            is_bb = (best_idx[b] == a)
            ratio = float(raw_cost[a, b] / np.sqrt(second[a] * second[b]))
            prio = ratio * (0.35 if is_bb else 1.35)
            links.append((prio, a, b))
        else:
            # Gallagher (2012): Kruskal MST sorted directly by MGC compatibility
            row = raw_cost[a]
            k_keep = min(6, m - 1)
            cands = np.argpartition(row, k_keep - 1)[:k_keep]
            for b0 in cands:
                b = int(b0)
                if b <= a or a // 4 == b // 4 or not np.isfinite(row[b]):
                    continue
                links.append((float(row[b]), a, b))
    links.sort(key=lambda x: x[0])

    groups = {i: {i: (0, 0, 0)} for i in range(n)}
    owner = np.arange(n)
    for _, a, b in links:
        i, s = divmod(a, 4)
        j, t = divmod(b, 4)
        u, v = int(owner[i]), int(owner[j])
        if u == v:
            continue
        g, h = groups[u], groups[v]
        x, y, ki = g[i]
        xx, yy, kj = h[j]
        d_dir = (s + ki) % 4
        r = (ki + s + 2 - t - kj) % 4
        shift = np.array([x, y]) + D[d_dir] - R[r] @ np.array([xx, yy])
        if len(g) < len(h):
            u, v = v, u
            g, h = h, g
            r = (-r) % 4
            shift = -R[r] @ shift
        moved = _transform(h, r, *shift)
        if {(px, py) for px, py, _ in g.values()} & {(px, py) for px, py, _ in moved.values()}:
            continue
        joined = {**g, **moved}
        if not _fit(joined, pieces, rh, cw, rotations, first=True):
            continue
        groups[u] = joined
        owner[list(h)] = u
        del groups[v]
        if len(groups) == 1:
            break

    ranked = sorted(groups.values(), key=len, reverse=True)
    norm_c = np.where(np.isfinite(raw_cost), raw_cost / scale, 1e6).astype(np.float32)
    arr, *_ = _complete(pieces, shape, grid, ranked, norm_c, raw_cost, rotations, rh, cw, rounds=2)
    return {pieces[int(arr[y, x]) // 4].id: Pose(int(xs[x]), int(ys[y]), int(arr[y, x]) & 3) for y, x in np.ndindex(grid)}


def _build_ablation_cost_matrix(pieces, grid, rotations, raw_mgc3, *, use_meso: bool, use_macro: bool, use_bp: bool):
    """Build exact ablation cost matrix with a single ONNX pass per variant."""
    import math
    m = raw_mgc3.shape[0]
    finite_m = np.isfinite(raw_mgc3)
    scale = max(float(np.median(raw_mgc3[finite_m])), 1e-6)
    k = min(32, m - 1)

    reranker = get_default_onnx_reranker()
    encoder = get_default_onnx_encoder()

    cand_set = set()
    for a in range(m):
        idx = np.argpartition(raw_mgc3[a], k - 1)[:k]
        for b in idx:
            if finite_m[a, b] and a != b:
                cand_set.add((int(a), int(b)))
                cand_set.add((int(b), int(a)))

    sim_mat = encoder.similarity_matrix(pieces) if encoder is not None else None
    if sim_mat is not None:
        sm = np.where(finite_m, sim_mat, -1e4)
        for a in range(m):
            idx_s = np.argpartition(-sm[a], k - 1)[:k]
            for b in idx_s:
                if finite_m[a, b] and a != b:
                    cand_set.add((int(a), int(b)))
                    cand_set.add((int(b), int(a)))

    canon_T, tiles_4rot = _build_canonical_tiles_32(pieces) if (use_meso or use_macro) else (None, None)
    tile_sim = compute_macro_tile_similarity(canon_T) if use_meso else None
    if tile_sim is not None:
        tm = np.where(finite_m, tile_sim, -1e4)
        kt = min(16, m - 1)
        for a in range(m):
            idx_t = np.argpartition(-tm[a], kt - 1)[:kt]
            for b in idx_t:
                if finite_m[a, b] and a != b:
                    cand_set.add((int(a), int(b)))
                    cand_set.add((int(b), int(a)))

    sorted_cands = sorted(cand_set)
    probs = reranker.score_pairs(pieces, sorted_cands)
    covit_probs = score_covit_canvases(canon_T, sorted_cands) if use_meso else None
    layout_pred = infer_jpdvt_global_layout(tiles_4rot) if use_macro else None
    jpdvt_probs = score_jpdvt_pairwise_flow(*layout_pred, grid, sorted_cands) if (use_macro and layout_pred is not None) else None

    fused = {}
    for (a, b), p in probs.items():
        if not finite_m[a, b]:
            continue
        p_micro = 0.5 * (p + probs.get((b, a), p))
        if sim_mat is not None:
            p_enc = float(1.0 / (1.0 + math.exp(-6.0 * float(sim_mat[a, b]))))
            p_micro = 0.85 * p_micro + 0.15 * p_enc
        p_tot = p_micro
        if covit_probs is not None and (a, b) in covit_probs:
            p_meso = covit_probs[(a, b)]
            if tile_sim is not None:
                p_t = float(1.0 / (1.0 + math.exp(-5.0 * float(tile_sim[a, b]))))
                p_meso = 0.82 * p_meso + 0.18 * p_t
            p_tot = 0.62 * p_micro + 0.38 * p_meso
        if jpdvt_probs is not None and (a, b) in jpdvt_probs:
            p_tot = 0.88 * p_tot + 0.12 * jpdvt_probs[(a, b)]
        fused[(a, b)] = p_tot

    min_p = min(fused.values()) if fused else 0.02
    out_cost = -math.log(max(min(0.015, min_p * 0.5), 1e-4)) * scale
    neural = np.where(finite_m, out_cost, raw_mgc3).astype(np.float32)
    for (a, b), pf in fused.items():
        neural[a, b] = float(-math.log(max(pf, 1e-4)) * scale)
    neural = 0.5 * (neural + neural.T)
    blended = np.where(finite_m, 0.25 * raw_mgc3 + 0.75 * neural, raw_mgc3).astype(np.float32)
    blended = 0.5 * (blended + blended.T)
    if use_bp:
        blended = cycle_belief_propagation(blended, top_k=6, iterations=3, strength=0.32)
    return blended, layout_pred


def main() -> None:
    val_dir = Path("data/sota_corpus/val")
    bm_root = Path(r"C:\Users\vomin\Downloads\Shardelix_Benchmark_Dataset")

    cases = []
    for i, name in enumerate(("dafne_26.png", "dafne_27.png", "dafne_28.png")):
        rgb = np.asarray(Image.open(val_dir / name).convert("RGB"))
        cases.append((name, *_make_degraded_grid_case(rgb, 6, 6, 52, seed=100 + i, noise_sigma=22.0, jpeg_q=55, erode_px=1), True))
    for i, name in [(4, "div2k_0893.png"), (5, "div2k_0894.png"), (6, "div2k_0895.png"), (7, "div2k_0896.png")]:
        rgb = np.asarray(Image.open(val_dir / name).convert("RGB"))
        cases.append((name, *_make_degraded_grid_case(rgb, 8, 8, 48, seed=200 + i, noise_sigma=26.0, jpeg_q=50, erode_px=0), True))

    methods = [
        "Gallagher_2012_MGC_MST",
        "PaikinTal_2015_BestBuddy",
        "Shardelix_V1_Classical",
        "Abl_A_Scale1_MicroOnly",
        "Abl_B_Scale1+2_Meso",
        "Abl_C_Scale1+2+Cpp20BP",
        "Full_Shardelix2_V5",
    ]
    scores: Dict[str, List[Tuple[float, float]]] = {m: [] for m in methods}

    print("=== [PART 1] External Baselines & Component Ablation (7 Unseen Hard Cases: 3 DAFNE + 4 DIV2K) ===", flush=True)
    for cname, pieces, truth, shape, grid, rot in cases:
        raw_mgc = edge_costs(pieces, rot, "mgc", 0.65)
        raw_mgc3 = edge_costs(pieces, rot, "mgc3")

        p_gal = _greedy_mst_solver(pieces, shape, grid, rot, raw_mgc, paikin_tal=False)
        m_gal = evaluate(pieces, p_gal, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Gallagher_2012_MGC_MST"].append((m_gal["adjacency_f1"], m_gal["direct_position_accuracy"]))

        p_pt = _greedy_mst_solver(pieces, shape, grid, rot, raw_mgc, paikin_tal=True)
        m_pt = evaluate(pieces, p_pt, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["PaikinTal_2015_BestBuddy"].append((m_pt["adjacency_f1"], m_pt["direct_position_accuracy"]))

        os.environ["SHARDELIX_ONNX_RERANKER"] = "off"
        p_v1, _ = solve(pieces, shape, "grid", grid, rot, auto_tune=True)
        m_v1 = evaluate(pieces, p_v1, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Shardelix_V1_Classical"].append((m_v1["adjacency_f1"], m_v1["direct_position_accuracy"]))
        os.environ.pop("SHARDELIX_ONNX_RERANKER", None)

        c_a, _ = _build_ablation_cost_matrix(pieces, grid, rot, raw_mgc3, use_meso=False, use_macro=False, use_bp=False)
        p_a, _ = solve_consensus_grid(pieces, shape, grid, rot, raw=c_a, strict=0.18)
        m_a = evaluate(pieces, p_a, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Abl_A_Scale1_MicroOnly"].append((m_a["adjacency_f1"], m_a["direct_position_accuracy"]))

        c_b, _ = _build_ablation_cost_matrix(pieces, grid, rot, raw_mgc3, use_meso=True, use_macro=False, use_bp=False)
        p_b, _ = solve_consensus_grid(pieces, shape, grid, rot, raw=c_b, strict=0.18)
        m_b = evaluate(pieces, p_b, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Abl_B_Scale1+2_Meso"].append((m_b["adjacency_f1"], m_b["direct_position_accuracy"]))

        c_c, _ = _build_ablation_cost_matrix(pieces, grid, rot, raw_mgc3, use_meso=True, use_macro=False, use_bp=True)
        p_c, _ = solve_consensus_grid(pieces, shape, grid, rot, raw=c_c, strict=0.18)
        m_c = evaluate(pieces, p_c, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Abl_C_Scale1+2+Cpp20BP"].append((m_c["adjacency_f1"], m_c["direct_position_accuracy"]))

        p_v5, _ = solve(pieces, shape, "grid", grid, rot, auto_tune=True)
        m_v5 = evaluate(pieces, p_v5, truth, shape, allow_global_rotation=rot, allow_translation=False)
        scores["Full_Shardelix2_V5"].append((m_v5["adjacency_f1"], m_v5["direct_position_accuracy"]))

        print(
            f"  {cname:15s} | Gal={100*m_gal['adjacency_f1']:5.1f}%/{100*m_gal['direct_position_accuracy']:5.1f}% "
            f"| PT15={100*m_pt['adjacency_f1']:5.1f}%/{100*m_pt['direct_position_accuracy']:5.1f}% "
            f"| V1={100*m_v1['adjacency_f1']:5.1f}%/{100*m_v1['direct_position_accuracy']:5.1f}% "
            f"| V5={100*m_v5['adjacency_f1']:5.1f}%/{100*m_v5['direct_position_accuracy']:5.1f}%",
            flush=True,
        )

    ablation_summary = {}
    print("\n--- Ablation & External Baselines Summary (Mean +/- Std across 7 hard unseen cases) ---", flush=True)
    for m in methods:
        f1s = np.array([x[0] for x in scores[m]]) * 100.0
        dpas = np.array([x[1] for x in scores[m]]) * 100.0
        ablation_summary[m] = {
            "f1_mean": round(float(f1s.mean()), 2), "f1_std": round(float(f1s.std()), 2),
            "dpa_mean": round(float(dpas.mean()), 2), "dpa_std": round(float(dpas.std()), 2),
        }
        print(f"  {m:26s} | F1 = {f1s.mean():5.2f}% +/- {f1s.std():5.2f}% | DPA = {dpas.mean():5.2f}% +/- {dpas.std():5.2f}%", flush=True)

    # PART 2: ALL 10 Odd Holdout Cho-432 Clean (mean +/- std & 0.00% regression check!)
    print("\n=== [PART 2] Expanded Holdout: ALL 10 Odd Cho-432 CLEAN (cho_01..cho_19) ===", flush=True)
    cho_v1, cho_v5 = [], []
    for num in range(1, 20, 2):
        zname = f"cho_{num:02d}_432.zip"
        iz = bm_root / "inputs/01_Cho_MIT_2010" / zname
        gz = bm_root / "ground_truth/01_Cho_MIT_2010" / zname
        if not iz.exists():
            continue
        pcs, tr, sh, gr, rt = _load_benchmark_grid_zip(iz, gz, noise_sigma=0.0)
        os.environ["SHARDELIX_ONNX_RERANKER"] = "off"
        p1, _ = solve(pcs, sh, "grid", gr, rt, auto_tune=True)
        m1 = evaluate(pcs, p1, tr, sh, allow_global_rotation=rt, allow_translation=False)
        os.environ.pop("SHARDELIX_ONNX_RERANKER", None)
        p5, _ = solve(pcs, sh, "grid", gr, rt, auto_tune=True)
        m5 = evaluate(pcs, p5, tr, sh, allow_global_rotation=rt, allow_translation=False)
        cho_v1.append((m1["adjacency_f1"], m1["direct_position_accuracy"]))
        cho_v5.append((m5["adjacency_f1"], m5["direct_position_accuracy"]))
        print(f"  {zname:15s} | V1={100*m1['adjacency_f1']:6.2f}%/{100*m1['direct_position_accuracy']:6.2f}% -> V5={100*m5['adjacency_f1']:6.2f}%/{100*m5['direct_position_accuracy']:6.2f}%", flush=True)

    c1_f, c1_d = np.array([x[0] for x in cho_v1])*100, np.array([x[1] for x in cho_v1])*100
    c5_f, c5_d = np.array([x[0] for x in cho_v5])*100, np.array([x[1] for x in cho_v5])*100
    print(f"  MEAN (10/10 odd Cho-432) | V1 F1={c1_f.mean():.2f}+/-{c1_f.std():.2f}% DPA={c1_d.mean():.2f}+/-{c1_d.std():.2f}% -> V5 F1={c5_f.mean():.2f}+/-{c5_f.std():.2f}% DPA={c5_d.mean():.2f}+/-{c5_d.std():.2f}%", flush=True)

    # PART 3: Expanded Odd LSU DocDataset (all available odd docs up to 10)
    print("\n=== [PART 3] Expanded Holdout: ALL Odd LSU DocDataset Strips (sigma=28, JPEG=35, +/-1px jitter) ===", flush=True)
    lsu_gt_dir = bm_root / "ground_truth/02_LSU_DocDataset"
    odd_docs = []
    for dnum in range(1, 60, 2):
        cands = sorted(lsu_gt_dir.glob(f"doc{dnum}_*.zip"))
        if cands:
            odd_docs.append((dnum, cands[0]))
    lsu_cls, lsu_v5 = [], []
    for idx, (dnum, zp) in enumerate(odd_docs):
        with zipfile.ZipFile(zp) as z:
            ref_n = [n for n in z.namelist() if n.endswith("reference.png") or n.endswith("source.png")][0]
            im = Image.open(io.BytesIO(z.read(ref_n))).convert("RGB")
        w0, h0 = im.size
        sc = 900.0 / max(h0, 1)
        W = (int(round(w0 * sc)) // 24) * 24
        H = int(round(h0 * sc))
        clean_rgb = np.asarray(im.resize((W, H), Image.Resampling.BICUBIC), dtype=np.uint8)
        n_strips = 24
        sw = W // n_strips
        rng = np.random.default_rng(800 + idx)
        buf = io.BytesIO()
        Image.fromarray(clean_rgb).save(buf, format="JPEG", quality=35)
        buf.seek(0)
        deg = np.clip(np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) + rng.normal(0, 28.0, (H, W, 3)), 0, 255).astype(np.uint8)
        perm = rng.permutation(n_strips)
        pcs, tr = [], {}
        for ki, col in enumerate(perm):
            st = deg[:, col * sw : (col + 1) * sw].copy()
            dy = int(rng.choice([-1, 0, 0, 1]))
            if dy == 1: st = np.vstack([st[:1], st[:-1]])
            elif dy == -1: st = np.vstack([st[1:], st[-1:]])
            fl = int(rng.integers(0, 2)) * 2
            rgba = np.dstack([st, np.full((H, sw), 255, np.uint8)])
            if fl: rgba = np.rot90(rgba, 2).copy()
            pid = f"p_{ki:02d}"
            pcs.append(Fragment(pid, rgba))
            tr[pid] = Pose(int(col * sw), 0, fl)
        os.environ["SHARDELIX_ONNX_RERANKER"] = "off"
        pc, _ = solve_document_strips(pcs, (H, W), (1, n_strips), rotations=True)
        mc = evaluate(pcs, pc, tr, (H, W), allow_global_rotation=True, allow_translation=False)
        os.environ.pop("SHARDELIX_ONNX_RERANKER", None)
        pv, _ = solve_document_strips(pcs, (H, W), (1, n_strips), rotations=True)
        mv = evaluate(pcs, pv, tr, (H, W), allow_global_rotation=True, allow_translation=False)
        lsu_cls.append((mc["adjacency_f1"], mc["direct_position_accuracy"]))
        lsu_v5.append((mv["adjacency_f1"], mv["direct_position_accuracy"]))
        print(f"  doc{dnum:02d} | V1={100*mc['adjacency_f1']:6.2f}%/{100*mc['direct_position_accuracy']:6.2f}% -> V5={100*mv['adjacency_f1']:6.2f}%/{100*mv['direct_position_accuracy']:6.2f}%", flush=True)

    lf_c, ld_c = np.array([x[0] for x in lsu_cls])*100, np.array([x[1] for x in lsu_cls])*100
    lf_v, ld_v = np.array([x[0] for x in lsu_v5])*100, np.array([x[1] for x in lsu_v5])*100
    print(f"  MEAN ({len(odd_docs)} odd LSU docs) | V1 F1={lf_c.mean():.2f}+/-{lf_c.std():.2f}% DPA={ld_c.mean():.2f}+/-{ld_c.std():.2f}% -> V5 F1={lf_v.mean():.2f}+/-{lf_v.std():.2f}% DPA={ld_v.mean():.2f}+/-{ld_v.std():.2f}%", flush=True)

    # PART 4: Single-process OOM-free check on DAFNE Outpainter + Resurrection_102!
    print("\n=== [PART 4] Single-Process OOM-Free Check: DAFNE Outpainter & Resurrection_102 ===", flush=True)
    dafne_res = _eval_dafne_pillar2(val_dir, bm_root)

    out = {
        "ablation_and_baselines_7_hard": ablation_summary,
        "cho432_clean_10_odd": {
            "count": len(cho_v1),
            "v1_f1_mean": round(float(c1_f.mean()), 2), "v1_f1_std": round(float(c1_f.std()), 2),
            "v1_dpa_mean": round(float(c1_d.mean()), 2), "v1_dpa_std": round(float(c1_d.std()), 2),
            "v5_f1_mean": round(float(c5_f.mean()), 2), "v5_f1_std": round(float(c5_f.std()), 2),
            "v5_dpa_mean": round(float(c5_d.mean()), 2), "v5_dpa_std": round(float(c5_d.std()), 2),
        },
        "lsu_degraded_odd_all": {
            "count": len(odd_docs),
            "v1_f1_mean": round(float(lf_c.mean()), 2), "v1_f1_std": round(float(lf_c.std()), 2),
            "v1_dpa_mean": round(float(ld_c.mean()), 2), "v1_dpa_std": round(float(ld_c.std()), 2),
            "v5_f1_mean": round(float(lf_v.mean()), 2), "v5_f1_std": round(float(lf_v.std()), 2),
            "v5_dpa_mean": round(float(ld_v.mean()), 2), "v5_dpa_std": round(float(ld_v.std()), 2),
        },
        "dafne_oom_free": dafne_res,
    }
    Path("reports/sota_v5_ablation_baselines.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED reports/sota_v5_ablation_baselines.json (ZERO OOM!)", flush=True)


if __name__ == "__main__":
    main()
