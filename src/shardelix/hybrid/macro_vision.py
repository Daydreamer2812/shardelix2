"""Scale-2 & Scale-3 Macro-Vision Inference & 3-Scale Pyramid Fusion (SOTA V5).

Integrates:
  - Immerkær (1996) 2D Diagonal Wavelet Block-15th-Percentile Blind Noise Sensor
    (cleanly separates high-frequency textured photos from noisy/JPEG/scanned inputs).
  - Scale-2A `WholeTileRetriever` (`sota_tile_retriever.onnx`): O(N) 32x32 whole-tile
    illumination & horizon neighbor retrieval.
  - Scale-2B `GlobalCanvasCoViT` (`sota_global_covit.onnx`): 2D Vision Transformer on
    joined `32x64` 2-tile canvases `[T_a | rot180(T_b)]`.
  - Scale-3 `JPDVTGlobalLayoutViT` (`sota_layout_vit.onnx`): CVPR-2024 JPDVT / DiffAssemble
    inspired Global Set-to-Grid Transformer over all N puzzle pieces simultaneously,
    providing gauge-invariant co-gravity & 2D spatial flow priors.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

_MACRO_SESSION_CACHE: Dict[str, Tuple[float, Any]] = {}


def estimate_blind_noise_sigma(pieces: Sequence[Any]) -> float:
    """Immerkær (1996) 2D diagonal wavelet noise estimator on smoothest 15% 4x4 blocks.

    Returns estimated sensor/compression noise sigma on the `[0, 255]` RGB scale.
    Clean sharp photographs (even gravel/foliage) score `< 1.2`, whereas noisy,
    JPEG-compressed, or scanned puzzles score `>= 4.0`.
    """
    block_sigmas: List[float] = []
    for p in pieces[: min(96, len(pieces))]:
        a = p.rgba[:, :, :3].astype(np.float32)
        h, w = a.shape[:2]
        if h < 6 or w < 6:
            continue
        r = (
            a[:-2, :-2] - 2.0 * a[:-2, 1:-1] + a[:-2, 2:]
            - 2.0 * a[1:-1, :-2] + 4.0 * a[1:-1, 1:-1] - 2.0 * a[1:-1, 2:]
            + a[2:, :-2] - 2.0 * a[2:, 1:-1] + a[2:, 2:]
        )
        bh, bw = (h - 2) // 4, (w - 2) // 4
        if bh >= 1 and bw >= 1:
            sub = np.abs(r[: bh * 4, : bw * 4]).reshape(bh, 4, bw, 4, 3).mean(axis=(1, 3, 4))
            block_sigmas.extend((sub.ravel() * 0.208885).tolist())
        else:
            block_sigmas.append(float(np.median(np.abs(r))) * 0.2476)
    if not block_sigmas:
        return 0.0
    arr = np.sort(np.asarray(block_sigmas, dtype=np.float32))
    return float(np.percentile(arr, 15))


def _load_onnx_cached(filename: str):
    if os.environ.get("SHARDELIX_ONNX_RERANKER", "").strip().lower() in {"0", "off", "false", "none", "classical"}:
        return None
    cand = Path(__file__).resolve().parents[3] / "weights" / filename
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    mtime = cand.stat().st_mtime
    cached = _MACRO_SESSION_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        from shardelix.hybrid.onnx_utils import create_safe_onnx_session
        sess = create_safe_onnx_session(key, gpu_mem_limit_mb=1024)
        _MACRO_SESSION_CACHE[key] = (mtime, sess)
        return sess
    except Exception:
        return None


def _build_canonical_tiles_32(pieces: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute `(4N, 3, 32, 32)` right-facing canonical tiles `T` and `(N, 4, 3, 32, 32)` CW-rotated tiles.

    For piece `i` and directed edge `a = 4*i + s`:
      - `tiles_4rot[i, k]` = `resize32(rotCW(piece_i, k))` (`(3, 32, 32)` in `[0, 1]`)
      - `canon_T[4*i + s]` = `tiles_4rot[i, (1 - s) % 4]` (puts `side s` on the RIGHT!)
    """
    n = len(pieces)
    tiles_4rot = np.empty((n, 4, 3, 32, 32), dtype=np.float32)
    canon_T = np.empty((4 * n, 3, 32, 32), dtype=np.float32)
    for i, p in enumerate(pieces):
        im = Image.fromarray(p.rgba[:, :, :3]).resize((32, 32), Image.Resampling.BILINEAR)
        base = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
        for k_cw in range(4):
            rk = np.rot90(base, -k_cw) if k_cw else base
            chw = np.ascontiguousarray(rk.transpose(2, 0, 1), dtype=np.float32)
            tiles_4rot[i, k_cw] = chw
        for s in range(4):
            canon_T[4 * i + s] = tiles_4rot[i, (1 - s) & 3]
    return canon_T, tiles_4rot


def compute_macro_tile_similarity(canon_T: np.ndarray) -> Optional[np.ndarray]:
    """Run `WholeTileRetriever` (`sota_tile_retriever.onnx`) -> `(4N, 4N)` symmetric similarity."""
    sess = _load_onnx_cached("sota_tile_retriever.onnx")
    if sess is None or len(canon_T) == 0:
        return None
    iname = sess.get_inputs()[0].name
    oname = sess.get_outputs()[0].name
    from shardelix.hybrid.onnx_utils import run_onnx_safe
    model_path = str((Path(__file__).resolve().parents[3] / "weights" / "sota_tile_retriever.onnx").resolve())
    chunks = []
    for s0 in range(0, len(canon_T), 512):
        out = np.asarray(run_onnx_safe(sess, model_path, oname, {iname: canon_T[s0 : s0 + 512]}), dtype=np.float32)
        chunks.append(out)
    qk = np.concatenate(chunks, axis=0)
    d = qk.shape[1] // 2
    q, k = qk[:, :d], qk[:, d:]
    return (0.5 * (q @ k.T + k @ q.T)).astype(np.float32, copy=False)


def score_covit_canvases(canon_T: np.ndarray, candidate_pairs: Sequence[Tuple[int, int]]) -> Optional[Dict[Tuple[int, int], float]]:
    """Score candidate edge pairs `(a, b)` with `GlobalCanvasCoViT` on `[T[a] | rot180(T[b])]`."""
    sess = _load_onnx_cached("sota_global_covit.onnx")
    if sess is None or not candidate_pairs:
        return None
    # Since GlobalCanvasCoViT is 180-deg symmetric (`score(a,b) == score(b,a)`), only evaluate `a < b` once!
    unique_undirected = sorted({(min(a, b), max(a, b)) for a, b in candidate_pairs if a != b})
    if not unique_undirected:
        return {}
    T_180 = canon_T[:, :, ::-1, ::-1]
    n_u = len(unique_undirected)
    canv = np.empty((n_u, 3, 32, 64), dtype=np.float32)
    for idx, (a, b) in enumerate(unique_undirected):
        canv[idx, :, :, :32] = canon_T[a]
        canv[idx, :, :, 32:] = T_180[b]

    iname = sess.get_inputs()[0].name
    oname = sess.get_outputs()[0].name
    from shardelix.hybrid.onnx_utils import run_onnx_safe
    model_path = str((Path(__file__).resolve().parents[3] / "weights" / "sota_global_covit.onnx").resolve())
    logits_list = []
    for s0 in range(0, n_u, 256):
        raw = np.asarray(run_onnx_safe(sess, model_path, oname, {iname: canv[s0 : s0 + 256]}), dtype=np.float32)
        logits_list.append(raw.reshape(min(256, n_u - s0), -1).mean(axis=1))
    logits = np.concatenate(logits_list, axis=0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    out: Dict[Tuple[int, int], float] = {}
    for (a, b), p in zip(unique_undirected, probs):
        fp = float(p)
        out[(a, b)] = fp
        out[(b, a)] = fp
    return out


def infer_jpdvt_global_layout(tiles_4rot: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run `JPDVTGlobalLayoutViT` (`sota_layout_vit.onnx`) over all N pieces simultaneously.

    Returns:
      - `pred_yx`: `(N, 4, 2)` normalized `[y, x]` coordinates in `[0, 1]^2`
      - `pred_var`: `(N, 4)` spatial variance `> 0`
      - `grav_prob`: `(N, 4)` softmax probability that CW turn `k` restores upright orientation
    """
    sess = _load_onnx_cached("sota_layout_vit.onnx")
    if sess is None or len(tiles_4rot) < 4:
        return None
    iname = sess.get_inputs()[0].name
    oname = sess.get_outputs()[0].name
    from shardelix.hybrid.onnx_utils import run_onnx_safe
    model_path = str((Path(__file__).resolve().parents[3] / "weights" / "sota_layout_vit.onnx").resolve())
    out = np.asarray(run_onnx_safe(sess, model_path, oname, {iname: tiles_4rot}), dtype=np.float32)  # (N, 4, 4)
    pred_yx = out[:, :, :2]
    pred_var = np.maximum(out[:, :, 2], 1e-3)
    g_log = out[:, :, 3]
    g_log = g_log - g_log.max(axis=1, keepdims=True)
    g_exp = np.exp(g_log)
    grav_prob = g_exp / np.maximum(g_exp.sum(axis=1, keepdims=True), 1e-8)
    return pred_yx, pred_var, grav_prob


def score_jpdvt_pairwise_flow(
    pred_yx: np.ndarray,
    pred_var: np.ndarray,
    grav_prob: np.ndarray,
    grid: Tuple[int, int],
    candidate_pairs: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], float]:
    """Compute gauge-invariant (`90-deg` rotation-invariant) pairwise co-gravity + 2D spatial step score in `[0, 1]`."""
    rows, cols = grid
    dy_step = 1.0 / max(rows, 1)
    dx_step = 1.0 / max(cols, 1)
    # Step vector (dy, dx) from piece i to piece j when `[T_a | rot180(T_b)]` is rotated by g CW turns:
    # g=0: right (0, +dx), g=1: down (+dy, 0), g=2: left (0, -dx), g=3: up (-dy, 0)
    steps = np.array([[0.0, dx_step], [dy_step, 0.0], [0.0, -dx_step], [-dy_step, 0.0]], dtype=np.float32)

    unique_undir = sorted({(min(a, b), max(a, b)) for a, b in candidate_pairs if a // 4 != b // 4})
    if not unique_undir:
        return {}
    aa = np.array([u[0] for u in unique_undir], dtype=np.int32)
    bb = np.array([u[1] for u in unique_undir], dtype=np.int32)
    ii, sa = aa // 4, aa & 3
    jj, sb = bb // 4, bb & 3
    ra = (1 - sa) & 3
    rb = (3 - sb) & 3

    total_agree = np.zeros(len(unique_undir), dtype=np.float32)
    co_grav_sum = np.zeros(len(unique_undir), dtype=np.float32)

    for g in range(4):
        ui = (ra + g) & 3
        uj = (rb + g) & 3
        wi = grav_prob[ii, ui]
        wj = grav_prob[jj, uj]
        w_co = wi * wj
        dp = pred_yx[jj, uj] - pred_yx[ii, ui] - steps[g][None, :]
        dist2 = np.sum(dp * dp, axis=1)
        var_sum = pred_var[ii, ui] + pred_var[jj, uj] + 0.05
        spatial_k = np.exp(-dist2 / (2.0 * var_sum))
        total_agree += w_co * (0.40 + 0.60 * spatial_k)
        co_grav_sum += w_co

    # Random uniform baseline has sum_g (1/4)*(1/4) = 0.25 -> map smoothly around 0.25 into (0.15, 0.92)
    calibrated = 1.0 / (1.0 + np.exp(-5.0 * (total_agree - 0.22)))
    out: Dict[Tuple[int, int], float] = {}
    for idx_u, (a, b) in enumerate(unique_undir):
        val = float(calibrated[idx_u])
        out[(a, b)] = val
        out[(b, a)] = val
    return out


def polish_grid_with_jpdvt_layout(
    pieces: Sequence[Any],
    poses: Dict[str, Any],
    shape: Tuple[int, int],
    grid: Tuple[int, int],
    rotations: bool,
    raw_cost: np.ndarray,
    layout_pred: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    layout_weight: float = 0.35,
    rounds: int = 4,
) -> Tuple[Dict[str, Any], int]:
    """Checkerboard Hungarian refinement combining 4-neighbor seam energy + JPDVT global 2D pose unary."""
    from scipy.optimize import linear_sum_assignment
    from shardelix.reconstruction.common import Pose
    from shardelix.reconstruction.tiles.straight import _grid_bounds

    rows, cols = grid
    n = len(pieces)
    ys, xs = _grid_bounds(*shape, *grid)
    rh, cw = np.diff(ys), np.diff(xs)
    if len(set(rh)) != 1 or len(set(cw)) != 1 or (rotations and rh[0] != cw[0]):
        return poses, 0

    arr = np.full(grid, -1, dtype=np.int32)
    for i, p in enumerate(pieces):
        q = poses.get(p.id)
        if q is None:
            return poses, 0
        y = int(np.searchsorted(ys, q.y))
        x = int(np.searchsorted(xs, q.x))
        if not (0 <= y < rows and 0 <= x < cols) or ys[y] != q.y or xs[x] != q.x:
            return poses, 0
        arr[y, x] = 4 * i + (q.k & 3)
    if (arr < 0).any():
        return poses, 0

    pred_yx, pred_var, grav_prob = layout_pred
    finite = raw_cost[np.isfinite(raw_cost)]
    scale = max(float(np.median(finite)), 1e-6) if len(finite) else 1.0
    norm_c = np.where(np.isfinite(raw_cost), raw_cost / scale, 1e6).astype(np.float32)

    def _upright_coords(y_idx: np.ndarray, x_idx: np.ndarray, g: int) -> np.ndarray:
        yn = (y_idx + 0.5) / float(rows)
        xn = (x_idx + 0.5) / float(cols)
        if g == 0:
            return np.stack([yn, xn], axis=-1)
        if g == 1:
            return np.stack([xn, 1.0 - yn], axis=-1)
        if g == 2:
            return np.stack([1.0 - yn, 1.0 - xn], axis=-1)
        return np.stack([1.0 - xn, yn], axis=-1)

    # Identify which global 90-deg gauge `g*` best matches the assembled canvas
    yy_all, xx_all = np.indices(grid)
    ids_all = arr // 4
    ks_all = arr & 3
    best_g = 0
    best_g_score = -1e18
    g_max = 4 if rotations else 1
    for g in range(g_max):
        uk = (ks_all + g) & 3
        target_yx = _upright_coords(yy_all, xx_all, g)
        py = pred_yx[ids_all, uk]
        pv = pred_var[ids_all, uk] + 0.05
        gw = np.maximum(grav_prob[ids_all, uk], 0.02)
        sc = float(np.sum(0.45 * np.log(gw) - 0.5 * np.sum((py - target_yx) ** 2, axis=-1) / pv))
        if sc > best_g_score:
            best_g_score = sc
            best_g = g

    D = ((0, -1), (1, 0), (0, 1), (-1, 0))
    n_rot = 4 if rotations else 1
    total_moves = 0

    for _ in range(rounds):
        moved = 0
        for parity in (0, 1):
            ys_p, xs_p = np.where((yy_all + xx_all) % 2 == parity)
            m_slots = len(ys_p)
            if m_slots < 2:
                continue
            old_states = arr[ys_p, xs_p].copy()
            cand_ids = old_states // 4  # (M,)
            target_yx = _upright_coords(ys_p, xs_p, best_g)  # (M, 2)

            # Build (M_slots, M_pieces, n_rot) joint cost tensor
            C = np.zeros((m_slots, m_slots, n_rot), dtype=np.float32)
            for j_slot in range(m_slots):
                y, x = int(ys_p[j_slot]), int(xs_p[j_slot])
                # 1. 4-neighbor seam cost with fixed opposite-parity neighbors
                for d_dir, (dx, dy) in enumerate(D):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < rows and 0 <= nx < cols:
                        nb_state = int(arr[ny, nx])
                        b_edge = 4 * (nb_state // 4) + ((d_dir + 2 - (nb_state & 3)) & 3)
                        for r_k in range(n_rot):
                            a_edges = 4 * cand_ids + ((d_dir - r_k) & 3)
                            C[j_slot, :, r_k] += norm_c[a_edges, b_edge]

                # 2. JPDVT Global 2D coordinate & gravity unary cost
                tyx = target_yx[j_slot]  # (2,)
                for r_k in range(n_rot):
                    uk = (r_k + best_g) & 3
                    diff2 = np.sum((pred_yx[cand_ids, uk] - tyx[None, :]) ** 2, axis=-1)
                    v_u = pred_var[cand_ids, uk] + 0.06
                    grav_pen = -0.30 * np.log(np.maximum(grav_prob[cand_ids, uk], 0.03))
                    C[j_slot, :, r_k] += layout_weight * (0.5 * diff2 / v_u + grav_pen)

            low = C.min(axis=2)
            best_ori = C.argmin(axis=2)
            _, perm = linear_sum_assignment(low)
            base_e = float(sum(C[j_s, j_s, int(old_states[j_s]) & 3] for j_s in range(m_slots)))
            new_e = float(low[np.arange(m_slots), perm].sum())
            if new_e < base_e - 1e-5:
                new_states = 4 * cand_ids[perm] + best_ori[np.arange(m_slots), perm]
                diff_cnt = int(np.count_nonzero(new_states != old_states))
                if diff_cnt > 0:
                    arr[ys_p, xs_p] = new_states
                    moved += diff_cnt
        total_moves += moved
        if moved == 0:
            break

    if total_moves == 0:
        return poses, 0
    new_poses = {
        pieces[int(arr[y, x]) // 4].id: Pose(int(xs[x]), int(ys[y]), int(arr[y, x]) & 3)
        for y, x in np.ndindex(grid)
    }
    return new_poses, total_moves

