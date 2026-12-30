"""High-Resolution Ink-Weighted Sliding-Window Neural Strip Reranker for Documents.

Instead of downsampling a 1,200-px tall document page edge into a blurry 32-px
vector (which destroys 10pt text baselines and fine strokes), this module:
  1. Locates the Top-M highest-ink 32-px horizontal text-line windows along the
     document height.
  2. Extracts full-resolution `(32, 12, 3)` right-border and left-border strips
     at those exact text-line windows (with optional +/-1 px vertical scan-jitter
     tolerance on degraded/physical scans).
  3. Scores Top-K classical strip candidates in one batched ONNX pass through
     `CrossAttentionSeamNet` (`sota_reranker.onnx`), weighting windows by ink
     density and preserving rank safety outside Top-K.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np

from shardelix.hybrid.reranker import ONNXEdgeReranker, get_default_onnx_reranker


def _select_ink_windows(work_imgs: Sequence[np.ndarray], win_h: int = 32, max_windows: int = 10) -> List[int]:
    """Select non-overlapping 32-px vertical y-offsets with strongest text/ink activity."""
    min_h = min(x.shape[0] for x in work_imgs)
    if min_h <= win_h:
        return [0]
    # Aggregate ink activity near left/right boundaries across all strips
    prof = np.zeros(min_h, dtype=np.float32)
    for im in work_imgs:
        d = min(6, im.shape[1])
        prof += im[:min_h, :d].mean(axis=1) + im[:min_h, -d:].mean(axis=1)
    # Sliding window sum of size win_h
    csum = np.r_[0.0, np.cumsum(prof)]
    wsum = csum[win_h:] - csum[:-win_h]
    order = np.argsort(-wsum)
    chosen: List[int] = []
    min_sep = max(12, (win_h * 3) // 4)
    for y0 in order:
        y = int(y0)
        if all(abs(y - c) >= min_sep for c in chosen):
            chosen.append(y)
            if len(chosen) >= max_windows:
                break
    if not chosen:
        chosen = [int(y) for y in np.linspace(0, min_h - win_h, min(max_windows, max(1, min_h // win_h)))]
    chosen.sort()
    return chosen


def _extract_strip_band(rgb: np.ndarray, right: bool, y0: int, win_h: int = 32, band: int = 12) -> np.ndarray:
    """Return `(32, band, 3)` float32 strip in `[0, 1]` where col 0 is exact seam boundary."""
    h = rgb.shape[0]
    if h < win_h:
        idx = np.linspace(0.0, max(0, h - 1), win_h, dtype=np.float32)
        i0 = np.floor(idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, max(0, h - 1))
        w = (idx - i0)[:, None, None]
        crop = rgb[i0] * (1.0 - w) + rgb[i1] * w
    else:
        y = max(0, min(y0, h - win_h))
        crop = rgb[y : y + win_h]
    z = crop[:, ::-1, :] if right else crop
    d = min(band, z.shape[1])
    st = z[:, :d, :]
    if d < band:
        st = np.concatenate([st, np.repeat(st[:, -1:, :], band - d, axis=1)], axis=1)
    return np.ascontiguousarray(st, dtype=np.float32)


def rerank_document_strip_costs(
    raw: np.ndarray,
    work_rgb: Sequence[np.ndarray],
    work_imgs: Sequence[np.ndarray],
    *,
    rotations: bool = False,
    top_k: int = 8,
    alpha: float = 0.30,
    allow_jitter: bool = False,
    reranker: Optional[ONNXEdgeReranker] = None,
) -> np.ndarray:
    """Rerank upright `(N, N)` or 180-deg oriented `(2, 2, N, N)` document strip costs."""
    n = len(work_rgb)
    if n < 3:
        return raw
    if reranker is None:
        reranker = get_default_onnx_reranker()
    if reranker is None:
        return raw

    win_h = reranker.strip_len
    band = reranker.band
    windows = _select_ink_windows(work_imgs, win_h=win_h, max_windows=10)
    shifts = (-1, 0, 1) if allow_jitter else (0,)

    def _rerank_2d(mat: np.ndarray, rgb_left_src: Sequence[np.ndarray], rgb_right_src: Sequence[np.ndarray],
                   ink_left_src: Sequence[np.ndarray], ink_right_src: Sequence[np.ndarray]) -> np.ndarray:
        """Rerank directed cost matrix `mat[i, j]` = cost(right of `i` -> left of `j`)."""
        finite = np.isfinite(mat)
        if not finite.any():
            return mat.copy()
        scale = max(float(np.median(mat[finite])), 1e-6)
        k = min(top_k, n - 1)
        cands: List[Tuple[int, int]] = []
        cand_set = set()
        for i in range(n):
            row = np.argsort(mat[i])[:k]
            for j in row:
                if i != int(j) and finite[i, int(j)] and (i, int(j)) not in cand_set:
                    cand_set.add((i, int(j)))
                    cands.append((i, int(j)))
        for j in range(n):
            col = np.argsort(mat[:, j])[:k]
            for i in col:
                if int(i) != j and finite[int(i), j] and (int(i), j) not in cand_set:
                    cand_set.add((int(i), j))
                    cands.append((int(i), j))
        if not cands:
            return mat.copy()

        # Pre-extract windows for right edges of `rgb_right_src` and left edges of `rgb_left_src`
        # Note: in CrossAttentionSeamNet, pair_strips = [sa, sb] where row t of sa faces row t of sb!
        # Here both _extract_strip_band(..., right=True) and right=False have row t = top-to-bottom y!
        # So row t ALREADY faces row t directly (no vertical flip needed between right-of-i and left-of-j)!
        r_strips = {}
        r_weights = {}
        for i in range(n):
            r_strips[i] = [_extract_strip_band(rgb_right_src[i], True, y0, win_h, band).transpose(2, 0, 1) for y0 in windows]
            d_i = min(4, ink_right_src[i].shape[1])
            r_weights[i] = np.array([float(ink_right_src[i][max(0, min(y0, ink_right_src[i].shape[0]-win_h)):max(0, min(y0, ink_right_src[i].shape[0]-win_h))+win_h, -d_i:].mean()) for y0 in windows], dtype=np.float32)

        l_strips = {}
        l_weights = {}
        for j in range(n):
            l_strips[j] = {
                dy: [_extract_strip_band(rgb_left_src[j], False, y0 + dy, win_h, band).transpose(2, 0, 1) for y0 in windows]
                for dy in shifts
            }
            d_j = min(4, ink_left_src[j].shape[1])
            l_weights[j] = np.array([float(ink_left_src[j][max(0, min(y0, ink_left_src[j].shape[0]-win_h)):max(0, min(y0, ink_left_src[j].shape[0]-win_h))+win_h, :d_j].mean()) for y0 in windows], dtype=np.float32)

        mw = len(windows)
        ns = len(shifts)
        total_batch = len(cands) * ns * mw
        batch_x = np.empty((total_batch, 6, win_h, band), dtype=np.float32)
        ptr = 0
        for (i, j) in cands:
            rs = r_strips[i]
            for dy in shifts:
                ls = l_strips[j][dy]
                for w_i in range(mw):
                    batch_x[ptr, :3] = rs[w_i]
                    batch_x[ptr, 3:] = ls[w_i]
                    ptr += 1

        from shardelix.hybrid.onnx_utils import run_onnx_safe
        logits_list = []
        chunk = 128
        for s0 in range(0, total_batch, chunk):
            out = np.asarray(
                run_onnx_safe(
                    reranker.session,
                    reranker.model_path,
                    reranker.output_name,
                    {reranker.input_name: batch_x[s0 : s0 + chunk]},
                ),
                dtype=np.float32,
            )
            logits_list.append(out.reshape(min(chunk, total_batch - s0), -1).mean(axis=1))
        probs_all = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(logits_list, axis=0), -30.0, 30.0)))
        probs_all = probs_all.reshape(len(cands), ns, mw)

        pair_probs = {}
        for idx_c, (i, j) in enumerate(cands):
            # Weight windows where at least one side has dark ink strokes crossing/approaching seam!
            w_ij = 0.02 + np.maximum(r_weights[i], l_weights[j])
            w_ij = w_ij / w_ij.sum()
            best_p = 0.0
            for s_i, dy in enumerate(shifts):
                p_win = float(np.sum(probs_all[idx_c, s_i] * w_ij))
                if dy != 0:
                    p_win *= 0.96  # tiny penalty for 1-px vertical jitter
                if p_win > best_p:
                    best_p = p_win
            pair_probs[(i, j)] = best_p

        min_p = min(pair_probs.values()) if pair_probs else 0.02
        p_out = max(min(0.015, min_p * 0.5), 1e-4)
        out_cost = -math.log(p_out) * scale
        res = np.where(finite, (1.0 - alpha) * mat + alpha * out_cost, mat).astype(np.float64)
        for (i, j), p_ij in pair_probs.items():
            res[i, j] = (1.0 - alpha) * mat[i, j] + alpha * (-math.log(max(p_ij, 1e-4)) * scale)
        return res

    if not rotations:
        return _rerank_2d(raw, work_rgb, work_rgb, work_imgs, work_imgs)

    # Rotated 180-deg document tensor A[s_i, s_j, i, j]:
    # s=0 is upright `x`, s=1 is 180-deg rotated `x[::-1, ::-1]`!
    flip_rgb = [x[::-1, ::-1] for x in work_rgb]
    flip_ink = [x[::-1, ::-1] for x in work_imgs]
    srcs_rgb = (work_rgb, flip_rgb)
    srcs_ink = (work_imgs, flip_ink)
    A = raw.copy()
    A[0, 0] = _rerank_2d(raw[0, 0], srcs_rgb[0], srcs_rgb[0], srcs_ink[0], srcs_ink[0])
    A[1, 1] = A[0, 0].T
    A[0, 1] = _rerank_2d(raw[0, 1], srcs_rgb[1], srcs_rgb[0], srcs_ink[1], srcs_ink[0])
    A[1, 0] = _rerank_2d(raw[1, 0], srcs_rgb[0], srcs_rgb[1], srcs_ink[0], srcs_ink[1])
    return A
