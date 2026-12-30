"""Top-K Pairwise Edge Reranker (ONNXRuntime + Calibrated Multi-Scale Context).

Operates strictly on Top-K classical candidates (O(N * K)) instead of O(N^2),
inspecting a wide context strip (up to 16 px deep) on both sides of the seam to
capture color continuity, multi-scale gradient flow, and texture coherence.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage as ndi

from shardelix.hybrid.registry import DEFAULT_REGISTRY


def _extract_oriented_strip(rgba: np.ndarray, side: int, band: int = 12) -> np.ndarray:
    """Extract an oriented (L, band, 3) float32 strip in [0, 1] along side 0..3.

    Side convention matches tiles/consensus.py clockwise traversal:
      0: top, 1: right, 2: bottom, 3: left.
    Column 0 is the exact boundary pixel; column k moves k pixels inward.
    """
    a = rgba[:, :, :3].astype(np.float32) / 255.0
    if side == 0:
        z = a.transpose(1, 0, 2)
    elif side == 1:
        z = a[:, ::-1]
    elif side == 2:
        z = a[::-1, ::-1].transpose(1, 0, 2)
    else:
        z = a[::-1]
    d = min(band, z.shape[1])
    strip = z[:, :d, :]
    if d < band:
        pad = np.repeat(strip[:, -1:, :], band - d, axis=1)
        strip = np.concatenate([strip, pad], axis=1)
    return np.ascontiguousarray(strip)


def _to_opponent(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    rg = 0.5 * (r - g)
    by = 0.5 * (0.5 * (r + g) - b)
    return np.stack([y, rg, by], axis=-1)


class CalibratedMultiScaleReranker:
    """CPU-fast Top-K contextual edge reranker using multi-scale 12-px bands.

    Extracts perceptual opponent color continuity, multi-scale linear
    extrapolation residuals, along-edge derivative correlation, and low-pass
    context matching to score candidate seams in O(N * K).
    """

    name = "calibrated_multiscale"

    def __init__(self, band: int = 12, temperature: float = 0.28) -> None:
        self.band = max(4, int(band))
        self.temperature = max(1e-3, float(temperature))

    def _pair_energy(self, sa: np.ndarray, sb_rev: np.ndarray) -> float:
        # sa, sb_rev: (L, band, 3) in opponent color space; col 0 is seam boundary.
        # 1. Multi-scale Gaussian-smoothed boundary extrapolation (denoises sigma=20 noise)
        e_a_s1 = ndi.gaussian_filter1d(sa[:, :3, :].mean(axis=1), 0.8, axis=0)
        e_b_s1 = ndi.gaussian_filter1d(sb_rev[:, :3, :].mean(axis=1), 0.8, axis=0)
        c_near = float(np.mean(np.abs(e_a_s1 - e_b_s1)))

        # 2. Wide-band (band=12) linear extrapolation to seam midpoint (-0.5 px)
        d = sa.shape[1]
        t = np.arange(d, dtype=np.float32)
        w = np.exp(-t / 3.5)
        w = w / w.sum()
        tm = float(np.sum(w * t))
        var_t = max(float(np.sum(w * (t - tm) ** 2)), 1e-6)
        slope_a = np.sum(sa * (w * (t - tm))[None, :, None], axis=1) / var_t
        slope_b = np.sum(sb_rev * (w * (t - tm))[None, :, None], axis=1) / var_t
        pred_a = np.sum(sa * w[None, :, None], axis=1) + (-0.5 - tm) * slope_a
        pred_b = np.sum(sb_rev * w[None, :, None], axis=1) + (-0.5 - tm) * slope_b
        c_extrap = float(np.mean(np.abs(pred_a - pred_b)))

        # 3. Along-edge structural correlation (captures stripes/edges crossing seam)
        da = np.diff(e_a_s1, axis=0)
        db = np.diff(e_b_s1, axis=0)
        na = float(np.linalg.norm(da))
        nb = float(np.linalg.norm(db))
        if na > 1e-4 and nb > 1e-4:
            corr = float(np.sum(da * db) / (na * nb))
        else:
            corr = 0.0
        c_struct = 0.5 * (1.0 - corr)

        # 4. Macro context mean/std continuity over full band
        c_macro = float(np.mean(np.abs(sa.mean(axis=1) - sb_rev.mean(axis=1))))

        return 0.40 * c_near + 0.35 * c_extrap + 0.15 * c_struct + 0.10 * c_macro

    def score_pairs(self, pieces: Sequence[Any], candidate_pairs: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
        strip_cache: Dict[int, np.ndarray] = {}
        scores: Dict[Tuple[int, int], float] = {}
        for a, b in candidate_pairs:
            if a not in strip_cache:
                strip_cache[a] = _to_opponent(_extract_oriented_strip(pieces[a // 4].rgba, a % 4, self.band))
            if b not in strip_cache:
                strip_cache[b] = _to_opponent(_extract_oriented_strip(pieces[b // 4].rgba, b % 4, self.band))
            sa = strip_cache[a]
            sb = strip_cache[b]
            if sa.shape[0] != sb.shape[0]:
                scores[(a, b)] = 0.0
                continue
            energy = self._pair_energy(sa, sb[::-1])
            scores[(a, b)] = float(math.exp(-energy / self.temperature))
        return scores


class ONNXEdgeReranker:
    """Real ONNXRuntime Top-K Edge Reranker for plug-in neural models.

    Expects an ONNX model taking input tensor `pair_strips` of shape
    `(B, 6, L_fixed, band)` (concatenated RGB strips of edge A and reversed B)
    and returning `logits` of shape `(B, 1)` or `(B,)`.
    """

    name = "onnx_edge_reranker"

    def __init__(self, model_path: str, band: int = 12, strip_len: int = 32, providers: Optional[List[str]] = None) -> None:
        from shardelix.hybrid.onnx_utils import create_safe_onnx_session
        self.model_path = str(model_path)
        self.band = int(band)
        self.strip_len = int(strip_len)
        self.session = create_safe_onnx_session(self.model_path, providers=providers, gpu_mem_limit_mb=1024)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _resize_strip(self, s: np.ndarray) -> np.ndarray:
        if s.shape[0] == self.strip_len:
            return s.astype(np.float32, copy=False)
        idx = np.linspace(0.0, s.shape[0] - 1, self.strip_len, dtype=np.float32)
        i0 = np.floor(idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, s.shape[0] - 1)
        w = (idx - i0)[:, None, None]
        return (s[i0] * (1.0 - w) + s[i1] * w).astype(np.float32, copy=False)

    def score_pairs(self, pieces: Sequence[Any], candidate_pairs: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
        if not candidate_pairs:
            return {}
        strip_cache: Dict[int, np.ndarray] = {}
        n_pairs = len(candidate_pairs)
        x = np.empty((n_pairs, 6, self.strip_len, self.band), dtype=np.float32)
        for idx_p, (a, b) in enumerate(candidate_pairs):
            if a not in strip_cache:
                strip_cache[a] = self._resize_strip(_extract_oriented_strip(pieces[a // 4].rgba, a % 4, self.band))
            if b not in strip_cache:
                strip_cache[b] = self._resize_strip(_extract_oriented_strip(pieces[b // 4].rgba, b % 4, self.band))
            sa = strip_cache[a]
            sb = strip_cache[b][::-1]
            x[idx_p, :3] = sa.transpose(2, 0, 1)
            x[idx_p, 3:] = sb.transpose(2, 0, 1)

        from shardelix.hybrid.onnx_utils import run_onnx_safe
        logits_chunks = []
        chunk = 128
        for start in range(0, n_pairs, chunk):
            raw_out = np.asarray(
                run_onnx_safe(
                    self.session,
                    self.model_path,
                    self.output_name,
                    {self.input_name: x[start : start + chunk]},
                )
            )
            logits_chunks.append(raw_out.reshape(min(chunk, n_pairs - start), -1).mean(axis=1))
        logits = np.concatenate(logits_chunks, axis=0)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return {pair: float(p) for pair, p in zip(candidate_pairs, probs)}


_DEFAULT_ONNX_CACHE: Dict[str, Tuple[float, ONNXEdgeReranker]] = {}
_DEFAULT_ENCODER_CACHE: Dict[str, Tuple[float, "ONNXDualEncoderRetriever"]] = {}


class ONNXDualEncoderRetriever:
    """Fast O(N) Single-Edge Neural Retriever (`sota_edge_encoder.onnx`).

    Encodes all 4N oriented fragment edges in a single batched pass to `(4N, 128)`
    = `[q_fwd (64), k_rev (64)]` and computes the full symmetric `4N x 4N`
    cosine compatibility matrix `0.5 * (q @ k.T + k @ q.T)` in milliseconds,
    eliminating classical MGC Top-K recall loss on heavily degraded small tiles.
    """

    name = "onnx_dual_encoder"

    def __init__(self, model_path: str, band: int = 12, strip_len: int = 32, providers: Optional[List[str]] = None) -> None:
        from shardelix.hybrid.onnx_utils import create_safe_onnx_session
        self.model_path = str(model_path)
        self.band = int(band)
        self.strip_len = int(strip_len)
        self.session = create_safe_onnx_session(self.model_path, providers=providers, gpu_mem_limit_mb=384)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _resize_strip(self, s: np.ndarray) -> np.ndarray:
        if s.shape[0] == self.strip_len:
            return s.astype(np.float32, copy=False)
        idx = np.linspace(0.0, s.shape[0] - 1, self.strip_len, dtype=np.float32)
        i0 = np.floor(idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, s.shape[0] - 1)
        w = (idx - i0)[:, None, None]
        return (s[i0] * (1.0 - w) + s[i1] * w).astype(np.float32, copy=False)

    def similarity_matrix(self, pieces: Sequence[Any]) -> np.ndarray:
        m = 4 * len(pieces)
        if m == 0:
            return np.zeros((0, 0), dtype=np.float32)
        x = np.empty((m, 3, self.strip_len, self.band), dtype=np.float32)
        for i, p in enumerate(pieces):
            for side in range(4):
                st = self._resize_strip(_extract_oriented_strip(p.rgba, side, self.band))
                x[4 * i + side] = st.transpose(2, 0, 1)
        from shardelix.hybrid.onnx_utils import run_onnx_safe
        chunks = []
        chunk = 512
        for s in range(0, m, chunk):
            out = np.asarray(
                run_onnx_safe(
                    self.session,
                    self.model_path,
                    self.output_name,
                    {self.input_name: x[s : s + chunk]},
                ),
                dtype=np.float32,
            )
            chunks.append(out)
        qk = np.concatenate(chunks, axis=0)
        d = qk.shape[1] // 2
        q, k = qk[:, :d], qk[:, d:]
        sim = 0.5 * (q @ k.T + k @ q.T)
        return sim.astype(np.float32, copy=False)


def get_default_onnx_reranker() -> Optional[ONNXEdgeReranker]:
    """Auto-discover and cache `weights/sota_reranker.onnx` (or SHARDELIX_ONNX_RERANKER)."""
    import os
    from pathlib import Path

    env = os.environ.get("SHARDELIX_ONNX_RERANKER", "").strip()
    if env.lower() in {"0", "off", "false", "none", "classical"}:
        return None
    if env:
        cand = Path(env)
    else:
        repo_root = Path(__file__).resolve().parents[3]
        cand = repo_root / "weights" / "sota_reranker.onnx"
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    mtime = cand.stat().st_mtime
    cached = _DEFAULT_ONNX_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        inst = ONNXEdgeReranker(key)
        _DEFAULT_ONNX_CACHE[key] = (mtime, inst)
        return inst
    except Exception:
        return None


def get_default_onnx_encoder() -> Optional[ONNXDualEncoderRetriever]:
    """Auto-discover and cache `weights/sota_edge_encoder.onnx` (or SHARDELIX_ONNX_ENCODER)."""
    import os
    from pathlib import Path

    if os.environ.get("SHARDELIX_ONNX_RERANKER", "").strip().lower() in {"0", "off", "false", "none", "classical"}:
        return None
    env = os.environ.get("SHARDELIX_ONNX_ENCODER", "").strip()
    if env.lower() in {"0", "off", "false", "none"}:
        return None
    cand = Path(env) if env else (Path(__file__).resolve().parents[3] / "weights" / "sota_edge_encoder.onnx")
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    mtime = cand.stat().st_mtime
    cached = _DEFAULT_ENCODER_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        inst = ONNXDualEncoderRetriever(key)
        _DEFAULT_ENCODER_CACHE[key] = (mtime, inst)
        return inst
    except Exception:
        return None


def cycle_belief_propagation(
    costs: np.ndarray,
    *,
    top_k: int = 5,
    iterations: int = 2,
    strength: float = 0.30,
) -> np.ndarray:
    """2x2 Closed-Loop Geometric Belief Propagation over 4N directed edges.

    Uses native C++20 `fl_cycle_bp` (>1,000x faster) when available, with exact
    pure-Python fallback.
    """
    m = costs.shape[0]
    n = m // 4
    if n < 4 or iterations <= 0:
        return costs
    from shardelix.native_core import cycle_bp as _native_cycle_bp
    native_out = _native_cycle_bp(costs, top_k=top_k, iterations=iterations, strength=strength)
    if native_out is not None:
        return native_out
    cur = costs.copy()
    k = min(top_k, m - 1)
    if k < 2:
        return cur

    for _ in range(iterations):
        finite = cur[np.isfinite(cur)]
        if not len(finite):
            break
        scale = max(float(np.median(finite)), 1e-6)
        idx = np.argpartition(cur, k - 1, axis=1)[:, :k]
        idx = np.take_along_axis(idx, np.argsort(np.take_along_axis(cur, idx, axis=1), axis=1, kind="stable"), axis=1)
        val = np.take_along_axis(cur, idx, axis=1)
        second = np.maximum(val[:, min(1, k - 1)], scale * 1e-4)

        # Fast membership lookup per row's top-k
        top_sets = [set(int(x) for x in idx[row] if np.isfinite(cur[row, int(x)])) for row in range(m)]
        support: Dict[Tuple[int, int], float] = {}

        for i in range(n):
            for s in range(4):
                a = 4 * i + s
                c = 4 * i + (s + 1) % 4
                best_loop = None
                for b0 in idx[a, :k]:
                    b = int(b0)
                    j, t = divmod(b, 4)
                    if i == j or not np.isfinite(cur[a, b]):
                        continue
                    rj = (s + 2 - t) % 4
                    js = 4 * j + (s + 1 - rj) % 4
                    for e0 in idx[c, :k]:
                        e = int(e0)
                        l, u = divmod(e, 4)
                        if l in (i, j) or not np.isfinite(cur[c, e]):
                            continue
                        rl = (s + 3 - u) % 4
                        ls = 4 * l + (s - rl) % 4
                        tset_ls = top_sets[ls]
                        for f0 in idx[js, :k]:
                            f = int(f0)
                            z, v = divmod(f, 4)
                            if z in (i, j, l) or not np.isfinite(cur[js, f]):
                                continue
                            rz = (s + 3 - v) % 4
                            g = 4 * z + (s + 2 - rz) % 4
                            if g not in tset_ls:
                                continue
                            qs = [
                                float(cur[x, y] / max(math.sqrt(float(second[x] * second[y])), 1e-7))
                                for x, y in ((a, b), (c, e), (js, f), (ls, g))
                            ]
                            sc = max(qs) + 0.35 * sum(qs)
                            if best_loop is None or sc < best_loop[0]:
                                best_loop = (sc, ((a, b), (c, e), (js, f), (ls, g)))
                if best_loop is not None:
                    qloop = 1.0 / (1.0 + best_loop[0])
                    for x, y in best_loop[1]:
                        key = (min(x, y), max(x, y))
                        if qloop > support.get(key, 0.0):
                            support[key] = qloop

        if not support:
            break
        for (a, b), qloop in support.items():
            factor = math.exp(-strength * qloop)
            cur[a, b] *= factor
            cur[b, a] *= factor
    return cur


def compute_neural_cost_matrix(
    raw_costs: np.ndarray,
    pieces: Sequence[Any],
    reranker: Any,
    *,
    top_k: int = 24,
    retriever: Optional[ONNXDualEncoderRetriever] = None,
    grid: Optional[Tuple[int, int]] = None,
    return_layout: bool = False,
):
    """Compute SOTA V5 3-Scale Neural Seam Cost Matrix (Micro Seam + Meso 32x64 CoViT + Macro JPDVT Layout).

    Builds candidate shortlist from the 3-way Union:
      - Top-K Classical MGC3 (1-3px boundary)
      - Top-K Scale-1 `SeamDualEncoder` (12px border strip)
      - Top-K_tile Scale-2 `WholeTileRetriever` (32x32 full-tile lighting/horizon)
    and fuses probabilities from `CrossAttentionSeamNet`, `GlobalCanvasCoViT`, and `JPDVTGlobalLayoutViT`!
    """
    m = raw_costs.shape[0]
    finite_mask = np.isfinite(raw_costs)
    if not finite_mask.any():
        return (raw_costs.copy(), None) if return_layout else raw_costs.copy()
    k = min(top_k, m - 1)
    if k <= 0:
        return (raw_costs.copy(), None) if return_layout else raw_costs.copy()
    scale = max(float(np.median(raw_costs[finite_mask])), 1e-6)

    cand_set = set()
    for a in range(m):
        row = raw_costs[a]
        idx = np.argpartition(row, k - 1)[:k]
        for b in idx:
            if np.isfinite(row[b]) and a != b:
                cand_set.add((int(a), int(b)))
                cand_set.add((int(b), int(a)))

    use_onnx_stack = isinstance(reranker, ONNXEdgeReranker)
    if retriever is None and use_onnx_stack:
        retriever = get_default_onnx_encoder()
    sim_mat = None
    if retriever is not None and len(pieces) >= 4:
        try:
            sim_mat = retriever.similarity_matrix(pieces)
            sim_masked = np.where(finite_mask, sim_mat, -1e4)
            k_ret = min(k, m - 1)
            for a in range(m):
                row_s = sim_masked[a]
                idx_s = np.argpartition(-row_s, k_ret - 1)[:k_ret]
                for b in idx_s:
                    if finite_mask[a, b] and a != b:
                        cand_set.add((int(a), int(b)))
                        cand_set.add((int(b), int(a)))
        except Exception:
            sim_mat = None

    # Scale-2 & Scale-3 Macro-Vision Stack (when V5 ONNX models are present)
    canon_T = None
    tile_sim = None
    covit_probs = None
    layout_pred = None
    jpdvt_probs = None
    if use_onnx_stack and len(pieces) >= 4:
        try:
            from shardelix.hybrid.macro_vision import (
                _build_canonical_tiles_32,
                compute_macro_tile_similarity,
                infer_jpdvt_global_layout,
                score_covit_canvases,
                score_jpdvt_pairwise_flow,
            )
            canon_T, tiles_4rot = _build_canonical_tiles_32(pieces)
            tile_sim = compute_macro_tile_similarity(canon_T)
            if tile_sim is not None:
                ts_masked = np.where(finite_mask, tile_sim, -1e4)
                k_t = min(max(8, k // 2), m - 1)
                for a in range(m):
                    idx_t = np.argpartition(-ts_masked[a], k_t - 1)[:k_t]
                    for b in idx_t:
                        if finite_mask[a, b] and a != b:
                            cand_set.add((int(a), int(b)))
                            cand_set.add((int(b), int(a)))
            if len(pieces) <= 512:
                layout_pred = infer_jpdvt_global_layout(tiles_4rot)
        except Exception:
            canon_T = None

    if not cand_set:
        return (raw_costs.copy(), layout_pred) if return_layout else raw_costs.copy()

    sorted_cands = sorted(cand_set)
    probs = reranker.score_pairs(pieces, sorted_cands)

    if canon_T is not None:
        try:
            from shardelix.hybrid.macro_vision import score_covit_canvases, score_jpdvt_pairwise_flow
            covit_probs = score_covit_canvases(canon_T, sorted_cands)
            if layout_pred is not None and grid is not None:
                jpdvt_probs = score_jpdvt_pairwise_flow(*layout_pred, grid, sorted_cands)
        except Exception:
            covit_probs = None

    fused_probs: Dict[Tuple[int, int], float] = {}
    for (a, b), p in probs.items():
        if not finite_mask[a, b]:
            continue
        p_micro = 0.5 * (p + probs.get((b, a), p))
        if sim_mat is not None:
            p_enc = float(1.0 / (1.0 + math.exp(-6.0 * float(sim_mat[a, b]))))
            p_micro = 0.85 * p_micro + 0.15 * p_enc

        p_total = p_micro
        if covit_probs is not None and (a, b) in covit_probs:
            p_meso = covit_probs[(a, b)]
            if tile_sim is not None:
                p_t = float(1.0 / (1.0 + math.exp(-5.0 * float(tile_sim[a, b]))))
                p_meso = 0.82 * p_meso + 0.18 * p_t
            # Geometric-arithmetic fusion: rewards pairs verified at BOTH micro-seam AND 32x64 macro-canvas,
            # while still rescuing smooth sky/fresco seams where micro-seam is 0.50 neutral!
            p_total = 0.62 * p_micro + 0.38 * p_meso
        if jpdvt_probs is not None and (a, b) in jpdvt_probs:
            p_total = 0.88 * p_total + 0.12 * jpdvt_probs[(a, b)]
        fused_probs[(a, b)] = p_total

    min_cand_p = min(fused_probs.values()) if fused_probs else 0.02
    p_outside = max(min(0.015, min_cand_p * 0.5), 1e-4)
    outside_neural_cost = -math.log(p_outside) * scale

    neural = np.where(finite_mask, outside_neural_cost, raw_costs).astype(np.float32)
    for (a, b), p_f in fused_probs.items():
        neural[a, b] = float(-math.log(max(p_f, 1e-4)) * scale)
    neural = 0.5 * (neural + neural.T)
    return (neural, layout_pred) if return_layout else neural


def rerank_cost_matrix(
    raw_costs: np.ndarray,
    pieces: Sequence[Any],
    reranker: Any,
    *,
    top_k: int = 16,
    alpha: float = 0.35,
    retriever: Optional[ONNXDualEncoderRetriever] = None,
    loop_bp_iters: int = 0,
    bp_strength: float = 0.28,
) -> np.ndarray:
    """Fuse classical MGC cost matrix with Dual-Encoder Retrieval + Top-K Cross-Attention Reranker."""
    finite_mask = np.isfinite(raw_costs)
    if not finite_mask.any():
        return raw_costs.copy()
    neural = compute_neural_cost_matrix(raw_costs, pieces, reranker, top_k=top_k, retriever=retriever)
    out = np.where(finite_mask, (1.0 - alpha) * raw_costs + alpha * neural, raw_costs).astype(np.float32)
    out = 0.5 * (out + out.T)
    if loop_bp_iters > 0:
        out = cycle_belief_propagation(out, top_k=5, iterations=loop_bp_iters, strength=bp_strength)
    return out


DEFAULT_REGISTRY.register_reranker("calibrated_multiscale", CalibratedMultiScaleReranker)
DEFAULT_REGISTRY.register_reranker("onnx_edge_reranker", ONNXEdgeReranker)
