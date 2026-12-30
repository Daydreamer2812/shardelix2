"""Neuro-Symbolic Enhancer for Eroded Irregular & DAFNE Fresco SE(2) Reassembly.

Combines three strictly blind mechanisms (never modifying rendered fragment masks):
  1. Rotation-Invariant Pigment & Multi-Scale Crackle Outlier Detector: identifies
     foreign distractor shards in mixed collections (such as DAFNE's 15% outliers).
  2. FastHeteroscedasticRimOutpainter (`sota_rim_outpainter.onnx`): bridges 2-14 px
     eroded fresco gaps with inverse-variance uncertainty weighting `1 / (var_a + var_b + eps)`.
  3. Normal-Tangent Curved Arc Strip Reranking via `CrossAttentionSeamNet` (`sota_reranker.onnx`):
     samples `(32, 12, 3)` local boundary-aligned coordinate frames across arbitrary
     curved SE(2) seams and scores all candidate poses in one batched ONNX call.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from shardelix.hybrid.bridge import get_default_onnx_outpainter
from shardelix.hybrid.reranker import get_default_onnx_reranker

_SEMANTIC_BACKBONE_CACHE: Dict[str, Tuple[float, Any]] = {}


def _get_semantic_backbone_session():
    if os.environ.get("SHARDELIX_ONNX_RERANKER", "").strip().lower() in {"0", "off", "false", "none", "classical"}:
        return None
    cand = Path(__file__).resolve().parents[3] / "weights" / "sota_semantic_backbone.onnx"
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    mtime = cand.stat().st_mtime
    cached = _SEMANTIC_BACKBONE_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        from shardelix.hybrid.onnx_utils import create_safe_onnx_session
        sess = create_safe_onnx_session(key, gpu_mem_limit_mb=1024)
        _SEMANTIC_BACKBONE_CACHE[key] = (mtime, sess)
        return sess
    except Exception:
        return None


def _extract_rotation_invariant_semantic_embs(shapes: Sequence[Any], sess: Any) -> Optional[np.ndarray]:
    """Compute 4-rotation-pooled 576-D pretrained ConvNeXt embeddings per shard."""
    n = len(shapes)
    if n == 0 or sess is None:
        return None
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    batch = np.empty((n * 4, 3, 128, 128), dtype=np.float32)
    for i, sh in enumerate(shapes):
        rgba = sh.fragment.rgba
        mask = rgba[:, :, 3] > 0
        rgb = rgba[:, :, :3].copy()
        if mask.any():
            # Fill background with interior median color to eliminate silhouette shape bias!
            med_c = np.median(rgb[mask], axis=0).astype(np.uint8)
            rgb[~mask] = med_c
        im = Image.fromarray(rgb).resize((128, 128), Image.Resampling.BICUBIC)
        arr0 = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
        for k in range(4):
            rk = np.rot90(arr0, k) if k else arr0
            batch[4 * i + k] = rk.transpose(2, 0, 1)

    from shardelix.hybrid.onnx_utils import run_onnx_safe
    model_path = str((Path(__file__).resolve().parents[3] / "weights" / "sota_semantic_backbone.onnx").resolve())
    chunks = []
    for s0 in range(0, len(batch), 64):
        out = np.asarray(run_onnx_safe(sess, model_path, out_name, {inp_name: batch[s0 : s0 + 64]}), dtype=np.float32)
        chunks.append(out)
    embs4 = np.concatenate(chunks, axis=0).reshape(n, 4, -1)
    pooled = embs4.mean(axis=1)
    norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
    return (pooled / norms).astype(np.float32)


def compute_blind_distractor_zscores(shapes: Sequence[Any]) -> np.ndarray:
    """Return robust rotation-invariant pigment + pretrained ConvNeXt semantic outlier z-scores."""
    n = len(shapes)
    if n < 8:
        return np.zeros(n, dtype=np.float32)
    feats = []
    for sh in shapes:
        rgba = sh.fragment.rgba
        core = sh.core if sh.core.sum() >= 24 else sh.fragment.mask
        rgb = rgba[:, :, :3].astype(np.float32) * (1.0 / 255.0)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        rg = 0.5 * (r - g)
        by = 0.5 * (0.5 * (r + g) - b)
        lap1 = np.abs(ndi.laplace(y))
        lap2 = np.abs(ndi.gaussian_laplace(y, sigma=1.5))
        vals_y, vals_rg, vals_by = y[core], rg[core], by[core]
        q_y = np.percentile(vals_y, [15, 50, 85])
        q_rg = np.percentile(vals_rg, [15, 50, 85])
        q_by = np.percentile(vals_by, [15, 50, 85])
        tex = [
            float(np.median(lap1[core])),
            float(np.percentile(lap1[core], 85)),
            float(np.median(lap2[core])),
            float(np.std(vals_y)),
            float(np.std(vals_rg)),
            float(np.std(vals_by)),
        ]
        feats.append(np.r_[q_y, q_rg, q_by, tex])
    X = np.asarray(feats, dtype=np.float32)
    med = np.median(X, axis=0)
    mad = np.maximum(np.median(np.abs(X - med), axis=0) * 1.4826, 0.012)
    z_mat = np.abs(X - med) / mad
    top6 = np.sort(z_mat, axis=1)[:, -6:]
    z_pigment = np.sqrt(np.mean(top6 * top6, axis=1))

    # Fuse Pretrained Multi-Scale ConvNeXt Semantic Cluster Affinity when available
    sess = _get_semantic_backbone_session()
    embs = _extract_rotation_invariant_semantic_embs(shapes, sess) if sess is not None else None
    if embs is not None:
        sim = embs @ embs.T
        np.fill_diagonal(sim, -1.0)
        k_nn = min(12, max(2, n // 6))
        top_sim = np.sort(sim, axis=1)[:, -k_nn:].mean(axis=1)
        c_med = float(np.median(top_sim))
        c_mad = max(float(np.median(np.abs(top_sim - c_med))) * 1.4826, 0.015)
        # Shards with abnormally LOW affinity to the dominant fresco cluster get positive z_sem
        z_sem = np.maximum(0.0, (c_med - top_sim) / c_mad)
        return (0.52 * z_pigment + 0.78 * z_sem).astype(np.float32)

    return z_pigment.astype(np.float32)


def _sample_curved_arc_strip(
    ext_rgb: np.ndarray,
    pad: int,
    points: np.ndarray,
    inward: np.ndarray,
    center_idx: int,
    arc_fraction: float,
    *,
    outward_shift: float = 0.0,
    reverse_arc: bool = False,
    strip_len: int = 32,
    band: int = 12,
) -> np.ndarray:
    """Sample a `(32, 12, 3)` float32 `[0, 1]` strip along a curved irregular contour arc."""
    n_pts = len(points)
    half_span = max(4, min(n_pts // 3, int(round(0.5 * arc_fraction * n_pts))))
    offsets = np.linspace(-half_span, half_span, strip_len)
    if reverse_arc:
        offsets = -offsets
    idx = np.rint(center_idx + offsets).astype(int) % n_pts
    arc_pts = points[idx]  # (32, 2) in (x, y)
    arc_inw = inward[idx]  # (32, 2) unit inward normal
    depths = np.arange(band, dtype=np.float32) - outward_shift  # negative steps into outpainted rim!
    # coords: (32, 12, 2) in padded ext_rgb pixel coordinates
    coords = arc_pts[:, None, :] + arc_inw[:, None, :] * depths[None, :, None] + float(pad)
    yy = np.clip(coords[:, :, 1] - 0.5, 0.0, ext_rgb.shape[0] - 1.001)
    xx = np.clip(coords[:, :, 0] - 0.5, 0.0, ext_rgb.shape[1] - 1.001)
    out = np.stack(
        [ndi.map_coordinates(ext_rgb[:, :, c], [yy, xx], order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    return np.clip(out * (1.0 / 255.0), 0.0, 1.0).astype(np.float32)


def rescore_eroded_se2_candidates(
    shapes: Sequence[Any],
    profiles: Sequence[Any],
    candidates: List[Tuple[float, int, int, np.ndarray, np.ndarray, dict]],
) -> List[Tuple[float, int, int, np.ndarray, np.ndarray, dict]]:
    """Enhance eroded SE(2) candidate scores with Neural Outpainting, Cross-Attention & Distractor Gating."""
    if not candidates:
        return candidates
    reranker = get_default_onnx_reranker()
    outpainter = get_default_onnx_outpainter()
    if reranker is None and outpainter is None:
        return candidates

    outlier_z = compute_blind_distractor_zscores(shapes)
    pad = 14
    halo_cache = {}

    def get_halo(idx: int):
        if idx not in halo_cache:
            rgba = shapes[idx].fragment.rgba
            if outpainter is not None:
                halo_cache[idx] = outpainter.extrapolate(rgba, pad_px=pad)
            else:
                # Fallback fast EDT extension if outpainter weights aren't trained yet
                mask = np.pad(rgba[:, :, 3] > 0, pad)
                rgb = np.pad(rgba[:, :, :3].astype(np.float32), ((pad, pad), (pad, pad), (0, 0)))
                dist, near = ndi.distance_transform_edt(~mask, return_indices=True)
                ext = ndi.gaussian_filter(rgb[near[0], near[1]], (1.0, 1.0, 0))
                ext = np.where(mask[..., None], rgb, ext)
                var = np.where(mask, 0.0, (dist / 16.0) ** 2 * 0.08)
                halo_cache[idx] = (ext.astype(np.float32), var.astype(np.float32))
        return halo_cache[idx]

    batch_pairs = []
    halo_agreements = []

    for score, i, j, R, t, info in candidates:
        ext_i, var_i = get_halo(i)
        ext_j, var_j = get_halo(j)
        pi, pj = profiles[i], profiles[j]
        gap = float(info.get("median_gap", 0.0))
        # Shift 0..2.5 px outward into the neural outpainted halo when a physical gap exists!
        out_shift = min(2.5, max(0.0, 0.35 * gap)) if outpainter is not None else 0.0

        if reranker is not None:
            sa = _sample_curved_arc_strip(
                ext_i, pad, pi.points, pi.inward, int(info["arc_a"]), float(info["arc_fraction_a"]),
                outward_shift=out_shift, reverse_arc=False, strip_len=reranker.strip_len, band=reranker.band,
            )
            # Opposing arc on fragment j runs in opposite contour orientation -> reverse_arc=True aligns row t to row t!
            sb = _sample_curved_arc_strip(
                ext_j, pad, pj.points, pj.inward, int(info["arc_b"]), float(info["arc_fraction_b"]),
                outward_shift=out_shift, reverse_arc=True, strip_len=reranker.strip_len, band=reranker.band,
            )
            batch_pairs.append(np.concatenate([sa.transpose(2, 0, 1), sb.transpose(2, 0, 1)], axis=0))

        # Uncertainty-weighted midpoint halo consistency across the eroded gap
        if outpainter is not None and gap > 1.0:
            n_j = len(pj.points)
            h_span = max(3, min(n_j // 4, int(round(0.4 * float(info["arc_fraction_b"]) * n_j))))
            j_idx = (int(info["arc_b"]) + np.linspace(-h_span, h_span, 16).astype(int)) % n_j
            # Midpoint between j's rim and i's rim in j's frame & i's frame
            mid_j = pj.points[j_idx] - pj.inward[j_idx] * (0.5 * min(gap, 12.0))
            mid_i = mid_j @ R.T + t
            yj = np.clip(mid_j[:, 1] + pad - 0.5, 0, ext_j.shape[0] - 1.001)
            xj = np.clip(mid_j[:, 0] + pad - 0.5, 0, ext_j.shape[1] - 1.001)
            yi = np.clip(mid_i[:, 1] + pad - 0.5, 0, ext_i.shape[0] - 1.001)
            xi = np.clip(mid_i[:, 0] + pad - 0.5, 0, ext_i.shape[1] - 1.001)
            cj = np.stack([ndi.map_coordinates(ext_j[:, :, c], [yj, xj], order=1) for c in range(3)], axis=-1)
            ci = np.stack([ndi.map_coordinates(ext_i[:, :, c], [yi, xi], order=1) for c in range(3)], axis=-1)
            vj = ndi.map_coordinates(var_j, [yj, xj], order=1)
            vi = ndi.map_coordinates(var_i, [yi, xi], order=1)
            w = 1.0 / (vi + vj + 0.015)
            err = float(np.sum(w * np.mean(np.abs(ci - cj), axis=-1)) / max(float(np.sum(w)), 1e-6)) / 255.0
            halo_agreements.append(math.exp(-err / 0.12))
        else:
            halo_agreements.append(-1.0)

    neural_probs = np.full(len(candidates), 0.5, dtype=np.float32)
    if reranker is not None and batch_pairs:
        x_all = np.stack(batch_pairs, axis=0).astype(np.float32)
        from shardelix.hybrid.onnx_utils import run_onnx_safe
        chunks = []
        chunk = 128
        for s0 in range(0, len(x_all), chunk):
            out = np.asarray(
                run_onnx_safe(
                    reranker.session,
                    reranker.model_path,
                    reranker.output_name,
                    {reranker.input_name: x_all[s0 : s0 + chunk]},
                ),
                dtype=np.float32,
            )
            chunks.append(out.reshape(min(chunk, len(x_all) - s0), -1).mean(axis=1))
        logits = np.concatenate(chunks, axis=0)
        neural_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    rescored = []
    for idx_c, (score, i, j, R, t, info) in enumerate(candidates):
        p_seam = float(neural_probs[idx_c])
        h_sim = halo_agreements[idx_c]
        # Smooth multiplicative gain in [0.68, 1.48] so cycle-consistency geometry stays well-calibrated
        mult = 0.72 + 0.72 * p_seam
        if h_sim >= 0.0:
            mult *= (0.82 + 0.36 * h_sim)
        z_max = max(float(outlier_z[i]), float(outlier_z[j]))
        if z_max > 3.2:
            # Penalize suspected foreign distractor shards
            mult *= max(0.45, math.exp(-0.25 * (z_max - 3.2)))
        new_info = {
            **info,
            "neural_seam_prob": round(p_seam, 4),
            "distractor_z": round(z_max, 3),
        }
        if h_sim >= 0.0:
            new_info["halo_agreement"] = round(h_sim, 4)
        rescored.append((float(score * mult), i, j, R, t, new_info))
    return rescored
