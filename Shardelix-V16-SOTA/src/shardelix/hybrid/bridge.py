"""Uncertainty-Aware Generative / Multi-Method Extrapolation Bridge.

Extrapolates eroded fragment boundaries strictly into a temporary comparison
buffer (never painted into the final honest reconstruction) and computes a
pixel-wise epistemic uncertainty map sigma^2(x, y) from an ensemble of
independent extrapolators (Telea FMM, Navier-Stokes PDE, and Nearest-EDT) or
multi-sample ONNX outpainting.
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from scipy import ndimage as ndi

from shardelix.hybrid.registry import DEFAULT_REGISTRY


class UncertaintyEnsembleBridge:
    """Multi-method extrapolation bridge with pixel-wise variance uncertainty.

    Combines 3 complementary physical models outside the observed mask:
      1. Fast Marching Method (Telea, cv2.INPAINT_TELEA)
      2. Fluid-dynamics Navier-Stokes PDE (cv2.INPAINT_NS)
      3. Anisotropic Gaussian-smoothed Euclidean Distance Transform extension
    Pixels where all 3 models agree have low variance -> high reliability weight
    w(x, y) = 1 / (sigma^2(x, y) + eps). Ambiguous regions auto-downweight.
    """

    name = "uncertainty_ensemble"

    def __init__(self, inpaint_radius: int = 5) -> None:
        self.inpaint_radius = max(2, int(inpaint_radius))

    def extrapolate(self, rgba: np.ndarray, pad_px: int = 24) -> Tuple[np.ndarray, np.ndarray]:
        import cv2
        pad = max(4, int(pad_px))
        mask = np.pad(rgba[:, :, 3] > 0, pad)
        rgb = np.pad(rgba[:, :, :3].astype(np.uint8), ((pad, pad), (pad, pad), (0, 0)))

        # Only inpaint within pad_px of the observed fragment boundary
        dist, nearest = ndi.distance_transform_edt(~mask, return_indices=True)
        ring = (~mask) & (dist <= pad)
        inpaint_mask = ring.astype(np.uint8) * 255

        # Model 1: Telea Fast Marching
        m_telea = cv2.inpaint(rgb, inpaint_mask, self.inpaint_radius, cv2.INPAINT_TELEA).astype(np.float32)
        # Model 2: Navier-Stokes PDE
        m_ns = cv2.inpaint(rgb, inpaint_mask, self.inpaint_radius, cv2.INPAINT_NS).astype(np.float32)
        # Model 3: Smoothed EDT foreground extension
        edt_rgb = rgb[nearest[0], nearest[1]].astype(np.float32)
        m_edt = ndi.gaussian_filter(edt_rgb, (1.5, 1.5, 0))

        stack = np.stack([m_telea, m_ns, m_edt], axis=0)  # (3, H, W, 3)
        mean_rgb = stack.mean(axis=0)
        # Epistemic variance across models (normalized to [0, 1] RGB scale)
        var_map = np.mean(np.var(stack / 255.0, axis=0), axis=-1)
        # Zero uncertainty inside observed material; smooth distance decay outside
        var_map = np.where(mask, 0.0, var_map + (dist / max(pad, 1.0)) ** 2 * 0.05)
        mean_rgb = np.where(mask[..., None], rgb.astype(np.float32), mean_rgb)
        return mean_rgb.astype(np.float32), var_map.astype(np.float32)


class ONNXRimOutpainterBridge:
    """Fast (<2 ms/shard) Heteroscedastic Neural Rim Outpainter (`sota_rim_outpainter.onnx`).

    Predicts both extrapolated RGB and pixel-wise uncertainty variance `sigma^2(x, y)`
    in a padded halo around eroded irregular fragments (strictly for pose scoring).
    """

    name = "onnx_rim_outpainter"

    def __init__(self, model_path: str, providers: Optional[list] = None) -> None:
        import onnxruntime as ort
        self.model_path = str(model_path)
        if providers is None:
            avail = set(ort.get_available_providers())
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def extrapolate(self, rgba: np.ndarray, pad_px: int = 16) -> Tuple[np.ndarray, np.ndarray]:
        pad = max(4, int(pad_px))
        mask = np.pad(rgba[:, :, 3] > 0, pad)
        rgb = np.pad(rgba[:, :, :3].astype(np.float32) * (1.0 / 255.0), ((pad, pad), (pad, pad), (0, 0)))
        rgb[~mask] = 0.0
        dist = np.clip(ndi.distance_transform_edt(~mask).astype(np.float32) / 16.0, 0.0, 1.0)

        H, W = mask.shape
        ph = (4 - H % 4) % 4
        pw = (4 - W % 4) % 4
        inp = np.concatenate([rgb.transpose(2, 0, 1), mask[None].astype(np.float32), dist[None]], axis=0)
        if ph or pw:
            inp = np.pad(inp, ((0, 0), (0, ph), (0, pw)), mode="edge")
        out = np.asarray(self.session.run([self.output_name], {self.input_name: inp[None].astype(np.float32)})[0][0], dtype=np.float32)
        out = out[:, :H, :W]
        pred_rgb = np.clip(out[:3].transpose(1, 2, 0) * 255.0, 0.0, 255.0)
        var_map = np.where(mask, 0.0, np.maximum(out[3], 0.0))
        pred_rgb = np.where(mask[..., None], np.pad(rgba[:, :, :3].astype(np.float32), ((pad, pad), (pad, pad), (0, 0))), pred_rgb)
        return pred_rgb.astype(np.float32), var_map.astype(np.float32)


_DEFAULT_OUTPAINTER_CACHE: dict = {}


def get_default_onnx_outpainter() -> Optional[ONNXRimOutpainterBridge]:
    import os
    from pathlib import Path

    if os.environ.get("SHARDELIX_ONNX_RERANKER", "").strip().lower() in {"0", "off", "false", "none", "classical"}:
        return None
    env = os.environ.get("SHARDELIX_ONNX_OUTPAINTER", "").strip()
    if env.lower() in {"0", "off", "false", "none"}:
        return None
    cand = Path(env) if env else (Path(__file__).resolve().parents[3] / "weights" / "sota_rim_outpainter.onnx")
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    mtime = cand.stat().st_mtime
    cached = _DEFAULT_OUTPAINTER_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        inst = ONNXRimOutpainterBridge(key)
        _DEFAULT_OUTPAINTER_CACHE[key] = (mtime, inst)
        return inst
    except Exception:
        return None


def uncertainty_weighted_seam_distance(
    ext_a: np.ndarray,
    var_a: np.ndarray,
    ext_b: np.ndarray,
    var_b: np.ndarray,
    eps: float = 0.01,
) -> float:
    """Compute inverse-variance weighted L1 distance between two aligned extrapolated patches."""
    w = 1.0 / (var_a + var_b + eps)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-9:
        return 1.0
    diff = np.mean(np.abs(ext_a - ext_b), axis=-1) / 255.0
    return float(np.sum(w * diff) / w_sum)


DEFAULT_REGISTRY.register_bridge("uncertainty_ensemble", UncertaintyEnsembleBridge)
DEFAULT_REGISTRY.register_bridge("onnx_rim_outpainter", ONNXRimOutpainterBridge)
