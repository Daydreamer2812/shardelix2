"""GPU Foundation-Model Plugins for Shardelix-Hybrid (Tier 3 Full Neuro-Symbolic).

Provides lazy-imported GPU adapters so CPU-only/WASM environments stay zero-dependency:
  1. DINOv2SemanticProposer: extracts multi-rotation DINOv2 embeddings from the
     eroded interior (>=3 px) of damaged fragments to filter distractors and
     propose high-recall semantic neighbor pairs for DAFNE / eroded scans.
  2. DiffusionUncertaintyBridge: runs M stochastic inpainting/outpainting samples
     around eroded fragment rims (strictly for pose scoring, never painted into
     final assembly) to produce (mean_rgb, epistemic_variance_map).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from shardelix.hybrid.registry import DEFAULT_REGISTRY


class DINOv2SemanticProposer:
    """Rotation-robust DINOv2 interior feature proposer for damaged/eroded scans."""

    name = "dinov2_proposer"

    def __init__(self, model_name: str = "dinov2_vitb14", device: Optional[str] = None) -> None:
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = torch.hub.load("facebookresearch/dinov2", model_name).to(self.device).eval()

    def _embed_fragment(self, rgba: np.ndarray) -> np.ndarray:
        torch = self.torch
        # Fill exterior with mean interior color to prevent black-background bias
        mask = rgba[:, :, 3] > 0
        rgb = rgba[:, :, :3].copy()
        if mask.any():
            mean_c = rgb[mask].mean(axis=0).astype(np.uint8)
            rgb[~mask] = mean_c
        im = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BICUBIC)
        vecs = []
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        with torch.no_grad():
            for k in range(4):
                arr = np.asarray(im.rotate(90 * k), dtype=np.float32) / 255.0
                arr = ((arr - mean) / std).transpose(2, 0, 1)[None]
                t = torch.from_numpy(arr).to(self.device)
                v = self.model(t).cpu().numpy()[0]
                v = v / (np.linalg.norm(v) + 1e-8)
                vecs.append(v)
        # Rotation-invariant pooled embedding
        avg = np.mean(vecs, axis=0)
        return (avg / (np.linalg.norm(avg) + 1e-8)).astype(np.float32)

    def propose_pairs(
        self,
        pieces: Sequence[Any],
        top_k: int = 8,
        min_cosine: float = 0.35,
    ) -> List[Tuple[int, int, float]]:
        """Return (i, j, cosine_sim) candidate pairs filtered for distractors."""
        embs = np.stack([self._embed_fragment(p.rgba) for p in pieces], axis=0)
        sim = embs @ embs.T
        np.fill_diagonal(sim, -1.0)
        pairs = []
        n = len(pieces)
        k = min(top_k, max(0, n - 1))
        for i in range(n):
            idx = np.argsort(-sim[i])[:k]
            for j in idx:
                if i < j and float(sim[i, j]) >= min_cosine:
                    pairs.append((int(i), int(j), float(sim[i, j])))
        pairs.sort(key=lambda x: -x[2])
        return pairs


class DiffusionUncertaintyBridge:
    """Multi-sample Diffusion Outpainting Bridge with epistemic variance map."""

    name = "diffusion_uncertainty_bridge"

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-inpainting",
        num_samples: int = 4,
        num_steps: int = 12,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from diffusers import AutoPipelineForInpainting
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.pipe = AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.num_samples = max(2, int(num_samples))
        self.num_steps = int(num_steps)

    def extrapolate(self, rgba: np.ndarray, pad_px: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        pad = max(8, int(pad_px))
        mask = np.pad(rgba[:, :, 3] > 0, pad)
        rgb = np.pad(rgba[:, :, :3].astype(np.uint8), ((pad, pad), (pad, pad), (0, 0)))
        H, W = mask.shape
        inpaint_mask = ((~mask) & (ndi.distance_transform_edt(~mask) <= pad)).astype(np.uint8) * 255
        im_in = Image.fromarray(rgb).resize((512, 512), Image.Resampling.BICUBIC)
        mk_in = Image.fromarray(inpaint_mask).resize((512, 512), Image.Resampling.NEAREST)

        samples = []
        for s in range(self.num_samples):
            gen = self.torch.Generator(device=self.device).manual_seed(1000 + s)
            out = self.pipe(
                prompt="seamless natural continuation of texture and lines, sharp, photorealistic",
                image=im_in,
                mask_image=mk_in,
                num_inference_steps=self.num_steps,
                guidance_scale=3.5,
                generator=gen,
            ).images[0]
            samples.append(np.asarray(out.resize((W, H), Image.Resampling.BICUBIC), dtype=np.float32))
        stack = np.stack(samples, axis=0)
        mean_rgb = np.where(mask[..., None], rgb.astype(np.float32), stack.mean(axis=0))
        var_map = np.where(mask, 0.0, np.mean(np.var(stack / 255.0, axis=0), axis=-1))
        return mean_rgb.astype(np.float32), var_map.astype(np.float32)


DEFAULT_REGISTRY.register_bridge("diffusion_uncertainty_bridge", DiffusionUncertaintyBridge)
