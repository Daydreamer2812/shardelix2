"""High-level Shardelix-Hybrid Neuro-Symbolic Pipeline.

Provides a unified 3-Tier entry point (`classical`, `light_hybrid`, `full_hybrid`)
combining Shardelix's C++20/Python classical solvers with Top-K Edge Reranking,
Uncertainty-Aware Extrapolation Bridge, and SE(2) Factor Graph refinement.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from shardelix.hybrid.registry import DEFAULT_REGISTRY, ExecutionTier, TierConfig
from shardelix.hybrid.reranker import rerank_cost_matrix
from shardelix.hybrid.bridge import UncertaintyEnsembleBridge, uncertainty_weighted_seam_distance
from shardelix.hybrid.factor_graph import FactorGraphSE2, FactorEdge, CalibratedJoin
from shardelix.reconstruction.tiles.consensus import edge_costs


class HybridPipeline:
    """Unified 3-Tier Neuro-Symbolic Reconstruction Pipeline."""

    def __init__(self, config: Optional[TierConfig] = None) -> None:
        self.config = config or TierConfig()
        if not self.config.blind_only:
            raise ValueError("Shardelix-Hybrid enforces blind_only=True by default for fair evaluation.")
        self.reranker = None
        self.bridge = None
        if self.config.tier in (ExecutionTier.LIGHT_HYBRID, ExecutionTier.FULL_HYBRID):
            if self.config.onnx_reranker_path:
                self.reranker = DEFAULT_REGISTRY.create_reranker(
                    "onnx_edge_reranker", model_path=self.config.onnx_reranker_path
                )
            else:
                self.reranker = DEFAULT_REGISTRY.create_reranker("calibrated_multiscale")
        if self.config.tier == ExecutionTier.FULL_HYBRID:
            if self.config.onnx_outpainter_path:
                self.bridge = DEFAULT_REGISTRY.create_bridge(
                    "onnx_rim_outpainter", model_path=self.config.onnx_outpainter_path
                )
            else:
                from shardelix.hybrid.bridge import get_default_onnx_outpainter
                self.bridge = get_default_onnx_outpainter() or DEFAULT_REGISTRY.create_bridge("uncertainty_ensemble")

    def compute_tile_costs(self, pieces: Sequence[Any], rotations: bool = True) -> np.ndarray:
        """Compute tile edge compatibility matrix according to the active tier."""
        raw = edge_costs(pieces, rotations, metric="mgc3")
        if self.reranker is None:
            return raw
        bp_iters = int(self.config.extra.get("loop_bp_iters", 2 if self.config.tier == ExecutionTier.FULL_HYBRID else 0))
        return rerank_cost_matrix(
            raw,
            pieces,
            self.reranker,
            top_k=self.config.top_k_rerank,
            alpha=self.config.rerank_alpha,
            loop_bp_iters=bp_iters,
        )

    def build_uncertainty_field(self, rgba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Generate temporary extrapolated RGB + pixel-wise variance map (for scoring only)."""
        bridge = self.bridge or UncertaintyEnsembleBridge()
        return bridge.extrapolate(rgba, pad_px=self.config.bridge_pad_px)

    def refine_factor_graph(
        self,
        centers: Dict[int, np.ndarray],
        init_poses: Dict[int, Tuple[float, np.ndarray]],
        edges: Sequence[FactorEdge],
        *,
        radii: Optional[Dict[int, float]] = None,
        pinned: Optional[Dict[int, Tuple[float, np.ndarray]]] = None,
        cannot_links: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Tuple[Dict[int, Tuple[float, np.ndarray]], List[CalibratedJoin]]:
        fg = FactorGraphSE2(centers, radii=radii, sdf_weight=self.config.sdf_weight)
        for e in edges:
            fg.add_edge(e)
        for pid, (th, t) in (pinned or {}).items():
            fg.pin_pose(pid, th, t)
        for a, b in (cannot_links or []):
            fg.add_cannot_link(a, b)
        return fg.solve(init_poses)
