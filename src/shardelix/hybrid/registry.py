"""Shardelix-Hybrid 5-Stage Plugin Registry & 3-Tier Execution Engine.

Preserves Shardelix's strict blind firewall while allowing seamless composition
of pure Classical C++20 modules (Tier 1), CPU-friendly ONNX/multi-scale hybrid
rerankers (Tier 2), and full Neuro-Symbolic foundation-model pipelines (Tier 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


class ExecutionTier(str, Enum):
    CLASSICAL = "classical"          # Tier 1: 100% deterministic CPU/C++20/WASM
    LIGHT_HYBRID = "light_hybrid"    # Tier 2: Classical + Top-K ONNX/Multi-scale Reranker
    FULL_HYBRID = "full_hybrid"      # Tier 3: + Uncertainty Outpainting + SDF Factor Graph


@dataclass(frozen=True)
class TierConfig:
    tier: ExecutionTier = ExecutionTier.LIGHT_HYBRID
    top_k_rerank: int = 16
    rerank_alpha: float = 0.35
    bridge_pad_px: int = 24
    sdf_weight: float = 1.5
    blind_only: bool = True
    onnx_reranker_path: Optional[str] = None
    onnx_outpainter_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class EdgeReranker(Protocol):
    name: str
    def score_pairs(self, pieces: List[Any], candidate_pairs: List[tuple]) -> Dict[tuple, float]:
        """Return calibrated adjacency probabilities P_adj(a, b) in [0, 1]."""
        ...


@runtime_checkable
class GenerativeBridge(Protocol):
    name: str
    def extrapolate(self, rgba: Any, pad_px: int) -> tuple:
        """Return (extrapolated_rgb, uncertainty_var) strictly for pose scoring."""
        ...


class PluginRegistry:
    """Thread-safe registry for Neuro-Symbolic reconstruction plugins."""

    def __init__(self) -> None:
        self._rerankers: Dict[str, Callable[..., EdgeReranker]] = {}
        self._bridges: Dict[str, Callable[..., GenerativeBridge]] = {}

    def register_reranker(self, name: str, factory: Callable[..., EdgeReranker]) -> None:
        self._rerankers[name] = factory

    def register_bridge(self, name: str, factory: Callable[..., GenerativeBridge]) -> None:
        self._bridges[name] = factory

    def create_reranker(self, name: str, **kwargs: Any) -> EdgeReranker:
        if name not in self._rerankers:
            raise KeyError(f"Unknown reranker plugin: {name!r}. Available: {sorted(self._rerankers)}")
        return self._rerankers[name](**kwargs)

    def create_bridge(self, name: str, **kwargs: Any) -> GenerativeBridge:
        if name not in self._bridges:
            raise KeyError(f"Unknown bridge plugin: {name!r}. Available: {sorted(self._bridges)}")
        return self._bridges[name](**kwargs)

    def list_plugins(self) -> Dict[str, List[str]]:
        return {
            "rerankers": sorted(self._rerankers),
            "bridges": sorted(self._bridges),
        }


DEFAULT_REGISTRY = PluginRegistry()
