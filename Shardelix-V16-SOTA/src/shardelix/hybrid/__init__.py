"""Shardelix-Hybrid: 3-Tier Neuro-Symbolic Reconstruction Framework."""
from shardelix.hybrid.registry import DEFAULT_REGISTRY, ExecutionTier, PluginRegistry, TierConfig
from shardelix.hybrid.reranker import (
    CalibratedMultiScaleReranker,
    ONNXDualEncoderRetriever,
    ONNXEdgeReranker,
    cycle_belief_propagation,
    get_default_onnx_encoder,
    get_default_onnx_reranker,
    rerank_cost_matrix,
)
from shardelix.hybrid.bridge import (
    ONNXRimOutpainterBridge,
    UncertaintyEnsembleBridge,
    get_default_onnx_outpainter,
    uncertainty_weighted_seam_distance,
)
from shardelix.hybrid.strip_reranker import rerank_document_strip_costs
from shardelix.hybrid.dafne_enhancer import compute_blind_distractor_zscores, rescore_eroded_se2_candidates
from shardelix.hybrid.macro_vision import estimate_blind_noise_sigma, polish_grid_with_jpdvt_layout
from shardelix.hybrid.factor_graph import CalibratedJoin, ConfidenceLevel, FactorEdge, FactorGraphSE2
from shardelix.hybrid.pipeline import HybridPipeline
from shardelix.hybrid.foundation import DINOv2SemanticProposer, DiffusionUncertaintyBridge

__all__ = [
    "DEFAULT_REGISTRY",
    "ExecutionTier",
    "PluginRegistry",
    "TierConfig",
    "CalibratedMultiScaleReranker",
    "ONNXDualEncoderRetriever",
    "ONNXEdgeReranker",
    "cycle_belief_propagation",
    "get_default_onnx_encoder",
    "get_default_onnx_reranker",
    "rerank_cost_matrix",
    "ONNXRimOutpainterBridge",
    "UncertaintyEnsembleBridge",
    "get_default_onnx_outpainter",
    "uncertainty_weighted_seam_distance",
    "rerank_document_strip_costs",
    "compute_blind_distractor_zscores",
    "rescore_eroded_se2_candidates",
    "CalibratedJoin",
    "ConfidenceLevel",
    "FactorEdge",
    "FactorGraphSE2",
    "HybridPipeline",
    "DINOv2SemanticProposer",
    "DiffusionUncertaintyBridge",
]
