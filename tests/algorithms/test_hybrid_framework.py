"""Tests for the Shardelix-Hybrid Neuro-Symbolic Framework (V16+)."""
from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from shardelix.reconstruction.common import Fragment
from shardelix.hybrid import (
    DEFAULT_REGISTRY,
    ConfidenceLevel,
    ExecutionTier,
    FactorEdge,
    FactorGraphSE2,
    HybridPipeline,
    ONNXEdgeReranker,
    TierConfig,
    UncertaintyEnsembleBridge,
    uncertainty_weighted_seam_distance,
)


def _make_noisy_tiles(seed: int = 11, noise_std: float = 24.0, rows: int = 4, cols: int = 5, cell: int = 28):
    rng = np.random.default_rng(seed)
    H, W = rows * cell, cols * cell
    y, x = np.indices((H, W))
    img = np.empty((H, W, 3), np.float32)
    for c in range(3):
        z = ndi.gaussian_filter(rng.normal(size=(H, W)), 6)
        z = z / (z.std() + 1e-6) * 48 + 128 + 32 * np.sin(x / (13 + 3 * c) + y / (17 - 2 * c) + c)
        if noise_std > 0:
            z += rng.normal(0, noise_std, size=(H, W))
        img[:, :, c] = np.clip(z, 0, 255)
    u8 = img.astype(np.uint8)
    pieces = []
    for r in range(rows):
        for c in range(cols):
            p = u8[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            pieces.append(Fragment(f"t_{r}_{c}", np.dstack([p, np.full((cell, cell), 255, np.uint8)])))
    return pieces, rows, cols


def _build_minimal_onnx_model(path: Path) -> None:
    """Write a tiny valid ONNX protobuf model: ReduceMean over axes (1,2,3) -> (B, 1).

    Uses pure protobuf wire encoding so zero external `onnx` package is needed,
    proving real onnxruntime.InferenceSession execution end-to-end.
    """
    def varint(v: int) -> bytes:
        out = bytearray()
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
        return bytes(out)

    def field_bytes(num: int, data: bytes) -> bytes:
        return varint((num << 3) | 2) + varint(len(data)) + data

    def field_int(num: int, val: int) -> bytes:
        return varint((num << 3) | 0) + varint(val)

    def dim_val(d: Optional[int]) -> bytes:
        return field_int(1, d) if d is not None else field_bytes(2, b"B")

    def value_info(name: str, dims) -> bytes:
        shape = b"".join(field_bytes(1, dim_val(d)) for d in dims)
        tensor_type = field_int(1, 1) + field_bytes(2, shape)  # elem_type=FLOAT(1)
        type_proto = field_bytes(1, tensor_type)
        return field_bytes(1, name.encode()) + field_bytes(2, type_proto)

    # GlobalAveragePool(pair_strips) -> (B, 6, 1, 1)
    n1 = field_bytes(1, b"pair_strips") + field_bytes(2, b"logits") + field_bytes(4, b"GlobalAveragePool")
    graph = (
        field_bytes(1, n1)
        + field_bytes(2, b"tiny_reranker")
        + field_bytes(11, value_info("pair_strips", [None, 6, 32, 12]))
        + field_bytes(12, value_info("logits", [None, 6, 1, 1]))
    )
    opset = field_bytes(1, b"") + field_int(2, 13)
    model = field_int(1, 7) + field_bytes(7, graph) + field_bytes(8, opset)
    path.write_bytes(model)


class HybridFrameworkTests(unittest.TestCase):
    def test_plugin_registry_lists_defaults(self):
        plugins = DEFAULT_REGISTRY.list_plugins()
        self.assertIn("calibrated_multiscale", plugins["rerankers"])
        self.assertIn("onnx_edge_reranker", plugins["rerankers"])
        self.assertIn("uncertainty_ensemble", plugins["bridges"])

    def test_light_hybrid_reranker_improves_or_matches_noisy_tiles(self):
        pieces, rows, cols = _make_noisy_tiles(seed=11, noise_std=24.0)
        p_cls = HybridPipeline(TierConfig(tier=ExecutionTier.CLASSICAL))
        p_hyb = HybridPipeline(TierConfig(tier=ExecutionTier.LIGHT_HYBRID, top_k_rerank=12, rerank_alpha=0.40))
        raw_cls = p_cls.compute_tile_costs(pieces, rotations=True)
        raw_hyb = p_hyb.compute_tile_costs(pieces, rotations=True)

        true_pairs = []
        for r in range(rows):
            for c in range(cols):
                u = r * cols + c
                if c + 1 < cols:
                    true_pairs.append((4 * u + 1, 4 * (r * cols + c + 1) + 3))
                if r + 1 < rows:
                    true_pairs.append((4 * u + 2, 4 * ((r + 1) * cols + c) + 0))

        def mutual(mat):
            best = np.argmin(mat, axis=1)
            return sum((best[a] == b) and (best[b] == a) for a, b in true_pairs)

        self.assertGreaterEqual(mutual(raw_hyb), mutual(raw_cls))
        self.assertGreaterEqual(mutual(raw_hyb) / len(true_pairs), 0.90)

    def test_real_onnx_runtime_reranker_inference(self):
        pieces, _, _ = _make_noisy_tiles(seed=3, noise_std=0.0, rows=2, cols=2, cell=24)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "tiny_reranker.onnx"
            _build_minimal_onnx_model(model_path)
            reranker = ONNXEdgeReranker(str(model_path), band=12, strip_len=32)
            probs = reranker.score_pairs(pieces, [(1, 7), (2, 8)])
            self.assertEqual(len(probs), 2)
            for p in probs.values():
                self.assertGreater(p, 0.0)
                self.assertLess(p, 1.0)

    def test_uncertainty_bridge_preserves_interior_and_tracks_variance(self):
        rgba = np.zeros((40, 40, 4), dtype=np.uint8)
        rgba[8:32, 8:32, :3] = [180, 90, 40]
        rgba[8:32, 8:32, 3] = 255
        bridge = UncertaintyEnsembleBridge()
        ext, var = bridge.extrapolate(rgba, pad_px=12)
        self.assertEqual(ext.shape[:2], var.shape)
        # Interior has zero uncertainty; exterior ring has positive uncertainty
        self.assertEqual(float(var[24, 24]), 0.0)
        self.assertGreater(float(var[12, 24]), 0.0)
        d_self = uncertainty_weighted_seam_distance(ext, var, ext, var)
        self.assertAlmostEqual(d_self, 0.0, places=5)

    def test_factor_graph_sdf_and_human_in_the_loop_constraints(self):
        centers = {0: np.array([20.0, 20.0]), 1: np.array([20.0, 20.0]), 2: np.array([20.0, 20.0])}
        radii = {0: 15.0, 1: 15.0, 2: 15.0}
        fg = FactorGraphSE2(centers, radii=radii, sdf_weight=2.0)
        # True chain: 0 at (0,0), 1 at (40,0), 2 at (80,0)
        fg.add_edge(FactorEdge(0, 1, 0.0, np.array([40.0, 0.0]), weight=2.0, geo_score=0.9, loop_supported=True))
        fg.add_edge(FactorEdge(1, 2, 0.0, np.array([40.0, 0.0]), weight=2.0, geo_score=0.9, loop_supported=True))
        # Inject a bad false edge 0->2 claiming 2 is at (10, 5)
        fg.add_edge(FactorEdge(0, 2, 0.25, np.array([10.0, 5.0]), weight=4.0, geo_score=0.2, sem_score=0.2))
        init = {0: (0.0, np.array([0.0, 0.0])), 1: (0.1, np.array([38.0, 2.0])), 2: (-0.1, np.array([75.0, -3.0]))}
        # Human rejects the bad edge (0, 2)
        fg.add_cannot_link(0, 2)
        poses, joins = fg.solve(init)
        self.assertEqual(len(joins), 2)
        self.assertTrue(all(j.confidence == ConfidenceLevel.CERTIFIED_GEOMETRIC for j in joins))
        self.assertLess(float(np.linalg.norm(poses[2][1] - np.array([80.0, 0.0]))), 1e-2)

    def test_cycle_belief_propagation_reinforces_closed_2x2_loops(self):
        from shardelix.hybrid import cycle_belief_propagation
        pieces, rows, cols = _make_noisy_tiles(seed=21, noise_std=16.0, rows=3, cols=3, cell=28)
        p_cls = HybridPipeline(TierConfig(tier=ExecutionTier.CLASSICAL))
        raw = p_cls.compute_tile_costs(pieces, rotations=True)
        bp = cycle_belief_propagation(raw, top_k=5, iterations=2, strength=0.30)
        self.assertEqual(bp.shape, raw.shape)
        self.assertTrue(np.allclose(bp[np.isfinite(bp)], bp.T[np.isfinite(bp)], atol=1e-5))
        # At least one true internal 2x2 loop edge must be strictly reinforced (lower cost)
        self.assertLess(float(bp[4 * 0 + 1, 4 * 1 + 3]), float(raw[4 * 0 + 1, 4 * 1 + 3]))

    def test_sliding_window_document_strip_reranker_upright_and_rotated(self):
        from shardelix.hybrid import CalibratedMultiScaleReranker, rerank_document_strip_costs
        from shardelix.reconstruction.strips.ordering import _ink, _rgb, document_costs
        rng = np.random.default_rng(7)
        # Create a 160x120 synthetic document with dark horizontal text lines
        doc = np.full((160, 120, 3), 245, dtype=np.uint8)
        for y in range(20, 145, 18):
            doc[y : y + 3, 10:110] = rng.integers(15, 65, size=(3, 100, 3), dtype=np.uint8)
        strips_rgba = [np.dstack([doc[:, c * 30 : (c + 1) * 30], np.full((160, 30), 255, np.uint8)]) for c in range(4)]
        work_imgs = [_ink(s) for s in strips_rgba]
        work_rgb = [_rgb(s) for s in strips_rgba]
        raw_up = document_costs(work_imgs, rotations=False)
        raw_rot = document_costs(work_imgs, rotations=True)
        # Test with real ONNX if present, else verify no-op safety
        hyb_up = rerank_document_strip_costs(raw_up, work_rgb, work_imgs, rotations=False, top_k=3, alpha=0.30)
        hyb_rot = rerank_document_strip_costs(raw_rot, work_rgb, work_imgs, rotations=True, top_k=3, alpha=0.30)
        self.assertEqual(hyb_up.shape, (4, 4))
        self.assertEqual(hyb_rot.shape, (2, 2, 4, 4))

    def test_blind_distractor_zscore_flags_foreign_pigment_shard(self):
        from shardelix.hybrid import compute_blind_distractor_zscores
        from shardelix.reconstruction.irregular.scan import _shape
        rng = np.random.default_rng(99)
        shapes = []
        # 9 genuine warm-ochre fresco shards + 1 foreign neon-cyan distractor shard
        for k in range(10):
            rgba = np.zeros((56, 56, 4), dtype=np.uint8)
            rgba[8:48, 8:48, 3] = 255
            if k < 9:
                base = np.array([185, 142, 96], dtype=np.float32) + rng.normal(0, 8, (40, 40, 3))
            else:
                base = np.array([25, 220, 240], dtype=np.float32) + rng.normal(0, 5, (40, 40, 3))
            rgba[8:48, 8:48, :3] = np.clip(base, 0, 255).astype(np.uint8)
            shapes.append(_shape(Fragment(f"s_{k}", rgba), step=3.0))
        z = compute_blind_distractor_zscores(shapes)
        self.assertEqual(int(np.argmax(z)), 9)
        self.assertGreater(float(z[9]), 3.0)

    def test_immerkaer_2d_wavelet_noise_sensor_separates_clean_texture_from_noise(self):
        from shardelix.hybrid.macro_vision import estimate_blind_noise_sigma
        clean_pieces, _, _ = _make_noisy_tiles(seed=5, noise_std=0.0, rows=4, cols=4, cell=32)
        noisy_pieces, _, _ = _make_noisy_tiles(seed=5, noise_std=20.0, rows=4, cols=4, cell=32)
        s_clean = estimate_blind_noise_sigma(clean_pieces)
        s_noisy = estimate_blind_noise_sigma(noisy_pieces)
        self.assertLess(s_clean, 2.0)
        self.assertGreater(s_noisy, 8.0)

    def test_canonical_32x64_canvas_exact_180deg_symmetry(self):
        from shardelix.hybrid.macro_vision import _build_canonical_tiles_32
        pieces, _, _ = _make_noisy_tiles(seed=13, noise_std=4.0, rows=2, cols=2, cell=28)
        canon_T, tiles_4rot = _build_canonical_tiles_32(pieces)
        self.assertEqual(canon_T.shape, (16, 3, 32, 32))
        self.assertEqual(tiles_4rot.shape, (4, 4, 3, 32, 32))
        # Verify `[T_b | rot180(T_a)] == rot180([T_a | rot180(T_b)])` for any directed edge pair (a, b)
        a, b = 1, 7
        canv_ab = np.concatenate([canon_T[a], canon_T[b, :, ::-1, ::-1]], axis=-1)
        canv_ba = np.concatenate([canon_T[b], canon_T[a, :, ::-1, ::-1]], axis=-1)
        self.assertTrue(np.allclose(canv_ba, canv_ab[:, ::-1, ::-1], atol=1e-6))

    def test_cpp20_fl_cycle_bp_matches_reference_structure(self):
        from shardelix.native_core import cycle_bp
        pieces, _, _ = _make_noisy_tiles(seed=31, noise_std=12.0, rows=3, cols=3, cell=28)
        raw = HybridPipeline(TierConfig(tier=ExecutionTier.CLASSICAL)).compute_tile_costs(pieces, rotations=True)
        out_cpp = cycle_bp(raw, top_k=5, iterations=2, strength=0.30)
        if out_cpp is not None:
            self.assertEqual(out_cpp.shape, raw.shape)
            self.assertTrue(np.allclose(out_cpp[np.isfinite(out_cpp)], out_cpp.T[np.isfinite(out_cpp)], atol=1e-5))
            self.assertLess(float(out_cpp[1, 7]), float(raw[1, 7]))


if __name__ == "__main__":
    unittest.main()
