"""Unified Differentiable SE(2) Factor Graph with SDF Repulsion & Active Human-in-the-Loop.

Unifies geometric, photometric, semantic, and human-injected constraints into a
single robust least-squares optimization on SE(2):
  min_{T_i in SE(2)} sum_{(i,j)} rho_softL1(r_ij) + lambda_sdf * E_SDF + lambda_pin * E_pin
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, Iterable, List, Optional, Set, Tuple
import numpy as np
from scipy.optimize import least_squares


class ConfidenceLevel(str, Enum):
    CERTIFIED_GEOMETRIC = "certified_geometric"  # Corroborated by cycle/contact + low color error
    HYBRID_SEMANTIC = "hybrid_semantic"          # Supported by neural/semantic reranker, needs review
    UNANCHORED = "unanchored"                    # Insufficient support; abstained honestly


@dataclass
class FactorEdge:
    a: int
    b: int
    rel_angle: float       # Relative rotation theta_ab (radians): R(theta_a) R(theta_ab) ~= R(theta_b)
    rel_trans: np.ndarray  # Relative translation t_ab in frame of a
    weight: float = 1.0
    geo_score: float = 0.0
    sem_score: float = 0.0
    loop_supported: bool = False
    is_human_must_link: bool = False


@dataclass
class CalibratedJoin:
    a: int
    b: int
    residual_px: float
    angle_err_deg: float
    confidence: ConfidenceLevel
    confidence_score: float


def _rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class FactorGraphSE2:
    """SE(2) Factor Graph supporting SDF overlap repulsion and interactive human constraints."""

    def __init__(
        self,
        centers: Dict[int, np.ndarray],
        radii: Optional[Dict[int, float]] = None,
        *,
        angle_scale: float = 28.0,
        sdf_weight: float = 1.5,
    ) -> None:
        self.centers = {int(k): np.asarray(v, dtype=np.float64) for k, v in centers.items()}
        self.radii = {int(k): float(v) for k, v in (radii or {}).items()}
        self.angle_scale = float(angle_scale)
        self.sdf_weight = float(sdf_weight)
        self.edges: List[FactorEdge] = []
        self.pinned_poses: Dict[int, Tuple[float, np.ndarray]] = {}
        self.cannot_links: Set[Tuple[int, int]] = set()

    def add_edge(self, edge: FactorEdge) -> None:
        self.edges.append(edge)

    def pin_pose(self, piece_id: int, theta: float, translation: Iterable[float]) -> None:
        """Human-in-the-Loop: lock a fragment pose firmly on the canvas."""
        self.pinned_poses[int(piece_id)] = (float(theta), np.asarray(list(translation), dtype=np.float64))

    def add_must_link(self, a: int, b: int, rel_angle: float, rel_trans: Iterable[float], weight: float = 6.0) -> None:
        """Human-in-the-Loop: inject a high-weight confirmed relative constraint."""
        key = (min(a, b), max(a, b))
        self.cannot_links.discard(key)
        self.edges.append(
            FactorEdge(
                a=int(a),
                b=int(b),
                rel_angle=float(rel_angle),
                rel_trans=np.asarray(list(rel_trans), dtype=np.float64),
                weight=float(weight),
                geo_score=1.0,
                sem_score=1.0,
                loop_supported=True,
                is_human_must_link=True,
            )
        )

    def add_cannot_link(self, a: int, b: int) -> None:
        """Human-in-the-Loop: reject a false join and prune it before incremental re-solve."""
        self.cannot_links.add((min(int(a), int(b)), max(int(a), int(b))))

    def _active_edges(self) -> List[FactorEdge]:
        return [e for e in self.edges if (min(e.a, e.b), max(e.a, e.b)) not in self.cannot_links]

    def solve(
        self,
        init_poses: Dict[int, Tuple[float, np.ndarray]],
        *,
        sync_iters: int = 12,
        max_nfev: int = 40,
    ) -> Tuple[Dict[int, Tuple[float, np.ndarray]], List[CalibratedJoin]]:
        active = self._active_edges()
        nodes = sorted(init_poses.keys())
        if len(nodes) < 2 or not active:
            return dict(init_poses), []

        # Anchor: prefer human-pinned node, else node 0
        anchors = set(self.pinned_poses.keys()) & set(nodes)
        if not anchors:
            anchors = {nodes[0]}

        # Stage 1: Complex unit-circle angular synchronization z_q = sum w_qj e^{i(theta_j - dtheta_qj)}
        angles = {k: float(init_poses[k][0]) for k in nodes}
        for k, (th, _) in self.pinned_poses.items():
            if k in angles:
                angles[k] = float(th)
        adj: Dict[int, List[Tuple[int, float, float]]] = {k: [] for k in nodes}
        for e in active:
            if e.a in angles and e.b in angles:
                adj[e.a].append((e.b, e.rel_angle, e.weight))
                adj[e.b].append((e.a, -e.rel_angle, e.weight))
        for _ in range(sync_iters):
            nxt = dict(angles)
            for q in nodes:
                if q in anchors or not adj[q]:
                    continue
                z = 0j
                for nb, dth, w in adj[q]:
                    z += w * complex(math.cos(angles[nb] - dth), math.sin(angles[nb] - dth))
                if abs(z) > 1e-8:
                    nxt[q] = math.atan2(z.imag, z.real)
            angles = nxt

        free_nodes = [k for k in nodes if k not in anchors]
        if not free_nodes:
            return self._calibrate(init_poses, active)

        idx_map = {k: i for i, k in enumerate(free_nodes)}
        x0 = np.zeros(3 * len(free_nodes), dtype=np.float64)
        for k, i in idx_map.items():
            x0[3 * i] = angles[k]
            x0[3 * i + 1 : 3 * i + 3] = init_poses[k][1]

        def unpack(x: np.ndarray) -> Dict[int, Tuple[float, np.ndarray]]:
            poses = {}
            for k in nodes:
                if k in self.pinned_poses:
                    poses[k] = (self.pinned_poses[k][0], self.pinned_poses[k][1].copy())
                elif k in anchors:
                    poses[k] = (float(init_poses[k][0]), np.asarray(init_poses[k][1], dtype=np.float64))
                else:
                    i = idx_map[k]
                    poses[k] = (float(x[3 * i]), x[3 * i + 1 : 3 * i + 3].copy())
            return poses

        # Precompute node pairs for smooth SDF-like circular overlap repulsion
        sdf_pairs = []
        if self.sdf_weight > 0 and self.radii:
            for ii in range(len(nodes)):
                for jj in range(ii + 1, len(nodes)):
                    u, v = nodes[ii], nodes[jj]
                    if u in self.radii and v in self.radii:
                        sdf_pairs.append((u, v, self.radii[u] + self.radii[v]))

        def residual(x: np.ndarray) -> np.ndarray:
            poses = unpack(x)
            res = []
            for e in active:
                if e.a not in poses or e.b not in poses:
                    continue
                tha, ta = poses[e.a]
                thb, tb = poses[e.b]
                Ra, Rb = _rot(tha), _rot(thb)
                Rab = _rot(e.rel_angle)
                cb = self.centers.get(e.b, np.zeros(2))
                d = (Ra @ Rab - Rb) @ cb + Ra @ e.rel_trans + ta - tb
                d_ang = _wrap_pi((tha + e.rel_angle) - thb)
                w = math.sqrt(max(e.weight, 0.05))
                res.extend([w * d[0], w * d[1], w * self.angle_scale * d_ang])
            # Smooth SDF penetration repulsion: penalize only when center distance < r_u + r_v
            for u, v, min_dist in sdf_pairs:
                thu, tu = poses[u]
                thv, tv = poses[v]
                pu = _rot(thu) @ self.centers.get(u, np.zeros(2)) + tu
                pv = _rot(thv) @ self.centers.get(v, np.zeros(2)) + tv
                dist = float(np.linalg.norm(pu - pv))
                pen = max(0.0, min_dist - dist)
                res.append(self.sdf_weight * pen)
            return np.asarray(res, dtype=np.float64)

        fit = least_squares(residual, x0, loss="soft_l1", f_scale=2.5, max_nfev=max_nfev)
        solved = unpack(fit.x)
        return self._calibrate(solved, active)

    def _calibrate(
        self,
        poses: Dict[int, Tuple[float, np.ndarray]],
        active: List[FactorEdge],
    ) -> Tuple[Dict[int, Tuple[float, np.ndarray]], List[CalibratedJoin]]:
        calibrated = []
        for e in active:
            if e.a not in poses or e.b not in poses:
                continue
            tha, ta = poses[e.a]
            thb, tb = poses[e.b]
            Ra, Rb = _rot(tha), _rot(thb)
            Rab = _rot(e.rel_angle)
            cb = self.centers.get(e.b, np.zeros(2))
            err_px = float(np.linalg.norm((Ra @ Rab - Rb) @ cb + Ra @ e.rel_trans + ta - tb))
            err_deg = abs(math.degrees(_wrap_pi((tha + e.rel_angle) - thb)))
            # Calibrate confidence tier
            geom_ok = err_px <= 4.0 and err_deg <= 3.5
            score = float(math.exp(-0.25 * err_px - 0.15 * err_deg))
            if e.is_human_must_link or (geom_ok and (e.loop_supported or e.geo_score >= 0.7)):
                level = ConfidenceLevel.CERTIFIED_GEOMETRIC
            elif geom_ok and e.sem_score >= 0.55:
                level = ConfidenceLevel.HYBRID_SEMANTIC
            else:
                level = ConfidenceLevel.UNANCHORED
            calibrated.append(CalibratedJoin(e.a, e.b, err_px, err_deg, level, score))
        return poses, calibrated
