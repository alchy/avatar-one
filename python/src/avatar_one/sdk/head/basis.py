"""Template-agnostic C2 Wendland RBF deformation basis for 3D head fitting.

All coordinates are in meters in the canonical head frame:
  +X anatomical left, +Y up, +Z forward (1:1 with human-rig.json / human-ragdoll.json).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AnchorSpec:
    """Single C2 spline/RBF control anchor on the head mesh."""

    name: str
    position: np.ndarray           # (3,) rest position in meters
    radius_m: float = 0.040        # compact C2 Wendland support radius (m)
    dof: str = "xyz"               # subset of 'x', 'y', 'z'
    bounds_m: tuple[float, float, float] = (0.012, 0.012, 0.012)
    mirror_pair: str | None = None  # opposite-side anchor name for bilateral symmetry


def wendland_c2(dist: np.ndarray, radius: float) -> np.ndarray:
    """Compactly supported Wendland C2 kernel: (1 - r)^4 * (4r + 1) for r < 1."""
    r = np.clip(dist / max(float(radius), 1e-6), 0.0, 1.0)
    return ((1.0 - r) ** 4) * (4.0 * r + 1.0)


def triangle_normals_unnorm(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unnormalized triangle normals (area * 2 * unit_normal) for flip detection."""
    v0 = positions[triangles[:, 0]]
    v1 = positions[triangles[:, 1]]
    v2 = positions[triangles[:, 2]]
    return np.cross(v1 - v0, v2 - v0)


def count_flipped_triangles(
    rest_positions: np.ndarray,
    positions: np.ndarray,
    triangles: np.ndarray,
) -> int:
    """Count triangles whose normal reversed relative to rest_positions."""
    if len(triangles) == 0:
        return 0
    n0 = triangle_normals_unnorm(rest_positions, triangles)
    n1 = triangle_normals_unnorm(positions, triangles)
    return int(np.sum(np.sum(n0 * n1, axis=1) <= 0.0))


@dataclass
class HeadDeformBasis:
    """Linear C2 head shape basis with global 3D scale and symmetrized anchor offsets.

    Parameter vector theta = [sx, sy, sz, a_0, a_1, ..., a_{P-1}]:
      - sx, sy, sz: relative global scale deltas (1 + sx, 1 + sy, 1 + sz)
      - a_k: anchor displacement components in meters (bilaterally mirrored when paired)
    """

    rest_positions: np.ndarray                          # (N, 3) float64
    triangles: np.ndarray                               # (M, 3) int32
    anchors: list[AnchorSpec]
    smooth_triplets: list[tuple[str, str, str, float]] = field(default_factory=list)
    scale_bounds: tuple[float, float, float] = (0.08, 0.08, 0.08)

    def __post_init__(self) -> None:
        self.rest_positions = np.asarray(self.rest_positions, dtype=np.float64)
        self.triangles = np.asarray(self.triangles, dtype=np.int32)
        self.n_verts = int(len(self.rest_positions))
        self.center = self.rest_positions.mean(axis=0)
        self._anchor_by_name = {a.name: a for a in self.anchors}

        # Precompute Wendland C2 vertex weights per anchor
        self._weights = {}
        for a in self.anchors:
            pos_a = np.asarray(a.position, dtype=np.float64)
            dist = np.linalg.norm(self.rest_positions - pos_a[None, :], axis=1)
            self._weights[a.name] = wendland_c2(dist, a.radius_m)

        # Build symmetrized parameter layout: 3 global scales + unique/paired anchor DOFs
        self.param_names: list[str] = ["scale_x", "scale_y", "scale_z"]
        lo_list: list[float] = [-self.scale_bounds[0], -self.scale_bounds[1], -self.scale_bounds[2]]
        hi_list: list[float] = [self.scale_bounds[0], self.scale_bounds[1], self.scale_bounds[2]]

        basis_cols: list[np.ndarray] = []
        rel = self.rest_positions - self.center[None, :]
        for ax in range(3):
            col = np.zeros((self.n_verts, 3), dtype=np.float64)
            col[:, ax] = rel[:, ax]
            basis_cols.append(col)

        # Also track per-anchor offset matrix for C2 triplet smoothness regularization
        anchor_names = [a.name for a in self.anchors]
        a_idx = {nm: i for i, nm in enumerate(anchor_names)}
        anchor_cols: list[np.ndarray] = [np.zeros((len(anchor_names), 3), dtype=np.float64) for _ in range(3)]

        visited: set[str] = set()
        axis_map = {"x": 0, "y": 1, "z": 2}
        for a in self.anchors:
            if a.name in visited:
                continue
            opp_name = a.mirror_pair if (a.mirror_pair and a.mirror_pair in self._anchor_by_name) else None
            visited.add(a.name)
            if opp_name is not None:
                visited.add(opp_name)
                opp = self._anchor_by_name[opp_name]
                # Choose canonical +X (left) side as primary driver
                primary, mirror = (a, opp) if a.position[0] >= opp.position[0] else (opp, a)
                w_p = self._weights[primary.name]
                w_m = self._weights[mirror.name]
                for ch in primary.dof:
                    ax = axis_map[ch]
                    sgn = -1.0 if ax == 0 else 1.0
                    col = np.zeros((self.n_verts, 3), dtype=np.float64)
                    col[:, ax] = w_p + sgn * w_m
                    basis_cols.append(col)
                    acol = np.zeros((len(anchor_names), 3), dtype=np.float64)
                    acol[a_idx[primary.name], ax] = 1.0
                    acol[a_idx[mirror.name], ax] = sgn
                    anchor_cols.append(acol)
                    self.param_names.append(f"{primary.name}.{ch}")
                    b = float(primary.bounds_m[ax])
                    lo_list.append(-b)
                    hi_list.append(b)
            else:
                w_a = self._weights[a.name]
                for ch in a.dof:
                    ax = axis_map[ch]
                    if ax == 0 and abs(float(a.position[0])) < 1e-4:
                        continue  # Midline anchors stay on X=0
                    col = np.zeros((self.n_verts, 3), dtype=np.float64)
                    col[:, ax] = w_a
                    basis_cols.append(col)
                    acol = np.zeros((len(anchor_names), 3), dtype=np.float64)
                    acol[a_idx[a.name], ax] = 1.0
                    anchor_cols.append(acol)
                    self.param_names.append(f"{a.name}.{ch}")
                    b = float(a.bounds_m[ax])
                    lo_list.append(-b)
                    hi_list.append(b)

        self.dim = len(basis_cols)
        self.bounds_lo = np.array(lo_list, dtype=np.float64)
        self.bounds_hi = np.array(hi_list, dtype=np.float64)
        # Shape basis tensor: (N, 3, P)
        self.J_shape = np.stack(basis_cols, axis=2)
        self._anchor_J = np.stack(anchor_cols, axis=2)  # (A, 3, P)

        # Precompute C2 second-difference smoothness matrix over triplets
        rows = []
        for na, nb, nc, w_t in self.smooth_triplets:
            if na in a_idx and nb in a_idx and nc in a_idx:
                d2 = float(w_t) * (
                    self._anchor_J[a_idx[na]] - 2.0 * self._anchor_J[a_idx[nb]] + self._anchor_J[a_idx[nc]]
                )  # (3, P)
                rows.append(d2)
        self.smooth_matrix = np.vstack(rows) if rows else np.zeros((0, self.dim), dtype=np.float64)

    def evaluate(self, theta: np.ndarray) -> np.ndarray:
        """Return deformed vertex positions (N, 3) for parameter vector theta (P,)."""
        t = np.asarray(theta, dtype=np.float64)
        return self.rest_positions + np.tensordot(self.J_shape, t, axes=([2], [0]))

    def smoothness_residual(self, theta: np.ndarray, reg_scale: float = 2.0, reg_anchor: float = 35.0) -> np.ndarray:
        """Strictly quadratic L2 prior + C2 second-difference smoothness residual."""
        t = np.asarray(theta, dtype=np.float64)
        prior_w = np.full(self.dim, float(reg_anchor), dtype=np.float64)
        prior_w[:3] = float(reg_scale)
        parts = [prior_w * t]
        if len(self.smooth_matrix) > 0:
            parts.append(self.smooth_matrix @ t)
        return np.concatenate(parts)


__all__ = [
    "AnchorSpec",
    "HeadDeformBasis",
    "count_flipped_triangles",
    "triangle_normals_unnorm",
    "wendland_c2",
]
