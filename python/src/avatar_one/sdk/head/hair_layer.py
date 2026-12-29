"""Modular 3D Multi-Zone Cranial Hair Layer & Vectorized FTL-XPBD Physics Solver (`ITHM` v1).

@component avatar-one-sdk-head
@purpose   Cranial scalp zoning (face/eye/ear/neck exclusion), 3D tapered hair ribbons, FTL-XPBD
           hair dynamics with skull/neck collision avoidance, and `ITHM` v1 export for `MeshClip`.
@depends   numpy, avatar_one.sdk.head.ithm
"""

from __future__ import annotations
from dataclasses import dataclass
import pathlib
import numpy as np
from avatar_one.sdk.head.ithm import compute_smooth_vertex_normals, write_ithm_v1

ZONE_NAMES: tuple[str, ...] = ("crown", "temporal_l", "temporal_r", "occipital")
_ZONE_WEIGHTS = {"crown": 0.42, "occipital": 0.30, "temporal_l": 0.14, "temporal_r": 0.14}
_STYLES: dict[str, tuple[dict[str, float], float, float, float]] = {
    "short_crop": ({"crown": 0.42, "temporal_l": 0.30, "temporal_r": 0.30, "occipital": 0.34}, 0.48, 0.52, 0.04),
    "medium_layered": ({"crown": 1.00, "temporal_l": 0.82, "temporal_r": 0.82, "occipital": 0.90}, 0.36, 0.82, 0.08),
    "long_drape": ({"crown": 1.65, "temporal_l": 1.45, "temporal_r": 1.45, "occipital": 1.55}, 0.30, 1.00, 0.11),
}


@dataclass
class CranialHairGroom:
    """3D tapered cranial hair-ribbon groom with topology, UV layout, and head/neck collision proxies."""

    V_rest: np.ndarray                 # (N_verts, 3) float32 rest ribbon vertices [m]
    F: np.ndarray                      # (N_tris, 3) int32 outward-facing triangle indices
    UV: np.ndarray                     # (N_verts, 2) float32 [u_strand, v_along] in [0, 1]
    strand_roots: np.ndarray           # (S, 3) float32 rest root positions on cranial scalp
    strand_seg_idx: np.ndarray         # (N_verts,) int32 segment index [0..segments_per_strand]
    rest_lengths: np.ndarray           # (S, segments_per_strand) float32 segment lengths [m]
    strand_centerlines: np.ndarray     # (S, segments_per_strand + 1, 3) float32 centerline nodes
    strand_half_widths: np.ndarray     # (S, segments_per_strand + 1) float32 tapered half-widths
    rest_side_axes: np.ndarray         # (S, segments_per_strand + 1, 3) float32 rest ribbon binormals
    strand_zones: tuple[str, ...]      # (S,) physiological scalp zone label per strand
    root_vertex_indices: np.ndarray    # (S,) int32 source scalp vertex indices on head_V
    head_sphere_center: np.ndarray     # (3,) float32 cranial collision sphere center [m]
    head_sphere_radius: float          # inscribed cranial collision sphere radius [m]
    head_ellipsoid_radii: np.ndarray   # (3,) float32 cranial ellipsoid semi-axes [m]
    neck_sphere_center: np.ndarray     # (3,) float32 anatomical neck collision sphere center [m]
    neck_sphere_radius: float          # anatomical neck collision sphere radius [m]
    style: str = "medium_layered"
    n_strands: int = 96
    segments_per_strand: int = 6


def _unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def extract_cranial_scalp_zones(
    head_V: np.ndarray, head_F: np.ndarray, up_axis: int = 1, forward_axis: int = 2
) -> dict:
    """Classify canonical rest-pose head vertices into 4 scalp zones (0 roots on face/eyes/ears/neck)."""
    V, F = np.asarray(head_V, dtype=np.float64), np.asarray(head_F, dtype=np.int32)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or F.ndim != 2 or F.shape[1] != 3 or len(F) < 1:
        raise ValueError(f"Invalid mesh shapes: head_V={V.shape}, head_F={F.shape}")
    if up_axis not in (0, 1, 2) or forward_axis not in (0, 1, 2) or up_axis == forward_axis:
        raise ValueError(f"Invalid axes: up_axis={up_axis}, forward_axis={forward_axis}")

    e_up, e_fwd = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    e_up[up_axis], e_fwd[forward_axis] = 1.0, 1.0
    B = np.stack([np.cross(e_up, e_fwd), e_up, e_fwd], axis=0)
    P = V @ B.T
    y_min, y_max = float(P[:, 1].min()), float(P[:, 1].max())
    y_span = max(y_max - y_min, 1e-4)
    upper = np.flatnonzero((P[:, 1] - y_min) / y_span >= 0.25)
    upper = upper if len(upper) else np.arange(len(P))
    x_mid = 0.5 * (float(P[upper, 0].min()) + float(P[upper, 0].max()))
    y_nose = float(P[int(upper[np.argmax(P[upper, 2] - 1.5 * np.abs(P[upper, 0] - x_mid))]), 1])
    h_up = max(y_max - y_nose, 0.20 * y_span, 1e-4)
    yc = (P[:, 1] - y_nose) / h_up
    dome = P[yc > 0.15] if int((yc > 0.15).sum()) >= 8 else P
    d_min, d_max = dome.min(axis=0), dome.max(axis=0)
    cx, cz = 0.5 * float(d_min[0] + d_max[0]), 0.5 * float(d_min[2] + d_max[2])
    rx, rz = max(0.5 * float(d_max[0] - d_min[0]), 1e-4), max(0.5 * float(d_max[2] - d_min[2]), 1e-4)
    xr, zr = (P[:, 0] - cx) / rx, (P[:, 2] - cz) / rz
    c_head = np.array([cx, y_nose + 0.34 * h_up, cz], dtype=np.float64)
    vn_can = compute_smooth_vertex_normals(P, F).astype(np.float64)
    rad_n = _unit(P - c_head[None, :])
    if float(np.median(np.sum(vn_can * rad_n, axis=1))) < 0.0:
        vn_can = -vn_can
    outward = np.sum(vn_can * rad_n, axis=1)
    t_f = np.clip((zr + 0.45) / 0.95, 0.0, 1.0)
    hairline = 0.14 + 0.50 * (t_f * t_f * (3.0 - 2.0 * t_f))
    face_excl = (zr > 0.15) & (yc < 0.58)
    ear_excl = (np.abs(xr) > 0.72) & (yc < 0.50) & (zr > -0.52) & (zr < 0.30)
    normal_ok = (outward > 0.20) & (vn_can[:, 1] > -0.35) & ((zr <= 0.25) | (vn_can[:, 1] > 0.15))
    scalp = (yc >= hairline) & (yc >= 0.14) & (~face_excl) & (~ear_excl) & normal_ok
    if int(scalp.sum()) < 4:
        scalp = (yc >= 0.35) & (outward > 0.10)
    az = np.arctan2(xr, zr)
    crown = scalp & ((yc >= 0.74) | (np.abs(az) < 0.55))
    rem = scalp & (~crown)
    occipital = rem & (np.abs(az) >= 2.15)
    temporal_l, temporal_r = rem & (~occipital) & (xr >= 0.0), rem & (~occipital) & (xr < 0.0)
    rel_s = P[scalp] - c_head[None, :]
    d_scalp = np.linalg.norm(rel_s, axis=1)
    cranial_radius = float(np.min(d_scalp)) * 0.99 if len(d_scalp) else 0.5 * (rx + rz)
    axes_98 = np.maximum(np.percentile(np.abs(rel_s), 98, axis=0), 1e-4) if len(rel_s) >= 4 else np.array([rx, 0.66 * h_up, rz])
    ell_norm = np.linalg.norm(rel_s / axes_98[None, :], axis=1) if len(rel_s) >= 4 else np.ones(1)
    c_neck = np.array([cx, y_nose - 0.45 * h_up, cz - 0.08 * rz], dtype=np.float64)
    return {
        "crown": np.flatnonzero(crown).astype(np.int32), "temporal_l": np.flatnonzero(temporal_l).astype(np.int32),
        "temporal_r": np.flatnonzero(temporal_r).astype(np.int32), "occipital": np.flatnonzero(occipital).astype(np.int32),
        "all_scalp": np.flatnonzero(scalp).astype(np.int32), "vertex_normals": (vn_can @ B).astype(np.float32),
        "cranial_center": (c_head @ B).astype(np.float32), "cranial_radius": cranial_radius,
        "cranial_ellipsoid_radii": (axes_98 * (float(np.min(ell_norm)) * 0.99)).astype(np.float32),
        "neck_center": (c_neck @ B).astype(np.float32), "neck_radius": float(0.60 * rx),
        "up_axis": int(up_axis), "forward_axis": int(forward_axis),
    }


def _fps_indices(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(points)
    if k <= 0 or n == 0:
        return np.zeros((0,), dtype=np.int32)
    if k >= n:
        base = np.arange(n, dtype=np.int32)
        return base if k == n else np.concatenate([base, rng.integers(0, n, size=k - n, dtype=np.int32)])
    chosen = np.empty(k, dtype=np.int32)
    chosen[0] = int(rng.integers(0, n))
    min_d2 = np.sum((points - points[chosen[0]][None, :]) ** 2, axis=1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(min_d2))
        min_d2 = np.minimum(min_d2, np.sum((points - points[chosen[i]][None, :]) ** 2, axis=1))
    return chosen


def _project_sphere_ftl(p_prev: np.ndarray, p_curr: np.ndarray, seg_len: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Project `p_curr` outside `(center, radius)` while preserving `seg_len` via two-sphere intersection."""
    rel = p_curr - center[None, :]
    dist = np.linalg.norm(rel, axis=1)
    hit = dist < radius
    if not np.any(hit):
        return p_curr
    out = p_curr.copy()
    r_hat = rel[hit] / np.maximum(dist[hit, None], 1e-9)
    r_hat[dist[hit] < 1e-9] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_vec = p_prev[hit] - center[None, :]
    d0 = np.linalg.norm(u_vec, axis=1)
    cos_a = (d0 * d0 + radius * radius - seg_len[hit] ** 2) / np.maximum(2.0 * d0 * radius, 1e-9)
    ok = (d0 > 1e-7) & (cos_a > -0.999999) & (cos_a < 0.999999)
    pushed = center[None, :] + radius * r_hat
    if np.any(ok):
        u0, ca = u_vec[ok] / d0[ok, None], cos_a[ok]
        w = r_hat[ok] - np.sum(r_hat[ok] * u0, axis=1, keepdims=True) * u0
        deg = np.linalg.norm(w, axis=1) < 1e-7
        if np.any(deg):
            w[deg] = np.cross(u0[deg], np.where(np.abs(u0[deg, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
        pushed[ok] = center[None, :] + radius * (ca[:, None] * u0 + np.sqrt(np.maximum(0.0, 1.0 - ca * ca))[:, None] * _unit(w))
    out[hit] = pushed
    return out


def _project_node_constraints(
    p_prev: np.ndarray, p_cand: np.ndarray, seg_len: np.ndarray, c_head: np.ndarray, R_head: np.ndarray,
    r_head: float, ell_r: np.ndarray | None, c_neck: np.ndarray, r_neck: float,
) -> np.ndarray:
    """Enforce FTL segment inextensibility + cranial ellipsoid/sphere + neck sphere collision clearance."""
    p_k = p_prev + seg_len[:, None] * _unit(p_cand - p_prev)
    if ell_r is not None:
        local = (p_k - c_head[None, :]) @ R_head
        qn = np.linalg.norm(local / np.maximum(ell_r[None, :], 1e-6), axis=1)
        hit = qn < 1.0
        if np.any(hit):
            p_k = p_k.copy()
            p_k[hit] = c_head[None, :] + (local[hit] / np.maximum(qn[hit, None], 1e-9)) @ R_head.T
            p_k = p_prev + seg_len[:, None] * _unit(p_k - p_prev)
    p_k = _project_sphere_ftl(p_prev, p_k, seg_len, c_head, r_head)
    p_k = _project_sphere_ftl(p_prev, p_k, seg_len, c_neck, r_neck)
    return _project_sphere_ftl(p_prev, p_k, seg_len, c_head, r_head)


def _build_ribbon_vertices(
    centerlines: np.ndarray, half_widths: np.ndarray, c_head: np.ndarray, c_neck: np.ndarray,
    r_head: float, r_neck: float, root_sides: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand `(S, P, 3)` centerlines into `(S*P*2, 3)` tapered outward-facing ribbon vertices."""
    S, P, _ = centerlines.shape
    tan = np.empty_like(centerlines)
    tan[:, 0], tan[:, -1] = centerlines[:, 1] - centerlines[:, 0], centerlines[:, -1] - centerlines[:, -2]
    if P > 2:
        tan[:, 1:-1] = centerlines[:, 2:] - centerlines[:, :-2]
    tan = _unit(tan)
    sides = np.cross(_unit(centerlines - c_head[None, None, :]), tan)
    deg = np.linalg.norm(sides, axis=2) < 1e-5
    if np.any(deg):
        sides[deg] = np.cross(np.where(np.abs(tan[deg, 0:1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]), tan[deg])
    sides = _unit(sides)
    if root_sides is not None:
        sides[:, 0] = root_sides
    for k in range(1, P):
        flip = np.sum(sides[:, k] * sides[:, k - 1], axis=1) < 0.0
        sides[flip, k] = -sides[flip, k]
    left, right = centerlines - half_widths[:, :, None] * sides, centerlines + half_widths[:, :, None] * sides
    for edge in (left, right):
        for ctr, rad in ((c_head, r_head), (c_neck, r_neck)):
            rel = edge[:, 1:] - ctr[None, None, :]
            d = np.linalg.norm(rel, axis=2)
            hit = d < rad
            if np.any(hit):
                edge[:, 1:][hit] = ctr[None, :] + rad * (rel[hit] / np.maximum(d[hit, None], 1e-9))
    return np.stack([left, right], axis=2).reshape(S * P * 2, 3), sides


def generate_cranial_hair_ribbons(
    head_V: np.ndarray, head_F: np.ndarray, *, style: str = "medium_layered", n_strands: int = 96,
    segments_per_strand: int = 6, length_m: float = 0.16, width_m: float = 0.014, seed: int = 42,
) -> CranialHairGroom:
    """Generate lightweight 3D tapered hair-lock ribbons over the 4 cranial scalp zones."""
    if style not in _STYLES:
        raise ValueError(f"Unknown hair style {style!r}; expected one of {sorted(_STYLES)}")
    if n_strands < 1 or segments_per_strand < 1 or length_m <= 0.0 or width_m <= 0.0:
        raise ValueError("n_strands, segments_per_strand, length_m, and width_m must be positive")
    V, zones = np.asarray(head_V, dtype=np.float64), extract_cranial_scalp_zones(head_V, head_F)
    vn, c_head = zones["vertex_normals"].astype(np.float64), zones["cranial_center"].astype(np.float64)
    r_head, ell_r = float(zones["cranial_radius"]), zones["cranial_ellipsoid_radii"].astype(np.float64)
    c_neck, r_neck = zones["neck_center"].astype(np.float64), float(zones["neck_radius"])
    zone_scale, lift, drape, wave_amp = _STYLES[style]
    rng, non_empty = np.random.default_rng(seed), [z for z in ZONE_NAMES if len(zones[z]) > 0]
    if not non_empty:
        raise ValueError("No valid cranial scalp vertices detected on head_V")
    raw_w = np.array([_ZONE_WEIGHTS[z] for z in non_empty], dtype=np.float64)
    raw_w /= raw_w.sum()
    counts = np.maximum(np.floor(raw_w * n_strands).astype(np.int32), 1 if n_strands >= len(non_empty) else 0)
    diff, order = int(n_strands - counts.sum()), np.argsort(-raw_w)
    for i in range(abs(diff)):
        slot = int(order[i % len(non_empty)])
        counts[slot] += 1 if diff > 0 else (-1 if counts[slot] > 1 else 0)
    root_idx_parts, zone_labels = [], []
    for z, cnt in zip(non_empty, counts):
        if cnt > 0:
            root_idx_parts.append(zones[z][_fps_indices(V[zones[z]], int(cnt), rng)])
            zone_labels.extend([z] * int(cnt))
    root_vidx = np.concatenate(root_idx_parts).astype(np.int32)
    S, K, P = int(len(root_vidx)), int(segments_per_strand), int(segments_per_strand) + 1
    root_n = vn[root_vidx]
    roots = V[root_vidx] + min(0.002, 0.025 * r_head) * root_n
    rel_r0 = roots - c_head[None, :]
    low_r0 = np.linalg.norm(rel_r0, axis=1) < (r_head + 0.001)
    if np.any(low_r0):
        roots[low_r0] = c_head[None, :] + (r_head + 0.001) * _unit(rel_r0[low_r0])
    seg_ds = (float(length_m) * np.array([zone_scale[z] for z in zone_labels]) * rng.uniform(0.90, 1.10, size=S)) / float(K)
    g_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    radial_xz = _unit(np.stack([roots[:, 0] - c_head[0], np.zeros(S), roots[:, 2] - c_head[2]], axis=1), 1e-6)
    t_grav = g_down[None, :] - np.sum(g_down[None, :] * root_n, axis=1, keepdims=True) * root_n
    front_m = (roots[:, 2] - c_head[2]) > 0.05 * r_head
    part_dir = _unit(np.stack([np.where(roots[:, 0] >= c_head[0], 0.78, -0.78), np.full(S, -0.05), np.full(S, -0.62)], axis=1))
    prev_dir = _unit(np.where(front_m[:, None], part_dir, 0.60 * t_grav + 0.40 * radial_xz), 1e-6)
    phase, centerlines, eye3 = rng.uniform(0.0, 2.0 * np.pi, size=S), np.empty((S, P, 3), dtype=np.float64), np.eye(3)
    centerlines[:, 0] = roots
    for k in range(1, P):
        frac = float(k) / float(K)
        lat = _unit(np.cross(prev_dir, root_n), 1e-6)
        sweep = np.where(front_m[:, None], (0.75 * np.exp(-0.9 * k)) * part_dir, 0.0)
        step_dir = _unit(
            0.55 * prev_dir + sweep + (lift * np.exp(-1.6 * k)) * root_n
            + (drape * (0.25 + 0.75 * frac)) * g_down[None, :] + (wave_amp * np.sin(3.2 * frac * np.pi + phase))[:, None] * lat
        )
        centerlines[:, k] = _project_node_constraints(
            centerlines[:, k - 1], centerlines[:, k - 1] + seg_ds[:, None] * step_dir,
            seg_ds, c_head, eye3, r_head + 0.002, ell_r + 0.002, c_neck, r_neck + 0.002,
        )
        prev_dir = _unit(centerlines[:, k] - centerlines[:, k - 1])
    rest_lengths = np.linalg.norm(centerlines[:, 1:] - centerlines[:, :-1], axis=2).astype(np.float32)
    t_nodes = np.linspace(0.0, 1.0, P, dtype=np.float64)
    half_widths = np.broadcast_to(float(width_m) * (0.50 * (1.0 - 0.88 * (t_nodes ** 1.6)) * (1.0 + 0.12 * np.sin(np.pi * t_nodes)))[None, :], (S, P)).copy()
    V_rest, rest_sides = _build_ribbon_vertices(centerlines, half_widths, c_head, c_neck, r_head, r_neck)
    v_l0 = ((np.arange(S, dtype=np.int32)[:, None] * P + np.arange(K, dtype=np.int32)[None, :]) * 2).reshape(-1)
    F_rib = np.concatenate([np.stack([v_l0, v_l0 + 2, v_l0 + 1], axis=1), np.stack([v_l0 + 1, v_l0 + 2, v_l0 + 3], axis=1)], axis=0).astype(np.int32)
    u_pair = np.stack([(np.arange(S, dtype=np.float32) + 0.05) / float(S), (np.arange(S, dtype=np.float32) + 0.95) / float(S)], axis=1)
    UV = np.stack([np.broadcast_to(u_pair[:, None, :], (S, P, 2)), np.broadcast_to(t_nodes.astype(np.float32)[None, :, None], (S, P, 2))], axis=-1).reshape(S * P * 2, 2)
    seg_idx = np.broadcast_to(np.arange(P, dtype=np.int32)[None, :, None], (S, P, 2)).reshape(-1).copy()
    return CranialHairGroom(
        V_rest=V_rest.astype(np.float32), F=F_rib, UV=UV.astype(np.float32), strand_roots=roots.astype(np.float32),
        strand_seg_idx=seg_idx, rest_lengths=rest_lengths, strand_centerlines=centerlines.astype(np.float32),
        strand_half_widths=half_widths.astype(np.float32), rest_side_axes=rest_sides.astype(np.float32),
        strand_zones=tuple(zone_labels), root_vertex_indices=root_vidx, head_sphere_center=c_head.astype(np.float32),
        head_sphere_radius=r_head, head_ellipsoid_radii=ell_r.astype(np.float32),
        neck_sphere_center=c_neck.astype(np.float32), neck_sphere_radius=r_neck, style=style, n_strands=S, segments_per_strand=K,
    )


def _interp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    dR = R1 @ R0.T
    angle = float(np.arccos(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0)))
    if angle < 1e-6:
        return R0.copy()
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    wn = float(np.linalg.norm(w))
    if wn < 1e-8:
        return R1.copy() if alpha >= 0.5 else R0.copy()
    ax, th = w / wn, alpha * angle
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)) @ R0


def simulate_hair_ftlx_sequence(
    groom: CranialHairGroom, head_R_seq: np.ndarray, head_P_seq: np.ndarray, *, fps: float = 30.0,
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0), damping: float = 0.82,
    stiffness: float = 0.65, head_sphere_radius_m: float | None = None,
) -> np.ndarray:
    """Vectorized Follow-The-Leader XPBD hair solver across `(T, N_verts, 3)` with skull/neck collisions."""
    R_seq, P_seq = np.asarray(head_R_seq, dtype=np.float64), np.asarray(head_P_seq, dtype=np.float64)
    if R_seq.ndim != 3 or R_seq.shape[1:] != (3, 3) or P_seq.ndim != 2 or P_seq.shape != (R_seq.shape[0], 3):
        raise ValueError(f"Expected head_R_seq (T,3,3) and head_P_seq (T,3), got {R_seq.shape} and {P_seq.shape}")
    T = int(R_seq.shape[0])
    out = np.empty((T, groom.V_rest.shape[0], 3), dtype=np.float32)
    if T == 0:
        return out
    P = groom.strand_centerlines.shape[1]
    C_rest, hw = groom.strand_centerlines.astype(np.float64), groom.strand_half_widths.astype(np.float64)
    root_sides_rest, L_seg = groom.rest_side_axes[:, 0].astype(np.float64), groom.rest_lengths.astype(np.float64)
    c_head_loc, c_neck_loc = groom.head_sphere_center.astype(np.float64), groom.neck_sphere_center.astype(np.float64)
    r_head = float(groom.head_sphere_radius if head_sphere_radius_m is None else head_sphere_radius_m)
    r_neck = float(groom.neck_sphere_radius)
    ell_opt = groom.head_ellipsoid_radii.astype(np.float64) if head_sphere_radius_m is None else None
    g_vec, n_sub = np.asarray(gravity, dtype=np.float64).reshape(1, 1, 3), 4
    dt_sub, damp_sub = (1.0 / max(float(fps), 1.0)) / float(n_sub), float(np.clip(damping, 0.0, 0.999)) ** (1.0 / float(n_sub))
    w_frame = np.clip(float(np.clip(stiffness, 0.0, 1.0)) * (0.28 + 0.72 * ((1.0 - np.linspace(0.0, 1.0, P - 1)) ** 1.4)), 0.0, 0.98)
    alpha_sub = (1.0 - (1.0 - w_frame) ** (1.0 / float(n_sub)))[None, :, None]
    C_sim = C_rest @ R_seq[0].T + P_seq[0][None, None, :]
    c_h0, c_n0 = R_seq[0] @ c_head_loc + P_seq[0], R_seq[0] @ c_neck_loc + P_seq[0]
    if head_sphere_radius_m is not None:
        for k in range(1, P):
            C_sim[:, k] = _project_node_constraints(C_sim[:, k - 1], C_sim[:, k], L_seg[:, k - 1], c_h0, R_seq[0], r_head, None, c_n0, r_neck)
    out[0] = _build_ribbon_vertices(C_sim, hw, c_h0, c_n0, r_head, r_neck, root_sides_rest @ R_seq[0].T)[0].astype(np.float32)
    vel = np.zeros_like(C_sim)
    for t in range(1, T):
        for sub in range(1, n_sub + 1):
            frac = float(sub) / float(n_sub)
            R_s, P_s = _interp_rot(R_seq[t - 1], R_seq[t], frac), (1.0 - frac) * P_seq[t - 1] + frac * P_seq[t]
            c_hs, c_ns, C_tgt = R_s @ c_head_loc + P_s, R_s @ c_neck_loc + P_s, C_rest @ R_s.T + P_s[None, None, :]
            C_old, C_pred = C_sim.copy(), C_sim + dt_sub * vel + (dt_sub * dt_sub) * g_vec
            C_pred[:, 1:] = (1.0 - alpha_sub) * C_pred[:, 1:] + alpha_sub * C_tgt[:, 1:]
            C_pred[:, 0] = C_tgt[:, 0]
            for k in range(1, P):
                C_pred[:, k] = _project_node_constraints(C_pred[:, k - 1], C_pred[:, k], L_seg[:, k - 1], c_hs, R_s, r_head, ell_opt, c_ns, r_neck)
            vel = ((C_pred - C_old) / dt_sub) * damp_sub
            vel[:, 0], C_sim = 0.0, C_pred
        c_ht, c_nt = R_seq[t] @ c_head_loc + P_seq[t], R_seq[t] @ c_neck_loc + P_seq[t]
        out[t] = _build_ribbon_vertices(C_sim, hw, c_ht, c_nt, r_head, r_neck, root_sides_rest @ R_seq[t].T)[0].astype(np.float32)
    return out


def export_hair_layer_ithm(
    groom_V_seq: np.ndarray, groom: CranialHairGroom, out_bin: pathlib.Path | str, *,
    fps: float = 30.0, texture_path: pathlib.Path | str | None = None, include_normals: bool = False,
) -> dict:
    """Export simulated cranial hair sequence into `ITHM` v1 `.bin` + `.json` for C++ `MeshClip`."""
    v_seq = np.asarray(groom_V_seq, dtype=np.float32)
    v_seq = v_seq[None, ...] if v_seq.ndim == 2 else v_seq
    if v_seq.ndim != 3 or v_seq.shape[1] != groom.V_rest.shape[0] or v_seq.shape[2] != 3:
        raise ValueError(f"Expected groom_V_seq shape (T, {groom.V_rest.shape[0]}, 3), got {v_seq.shape}")
    bin_p = pathlib.Path(out_bin)
    return write_ithm_v1(
        V_seq=v_seq, T_v=groom.F, T_uv=groom.UV, out_bin=bin_p, fps=float(fps), texture_path=texture_path,
        extra_meta={"layer": "cranial_hair", "hair_style": groom.style, "n_strands": int(groom.n_strands),
                    "segments_per_strand": int(groom.segments_per_strand), "hair_mesh_bin": str(bin_p.resolve())},
        include_normals=bool(include_normals),
    )


__all__ = [
    "CranialHairGroom", "ZONE_NAMES", "export_hair_layer_ithm",
    "extract_cranial_scalp_zones", "generate_cranial_hair_ribbons", "simulate_hair_ftlx_sequence",
]
