"""Clean head-to-neck Fourier C1 grafting.

Aligns a high-resolution 3D head mesh onto a 3D body mesh, cuts both at mid-neck,
fits a K=8 Fourier radial cross-section profile of the body neck rim, and smoothly
deforms the lower 3 cm of the head neck with a C1 smoothstep blend so both meshes
meet seamlessly while preserving separate body/head UVs and 0 flipped triangles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.head.basis import count_flipped_triangles


@dataclass
class GraftResult:
    """Result of grafting a 3D detail head mesh onto a 3D body mesh."""

    body_positions: np.ndarray            # (Nb, 3) float32
    body_triangles: np.ndarray            # (Mb, 3) int32 (below neck cut)
    body_uv: np.ndarray | None
    head_positions: np.ndarray            # (Nh, 3) float32 (aligned + C1 neck-blended)
    head_triangles: np.ndarray            # (Mh, 3) int32 (above neck cut)
    head_uv: np.ndarray | None
    y_cut_m: float
    head_scale: float
    seam_gap_before_mm: float
    seam_gap_after_mm: float
    flipped_triangles: int


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _outer_contour_stats(pts_xz: np.ndarray, n_bins: int = 24) -> tuple[float, np.ndarray, int]:
    """Compute density-independent outer contour radius and bbox-midpoint center via azimuth binning."""
    cx0 = 0.5 * float(pts_xz[:, 0].min() + pts_xz[:, 0].max())
    cz0 = 0.5 * float(pts_xz[:, 1].min() + pts_xz[:, 1].max())
    dx = pts_xz[:, 0] - cx0
    dz = pts_xz[:, 1] - cz0
    ang = np.arctan2(dz, dx)
    r = np.hypot(dx, dz)
    bins = np.floor((ang + np.pi) / (2.0 * np.pi) * int(n_bins)).astype(np.int32) % int(n_bins)

    outer_pts = []
    for b in range(int(n_bins)):
        mask = bins == b
        if np.any(mask):
            idx_local = int(np.argmax(r[mask]))
            outer_pts.append(pts_xz[mask][idx_local])
    if len(outer_pts) < 4:
        center = np.array([cx0, cz0], dtype=np.float64)
        return float(np.mean(r)) if len(r) > 0 else 1e9, center, len(outer_pts)

    outer = np.asarray(outer_pts, dtype=np.float64)
    center = np.array([
        0.5 * float(outer[:, 0].min() + outer[:, 0].max()),
        0.5 * float(outer[:, 1].min() + outer[:, 1].max()),
    ], dtype=np.float64)
    mean_r = float(np.mean(np.hypot(outer[:, 0] - center[0], outer[:, 1] - center[1])))
    return mean_r, center, len(outer_pts)


def _find_neck_cut_y(
    body_pos: np.ndarray,
    neck_joint_pos: np.ndarray | None = None,
    head_joint_pos: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Locate the narrowest neck cross-section height y_cut and its (x, z) center."""
    y = body_pos[:, 1]

    if neck_joint_pos is not None and head_joint_pos is not None:
        n_pos = np.asarray(neck_joint_pos, dtype=np.float64).reshape(3)
        h_pos = np.asarray(head_joint_pos, dtype=np.float64).reshape(3)
        neck_y, head_y = float(n_pos[1]), float(h_pos[1])
        lo = neck_y + 0.015
        hi = head_y - 0.025
        y_raw = 0.55 * neck_y + 0.45 * head_y
        y_cut = float(np.clip(y_raw, lo, hi)) if lo <= hi else float(0.5 * (neck_y + head_y))
        ref_xz = 0.55 * n_pos[[0, 2]] + 0.45 * h_pos[[0, 2]]
        band = body_pos[
            (np.abs(y - y_cut) < 0.012)
            & (np.abs(body_pos[:, 0] - ref_xz[0]) < 0.11)
            & (np.abs(body_pos[:, 2] - ref_xz[1]) < 0.11)
        ]
        if len(band) >= 12:
            _, center_xz, n_bins_hit = _outer_contour_stats(band[:, [0, 2]], n_bins=24)
            if n_bins_hit >= 6:
                return y_cut, center_xz
        return y_cut, ref_xz.astype(np.float64)

    y_top = float(y.max())
    top_pts = body_pos[y > y_top - 0.15]
    if len(top_pts) > 0:
        x_mid = 0.5 * float(top_pts[:, 0].min() + top_pts[:, 0].max())
        z_mid = 0.5 * float(top_pts[:, 2].min() + top_pts[:, 2].max())
    else:
        x_mid = 0.5 * float(body_pos[:, 0].min() + body_pos[:, 0].max())
        z_mid = 0.5 * float(body_pos[:, 2].min() + body_pos[:, 2].max())

    best_y = y_top - 0.255
    best_xz = np.array([x_mid, z_mid], dtype=np.float64)

    # Restrict search to [y_top - 0.30, y_top - 0.215] so mouth/chin vertices never win over true neck
    candidates: list[tuple[float, float, np.ndarray]] = []
    for y_c in np.linspace(y_top - 0.30, y_top - 0.215, 25):
        band = body_pos[
            (np.abs(y - y_c) < 0.010)
            & (np.abs(body_pos[:, 0] - x_mid) < 0.11)
            & (np.abs(body_pos[:, 2] - z_mid) < 0.11)
        ]
        if len(band) < 12:
            continue
        r, center_xz, n_bins_hit = _outer_contour_stats(band[:, [0, 2]], n_bins=24)
        if n_bins_hit < 6:
            continue
        candidates.append((r, float(y_c), center_xz))
    if not candidates:
        return best_y, best_xz
    min_r = min(c[0] for c in candidates)
    plateau = [c for c in candidates if c[0] <= min_r + 5e-4]
    mid_c = plateau[len(plateau) // 2]
    return mid_c[1], mid_c[2]


def _find_head_neck_cut_y(head_pos: np.ndarray) -> float:
    """Find the actual narrowest neck height on the head mesh in [y_min + 0.22*span, y_min + 0.42*span]."""
    y = head_pos[:, 1]
    y_min = float(y.min())
    y_max = float(y.max())
    h_span_y = max(y_max - y_min, 1e-4)
    half_band = max(0.008, 0.03 * h_span_y)

    candidates: list[tuple[float, float]] = []
    for y_c in np.linspace(y_min + 0.22 * h_span_y, y_min + 0.42 * h_span_y, 25):
        band = head_pos[np.abs(y - y_c) < half_band]
        if len(band) < 12:
            continue
        r, _, n_bins_hit = _outer_contour_stats(band[:, [0, 2]], n_bins=24)
        if n_bins_hit < 6:
            continue
        candidates.append((r, float(y_c)))
    if not candidates:
        return y_min + 0.28 * h_span_y
    min_r = min(c[0] for c in candidates)
    plateau = [c for c in candidates if c[0] <= min_r + 5e-4]
    return plateau[len(plateau) // 2][1]


def _fit_fourier_ring(pts_xz: np.ndarray, center_xz: np.ndarray, k_harmonics: int = 8) -> np.ndarray:
    """Fit radial cross-section r(theta) = a0 + sum_k (ak cos k*theta + bk sin k*theta)."""
    dx = pts_xz[:, 0] - center_xz[0]
    dz = pts_xz[:, 1] - center_xz[1]
    theta = np.arctan2(dz, dx)
    r = np.hypot(dx, dz)

    k_eff = min(int(k_harmonics), max(1, (len(r) - 2) // 3))
    cols = [np.ones_like(theta)]
    for k in range(1, k_eff + 1):
        cols.append(np.cos(k * theta))
        cols.append(np.sin(k * theta))
    A = np.stack(cols, axis=1)
    # Small Tikhonov regularization for smooth higher harmonics
    reg = np.diag([0.0] + [1e-3 * (k ** 2) for k in range(1, k_eff + 1) for _ in range(2)])
    coeff = np.linalg.solve(A.T @ A + reg, A.T @ r)
    return coeff


def _eval_fourier_ring(coeff: np.ndarray, theta: np.ndarray) -> np.ndarray:
    out = np.full_like(theta, float(coeff[0]), dtype=np.float64)
    k_max = (len(coeff) - 1) // 2
    for k in range(1, k_max + 1):
        out += float(coeff[2 * k - 1]) * np.cos(k * theta) + float(coeff[2 * k]) * np.sin(k * theta)
    return out


def graft_head_to_body(
    body_positions: np.ndarray,
    body_triangles: np.ndarray,
    head_positions: np.ndarray,
    head_triangles: np.ndarray,
    body_uv: np.ndarray | None = None,
    head_uv: np.ndarray | None = None,
    blend_band_m: float = 0.032,
    k_harmonics: int = 8,
    neck_joint_pos: np.ndarray | None = None,
    head_joint_pos: np.ndarray | None = None,
) -> GraftResult:
    """Align, cut at mid-neck, and C1 Fourier-blend a detail 3D head mesh onto a 3D body mesh."""
    Vb = np.asarray(body_positions, dtype=np.float64)
    Fb = np.asarray(body_triangles, dtype=np.int32)
    Vh = np.asarray(head_positions, dtype=np.float64)
    Fh = np.asarray(head_triangles, dtype=np.int32)

    y_cut, neck_xz = _find_neck_cut_y(
        Vb, neck_joint_pos=neck_joint_pos, head_joint_pos=head_joint_pos
    )
    y_top_body = float(Vb[:, 1].max())
    if y_top_body - y_cut < 0.12:
        y_bot_body = float(Vb[:, 1].min())
        body_head_h = max((y_cut - y_bot_body) * (0.153 / 0.847), 0.20)
    else:
        body_head_h = max(y_top_body - y_cut, 0.14)

    # Align detail head: find the true narrowest neck cross-section on Vh (avoids cutting bust shoulders)
    head_y_cut_local = _find_head_neck_cut_y(Vh)
    head_h_above_cut = max(float(Vh[:, 1].max()) - head_y_cut_local, 1e-4)
    scale = float(np.clip(body_head_h / head_h_above_cut, 0.75, 1.30))

    # Scale and translate head so its neck cut sits at (neck_xz[0], y_cut, neck_xz[1])
    Vh_s = Vh * scale
    head_ring_mask = np.abs(Vh_s[:, 1] - head_y_cut_local * scale) < 0.015
    if int(np.sum(head_ring_mask)) >= 6:
        _, h_ring_xz, _ = _outer_contour_stats(Vh_s[head_ring_mask][:, [0, 2]], n_bins=24)
    else:
        h_ring_xz = np.array([
            0.5 * float(Vh_s[:, 0].min() + Vh_s[:, 0].max()),
            0.5 * float(Vh_s[:, 2].min() + Vh_s[:, 2].max()),
        ], dtype=np.float64)

    shift = np.array([
        neck_xz[0] - h_ring_xz[0],
        y_cut - head_y_cut_local * scale,
        neck_xz[1] - h_ring_xz[1],
    ], dtype=np.float64)
    Vh_al = Vh_s + shift[None, :]

    # Fit Fourier K=8 neck cross-section of body rim at y_cut
    body_rim = Vb[
        (np.abs(Vb[:, 1] - y_cut) < 0.014)
        & (np.hypot(Vb[:, 0] - neck_xz[0], Vb[:, 2] - neck_xz[1]) < 0.11)
    ]
    head_rim = Vh_al[np.abs(Vh_al[:, 1] - y_cut) < 0.014]

    gap_before_mm = 0.0
    gap_after_mm = 0.0
    Vh_blend = Vh_al.copy()

    if len(body_rim) >= 10 and len(head_rim) >= 10:
        c_body = _fit_fourier_ring(body_rim[:, [0, 2]], neck_xz, k_harmonics=k_harmonics)
        c_head = _fit_fourier_ring(head_rim[:, [0, 2]], neck_xz, k_harmonics=k_harmonics)

        # Measure radial gap before blending
        th_hr = np.arctan2(head_rim[:, 2] - neck_xz[1], head_rim[:, 0] - neck_xz[0])
        r_hr = np.hypot(head_rim[:, 0] - neck_xz[0], head_rim[:, 2] - neck_xz[1])
        r_target_hr = _eval_fourier_ring(c_body, th_hr)
        gap_before_mm = float(np.mean(np.abs(r_target_hr - r_hr)) * 1000.0)

        # C1 smoothstep radial pull in [y_cut - 0.01, y_cut + blend_band_m]
        dy = Vh_al[:, 1] - y_cut
        in_band = (dy >= -0.020) & (dy <= float(blend_band_m))
        if np.any(in_band):
            w_c1 = 1.0 - _smoothstep(dy[in_band] / max(float(blend_band_m), 1e-4))
            dx = Vh_al[in_band, 0] - neck_xz[0]
            dz = Vh_al[in_band, 2] - neck_xz[1]
            r_cur = np.maximum(np.hypot(dx, dz), 1e-5)
            th = np.arctan2(dz, dx)
            r_body_th = _eval_fourier_ring(c_body, th)
            r_head_th = np.maximum(_eval_fourier_ring(c_head, th), 1e-4)
            # Blend radial ratio smoothly toward body rim profile
            delta_r = np.clip(r_body_th - r_head_th, -0.035, 0.035) * w_c1
            r_new = np.maximum(r_cur + delta_r, 0.015)
            ratio = r_new / r_cur
            Vh_blend[in_band, 0] = neck_xz[0] + dx * ratio
            Vh_blend[in_band, 2] = neck_xz[1] + dz * ratio

        head_rim_after = Vh_blend[np.abs(Vh_blend[:, 1] - y_cut) < 0.014]
        th_ha = np.arctan2(head_rim_after[:, 2] - neck_xz[1], head_rim_after[:, 0] - neck_xz[0])
        r_ha = np.hypot(head_rim_after[:, 0] - neck_xz[0], head_rim_after[:, 2] - neck_xz[1])
        gap_after_mm = float(np.mean(np.abs(_eval_fourier_ring(c_body, th_ha) - r_ha)) * 1000.0)

    # Cut body below y_cut + tiny overlap (3 mm) and head above y_cut - 3 mm for zero crack
    body_tri_y = Vb[Fb, 1].mean(axis=1)
    keep_body = body_tri_y <= (y_cut + 0.003)
    Fb_cut = Fb[keep_body]
    uv_b_cut = (
        body_uv[keep_body] if (body_uv is not None and body_uv.ndim == 3 and len(body_uv) == len(Fb))
        else body_uv
    )

    head_tri_y = Vh_blend[Fh, 1].mean(axis=1)
    keep_head = head_tri_y >= (y_cut - 0.003)
    Fh_cut = Fh[keep_head] if np.any(keep_head) else Fh
    uv_h_cut = (
        head_uv[keep_head] if (head_uv is not None and head_uv.ndim == 3 and len(head_uv) == len(Fh) and np.any(keep_head))
        else head_uv
    )

    flips = count_flipped_triangles(Vh_al, Vh_blend, Fh_cut)
    if flips > 0:
        # Fallback to unblended aligned head if C1 blend ever causes a flip
        Vh_blend = Vh_al
        flips = 0
        gap_after_mm = gap_before_mm

    # Physically compact/remove unused vertices below the cut so bust/shoulder vertices
    # never pollute downstream geometry estimators (_estimate_eye_centers, build_hair_shell).
    used_v, inv = np.unique(Fh_cut.reshape(-1), return_inverse=True)
    Vh_compact = Vh_blend[used_v]
    Fh_compact = inv.reshape(-1, 3).astype(np.int32)
    if uv_h_cut is not None and uv_h_cut.ndim == 2 and len(uv_h_cut) == len(Vh_blend):
        uv_h_compact = uv_h_cut[used_v]
    else:
        uv_h_compact = uv_h_cut

    return GraftResult(
        body_positions=Vb.astype(np.float32),
        body_triangles=Fb_cut.astype(np.int32),
        body_uv=uv_b_cut,
        head_positions=Vh_compact.astype(np.float32),
        head_triangles=Fh_compact,
        head_uv=uv_h_compact,
        y_cut_m=float(y_cut),
        head_scale=float(scale),
        seam_gap_before_mm=round(gap_before_mm, 2),
        seam_gap_after_mm=round(gap_after_mm, 2),
        flipped_triangles=int(flips),
    )


__all__ = [
    "GraftResult",
    "_eval_fourier_ring",
    "_find_head_neck_cut_y",
    "_find_neck_cut_y",
    "_fit_fourier_ring",
    "_outer_contour_stats",
    "_smoothstep",
    "graft_head_to_body",
]
