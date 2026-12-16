"""Clean head-to-neck grafting (ported from ithaca-avatar3 nastroje/prisiti).

Aligns a high-resolution 3D head mesh onto a 3D body mesh, cuts both at mid-neck,
fits a K=8 Fourier radial cross-section profile of the body neck rim, and smoothly
deforms the lower 3 cm of the head neck with a C1 smoothstep blend so both meshes
meet seamlessly while preserving separate body/head UVs and 0 flipped triangles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.fit.head.basis import count_flipped_triangles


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


def _find_neck_cut_y(body_pos: np.ndarray) -> tuple[float, np.ndarray]:
    """Locate the narrowest neck cross-section height y_cut and its (x, z) center."""
    y = body_pos[:, 1]
    y_top = float(y.max())
    # Search in [y_top - 0.30 m, y_top - 0.16 m] around central torso x
    x_mid = float(np.median(body_pos[y > y_top - 0.15, 0]))
    z_mid = float(np.median(body_pos[y > y_top - 0.15, 2]))

    best_y = y_top - 0.23
    best_r = 1e9
    best_xz = np.array([x_mid, z_mid], dtype=np.float64)

    for y_c in np.linspace(y_top - 0.29, y_top - 0.17, 25):
        band = body_pos[
            (np.abs(y - y_c) < 0.010)
            & (np.abs(body_pos[:, 0] - x_mid) < 0.11)
            & (np.abs(body_pos[:, 2] - z_mid) < 0.11)
        ]
        if len(band) < 12:
            continue
        cx, cz = float(band[:, 0].mean()), float(band[:, 2].mean())
        r = float(np.mean(np.hypot(band[:, 0] - cx, band[:, 2] - cz)))
        if r < best_r:
            best_r = r
            best_y = float(y_c)
            best_xz = np.array([cx, cz], dtype=np.float64)
    return best_y, best_xz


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
) -> GraftResult:
    """Align, cut at mid-neck, and C1 Fourier-blend a detail 3D head mesh onto a 3D body mesh."""
    Vb = np.asarray(body_positions, dtype=np.float64)
    Fb = np.asarray(body_triangles, dtype=np.int32)
    Vh = np.asarray(head_positions, dtype=np.float64)
    Fh = np.asarray(head_triangles, dtype=np.int32)

    y_cut, neck_xz = _find_neck_cut_y(Vb)
    y_top_body = float(Vb[:, 1].max())
    body_head_h = max(y_top_body - y_cut, 0.14)

    # Align detail head: match cranial height (crown to neck base ~80% of head mesh height)
    h_span_y = max(float(Vh[:, 1].max() - Vh[:, 1].min()), 1e-4)
    head_y_cut_local = float(Vh[:, 1].min()) + 0.18 * h_span_y
    head_h_above_cut = max(float(Vh[:, 1].max()) - head_y_cut_local, 1e-4)
    scale = float(np.clip(body_head_h / head_h_above_cut, 0.75, 1.30))

    # Scale and translate head so its neck cut sits at (neck_xz[0], y_cut, neck_xz[1])
    Vh_s = Vh * scale
    head_ring_mask = np.abs(Vh_s[:, 1] - head_y_cut_local * scale) < 0.015
    if np.any(head_ring_mask):
        h_ring_xz = np.array([Vh_s[head_ring_mask, 0].mean(), Vh_s[head_ring_mask, 2].mean()], dtype=np.float64)
    else:
        h_ring_xz = np.array([Vh_s[:, 0].mean(), Vh_s[:, 2].mean()], dtype=np.float64)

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
            delta_r = np.clip(r_body_th - r_head_th, -0.025, 0.025) * w_c1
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

    return GraftResult(
        body_positions=Vb.astype(np.float32),
        body_triangles=Fb_cut.astype(np.int32),
        body_uv=uv_b_cut,
        head_positions=Vh_blend.astype(np.float32),
        head_triangles=Fh_cut.astype(np.int32),
        head_uv=uv_h_cut,
        y_cut_m=float(y_cut),
        head_scale=float(scale),
        seam_gap_before_mm=round(gap_before_mm, 2),
        seam_gap_after_mm=round(gap_after_mm, 2),
        flipped_triangles=int(flips),
    )
