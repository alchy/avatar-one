"""Direct multi-view UV texture baking from calibrated video frames (no legacy bank transfer).

Uses `HeadPoseTrack` (OpenCV pinhole camera + 6-DOF head pose), z-buffer visibility,
view-angle cosine^3 weighting, and robust Tukey biweight IRLS across views to produce
clean UV albedo maps while preserving authentic subject eyebrows and suppressing occlusions.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.head_bank import HeadPoseTrack


def _rasterize_cam_zbuf(
    p_cam: np.ndarray,
    triangles: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    w_img: int,
    h_img: int,
) -> np.ndarray:
    """Triangle z-buffer in camera space (H, W) float32 so occluded back/side faces never leak through."""
    z = np.maximum(p_cam[:, 2], 1e-4)
    u = fx * p_cam[:, 0] / z + cx
    v = fy * p_cam[:, 1] / z + cy

    v0 = p_cam[triangles[:, 0]]
    v1 = p_cam[triangles[:, 1]]
    v2 = p_cam[triangles[:, 2]]
    z_tri = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    valid = z_tri > 0.05
    f_idx = np.flatnonzero(valid)
    order = f_idx[np.argsort(-z_tri[f_idx])]

    pts2d = np.stack([u, v], axis=-1)
    tri_pts = np.round(pts2d[triangles[order]]).astype(np.int32)
    zbuf = np.full((h_img, w_img), 1e6, dtype=np.float32)
    z_vals = z_tri[order]
    for k in range(len(order)):
        cv2.fillConvexPoly(zbuf, tri_pts[k], float(z_vals[k]))
    return zbuf


def _delight_sh1(rgb: np.ndarray, normals: np.ndarray, weights: np.ndarray | None = None, strength: float = 0.65) -> np.ndarray:
    """Intrinsic SH-1 irradiance de-lighting: removes directional studio shading from baked albedo."""
    if len(rgb) < 64:
        return rgb
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    mid = (lum > 0.12) & (lum < 0.88)
    if int(mid.sum()) < 48:
        return rgb
    n_m = normals[mid].astype(np.float64)
    y_m = lum[mid].astype(np.float64)
    A_m = np.column_stack([np.ones(len(n_m)), n_m[:, 0], n_m[:, 1], n_m[:, 2]])
    if weights is not None:
        w = np.maximum(weights[mid].astype(np.float64), 1e-4)
        Aw = A_m * w[:, None]
        H = Aw.T @ A_m + np.diag([1e-3, 25.0, 25.0, 25.0])
        rhs = Aw.T @ y_m
    else:
        H = A_m.T @ A_m + np.diag([1e-3, 25.0, 25.0, 25.0])
        rhs = A_m.T @ y_m
    try:
        c = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return rgb
    A_all = np.column_stack([np.ones(len(normals)), normals[:, 0], normals[:, 1], normals[:, 2]])
    irrad = np.maximum(A_all @ c, 0.08)
    ref_e = max(float(np.median(irrad[mid])), 0.1)
    ratio = irrad / ref_e
    gain = np.clip(1.0 / ((1.0 - strength) + strength * ratio), 0.74, 1.32).astype(np.float32)
    return np.clip(rgb * gain[:, None], 0.0, 1.0)


def _pull_push_fill_rgb(img_rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Multi-scale pull-push pyramid fill for seamless UV atlas hole completion."""
    h, w, _ = img_rgb.shape
    if valid_mask.all() or not valid_mask.any():
        return img_rgb.copy()

    imgs = [img_rgb * valid_mask[:, :, None].astype(np.float32)]
    ws = [valid_mask.astype(np.float32)]
    cur_h, cur_w = h, w
    while cur_h > 4 and cur_w > 4:
        nh, nw = max(2, cur_h // 2), max(2, cur_w // 2)
        imgs.append(cv2.resize(imgs[-1], (nw, nh), interpolation=cv2.INTER_AREA))
        ws.append(cv2.resize(ws[-1], (nw, nh), interpolation=cv2.INTER_AREA))
        cur_h, cur_w = nh, nw

    w_top = ws[-1]
    c_top = imgs[-1] / np.maximum(w_top[:, :, None], 1e-6)
    if (w_top <= 1e-6).any() and (w_top > 1e-6).any():
        c_top[w_top <= 1e-6] = np.median(c_top[w_top > 1e-6], axis=0)

    cur = c_top
    for lvl in range(len(imgs) - 2, -1, -1):
        lh, lw = imgs[lvl].shape[:2]
        up = cv2.resize(cur, (lw, lh), interpolation=cv2.INTER_LINEAR)
        wl = ws[lvl]
        has_w = wl > 1e-4
        norm_c = np.where(has_w[:, :, None], imgs[lvl] / np.maximum(wl[:, :, None], 1e-6), up)
        alpha = np.clip(wl * 1.5, 0.0, 1.0)[:, :, None]
        cur = norm_c * alpha + up * (1.0 - alpha)
    return np.clip(cur, 0.0, 1.0).astype(np.float32)


@dataclass
class TextureViewFrame:
    """Single video frame input for direct multi-view UV texture baking."""

    track_index: int
    rgb: np.ndarray                      # (H, W, 3) uint8 or float32 in [0, 1]
    valid_mask: np.ndarray | None = None # (H, W) bool optional skin/unoccluded mask
    weight: float = 1.0


@dataclass
class DirectBakeResult:
    """Baked UV texture atlas and coverage/confidence diagnostics."""

    color_rgb: np.ndarray    # (R, R, 3) float32 in [0, 1]
    confidence: np.ndarray   # (R, R) float32 in [0, 1]
    coverage: np.ndarray     # (R, R) bool
    frames_used: int


def _vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals (N, 3)."""
    v0 = positions[triangles[:, 0]]
    v1 = positions[triangles[:, 1]]
    v2 = positions[triangles[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(positions, dtype=np.float64)
    np.add.at(vn, triangles[:, 0], fn)
    np.add.at(vn, triangles[:, 1], fn)
    np.add.at(vn, triangles[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(norms, 1e-12)
    # Ensure outward-pointing normals regardless of input mesh winding
    center = positions.mean(axis=0)
    if float(np.mean(np.sum((positions - center[None, :]) * vn, axis=1))) < 0.0:
        vn = -vn
    return vn


def _rasterize_uv_surface(
    positions: np.ndarray,
    normals: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize mesh triangles into a (R, R) UV grid returning covered texel coords, 3D pos, and normals."""
    res = int(resolution)
    tri_img = np.full((res, res), -1, dtype=np.int32)
    bary_img = np.zeros((res, res, 3), dtype=np.float32)

    per_corner = (uv.ndim == 3)
    if per_corner:
        uv_px = np.stack([uv[:, :, 0] * (res - 1), (1.0 - uv[:, :, 1]) * (res - 1)], axis=2)
    else:
        uv_px = np.stack([uv[:, 0] * (res - 1), (1.0 - uv[:, 1]) * (res - 1)], axis=1)

    for t_i, (i0, i1, i2) in enumerate(triangles):
        if per_corner:
            p0, p1, p2 = uv_px[t_i, 0], uv_px[t_i, 1], uv_px[t_i, 2]
        else:
            p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        x0 = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(res - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(res - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
        w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) * inv_d
        w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        ry, rx = np.nonzero(inside)
        tri_img[y0 + ry, x0 + rx] = t_i
        bary_img[y0 + ry, x0 + rx, 0] = w0[ry, rx]
        bary_img[y0 + ry, x0 + rx, 1] = w1[ry, rx]
        bary_img[y0 + ry, x0 + rx, 2] = w2[ry, rx]

    cov_y, cov_x = np.nonzero(tri_img >= 0)
    t_ids = tri_img[cov_y, cov_x]
    bary = bary_img[cov_y, cov_x].astype(np.float64)
    t_verts = triangles[t_ids]
    pos_3d = np.sum(positions[t_verts] * bary[:, :, None], axis=1)
    nrm_3d = np.sum(normals[t_verts] * bary[:, :, None], axis=1)
    nrm_3d = nrm_3d / np.maximum(np.linalg.norm(nrm_3d, axis=1, keepdims=True), 1e-12)
    return cov_y, cov_x, pos_3d, nrm_3d


def _bilinear_sample_rgb(img_f32: np.ndarray, uv_px: np.ndarray) -> np.ndarray:
    """Bilinearly sample (H, W, 3) float32 image at (K, 2) pixel coords."""
    h, w, _ = img_f32.shape
    x = np.clip(uv_px[:, 0], 0.0, w - 1.001)
    y = np.clip(uv_px[:, 1], 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    return (
        (1.0 - fy) * ((1.0 - fx) * img_f32[y0, x0] + fx * img_f32[y0, x1])
        + fy * ((1.0 - fx) * img_f32[y1, x0] + fx * img_f32[y1, x1])
    )


def _dilate_uv_padding(color: np.ndarray, valid: np.ndarray, steps: int = 4) -> np.ndarray:
    """Simple 4-neighbor seam padding outside covered UV islands to prevent black mipmap bleed."""
    out = color.copy()
    mask = valid.copy()
    for _ in range(int(steps)):
        if np.all(mask):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, dy), out.shape[0] + min(0, dy))
            xs = slice(max(0, dx), out.shape[1] + min(0, dx))
            yd = slice(max(0, -dy), out.shape[0] + min(0, -dy))
            xd = slice(max(0, -dx), out.shape[1] + min(0, -dx))
            m_src = mask[ys, xs]
            acc[yd, xd] += out[ys, xs] * m_src[:, :, None]
            cnt[yd, xd] += m_src.astype(np.float32)
        fill = (~mask) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    return out


def bake_head_texture_direct(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray,
    track: HeadPoseTrack,
    views: list[TextureViewFrame],
    resolution: int = 512,
    offset_pos: np.ndarray | None = None,
    offset_rot: np.ndarray | None = None,
    min_facing_cos: float = 0.22,
    tukey_c: float = 0.26,
    padding_steps: int = 4,
    facing_power: float = 3.0,
    normalize_exposure: bool = True,
) -> DirectBakeResult:
    """Directly bake a multi-view UV texture from calibrated video frames using Tukey IRLS."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    uv_arr = np.asarray(uv, dtype=np.float64)
    res = int(resolution)

    off_p = np.zeros(3, dtype=np.float64) if offset_pos is None else np.asarray(offset_pos, dtype=np.float64)
    off_r = np.zeros(3, dtype=np.float64) if offset_rot is None else np.asarray(offset_rot, dtype=np.float64)
    r_off = Rotation.from_rotvec(off_r).as_matrix()

    nrm = _vertex_normals(pos, tris)
    cov_y, cov_x, tex_pos, tex_nrm = _rasterize_uv_surface(pos, nrm, tris, uv_arr, res)
    n_tex = len(cov_y)
    if n_tex == 0 or not views:
        return DirectBakeResult(
            color_rgb=np.zeros((res, res, 3), dtype=np.float32),
            confidence=np.zeros((res, res), dtype=np.float32),
            coverage=np.zeros((res, res), dtype=bool),
            frames_used=0,
        )

    # Align texels and mesh vertices once into HeadPoseTrack head frame
    tex_pos_aligned = tex_pos @ r_off.T + off_p[None, :]
    tex_nrm_aligned = tex_nrm @ r_off.T
    pos_aligned = pos @ r_off.T + off_p[None, :]

    n_views = len(views)
    samples_rgb = np.zeros((n_views, n_tex, 3), dtype=np.float32)
    samples_w = np.zeros((n_views, n_tex), dtype=np.float32)
    samples_w_hi = np.zeros((n_views, n_tex), dtype=np.float32)

    used = 0
    for v_i, view in enumerate(views):
        t_idx = int(view.track_index)
        img = view.rgb
        img_f = (img.astype(np.float32) / 255.0) if img.dtype == np.uint8 else np.clip(img.astype(np.float32), 0.0, 1.0)
        h_img, w_img = img_f.shape[:2]

        r_cam = Rotation.from_rotvec(track.head_rot_cam[t_idx]).as_matrix()
        t_cam = track.head_pos_cam[t_idx]
        p_cam = tex_pos_aligned @ r_cam.T + t_cam[None, :]
        n_cam = tex_nrm_aligned @ r_cam.T
        v_cam = pos_aligned @ r_cam.T + t_cam[None, :]

        z = p_cam[:, 2]
        view_dir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-9)
        facing = np.sum(n_cam * view_dir, axis=1)

        fx_v, fy_v = float(track.cam_fx[t_idx]), float(track.cam_fy[t_idx])
        cx_v, cy_v = float(track.cam_cx[t_idx]), float(track.cam_cy[t_idx])
        u = fx_v * p_cam[:, 0] / np.maximum(z, 1e-4) + cx_v
        v = fy_v * p_cam[:, 1] / np.maximum(z, 1e-4) + cy_v
        in_bounds = (z > 0.05) & (facing >= float(min_facing_cos)) & (u >= 0.5) & (u <= w_img - 1.5) & (v >= 0.5) & (v <= h_img - 1.5)
        if not np.any(in_bounds):
            continue

        # Solid triangle z-buffer visibility test (prevents back/occluded bleed & jagged gaps)
        zbuf = _rasterize_cam_zbuf(v_cam, tris, fx_v, fy_v, cx_v, cy_v, w_img, h_img)
        ix = np.clip(np.round(u[in_bounds]).astype(np.int32), 0, w_img - 1)
        iy = np.clip(np.round(v[in_bounds]).astype(np.int32), 0, h_img - 1)
        z_ib = z[in_bounds]
        vis_local = z_ib <= (zbuf[iy, ix] + 0.012)

        if view.valid_mask is not None:
            vis_local &= np.asarray(view.valid_mask, dtype=bool)[iy, ix]

        ib_idx = np.flatnonzero(in_bounds)[vis_local]
        if len(ib_idx) == 0:
            continue

        uv_sample = np.stack([u[ib_idx], v[ib_idx]], axis=1)
        sampled_c = _bilinear_sample_rgb(img_f, uv_sample)
        # Smooth ramp from 0 at min_facing_cos to 1 at facing=1 to eliminate hard view-boundary seams
        f_norm = np.clip((facing[ib_idx] - float(min_facing_cos)) / max(1.0 - float(min_facing_cos), 1e-4), 0.0, 1.0)
        w_lo = float(view.weight) * (f_norm ** float(facing_power))
        # Per-view SH-1 intrinsic de-lighting removes directional studio shadows before multi-view fusion
        if normalize_exposure:
            sampled_c = _delight_sh1(sampled_c, n_cam[ib_idx], w_lo, strength=0.60)
        samples_rgb[v_i, ib_idx] = sampled_c
        # High-frequency detail weight strongly favors the single most perpendicular view (eliminates ghosting!)
        w_hi = float(view.weight) * (f_norm ** max(float(facing_power) * 2.5, 6.0))
        samples_w[v_i, ib_idx] = w_lo.astype(np.float32)
        samples_w_hi[v_i, ib_idx] = w_hi.astype(np.float32)
        used += 1

    # Per-view Lab color-space exposure & white-balance matching against the highest-weight reference view
    if normalize_exposure and used >= 2:
        view_totals = np.sum(samples_w, axis=1)
        ref_i = int(np.argmax(view_totals))
        ref_valid = samples_w[ref_i] > 1e-3
        if np.any(ref_valid):
            ref_u8_all = np.clip(np.round(samples_rgb[ref_i] * 255.0), 0, 255).astype(np.uint8)
            for v_i in range(n_views):
                if v_i == ref_i or view_totals[v_i] <= 1e-6:
                    continue
                overlap = ref_valid & (samples_w[v_i] > 1e-3)
                if int(np.sum(overlap)) < 64:
                    continue
                src_c = samples_rgb[v_i, overlap]
                ref_c = samples_rgb[ref_i, overlap]
                mid = (np.mean(src_c, axis=1) > 0.08) & (np.mean(src_c, axis=1) < 0.92) & (np.mean(ref_c, axis=1) > 0.08)
                if int(np.sum(mid)) < 32:
                    continue
                src_u8 = np.clip(np.round(src_c[mid] * 255.0), 0, 255).astype(np.uint8).reshape(1, -1, 3)
                ref_u8 = ref_u8_all[overlap][mid].reshape(1, -1, 3)
                src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2Lab).astype(np.float32).reshape(-1, 3)
                ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2Lab).astype(np.float32).reshape(-1, 3)
                s_med, r_med = np.median(src_lab, axis=0), np.median(ref_lab, axis=0)
                s_std = np.maximum(np.std(src_lab, axis=0), 4.0)
                r_std = np.maximum(np.std(ref_lab, axis=0), 4.0)
                # Damped Lab mean+std transfer eliminates warm/cool cheek splits without amplifying noise
                scale_lab = np.clip(0.5 + 0.5 * (r_std / s_std), 0.85, 1.18)
                vis_v = samples_w[v_i] > 1e-6
                vis_u8 = np.clip(np.round(samples_rgb[v_i, vis_v] * 255.0), 0, 255).astype(np.uint8).reshape(1, -1, 3)
                vis_lab = cv2.cvtColor(vis_u8, cv2.COLOR_RGB2Lab).astype(np.float32).reshape(-1, 3)
                adj_lab = (vis_lab - s_med[None, :]) * scale_lab[None, :] + r_med[None, :]
                adj_lab = np.clip(adj_lab, 0.0, 255.0).astype(np.uint8).reshape(1, -1, 3)
                adj_rgb = cv2.cvtColor(adj_lab, cv2.COLOR_Lab2RGB).reshape(-1, 3).astype(np.float32) / 255.0
                samples_rgb[v_i, vis_v] = np.clip(adj_rgb, 0.0, 1.0)

    # Seamless 2-band frequency-separated multi-view fusion in UV space:
    #   - Low-frequency skin tone is blended smoothly across all views with Gaussian-feathered UV weights
    #     (zero hard seams!).
    #   - High-frequency detail (eyes, brows, lips, pores) is weighted sharply toward the single most
    #     perpendicular view (zero double-vision ghosting!).
    w_sum_raw = np.sum(samples_w, axis=0)
    seen = w_sum_raw > 1e-6
    color_img = np.zeros((res, res, 3), dtype=np.float32)
    conf_img = np.zeros((res, res), dtype=np.float32)
    cov_img = np.zeros((res, res), dtype=bool)

    if np.any(seen):
        # Soft robust outlier downweight (never hard-zero -> never creates patchwork seams!)
        s_rgb = samples_rgb[:, seen, :]
        s_w = samples_w[:, seen]
        base = (np.sum(s_rgb * s_w[:, :, None], axis=0) / np.maximum(w_sum_raw[seen, None], 1e-6)).astype(np.float32)
        c_val = max(float(tukey_c), 0.15)
        diff = np.linalg.norm(s_rgb - base[None, :, :], axis=2)
        rob = (0.18 + 0.82 * np.exp(-0.5 * (diff / c_val) ** 2)).astype(np.float32)
        samples_w[:, seen] *= rob
        samples_w_hi[:, seen] *= rob

        sigma_uv = max(2.0, float(res) / 60.0)
        acc_lo = np.zeros((res, res, 3), dtype=np.float32)
        acc_w_lo = np.zeros((res, res), dtype=np.float32)
        acc_hi = np.zeros((res, res, 3), dtype=np.float32)
        acc_w_hi = np.zeros((res, res), dtype=np.float32)

        # Reference frontal view grayscale high-pass for sub-pixel UV alignment across oblique views
        view_totals_f = np.sum(samples_w, axis=1)
        ref_idx = int(np.argmax(view_totals_f))
        ref_uv_hp = None
        ref_uv_mask = None
        if res >= 128 and n_views >= 2 and float(view_totals_f[ref_idx]) > 1e-4:
            r_img = np.zeros((res, res, 3), dtype=np.float32)
            r_m = np.zeros((res, res), dtype=np.float32)
            r_nz = samples_w[ref_idx] > 1e-5
            if np.any(r_nz):
                r_img[cov_y[r_nz], cov_x[r_nz]] = samples_rgb[ref_idx, r_nz]
                r_m[cov_y[r_nz], cov_x[r_nz]] = 1.0
                r_gray = 0.299 * r_img[:, :, 0] + 0.587 * r_img[:, :, 1] + 0.114 * r_img[:, :, 2]
                ref_uv_hp = (r_gray - cv2.GaussianBlur(r_gray, (0, 0), sigma_uv * 0.8)) * r_m
                ref_uv_mask = r_m > 0.5

        max_shift_px = max(3.0, float(res) * 0.018)
        for v_i in range(n_views):
            wv = samples_w[v_i]
            nz = wv > 1e-6
            if not np.any(nz):
                continue
            v_img = np.zeros((res, res, 3), dtype=np.float32)
            v_w = np.zeros((res, res), dtype=np.float32)
            v_whi = np.zeros((res, res), dtype=np.float32)
            v_img[cov_y[nz], cov_x[nz]] = samples_rgb[v_i, nz]
            v_w[cov_y[nz], cov_x[nz]] = wv[nz]
            v_whi[cov_y[nz], cov_x[nz]] = samples_w_hi[v_i, nz]

            # Sub-pixel UV phase-correlation alignment against reference view (sharpens brows, eyes, lips)
            if v_i != ref_idx and ref_uv_hp is not None and ref_uv_mask is not None:
                ov_m = ref_uv_mask & (v_w > 1e-5)
                if int(ov_m.sum()) > max(256, int(0.03 * res * res)):
                    v_gray = 0.299 * v_img[:, :, 0] + 0.587 * v_img[:, :, 1] + 0.114 * v_img[:, :, 2]
                    v_hp = (v_gray - cv2.GaussianBlur(v_gray, (0, 0), sigma_uv * 0.8)) * ov_m.astype(np.float32)
                    r_hp_ov = ref_uv_hp * ov_m.astype(np.float32)
                    try:
                        (dx, dy), resp = cv2.phaseCorrelate(v_hp.astype(np.float32), r_hp_ov.astype(np.float32))
                        if resp > 0.06 and abs(dx) <= max_shift_px and abs(dy) <= max_shift_px and (abs(dx) + abs(dy)) > 0.25:
                            M_sh = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
                            v_img = cv2.warpAffine(v_img, M_sh, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                            v_w = cv2.warpAffine(v_w, M_sh, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                            v_whi = cv2.warpAffine(v_whi, M_sh, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    except Exception:
                        pass

            # Normalized Gaussian low-pass of this view inside its valid region
            v_mask = (v_w > 1e-6).astype(np.float32)
            num_lp = cv2.GaussianBlur(v_img * v_mask[:, :, None], (0, 0), sigma_uv)
            den_lp = cv2.GaussianBlur(v_mask, (0, 0), sigma_uv)
            v_low = num_lp / np.maximum(den_lp[:, :, None], 1e-4)
            v_high = (v_img - v_low) * v_mask[:, :, None]

            # Smoothly feather the UV visibility weight so view borders never show a hard edge
            v_w_soft = cv2.GaussianBlur(v_w, (0, 0), sigma_uv * 0.75) * v_mask
            v_whi_soft = cv2.GaussianBlur(v_whi, (0, 0), max(1.5, sigma_uv * 0.35)) * v_mask

            acc_lo += v_low * v_w_soft[:, :, None]
            acc_w_lo += v_w_soft
            acc_hi += v_high * v_whi_soft[:, :, None]
            acc_w_hi += v_whi_soft

        cov_img[cov_y[seen], cov_x[seen]] = True
        lo_fused = acc_lo / np.maximum(acc_w_lo[:, :, None], 1e-6)
        hi_fused = acc_hi / np.maximum(acc_w_hi[:, :, None], 1e-6)
        fused_img = np.clip(lo_fused + hi_fused, 0.0, 1.0)
        color_img[cov_img] = fused_img[cov_img]
        conf_img[cov_y[seen], cov_x[seen]] = np.clip(
            w_sum_raw[seen] / max(float(np.percentile(w_sum_raw[seen], 90.0)), 1e-4), 0.0, 1.0
        )

    if padding_steps > 0 and np.any(cov_img):
        # Seamless multi-scale pull-push fill for unbaked mouth/neck/crown regions
        color_img = _pull_push_fill_rgb(color_img, cov_img)

    return DirectBakeResult(
        color_rgb=color_img,
        confidence=conf_img,
        coverage=cov_img,
        frames_used=used,
    )
