"""Direct multi-view UV texture baking from calibrated video frames (no legacy bank transfer).

Uses `HeadPoseTrack` (OpenCV pinhole camera + 6-DOF head pose), z-buffer visibility,
view-angle cosine^3 weighting, and robust Tukey biweight IRLS across views to produce
clean UV albedo maps while preserving authentic subject eyebrows and suppressing occlusions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.head_bank import HeadPoseTrack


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

    # Align texels once into HeadPoseTrack head frame
    tex_pos_aligned = tex_pos @ r_off.T + off_p[None, :]
    tex_nrm_aligned = tex_nrm @ r_off.T

    n_views = len(views)
    samples_rgb = np.zeros((n_views, n_tex, 3), dtype=np.float32)
    samples_w = np.zeros((n_views, n_tex), dtype=np.float32)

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

        z = p_cam[:, 2]
        view_dir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-9)
        facing = np.sum(n_cam * view_dir, axis=1)

        u = track.cam_fx[t_idx] * p_cam[:, 0] / np.maximum(z, 1e-4) + track.cam_cx[t_idx]
        v = track.cam_fy[t_idx] * p_cam[:, 1] / np.maximum(z, 1e-4) + track.cam_cy[t_idx]
        in_bounds = (z > 0.05) & (facing >= float(min_facing_cos)) & (u >= 0.5) & (u <= w_img - 1.5) & (v >= 0.5) & (v <= h_img - 1.5)
        if not np.any(in_bounds):
            continue

        # Coarse z-buffer visibility test (pixel-bucket minimum depth with 6 mm tolerance)
        ix = np.clip(np.round(u[in_bounds]).astype(np.int32), 0, w_img - 1)
        iy = np.clip(np.round(v[in_bounds]).astype(np.int32), 0, h_img - 1)
        z_ib = z[in_bounds]
        zbuf = np.full((h_img, w_img), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (iy, ix), z_ib)
        vis_local = z_ib <= (zbuf[iy, ix] + 0.006)

        if view.valid_mask is not None:
            vis_local &= np.asarray(view.valid_mask, dtype=bool)[iy, ix]

        ib_idx = np.flatnonzero(in_bounds)[vis_local]
        if len(ib_idx) == 0:
            continue

        uv_sample = np.stack([u[ib_idx], v[ib_idx]], axis=1)
        samples_rgb[v_i, ib_idx] = _bilinear_sample_rgb(img_f, uv_sample)
        # Smooth ramp from 0 at min_facing_cos to 1 at facing=1 to eliminate hard view-boundary seams
        f_norm = np.clip((facing[ib_idx] - float(min_facing_cos)) / max(1.0 - float(min_facing_cos), 1e-4), 0.0, 1.0)
        samples_w[v_i, ib_idx] = (float(view.weight) * (f_norm ** float(facing_power))).astype(np.float32)
        used += 1

    # Per-view exposure / color gain matching against the highest-weight reference view
    if normalize_exposure and used >= 2:
        view_totals = np.sum(samples_w, axis=1)
        ref_i = int(np.argmax(view_totals))
        ref_valid = samples_w[ref_i] > 1e-4
        if np.any(ref_valid):
            for v_i in range(n_views):
                if v_i == ref_i or view_totals[v_i] <= 1e-6:
                    continue
                overlap = ref_valid & (samples_w[v_i] > 1e-4)
                if int(np.sum(overlap)) < 64:
                    continue
                src_c = samples_rgb[v_i, overlap]
                ref_c = samples_rgb[ref_i, overlap]
                # Only match well-lit skin/hair texels (avoid dark/saturated extremes)
                mid = (np.mean(src_c, axis=1) > 0.08) & (np.mean(ref_c, axis=1) > 0.08)
                if int(np.sum(mid)) < 32:
                    continue
                gain = np.median(ref_c[mid], axis=0) / np.maximum(np.median(src_c[mid], axis=0), 1e-3)
                gain = np.clip(gain, 0.78, 1.28).astype(np.float32)
                vis_v = samples_w[v_i] > 1e-6
                samples_rgb[v_i, vis_v] = np.clip(samples_rgb[v_i, vis_v] * gain[None, :], 0.0, 1.0)

    # Robust smooth multi-view fusion: unweighted median flags extreme occlusions/outliers (> tukey_c),
    # then smooth weighted average blends all consistent views with zero hard Voronoi seams.
    w_sum = np.sum(samples_w, axis=0)
    seen = w_sum > 1e-6
    fused = np.zeros((n_tex, 3), dtype=np.float32)
    if np.any(seen):
        s_rgb = samples_rgb[:, seen, :]  # (V, K, 3)
        s_w = samples_w[:, seen]         # (V, K)
        # Smooth weighted mean baseline
        cur = (np.sum(s_rgb * s_w[:, :, None], axis=0) / np.maximum(w_sum[seen, None], 1e-6)).astype(np.float32)
        # Robust outlier reference (unweighted median across visible views) for Tukey rejection
        vis_m = s_w > 1e-6
        n_vis = np.sum(vis_m, axis=0)
        ref = cur.copy()
        multi = n_vis >= 3
        if np.any(multi):
            masked_rgb = np.where(vis_m[:, multi, None], s_rgb[:, multi, :], np.nan)
            ref[multi] = np.nanmedian(masked_rgb, axis=0).astype(np.float32)
        c_val = max(float(tukey_c), 1e-3)
        for _ in range(2):
            diff = np.linalg.norm(s_rgb - ref[None, :, :], axis=2)
            u_r = np.clip(diff / c_val, 0.0, 1.0)
            w_tukey = ((1.0 - u_r * u_r) ** 2) * s_w
            ws = np.sum(w_tukey, axis=0)
            ok = ws > 1e-6
            if np.any(ok):
                cur[ok] = np.sum(s_rgb[:, ok, :] * w_tukey[:, ok, None], axis=0) / ws[ok, None]
                ref[ok] = cur[ok]
        fused[seen] = np.clip(cur, 0.0, 1.0)

    color_img = np.zeros((res, res, 3), dtype=np.float32)
    conf_img = np.zeros((res, res), dtype=np.float32)
    cov_img = np.zeros((res, res), dtype=bool)
    color_img[cov_y[seen], cov_x[seen]] = fused[seen]
    conf_img[cov_y[seen], cov_x[seen]] = np.clip(w_sum[seen] / max(float(np.percentile(w_sum[seen], 90.0)) if np.any(seen) else 1.0, 1e-4), 0.0, 1.0)
    cov_img[cov_y[seen], cov_x[seen]] = True

    if padding_steps > 0 and np.any(cov_img):
        color_img = _dilate_uv_padding(color_img, cov_img, steps=padding_steps)

    return DirectBakeResult(
        color_rgb=color_img,
        confidence=conf_img,
        coverage=cov_img,
        frames_used=used,
    )
