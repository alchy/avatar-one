"""Photorealistic pixel-level barycentric 3D head renderer with SSS skin shading, per-pixel 3D eyes, and SSAA.

@component avatar-one-sdk-head
@purpose   Render photorealistic UV-textured, SSS-lit 3D head views with detailed fibrous irises, eyelid AO, and catchlights.
@depends   numpy, cv2
"""

from __future__ import annotations

import pathlib

import cv2
import numpy as np


def _compute_vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted smooth outward unit vertex normals (N, 3)."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    tri_c = (v0 + v1 + v2) / 3.0 - center[None, :]
    flip = np.sum(fn * tri_c, axis=1) < 0.0
    fn[flip] = -fn[flip]

    vn = np.zeros_like(pos)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    nlen = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(nlen, 1e-9)


def _aces_tonemap(x: np.ndarray) -> np.ndarray:
    """ACES filmic tone mapping for lifelike skin highlight roll-off and rich shadows."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _inpaint_uv_atlas(texture_rgb: np.ndarray) -> np.ndarray:
    """Fill unbaked black holes in a UV atlas smoothly via multi-scale pull-push pyramid."""
    from avatar_one.sdk.fit.texture.direct_bake import _pull_push_fill_rgb

    tex = np.asarray(texture_rgb, dtype=np.float32)
    if tex.max() > 1.5:
        tex = tex / 255.0
    tex = np.clip(tex, 0.0, 1.0)
    valid = tex.sum(axis=2) > 0.05
    if valid.all() or not valid.any():
        return tex
    return _pull_push_fill_rgb(tex, valid)


def _estimate_eye_centers(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Dynamically estimate left/right eyeball centers and radius from normalized head geometry."""
    p = positions
    rx = float(p[:, 0].max() - p[:, 0].min())
    ry = float(p[:, 1].max() - p[:, 1].min())
    nose_idx = int(np.argmax(p[:, 2] - 1.5 * np.abs(p[:, 0])))
    nose = p[nose_idx]
    eye_dx = 0.140 * rx
    eye_y = float(nose[1]) + 0.105 * ry
    r_eye = 0.056 * rx
    centers = []
    for sign in (1.0, -1.0):
        tx = sign * eye_dx
        d2 = (p[:, 0] - tx) ** 2 + (p[:, 1] - eye_y) ** 2
        near = p[d2 < (0.045 * rx) ** 2]
        socket_z = float(np.percentile(near[:, 2], 45)) if len(near) > 0 else float(nose[2]) - 0.12 * rx
        centers.append(np.array([tx, eye_y, socket_z - 0.84 * r_eye], dtype=np.float64))
    return centers[0], centers[1], r_eye


def _build_eye_sphere(
    center: np.ndarray,
    radius: float,
    gaze_yaw_rad: float = 0.0,
    gaze_pitch_rad: float = 0.0,
    n_lat: int = 14,
    n_lon: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth 3D eyeball mesh returning (world_verts, triangles, local_unit_dirs)."""
    thetas = np.linspace(0.06, np.pi - 0.06, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")
    lx = np.sin(tt) * np.cos(pp)
    ly = np.sin(tt) * np.sin(pp)
    lz = np.cos(tt)
    local_dir = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)

    cy, sy = float(np.cos(gaze_yaw_rad)), float(np.sin(gaze_yaw_rad))
    cp, sp = float(np.cos(gaze_pitch_rad)), float(np.sin(gaze_pitch_rad))
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    world_dir = local_dir @ (ry_m @ rx_m).T
    verts = center[None, :] + radius * world_dir

    tris = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            tris.append([a, c, b])
            tris.append([b, c, d])
    return verts, np.asarray(tris, dtype=np.int32), local_dir


def _shade_eyeball_pixels(
    ldir: np.ndarray,
    wnrm: np.ndarray,
    key_dir: np.ndarray,
    fill_dir: np.ndarray,
) -> np.ndarray:
    """Per-pixel photorealistic eyeball shading: sclera vascularity, eyelid AO, fibrous iris, wet cornea."""
    ld = ldir / np.maximum(np.linalg.norm(ldir, axis=1, keepdims=True), 1e-8)
    wn = wnrm / np.maximum(np.linalg.norm(wnrm, axis=1, keepdims=True), 1e-8)

    ang = np.arccos(np.clip(ld[:, 2], -1.0, 1.0))  # 0 at pupil center
    phi = np.arctan2(ld[:, 1], ld[:, 0])

    # Sclera: warm off-white with subtle pinkish vascular warmth toward outer corners
    corner_warm = np.clip((ang - 0.45) / 0.65, 0.0, 1.0)[:, None]
    sclera = np.array([0.86, 0.83, 0.80], dtype=np.float32)[None, :] * (1.0 - 0.16 * corner_warm) + (
        np.array([0.80, 0.64, 0.60], dtype=np.float32)[None, :] * (0.16 * corner_warm)
    )

    # Iris: radial fibrous stroma + collarette + dark limbal ring
    r_iris = 0.43
    r_pupil = 0.155
    t_iris = np.clip((ang - r_pupil) / max(r_iris - r_pupil, 1e-4), 0.0, 1.0)
    fibers = (
        0.5
        + 0.25 * np.sin(26.0 * phi + 2.5 * t_iris)
        + 0.15 * np.sin(53.0 * phi - 4.0 * t_iris)
        + 0.10 * np.cos(89.0 * phi)
    )
    # Hazel-brown stroma transitioning to warmer amber near collarette
    inner_c = np.array([0.46, 0.31, 0.17], dtype=np.float32)[None, :]
    outer_c = np.array([0.24, 0.17, 0.12], dtype=np.float32)[None, :]
    iris_col = inner_c * (1.0 - t_iris[:, None]) + outer_c * t_iris[:, None]
    iris_col *= (0.82 + 0.36 * fibers[:, None]).astype(np.float32)

    # Soft dark limbal ring at iris boundary
    limbal_w = np.exp(-((ang - (r_iris - 0.035)) / 0.038) ** 2)[:, None].astype(np.float32)
    iris_col = iris_col * (1.0 - 0.68 * limbal_w) + np.array([0.07, 0.06, 0.06], dtype=np.float32)[None, :] * (0.68 * limbal_w)

    # Concave iris refraction bounce (lower iris catches brighter studio light)
    iris_bounce = np.clip(0.78 - 0.42 * ld[:, 1], 0.45, 1.25)[:, None].astype(np.float32)
    iris_col = iris_col * iris_bounce

    # Smooth anti-aliased blending between sclera -> iris -> pupil
    iris_alpha = np.clip((r_iris + 0.025 - ang) / 0.05, 0.0, 1.0)[:, None].astype(np.float32)
    pupil_alpha = np.clip((r_pupil + 0.015 - ang) / 0.03, 0.0, 1.0)[:, None].astype(np.float32)
    albedo = sclera * (1.0 - iris_alpha) + iris_col * iris_alpha
    albedo = albedo * (1.0 - pupil_alpha) + np.array([0.015, 0.015, 0.020], dtype=np.float32)[None, :] * pupil_alpha

    # Upper-eyelid cast shadow & socket AO (eliminates uncanny flat white eye look)
    lid_ao = np.clip(1.0 - 0.62 * np.clip((ld[:, 1] - 0.12) / 0.48, 0.0, 1.0), 0.36, 1.0)
    edge_ao = np.clip(0.62 + 0.38 * np.clip(wn[:, 2], 0.0, 1.0), 0.55, 1.0)
    ao = (lid_ao * edge_ao)[:, None].astype(np.float32)

    # Soft diffuse + dual glossy corneal catchlights
    ndotk = np.clip(wn @ key_dir, 0.0, 1.0)[:, None].astype(np.float32)
    ndotf = np.clip(wn @ fill_dir, 0.0, 1.0)[:, None].astype(np.float32)
    view_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hk = key_dir + view_v
    hk /= np.linalg.norm(hk)
    hf = fill_dir + view_v
    hf /= np.linalg.norm(hf)

    catch_main = np.power(np.clip(wn @ hk, 0.0, 1.0), 180.0)[:, None].astype(np.float32) * 1.45
    catch_fill = np.power(np.clip(wn @ hf, 0.0, 1.0), 90.0)[:, None].astype(np.float32) * 0.38
    fres = np.power(np.clip(1.0 - wn[:, 2], 0.0, 1.0), 4.0)[:, None].astype(np.float32) * 0.12

    albedo_lin = np.power(np.clip(albedo, 0.0, 1.0), 2.2)
    lit_lin = albedo_lin * ao * (0.34 + 0.62 * ndotk + 0.22 * ndotf) + (catch_main + catch_fill + fres)
    mapped = _aces_tonemap(lit_lin * 1.15)
    return np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)


def _rasterize_view_pixel_level(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray | None,
    atlas_rgb: np.ndarray | None,
    yaw_deg: float,
    pitch_deg: float,
    size: int,
    gaze_yaw_rad: float = 0.0,
    gaze_pitch_rad: float = 0.0,
    draw_eyes: bool = True,
    ssaa: float = 1.5,
) -> np.ndarray:
    """Pixel-level barycentric z-buffered rasterizer with per-pixel SSS skin shading, 3D eyes, and SSAA."""
    r_sz = max(64, int(round(size * max(1.0, float(ssaa)))))
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    vn = _compute_vertex_normals(pos, tris)

    # Rotate head by view yaw & pitch
    ay, ap = np.radians(yaw_deg), np.radians(pitch_deg)
    cy, sy = float(np.cos(ay)), float(np.sin(ay))
    cp, sp = float(np.cos(ap)), float(np.sin(ap))
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rot = rot_x @ rot_y

    pr = pos @ rot.T
    nr = vn @ rot.T

    # 3-point photographic portrait lighting (sculptural Rembrandt-style key + cool fill + rim)
    k_dir = np.array([0.52, 0.38, 0.76], dtype=np.float64)
    k_dir /= np.linalg.norm(k_dir)
    f_dir = np.array([-0.68, 0.14, 0.72], dtype=np.float64)
    f_dir /= np.linalg.norm(f_dir)
    v_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hk_dir = k_dir + v_dir
    hk_dir /= np.linalg.norm(hk_dir)
    hf_dir = f_dir + v_dir
    hf_dir /= np.linalg.norm(hf_dir)

    key_tint = np.array([1.04, 0.98, 0.93], dtype=np.float32)
    fill_tint = np.array([0.88, 0.96, 1.08], dtype=np.float32)
    sss_tint = np.array([1.00, 0.52, 0.36], dtype=np.float32)
    sky_amb = np.array([0.17, 0.19, 0.22], dtype=np.float32)
    gnd_amb = np.array([0.11, 0.09, 0.08], dtype=np.float32)

    # Smooth neck-base fade to eliminate jagged triangle bottom border
    y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
    y_span = max(y_max - y_min, 1e-4)
    v_neck_alpha = np.clip((pos[:, 1] - (y_min + 0.07 * y_span)) / (0.12 * y_span), 0.0, 1.0).astype(np.float32)

    # Project to 2D image coordinates with mild portrait lens perspective
    scale = r_sz * 0.44
    cx, cy_px = r_sz * 0.5, r_sz * 0.52
    persp = 3.8 / np.maximum(1.4, 3.8 - pr[:, 2])
    sx = cx + pr[:, 0] * scale * persp
    sy = cy_px - pr[:, 1] * scale * persp
    sz = pr[:, 2]

    # Soft studio vignette background
    yy_g, xx_g = np.mgrid[0:r_sz, 0:r_sz].astype(np.float32) / float(r_sz)
    rad_bg = np.clip(np.hypot((xx_g - 0.5) * 1.25, (yy_g - 0.46) * 1.15), 0.0, 1.0)[:, :, None]
    bg_center = np.array([38.0, 42.0, 52.0], dtype=np.float32)[None, None, :]
    bg_edge = np.array([16.0, 19.0, 26.0], dtype=np.float32)[None, None, :]
    bg_img = bg_center * (1.0 - rad_bg) + bg_edge * rad_bg
    img = bg_img.copy()
    zbuf = np.full((r_sz, r_sz), -1e9, dtype=np.float32)

    # Prepare UV lookup
    has_uv = uv is not None and atlas_rgb is not None
    th = tw = 0
    if has_uv:
        th, tw = atlas_rgb.shape[:2]
        uv_arr = np.asarray(uv, dtype=np.float64)
        per_corner = (uv_arr.ndim == 3 and uv_arr.shape == (len(tris), 3, 2))
    else:
        uv_arr = None
        per_corner = False

    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    x0, y0 = sx[t0], sy[t0]
    x1, y1 = sx[t1], sy[t1]
    x2, y2 = sx[t2], sy[t2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    fn_z = nr[t0, 2] + nr[t1, 2] + nr[t2, 2]
    vis_idx = np.flatnonzero((np.abs(area) > 0.12) & (fn_z > -0.45))

    # Rasterize visible head triangles with per-pixel interpolated normals + SSS skin shader
    for ti in vis_idx:
        i0, i1, i2 = int(t0[ti]), int(t1[ti]), int(t2[ti])
        ax, ay_p = float(x0[ti]), float(y0[ti])
        bx, by_p = float(x1[ti]), float(y1[ti])
        cx_p, cy_p = float(x2[ti]), float(y2[ti])

        min_x = max(0, int(np.floor(min(ax, bx, cx_p))))
        max_x = min(r_sz - 1, int(np.ceil(max(ax, bx, cx_p))))
        min_y = max(0, int(np.floor(min(ay_p, by_p, cy_p))))
        max_y = min(r_sz - 1, int(np.ceil(max(ay_p, by_p, cy_p))))
        if max_x < min_x or max_y < min_y:
            continue

        inv_a = 1.0 / float(area[ti])
        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((bx - xs) * (cy_p - ys) - (cx_p - xs) * (by_p - ys)) * inv_a
        w1 = ((cx_p - xs) * (ay_p - ys) - (ax - xs) * (cy_p - ys)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue

        zp = (w0 * sz[i0] + w1 * sz[i1] + w2 * sz[i2]).astype(np.float32)
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        hit = inside & (zp > sub_z)
        if not hit.any():
            continue

        sub_z[hit] = zp[hit]
        w0h, w1h, w2h = w0[hit], w1[hit], w2[hit]

        # Per-pixel unit normal
        npix = w0h[:, None] * nr[i0] + w1h[:, None] * nr[i1] + w2h[:, None] * nr[i2]
        npix /= np.maximum(np.linalg.norm(npix, axis=1, keepdims=True), 1e-8)

        if has_uv:
            if per_corner:
                u0, v0_u = uv_arr[ti, 0, 0], uv_arr[ti, 0, 1]
                u1, v1_u = uv_arr[ti, 1, 0], uv_arr[ti, 1, 1]
                u2, v2_u = uv_arr[ti, 2, 0], uv_arr[ti, 2, 1]
            else:
                u0, v0_u = uv_arr[i0, 0], uv_arr[i0, 1]
                u1, v1_u = uv_arr[i1, 0], uv_arr[i1, 1]
                u2, v2_u = uv_arr[i2, 0], uv_arr[i2, 1]
            up = np.clip((w0h * u0 + w1h * u1 + w2h * u2) * (tw - 1), 0.0, tw - 1.001)
            vp = np.clip((1.0 - (w0h * v0_u + w1h * v1_u + w2h * v2_u)) * (th - 1), 0.0, th - 1.001)
            u_i = up.astype(np.int32)
            v_i = vp.astype(np.int32)
            du = (up - u_i)[:, None].astype(np.float32)
            dv = (vp - v_i)[:, None].astype(np.float32)
            c00 = atlas_rgb[v_i, u_i]
            c10 = atlas_rgb[v_i, u_i + 1]
            c01 = atlas_rgb[v_i + 1, u_i]
            c11 = atlas_rgb[v_i + 1, u_i + 1]
            albedo_srgb = (c00 * (1.0 - du) + c10 * du) * (1.0 - dv) + (c01 * (1.0 - du) + c11 * du) * dv
        else:
            albedo_srgb = np.full((len(w0h), 3), [0.80, 0.67, 0.58], dtype=np.float32)

        albedo_lin = np.power(np.clip(albedo_srgb, 0.0, 1.0), 2.2)

        # Pre-integrated SSS wrap-diffuse + hemisphere IBL + dual-lobe skin specular + Fresnel rim
        ndotk = npix @ k_dir
        diff_k = np.clip(ndotk, 0.0, 1.0)[:, None].astype(np.float32)
        wrap_k = np.clip((ndotk + 0.38) / 1.38, 0.0, 1.0)[:, None].astype(np.float32)
        sss_band = np.clip(wrap_k - diff_k, 0.0, 1.0)
        diff_f = np.clip((npix @ f_dir + 0.22) / 1.22, 0.0, 1.0)[:, None].astype(np.float32)

        hemi = (0.5 * (npix[:, 1] + 1.0))[:, None].astype(np.float32)
        amb = hemi * sky_amb[None, :] + (1.0 - hemi) * gnd_amb[None, :]

        ndotv = np.clip(npix[:, 2], 0.0, 1.0)
        fres = np.power(1.0 - ndotv, 3.2)[:, None].astype(np.float32)
        # Broad oily skin sheen + tight pore micro-specular
        ndothk = np.clip(npix @ hk_dir, 0.0, 1.0)
        spec_broad = np.power(ndothk, 16.0)[:, None].astype(np.float32) * 0.040
        spec_tight = np.power(ndothk, 64.0)[:, None].astype(np.float32) * 0.055
        spec_fill = np.power(np.clip(npix @ hf_dir, 0.0, 1.0), 20.0)[:, None].astype(np.float32) * 0.018
        rim = fres * 0.14

        lit_lin = (
            albedo_lin * (amb + 0.78 * diff_k * key_tint[None, :] + 0.34 * sss_band * sss_tint[None, :] + 0.22 * diff_f * fill_tint[None, :])
            + ((spec_broad + spec_tight) * key_tint[None, :] + spec_fill * fill_tint[None, :] + rim) * (0.35 + 0.65 * fres)
        )
        mapped = _aces_tonemap(lit_lin * 0.94)
        rgb_pix = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2) * 255.0

        # Smooth neck-base fade into studio background
        na = (w0h * v_neck_alpha[i0] + w1h * v_neck_alpha[i1] + w2h * v_neck_alpha[i2])[:, None].astype(np.float32)
        sub_bg = bg_img[min_y : max_y + 1, min_x : max_x + 1]
        sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
        sub_img[hit] = rgb_pix * na + sub_bg[hit] * (1.0 - na)

    # Render photorealistic per-pixel 3D eyeballs (depth-tested against eyelids via zbuf)
    if draw_eyes:
        el_c, er_c, r_eye = _estimate_eye_centers(pos)
        cy_g, sy_g = float(np.cos(gaze_yaw_rad)), float(np.sin(gaze_yaw_rad))
        cp_g, sp_g = float(np.cos(gaze_pitch_rad)), float(np.sin(gaze_pitch_rad))
        rot_gaze = (
            np.array([[cy_g, 0.0, sy_g], [0.0, 1.0, 0.0], [-sy_g, 0.0, cy_g]], dtype=np.float64)
            @ np.array([[1.0, 0.0, 0.0], [0.0, cp_g, -sp_g], [0.0, sp_g, cp_g]], dtype=np.float64)
        )
        rot_eye_to_view = rot @ rot_gaze

        for ec in (el_c, er_c):
            ev, et, ldirs = _build_eye_sphere(ec, r_eye, gaze_yaw_rad=gaze_yaw_rad, gaze_pitch_rad=gaze_pitch_rad)
            evr = ev @ rot.T
            enr = ldirs @ rot_eye_to_view.T
            ep = 3.8 / np.maximum(1.4, 3.8 - evr[:, 2])
            esx = cx + evr[:, 0] * scale * ep
            esy = cy_px - evr[:, 1] * scale * ep
            esz = evr[:, 2]
            for a_i, b_i, c_i in et:
                if (enr[a_i, 2] + enr[b_i, 2] + enr[c_i, 2]) < -0.1:
                    continue
                ax, ay_p = float(esx[a_i]), float(esy[a_i])
                bx, by_p = float(esx[b_i]), float(esy[b_i])
                cx_p, cy_p = float(esx[c_i]), float(esy[c_i])
                ea = (bx - ax) * (cy_p - ay_p) - (cx_p - ax) * (by_p - ay_p)
                if abs(ea) < 0.1:
                    continue
                min_x = max(0, int(np.floor(min(ax, bx, cx_p))))
                max_x = min(r_sz - 1, int(np.ceil(max(ax, bx, cx_p))))
                min_y = max(0, int(np.floor(min(ay_p, by_p, cy_p))))
                max_y = min(r_sz - 1, int(np.ceil(max(ay_p, by_p, cy_p))))
                if max_x < min_x or max_y < min_y:
                    continue
                xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5
                inv_e = 1.0 / ea
                w0 = ((bx - xs) * (cy_p - ys) - (cx_p - xs) * (by_p - ys)) * inv_e
                w1 = ((cx_p - xs) * (ay_p - ys) - (ax - xs) * (cy_p - ys)) * inv_e
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not inside.any():
                    continue
                zp = (w0 * esz[a_i] + w1 * esz[b_i] + w2 * esz[c_i]).astype(np.float32)
                sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
                hit = inside & (zp > sub_z)
                if not hit.any():
                    continue
                sub_z[hit] = zp[hit]
                w0h, w1h, w2h = w0[hit][:, None], w1[hit][:, None], w2[hit][:, None]
                ld_p = w0h * ldirs[a_i] + w1h * ldirs[b_i] + w2h * ldirs[c_i]
                wn_p = w0h * enr[a_i] + w1h * enr[b_i] + w2h * enr[c_i]
                c_eye = _shade_eyeball_pixels(ld_p, wn_p, k_dir, f_dir)
                sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
                sub_img[hit] = np.clip(c_eye * 255.0, 0.0, 255.0)

    rgb_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if r_sz != size:
        bgr_u8 = cv2.resize(bgr_u8, (size, size), interpolation=cv2.INTER_AREA)
    return bgr_u8


def render_head_preview_sheet(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray | None,
    texture_rgb: np.ndarray | None,
    out_path: str | pathlib.Path,
    size: int = 512,
    gaze_yaw_rad: float = 0.0,
    gaze_pitch_rad: float = 0.0,
    title_prefix: str = "3D Head",
) -> pathlib.Path:
    """Render a 2-view (front 0 deg + 3/4 32 deg) photorealistic SSS & SSAA 3D head PNG."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    p0 = pos - center[None, :]
    rad = max(float(np.linalg.norm(p0, axis=1).max()), 1e-4)
    p0 = p0 / rad

    atlas = _inpaint_uv_atlas(texture_rgb) if texture_rgb is not None else None

    panels: list[np.ndarray] = []
    for yaw_deg, label in ((0.0, f"{title_prefix} (Front)"), (32.0, f"{title_prefix} (3/4 Profile)")):
        canvas = _rasterize_view_pixel_level(
            p0, tris, uv, atlas,
            yaw_deg=yaw_deg, pitch_deg=-3.0, size=size,
            gaze_yaw_rad=gaze_yaw_rad, gaze_pitch_rad=gaze_pitch_rad,
            draw_eyes=True,
            ssaa=1.5 if size >= 256 else 1.0,
        )
        cv2.putText(canvas, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 232, 245), 1, cv2.LINE_AA)
        panels.append(canvas)

    sheet = np.hstack(panels)
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p
