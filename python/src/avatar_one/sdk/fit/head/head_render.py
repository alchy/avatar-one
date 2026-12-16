"""Photorealistic pixel-level barycentric 3D head renderer with smooth shading and 3D eyes.

@component avatar-one-sdk-head
@purpose   Render smooth UV-textured, 3-point lit 3D head views with gaze-driven irises and catchlights.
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


def _inpaint_uv_atlas(texture_rgb: np.ndarray) -> np.ndarray:
    """Fill unbaked black holes in a UV atlas smoothly from neighboring skin/hair texels."""
    tex = np.asarray(texture_rgb, dtype=np.float32)
    if tex.max() > 1.5:
        tex = tex / 255.0
    tex = np.clip(tex, 0.0, 1.0)
    u8 = np.clip(np.round(tex * 255.0), 0, 255).astype(np.uint8)
    valid = (u8.sum(axis=2) > 12)
    if valid.all() or not valid.any():
        return tex

    # Multi-scale pull-push fill so large crown/neck gaps get natural hair/skin tone instead of flat gray
    hole_mask = (~valid).astype(np.uint8) * 255
    filled = cv2.inpaint(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), hole_mask, 7, cv2.INPAINT_TELEA)
    filled_rgb = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return filled_rgb


def _estimate_eye_centers(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Dynamically estimate left/right eyeball centers and radius from normalized head geometry."""
    p = positions  # normalized to unit radius around center
    rx = float(p[:, 0].max() - p[:, 0].min())
    ry = float(p[:, 1].max() - p[:, 1].min())
    # Nose tip landmark: max z near x=0
    nose_idx = int(np.argmax(p[:, 2] - 1.5 * np.abs(p[:, 0])))
    nose = p[nose_idx]
    # Standard anatomical proportions relative to head span (eye center sits ~10.5% of head+neck height above nose tip)
    eye_dx = 0.140 * rx
    eye_y = float(nose[1]) + 0.105 * ry
    # Seat eyeball center inside the eye socket so upper/lower eyelids naturally occlude the globe via z-buffer
    r_eye = 0.056 * rx
    centers = []
    for sign in (1.0, -1.0):
        tx = sign * eye_dx
        d2 = (p[:, 0] - tx) ** 2 + (p[:, 1] - eye_y) ** 2
        near = p[d2 < (0.045 * rx) ** 2]
        # Median z inside the recessed eye socket (behind eyelid rims, slightly in front of inner cap)
        socket_z = float(np.percentile(near[:, 2], 45)) if len(near) > 0 else float(nose[2]) - 0.12 * rx
        centers.append(np.array([tx, eye_y, socket_z - 0.82 * r_eye], dtype=np.float64))
    return centers[0], centers[1], r_eye


def _build_eye_sphere(
    center: np.ndarray,
    radius: float,
    gaze_yaw_rad: float = 0.0,
    gaze_pitch_rad: float = 0.0,
    n_lat: int = 10,
    n_lon: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth 3D eyeball mesh with procedural sclera, iris, pupil, and catchlight vertex colors."""
    thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")
    # Local sphere with +Z = optical axis (forward gaze)
    lx = np.sin(tt) * np.cos(pp)
    ly = np.sin(tt) * np.sin(pp)
    lz = np.cos(tt)
    local_dir = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)

    # Procedural eye color in local frame (before gaze rotation)
    ang = np.arccos(np.clip(local_dir[:, 2], -1.0, 1.0))  # 0 at pupil center
    cols = np.empty((len(local_dir), 3), dtype=np.float32)
    # Warm off-white sclera with subtle ambient darkening toward back
    sclera_shade = np.clip(0.86 + 0.12 * local_dir[:, 2], 0.72, 0.96)
    cols[:, 0] = sclera_shade * 0.96
    cols[:, 1] = sclera_shade * 0.93
    cols[:, 2] = sclera_shade * 0.91

    # Limbal ring + hazel-brown iris + dark pupil
    iris_mask = ang < 0.44
    limbal = (ang >= 0.37) & (ang < 0.44)
    pupil = ang < 0.17
    cols[iris_mask] = np.array([0.36, 0.25, 0.16], dtype=np.float32)
    cols[limbal] = np.array([0.16, 0.12, 0.09], dtype=np.float32)
    cols[pupil] = np.array([0.04, 0.04, 0.05], dtype=np.float32)

    # Subtle specular catchlight offset upper-right
    catch_dir = np.array([0.18, 0.22, 0.96], dtype=np.float64)
    catch_dir /= np.linalg.norm(catch_dir)
    catch_dot = local_dir @ catch_dir
    catch_w = np.clip((catch_dot - 0.985) / 0.015, 0.0, 1.0)[:, None].astype(np.float32)
    cols = np.clip(cols * (1.0 - catch_w) + catch_w * 1.0, 0.0, 1.0)

    # Rotate eyeball by gaze yaw (around +Y) and pitch (around +X)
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
    return verts, np.asarray(tris, dtype=np.int32), cols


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
) -> np.ndarray:
    """Pixel-level barycentric z-buffered rasterizer with bilinear UV sampling and 3-point lighting."""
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

    # 3-point studio lighting (key + cool fill + soft rim)
    k_dir = np.array([0.36, 0.44, 0.82], dtype=np.float64)
    k_dir /= np.linalg.norm(k_dir)
    f_dir = np.array([-0.62, 0.18, 0.76], dtype=np.float64)
    f_dir /= np.linalg.norm(f_dir)

    ndotk = np.clip(nr @ k_dir, 0.0, 1.0)
    ndotf = np.clip(nr @ f_dir, 0.0, 1.0)
    rim = np.power(np.clip(1.0 - np.abs(nr[:, 2]), 0.0, 1.0), 2.5) * 0.18
    v_shade = (0.26 + 0.62 * ndotk + 0.20 * ndotf + rim).astype(np.float32)

    # Project to 2D image coordinates with mild perspective
    scale = size * 0.45
    cx, cy_px = size * 0.5, size * 0.52
    persp = 3.6 / np.maximum(1.4, 3.6 - pr[:, 2])
    sx = cx + pr[:, 0] * scale * persp
    sy = cy_px - pr[:, 1] * scale * persp
    sz = pr[:, 2]

    # Cool dark studio gradient background
    bg_y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    img = (
        (1.0 - bg_y) * np.array([28.0, 32.0, 42.0], dtype=np.float32)
        + bg_y * np.array([16.0, 19.0, 26.0], dtype=np.float32)
    )
    img = np.broadcast_to(img, (size, size, 3)).copy()
    zbuf = np.full((size, size), -1e9, dtype=np.float32)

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

    # Back-face cull in screen space (2D signed area + normal z)
    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    x0, y0 = sx[t0], sy[t0]
    x1, y1 = sx[t1], sy[t1]
    x2, y2 = sx[t2], sy[t2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    fn_z = nr[t0, 2] + nr[t1, 2] + nr[t2, 2]
    vis_idx = np.flatnonzero((np.abs(area) > 0.15) & (fn_z > -0.15))

    # Rasterize visible head triangles with exact per-pixel z-buffer and barycentric UV + smooth shading
    for ti in vis_idx:
        i0, i1, i2 = int(t0[ti]), int(t1[ti]), int(t2[ti])
        ax, ay_p = float(x0[ti]), float(y0[ti])
        bx, by_p = float(x1[ti]), float(y1[ti])
        cx_p, cy_p = float(x2[ti]), float(y2[ti])

        min_x = max(0, int(np.floor(min(ax, bx, cx_p))))
        max_x = min(size - 1, int(np.ceil(max(ax, bx, cx_p))))
        min_y = max(0, int(np.floor(min(ay_p, by_p, cy_p))))
        max_y = min(size - 1, int(np.ceil(max(ay_p, by_p, cy_p))))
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
        sh = (w0h * v_shade[i0] + w1h * v_shade[i1] + w2h * v_shade[i2])[:, None]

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
            albedo = (c00 * (1.0 - du) + c10 * du) * (1.0 - dv) + (c01 * (1.0 - du) + c11 * du) * dv
        else:
            albedo = np.full((len(w0h), 3), 0.78, dtype=np.float32)

        sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
        sub_img[hit] = np.clip(albedo * sh * 255.0, 0.0, 255.0)

    # Render gaze-driven 3D eyeballs (depth-tested against eyelids via zbuf)
    if draw_eyes:
        el_c, er_c, r_eye = _estimate_eye_centers(pos)
        for ec in (el_c, er_c):
            ev, et, ecol = _build_eye_sphere(ec, r_eye, gaze_yaw_rad=gaze_yaw_rad, gaze_pitch_rad=gaze_pitch_rad)
            evr = ev @ rot.T
            ep = 3.6 / np.maximum(1.4, 3.6 - evr[:, 2])
            esx = cx + evr[:, 0] * scale * ep
            esy = cy_px - evr[:, 1] * scale * ep
            # Exact depth test against eyelids (no artificial forward z-bias!)
            esz = evr[:, 2]
            for a_i, b_i, c_i in et:
                ax, ay_p = float(esx[a_i]), float(esy[a_i])
                bx, by_p = float(esx[b_i]), float(esy[b_i])
                cx_p, cy_p = float(esx[c_i]), float(esy[c_i])
                ea = (bx - ax) * (cy_p - ay_p) - (cx_p - ax) * (by_p - ay_p)
                if abs(ea) < 0.1:
                    continue
                min_x = max(0, int(np.floor(min(ax, bx, cx_p))))
                max_x = min(size - 1, int(np.ceil(max(ax, bx, cx_p))))
                min_y = max(0, int(np.floor(min(ay_p, by_p, cy_p))))
                max_y = min(size - 1, int(np.ceil(max(ay_p, by_p, cy_p))))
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
                c_eye = w0h * ecol[a_i] + w1h * ecol[b_i] + w2h * ecol[c_i]
                sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
                sub_img[hit] = np.clip(c_eye * 255.0, 0.0, 255.0)

    # Convert RGB float -> BGR uint8 for OpenCV
    rgb_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)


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
    """Render a 2-view (front 0 deg + 3/4 32 deg) pixel-level shaded & UV-textured 3D head PNG."""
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
        )
        cv2.putText(canvas, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (225, 232, 245), 1, cv2.LINE_AA)
        panels.append(canvas)

    sheet = np.hstack(panels)
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p
