"""Rychlý 2D Sutherland-Hodgman clipper a 3D z-sorted rasterizér DQS meshe (sdílený core modul)."""

from __future__ import annotations

import numpy as np


def _clip_poly_to_viewport(poly: np.ndarray, W: int, H: int) -> np.ndarray:
    """Sutherland-Hodgman oříznutí 2D konvexního polygonu na viditelný viewport `[0, W-1] × [0, H-1]`."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.int32)
    x_min, x_max = 0.0, float(max(W - 1, 0))
    y_min, y_max = 0.0, float(max(H - 1, 0))

    def _clip_edge(inp: list[tuple[float, float]], inside_fn, intersect_fn) -> list[tuple[float, float]]:
        if not inp:
            return []
        out: list[tuple[float, float]] = []
        s = inp[-1]
        s_in = inside_fn(s)
        for e in inp:
            e_in = inside_fn(e)
            if e_in:
                if not s_in:
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect_fn(s, e))
            s, s_in = e, e_in
        return out

    def _ix(a, b, x_val):
        dx = b[0] - a[0]
        t = 0.0 if abs(dx) < 1e-9 else (x_val - a[0]) / dx
        return (x_val, a[1] + t * (b[1] - a[1]))

    def _iy(a, b, y_val):
        dy = b[1] - a[1]
        t = 0.0 if abs(dy) < 1e-9 else (y_val - a[1]) / dy
        return (a[0] + t * (b[0] - a[0]), y_val)

    pts = _clip_edge(pts, lambda p: p[0] >= x_min, lambda a, b: _ix(a, b, x_min))
    pts = _clip_edge(pts, lambda p: p[0] <= x_max, lambda a, b: _ix(a, b, x_max))
    pts = _clip_edge(pts, lambda p: p[1] >= y_min, lambda a, b: _iy(a, b, y_min))
    pts = _clip_edge(pts, lambda p: p[1] <= y_max, lambda a, b: _iy(a, b, y_max))
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.int32)
    return np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)


def _rasterize_dqs_mesh(
    V_t: np.ndarray,
    faces: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    scale: float,
    W: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rychlý 3D z-sorted rasterizér DQS meshe: vrací `(mesh_mask, shaded_clay, smooth_shade_map)`."""
    import cv2

    pc = V_t @ R_cw.T + t_cw
    z = np.maximum(pc[:, 2], 1e-4)
    u = (fx * pc[:, 0] / z + cx) * scale
    v = (fy * pc[:, 1] / z + cy) * scale

    v0 = pc[faces[:, 0]]
    v1 = pc[faces[:, 1]]
    v2 = pc[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    n_u = n / np.maximum(n_len, 1e-8)

    z_tri = (pc[faces[:, 0], 2] + pc[faces[:, 1], 2] + pc[faces[:, 2], 2]) / 3.0
    z_min_tri = np.minimum(np.minimum(pc[faces[:, 0], 2], pc[faces[:, 1], 2]), pc[faces[:, 2], 2])
    u_f = u[faces]
    v_f = v[faces]
    in_vp = (
        (u_f.max(axis=1) >= 0.0) & (u_f.min(axis=1) < float(W))
        & (v_f.max(axis=1) >= 0.0) & (v_f.min(axis=1) < float(H))
    )
    # Do `mesh_mask` rasterizujeme bez back-face cullingu -> zadní stěna hlavy geometricky zavře oční důlky,
    # nosní dírky i ústa, zatímco skutečné mezery mezi pažemi/trupem a nohama zůstanou zachovány.
    all_vis = (z_min_tri > 0.15) & in_vp
    front = (n_u[:, 2] < 0.0) & all_vis
    f_idx = np.where(front)[0]
    order = f_idx[np.argsort(-z_tri[f_idx])]
    back_idx = np.where(all_vis & (~front))[0]

    light = np.array([-0.22, -0.42, -0.88], dtype=np.float32)
    light /= np.linalg.norm(light)
    ndotl = np.clip(np.einsum("fi,i->f", n_u[order], light), 0.0, 1.0)
    shade = (0.30 + 0.70 * ndotl).astype(np.float32)

    pts2d = np.stack([u, v], axis=-1)
    tri_pts_f = pts2d[faces[order]]

    clay_base = np.array([150.0, 185.0, 225.0], dtype=np.float32)
    clay_shaded = np.clip(clay_base[None, :] * shade[:, None], 0, 255).astype(np.uint8)
    shade_u8 = np.clip(shade * 255.0, 0, 255).astype(np.uint8)

    mesh_mask = np.zeros((H, W), dtype=np.uint8)
    clay_img = np.zeros((H, W, 3), dtype=np.uint8)
    shade_img = np.zeros((H, W), dtype=np.uint8)

    x_hi, y_hi = float(W - 1), float(H - 1)
    for pf in pts2d[faces[back_idx]]:
        if (pf[:, 0].min() < 0.0) or (pf[:, 0].max() > x_hi) or (pf[:, 1].min() < 0.0) or (pf[:, 1].max() > y_hi):
            pts = _clip_poly_to_viewport(pf, W, H)
            if len(pts) < 3:
                continue
        else:
            pts = np.round(pf).astype(np.int32)
        cv2.fillConvexPoly(mesh_mask, pts, 255)

    for k in range(len(order)):
        pf = tri_pts_f[k]
        if (pf[:, 0].min() < 0.0) or (pf[:, 0].max() > x_hi) or (pf[:, 1].min() < 0.0) or (pf[:, 1].max() > y_hi):
            pts = _clip_poly_to_viewport(pf, W, H)
            if len(pts) < 3:
                continue
        else:
            pts = np.round(pf).astype(np.int32)
        cv2.fillConvexPoly(mesh_mask, pts, 255)
        c_cl = clay_shaded[k]
        cv2.fillConvexPoly(clay_img, pts, (int(c_cl[0]), int(c_cl[1]), int(c_cl[2])))
        cv2.fillConvexPoly(shade_img, pts, int(shade_u8[k]))

    # Vyhlazení 3D Lambertovy mapy uvnitř meshe -> nulové flat fazetky!
    smooth_shade = cv2.GaussianBlur(shade_img.astype(np.float32) / 255.0, (9, 9), 0)
    return mesh_mask, clay_img, smooth_shade


__all__ = ["_clip_poly_to_viewport", "_rasterize_dqs_mesh"]
