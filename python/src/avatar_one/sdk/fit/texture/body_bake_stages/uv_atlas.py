"""Rasterizace UV atlasu, z-buffer v rámu kamery, pull-push doplňování, SH-1 de-lighting a bump mapa těla."""

from __future__ import annotations

import sys

import cv2
import numpy as np


def _resolve_facade_attr(name: str, default):
    """Dynamicky načte atribut z veřejné fasády `body_bake` (plná kompatibilita s `monkeypatch.setattr`)."""
    mod = sys.modules.get("avatar_one.sdk.fit.texture.body_bake")
    return getattr(mod, name, default) if mod is not None else default


def _pull_push_fill(img_f32: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Multi-scale pull-push pyramid hole filling for seamless UV atlas completion."""
    h, w, _c = img_f32.shape
    if valid_mask.all() or not valid_mask.any():
        return img_f32.copy()

    imgs = [img_f32 * valid_mask[:, :, None].astype(np.float32)]
    ws = [valid_mask.astype(np.float32)]
    cur_h, cur_w = h, w
    while cur_h > 4 and cur_w > 4:
        nh, nw = max(2, cur_h // 2), max(2, cur_w // 2)
        c_down = cv2.resize(imgs[-1], (nw, nh), interpolation=cv2.INTER_AREA)
        w_down = cv2.resize(ws[-1], (nw, nh), interpolation=cv2.INTER_AREA)
        imgs.append(c_down)
        ws.append(w_down)
        cur_h, cur_w = nh, nw

    w_top = ws[-1]
    c_top = imgs[-1] / np.maximum(w_top[:, :, None], 1e-6)
    if (w_top <= 1e-6).any() and (w_top > 1e-6).any():
        med = np.median(c_top[w_top > 1e-6], axis=0)
        c_top[w_top <= 1e-6] = med

    cur = c_top
    for lvl in range(len(imgs) - 2, -1, -1):
        lh, lw = imgs[lvl].shape[:2]
        up = cv2.resize(cur, (lw, lh), interpolation=cv2.INTER_LINEAR)
        wl = ws[lvl]
        has_w = wl > 1e-4
        norm_c = np.where(has_w[:, :, None], imgs[lvl] / np.maximum(wl[:, :, None], 1e-6), up)
        alpha = np.clip(wl * 1.5, 0.0, 1.0)[:, :, None]
        cur = norm_c * alpha + up * (1.0 - alpha)
    return cur.astype(np.float32)


def generate_body_bump_map(texture_bgr: np.ndarray) -> np.ndarray:
    """Vygeneruje čistou 8-bitovou výškovou/bump mapu (kůže + struktura látky) z UV albeda pro OpenGL relief."""
    gray = cv2.cvtColor(texture_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    low = cv2.GaussianBlur(gray, (0, 0), 3.0)
    high = gray - low
    rng = np.random.default_rng(42)
    h, w = gray.shape[:2]
    micro = rng.normal(0.0, 0.018, size=(max(h // 2, 1), max(w // 2, 1))).astype(np.float32)
    micro = cv2.resize(micro, (w, h), interpolation=cv2.INTER_LINEAR)
    micro = cv2.GaussianBlur(micro, (3, 3), 0.7)
    bump = 0.5 + np.clip(high * 1.65 + micro, -0.45, 0.45)
    return np.clip(np.round(bump * 255.0), 0, 255).astype(np.uint8)


def _delight_bgr_sh1(
    bgr_f32: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    strength: float = 0.55,
) -> np.ndarray:
    """Intrinsic SH-1 de-lighting (BGR [0..255]) — odstraní napečené směrové stíny před 3D relightingem."""
    if len(bgr_f32) < 128:
        return bgr_f32
    lum = 0.114 * bgr_f32[:, 0] + 0.587 * bgr_f32[:, 1] + 0.299 * bgr_f32[:, 2]
    mid = (lum > 35.0) & (lum < 220.0)
    if int(mid.sum()) < 64:
        return bgr_f32
    n_m = normals[mid].astype(np.float64)
    y_m = lum[mid].astype(np.float64)
    w = np.maximum(weights[mid].astype(np.float64), 1e-4)
    A_m = np.column_stack([np.ones(len(n_m)), n_m[:, 0], n_m[:, 1], n_m[:, 2]])
    Aw = A_m * w[:, None]
    H = Aw.T @ A_m + np.diag([1e-3, 40.0, 40.0, 40.0])
    try:
        c = np.linalg.solve(H, Aw.T @ y_m)
    except np.linalg.LinAlgError:
        return bgr_f32
    A_all = np.column_stack([np.ones(len(normals)), normals[:, 0], normals[:, 1], normals[:, 2]])
    irrad = np.maximum(A_all @ c, 20.0)
    ref_e = max(float(np.median(irrad[mid])), 25.0)
    gain = np.clip(1.0 / ((1.0 - strength) + strength * (irrad / ref_e)), 0.78, 1.28).astype(np.float32)
    return np.clip(bgr_f32 * gain[:, None], 0.0, 255.0)


def _aces_tonemap(x: np.ndarray) -> np.ndarray:
    """ACES filmic tone mapping pro přirozený kontrast bez přepalů a plastových stínů."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _rasterize_uv_atlas(T_uv: np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Předpočítá pro každý texel UV mapy `(res, res)` index trojúhelníku a barycentrické váhy."""
    M = len(T_uv)
    tri_id = np.full((res, res), -1, dtype=np.int32)

    px = T_uv[:, :, 0] * (res - 1)
    py = (1.0 - T_uv[:, :, 1]) * (res - 1)

    for i in range(M):
        pts = np.round(np.stack([px[i], py[i]], axis=-1)).astype(np.int32)
        cv2.fillConvexPoly(tri_id, pts, int(i))

    ys, xs = np.where(tri_id >= 0)
    tids = tri_id[ys, xs]

    x0, y0 = px[tids, 0], py[tids, 0]
    x1, y1 = px[tids, 1], py[tids, 1]
    x2, y2 = px[tids, 2], py[tids, 2]
    xf, yf = xs.astype(np.float32), ys.astype(np.float32)

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    w0 = ((y1 - y2) * (xf - x2) + (x2 - x1) * (yf - y2)) / denom
    w1 = ((y2 - y0) * (xf - x2) + (x0 - x2) * (yf - y2)) / denom
    w2 = 1.0 - w0 - w1
    bary = np.stack([w0, w1, w2], axis=-1).clip(0.0, 1.0)
    bsum = np.maximum(bary.sum(axis=-1, keepdims=True), 1e-8)
    bary = (bary / bsum).astype(np.float32)
    return ys.astype(np.int32), xs.astype(np.int32), tids.astype(np.int32), bary


def _render_zbuffer_camera(
    V_cam: np.ndarray,
    T_v: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
) -> np.ndarray:
    """Vypočte hloubkový z-buffer `(H, W)` float32 v rámu kamery (painter's algorithm na trojúhelnících)."""
    z = np.maximum(V_cam[:, 2], 1e-4)
    u = fx * V_cam[:, 0] / z + cx
    v = fy * V_cam[:, 1] / z + cy

    v0 = V_cam[T_v[:, 0]]
    v1 = V_cam[T_v[:, 1]]
    v2 = V_cam[T_v[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    z_tri = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    front = (n[:, 2] < 0.0) & (z_tri > 0.25)
    f_idx = np.where(front)[0]
    order = f_idx[np.argsort(-z_tri[f_idx])]

    pts2d = np.stack([u, v], axis=-1)
    tri_pts = np.round(pts2d[T_v[order]]).astype(np.int32)
    zbuf = np.full((H, W), 1e6, dtype=np.float32)
    z_vals = z_tri[order]
    for k in range(len(order)):
        cv2.fillConvexPoly(zbuf, tri_pts[k], float(z_vals[k]))
    return zbuf
