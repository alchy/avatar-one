"""100 % generovaný 3D UV-texturovaný softwarový render sekvence pohybu (`render_textured_dqs_sequence`)."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import sanitize_body_shape as _default_sanitize_body_shape
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv as _default_load_rig_uv

from .uv_atlas import _aces_tonemap, _resolve_facade_attr


def _resolve_head_render_texture(body_tex_bgr: np.ndarray) -> np.ndarray:
    """Načte UV texturu `default_head` a jemně sladí tón pleti s `body_tex_bgr` (fallback na čistý odstín pleti)."""
    def _skin_lab_median(bgr: np.ndarray) -> np.ndarray | None:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        m = (y > 65) & (y < 235) & (cr > 132) & (cr < 178) & (cb > 78) & (cb < 128)
        if int(m.sum()) < 64:
            return None
        return np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)[m], axis=0)

    b_med = _skin_lab_median(body_tex_bgr)
    try:
        from avatar_one.sdk.head.loader import load_head_pack

        pack = load_head_pack()
        if pack.color_png is not None and pack.color_png.is_file():
            h_bgr = cv2.imread(str(pack.color_png), cv2.IMREAD_COLOR)
            if h_bgr is not None:
                h_med = _skin_lab_median(h_bgr)
                if h_med is not None and b_med is not None:
                    ycrcb = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2YCrCb)
                    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
                    skin_m = ((y > 55) & (y < 240) & (cr > 128) & (cr < 182) & (cb > 74) & (cb < 132)).astype(np.float32)
                    skin_w = cv2.GaussianBlur(skin_m, (0, 0), 5.0)[..., None]
                    delta = np.clip((b_med - h_med) * 0.55, [-20.0, -10.0, -14.0], [20.0, 10.0, 14.0]).astype(np.float32)
                    h_lab = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
                    h_lab = np.clip(h_lab + delta[None, None, :] * skin_w, 0.0, 255.0).astype(np.uint8)
                    return cv2.cvtColor(h_lab, cv2.COLOR_Lab2BGR)
                return h_bgr
    except Exception:
        pass

    if b_med is not None:
        lab_patch = np.broadcast_to(np.clip(np.round(b_med), 0, 255).astype(np.uint8), (64, 64, 3)).copy()
        return cv2.cvtColor(lab_patch, cv2.COLOR_Lab2BGR)
    return np.full((64, 64, 3), (145, 172, 208), dtype=np.uint8)


def _sample_bilinear_bgr(tex_bgr: np.ndarray, uv: np.ndarray) -> np.ndarray:
    rh, rw = tex_bgr.shape[:2]
    tx = np.clip(uv[:, 0] * (rw - 1), 0.0, rw - 1.001)
    ty = np.clip((1.0 - uv[:, 1]) * (rh - 1), 0.0, rh - 1.001)
    tx0, ty0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    fx_t, fy_t = (tx - tx0)[:, None], (ty - ty0)[:, None]
    c00 = tex_bgr[ty0, tx0].astype(np.float32)
    c10 = tex_bgr[ty0, tx0 + 1].astype(np.float32)
    c01 = tex_bgr[ty0 + 1, tx0].astype(np.float32)
    c11 = tex_bgr[ty0 + 1, tx0 + 1].astype(np.float32)
    return ((c00 * (1.0 - fx_t) + c10 * fx_t) * (1.0 - fy_t) + (c01 * (1.0 - fx_t) + c11 * fx_t) * fy_t) / 255.0


def render_textured_dqs_sequence(
    rig_path: pathlib.Path | str,
    texture_bgr: np.ndarray,
    clip: MotionClip,
    out_dir: pathlib.Path | str,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    width: int = 620,
    height: int = 580,
    cam_yaw_deg: float = 0.0,
    M_view: np.ndarray | None = None,
    label: str = "",
) -> list[str]:
    """100 % NÁMI GENEROVANÝ 3D UV-texturovaný render libovolného pohybu `clip` s PER-PIXEL UV texturováním!

    Nepoužívá jediný pixel ze zdrojového videa – deformuje 20k DQS síť kostrou z `clip`,
    rasterizuje ID trojúhelníků, pro každý pixel vypočte exaktní barycentrické UV souřadnice
    a bilineárně vzorkuje naši zapečenou `texture_bgr` s hladkým Phong/Gouraud 3D stínováním!
    """
    torch.set_num_threads(4)
    sanitize_fn = _resolve_facade_attr("sanitize_body_shape", _default_sanitize_body_shape)
    load_rig_fn = _resolve_facade_attr("_load_full_rig_and_uv", _default_load_rig_uv)
    tonemap_fn = _resolve_facade_attr("_aces_tonemap", _aces_tonemap)

    bone, girth = sanitize_fn(bone, girth)
    mesh, T_v, T_uv = load_rig_fn(rig_path)

    T = clip.T
    q_t = torch.tensor(clip.q, dtype=torch.float32)
    rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None

    with torch.no_grad():
        V_all = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()

    n_b_raw = getattr(mesh, "n_body", None)
    has_head_uv = (
        n_b_raw is not None
        and 0 < int(n_b_raw) < V_all.shape[1]
        and len(T_v) > 0
        and bool((T_v.min(axis=1) >= int(n_b_raw)).any())
    )
    is_head_tri = (T_v.min(axis=1) >= int(n_b_raw)) if has_head_uv else None
    head_tex_bgr = _resolve_head_render_texture(texture_bgr) if has_head_uv else None
    seam_h_idx: np.ndarray | None = None
    seam_b_idx: np.ndarray | None = None
    T_norm = T_v
    if has_head_uv and T > 0:
        n_bi = int(n_b_raw)
        dists, idx_b = cKDTree(V_all[0, :n_bi]).query(V_all[0, n_bi:], k=1)
        sm = dists < 5e-4
        if np.any(sm):
            seam_h_idx = n_bi + np.flatnonzero(sm)
            seam_b_idx = idx_b[sm]
            weld_id = np.arange(V_all.shape[1], dtype=np.int32)
            weld_id[seam_h_idx] = seam_b_idx
            T_norm = weld_id[T_v]

    if M_view is None:
        M_view = np.diag([-1.0, 1.0, -1.0])
    V_v = np.einsum("ij,tvj->tvi", M_view, V_all)
    if abs(cam_yaw_deg) > 1e-3:
        ry = Rotation.from_euler("y", cam_yaw_deg, degrees=True).as_matrix()
        V_v = np.einsum("ij,tvj->tvi", ry, V_v)

    center_xz = V_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(V_v[:, :, 1]))
    V_v[:, :, 0] -= center_xz[0]
    V_v[:, :, 2] -= center_xz[1]
    V_v[:, :, 1] -= min_y

    f = float(height) * 1.38
    cx, cy = width * 0.5, height * 0.52
    max_abs_x = float(np.nanmax(np.abs(V_v[:, :, 0]))) if V_v.size else 0.5
    max_z = float(np.nanmax(V_v[:, :, 2])) if V_v.size else 0.0
    cam_dist = max(3.75, max_z + max_abs_x * f / max(width * 0.43, 1.0))
    cam_y = 0.88

    key_light = np.array([-0.26, 0.46, 0.85], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.65, 0.24, 0.72], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_key = key_light + view_dir
    half_key /= np.linalg.norm(half_key)
    half_fill = fill_light + view_dir
    half_fill /= np.linalg.norm(half_fill)

    key_tint_bgr = np.array([0.94, 0.99, 1.05], dtype=np.float32)
    fill_tint_bgr = np.array([1.10, 1.02, 0.93], dtype=np.float32)
    sss_tint_bgr = np.array([0.52, 0.68, 1.00], dtype=np.float32)
    sky_amb_bgr = np.array([0.34, 0.31, 0.28], dtype=np.float32)
    gnd_amb_bgr = np.array([0.16, 0.17, 0.20], dtype=np.float32)
    rim_tint_bgr = np.array([1.05, 0.98, 0.92], dtype=np.float32)

    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for old in out_p.glob("t_*.jpg"):
        old.unlink(missing_ok=True)

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_col = np.array([48, 36, 28], dtype=np.float32)
    bot_col = np.array([26, 20, 16], dtype=np.float32)
    bg_studio = np.broadcast_to(top_col * (1.0 - y_grad) + bot_col * y_grad, (height, width, 3)).astype(np.uint8).copy()
    grid_x = max(2.4, float(np.ceil(max_abs_x + 0.8)))
    for gz in np.linspace(-2.0, 2.0, 11):
        p1, p2 = np.array([-grid_x, 0.0, gz]), np.array([grid_x, 0.0, gz])
        z1, z2 = cam_dist - p1[2], cam_dist - p2[2]
        if z1 > 0.3 and z2 > 0.3:
            cv2.line(
                bg_studio,
                (int(cx + f * p1[0] / z1), int(cy - f * (p1[1] - cam_y) / z1)),
                (int(cx + f * p2[0] / z2), int(cy - f * (p2[1] - cam_y) / z2)),
                (74, 58, 46),
                1,
                cv2.LINE_AA,
            )
    for gx in np.linspace(-grid_x, grid_x, 15):
        p1, p2 = np.array([gx, 0.0, -2.0]), np.array([gx, 0.0, 2.0])
        z1, z2 = cam_dist - p1[2], cam_dist - p2[2]
        if z1 > 0.3 and z2 > 0.3:
            cv2.line(
                bg_studio,
                (int(cx + f * p1[0] / z1), int(cy - f * (p1[1] - cam_y) / z1)),
                (int(cx + f * p2[0] / z2), int(cy - f * (p2[1] - cam_y) / z2)),
                (74, 58, 46),
                1,
                cv2.LINE_AA,
            )

    paths: list[str] = []
    for t in range(T):
        Vt = V_v[t]
        studio = bg_studio.copy()

        sx_w = float(np.mean(Vt[:, 0]))
        sz_w = float(np.mean(Vt[:, 2]))
        z_sh = max(cam_dist - sz_w, 0.4)
        su = int(cx + f * sx_w / z_sh)
        sv = int(cy - f * (0.0 - cam_y) / z_sh)
        rx = max(14, int(0.28 * f / z_sh))
        ry = max(5, int(0.075 * f / z_sh))
        if 0 <= su < width and 0 <= sv < height:
            sh_layer = studio.copy()
            cv2.ellipse(sh_layer, (su, sv), (rx, ry), 0, 0, 360, (14, 10, 8), -1, cv2.LINE_AA)
            cv2.ellipse(sh_layer, (su, sv), (int(rx * 0.62), int(ry * 0.62)), 0, 0, 360, (8, 5, 4), -1, cv2.LINE_AA)
            cv2.addWeighted(sh_layer, 0.58, studio, 0.42, 0.0, studio)

        zc = np.maximum(cam_dist - Vt[:, 2], 0.25)
        u = (cx + f * Vt[:, 0] / zc).astype(np.float32)
        v = (cy - f * (Vt[:, 1] - cam_y) / zc).astype(np.float32)

        v0 = Vt[T_v[:, 0]]
        v1 = Vt[T_v[:, 1]]
        v2 = Vt[T_v[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_u = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)

        v_norm = np.zeros_like(Vt, dtype=np.float32)
        np.add.at(v_norm, T_norm[:, 0], n_u)
        np.add.at(v_norm, T_norm[:, 1], n_u)
        np.add.at(v_norm, T_norm[:, 2], n_u)
        v_norm /= np.maximum(np.linalg.norm(v_norm, axis=-1, keepdims=True), 1e-8)
        if seam_h_idx is not None and seam_b_idx is not None:
            v_norm[seam_h_idx] = v_norm[seam_b_idx]

        z_tri = (zc[T_v[:, 0]] + zc[T_v[:, 1]] + zc[T_v[:, 2]]) / 3.0
        front = (n_u[:, 2] > 0.0) & (z_tri > 0.3)
        f_idx = np.where(front)[0]
        order = f_idx[np.argsort(-z_tri[f_idx])]

        pts2d = np.stack([u, v], axis=-1)
        tri_pts_i = np.round(pts2d[T_v[order]]).astype(np.int32)
        tri_id = np.full((height, width), -1, dtype=np.int32)
        for k in range(len(order)):
            cv2.fillConvexPoly(tri_id, tri_pts_i[k], int(order[k]))

        ys, xs = np.where(tri_id >= 0)
        if len(ys) > 0:
            tids = tri_id[ys, xs]
            tv_p = T_v[tids]
            x0, y0 = u[tv_p[:, 0]], v[tv_p[:, 0]]
            x1, y1 = u[tv_p[:, 1]], v[tv_p[:, 1]]
            x2, y2 = u[tv_p[:, 2]], v[tv_p[:, 2]]
            xf, yf = xs.astype(np.float32), ys.astype(np.float32)

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
            w0 = ((y1 - y2) * (xf - x2) + (x2 - x1) * (yf - y2)) / denom
            w1 = ((y2 - y0) * (xf - x2) + (x0 - x2) * (yf - y2)) / denom
            w2 = 1.0 - w0 - w1
            w0 = np.clip(w0, 0.0, 1.0)
            w1 = np.clip(w1, 0.0, 1.0)
            w2 = np.clip(w2, 0.0, 1.0)
            ws = np.maximum(w0 + w1 + w2, 1e-6)
            w0, w1, w2 = w0 / ws, w1 / ws, w2 / ws

            uv_p = (
                w0[:, None] * T_uv[tids, 0, :]
                + w1[:, None] * T_uv[tids, 1, :]
                + w2[:, None] * T_uv[tids, 2, :]
            )
            if is_head_tri is not None and head_tex_bgr is not None:
                h_mask = is_head_tri[tids]
                col_srgb = np.empty((len(tids), 3), dtype=np.float32)
                if np.any(~h_mask):
                    col_srgb[~h_mask] = _sample_bilinear_bgr(texture_bgr, uv_p[~h_mask])
                if np.any(h_mask):
                    col_srgb[h_mask] = _sample_bilinear_bgr(head_tex_bgr, uv_p[h_mask])
            else:
                col_srgb = _sample_bilinear_bgr(texture_bgr, uv_p)
            albedo_lin = np.power(np.clip(col_srgb, 0.0, 1.0), 2.2)

            n_p = (
                w0[:, None] * v_norm[tv_p[:, 0]]
                + w1[:, None] * v_norm[tv_p[:, 1]]
                + w2[:, None] * v_norm[tv_p[:, 2]]
            )
            n_p /= np.maximum(np.linalg.norm(n_p, axis=-1, keepdims=True), 1e-6)

            ndotk = n_p @ key_light
            diff_k = np.clip(ndotk, 0.0, 1.0)[:, None]
            wrap_k = np.clip((ndotk + 0.35) / 1.35, 0.0, 1.0)[:, None]
            sss_band = np.clip(wrap_k - diff_k, 0.0, 1.0)
            diff_f = np.clip((n_p @ fill_light + 0.20) / 1.20, 0.0, 1.0)[:, None]

            hemi = (0.5 * (n_p[:, 1] + 1.0))[:, None]
            amb = hemi * sky_amb_bgr[None, :] + (1.0 - hemi) * gnd_amb_bgr[None, :]

            ndotv = np.clip(n_p[:, 2], 0.0, 1.0)
            fres = np.power(1.0 - ndotv, 3.2)[:, None]
            spec_k = np.power(np.clip(n_p @ half_key, 0.0, 1.0), 28.0)[:, None] * 0.075
            spec_f = np.power(np.clip(n_p @ half_fill, 0.0, 1.0), 18.0)[:, None] * 0.025
            rim = fres * 0.14 * rim_tint_bgr[None, :]

            lit_lin = (
                albedo_lin * (
                    amb
                    + 0.80 * diff_k * key_tint_bgr[None, :]
                    + 0.30 * sss_band * sss_tint_bgr[None, :]
                    + 0.24 * diff_f * fill_tint_bgr[None, :]
                )
                + (spec_k * key_tint_bgr[None, :] + spec_f * fill_tint_bgr[None, :] + rim) * (0.4 + 0.6 * fres)
            )
            mapped = tonemap_fn(lit_lin * 0.96)
            out_srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2) * 255.0

            fg_img = studio.copy()
            fg_img[ys, xs] = np.clip(out_srgb, 0, 255).astype(np.uint8)
            fg_mask = (tri_id >= 0).astype(np.uint8) * 255
            edge_blur = cv2.GaussianBlur(fg_mask, (3, 3), 0.7).astype(np.float32) / 255.0
            edge_band = (edge_blur > 0.02) & (edge_blur < 0.98)
            studio[ys, xs] = fg_img[ys, xs]
            if edge_band.any():
                a = edge_blur[edge_band, None]
                fg_soft = cv2.GaussianBlur(fg_img, (3, 3), 0.6)
                studio[edge_band] = np.clip(
                    fg_soft[edge_band].astype(np.float32) * a + bg_studio[edge_band].astype(np.float32) * (1.0 - a),
                    0,
                    255,
                ).astype(np.uint8)

        cv2.rectangle(studio, (0, 0), (width, 28), (30, 22, 18), -1)
        cv2.putText(
            studio,
            f"3D UV Avatar (generated) | {label or clip.solver} | fr {int(clip.frames[t])}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 244, 232),
            1,
            cv2.LINE_AA,
        )
        out_f = out_p / f"t_{t:04d}.jpg"
        cv2.imwrite(str(out_f), studio, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        paths.append(str(out_f.resolve()))
    return paths
