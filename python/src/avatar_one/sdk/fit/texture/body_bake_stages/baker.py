"""Multi-view zapékání fotorealistické UV textury celého 3D těla (`bake_body_texture`)."""

from __future__ import annotations

from dataclasses import dataclass
import pathlib

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import sanitize_body_shape as _default_sanitize_body_shape
from avatar_one.sdk.fit.texture.bake_masks import bake_foreground_mask as _default_bake_fg_mask
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv as _default_load_rig_uv

from ..delight import delight_baked_albedo
from .uv_atlas import (
    _delight_bgr_sh1,
    _pull_push_fill,
    _rasterize_uv_atlas,
    _render_zbuffer_camera,
    _resolve_facade_attr,
)


@dataclass
class BodyBakeResult:
    """Výsledek zapékání UV textury celého 3D těla."""

    texture_bgr: np.ndarray     # (H, W, 3) uint8 BGR
    coverage: np.ndarray        # (H, W) bool
    coverage_pct: float
    views_used: int


def bake_body_texture(
    rig_path: pathlib.Path | str,
    clip: MotionClip,
    cams: list[Camera],
    frames_bgr: list[np.ndarray],
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    resolution: int = 1024,
    n_views: int = 12,
    delight: bool = True,
    delight_strength: float = 0.45,
) -> BodyBakeResult:
    """Zapeče 1024×1024 (nebo 2048×2048) fotorealistickou UV texturu celého 3D těla z více pohledů videa.

    Používá per-view barevnou/expoziční normalizaci, měkkou gaussovskou robustní fúzi proti stínům/vlasům/pozadí,
    víceúrovňové pull-push doplnění nepokrytých oblastí a mip-safe dilataci UV ostrovů.
    """
    torch.set_num_threads(4)
    has_ground = (
        not np.allclose(clip.ground_R, np.eye(3), atol=1e-5)
        or not np.allclose(clip.ground_shift, 0.0, atol=1e-5)
        or abs(float(clip.ground_d)) > 1e-5
    )
    if has_ground and len(cams) > 0 and np.allclose(cams[0].t, 0.0, atol=1e-5):
        cam_res = clip.to_camera_frame()
        if isinstance(cam_res, MotionClip):
            clip = cam_res
        else:
            from dataclasses import replace

            rp_c, rr_c = cam_res
            clip = replace(
                clip,
                root_pos=rp_c,
                root_rot=rr_c,
                ground_R=np.eye(3),
                ground_shift=np.zeros(3),
                ground_d=0.0,
            )
    sanitize_fn = _resolve_facade_attr("sanitize_body_shape", _default_sanitize_body_shape)
    load_rig_fn = _resolve_facade_attr("_load_full_rig_and_uv", _default_load_rig_uv)
    rasterize_fn = _resolve_facade_attr("_rasterize_uv_atlas", _rasterize_uv_atlas)
    zbuf_fn = _resolve_facade_attr("_render_zbuffer_camera", _render_zbuffer_camera)
    fg_mask_fn = _resolve_facade_attr("bake_foreground_mask", _default_bake_fg_mask)
    delight_fn = _resolve_facade_attr("_delight_bgr_sh1", _delight_bgr_sh1)
    fill_fn = _resolve_facade_attr("_pull_push_fill", _pull_push_fill)

    bone, girth = sanitize_fn(bone, girth)
    mesh, T_v, T_uv = load_rig_fn(rig_path)
    n_b = getattr(mesh, "n_body", None)
    if n_b is not None and int(n_b) > 0 and len(T_v) > 0 and int(T_v.max()) >= int(n_b):
        mask_b = T_v.max(axis=1) < int(n_b)
        T_v_body = T_v[mask_b]
        T_uv_body = T_uv[mask_b]
    else:
        T_v_body = T_v
        T_uv_body = T_uv

    ys, xs, tids, bary = rasterize_fn(T_uv_body, resolution)
    tv_tex = T_v_body[tids]  # (N_tex, 3)
    n_tex = len(ys)

    T = min(clip.T, len(cams), len(frames_bgr))
    sel = np.unique(np.linspace(0, max(T - 1, 0), min(n_views, T), dtype=int))
    K = len(sel)

    q_s = torch.tensor(clip.q[sel], dtype=torch.float32)
    rp_s = torch.tensor(clip.root_pos[sel], dtype=torch.float32)
    rr_s = torch.tensor(Rotation.from_rotvec(clip.root_rot[sel]).as_matrix(), dtype=torch.float32)
    H_s = torch.full((K,), float(clip.height), dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(K, -1) if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(K, -1) if girth is not None else None

    with torch.no_grad():
        V_all = mesh.vertices(rr_s, rp_s, q_s, H_s, bone=b_t, girth=g_t).cpu().numpy()

    samples_col = np.zeros((K, n_tex, 3), dtype=np.uint8)
    samples_w = np.zeros((K, n_tex), dtype=np.float32)

    for k_i, t_idx in enumerate(sel):
        bgr = frames_bgr[t_idx]
        H_im, W_im = bgr.shape[:2]
        cam = cams[t_idx]
        sx = W_im / max(float(cam.width), 1.0)
        sy = H_im / max(float(cam.height), 1.0)
        fx, fy = float(cam.f) * sx, float(cam.f) * sy
        cx, cy = float(cam.cx) * sx, float(cam.cy) * sy

        V_cam = V_all[k_i] @ cam.R.T + cam.t
        zbuf = zbuf_fn(V_cam, T_v, fx, fy, cx, cy, W_im, H_im)
        mesh_hint = (zbuf < 1e5).astype(np.uint8) * 255
        gt_mask, has_clean_fg_mask = fg_mask_fn(bgr, mesh_hint)
        fg_dist = cv2.distanceTransform((gt_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

        v0 = V_cam[T_v_body[:, 0]]
        v1 = V_cam[T_v_body[:, 1]]
        v2 = V_cam[T_v_body[:, 2]]
        n_tri = np.cross(v1 - v0, v2 - v0)
        n_tri = n_tri / np.maximum(np.linalg.norm(n_tri, axis=-1, keepdims=True), 1e-8)

        p_tex = (
            bary[:, 0:1] * V_cam[tv_tex[:, 0]]
            + bary[:, 1:2] * V_cam[tv_tex[:, 1]]
            + bary[:, 2:3] * V_cam[tv_tex[:, 2]]
        )
        nz_tex = n_tri[tids, 2]
        facing = np.clip(-nz_tex, 0.0, 1.0)

        z_tex = p_tex[:, 2]
        u_tex = fx * p_tex[:, 0] / np.maximum(z_tex, 1e-4) + cx
        v_tex = fy * p_tex[:, 1] / np.maximum(z_tex, 1e-4) + cy

        ui = np.round(u_tex).astype(np.int32)
        vi = np.round(v_tex).astype(np.int32)
        in_bounds = (ui >= 2) & (ui < W_im - 2) & (vi >= 2) & (vi < H_im - 2) & (z_tex > 0.25) & (facing > 0.34)

        idx_ok = np.where(in_bounds)[0]
        if len(idx_ok) == 0:
            continue
        ui_ok, vi_ok = ui[idx_ok], vi[idx_ok]
        min_fg_dist = max(3.5, 0.007 * float(min(H_im, W_im)))
        vis = (z_tex[idx_ok] <= zbuf[vi_ok, ui_ok] + 0.032) & (fg_dist[vi_ok, ui_ok] >= min_fg_dist)
        idx_vis = idx_ok[vis]
        if len(idx_vis) == 0:
            continue

        ux = np.clip(u_tex[idx_vis], 0.0, W_im - 1.001)
        vy = np.clip(v_tex[idx_vis], 0.0, H_im - 1.001)
        x0 = np.floor(ux).astype(np.int32)
        y0 = np.floor(vy).astype(np.int32)
        fx_b = (ux - x0)[:, None]
        fy_b = (vy - y0)[:, None]
        c00 = bgr[y0, x0].astype(np.float32)
        c10 = bgr[y0, x0 + 1].astype(np.float32)
        c01 = bgr[y0 + 1, x0].astype(np.float32)
        c11 = bgr[y0 + 1, x0 + 1].astype(np.float32)
        col = (c00 * (1.0 - fx_b) + c10 * fx_b) * (1.0 - fy_b) + (c01 * (1.0 - fx_b) + c11 * fx_b) * fy_b

        if not has_clean_fg_mask:
            c_min = col.min(axis=1)
            c_max = col.max(axis=1)
            is_bg_white = (c_min > 242.0) & ((c_max - c_min) < 12.0)
            keep = ~is_bg_white
            if not keep.any():
                continue
            idx_vis = idx_vis[keep]
            col = col[keep]

        f_ramp = np.clip((facing[idx_vis] - 0.34) / 0.66, 0.0, 1.0)
        edge_w = np.clip(
            (fg_dist[vi[idx_vis], ui[idx_vis]] - (min_fg_dist - 1.0)) / max(12.0, min_fg_dist * 2.0),
            0.10,
            1.0,
        )
        w = (f_ramp ** 3.2) * edge_w

        if delight and float(delight_strength) > 1e-4:
            col = delight_fn(col, n_tri[tids[idx_vis]], w, strength=float(np.clip(delight_strength, 0.0, 1.0)))

        samples_col[k_i, idx_vis] = np.clip(np.round(col), 0, 255).astype(np.uint8)
        samples_w[k_i, idx_vis] = w.astype(np.float32)

    # 1) Per-view expoziční a barevná normalizace vůči nejlepšímu referenčnímu pohledu
    view_totals = samples_w.sum(axis=1)
    if K >= 2 and float(view_totals.max()) > 1e-3:
        ref_i = int(np.argmax(view_totals))
        ref_vis = samples_w[ref_i] > 0.05
        ref_col_f = samples_col[ref_i].astype(np.float32)
        for k_i in range(K):
            if k_i == ref_i or view_totals[k_i] <= 1e-3:
                continue
            ov = ref_vis & (samples_w[k_i] > 0.05)
            if int(ov.sum()) < 200:
                continue
            src_ov = samples_col[k_i, ov].astype(np.float32)
            ref_ov = ref_col_f[ov]
            mid = (src_ov.mean(axis=1) > 25.0) & (src_ov.mean(axis=1) < 225.0) & (ref_ov.mean(axis=1) > 25.0)
            if int(mid.sum()) < 100:
                continue
            gain = np.median(ref_ov[mid], axis=0) / np.maximum(np.median(src_ov[mid], axis=0), 1.0)
            gain = np.clip(gain, 0.82, 1.22).astype(np.float32)
            vis_k = samples_w[k_i] > 0.0
            adj = np.clip(samples_col[k_i, vis_k].astype(np.float32) * gain[None, :], 0.0, 255.0)
            samples_col[k_i, vis_k] = np.round(adj).astype(np.uint8)

    # 2) Robustní měkká fúze přes pohledy
    w_sum = samples_w.sum(axis=0)
    filled = w_sum > 1e-5
    fused = np.zeros((n_tex, 3), dtype=np.float32)
    if filled.any():
        acc = np.zeros((int(filled.sum()), 3), dtype=np.float32)
        f_idx = np.flatnonzero(filled)
        for k_i in range(K):
            wk = samples_w[k_i, f_idx]
            nz = wk > 0.0
            if nz.any():
                acc[nz] += samples_col[k_i, f_idx[nz]].astype(np.float32) * wk[nz, None]
        base_col = acc / np.maximum(w_sum[f_idx, None], 1e-6)

        acc2 = np.zeros_like(base_col)
        w2_sum = np.zeros(len(f_idx), dtype=np.float32)
        sigma_col = 42.0
        for k_i in range(K):
            wk = samples_w[k_i, f_idx]
            nz = wk > 0.0
            if not nz.any():
                continue
            ck = samples_col[k_i, f_idx[nz]].astype(np.float32)
            diff = np.linalg.norm(ck - base_col[nz], axis=1)
            rob_w = 0.12 + 0.88 * np.exp(-0.5 * (diff / sigma_col) ** 2)
            we = wk[nz] * rob_w
            acc2[nz] += ck * we[:, None]
            w2_sum[nz] += we
        fused[f_idx] = np.clip(acc2 / np.maximum(w2_sum[:, None], 1e-6), 0.0, 255.0)

    tex_f = np.zeros((resolution, resolution, 3), dtype=np.float32)
    cov = np.zeros((resolution, resolution), dtype=bool)
    tex_f[ys[filled], xs[filled]] = fused[filled]
    cov[ys[filled], xs[filled]] = True

    atlas_mask = np.zeros((resolution, resolution), dtype=bool)
    atlas_mask[ys, xs] = True
    cov_pct = 100.0 * float(cov.sum()) / max(float(atlas_mask.sum()), 1.0)

    # 2b) Atlas-wide L1 SH delighting & specular despike before Voronoi/pull-push hole filling
    if delight and float(delight_strength) > 1e-4 and cov.any() and len(V_all) > 0:
        v_loc = (V_all[0] - rp_s[0].cpu().numpy()[None, :]) @ rr_s[0].cpu().numpy()
        vb0, vb1, vb2 = v_loc[T_v_body[:, 0]], v_loc[T_v_body[:, 1]], v_loc[T_v_body[:, 2]]
        fn_loc = np.cross(vb1 - vb0, vb2 - vb0)
        v_norm_loc = np.zeros_like(v_loc, dtype=np.float32)
        np.add.at(v_norm_loc, T_v_body[:, 0], fn_loc)
        np.add.at(v_norm_loc, T_v_body[:, 1], fn_loc)
        np.add.at(v_norm_loc, T_v_body[:, 2], fn_loc)
        v_norm_loc /= np.maximum(np.linalg.norm(v_norm_loc, axis=-1, keepdims=True), 1e-8)
        n_tex_loc = (
            bary[filled, 0:1] * v_norm_loc[tv_tex[filled, 0]]
            + bary[filled, 1:2] * v_norm_loc[tv_tex[filled, 1]]
            + bary[filled, 2:3] * v_norm_loc[tv_tex[filled, 2]]
        )
        n_tex_loc /= np.maximum(np.linalg.norm(n_tex_loc, axis=-1, keepdims=True), 1e-8)
        uv_normals = np.zeros((resolution, resolution, 3), dtype=np.float32)
        uv_normals[ys[filled], xs[filled]] = n_tex_loc
        tex_u8 = np.clip(np.round(tex_f), 0.0, 255.0).astype(np.uint8)
        tex_delit = delight_baked_albedo(tex_u8, cov, uv_normals=uv_normals, strength=float(delight_strength))
        tex_f[cov] = tex_delit[cov].astype(np.float32)

    # 3) Multi-scale pull-push doplnění děr + mip-safe dilatace za okraje UV ostrovů
    if cov.any():
        filled_f = fill_fn(tex_f, cov)
        tex = np.clip(np.round(filled_f), 0, 255).astype(np.uint8)
        smooth_b = cv2.bilateralFilter(tex, d=5, sigmaColor=16, sigmaSpace=4)
        tex = cv2.addWeighted(tex, 0.55, smooth_b, 0.45, 0)
        blur = cv2.GaussianBlur(tex, (0, 0), 1.0)
        sharp = cv2.addWeighted(tex, 1.22, blur, -0.22, 0)
        tex = np.where(cov[:, :, None], sharp, tex)
    else:
        tex = np.zeros((resolution, resolution, 3), dtype=np.uint8)

    return BodyBakeResult(texture_bgr=tex, coverage=cov, coverage_pct=round(cov_pct, 2), views_used=K)
