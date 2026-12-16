"""Skutečné multi-view zapékání UV textury celého 3D těla (`base_rig.npz`) a 100 % námi generovaný 3D UV render libovolného pohybu.

Využívá plnou 20 191-vrcholovou DQS síť (`base_rig.npz`) s její nativní per-corner UV mapou (`uv: 80512 × 2`):
  1. `bake_body_texture(...)`: z více pohledů turnaround videa (zepředu, boky, zezadu) zapeče čistou
     UV texturu celého těla (`1024×1024` nebo `2048×2048`) se z-buffer viditelností, facing vahou `(-n_z)^2`
     a ochranou proti bílému pozadí přes `extract_clean_silhouette`.
  2. `render_textured_dqs_sequence(...)`: na téže 3D DQS síti s naší zapečenou UV texturou vyrenderuje
     JAKÝKOLI nový pohyb (`MotionClip/1` – např. chůze `001-walk`, `006-taichi`, gesta) z libovolného úhlu kamery,
     zcela bez použití pixelů ze zdrojového videa!
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
from avatar_one.sdk.nn.mesh import Mesh


@dataclass
class BodyBakeResult:
    """Výsledek zapékání UV textury celého 3D těla."""

    texture_bgr: np.ndarray     # (H, W, 3) uint8 BGR
    coverage: np.ndarray        # (H, W) bool
    coverage_pct: float
    views_used: int


def _load_full_rig_and_uv(rig_path: pathlib.Path | str) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Načte plný 20 191-vrcholový DQS `Mesh` a rozloží quady na trojúhelníky `(T_v, T_uv)`."""
    rp = pathlib.Path(rig_path)
    d = np.load(rp, allow_pickle=False)
    F_quad = np.asarray(d["F"], dtype=np.int32)                # (Q, 4)
    uv_quad = np.asarray(d["uv"], dtype=np.float32).reshape(-1, 4, 2)  # (Q, 4, 2)

    # Rozklad každého quadu [0,1,2,3] na 2 trojúhelníky [0,1,2] a [0,2,3] se shodným UV mapováním
    t1_v = F_quad[:, [0, 1, 2]]
    t2_v = F_quad[:, [0, 2, 3]]
    t1_uv = uv_quad[:, [0, 1, 2], :]
    t2_uv = uv_quad[:, [0, 2, 3], :]

    T_v = np.concatenate([t1_v, t2_v], axis=0)      # (M, 3)
    T_uv = np.concatenate([t1_uv, t2_uv], axis=0)   # (M, 3, 2)
    valid = T_v[:, 1] != T_v[:, 2]
    T_v = T_v[valid]
    T_uv = T_uv[valid]

    mesh = Mesh.from_rig(rp, coarse=False, device="cpu")
    return mesh, T_v, T_uv


def _rasterize_uv_atlas(T_uv: np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Předpočítá pro každý texel UV mapy `(res, res)` index trojúhelníku a barycentrické váhy."""
    M = len(T_uv)
    tri_id = np.full((res, res), -1, dtype=np.int32)

    # UV (u in [0,1], v in [0,1], v=1 nahoře -> y = (1 - v) * (res - 1))
    px = T_uv[:, :, 0] * (res - 1)
    py = (1.0 - T_uv[:, :, 1]) * (res - 1)

    for i in range(M):
        pts = np.round(np.stack([px[i], py[i]], axis=-1)).astype(np.int32)
        cv2.fillConvexPoly(tri_id, pts, int(i))

    ys, xs = np.where(tri_id >= 0)
    tids = tri_id[ys, xs]

    # Barycentrické souřadnice všech platných texelů vektorizovaně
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
    order = f_idx[np.argsort(-z_tri[f_idx])]  # odzadu dopředu -> přepisuje bližší hloubkou

    pts2d = np.stack([u, v], axis=-1)
    tri_pts = np.round(pts2d[T_v[order]]).astype(np.int32)
    zbuf = np.full((H, W), 1e6, dtype=np.float32)
    z_vals = z_tri[order]
    for k in range(len(order)):
        cv2.fillConvexPoly(zbuf, tri_pts[k], float(z_vals[k]))
    return zbuf


def bake_body_texture(
    rig_path: pathlib.Path | str,
    clip: MotionClip,
    cams: list[Camera],
    frames_bgr: list[np.ndarray],
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    resolution: int = 1024,
    n_views: int = 12,
) -> BodyBakeResult:
    """Zapeče 1024×1024 (nebo 2048×2048) UV texturu celého 3D těla z více pohledů videa."""
    torch.set_num_threads(4)
    mesh, T_v, T_uv = _load_full_rig_and_uv(rig_path)
    ys, xs, tids, bary = _rasterize_uv_atlas(T_uv, resolution)
    tv_tex = T_v[tids]  # (N_tex, 3)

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

    acc_col = np.zeros((len(ys), 3), dtype=np.float64)
    acc_w = np.zeros((len(ys),), dtype=np.float64)

    for k_i, t_idx in enumerate(sel):
        bgr = frames_bgr[t_idx]
        H_im, W_im = bgr.shape[:2]
        cam = cams[t_idx]
        sx = W_im / max(float(cam.width), 1.0)
        sy = H_im / max(float(cam.height), 1.0)
        fx, fy = float(cam.f) * sx, float(cam.f) * sy
        cx, cy = float(cam.cx) * sx, float(cam.cy) * sy

        V_cam = V_all[k_i] @ cam.R.T + cam.t
        zbuf = _render_zbuffer_camera(V_cam, T_v, fx, fy, cx, cy, W_im, H_im)
        mesh_hint = (zbuf < 1e5).astype(np.uint8) * 255
        gt_mask, _ = extract_clean_silhouette(bgr, hint_mask=mesh_hint)
        # Odstup od okraje masky popředí (chrání před napečením bílého pozadí na hranách!)
        fg_dist = cv2.distanceTransform((gt_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

        # Normály trojúhelníků v rámu kamery
        v0 = V_cam[T_v[:, 0]]
        v1 = V_cam[T_v[:, 1]]
        v2 = V_cam[T_v[:, 2]]
        n_tri = np.cross(v1 - v0, v2 - v0)
        n_tri = n_tri / np.maximum(np.linalg.norm(n_tri, axis=-1, keepdims=True), 1e-8)

        # 3D poloha a normála každého UV texelu
        p_tex = (
            bary[:, 0:1] * V_cam[tv_tex[:, 0]]
            + bary[:, 1:2] * V_cam[tv_tex[:, 1]]
            + bary[:, 2:3] * V_cam[tv_tex[:, 2]]
        )
        nz_tex = n_tri[tids, 2]
        facing = np.clip(-nz_tex, 0.0, 1.0)  # >0 = míří ke kameře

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
        # Přísná Z-buffer viditelnost + ochrana >= 6 px od okraje masky popředí (žádné bílé šmouhy na stehnech!)
        vis = (z_tex[idx_ok] <= zbuf[vi_ok, ui_ok] + 0.035) & (fg_dist[vi_ok, ui_ok] >= 6.0)
        idx_vis = idx_ok[vis]
        if len(idx_vis) == 0:
            continue

        # Vektorizované bilineární vzorkování barvy z reálného videa (bez limitu SHRT_MAX v cv2.remap)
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

        # Potlačení bílého pozadí (pokud by se přes z-buffer/siluetu dostal téměř čistě bílý pixel pozadí)
        is_bg_white = (col[:, 0] > 235.0) & (col[:, 1] > 235.0) & (col[:, 2] > 235.0)
        keep = ~is_bg_white
        if not keep.any():
            continue
        idx_vis = idx_vis[keep]
        col = col[keep]

        # Váha = ostrost pohledu (facing^4) * jistota uvnitř siluety
        edge_w = np.clip((fg_dist[vi[idx_vis], ui[idx_vis]] - 4.0) / 14.0, 0.15, 1.0)
        w = (facing[idx_vis] ** 4) * edge_w
        acc_col[idx_vis] += col.astype(np.float64) * w[:, None]
        acc_w[idx_vis] += w

    tex = np.zeros((resolution, resolution, 3), dtype=np.uint8)
    cov = np.zeros((resolution, resolution), dtype=bool)
    filled = acc_w > 1e-6
    tex[ys[filled], xs[filled]] = np.clip(acc_col[filled] / acc_w[filled, None], 0, 255).astype(np.uint8)
    cov[ys[filled], xs[filled]] = True

    atlas_mask = np.zeros((resolution, resolution), dtype=bool)
    atlas_mask[ys, xs] = True
    cov_pct = 100.0 * float(cov.sum()) / max(float(atlas_mask.sum()), 1.0)

    # Jemné dopnění nepokrytých švů/zákrytů pomocí inpaint (zůstává 100 % naše textura!)
    holes = (atlas_mask & (~cov)).astype(np.uint8) * 255
    if holes.any() and cov.any():
        # Nejdřív základní výplň průměrnou barvou kůže/těla do úplně prázdných oblastí a pak inpaint
        med_col = np.median(tex[cov], axis=0).astype(np.uint8)
        tex_fill = tex.copy()
        tex_fill[~cov] = med_col
        # Inpaint jen v blízkosti pokrytých texelů (do 25 px) pro plynulé přechody švů
        near_cov = cv2.dilate(cov.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        inpaint_mask = cv2.bitwise_and(holes, near_cov)
        if inpaint_mask.any():
            tex = cv2.inpaint(tex_fill, inpaint_mask, 5, cv2.INPAINT_TELEA)
        else:
            tex = tex_fill

    # Jemné doostření (unsharp mask) jen na pokrytých texelech pro ostřejší rysy obličeje, vlasů a látky
    if cov.any():
        blur = cv2.GaussianBlur(tex, (0, 0), 1.1)
        sharp = cv2.addWeighted(tex, 1.26, blur, -0.26, 0)
        tex = np.where(cov[:, :, None], sharp, tex)

    return BodyBakeResult(texture_bgr=tex, coverage=cov, coverage_pct=round(cov_pct, 2), views_used=K)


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
    mesh, T_v, T_uv = _load_full_rig_and_uv(rig_path)
    res_h, res_w = texture_bgr.shape[:2]

    T = clip.T
    q_t = torch.tensor(clip.q, dtype=torch.float32)
    rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None

    with torch.no_grad():
        V_all = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()

    # Převod do 3D pohledového rámu (+X doprava, +Y nahoru, +Z ke kameře)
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

    # Studiová kamera s automatickou rezervou pro šířku chůze (celá hlava, chodidla i celý krok v záběru)
    f = float(height) * 1.38
    cx, cy = width * 0.5, height * 0.52
    max_abs_x = float(np.nanmax(np.abs(V_v[:, :, 0]))) if V_v.size else 0.5
    max_z = float(np.nanmax(V_v[:, :, 2])) if V_v.size else 0.0
    cam_dist = max(3.75, max_z + max_abs_x * f / max(width * 0.43, 1.0))
    cam_y = 0.88

    # 3-bodové studiové osvětlení (klíčové + měkké výplňové + jemný konturový rim)
    key_light = np.array([-0.24, 0.44, 0.86], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.62, 0.22, 0.75], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)

    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for old in out_p.glob("t_*.jpg"):
        old.unlink(missing_ok=True)

    # Předpřipravené studiové pozadí s jemným vertikálním přechodem (BGR = chladná studiová modrošedá) + podlahová mřížka Y = 0
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_col = np.array([48, 36, 28], dtype=np.float32)
    bot_col = np.array([26, 20, 16], dtype=np.float32)
    bg_studio = np.broadcast_to(top_col * (1.0 - y_grad) + bot_col * y_grad, (height, width, 3)).astype(np.uint8).copy()
    grid_x = max(2.4, float(np.ceil(max_abs_x + 0.8)))
    for gz in np.linspace(-2.0, 2.0, 11):
        p1, p2 = np.array([-grid_x, 0.0, gz]), np.array([grid_x, 0.0, gz])
        z1, z2 = cam_dist - p1[2], cam_dist - p2[2]
        if z1 > 0.3 and z2 > 0.3:
            cv2.line(bg_studio, (int(cx + f * p1[0] / z1), int(cy - f * (p1[1] - cam_y) / z1)),
                     (int(cx + f * p2[0] / z2), int(cy - f * (p2[1] - cam_y) / z2)), (74, 58, 46), 1, cv2.LINE_AA)
    for gx in np.linspace(-grid_x, grid_x, 15):
        p1, p2 = np.array([gx, 0.0, -2.0]), np.array([gx, 0.0, 2.0])
        z1, z2 = cam_dist - p1[2], cam_dist - p2[2]
        if z1 > 0.3 and z2 > 0.3:
            cv2.line(bg_studio, (int(cx + f * p1[0] / z1), int(cy - f * (p1[1] - cam_y) / z1)),
                     (int(cx + f * p2[0] / z2), int(cy - f * (p2[1] - cam_y) / z2)), (74, 58, 46), 1, cv2.LINE_AA)

    paths: list[str] = []
    for t in range(T):
        Vt = V_v[t]
        studio = bg_studio.copy()

        # Měkký kontaktní stín na podlaze Y = 0 přímo pod těžištěm / chodidly avatara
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

        # Projekce vrcholů
        zc = np.maximum(cam_dist - Vt[:, 2], 0.25)
        u = (cx + f * Vt[:, 0] / zc).astype(np.float32)
        v = (cy - f * (Vt[:, 1] - cam_y) / zc).astype(np.float32)

        v0 = Vt[T_v[:, 0]]
        v1 = Vt[T_v[:, 1]]
        v2 = Vt[T_v[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_u = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)

        # Hladké vrcholové normály pro 3-bodové Gouraud stínování (nulové fazetky!)
        v_norm = np.zeros_like(Vt, dtype=np.float32)
        np.add.at(v_norm, T_v[:, 0], n_u)
        np.add.at(v_norm, T_v[:, 1], n_u)
        np.add.at(v_norm, T_v[:, 2], n_u)
        v_norm /= np.maximum(np.linalg.norm(v_norm, axis=-1, keepdims=True), 1e-8)
        diff_key = np.clip(v_norm @ key_light, 0.0, 1.0)
        diff_fill = np.clip(v_norm @ fill_light, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(v_norm[:, 2]), 0.0, 1.0), 2.6)
        v_shade = (0.38 + 0.54 * diff_key + 0.16 * diff_fill + 0.12 * rim).astype(np.float32)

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

            # Per-pixel interpolace UV souřadnic + bilineární vzorkování z naší zapečené UV textury
            uv_p = (
                w0[:, None] * T_uv[tids, 0, :]
                + w1[:, None] * T_uv[tids, 1, :]
                + w2[:, None] * T_uv[tids, 2, :]
            )
            tx = np.clip(uv_p[:, 0] * (res_w - 1), 0.0, res_w - 1.001)
            ty = np.clip((1.0 - uv_p[:, 1]) * (res_h - 1), 0.0, res_h - 1.001)
            tx0, ty0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
            fx_t, fy_t = (tx - tx0)[:, None], (ty - ty0)[:, None]
            c00 = texture_bgr[ty0, tx0].astype(np.float32)
            c10 = texture_bgr[ty0, tx0 + 1].astype(np.float32)
            c01 = texture_bgr[ty0 + 1, tx0].astype(np.float32)
            c11 = texture_bgr[ty0 + 1, tx0 + 1].astype(np.float32)
            col = (c00 * (1.0 - fx_t) + c10 * fx_t) * (1.0 - fy_t) + (c01 * (1.0 - fx_t) + c11 * fx_t) * fy_t

            # Hladké Gouraud 3D stínování
            sh_p = (w0 * v_shade[tv_p[:, 0]] + w1 * v_shade[tv_p[:, 1]] + w2 * v_shade[tv_p[:, 2]])[:, None]
            studio[ys, xs] = np.clip(col * sh_p, 0, 255).astype(np.uint8)

        cv2.rectangle(studio, (0, 0), (width, 28), (30, 22, 18), -1)
        cv2.putText(studio, f"3D UV Avatar (generated) | {label or clip.solver} | fr {int(clip.frames[t])}", (10, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 244, 232), 1, cv2.LINE_AA)
        out_f = out_p / f"t_{t:04d}.jpg"
        cv2.imwrite(str(out_f), studio, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        paths.append(str(out_f.resolve()))
    return paths


def export_preview_mesh_bin(
    rig_path: pathlib.Path | str,
    clip: MotionClip,
    out_bin: pathlib.Path | str,
    texture_path: pathlib.Path | str | None = None,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    M_view: np.ndarray | None = None,
) -> dict:
    """Vyexportuje 3D animovaný UV mesh v binárním formátu `ITHM` v1 pro přímý real-time OpenGL render v C++ editoru.

    Binární rozložení (`<4sIIII`, little-endian):
      - header (20 B): magic="ITHM", version=1, n_frames=T, n_verts=Nv, n_tris=Nt
      - F: uint32[Nt, 3] (indexy UV-unikátních vrcholů 0..Nv-1, připraveno pro glDrawElements)
      - UV: float32[Nv, 2] (u v [0,1], v v [0,1] s počátkem vlevo dole; v obrazu y = 1 - v)
      - V: float32[T, Nv, 3] (pozice v +X doprava, +Y nahoru, +Z ke kameře, podlaha Y=0)
      - N: float32[T, Nv, 3] (hladké jednotkové vrcholové normály pro 3-bodové osvětlení)
    """
    import json
    import struct

    torch.set_num_threads(4)
    mesh, T_v, T_uv = _load_full_rig_and_uv(rig_path)
    T = clip.T

    q_t = torch.tensor(clip.q, dtype=torch.float32)
    rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None

    with torch.no_grad():
        V_all = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()

    if M_view is None:
        M_view = np.diag([-1.0, 1.0, -1.0])
    V_v = np.einsum("ij,tvj->tvi", M_view, V_all).astype(np.float32)
    center_xz = V_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(V_v[:, :, 1]))
    V_v[:, :, 0] -= center_xz[0]
    V_v[:, :, 2] -= center_xz[1]
    V_v[:, :, 1] -= min_y

    # Hladké vrcholové normály na původní topologii (přes UV švy zůstává stínování 100 % plynulé)
    N_orig = np.zeros_like(V_v, dtype=np.float32)
    i0, i1, i2 = T_v[:, 0], T_v[:, 1], T_v[:, 2]
    for t in range(T):
        Vt = V_v[t]
        fn = np.cross(Vt[i1] - Vt[i0], Vt[i2] - Vt[i0])
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
        nt = np.zeros_like(Vt, dtype=np.float32)
        np.add.at(nt, i0, fn)
        np.add.at(nt, i1, fn)
        np.add.at(nt, i2, fn)
        nt /= np.maximum(np.linalg.norm(nt, axis=-1, keepdims=True), 1e-8)
        N_orig[t] = nt

    # Deduplikace (vertex_id, u_quant, v_quant) pro čisté OpenGL indexování bez trhání na UV švech
    flat_v = T_v.reshape(-1).astype(np.int64)
    flat_uv = T_uv.reshape(-1, 2).astype(np.float32)
    u_q = np.round(flat_uv[:, 0] * 10000.0).astype(np.int64)
    v_q = np.round(flat_uv[:, 1] * 10000.0).astype(np.int64)
    keys = (flat_v << 32) | ((u_q & 0xFFFF) << 16) | (v_q & 0xFFFF)
    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)

    orig_v_map = flat_v[first_idx]
    UV_gl = np.ascontiguousarray(flat_uv[first_idx], dtype=np.float32)
    F_gl = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
    V_gl = np.ascontiguousarray(V_v[:, orig_v_map, :], dtype=np.float32)
    N_gl = np.ascontiguousarray(N_orig[:, orig_v_map, :], dtype=np.float32)

    Nv = int(UV_gl.shape[0])
    Nt = int(F_gl.shape[0])

    bin_p = pathlib.Path(out_bin)
    bin_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_p.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as f:
        f.write(struct.pack("<4sIIII", b"ITHM", 1, int(T), Nv, Nt))
        F_gl.tofile(f)
        UV_gl.tofile(f)
        V_gl.tofile(f)
        N_gl.tofile(f)
    tmp_bin.replace(bin_p)

    meta = {
        "format": "ithaca-mesh/1",
        "mesh_bin": str(bin_p.resolve()),
        "texture_file": str(pathlib.Path(texture_path).resolve()) if texture_path else "",
        "n_frames": int(T),
        "n_verts": Nv,
        "n_tris": Nt,
        "fps": float(clip.fps),
        "uv_origin": "bottom_left",
        "coord_frame": "+X right, +Y up, +Z camera, floor Y=0",
    }
    meta_p = bin_p.with_suffix(".json")
    tmp_meta = bin_p.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_p)
    return meta
