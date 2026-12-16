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
from avatar_one.sdk.fit.body_shape import extract_clean_silhouette, sanitize_body_shape
from avatar_one.sdk.nn.mesh import Mesh


def _pull_push_fill(img_f32: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Multi-scale pull-push pyramid hole filling for seamless UV atlas completion."""
    h, w, c = img_f32.shape
    if valid_mask.all() or not valid_mask.any():
        return img_f32.copy()

    # Build pyramid (pull phase)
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

    # Normalize coarsest level
    w_top = ws[-1]
    c_top = imgs[-1] / np.maximum(w_top[:, :, None], 1e-6)
    if (w_top <= 1e-6).any() and (w_top > 1e-6).any():
        med = np.median(c_top[w_top > 1e-6], axis=0)
        c_top[w_top <= 1e-6] = med

    # Push phase (upsample and blend into uncovered texels)
    cur = c_top
    for lvl in range(len(imgs) - 2, -1, -1):
        lh, lw = imgs[lvl].shape[:2]
        up = cv2.resize(cur, (lw, lh), interpolation=cv2.INTER_LINEAR)
        wl = ws[lvl]
        has_w = wl > 1e-4
        # Normalize valid texels at this level and smoothly blend partial border weights
        norm_c = np.where(has_w[:, :, None], imgs[lvl] / np.maximum(wl[:, :, None], 1e-6), up)
        alpha = np.clip(wl * 1.5, 0.0, 1.0)[:, :, None]
        cur = norm_c * alpha + up * (1.0 - alpha)
    return cur.astype(np.float32)


def generate_body_bump_map(texture_bgr: np.ndarray) -> np.ndarray:
    """Vygeneruje čistou 8-bitovou výškovou/bump mapu (kůže + struktura látky) z UV albeda pro OpenGL relief."""
    gray = cv2.cvtColor(texture_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Středně-vysokofrekvenční detail (šev látky, struktura vlasů, jemné rysy obličeje)
    low = cv2.GaussianBlur(gray, (0, 0), 3.0)
    high = gray - low
    # Jemný deterministický mikro-reliéf pórů kůže
    rng = np.random.default_rng(42)
    h, w = gray.shape[:2]
    micro = rng.normal(0.0, 0.018, size=(max(h // 2, 1), max(w // 2, 1))).astype(np.float32)
    micro = cv2.resize(micro, (w, h), interpolation=cv2.INTER_LINEAR)
    micro = cv2.GaussianBlur(micro, (3, 3), 0.7)
    bump = 0.5 + np.clip(high * 1.65 + micro, -0.45, 0.45)
    return np.clip(np.round(bump * 255.0), 0, 255).astype(np.uint8)


def _delight_bgr_sh1(bgr_f32: np.ndarray, normals: np.ndarray, weights: np.ndarray, strength: float = 0.55) -> np.ndarray:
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
    """Zapeče 1024×1024 (nebo 2048×2048) fotorealistickou UV texturu celého 3D těla z více pohledů videa.

    Používá per-view barevnou/expoziční normalizaci, měkkou Tukey robustní fúzi proti stínům/vlasům/pozadí,
    víceúrovňové pull-push doplnění nepokrytých oblastí a mip-safe dilataci UV ostrovů.
    """
    torch.set_num_threads(4)
    bone, girth = sanitize_body_shape(bone, girth)
    mesh, T_v, T_uv = _load_full_rig_and_uv(rig_path)
    ys, xs, tids, bary = _rasterize_uv_atlas(T_uv, resolution)
    tv_tex = T_v[tids]  # (N_tex, 3)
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

    # Kompaktní per-view buffery pro expoziční normalizaci a robustní fúzi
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
        zbuf = _render_zbuffer_camera(V_cam, T_v, fx, fy, cx, cy, W_im, H_im)
        mesh_hint = (zbuf < 1e5).astype(np.uint8) * 255
        gt_mask, _ = extract_clean_silhouette(bgr, hint_mask=mesh_hint)
        # Odstup od okraje masky popředí (chrání před napečením pozadí na hranách končetin!)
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

        # Bilineární vzorkování barvy z reálného videa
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

        # Potlačení bílého / světle šedého studiového pozadí a okrajového halo (nízká saturace + vysoký jas)
        c_min = col.min(axis=1)
        c_max = col.max(axis=1)
        is_bg_white = (c_min > 205.0) & ((c_max - c_min) < 28.0)
        keep = ~is_bg_white
        if not keep.any():
            continue
        idx_vis = idx_vis[keep]
        col = col[keep]

        # Hladká rampa od okraje viditelnosti (eliminuje tvrdé přechody švů)
        f_ramp = np.clip((facing[idx_vis] - 0.34) / 0.66, 0.0, 1.0)
        edge_w = np.clip((fg_dist[vi[idx_vis], ui[idx_vis]] - (min_fg_dist - 1.0)) / max(12.0, min_fg_dist * 2.0), 0.10, 1.0)
        w = (f_ramp ** 3.2) * edge_w

        # Per-view SH-1 de-lighting (odstraní směrové stíny na pažích/trupu před 3D stínováním)
        col = _delight_bgr_sh1(col, n_tri[tids[idx_vis]], w, strength=0.55)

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

    # 2) Robustní měkká fúze přes pohledy (potlačí tmavé šmouhy vlasů/stínů bez ostrých Voronoi švů)
    w_sum = samples_w.sum(axis=0)
    filled = w_sum > 1e-5
    fused = np.zeros((n_tex, 3), dtype=np.float32)
    if filled.any():
        # První průchod: hladký vážený průměr
        acc = np.zeros((int(filled.sum()), 3), dtype=np.float32)
        f_idx = np.flatnonzero(filled)
        for k_i in range(K):
            wk = samples_w[k_i, f_idx]
            nz = wk > 0.0
            if nz.any():
                acc[nz] += samples_col[k_i, f_idx[nz]].astype(np.float32) * wk[nz, None]
        base_col = acc / np.maximum(w_sum[f_idx, None], 1e-6)

        # Druhý průchod: měkké potlačení barevných outlierů (podlaha váhy 0.12 -> nulové ostré švy!)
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

    # 3) Multi-scale pull-push doplnění děr + mip-safe dilatace za okraje UV ostrovů (žádné tmavé švy v OpenGL!)
    if cov.any():
        filled_f = _pull_push_fill(tex_f, cov)
        tex = np.clip(np.round(filled_f), 0, 255).astype(np.uint8)
        # Jemný bilateral filter v oblastech pokrytých více pohledy (potlačí barevný šum, zachová hrany!)
        smooth_b = cv2.bilateralFilter(tex, d=5, sigmaColor=16, sigmaSpace=4)
        tex = cv2.addWeighted(tex, 0.55, smooth_b, 0.45, 0)
        # Jemné doostření na pokrytých texelech pro čisté rysy
        blur = cv2.GaussianBlur(tex, (0, 0), 1.0)
        sharp = cv2.addWeighted(tex, 1.22, blur, -0.22, 0)
        tex = np.where(cov[:, :, None], sharp, tex)
    else:
        tex = np.zeros((resolution, resolution, 3), dtype=np.uint8)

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
    bone, girth = sanitize_body_shape(bone, girth)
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

    # 3-bodové studiové osvětlení (teplé klíčové + chladné výplňové + konturový rim)
    key_light = np.array([-0.26, 0.46, 0.85], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.65, 0.24, 0.72], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_key = key_light + view_dir
    half_key /= np.linalg.norm(half_key)
    half_fill = fill_light + view_dir
    half_fill /= np.linalg.norm(half_fill)
    # Lineární barvy světel (BGR pořadí!)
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

        # Hladké vrcholové normály pro per-pixel Phong + SSS + Blinn-Phong stínování
        v_norm = np.zeros_like(Vt, dtype=np.float32)
        np.add.at(v_norm, T_v[:, 0], n_u)
        np.add.at(v_norm, T_v[:, 1], n_u)
        np.add.at(v_norm, T_v[:, 2], n_u)
        v_norm /= np.maximum(np.linalg.norm(v_norm, axis=-1, keepdims=True), 1e-8)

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

            # Per-pixel interpolace UV souřadnic + bilineární vzorkování v lineárním prostoru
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
            col_srgb = ((c00 * (1.0 - fx_t) + c10 * fx_t) * (1.0 - fy_t) + (c01 * (1.0 - fx_t) + c11 * fx_t) * fy_t) / 255.0
            albedo_lin = np.power(np.clip(col_srgb, 0.0, 1.0), 2.2)

            # Per-pixel interpolovaná normála
            n_p = (
                w0[:, None] * v_norm[tv_p[:, 0]]
                + w1[:, None] * v_norm[tv_p[:, 1]]
                + w2[:, None] * v_norm[tv_p[:, 2]]
            )
            n_p /= np.maximum(np.linalg.norm(n_p, axis=-1, keepdims=True), 1e-6)

            # Pre-integrated SSS wrap-diffuse + hemisphere IBL + Blinn-Phong specular + Fresnel rim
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
                albedo_lin * (amb + 0.80 * diff_k * key_tint_bgr[None, :] + 0.30 * sss_band * sss_tint_bgr[None, :] + 0.24 * diff_f * fill_tint_bgr[None, :])
                + (spec_k * key_tint_bgr[None, :] + spec_f * fill_tint_bgr[None, :] + rim) * (0.4 + 0.6 * fres)
            )
            mapped = _aces_tonemap(lit_lin * 0.96)
            out_srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2) * 255.0

            fg_img = studio.copy()
            fg_img[ys, xs] = np.clip(out_srgb, 0, 255).astype(np.uint8)
            # Jemný anti-aliasing siluety na hraně avatara proti studiovému pozadí
            fg_mask = (tri_id >= 0).astype(np.uint8) * 255
            edge_blur = cv2.GaussianBlur(fg_mask, (3, 3), 0.7).astype(np.float32) / 255.0
            edge_band = (edge_blur > 0.02) & (edge_blur < 0.98)
            studio[ys, xs] = fg_img[ys, xs]
            if edge_band.any():
                a = edge_blur[edge_band, None]
                fg_soft = cv2.GaussianBlur(fg_img, (3, 3), 0.6)
                studio[edge_band] = np.clip(
                    fg_soft[edge_band].astype(np.float32) * a + bg_studio[edge_band].astype(np.float32) * (1.0 - a),
                    0, 255,
                ).astype(np.uint8)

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
    bone, girth = sanitize_body_shape(bone, girth)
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
        Rp_all, Pp_all, _ = mesh.k.fk(rr_t, rp_t, q_t, H_t, bone=b_t)
        Rp_np = Rp_all.cpu().numpy()
        Pp_np = Pp_all.cpu().numpy()

    if M_view is None:
        M_view = np.diag([-1.0, 1.0, -1.0])
    V_v = np.einsum("ij,tvj->tvi", M_view, V_all).astype(np.float32)
    center_xz = V_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(V_v[:, :, 1]))
    V_v[:, :, 0] -= center_xz[0]
    V_v[:, :, 2] -= center_xz[1]
    V_v[:, :, 1] -= min_y

    # Volitelné živé přišití detailní 3D hlavy + 3D očí + rohovky + 3D vlasů (pokud existuje head_deformed.npz)
    bin_p = pathlib.Path(out_bin)
    ed_dir = bin_p.parent
    extra_layer_meta: dict = {}
    T_v_body = T_v
    T_uv_body = T_uv
    head_npz = ed_dir / "head_deformed.npz"
    tpl_npz = ed_dir / "head_template.npz"
    head_tex_p = ed_dir / "head_texture.png"
    head_bump_p = ed_dir / "head_texture_bump.png"
    if head_npz.is_file() and tpl_npz.is_file() and "head" in mesh.seg_names:
        try:
            from avatar_one.sdk.fit.head.graft import graft_head_to_body
            from avatar_one.sdk.fit.texture.preview_layers import (
                build_eye_and_cornea_meshes,
                build_hair_shell,
                generate_eye_iris_textures,
                generate_hair_textures,
                match_head_skin_to_body,
                write_head_expression_bin,
                write_ithm_v1,
            )

            hd = np.load(str(head_npz), allow_pickle=True)
            ht = np.load(str(tpl_npz), allow_pickle=True)
            Vh_raw = np.asarray(hd["positions"], dtype=np.float64)
            Fh_raw = np.asarray(hd["triangles"], dtype=np.int32)
            uv_h_raw = np.asarray(ht["uv"], dtype=np.float64) if "uv" in ht else None

            # Rest póza těla a kosti hlavy pro exaktní přišití v lokálním rámu kosti `head`
            h_seg = mesh.seg_names.index("head")
            eye1 = torch.eye(3, dtype=torch.float32)[None]
            z1 = torch.zeros((1, 3), dtype=torch.float32)
            H1 = torch.tensor([float(clip.height)], dtype=torch.float32)
            b1 = b_t[:1] if b_t is not None else None
            g1 = g_t[:1] if g_t is not None else None
            with torch.no_grad():
                V_rest = mesh.vertices(eye1, z1, mesh.q_rest[None], H1, bone=b1, girth=g1)[0].cpu().numpy()
                R_h0_all, P_h0_all, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1, bone=b1)
                R_h0 = R_h0_all[0, h_seg].cpu().numpy().astype(np.float64)
                P_h0 = P_h0_all[0, h_seg].cpu().numpy().astype(np.float64)

            gr = graft_head_to_body(
                V_rest, T_v, Vh_raw, Fh_raw, body_uv=T_uv, head_uv=uv_h_raw,
            )
            T_v_body = gr.body_triangles
            T_uv_body = gr.body_uv if gr.body_uv is not None else T_uv

            R_ht = Rp_np[:, h_seg, :, :].astype(np.float64)  # (T, 3, 3)
            P_ht = Pp_np[:, h_seg, :].astype(np.float64)     # (T, 3)
            n_seg = mesh.seg_names.index("neck") if "neck" in mesh.seg_names else h_seg
            R_n0 = R_h0_all[0, n_seg].cpu().numpy().astype(np.float64)
            P_n0 = P_h0_all[0, n_seg].cpu().numpy().astype(np.float64)
            R_nt = Rp_np[:, n_seg, :, :].astype(np.float64)
            P_nt = Pp_np[:, n_seg, :].astype(np.float64)

            # Exaktní zarovnání švu krku v každém snímku t + měkký blend neck->head přes spodní 5 cm krku!
            y_cut = float(gr.y_cut_m)
            body_rim_mask = (np.abs(V_rest[:, 1] - y_cut) < 0.020) & (
                np.hypot(V_rest[:, 0] - float(np.median(gr.head_positions[:, 0])),
                         V_rest[:, 2] - float(np.median(gr.head_positions[:, 2]))) < 0.11
            )
            head_rim_mask = np.abs(gr.head_positions[:, 1] - y_cut) < 0.020
            neck_delta_t = np.zeros((T, 3), dtype=np.float64)
            if int(body_rim_mask.sum()) >= 6 and int(head_rim_mask.sum()) >= 6:
                hr_loc = (gr.head_positions[head_rim_mask].astype(np.float64) - P_n0[None, :]) @ R_n0
                hr_w = np.einsum("tij,nj->tni", R_nt, hr_loc) + P_nt[:, None, :]
                body_rim_c = V_all[:, body_rim_mask, :].mean(axis=1).astype(np.float64)
                head_rim_c = hr_w.mean(axis=1)
                neck_delta_t = body_rim_c - head_rim_c

            def _anim_head_layer(V_rest_layer: np.ndarray, blend_neck: bool = False) -> np.ndarray:
                V_r = np.asarray(V_rest_layer, dtype=np.float64)
                vh_loc = (V_r - P_h0[None, :]) @ R_h0
                vh_w = np.einsum("tij,nj->tni", R_ht, vh_loc) + P_ht[:, None, :] + neck_delta_t[:, None, :]
                if blend_neck and n_seg != h_seg:
                    vn_loc = (V_r - P_n0[None, :]) @ R_n0
                    vn_w = np.einsum("tij,nj->tni", R_nt, vn_loc) + P_nt[:, None, :] + neck_delta_t[:, None, :]
                    t_b = np.clip((V_r[:, 1] - y_cut) / 0.055, 0.0, 1.0)
                    w_h = (t_b * t_b * (3.0 - 2.0 * t_b))[None, :, None]
                    v_w = w_h * vh_w + (1.0 - w_h) * vn_w
                else:
                    v_w = vh_w
                v_v = np.einsum("ij,tnj->tni", M_view, v_w).astype(np.float32)
                v_v[:, :, 0] -= center_xz[0]
                v_v[:, :, 2] -= center_xz[1]
                v_v[:, :, 1] -= min_y
                return v_v

            head_tex_use = head_tex_p
            if head_tex_p.is_file() and texture_path and pathlib.Path(texture_path).is_file():
                head_tex_use = match_head_skin_to_body(
                    head_tex_p, pathlib.Path(texture_path), ed_dir / "head_texture_matched.png", blend=0.65
                )
            if head_tex_use.is_file() and not head_bump_p.is_file():
                hb_bgr = cv2.imread(str(head_tex_use), cv2.IMREAD_COLOR)
                if hb_bgr is not None:
                    cv2.imwrite(str(head_bump_p), generate_body_bump_map(hb_bgr))

            # 1) Detailní 3D hlava (s plynulým skinningem krku neck->head + sjednoceným tónem pleti)
            head_bin = ed_dir / "preview_head.bin"
            V_head_seq = _anim_head_layer(gr.head_positions, blend_neck=True)
            uv_h_out = gr.head_uv if gr.head_uv is not None else np.zeros((len(gr.head_triangles), 3, 2), dtype=np.float32)
            write_ithm_v1(
                V_head_seq, gr.head_triangles, uv_h_out, head_bin,
                fps=float(clip.fps), texture_path=head_tex_use, bump_path=head_bump_p,
            )
            extra_layer_meta["head_mesh_bin"] = str(head_bin.resolve())

            # 1b) C2 Wendland mimické blendshapy (jaw, smile, brow, blink) pro živý 60fps OpenGL!
            # R_head_view[t] převádí delta vektor z rest prostoru hlavy přímo do pohledového OpenGL prostoru
            R_hv_seq = np.einsum("ij,tjk,kl->til", M_view, R_ht, R_h0.T).astype(np.float32)
            expr_bin = ed_dir / "preview_head_expr.bin"
            write_head_expression_bin(gr.head_positions, gr.head_triangles, uv_h_out, R_hv_seq, expr_bin)
            extra_layer_meta["head_expr_bin"] = str(expr_bin.resolve())

            # 2) 3D oční bulvy + 3) Mokrá rohovka (`Shading::Cornea`)
            (ev, et, euv), (cv_m, ct_m, cuv_m) = build_eye_and_cornea_meshes(gr.head_positions)
            eye_tex_p, eye_bump_p = generate_eye_iris_textures(ed_dir)
            eyes_bin = ed_dir / "preview_eyes.bin"
            write_ithm_v1(
                _anim_head_layer(ev), et, euv, eyes_bin,
                fps=float(clip.fps), texture_path=eye_tex_p, bump_path=eye_bump_p,
            )
            extra_layer_meta["eyes_mesh_bin"] = str(eyes_bin.resolve())

            cornea_bin = ed_dir / "preview_cornea.bin"
            write_ithm_v1(
                _anim_head_layer(cv_m), ct_m, cuv_m, cornea_bin,
                fps=float(clip.fps),
            )
            extra_layer_meta["cornea_mesh_bin"] = str(cornea_bin.resolve())

            # 4) 3D objemová skořepina vlasů
            hair_data = build_hair_shell(gr.head_positions, gr.head_triangles)
            if hair_data is not None:
                hv, ht_f, huv = hair_data
                hair_tex_p, hair_bump_p = generate_hair_textures(ed_dir, head_tex_path=head_tex_p)
                hair_bin = ed_dir / "preview_hair.bin"
                write_ithm_v1(
                    _anim_head_layer(hv), ht_f, huv, hair_bin,
                    fps=float(clip.fps), texture_path=hair_tex_p, bump_path=hair_bump_p,
                )
                extra_layer_meta["hair_mesh_bin"] = str(hair_bin.resolve())
        except Exception:
            T_v_body = T_v
            T_uv_body = T_uv
            extra_layer_meta = {}

    tex_resolved = str(pathlib.Path(texture_path).resolve()) if texture_path else ""
    bump_resolved = ""
    if texture_path and pathlib.Path(texture_path).is_file():
        tp = pathlib.Path(texture_path)
        bp = tp.with_name(tp.stem + "_bump.png")
        if not bp.is_file():
            tbgr = cv2.imread(str(tp), cv2.IMREAD_COLOR)
            if tbgr is not None:
                cv2.imwrite(str(bp), generate_body_bump_map(tbgr))
        if bp.is_file():
            bump_resolved = str(bp.resolve())

    from avatar_one.sdk.fit.texture.preview_layers import write_ithm_v1 as _write_body
    return _write_body(
        V_v, T_v_body, T_uv_body, bin_p,
        fps=float(clip.fps),
        texture_path=tex_resolved,
        bump_path=bump_resolved,
        extra_meta=extra_layer_meta,
    )
