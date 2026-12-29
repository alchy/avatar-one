"""L/R symetrická disambiguace končetin pomocí Z-bufferovaného 2D toku DQS meshe a video DIS toku.

Řeší záměny levé/pravé nohy a levé/pravé ruky při bočním pohledu a křížení končetin:
- V `human-rig.json` (i `human-ragdoll.json`) jsou osy `_l` / `_r` zrcadleny, takže L↔R prohození je čistá permutace DOF.
- Vektorizovaný NumPy Z-buffer rasterizuje přesný analytický 2D posun `F_mesh = proj(V_{t+dt}) - proj(V_t)`
  všech předních trojúhelníků (včetně korektní okluze přední končetinou i trupem).
- Porovnává hypotézy `keep` vs `swap` nezávisle pro nohy a ruce proti video DIS optickému toku
  (s forward-backward konzistencí, trupově-relativním směrem a fotometrickým warpem).
- Přísné zero-regression pojistky zaručují nulový zásah na jednoznačných čelních či statických záběrech.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin


_LEG_DOF_BASES: tuple[str, ...] = (
    "hip_flexion",
    "hip_abduction",
    "hip_int_rotation",
    "knee_flexion",
    "ankle_dorsiflexion",
    "ankle_inversion",
)

_ARM_DOF_BASES: tuple[str, ...] = (
    "sternoclavicular_elevation",
    "sternoclavicular_protraction",
    "shoulder_flexion",
    "shoulder_abduction",
    "shoulder_int_rotation",
    "elbow_flexion",
    "elbow_pronation",
    "wrist_flexion",
    "wrist_radial_dev",
)

_LEG_KP_BASES: tuple[str, ...] = ("hip", "knee", "ankle", "heel", "toe")
_ARM_KP_BASES: tuple[str, ...] = ("shoulder", "elbow", "wrist", "hand_tip")

# Sekce v `sdk/nn/mesh.py`: 0=hlava, 1=trup, 2/4=arm_l, 3/5=arm_r, 6/8=leg_l, 7/9=leg_r
_GROUP_TORSO = 1
_GROUP_ARMS = 2
_GROUP_LEGS = 3


def swap_limb_dofs(q: np.ndarray, kin: Kin, group: str) -> np.ndarray:
    """Čistá L↔R permutace DOF pro `'legs'` nebo `'arms'` (sign = +1, 100 % uvnitř ROM)."""
    q_sw = np.asarray(q, dtype=np.float32).copy()
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    bases = _LEG_DOF_BASES if group == "legs" else _ARM_DOF_BASES
    for base in bases:
        il = dix.get(f"{base}_l")
        ir = dix.get(f"{base}_r")
        if il is not None and ir is not None:
            q_sw[..., il], q_sw[..., ir] = q[..., ir].copy(), q[..., il].copy()
    return q_sw


def swap_limb_keypoints(arr: np.ndarray, kin: Kin, group: str) -> np.ndarray:
    """Prohodí L↔R klíčové body v `uv_obs (T,K,2)` nebo `w_obs (T,K)`."""
    out = np.asarray(arr).copy()
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}
    bases = _LEG_KP_BASES if group == "legs" else _ARM_KP_BASES
    for base in bases:
        il = ix.get(f"{base}_l")
        ir = ix.get(f"{base}_r")
        if il is not None and ir is not None:
            out[:, il], out[:, ir] = arr[:, ir].copy(), arr[:, il].copy()
    return out


def _triangle_groups(mesh) -> np.ndarray:
    """Klasifikuje trojúhelníky `mesh.T` na 0=other, 1=torso, 2=arms, 3=legs (striktně všechny 3 vrcholy)."""
    T_np = mesh.T.cpu().numpy() if hasattr(mesh.T, "cpu") else np.asarray(mesh.T)
    vsec = mesh.vsec.cpu().numpy() if hasattr(mesh.vsec, "cpu") else np.asarray(mesh.vsec)
    s0, s1, s2 = vsec[T_np[:, 0]], vsec[T_np[:, 1]], vsec[T_np[:, 2]]
    grp = np.zeros(len(T_np), dtype=np.uint8)
    is_torso = (s0 == 1) & (s1 == 1) & (s2 == 1)
    is_arm = np.isin(s0, (2, 3, 4, 5)) & np.isin(s1, (2, 3, 4, 5)) & np.isin(s2, (2, 3, 4, 5))
    is_leg = np.isin(s0, (6, 7, 8, 9)) & np.isin(s1, (6, 7, 8, 9)) & np.isin(s2, (6, 7, 8, 9))
    grp[is_torso] = _GROUP_TORSO
    grp[is_arm] = _GROUP_ARMS
    grp[is_leg] = _GROUP_LEGS
    return grp


def rasterize_mesh_flow(
    V0: np.ndarray,
    V1: np.ndarray,
    faces: np.ndarray,
    tri_groups: np.ndarray,
    fx0: float,
    cx0: float,
    cy0: float,
    fx1: float,
    cx1: float,
    cy1: float,
    scale: float,
    W: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vektorizovaný NumPy Z-buffer: vrací `(flow_hw2 (H,W,2), group_hw (H,W))` bez Python loopu přes trojúhelníky."""
    flow_out = np.zeros((H, W, 2), dtype=np.float32)
    grp_out = np.zeros((H, W), dtype=np.uint8)

    z0 = np.maximum(V0[:, 2], 1e-4)
    z1 = np.maximum(V1[:, 2], 1e-4)
    u0 = (fx0 * V0[:, 0] / z0 + cx0) * scale
    v0 = (fx0 * V0[:, 1] / z0 + cy0) * scale
    u1 = (fx1 * V1[:, 0] / z1 + cx1) * scale
    v1 = (fx1 * V1[:, 1] / z1 + cy1) * scale
    du_v = (u1 - u0).astype(np.float32)
    dv_v = (v1 - v0).astype(np.float32)

    # Přední trojúhelníky (n_z < 0 v OpenCV kameře, všechny z > 0.15)
    p0 = V0[faces[:, 0]]
    p1 = V0[faces[:, 1]]
    p2 = V0[faces[:, 2]]
    nz = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    z_tri_min = np.minimum(np.minimum(p0[:, 2], p1[:, 2]), p2[:, 2])

    x0, y0 = u0[faces[:, 0]], v0[faces[:, 0]]
    x1, y1 = u0[faces[:, 1]], v0[faces[:, 1]]
    x2, y2 = u0[faces[:, 2]], v0[faces[:, 2]]

    xmin = np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32)
    xmax = np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32)
    ymin = np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32)
    ymax = np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32)

    vis = (nz < 0.0) & (z_tri_min > 0.15) & (xmax >= 0) & (xmin < W) & (ymax >= 0) & (ymin < H)
    idx = np.nonzero(vis)[0]
    if len(idx) == 0:
        return flow_out, grp_out

    xmin = np.clip(xmin[idx], 0, W - 1)
    xmax = np.clip(xmax[idx], 0, W - 1)
    ymin = np.clip(ymin[idx], 0, H - 1)
    ymax = np.clip(ymax[idx], 0, H - 1)
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    area = bw * bh
    # Omezit extrémně velké degenerované trojúhelníky
    ok_a = (area > 0) & (area <= 4096)
    if not ok_a.any():
        return flow_out, grp_out
    idx = idx[ok_a]
    xmin, ymin, bw, bh, area = xmin[ok_a], ymin[ok_a], bw[ok_a], bh[ok_a], area[ok_a]

    total_px = int(area.sum())
    if total_px <= 0:
        return flow_out, grp_out

    # Vektorizované rozbalení AABB bez Python smyčky
    tri_rep = np.repeat(np.arange(len(idx), dtype=np.int32), area)
    starts = np.cumsum(area) - area
    local = np.arange(total_px, dtype=np.int32) - np.repeat(starts, area)
    bw_rep = bw[tri_rep]
    px = xmin[tri_rep] + (local % bw_rep)
    py = ymin[tri_rep] + (local // bw_rep)

    f_sel = faces[idx]
    ax, ay = u0[f_sel[:, 0]][tri_rep], v0[f_sel[:, 0]][tri_rep]
    bx, by = u0[f_sel[:, 1]][tri_rep], v0[f_sel[:, 1]][tri_rep]
    cx_, cy_ = u0[f_sel[:, 2]][tri_rep], v0[f_sel[:, 2]][tri_rep]

    denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
    valid_d = np.abs(denom) > 1e-5
    inv_d = np.where(valid_d, 1.0 / np.where(valid_d, denom, 1.0), 0.0)
    pxf = px.astype(np.float32) + 0.5
    pyf = py.astype(np.float32) + 0.5
    w0 = ((by - cy_) * (pxf - cx_) + (cx_ - bx) * (pyf - cy_)) * inv_d
    w1 = ((cy_ - ay) * (pxf - cx_) + (ax - cx_) * (pyf - cy_)) * inv_d
    w2 = 1.0 - w0 - w1

    inside = valid_d & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        return flow_out, grp_out

    tri_in = tri_rep[inside]
    px_in = px[inside]
    py_in = py[inside]
    w0_in, w1_in, w2_in = w0[inside], w1[inside], w2[inside]

    f_in = f_sel[tri_in]
    z_px = w0_in * z0[f_in[:, 0]] + w1_in * z0[f_in[:, 1]] + w2_in * z0[f_in[:, 2]]
    flat = py_in.astype(np.int64) * W + px_in.astype(np.int64)

    order = np.lexsort((z_px, flat))
    flat_s = flat[order]
    keep = np.empty(len(flat_s), dtype=bool)
    keep[0] = True
    keep[1:] = flat_s[1:] != flat_s[:-1]
    win = order[keep]

    f_w = f_in[win]
    w0_w, w1_w, w2_w = w0_in[win], w1_in[win], w2_in[win]
    du_px = w0_w * du_v[f_w[:, 0]] + w1_w * du_v[f_w[:, 1]] + w2_w * du_v[f_w[:, 2]]
    dv_px = w0_w * dv_v[f_w[:, 0]] + w1_w * dv_v[f_w[:, 1]] + w2_w * dv_v[f_w[:, 2]]

    py_w, px_w = py_in[win], px_in[win]
    flow_out[py_w, px_w, 0] = du_px
    flow_out[py_w, px_w, 1] = dv_px
    grp_out[py_w, px_w] = tri_groups[idx[tri_in[win]]]
    return flow_out, grp_out


def _check_ambiguity(
    kp3d: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    ix: dict[str, int],
    hpx: float,
    group: str,
) -> tuple[bool, float]:
    """Rozliší jednoznačný čelní pohled (skip = zero-regression) od bočního / křížícího se pohledu."""
    ih_l, ih_r = ix.get("hip_l"), ix.get("hip_r")
    is_l, is_r = ix.get("shoulder_l"), ix.get("shoulder_r")
    ratios: list[np.ndarray] = []
    if ih_l is not None and ih_r is not None:
        u = kp3d[:, ih_r] - kp3d[:, ih_l]
        ratios.append(np.abs(u[:, 0]) / (np.hypot(u[:, 0], u[:, 2]) + 1e-6))
    if is_l is not None and is_r is not None:
        u = kp3d[:, is_r] - kp3d[:, is_l]
        ratios.append(np.abs(u[:, 0]) / (np.hypot(u[:, 0], u[:, 2]) + 1e-6))
    frontal_ratio = float(np.median(np.concatenate(ratios))) if ratios else 0.0

    # Kontrola křížení / blízkosti končetin v 2D obrazu
    k_l = ix.get("ankle_l" if group == "legs" else "wrist_l")
    k_r = ix.get("ankle_r" if group == "legs" else "wrist_r")
    crossing_frac = 0.0
    sign_flip = False
    if k_l is not None and k_r is not None:
        vis = (w_obs[:, k_l] > 0.3) & (w_obs[:, k_r] > 0.3)
        if vis.sum() >= 3:
            dx = uv_obs[vis, k_r, 0] - uv_obs[vis, k_l, 0]
            crossing_frac = float((np.abs(dx) < 0.06 * max(hpx, 50.0)).mean())
            sign_flip = bool((dx.min() < -0.02 * hpx) and (dx.max() > 0.02 * hpx))

    if frontal_ratio > 0.80:
        return False, frontal_ratio
    if group == "arms":
        ambiguous = (frontal_ratio <= 0.65) or (crossing_frac >= 0.30)
    else:
        ambiguous = (frontal_ratio <= 0.65) or (crossing_frac >= 0.15) or sign_flip
    return ambiguous, frontal_ratio


def _read_video_pair_data(
    video_path: str | os.PathLike,
    frame_pairs: list[tuple[int, int]],
    max_width: int = 360,
) -> tuple[dict[tuple[int, int], dict[str, np.ndarray]], float, int, int]:
    """Načte vybrané páry snímků z videa a spočítá DIS forward+backward tok + gradientní váhu."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}, 1.0, 0, 0

    needed = sorted({f for pair in frame_pairs for f in pair})
    raw_bgr: dict[int, np.ndarray] = {}
    W, H, scale = 0, 0, 1.0
    for fidx in needed:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(fidx)))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        if W == 0:
            sh, sw = bgr.shape[:2]
            scale = min(1.0, float(max_width) / max(float(sw), 1.0))
            W = max(120, int(round(sw * scale)))
            H = max(90, int(round(sh * scale)))
        raw_bgr[fidx] = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    cap.release()

    if W == 0 or not raw_bgr:
        return {}, 1.0, 0, 0

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for f0, f1 in frame_pairs:
        if f0 not in raw_bgr or f1 not in raw_bgr:
            continue
        im0 = raw_bgr[f0]
        im1 = raw_bgr[f1]
        g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
        fwd = dis.calc(g0, g1, None).astype(np.float32)
        bwd = dis.calc(g1, g0, None).astype(np.float32)

        # Forward-backward konzistence DIS (odfiltruje okludované hrany a rozmazání)
        mx = np.clip(xx + fwd[..., 0], 0.0, float(W - 1))
        my = np.clip(yy + fwd[..., 1], 0.0, float(H - 1))
        bwd_w = cv2.remap(bwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.hypot(fwd[..., 0] + bwd_w[..., 0], fwd[..., 1] + bwd_w[..., 1])
        fwd_mag = np.hypot(fwd[..., 0], fwd[..., 1])
        fb_ok = fb_err <= np.maximum(1.5, 0.25 * fwd_mag)

        # Texturová váha z lokálního gradientu
        gx = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3) / 255.0
        gy = cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3) / 255.0
        gmag = np.hypot(gx, gy)
        w_tex = np.clip((gmag - 0.025) / 0.15, 0.10, 1.0).astype(np.float32)

        out[(f0, f1)] = {
            "im0": im0.astype(np.float32) / 255.0,
            "im1": im1.astype(np.float32) / 255.0,
            "fwd": fwd,
            "fb_ok": fb_ok,
            "w_tex": w_tex,
        }
    return out, scale, W, H


def _score_pair_hypotheses(
    F_a: np.ndarray,
    G_a: np.ndarray,
    F_b: np.ndarray,
    G_b: np.ndarray,
    pair_data: dict[str, np.ndarray],
    target_grp: int,
    hpx_work: float,
    fg_mask: np.ndarray | None = None,
) -> tuple[float, float, int, float, float]:
    """Spočítá `(S_a, S_b, n_px, iou_a, iou_b)` na rozlišovacích pixelech končetin."""
    import cv2

    H, W = G_a.shape
    m_a = G_a == target_grp
    m_b = G_b == target_grp
    union_limb = m_a | m_b
    if not union_limb.any():
        return 0.0, 0.0, 0, 0.0, 0.0

    # Vyloučit úzký okraj obrazu (3 %) proti ořezovým artefaktům
    by = max(2, int(round(0.03 * H)))
    bx = max(2, int(round(0.03 * W)))
    interior = np.zeros((H, W), dtype=bool)
    interior[by:H - by, bx:W - bx] = True

    diff_mag = np.hypot(F_a[..., 0] - F_b[..., 0], F_a[..., 1] - F_b[..., 1])
    valid = union_limb & interior & pair_data["fb_ok"] & (diff_mag >= 0.5)

    iou_a, iou_b = 0.0, 0.0
    if fg_mask is not None:
        m_fg = fg_mask > 0
        if m_fg.shape != (H, W):
            m_fg = cv2.resize(m_fg.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        ker = np.ones((3, 3), dtype=np.uint8)
        m_erode = cv2.erode(m_fg.astype(np.uint8) * 255, ker, iterations=1) > 0
        if int((valid & m_erode).sum()) >= 60:
            valid = valid & m_erode
        elif int((valid & m_fg).sum()) >= 40:
            valid = valid & m_fg
        sil_a = G_a > 0
        sil_b = G_b > 0
        ua = int(np.logical_or(sil_a, m_fg).sum())
        ub = int(np.logical_or(sil_b, m_fg).sum())
        iou_a = float(np.logical_and(sil_a, m_fg).sum()) / ua if ua > 0 else 0.0
        iou_b = float(np.logical_and(sil_b, m_fg).sum()) / ub if ub > 0 else 0.0

    n_px = int(valid.sum())
    if n_px < 40:
        return 0.0, 0.0, n_px, iou_a, iou_b

    F_vid = pair_data["fwd"]
    w = pair_data["w_tex"][valid]
    w_sum = float(w.sum()) + 1e-6

    # Mediánový tok trupu pro kamerově-invariantní kosinový člen
    torso_m = (G_a == _GROUP_TORSO) & pair_data["fb_ok"]
    if torso_m.sum() >= 20:
        ft_vid = np.median(F_vid[torso_m], axis=0)
        ft_a = np.median(F_a[torso_m], axis=0)
        ft_b = np.median(F_b[torso_m], axis=0)
    else:
        ft_vid = np.zeros(2, dtype=np.float32)
        ft_a = np.zeros(2, dtype=np.float32)
        ft_b = np.zeros(2, dtype=np.float32)

    v_ref = max(float(np.percentile(diff_mag[valid], 75)), 0.005 * max(hpx_work, 40.0), 0.75)
    v_vid_rel = F_vid[valid] - ft_vid[None, :]
    v_vid_mag = np.hypot(v_vid_rel[:, 0], v_vid_rel[:, 1])
    v_med = float(np.median(v_vid_mag))

    im0 = pair_data["im0"]
    im1 = pair_data["im1"]
    sigma_fg = float(np.std(im0[valid])) + 1e-3
    yy, xx = np.nonzero(valid)
    xxf = xx.astype(np.float32)
    yyf = yy.astype(np.float32)

    def _eval_one(F_h: np.ndarray, ft_h: np.ndarray) -> float:
        fh = F_h[valid]
        err = np.hypot(fh[:, 0] - F_vid[valid, 0], fh[:, 1] - F_vid[valid, 1]) / v_ref
        huber = np.where(err < 1.0, 0.5 * err * err, err - 0.5)
        e_mag = float((w * huber).sum()) / w_sum

        fh_rel = fh - ft_h[None, :]
        fh_mag = np.hypot(fh_rel[:, 0], fh_rel[:, 1])
        active_dir = (v_vid_mag > 0.5) & (fh_mag > 0.5)
        if active_dir.any():
            cos_sim = (fh_rel[active_dir, 0] * v_vid_rel[active_dir, 0] + fh_rel[active_dir, 1] * v_vid_rel[active_dir, 1]) / (
                fh_mag[active_dir] * v_vid_mag[active_dir] + 1e-6
            )
            e_dir = float((w[active_dir] * (1.0 - np.clip(cos_sim, -1.0, 1.0))).sum()) / (float(w[active_dir].sum()) + 1e-6)
        else:
            e_dir = 0.0
        e_flow = 0.65 * e_mag + 0.35 * e_dir

        # Fotometrický warp error I_0(x) vs I_1(x + F_h(x))
        wx = np.clip(xxf + fh[:, 0], 0.0, float(W - 1))
        wy = np.clip(yyf + fh[:, 1], 0.0, float(H - 1))
        x0i = np.floor(wx).astype(np.int32)
        y0i = np.floor(wy).astype(np.int32)
        x1i = np.minimum(x0i + 1, W - 1)
        y1i = np.minimum(y0i + 1, H - 1)
        fxw = (wx - x0i)[:, None]
        fyw = (wy - y0i)[:, None]
        c1 = (
            (1.0 - fxw) * (1.0 - fyw) * im1[y0i, x0i]
            + fxw * (1.0 - fyw) * im1[y0i, x1i]
            + (1.0 - fxw) * fyw * im1[y1i, x0i]
            + fxw * fyw * im1[y1i, x1i]
        )
        e_photo = float((w * np.abs(im0[yy, xx] - c1).mean(axis=-1)).sum()) / (w_sum * sigma_fg)
        if v_med > 2.5:
            return 0.75 * e_flow + 0.25 * e_photo
        return 0.45 * e_flow + 0.55 * e_photo

    return _eval_one(F_a, ft_a), _eval_one(F_b, ft_b), n_px, iou_a, iou_b


def disambiguate_lr_by_flow(
    q_in: np.ndarray,
    R_in: np.ndarray,
    pel_in: np.ndarray,
    bone: np.ndarray,
    girth: np.ndarray,
    frames: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    kin: Kin,
    mesh,
    *,
    video_path: str | os.PathLike | None = None,
    pair_cache: dict[tuple[int, int], dict[str, np.ndarray]] | None = None,
    pair_scale: float = 1.0,
    pair_W: int = 0,
    pair_H: int = 0,
    masks: dict[int, np.ndarray] | None = None,
    cp_model: np.ndarray | None = None,
    fps: float = 30.0,
    H: float = 1.70,
    max_pairs: int = 12,
    min_margin: float = 0.15,
    min_abs_gain: float = 0.05,
    min_agree_frac: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Nezávislá sekvenční L/R disambiguace nohou a rukou přes Z-bufferovaný 2D tok meshe vs video DIS tok.

    Vrací `(q_out, uv_out, w_out, cp_out, info)`. Zero-regression: při nejasném signálu vrací původní data.
    """
    q_cur = np.asarray(q_in, dtype=np.float32).copy()
    uv_cur = np.asarray(uv_obs, dtype=np.float32).copy()
    w_cur = np.asarray(w_obs, dtype=np.float32).copy()
    cp_cur = None if cp_model is None else np.asarray(cp_model, dtype=np.float32).copy()

    T = len(q_cur)
    info: dict[str, Any] = {
        "status": "skipped",
        "reason": "no_video_or_mesh",
        "swapped_legs": False,
        "swapped_arms": False,
    }
    if T < 4 or mesh is None or (pair_cache is None and (not video_path or not pathlib.Path(video_path).is_file())):
        return q_cur, uv_cur, w_cur, cp_cur, info

    dev = kin.offset.device
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}
    with torch.no_grad():
        qt = torch.as_tensor(q_cur, dtype=torch.float32, device=dev)
        Rt = torch.as_tensor(R_in, dtype=torch.float32, device=dev)
        pt = torch.as_tensor(pel_in, dtype=torch.float32, device=dev)
        bt = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
        Hh = torch.full((T,), float(H), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(Rt, kin.pelvis_to_root(Rt, pt, Hh), qt, Hh, bt)
        kp3d = kin.keypoints(Rw, Pw, sf, Hh).cpu().numpy()

    ys = np.where(w_cur > 0.3, uv_cur[..., 1], np.nan)
    hpx_med = float(np.nanmedian(np.nanmax(ys, axis=1) - np.nanmin(ys, axis=1))) if np.isfinite(ys).any() else 300.0
    hpx_med = max(hpx_med, 60.0)

    # Kontrola ambiguity pro nohy i ruce
    amb_legs, fr_legs = _check_ambiguity(kp3d, uv_cur, w_cur, ix, hpx_med, "legs")
    amb_arms, fr_arms = _check_ambiguity(kp3d, uv_cur, w_cur, ix, hpx_med, "arms")
    # Oříznutý záběr bez viditelné dolní části těla → nohy netestovat
    leg_kps = [ix[k] for k in ("knee_l", "knee_r", "ankle_l", "ankle_r") if k in ix]
    if leg_kps and float((w_cur[:, leg_kps] > 0.35).mean()) < 0.45:
        amb_legs = False

    if not amb_legs and not amb_arms:
        info["reason"] = "unambiguous_frontal"
        info["frontal_ratio"] = round(min(fr_legs, fr_arms), 3)
        return q_cur, uv_cur, w_cur, cp_cur, info

    # Výběr aktivních párů (t, t+dt) podle pohybu končetin
    dt = max(1, int(round(float(fps) / 30.0)))
    cand_t = list(range(0, T - dt))
    if not cand_t:
        info["reason"] = "too_short"
        return q_cur, uv_cur, w_cur, cp_cur, info

    act_kps = [ix[k] for k in ("ankle_l", "ankle_r", "wrist_l", "wrist_r") if k in ix]
    scores_t = []
    for t in cand_t:
        if act_kps:
            dv = np.linalg.norm(kp3d[t + dt, act_kps] - kp3d[t, act_kps], axis=-1)
            scores_t.append(float(np.max(dv)))
        else:
            scores_t.append(1.0)
    order_t = np.argsort(scores_t)[::-1]
    sel_t: list[int] = []
    for i_ord in order_t:
        t = cand_t[int(i_ord)]
        if all(abs(t - prev_t) >= max(2, dt) for prev_t in sel_t):
            sel_t.append(t)
            if len(sel_t) >= int(max_pairs):
                break
    sel_t.sort()
    if len(sel_t) < 2:
        info["reason"] = "insufficient_motion_pairs"
        return q_cur, uv_cur, w_cur, cp_cur, info

    frame_pairs = [(int(frames[t]), int(frames[t + dt])) for t in sel_t]
    if pair_cache is None:
        pair_data_map, sc_w, W, H_img = _read_video_pair_data(video_path, frame_pairs, max_width=360)
    else:
        pair_data_map, sc_w, W, H_img = pair_cache, float(pair_scale), int(pair_W), int(pair_H)

    if not pair_data_map or W <= 0 or H_img <= 0:
        info["reason"] = "video_read_failed"
        return q_cur, uv_cur, w_cur, cp_cur, info

    faces_np = mesh.T.cpu().numpy() if hasattr(mesh.T, "cpu") else np.asarray(mesh.T)
    tri_grp = _triangle_groups(mesh)
    hpx_work = hpx_med * sc_w

    def _verts_for(q_arr: np.ndarray, idx_list: list[int]) -> np.ndarray:
        n_v = len(idx_list)
        with torch.no_grad():
            qv = torch.as_tensor(q_arr[idx_list], dtype=torch.float32, device=dev)
            Rv = torch.as_tensor(R_in[idx_list], dtype=torch.float32, device=dev)
            pv = torch.as_tensor(pel_in[idx_list], dtype=torch.float32, device=dev)
            bv = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(n_v, -1)
            gv = torch.as_tensor(girth, dtype=torch.float32, device=dev)[None].expand(n_v, -1)
            Hv = torch.full((n_v,), float(H), dtype=torch.float32, device=dev)
            return mesh.vertices(Rv, mesh.k.pelvis_to_root(Rv, pv, Hv), qv, Hv, bone=bv, girth=gv).cpu().numpy()

    idx_needed = sorted({t for t in sel_t} | {t + dt for t in sel_t})
    idx_pos = {t: i for i, t in enumerate(idx_needed)}

    group_results: dict[str, Any] = {}
    for group, is_amb, target_grp in (("legs", amb_legs, _GROUP_LEGS), ("arms", amb_arms, _GROUP_ARMS)):
        if not is_amb:
            group_results[group] = {"status": "skipped", "reason": "frontal_or_cropped"}
            continue
        q_sw = swap_limb_dofs(q_cur, kin, group)
        V_a = _verts_for(q_cur, idx_needed)
        V_b = _verts_for(q_sw, idx_needed)

        s_a_list, s_b_list, iou_a_list, iou_b_list = [], [], [], []
        for t in sel_t:
            key = (int(frames[t]), int(frames[t + dt]))
            pdata = pair_data_map.get(key)
            if pdata is None:
                continue
            i0, i1 = idx_pos[t], idx_pos[t + dt]
            F_a, G_a = rasterize_mesh_flow(
                V_a[i0], V_a[i1], faces_np, tri_grp,
                float(f_t[t]), float(cx_t[t]), float(cy_t[t]),
                float(f_t[t + dt]), float(cx_t[t + dt]), float(cy_t[t + dt]),
                sc_w, W, H_img,
            )
            F_b, G_b = rasterize_mesh_flow(
                V_b[i0], V_b[i1], faces_np, tri_grp,
                float(f_t[t]), float(cx_t[t]), float(cy_t[t]),
                float(f_t[t + dt]), float(cx_t[t + dt]), float(cy_t[t + dt]),
                sc_w, W, H_img,
            )
            fg_m = masks.get(int(frames[t])) if masks else None
            sa, sb, n_px, ia, ib = _score_pair_hypotheses(F_a, G_a, F_b, G_b, pdata, target_grp, hpx_work, fg_mask=fg_m)
            if n_px >= 60:
                s_a_list.append(sa)
                s_b_list.append(sb)
                if fg_m is not None:
                    iou_a_list.append(ia)
                    iou_b_list.append(ib)

        n_ok = len(s_a_list)
        if n_ok < min(4, len(sel_t)):
            group_results[group] = {"status": "kept", "reason": "insufficient_pixels", "n_pairs": n_ok}
            continue

        mean_a = float(np.mean(s_a_list))
        mean_b = float(np.mean(s_b_list))
        margin = (mean_a - mean_b) / max(mean_a, mean_b, 1e-4)
        agree = float(np.mean([sb < sa for sa, sb in zip(s_a_list, s_b_list)]))
        iou_ok = True
        if iou_a_list and iou_b_list:
            iou_ok = float(np.mean(iou_b_list)) >= float(np.mean(iou_a_list)) - 0.015

        # Pojistka proti zhoršení 2D reprojekční chyby při globálním L/R swapu
        kp_ok = True
        with torch.no_grad():
            uv_sw_tmp = swap_limb_keypoints(uv_cur, kin, group)
            w_sw_tmp = swap_limb_keypoints(w_cur, kin, group)
            qa_t = torch.as_tensor(q_cur[sel_t], dtype=torch.float32, device=dev)
            qb_t = torch.as_tensor(q_sw[sel_t], dtype=torch.float32, device=dev)
            Rs_t = torch.as_tensor(R_in[sel_t], dtype=torch.float32, device=dev)
            ps_t = torch.as_tensor(pel_in[sel_t], dtype=torch.float32, device=dev)
            bs_t = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(len(sel_t), -1)
            Hs_t = torch.full((len(sel_t),), float(H), dtype=torch.float32, device=dev)
            rp_s = kin.pelvis_to_root(Rs_t, ps_t, Hs_t)
            kp3_a = kin.keypoints(*kin.fk(Rs_t, rp_s, qa_t, Hs_t, bs_t), Hs_t).cpu().numpy()
            kp3_b = kin.keypoints(*kin.fk(Rs_t, rp_s, qb_t, Hs_t, bs_t), Hs_t).cpu().numpy()
            fs = np.asarray(f_t[sel_t], dtype=np.float64)[:, None]
            cxs = np.asarray(cx_t[sel_t], dtype=np.float64)[:, None]
            cys = np.asarray(cy_t[sel_t], dtype=np.float64)[:, None]
            uv_a_p = np.stack([fs * kp3_a[..., 0] / np.maximum(kp3_a[..., 2], 0.1) + cxs,
                               fs * kp3_a[..., 1] / np.maximum(kp3_a[..., 2], 0.1) + cys], axis=-1)
            uv_b_p = np.stack([fs * kp3_b[..., 0] / np.maximum(kp3_b[..., 2], 0.1) + cxs,
                               fs * kp3_b[..., 1] / np.maximum(kp3_b[..., 2], 0.1) + cys], axis=-1)
            wa_s = np.asarray(w_cur[sel_t], dtype=np.float64)
            wb_s = np.asarray(w_sw_tmp[sel_t], dtype=np.float64)
            ekp_a = float((wa_s * np.linalg.norm(uv_a_p - uv_cur[sel_t], axis=-1)).sum() / max(wa_s.sum(), 1e-6))
            ekp_b = float((wb_s * np.linalg.norm(uv_b_p - uv_sw_tmp[sel_t], axis=-1)).sum() / max(wb_s.sum(), 1e-6))
            kp_ok = ekp_b <= ekp_a * 1.10 + 1.0

        do_swap = (
            (margin >= float(min_margin))
            and ((mean_a - mean_b) >= float(min_abs_gain))
            and (agree >= float(min_agree_frac))
            and iou_ok
            and kp_ok
        )
        group_results[group] = {
            "status": "swapped" if do_swap else "kept",
            "score_keep": round(mean_a, 4),
            "score_swap": round(mean_b, 4),
            "margin": round(margin, 4),
            "agree_frac": round(agree, 3),
            "n_pairs": n_ok,
        }
        if do_swap:
            q_cur = q_sw
            uv_cur = swap_limb_keypoints(uv_cur, kin, group)
            w_cur = swap_limb_keypoints(w_cur, kin, group)
            if group == "legs":
                info["swapped_legs"] = True
                if cp_cur is not None and cp_cur.shape[-1] == 4:
                    # Modelové pořadí kontaktů: [heel_l, heel_r, toe_l, toe_r] -> [1, 0, 3, 2]
                    cp_cur = cp_cur[:, [1, 0, 3, 2]].copy()
            else:
                info["swapped_arms"] = True

    info["status"] = "swapped" if (info["swapped_legs"] or info["swapped_arms"]) else "kept"
    info["reason"] = "flow_evaluated"
    info["frontal_ratio"] = round(min(fr_legs, fr_arms), 3)
    info["groups"] = group_results
    return q_cur, uv_cur, w_cur, cp_cur, info
