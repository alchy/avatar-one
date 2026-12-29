"""Fit 3D tvaru těla (DQS mesh: 9 obvodů `girth` + 12 délek kostí `bone`) proti Přesnému obrysu postavy z videa.

Využívá:
  1. Čistou segmentaci popředí z pozadí + spline vyhlazení obrysu (`extract_clean_silhouette`),
  2. Diferencovatelný 59 929-vrcholový / 6 871 coarse DQS mesh (`avatar_one.sdk.body.mesh.Mesh`) přes více pohledů klipu,
  3. 2D Signed Distance Field (SDF) obrysu + `F.grid_sample` na obrysových (silhouette-rim) vrcholech meshe:
     - vrcholy na okraji meshe (`|n_z| < 0.35`) jsou taženy přímo na `SDF = 0` (přesný obrys postavy),
     - všechny vrcholy jsou penalizovány, pokud vyčnívají mimo masku (`SDF > 0`).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.constants import (
    BODY,
    BONE_HI,
    BONE_LO,
    BONES,
    GIRTH_HI,
    GIRTH_LO,
    sanitize_body_shape,
)
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.physics.contour_slices import (
    exp_frame_aggregate,
    part_and_slice_contour_loss_torch,
    vertex_part_indices,
)


@dataclass
class BodyShapeResult:
    """Výsledek multi-view fitu 3D tvaru těla na DQS meshi."""

    bone: np.ndarray              # (12,) násobky délek kostí
    girth: np.ndarray             # (9,) násobky obvodů segmentů
    iou_before: float
    iou_after: float
    outline_err_before_px: float
    outline_err_after_px: float
    views_used: int
    scale: float = 1.0            # celková uniformní škála avatara (při lock_shape=True)

    def to_dict(self) -> dict:
        return {
            "format": "ithaca-body-shape/1",
            "scale": round(float(self.scale), 4),
            "bone": {name: round(float(v), 4) for name, v in zip(BONES, self.bone)},
            "girth": {name: round(float(v), 4) for name, v in zip(BODY, self.girth)},
            "bone_vec": [round(float(v), 4) for v in self.bone],
            "girth_vec": [round(float(v), 4) for v in self.girth],
            "iou_before": round(float(self.iou_before), 4),
            "iou_after": round(float(self.iou_after), 4),
            "outline_err_before_px": round(float(self.outline_err_before_px), 2),
            "outline_err_after_px": round(float(self.outline_err_after_px), 2),
            "views_used": int(self.views_used),
        }


def extract_clean_silhouette(bgr: np.ndarray, hint_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extrahuje pixelově přesnou masku postavy (0/255) a hladký obrys (Nx2 int32) pomocí **kontrastní detekce**.

    Postup:
      1. Pro každý řádek `y` odhadne lokální barvu pozadí (lineární interpolace levého/pravého okraje mimo postavu
         v CIELAB prostoru) -> eliminuje svislé i vodorovné stíny a gradient studiové stěny.
      2. Spočítá lokální barevný/jasový kontrast `ΔLab(x, y)` vůči pozadí + hranový kontrast `|∇Lab|` (Sobel).
      3. Pomocí `cv2.watershed` (příp. kontrastního prahování + edge-gated ořezu stínů) přilepí hranici siluety
         přesně na křivku maximálního kontrastu mezi postavou a pozadím (bez nafouknuté bubliny kolem `hint_mask`).
    """
    H, W = bgr.shape[:2]
    has_hint = hint_mask is not None and hint_mask.shape[:2] == (H, W) and bool((hint_mask > 0).any())

    # 1) CIELAB obraz + prostorový kontrast (hrany)
    blur = cv2.GaussianBlur(bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2Lab).astype(np.float32)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    # 2) Odhad lokálního pozadí po řádcích mimo oblast postavy (odstraní gradient stěny i podlahy!)
    if has_hint:
        roi_dil = cv2.dilate((hint_mask > 0).astype(np.uint8) * 255,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
        bg_valid = roi_dil == 0
    else:
        bg_valid = np.zeros((H, W), dtype=bool)
        m_edge = max(8, W // 8)
        bg_valid[:, :m_edge] = True
        bg_valid[:, -m_edge:] = True

    # Zkontrolujeme hladkost pozadí v okrajových pruzích
    bg_pixels = lab[bg_valid]
    if len(bg_pixels) < 100:
        bg_pixels = np.concatenate([lab[:12, :12].reshape(-1, 3), lab[:12, -12:].reshape(-1, 3)], axis=0)
    # Řádkový model pozadí: medián z levé a pravé strany každého řádku (lineární interpolace přes X)
    bg_model = np.empty_like(lab)
    xs_norm = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
    glob_med = np.median(bg_pixels, axis=0)
    left_col = np.empty((H, 3), dtype=np.float32)
    right_col = np.empty((H, 3), dtype=np.float32)
    mid_x = W // 2
    for y in range(H):
        vl = bg_valid[y, :mid_x]
        vr = bg_valid[y, mid_x:]
        left_col[y] = np.median(lab[y, :mid_x][vl], axis=0) if vl.sum() >= 6 else glob_med
        right_col[y] = np.median(lab[y, mid_x:][vr], axis=0) if vr.sum() >= 6 else glob_med
    # Vyhladit řádkové profily pozadí podél Y, aby nedošlo k šumu
    k_y = max(5, (H // 24) | 1)
    left_col = cv2.GaussianBlur(left_col, (1, k_y), 0)
    right_col = cv2.GaussianBlur(right_col, (1, k_y), 0)
    bg_model = left_col[:, None, :] * (1.0 - xs_norm) + right_col[:, None, :] * xs_norm

    # Kontrast vůči lokálnímu pozadí (Lab ΔE s vyšším důrazem na chrominanci a ostrý jas)
    dlab = lab - bg_model
    contrast_bg = np.sqrt(dlab[..., 0] ** 2 + 1.8 * (dlab[..., 1] ** 2 + dlab[..., 2] ** 2))
    bg_noise_vals = contrast_bg[bg_valid]
    bg_p95 = float(np.percentile(bg_noise_vals, 95)) if len(bg_noise_vals) > 50 else 10.0
    bg_std_lab = float(np.std(bg_noise_vals)) if len(bg_noise_vals) > 50 else 10.0

    # Adaptivní kontrastní segmentace (chirurgicky přesná hrana těla bez stínu a halo!)
    if bg_p95 < 24.0 and bg_std_lab < 14.0:
        # 1) Konzervativní jisté popředí (silný kontrast vůči lokálnímu pozadí — vyloučí měkký polostín!)
        thr_hi = max(24.0, bg_p95 * 2.55)
        thr_lo = max(14.5, bg_p95 * 1.55)

        # Jisté popředí: skutečné tělo/oblečení s jasným kontrastem (příp. ostrá hrana s vysokým gradientem)
        sure_fg = (contrast_bg > thr_hi) | ((contrast_bg > thr_lo * 1.25) & (grad_mag > 26.0))
        if has_hint:
            # Těsnější ROI kolem projekce postavy (bez širokého halo)
            roi_cap = cv2.dilate((hint_mask > 0).astype(np.uint8) * 255,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
            sure_fg = sure_fg & roi_cap
            sure_bg = (~roi_cap) | ((contrast_bg < thr_lo) & (grad_mag < 16.0))
        else:
            sure_bg = (contrast_bg < thr_lo) & (grad_mag < 16.0)

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_u8 = cv2.morphologyEx(sure_fg.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
        bg_u8 = cv2.morphologyEx(sure_bg.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)

        if (fg_u8 > 0).sum() >= 50 and (bg_u8 > 0).sum() >= 50:
            markers = np.zeros((H, W), dtype=np.int32)
            markers[bg_u8 > 0] = 1
            markers[fg_u8 > 0] = 2
            ws = cv2.watershed(blur.copy(), markers)
            mask = np.where(ws == 2, 255, 0).astype(np.uint8)
        else:
            mask = fg_u8

        # 2) Ořez polostínového halo na okraji masky: okrajové pixely musí mít alespoň 30 % mediánového kontrastu těla
        #    nebo ležet přímo na silné kontrastní hraně (grad_mag > 20)
        if (mask > 0).sum() >= 50:
            fg_med_c = float(np.median(contrast_bg[mask > 0]))
            rim_thr = max(thr_lo, 0.32 * fg_med_c)
            er_in = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            rim = (mask > 0) & (er_in == 0)
            weak_halo = rim & (contrast_bg < rim_thr) & (grad_mag < 20.0)
            mask[weak_halo] = 0

        # 3) Řádkové přitažení vnějšího levého/pravého okraje na přesný hřeben maximálního kontrastu |∇Lab|
        lab_gx = np.sqrt(
            cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3) ** 2
            + 1.5 * cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0, ksize=3) ** 2
            + 1.5 * cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0, ksize=3) ** 2
        )
        ys_on = np.where((mask > 0).any(axis=1))[0]
        for y in ys_on:
            xs_row = np.where(mask[y] > 0)[0]
            if len(xs_row) < 6:
                continue
            xl, xr = int(xs_row[0]), int(xs_row[-1])
            # Hledáme nejsilnější kontrastní hranu směrem dovnitř (0..4 px) na levém i pravém okraji
            win_l = lab_gx[y, xl:min(W, xl + 5)]
            if len(win_l) >= 2 and float(win_l.max()) > 18.0:
                dl = int(np.argmax(win_l))
                if dl > 0 and contrast_bg[y, xl] < rim_thr * 1.15:
                    mask[y, xl:xl + dl] = 0
            win_r = lab_gx[y, max(0, xr - 4):xr + 1]
            if len(win_r) >= 2 and float(win_r.max()) > 18.0:
                dr = (len(win_r) - 1) - int(np.argmax(win_r))
                if dr > 0 and contrast_bg[y, xr] < rim_thr * 1.15:
                    mask[y, xr - dr + 1:xr + 1] = 0
    elif has_hint:
        # Komplexní pozadí: GrabCut s kontrastně zúženým hintem (bez slepého nafukování)
        gc = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
        er = cv2.erode((hint_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        di = cv2.dilate((hint_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
        gc[di == 0] = cv2.GC_BGD
        gc[hint_mask > 0] = cv2.GC_PR_FGD
        gc[er > 0] = cv2.GC_FGD
        bgd_m, fgd_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(blur, gc, None, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            mask = (hint_mask > 0).astype(np.uint8) * 255
    else:
        mask = np.zeros((H, W), dtype=np.uint8)

    # Jemné morfologické vyčištění (3x3 — zachová ostré prsty, kotníky i mezeru mezi nohama!)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)

    # Ponechání největší souvislé komponenty popředí (zachová vnitřní díry jako mezera mezi nohama a pod pažemi!)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return mask, np.zeros((0, 2), dtype=np.int32)
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    clean_mask = np.where(labels == best_lbl, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return clean_mask, np.zeros((0, 2), dtype=np.int32)
    big = max(contours, key=cv2.contourArea)

    # Velmi jemné vyhlazení obrysu (okno 3px — neodtrhne konturu od ostrých kontrastních hran!)
    pts = big.reshape(-1, 2).astype(np.float32)
    if len(pts) >= 9:
        win = 2
        pad = np.vstack([pts[-win:], pts, pts[:win]])
        ker = np.ones(2 * win + 1, dtype=np.float32) / (2 * win + 1)
        sx = np.convolve(pad[:, 0], ker, mode="valid")
        sy = np.convolve(pad[:, 1], ker, mode="valid")
        pts = np.stack([sx, sy], axis=-1)
    return clean_mask, np.round(pts).astype(np.int32)


@dataclass
class VerticalSliceAudit:
    """Výsledek 3-barevného měření kontur ve vertikálních řezech (hlava / trup / nohy) + exponenciální penalizace."""

    head_err: float               # průměrná normalizovaná odchylka kontury v zóně hlavy (podíl výšky)
    torso_err: float              # průměrná normalizovaná odchylka kontury v zóně trupu
    legs_err: float               # průměrná normalizovaná odchylka kontury v zóně nohou
    max_slice_err: float          # nejhorší vertikální řez na snímku
    exp_penalty: float            # exponenciální penalizace snímku exp(alpha * max(0, err - tau)) - 1
    frame_weight: float           # váha snímku v (0, 1] klesající exponenciálně při prudké odchylce
    slices: list[dict]            # seznam řezů: {y, zone, gt_xl, gt_xr, fit_xl, fit_xr, err, bad}


def measure_tricolor_vertical_slices(
    mesh_mask: np.ndarray,
    gt_mask: np.ndarray,
    kp2d_uv: np.ndarray | None = None,
    n_slices: int = 24,
    tau: float = 0.035,
    alpha: float = 18.0,
) -> VerticalSliceAudit:
    """Rozdělí postavu do 3 vertikálních zón (hlava / trup / nohy), změří kontury v řezech
    a exponenciálně penalizuje řezy/snímky s prudkou odchylkou od obrysu videa."""
    gt_b = gt_mask > 0
    m_b = mesh_mask > 0
    union_y = np.flatnonzero(gt_b.any(axis=1) | m_b.any(axis=1))
    if len(union_y) < 8:
        return VerticalSliceAudit(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, [])

    y_top = int(union_y[0])
    y_bot = int(union_y[-1])
    h_px = max(float(y_bot - y_top), 16.0)

    # Hranice 3 anatomických zón (hlava | trup | nohy): z 2D kloubů pokud jsou platné, jinak proporčně
    y_sh = y_top + 0.18 * h_px
    y_hip = y_top + 0.52 * h_px
    if kp2d_uv is not None and len(kp2d_uv) >= 13:
        ys_cand = kp2d_uv[:, 1]
        if np.isfinite(ys_cand[[7, 8]]).all() and y_top < float(np.mean(ys_cand[[7, 8]])) < y_bot:
            y_sh = float(np.mean(ys_cand[[7, 8]]))
        if len(kp2d_uv) > 16 and np.isfinite(ys_cand[[15, 16]]).all():
            yh_c = float(np.mean(ys_cand[[15, 16]]))
            if y_sh + 0.12 * h_px < yh_c < y_bot:
                y_hip = yh_c

    ys = np.linspace(y_top + 0.03 * h_px, y_bot - 0.03 * h_px, max(6, int(n_slices))).astype(np.int32)
    ys = np.clip(ys, 0, gt_mask.shape[0] - 1)

    zone_errs: dict[str, list[float]] = {"head": [], "torso": [], "legs": []}
    all_errs: list[float] = []
    slices_out: list[dict] = []

    for y in ys:
        zone = "head" if y < y_sh else ("torso" if y < y_hip else "legs")
        gx = np.flatnonzero(gt_b[y])
        mx = np.flatnonzero(m_b[y])
        if len(gx) == 0 and len(mx) == 0:
            continue
        if len(gx) > 0 and len(mx) > 0:
            g_xl, g_xr = int(gx[0]), int(gx[-1])
            m_xl, m_xr = int(mx[0]), int(mx[-1])
            err = (abs(m_xl - g_xl) + abs(m_xr - g_xr)) / (2.0 * h_px)
        else:
            span = (int(gx[-1] - gx[0]) if len(gx) > 0 else int(mx[-1] - mx[0]))
            err = max(0.08, float(span) / h_px)
            g_xl, g_xr = (int(gx[0]), int(gx[-1])) if len(gx) > 0 else (-1, -1)
            m_xl, m_xr = (int(mx[0]), int(mx[-1])) if len(mx) > 0 else (-1, -1)

        zone_errs[zone].append(float(err))
        all_errs.append(float(err))
        slices_out.append({
            "y": int(y),
            "zone": zone,
            "gt_xl": g_xl,
            "gt_xr": g_xr,
            "fit_xl": m_xl,
            "fit_xr": m_xr,
            "err": round(float(err), 4),
            "bad": bool(err > tau),
        })

    if not all_errs:
        return VerticalSliceAudit(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, [])

    e_arr = np.asarray(all_errs, dtype=np.float64)
    excess = np.maximum(e_arr - float(tau), 0.0)
    slice_exp = np.expm1(np.clip(float(alpha) * excess, 0.0, 5.0))
    if len(e_arr) >= 2:
        jump = np.maximum(np.abs(np.diff(e_arr)) - float(tau) * 0.6, 0.0)
        jump_exp = float(np.mean(np.expm1(np.clip(float(alpha) * jump, 0.0, 5.0))))
    else:
        jump_exp = 0.0
    exp_pen = float(np.mean(slice_exp)) + 0.5 * jump_exp
    max_e = float(np.max(e_arr))
    f_weight = float(np.exp(-min(5.0, float(alpha) * max(0.0, max_e - float(tau)))))

    return VerticalSliceAudit(
        head_err=round(float(np.mean(zone_errs["head"])) if zone_errs["head"] else 0.0, 4),
        torso_err=round(float(np.mean(zone_errs["torso"])) if zone_errs["torso"] else 0.0, 4),
        legs_err=round(float(np.mean(zone_errs["legs"])) if zone_errs["legs"] else 0.0, 4),
        max_slice_err=round(max_e, 4),
        exp_penalty=round(exp_pen, 4),
        frame_weight=round(f_weight, 4),
        slices=slices_out,
    )


def _signed_distance_px(mask: np.ndarray) -> np.ndarray:
    """Signed distance v pixelech: >0 vně masky, <0 uvnitř masky, 0 přesně na obrysu."""
    inside = (mask > 0).astype(np.uint8)
    outside = (mask == 0).astype(np.uint8)
    d_out = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    d_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    return (d_out - d_in).astype(np.float32)


def _mesh_mask_and_iou(V_t: np.ndarray, faces: np.ndarray, cam: Camera, gt_mask: np.ndarray) -> tuple[float, float]:
    """Vypočte IoU a průměrnou vzdálenost okraje DQS meshe od přesného obrysu `gt_mask`."""
    H, W = gt_mask.shape[:2]
    scale_x = W / max(float(cam.width), 1.0)
    scale_y = H / max(float(cam.height), 1.0)
    uv, z = cam.project(V_t)
    pts = np.stack([uv[:, 0] * scale_x, uv[:, 1] * scale_y], axis=-1)
    z_tri = (z[faces[:, 0]] + z[faces[:, 1]] + z[faces[:, 2]]) / 3.0
    valid = z_tri > 0.2
    tri_pts = np.round(pts[faces[valid]]).astype(np.int32)
    m = np.zeros((H, W), dtype=np.uint8)
    for k in range(len(tri_pts)):
        cv2.fillConvexPoly(m, tri_pts[k], 255)
    inter = float(np.logical_and(m > 0, gt_mask > 0).sum())
    union = float(np.logical_or(m > 0, gt_mask > 0).sum())
    iou = inter / max(union, 1.0)

    # Průměrná chyba obrysu (px)
    sdf = np.abs(_signed_distance_px(gt_mask))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        cpts = np.vstack(cnts).reshape(-1, 2)
        cx = np.clip(cpts[:, 0], 0, W - 1)
        cy = np.clip(cpts[:, 1], 0, H - 1)
        err_px = float(sdf[cy, cx].mean())
    else:
        err_px = 99.0
    return iou, err_px


def fit_dqs_body_shape(
    mesh: Mesh,
    clip: MotionClip,
    cams: list[Camera],
    frames_bgr: list[np.ndarray],
    n_views: int = 6,
    steps: int = 35,
    lr: float = 0.035,
    masks: list[np.ndarray] | None = None,
    kp2d_det: np.ndarray | None = None,
    kp2d_score: np.ndarray | None = None,
    w_kp2d: float = 2.0,
    lock_shape: bool = False,
) -> BodyShapeResult:
    """Diferencovatelná optimalizace 9 obvodů (`girth`) + 12 délek kostí (`bone`) DQS meshe proti Přesnému obrysu.

    SDF je normalizované výškou postavy v pixelech `h_px` (nezávislé na rozlišení videa).
    Volitelně přijímá `kp2d_det` / `kp2d_score` jako 2D kotvu kloubů, aby délky kostí neujížděly od klíčových bodů,
    a zahrnuje člen pokrytí vnitřku siluety proti smršťování meshe dovnitř masky.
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
    T = min(clip.T, len(cams), len(frames_bgr))
    sel = np.unique(np.linspace(0, max(T - 1, 0), min(n_views, T), dtype=int))
    K = len(sel)

    q_s = torch.tensor(clip.q[sel], dtype=torch.float32)
    rp_s = torch.tensor(clip.root_pos[sel], dtype=torch.float32)
    rr_s = torch.tensor(Rotation.from_rotvec(clip.root_rot[sel]).as_matrix(), dtype=torch.float32)
    H_s = torch.full((K,), float(clip.height), dtype=torch.float32)
    faces_np = mesh.T.cpu().numpy()

    # Počáteční DQS vrcholy + extrakce Přesných obrysů a 2D SDF map (normalizovaných výškou postavy h_px)
    with torch.no_grad():
        V_init = mesh.vertices(rr_s, rp_s, q_s, H_s).cpu().numpy()

    gt_masks: list[np.ndarray] = []
    sdf_tensors: list[torch.Tensor] = []
    inner_pts_cam: list[torch.Tensor | None] = []
    h_px_cam_list: list[float] = []
    iou_b_list, err_b_list = [], []
    R_cw_t = torch.tensor(np.stack([cams[i].R for i in sel]), dtype=torch.float32)
    t_cw_t = torch.tensor(np.stack([cams[i].t for i in sel]), dtype=torch.float32)
    f_t = torch.tensor([cams[i].f for i in sel], dtype=torch.float32)
    cx_t = torch.tensor([cams[i].cx for i in sel], dtype=torch.float32)
    cy_t = torch.tensor([cams[i].cy for i in sel], dtype=torch.float32)
    cam_W = torch.tensor([cams[i].width for i in sel], dtype=torch.float32)
    cam_H = torch.tensor([cams[i].height for i in sel], dtype=torch.float32)

    rng = np.random.default_rng(0)
    for k_i, t_idx in enumerate(sel):
        bgr = frames_bgr[t_idx]
        H_im, W_im = bgr.shape[:2]
        # Hrubý hint z počátečního DQS meshe
        uv0, z0 = cams[t_idx].project(V_init[k_i])
        sx, sy = W_im / max(float(cams[t_idx].width), 1.0), H_im / max(float(cams[t_idx].height), 1.0)
        pts0 = np.stack([uv0[:, 0] * sx, uv0[:, 1] * sy], axis=-1)
        hint = np.zeros((H_im, W_im), dtype=np.uint8)
        z_tr = (z0[faces_np[:, 0]] + z0[faces_np[:, 1]] + z0[faces_np[:, 2]]) / 3.0
        for tri in np.round(pts0[faces_np[z_tr > 0.2]]).astype(np.int32):
            cv2.fillConvexPoly(hint, tri, 255)
        if masks is not None and t_idx < len(masks) and masks[t_idx] is not None:
            m_in = masks[t_idx]
            if m_in.shape[:2] != (H_im, W_im):
                m_in = cv2.resize(m_in.astype(np.uint8), (W_im, H_im), interpolation=cv2.INTER_NEAREST)
            m_max = float(m_in.max()) if m_in.size else 0.0
            gt_m = ((m_in > (127.0 if m_max > 1.5 else 0.5))).astype(np.uint8) * 255
        else:
            gt_m, _ = extract_clean_silhouette(bgr, hint_mask=hint)
        gt_masks.append(gt_m)
        sdf_px = _signed_distance_px(gt_m)

        # Výška postavy v pixelech pro normalizaci SDF nezávislou na rozlišení (v % výšky postavy)
        ys_m = np.nonzero(gt_m.any(axis=1))[0]
        h_px_im = float(max(int(ys_m[-1] - ys_m[0]), 20)) if len(ys_m) >= 2 else float(max(H_im * 0.5, 20.0))
        h_px_cam = h_px_im / max(sy, 1e-6)
        h_px_cam_list.append(h_px_cam)
        sdf_pct = (sdf_px / h_px_im) * 100.0
        sdf_tensors.append(torch.tensor(sdf_pct[None, None], dtype=torch.float32))

        # Vzorky vnitřku siluety (v souřadnicích kamery) pro člen pokrytí vnitřku
        iy, ix_ = np.nonzero(sdf_px < -2.0)
        if len(iy) == 0:
            iy, ix_ = np.nonzero(gt_m > 0)
        if len(iy) > 0:
            pick = rng.choice(len(iy), min(256, len(iy)), replace=False)
            in_uv = np.stack([ix_[pick] / max(sx, 1e-6), iy[pick] / max(sy, 1e-6)], axis=-1).astype(np.float32)
            inner_pts_cam.append(torch.tensor(in_uv, dtype=torch.float32))
        else:
            inner_pts_cam.append(None)

        iou_0, err_0 = _mesh_mask_and_iou(V_init[k_i], faces_np, cams[t_idx], gt_m)
        iou_b_list.append(iou_0)
        err_b_list.append(err_0)

    # Volitelná 2D kotva kloubů (brání ujíždění délek kostí od detekovaných klíčových bodů)
    use_kp2d = kp2d_det is not None and float(w_kp2d) > 0.0
    kp2d_sel_t: torch.Tensor | None = None
    kp2d_w_t: torch.Tensor | None = None
    if use_kp2d:
        kd_arr = np.asarray(kp2d_det, dtype=np.float32)
        if kd_arr.ndim == 3 and len(kd_arr) > int(sel.max()):
            kd_sel = kd_arr[sel, :, :2]
            if kp2d_score is not None:
                sc_arr = np.asarray(kp2d_score, dtype=np.float32)
                sc_sel = sc_arr[sel] if len(sc_arr) > int(sel.max()) else np.ones(kd_sel.shape[:2], dtype=np.float32)
            else:
                sc_sel = np.isfinite(kd_sel).all(axis=-1).astype(np.float32)
            ok_kp = np.isfinite(kd_sel).all(axis=-1) & np.isfinite(sc_sel) & (sc_sel > 0.3)
            w_kp = np.where(ok_kp, np.clip(sc_sel, 0.0, 1.0), 0.0).astype(np.float32)
            if float(w_kp.sum()) >= 1.0 and kd_sel.shape[1] == mesh.k.nkp:
                kp2d_sel_t = torch.tensor(np.nan_to_num(kd_sel, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32)
                kp2d_w_t = torch.tensor(w_kp, dtype=torch.float32)
            else:
                use_kp2d = False
        else:
            use_kp2d = False

    # Optimalizované parametry v log-prostoru (1.0 = výchozí šablona) s přísnými anatomickými mezemi
    g_lo = torch.tensor(np.log(GIRTH_LO), dtype=torch.float32)
    g_hi = torch.tensor(np.log(GIRTH_HI), dtype=torch.float32)
    b_lo = torch.tensor(np.log(BONE_LO), dtype=torch.float32)
    b_hi = torch.tensor(np.log(BONE_HI), dtype=torch.float32)
    g_reg_w = torch.tensor([1.5, 1.8, 1.5, 6.0, 10.0, 2.5, 2.5, 1.5, 1.5], dtype=torch.float32)
    b_reg_w = torch.tensor([1.5, 1.5, 1.5, 5.0, 10.0, 1.5, 1.8, 1.8, 3.0, 1.5, 1.5, 3.0], dtype=torch.float32)
    log_girth = torch.zeros(len(BODY), dtype=torch.float32, requires_grad=not bool(lock_shape))
    log_bone = torch.zeros(len(BONES), dtype=torch.float32, requires_grad=not bool(lock_shape))
    log_scale = torch.zeros((), dtype=torch.float32, requires_grad=bool(lock_shape))
    s_lo, s_hi = float(np.log(0.82)), float(np.log(1.22))
    opt = torch.optim.Adam([log_scale] if lock_shape else [log_girth, log_bone], lr=lr)
    part_idx = vertex_part_indices(mesh)

    for _ in range(steps):
        opt.zero_grad()
        girth = torch.exp(torch.clamp(log_girth, min=g_lo, max=g_hi))[None].expand(K, -1)
        bone = torch.exp(torch.clamp(log_bone, min=b_lo, max=b_hi))[None].expand(K, -1)
        eff_scale = torch.exp(torch.clamp(log_scale, min=s_lo, max=s_hi))
        H_eff = H_s * eff_scale
        V = mesh.vertices(rr_s, rp_s, q_s, H_eff, bone=bone, girth=girth)
        N = mesh.normals(V)  # (K, N_v, 3)

        kp3_b = None
        if use_kp2d:
            Rw_b, Pw_b, sf_b = mesh.k.fk(rr_s, rp_s, q_s, H_eff, bone)
            kp3_b = mesh.k.keypoints(Rw_b, Pw_b, sf_b, H_eff)

        view_losses: list[torch.Tensor] = []
        for k_i in range(K):
            pc = V[k_i] @ R_cw_t[k_i].T + t_cw_t[k_i]
            nc = N[k_i] @ R_cw_t[k_i].T
            z = pc[:, 2].clamp(min=0.2)
            u = f_t[k_i] * pc[:, 0] / z + cx_t[k_i]
            v = f_t[k_i] * pc[:, 1] / z + cy_t[k_i]
            # Normalizace do [-1, 1] pro grid_sample
            gx = (u / cam_W[k_i]) * 2.0 - 1.0
            gy = (v / cam_H[k_i]) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1)[None, None]  # (1, 1, N_v, 2)
            sdf_val = F.grid_sample(sdf_tensors[k_i], grid, mode="bilinear",
                                    padding_mode="border", align_corners=False)[0, 0, 0]

            # 1) Obrysové vrcholy (|n_z| malé) mají ležet přesně na SDF = 0 (v % výšky postavy)
            w_rim = torch.exp(-(nc[:, 2] / 0.25) ** 2)
            loss_rim = (w_rim * (sdf_val ** 2)).sum() / w_rim.sum().clamp(min=1.0)
            # 1b) 6 částí těla (casti_exp) + 32 vodorovných a 16 vertikálních řezů (rezy_exp)
            ps = part_and_slice_contour_loss_torch(
                u, v, sdf_val, w_rim, part_idx=part_idx, n_horiz=32, n_vert=16,
            )
            # 2) Zábrana proti přesahu ven z masky
            loss_out = (F.relu(sdf_val) ** 2).mean()
            # 3) Pokrytí vnitřku siluety (brání smršťování meshe dovnitř masky)
            loss_in = V.new_zeros(())
            if inner_pts_cam[k_i] is not None:
                uv_sub = torch.stack([u[::4], v[::4]], dim=-1)
                d_in = torch.cdist(inner_pts_cam[k_i], uv_sub).amin(dim=1) * (100.0 / h_px_cam_list[k_i])
                loss_in = (F.relu(d_in - 1.5) ** 2).mean()

            loss_view = (
                loss_rim
                + 0.45 * ps["casti_exp"]
                + 0.45 * ps["rezy_exp"]
                + 0.30 * loss_out
                + 0.50 * loss_in
            )

            # 4) Volitelná 2D kotva kloubů pro stabilní délky kostí
            if use_kp2d and kp3_b is not None and kp2d_sel_t is not None and kp2d_w_t is not None:
                pc_kp = kp3_b[k_i] @ R_cw_t[k_i].T + t_cw_t[k_i]
                z_kp = pc_kp[:, 2].clamp(min=0.2)
                uv_kp = torch.stack([
                    f_t[k_i] * pc_kp[:, 0] / z_kp + cx_t[k_i],
                    f_t[k_i] * pc_kp[:, 1] / z_kp + cy_t[k_i],
                ], dim=-1)
                d_kp = (uv_kp - kp2d_sel_t[k_i]).norm(dim=-1) * (100.0 / h_px_cam_list[k_i])
                loss_kp = (kp2d_w_t[k_i] * (d_kp ** 2)).sum() / kp2d_w_t[k_i].sum().clamp(min=1.0)
                loss_view = loss_view + float(w_kp2d) * loss_kp

            view_losses.append(loss_view)

        # Exponenciální agregace přes pohledy/snímky (místo prostého průměru)
        loss = exp_frame_aggregate(torch.stack(view_losses)) * float(K)

        if lock_shape:
            loss = loss / K + 1.5 * (log_scale ** 2)
        else:
            smooth_g = (
                (log_girth[0] - log_girth[1]) ** 2
                + (log_girth[1] - log_girth[2]) ** 2
                + (log_girth[5] - log_girth[6]) ** 2
                + (log_girth[7] - log_girth[8]) ** 2
            )
            loss = (
                loss / K
                + 1.8 * (g_reg_w * (log_girth ** 2)).mean()
                + 3.6 * (b_reg_w * (log_bone ** 2)).mean()
                + 1.2 * smooth_g
            )
        loss.backward()
        opt.step()

    with torch.no_grad():
        girth_raw = torch.exp(torch.clamp(log_girth, min=g_lo, max=g_hi)).cpu().numpy()
        bone_raw = torch.exp(torch.clamp(log_bone, min=b_lo, max=b_hi)).cpu().numpy()
        if not lock_shape:
            b_san, g_san = sanitize_body_shape(bone_raw, girth_raw)
            bone_np = b_san if b_san is not None else bone_raw
            girth_np = g_san if g_san is not None else girth_raw
        else:
            bone_np = bone_raw
            girth_np = girth_raw
        bone_opt = torch.as_tensor(bone_np, dtype=torch.float32)
        girth_opt = torch.as_tensor(girth_np, dtype=torch.float32)
        scale_opt = float(torch.exp(torch.clamp(log_scale, min=s_lo, max=s_hi)).item()) if lock_shape else 1.0
        V_after = mesh.vertices(
            rr_s, rp_s, q_s, H_s * scale_opt,
            bone=bone_opt[None].expand(K, -1),
            girth=girth_opt[None].expand(K, -1),
        ).cpu().numpy()

    iou_a_list, err_a_list = [], []
    for k_i, t_idx in enumerate(sel):
        iou_1, err_1 = _mesh_mask_and_iou(V_after[k_i], faces_np, cams[t_idx], gt_masks[k_i])
        iou_a_list.append(iou_1)
        err_a_list.append(err_1)

    iou_b = float(np.mean(iou_b_list))
    iou_a = float(np.mean(iou_a_list))
    err_b = float(np.mean(err_b_list))
    err_a = float(np.mean(err_a_list))
    # Bezpečnostní guard: přijmi deformaci jen pokud nezhorší IoU
    if iou_a < iou_b - 1e-4:
        return BodyShapeResult(
            bone=np.ones(len(BONES), dtype=np.float32),
            girth=np.ones(len(BODY), dtype=np.float32),
            iou_before=iou_b, iou_after=iou_b,
            outline_err_before_px=err_b, outline_err_after_px=err_b,
            views_used=K,
            scale=1.0,
        )

    return BodyShapeResult(
        bone=bone_np,
        girth=girth_np,
        iou_before=iou_b,
        iou_after=iou_a,
        outline_err_before_px=err_b,
        outline_err_after_px=err_a,
        views_used=K,
        scale=scale_opt,
    )
