"""Fit 3D tvaru těla (DQS mesh: 9 obvodů `girth` + 12 délek kostí `bone`) proti Přesnému obrysu postavy z videa.

Využívá:
  1. Čistou segmentaci popředí z pozadí + spline vyhlazení obrysu (`extract_clean_silhouette`),
  2. Diferencovatelný 5061-vrcholový DQS mesh (`avatar_one.sdk.nn.mesh.Mesh`) přes více pohledů klipu,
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

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.nn.mesh import Mesh
from avatar_one.sdk.nn.model import BODY, BONES


# Anatomické meze v lineárním prostoru (1.0 = výchozí šablona) pro zachování lidských proporcí
# BODY:  [boky, pas, hrudník, krk, hlava, nadloktí, předloktí, stehno, lýtko]
GIRTH_LO = np.array([0.86, 0.86, 0.86, 0.92, 0.96, 0.88, 0.88, 0.86, 0.86], dtype=np.float32)
GIRTH_HI = np.array([1.15, 1.14, 1.15, 1.06, 1.04, 1.12, 1.12, 1.15, 1.14], dtype=np.float32)
# BONES: [pánev, bederní, hrudní, krk, hlava, klíční, nadloktí, předloktí, ruka, stehno, holeň, chodidlo]
BONE_LO = np.array([0.90, 0.90, 0.90, 0.94, 0.96, 0.90, 0.90, 0.90, 0.92, 0.90, 0.90, 0.92], dtype=np.float32)
BONE_HI = np.array([1.10, 1.10, 1.10, 1.06, 1.04, 1.10, 1.10, 1.10, 1.08, 1.10, 1.10, 1.08], dtype=np.float32)


def sanitize_body_shape(
    bone: np.ndarray | list[float] | None,
    girth: np.ndarray | list[float] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Ořízne a zjemní načtený tvar těla do anatomicky realistických mezí (brání deformaci hlavy a paží)."""
    b_out = None
    g_out = None
    if bone is not None:
        b = np.asarray(bone, dtype=np.float32).reshape(-1)
        if b.shape[0] == len(BONE_LO):
            b_out = np.clip(np.where(np.isfinite(b), b, 1.0), BONE_LO, BONE_HI).astype(np.float32)
    if girth is not None:
        g = np.asarray(girth, dtype=np.float32).reshape(-1)
        if g.shape[0] == len(GIRTH_LO):
            g_out = np.clip(np.where(np.isfinite(g), g, 1.0), GIRTH_LO, GIRTH_HI).astype(np.float32)
            # Zabrání náhlému zúžení mezi sousedními segmenty končetin a trupu
            arm_mid = 0.5 * (g_out[5] + g_out[6])
            g_out[5] = 0.7 * g_out[5] + 0.3 * arm_mid
            g_out[6] = 0.7 * g_out[6] + 0.3 * arm_mid
            leg_mid = 0.5 * (g_out[7] + g_out[8])
            g_out[7] = 0.7 * g_out[7] + 0.3 * leg_mid
            g_out[8] = 0.7 * g_out[8] + 0.3 * leg_mid
    return b_out, g_out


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

    def to_dict(self) -> dict:
        return {
            "format": "ithaca-body-shape/1",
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
    """Extrahuje čistou masku postavy (0/255) a vyhlazený přesný obrys (Nx2 int32) z reálného snímku videa.

    Pro studiové/jednolité pozadí (nízký rozptyl rohů) oddělí postavu na pixel přesně;
    jinak použije lokální GrabCut kolem `hint_mask`.
    """
    H, W = bgr.shape[:2]
    corners = np.concatenate([
        bgr[:12, :12].reshape(-1, 3),
        bgr[:12, -12:].reshape(-1, 3),
        bgr[-12:, :12].reshape(-1, 3),
        bgr[-12:, -12:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_med = np.median(corners, axis=0)
    bg_std = float(np.std(corners))

    if bg_std < 20.0:
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=-1)
        mask = (diff > 20.0).astype(np.uint8) * 255
        if hint_mask is not None and hint_mask.shape[:2] == (H, W):
            dil = cv2.dilate((hint_mask > 0).astype(np.uint8) * 255,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
            mask = cv2.bitwise_and(mask, dil)
    elif hint_mask is not None and hint_mask.shape[:2] == (H, W) and (hint_mask > 0).any():
        # Rychlý 1-iterační GrabCut v oblasti kolem 3D meshe
        gc = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
        er = cv2.erode((hint_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        di = cv2.dilate((hint_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        gc[di == 0] = cv2.GC_BGD
        gc[hint_mask > 0] = cv2.GC_PR_FGD
        gc[er > 0] = cv2.GC_FGD
        bgd_m, fgd_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bgd_m, fgd_m, 1, cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            mask = (hint_mask > 0).astype(np.uint8) * 255
    else:
        mask = np.zeros((H, W), dtype=np.uint8)

    # Morfologické vyčištění + ponechání největší souvislé komponenty (postava)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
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

    # Jemné vyhlazení obrysu (spline-like klouzavý průměr po uzavřené kontuře)
    pts = big.reshape(-1, 2).astype(np.float32)
    if len(pts) >= 15:
        win = 7
        pad = np.vstack([pts[-win:], pts, pts[:win]])
        ker = np.ones(2 * win + 1, dtype=np.float32) / (2 * win + 1)
        sx = np.convolve(pad[:, 0], ker, mode="valid")
        sy = np.convolve(pad[:, 1], ker, mode="valid")
        pts = np.stack([sx, sy], axis=-1)
    return clean_mask, np.round(pts).astype(np.int32)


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
) -> BodyShapeResult:
    """Diferencovatelná optimalizace 9 obvodů (`girth`) + 12 délek kostí (`bone`) DQS meshe proti Přesnému obrysu."""
    torch.set_num_threads(4)
    T = min(clip.T, len(cams), len(frames_bgr))
    sel = np.unique(np.linspace(0, max(T - 1, 0), min(n_views, T), dtype=int))
    K = len(sel)

    q_s = torch.tensor(clip.q[sel], dtype=torch.float32)
    rp_s = torch.tensor(clip.root_pos[sel], dtype=torch.float32)
    rr_s = torch.tensor(Rotation.from_rotvec(clip.root_rot[sel]).as_matrix(), dtype=torch.float32)
    H_s = torch.full((K,), float(clip.height), dtype=torch.float32)
    faces_np = mesh.T.cpu().numpy()

    # Počáteční DQS vrcholy + extrakce Přesných obrysů a 2D SDF map
    with torch.no_grad():
        V_init = mesh.vertices(rr_s, rp_s, q_s, H_s).cpu().numpy()

    gt_masks: list[np.ndarray] = []
    sdf_tensors: list[torch.Tensor] = []
    iou_b_list, err_b_list = [], []
    R_cw_t = torch.tensor(np.stack([cams[i].R for i in sel]), dtype=torch.float32)
    t_cw_t = torch.tensor(np.stack([cams[i].t for i in sel]), dtype=torch.float32)
    f_t = torch.tensor([cams[i].f for i in sel], dtype=torch.float32)
    cx_t = torch.tensor([cams[i].cx for i in sel], dtype=torch.float32)
    cy_t = torch.tensor([cams[i].cy for i in sel], dtype=torch.float32)
    cam_W = torch.tensor([cams[i].width for i in sel], dtype=torch.float32)
    cam_H = torch.tensor([cams[i].height for i in sel], dtype=torch.float32)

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
        sdf_tensors.append(torch.tensor(sdf_px[None, None], dtype=torch.float32))
        iou_0, err_0 = _mesh_mask_and_iou(V_init[k_i], faces_np, cams[t_idx], gt_m)
        iou_b_list.append(iou_0)
        err_b_list.append(err_0)

    # Optimalizované parametry v log-prostoru (1.0 = výchozí šablona) s přísnými anatomickými mezemi
    g_lo = torch.tensor(np.log(GIRTH_LO), dtype=torch.float32)
    g_hi = torch.tensor(np.log(GIRTH_HI), dtype=torch.float32)
    b_lo = torch.tensor(np.log(BONE_LO), dtype=torch.float32)
    b_hi = torch.tensor(np.log(BONE_HI), dtype=torch.float32)
    g_reg_w = torch.tensor([1.5, 1.8, 1.5, 6.0, 10.0, 2.5, 2.5, 1.5, 1.5], dtype=torch.float32)
    b_reg_w = torch.tensor([1.5, 1.5, 1.5, 5.0, 10.0, 1.5, 1.8, 1.8, 3.0, 1.5, 1.5, 3.0], dtype=torch.float32)
    log_girth = torch.zeros(len(BODY), dtype=torch.float32, requires_grad=True)
    log_bone = torch.zeros(len(BONES), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([log_girth, log_bone], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        girth = torch.exp(torch.clamp(log_girth, min=g_lo, max=g_hi))[None].expand(K, -1)
        bone = torch.exp(torch.clamp(log_bone, min=b_lo, max=b_hi))[None].expand(K, -1)
        V = mesh.vertices(rr_s, rp_s, q_s, H_s, bone=bone, girth=girth)
        N = mesh.normals(V)  # (K, N_v, 3)

        loss = 0.0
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

            # 1) Obrysové vrcholy (|n_z| malé) mají ležet přesně na SDF = 0 (symetricky dovnitř i ven!)
            w_rim = torch.exp(-(nc[:, 2] / 0.25) ** 2)
            loss_rim = (w_rim * (sdf_val ** 2)).sum() / w_rim.sum().clamp(min=1.0)
            # 2) Slabá zábrana proti velkému přesahu ven z masky (aby se postava nescvrkávala)
            loss_out = (F.relu(sdf_val) ** 2).mean()
            loss = loss + loss_rim + 0.25 * loss_out

        # Regularizace k anatomickým proporcím + hladkost mezi sousedními segmenty (paže, nohy, trup)
        smooth_g = (
            (log_girth[0] - log_girth[1]) ** 2
            + (log_girth[1] - log_girth[2]) ** 2
            + (log_girth[5] - log_girth[6]) ** 2
            + (log_girth[7] - log_girth[8]) ** 2
        )
        loss = (
            loss / K
            + 30.0 * (g_reg_w * (log_girth ** 2)).mean()
            + 60.0 * (b_reg_w * (log_bone ** 2)).mean()
            + 20.0 * smooth_g
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        girth_opt = torch.exp(torch.clamp(log_girth, min=g_lo, max=g_hi))
        bone_opt = torch.exp(torch.clamp(log_bone, min=b_lo, max=b_hi))
        V_after = mesh.vertices(
            rr_s, rp_s, q_s, H_s,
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
        )

    return BodyShapeResult(
        bone=bone_opt.cpu().numpy(),
        girth=girth_opt.cpu().numpy(),
        iou_before=iou_b,
        iou_after=iou_a,
        outline_err_before_px=err_b,
        outline_err_after_px=err_a,
        views_used=K,
    )
