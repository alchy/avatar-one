"""Asymetrický 3D→2D odhad přesného měřítka hlavy ze siluet videa (`mask` + `skin`) a 2D kloubů obličeje (`kp2d_det`).

Proč ne samotný poměr plochy hlavy k tělu:
  - Vlasy zvětšují plochu siluety hlavy o +25..80 %, oblečení nafukuje tělo o +40..150 %.
Jak tento modul měří bez systematické chyby:
  1. Promítne skutečný 3D mesh hlavy (`HeadPack`) kalibrovanou kamerou videa (`cam_fx, fy, cx, cy`)
     v pozici `head_pos_cam, head_rot_cam` do GT siluety (`mask`) a masky kůže (`skin`).
  2. Použije asymetrickou ztrátu:
     - Obličejová/spodní část hlavy (čelo, nos, tváře, brada, krk) -> oboustranná shoda s okrajem siluety (bez vlasů).
     - Temeno a zátylek (vlasová zóna) -> tvrdá penalizace přečnívání lebky VEN ze siluety,
       ale nulový/minimální trest když silueta přesahuje přes lebku (protože tam jsou vlasy).
  3. Křížově ověří měřítko pomocí 2D kloubů obličeje (`kp2d_det`: uši, oči, nos) přepočtených přes hloubku `Z_head`.
  4. Z vybraných čistých snímků vezme robustní medián (odfiltrování outlierů přes MAD) + `confidence`.
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .contract import HeadPack


# Kalibrační korekce měřítka hlavy (−7.5 %, nastavitelná na jednom místě pro celý head_bridge)
DEFAULT_HEAD_SCALE_CORRECTION: float = 0.925


@dataclass(frozen=True)
class HeadScaleReport:
    scale_final: float
    scale_silhouette: float | None
    scale_kp2d: float | None
    scale_volume_prior: float
    head_height_cm: float
    head_depth_cm: float
    head_to_stature_pct: float
    frames_used: int
    frames_total: int
    mad_pct: float
    confidence: float
    notes: tuple[str, ...] = ()


def compute_volume_prior_scale(
    body_rest_positions: np.ndarray,
    neck_joint_pos: np.ndarray,
    head_joint_pos: np.ndarray,
    head_pack: HeadPack,
) -> tuple[float, tuple[float, float, float]]:
    """Spočte 3D objemové měřítko `(H_orig/H_raw * W_orig/W_raw * D_orig/D_raw)^(1/3)` proti originální hlavě těla."""
    vb = np.asarray(body_rest_positions, dtype=np.float64)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    p_n = np.asarray(neck_joint_pos, dtype=np.float64)
    p_h = np.asarray(head_joint_pos, dtype=np.float64)

    # Originální hlava v tělovém rigu (brada až temeno)
    orig_front = vb[(vb[:, 1] > p_n[1] + 0.03) & (vb[:, 2] > p_n[2] + 0.055)]
    orig_chin_y = float(orig_front[:, 1].min()) if len(orig_front) >= 8 else float(p_h[1] - 0.025)
    orig_crown_y = float(vb[:, 1].max())
    orig_head = vb[vb[:, 1] >= orig_chin_y]
    if len(orig_head) < 20:
        return 1.0, (0.22, 0.16, 0.20)

    h_orig = max(orig_crown_y - orig_chin_y, 0.14)
    w_orig = max(float(orig_head[:, 0].max() - orig_head[:, 0].min()), 0.11)
    d_orig = max(float(orig_head[:, 2].max() - orig_head[:, 2].min()), 0.14)

    # Surový HeadPack (brada až temeno)
    raw_front = vh[(vh[:, 1] > vh[:, 1].min() + 0.07) & (vh[:, 2] > 0.050)]
    raw_chin_y = float(raw_front[:, 1].min()) if len(raw_front) >= 8 else float(vh[:, 1].min() + 0.35 * (vh[:, 1].max() - vh[:, 1].min()))
    raw_crown_y = float(vh[:, 1].max())
    raw_head = vh[vh[:, 1] >= raw_chin_y]

    h_raw = max(raw_crown_y - raw_chin_y, 0.14)
    w_raw = max(float(raw_head[:, 0].max() - raw_head[:, 0].min()), 0.11)
    d_raw = max(float(raw_head[:, 2].max() - raw_head[:, 2].min()), 0.14)

    s_vol = float(((h_orig / h_raw) * (w_orig / w_raw) * (d_orig / d_raw)) ** (1.0 / 3.0))
    # Omezíme i hloubku v profilu (pro reálnou lebku d_orig >= 18 cm), aby lebka nepřerostla profil těla o více než +3 %
    s_cap = (d_orig / d_raw) * 1.03 if d_orig >= 0.18 else s_vol
    s_prior = float(np.clip(min(s_vol, s_cap) * DEFAULT_HEAD_SCALE_CORRECTION, 0.72, 1.15))
    return s_prior, (h_raw, w_raw, d_raw)


def find_gt_masks_for_arrays(arrays_path: pathlib.Path | str) -> pathlib.Path | None:
    """Najde odpovídající `masks.npz` pro daný `arrays.npz` (např. v `ithaca-avatar4/data/nn/real/<video>/`)."""
    ap = pathlib.Path(arrays_path).resolve()
    # Typicky .../meta/<video_name>/segments/<seg>.arrays.npz
    video_name = ap.parent.parent.name if ap.parent.name == "segments" else ap.parent.name
    roots = [
        pathlib.Path("/Users/j/Projects/ithaca-avatar4/data/nn/real"),
        pathlib.Path("/Users/j/Projects/avatar-one/data/nn/real"),
    ]
    for r in roots:
        cand = r / video_name / "masks.npz"
        if cand.is_file():
            return cand
    return None


def _signed_distance_transform(mask_bool: np.ndarray) -> np.ndarray:
    """SDT masky: záporné UVNITŘ masky, kladné MIMO masku (v pixelech)."""
    m_u8 = (mask_bool.astype(np.uint8) > 0).astype(np.uint8)
    dist_out = cv2.distanceTransform(1 - m_u8, cv2.DIST_L2, 5)
    dist_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
    return dist_out - dist_in


def estimate_head_scale_from_video(
    head_pack: HeadPack,
    arrays_path: pathlib.Path | str,
    *,
    masks_path: pathlib.Path | str | None = None,
    body_rest_positions: np.ndarray | None = None,
    neck_joint_pos: np.ndarray | None = None,
    head_joint_pos: np.ndarray | None = None,
    stature_m: float = 1.70,
    max_frames: int = 30,
) -> HeadScaleReport:
    """Spočte přesné 3D měřítko hlavy `s_head` ze siluet videa (`mask` + `skin`) a 2D kloubů obličeje."""
    # 1) 3D objemový prior z tělového rigu (pokud je dostupný)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    if body_rest_positions is not None and neck_joint_pos is not None and head_joint_pos is not None:
        s_prior, (h_raw, w_raw, d_raw) = compute_volume_prior_scale(
            body_rest_positions, neck_joint_pos, head_joint_pos, head_pack
        )
    else:
        raw_front = vh[(vh[:, 1] > vh[:, 1].min() + 0.07) & (vh[:, 2] > 0.050)]
        raw_chin_y = float(raw_front[:, 1].min()) if len(raw_front) >= 8 else float(vh[:, 1].min() + 0.35 * (vh[:, 1].max() - vh[:, 1].min()))
        raw_head = vh[vh[:, 1] >= raw_chin_y]
        h_raw = max(float(vh[:, 1].max() - raw_chin_y), 0.14)
        w_raw = max(float(raw_head[:, 0].max() - raw_head[:, 0].min()), 0.11)
        d_raw = max(float(raw_head[:, 2].max() - raw_head[:, 2].min()), 0.14)
        s_prior = float(np.clip((0.130 * stature_m) / h_raw, 0.80, 1.15))

    notes: list[str] = []
    ap = pathlib.Path(arrays_path)
    if not ap.is_file():
        return HeadScaleReport(
            scale_final=round(s_prior, 4),
            scale_silhouette=None,
            scale_kp2d=None,
            scale_volume_prior=round(s_prior, 4),
            head_height_cm=round(h_raw * s_prior * 100.0, 2),
            head_depth_cm=round(d_raw * s_prior * 100.0, 2),
            head_to_stature_pct=round(h_raw * s_prior / max(stature_m, 0.5) * 100.0, 2),
            frames_used=0,
            frames_total=0,
            mad_pct=0.0,
            confidence=0.0,
            notes=("arrays.npz nenalezen — použit 3D objemový prior",),
        )

    arr = np.load(ap, allow_pickle=True)
    if "head_pos_cam" not in arr or "head_rot_cam" not in arr or "cam_fx" not in arr:
        return HeadScaleReport(
            scale_final=round(s_prior, 4),
            scale_silhouette=None,
            scale_kp2d=None,
            scale_volume_prior=round(s_prior, 4),
            head_height_cm=round(h_raw * s_prior * 100.0, 2),
            head_depth_cm=round(d_raw * s_prior * 100.0, 2),
            head_to_stature_pct=round(h_raw * s_prior / max(stature_m, 0.5) * 100.0, 2),
            frames_used=0,
            frames_total=0,
            mad_pct=0.0,
            confidence=0.0,
            notes=("arrays.npz neobsahuje head_pos_cam / cam_fx — použit 3D objemový prior",),
        )

    frames_arr = np.asarray(arr["frame"], dtype=np.int64)
    head_pos_cam = np.asarray(arr["head_pos_cam"], dtype=np.float64)
    head_rot_cam = np.asarray(arr["head_rot_cam"], dtype=np.float64)
    cam_fx = np.asarray(arr["cam_fx"], dtype=np.float64)
    cam_fy = np.asarray(arr["cam_fy"], dtype=np.float64)
    cam_cx = np.asarray(arr["cam_cx"], dtype=np.float64)
    cam_cy = np.asarray(arr["cam_cy"], dtype=np.float64)
    kp2d_det = np.asarray(arr["kp2d_det"], dtype=np.float64) if "kp2d_det" in arr else None
    kp2d_score = np.asarray(arr["kp2d_det_score"], dtype=np.float64) if "kp2d_det_score" in arr else None
    T_total = len(frames_arr)

    # Pivot hlavy v `arrays.npz` (`head_pos_cam`) leží přesně v kloubu krku (`kp2d[6]`)!
    # Najdeme nejužší střed krku HeadPacku jako lokální pivot `c_neck_pivot` (shodně s graft.py)
    hy_min, hy_max = float(vh[:, 1].min()), float(vh[:, 1].max())
    raw_h_all = max(hy_max - hy_min, 0.12)
    best_sp = 1e9
    c_neck_pivot = np.array([0.0, hy_min + 0.24 * raw_h_all, 0.0], dtype=np.float64)
    for frac in np.linspace(0.16, 0.30, 15):
        yh = hy_min + float(frac) * raw_h_all
        mh = np.abs(vh[:, 1] - yh) <= 0.008
        if int(mh.sum()) < 16:
            continue
        ptsh = vh[mh]
        sp = max(0.5 * (float(ptsh[:, 0].max()) - float(ptsh[:, 0].min())),
                 0.5 * (float(ptsh[:, 2].max()) - float(ptsh[:, 2].min())))
        if sp < best_sp:
            best_sp = sp
            c_neck_pivot = np.array([
                0.5 * (float(ptsh[:, 0].min()) + float(ptsh[:, 0].max())),
                yh,  # střed nejužšího válce krku (odpovídá head_pos_cam)
                0.5 * (float(ptsh[:, 2].min()) + float(ptsh[:, 2].max())),
            ], dtype=np.float64)

    raw_front = vh[(vh[:, 1] > hy_min + 0.07) & (vh[:, 2] > 0.050)]
    raw_chin_y = float(raw_front[:, 1].min()) if len(raw_front) >= 8 else float(hy_min + 0.35 * raw_h_all)
    skull_mask = vh[:, 1] >= raw_chin_y - 0.015
    V_skull = vh[skull_mask]
    step_v = max(1, len(V_skull) // 600)
    V_sub = V_skull[::step_v].copy()
    V_loc = V_sub - c_neck_pivot[None, :]
    # Zóna vlasů (temeno a zátylek: nad obočím a za čelem) vs. zóna obličeje/čela/brady (bez vlasů!)
    c_skull_y = float(raw_chin_y + 0.45 * h_raw)
    c_skull_z = 0.5 * (float(V_skull[:, 2].min()) + float(V_skull[:, 2].max()))
    is_hair_zone = (V_sub[:, 1] > c_skull_y + 0.035) | (V_sub[:, 2] < c_skull_z - 0.020)
    is_face_zone = ~is_hair_zone

    # 2) Asymetrický 3D→2D fit do GT siluety (`mask` + `skin`)
    mp = pathlib.Path(masks_path) if masks_path else find_gt_masks_for_arrays(ap)
    sil_scales: list[float] = []
    sil_weights: list[float] = []

    if mp is not None and mp.is_file():
        mdata = np.load(mp, allow_pickle=True)
        m_frames = np.asarray(mdata["frame"], dtype=np.int64)
        m_masks = mdata["mask"]
        m_skins = mdata["skin"] if "skin" in mdata else None
        f_to_idx = {int(f): idx for idx, f in enumerate(m_frames)}
        H_m, W_m = int(m_masks.shape[1]), int(m_masks.shape[2])

        # Vybereme až `max_frames` rovnoměrně rozmístěných snímků
        sample_ts = np.linspace(0, T_total - 1, min(T_total, max_frames)).astype(int)
        s_grid = np.linspace(0.74, 1.22, 49)

        for ti in sample_ts:
            fnum = int(frames_arr[ti])
            if fnum not in f_to_idx:
                continue
            z_cam = float(head_pos_cam[ti, 2])
            if not np.isfinite(z_cam) or z_cam < 0.6:
                continue
            fx, fy, cx, cy = float(cam_fx[ti]), float(cam_fy[ti]), float(cam_cx[ti]), float(cam_cy[ti])
            # Projekce středu hlavy do obrazu (ověřit, že hlava není uříznutá okrajem!)
            u_c = fx * float(head_pos_cam[ti, 0]) / z_cam + cx
            v_c = fy * float(head_pos_cam[ti, 1]) / z_cam + cy
            # Škálování souřadnic z kamery na rozlišení masky (pokud se liší)
            sx_img = float(W_m) / max(2.0 * cx, 1.0)
            sy_img = float(H_m) / max(2.0 * cy, 1.0)
            u_cm, v_cm = u_c * sx_img, v_c * sy_img
            if u_cm < 18 or u_cm > W_m - 18 or v_cm < 18 or v_cm > H_m - 18:
                continue

            mi = f_to_idx[fnum]
            mask_t = np.asarray(m_masks[mi], dtype=bool)
            if int(mask_t.sum()) < 400:
                continue
            sdt_mask = _signed_distance_transform(mask_t)
            skin_t = np.asarray(m_skins[mi], dtype=bool) if m_skins is not None else None
            sdt_skin = _signed_distance_transform(skin_t) if (skin_t is not None and int(skin_t.sum()) > 80) else None

            # Rotace hlavy v kameře (OpenCV/camera frame: +X doprava, +Y dolů, +Z dopředu)
            R_cam = Rotation.from_rotvec(head_rot_cam[ti]).as_matrix()
            # V_loc je v (+X vlevo/vpravo, +Y nahoru, +Z dopředu); `head_rot_cam` převádí lokální hlavu do kamery
            V_rot = V_loc @ R_cam.T
            p_c = head_pos_cam[ti]

            # Změříme kvalitu zarovnání středu hlavy (malý 2D posun u_off, v_off kolem projekce kvůli konvenci pivotu)
            best_loss = 1e18
            best_s = s_prior
            losses = np.empty(len(s_grid), dtype=np.float64)
            for si, s_val in enumerate(s_grid):
                P3 = p_c[None, :] + float(s_val) * V_rot
                zz = np.maximum(P3[:, 2], 0.2)
                uu = (fx * P3[:, 0] / zz + cx) * sx_img
                vv = (fy * P3[:, 1] / zz + cy) * sy_img
                ui = np.clip(np.round(uu).astype(np.int32), 0, W_m - 1)
                vi = np.clip(np.round(vv).astype(np.int32), 0, H_m - 1)

                # Okrajové body projekce hlavy (extremální body v 16 směrech v 2D obraze kolem těžiště)
                du = uu - uu.mean()
                dv = vv - vv.mean()
                ang = np.arctan2(dv, du)
                r2d = np.hypot(du, dv)
                # 16 úhlových sektorů kolem hlavy -> najdeme nejvzdálenější vrchol projekce v každém sektoru (= silueta lebky!)
                sec = np.clip(((ang + np.pi) / (2.0 * np.pi) * 16.0).astype(np.int32), 0, 15)
                err_sum = 0.0
                err_cnt = 0.0
                for sc_i in range(16):
                    ms = sec == sc_i
                    if not np.any(ms):
                        continue
                    idx_sec = np.flatnonzero(ms)
                    k_out = idx_sec[int(np.argmax(r2d[idx_sec]))]
                    d_m = float(sdt_mask[vi[k_out], ui[k_out]])
                    if is_hair_zone[k_out]:
                        # ASYMETRICKÁ ZÓNA VLASŮ:
                        # - lebka přečnívá VEN ze siluety (d_m > 0) -> tvrdý trest (3.5x)
                        # - silueta přečnívá přes lebku (d_m < 0, vlasy!) -> jen lehký trest za extrémní poddimenzování (> 10 px)
                        if d_m > 0.0:
                            err_sum += 3.5 * (d_m * d_m)
                        elif d_m < -10.0:
                            err_sum += 0.15 * ((d_m + 10.0) ** 2)
                        err_cnt += 1.0
                    else:
                        # OBLIČEJOVÁ / SPODNÍ ZÓNA (BEZ VLASŮ):
                        # Oboustranná shoda s okrajem siluety (přečnívání ven 2.5x, mezera dovnitř 1.0x)
                        if d_m > 0.0:
                            err_sum += 2.5 * (d_m * d_m)
                        else:
                            err_sum += 1.0 * (d_m * d_m)
                        # Bonusová kotva na masku kůže (pokud je k dispozici v okolí obličeje)
                        if sdt_skin is not None:
                            d_sk = float(sdt_skin[vi[k_out], ui[k_out]])
                            if abs(d_sk) < 12.0:
                                err_sum += 0.35 * (d_sk * d_sk)
                        err_cnt += 1.0
                l_val = err_sum / max(err_cnt, 1.0)
                losses[si] = l_val
                if l_val < best_loss:
                    best_loss = l_val
                    best_s = float(s_val)

            # Přijmeme snímek jen pokud má ostré minimum a rozumnou chybu (< 36 px^2, tj. RMSE < 6 px)
            if best_loss < 36.0 and 0.76 <= best_s <= 1.20:
                # Váha podle rozlišení hlavy v pixelech (větší hlava v obraze = přesnější měření!)
                head_px = (fx * h_raw / z_cam) * sx_img
                if head_px >= 22.0:
                    w_f = float(min(head_px / 60.0, 2.0) / max(1.0 + best_loss * 0.15, 1.0))
                    sil_scales.append(best_s)
                    sil_weights.append(w_f)
    else:
        notes.append("GT masks.npz nenalezen — měřeno bez siluety")

    # 3) Křížová kontrola z 2D kloubů obličeje (`kp2d_det`: 1=eye_l, 2=eye_r, 3=ear_l, 4=ear_r, 5=head_top, 6=neck)
    kp_scales: list[float] = []
    if kp2d_det is not None:
        # Anatomická vzdálenost ucho-ucho ~ 0.88 * w_raw, oko-oko ~ 0.39 * w_raw
        for ti in range(T_total):
            z_cam = float(head_pos_cam[ti, 2])
            if not np.isfinite(z_cam) or z_cam < 0.6:
                continue
            fx = float(cam_fx[ti])
            kpt = kp2d_det[ti]
            sc_t = kp2d_score[ti] if kp2d_score is not None else np.ones(len(kpt))
            # Uši (3, 4) — spolehlivé na čelních pohledech (když obě uši mají score >= 0.55)
            if len(kpt) > 5 and sc_t[3] >= 0.55 and sc_t[4] >= 0.55 and np.isfinite(kpt[[3, 4]]).all():
                d_ear_px = float(np.linalg.norm(kpt[3] - kpt[4]))
                d_ear_m = d_ear_px * z_cam / max(fx, 1.0)
                if 0.10 <= d_ear_m <= 0.21:
                    s_e = d_ear_m / (0.88 * w_raw)
                    if 0.75 <= s_e <= 1.22:
                        kp_scales.append(float(s_e))

    # 4) Robustní agregace přes MAD (odfiltrování outlierů)
    scale_sil: float | None = None
    mad_pct = 0.0
    frames_used = 0
    if len(sil_scales) >= 3:
        arr_s = np.asarray(sil_scales, dtype=np.float64)
        arr_w = np.asarray(sil_weights, dtype=np.float64)
        med = float(np.median(arr_s))
        mad = float(np.median(np.abs(arr_s - med)))
        inlier = np.abs(arr_s - med) <= max(2.2 * mad, 0.03)
        arr_s_in = arr_s[inlier]
        arr_w_in = arr_w[inlier]
        frames_used = int(len(arr_s_in))
        scale_sil = float(np.sum(arr_s_in * arr_w_in) / max(np.sum(arr_w_in), 1e-8))
        mad_pct = float(mad / max(med, 1e-4) * 100.0)
    elif len(sil_scales) > 0:
        scale_sil = float(np.median(sil_scales))
        frames_used = len(sil_scales)
        mad_pct = 5.0

    scale_kp: float | None = float(np.median(kp_scales)) if len(kp_scales) >= 3 else None

    # Výpočet spolehlivosti (confidence) a finálního bezpečného měřítka
    if scale_sil is not None and frames_used >= 3:
        conf_n = min(1.0, frames_used / 12.0)
        conf_mad = float(np.clip(1.0 - mad_pct / 12.0, 0.25, 1.0))
        confidence = float(np.clip(0.85 * conf_n * conf_mad, 0.15, 0.95))
        if scale_kp is not None:
            # Křížová kontrola: pokud se silueta a klouby obličeje shodují do 8 %, zvýšíme confidence
            diff_kp = abs(scale_sil - scale_kp) / max(scale_sil, 1e-4)
            if diff_kp <= 0.08:
                confidence = min(0.98, confidence + 0.10)
                s_meas = 0.78 * scale_sil + 0.22 * scale_kp
            else:
                notes.append(f"Rozdíl silueta ({scale_sil:.3f}) vs kp2d ({scale_kp:.3f}) = {diff_kp*100:.1f}%")
                s_meas = 0.85 * scale_sil + 0.15 * scale_kp
        else:
            s_meas = scale_sil
        # Bayesovské smíchání s 3D objemovým priorem podle confidence + kalibrační konstanta
        s_final = float(confidence * (s_meas * DEFAULT_HEAD_SCALE_CORRECTION) + (1.0 - confidence) * s_prior)
    elif scale_kp is not None:
        confidence = 0.45
        s_final = float(0.45 * (scale_kp * DEFAULT_HEAD_SCALE_CORRECTION) + 0.55 * s_prior)
        notes.append("Použita kombinace kp2d + 3D objemový prior (chybí silueta)")
    else:
        confidence = 0.0
        s_final = s_prior
        notes.append("Nedostatek validních snímků — použit 3D objemový prior")

    s_final = float(np.clip(s_final, 0.72, 1.15))
    return HeadScaleReport(
        scale_final=round(s_final, 4),
        scale_silhouette=round(scale_sil, 4) if scale_sil is not None else None,
        scale_kp2d=round(scale_kp, 4) if scale_kp is not None else None,
        scale_volume_prior=round(s_prior, 4),
        head_height_cm=round(h_raw * s_final * 100.0, 2),
        head_depth_cm=round(d_raw * s_final * 100.0, 2),
        head_to_stature_pct=round(h_raw * s_final / max(stature_m, 0.5) * 100.0, 2),
        frames_used=frames_used,
        frames_total=T_total,
        mad_pct=round(mad_pct, 2),
        confidence=round(confidence, 3),
        notes=tuple(notes),
    )
