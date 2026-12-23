"""H1–H7 + C10 pomocné funkce pro `refine_segment` a `balloon_fit` (2D švih chodidel, uvolnění otoček,
hradlo podlahy, hloubkové škálování metrických priorů, okrajové rozšíření B-spline a limit skoku yaw).

Port z `ithaca-avatar4` (`8fe163e` CLAUDE_REVIEW6 H1–H7 + `e3bb156` C10 mocap limity 320 °/s a 1800 °/s²).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation as _Rot

from avatar_one.sdk.core.bspline import _smooth_1d_tridiag

# C10 (`e3bb156`): p99.5 rychlosti a zrychlení natočení pánve/ramen z CMU mocapu
YAW_LIM_DEG_S: float = 320.0
YAW_ACC_LIM_DEG_S2: float = 1800.0


def _morph_clean(mask: np.ndarray, min_run: int = 4, max_gap: int = 6) -> np.ndarray:
    """Hystereze 1D binární masky: zacelí mezery <= `max_gap` a odstraní ostrůvky < `min_run`."""
    m = np.asarray(mask, dtype=bool).copy()
    T = len(m)
    if T < 3:
        return m
    for target_val, lim in ((False, max_gap), (True, min_run)):
        i = 0
        while i < T:
            if m[i] != target_val:
                i += 1
                continue
            j = i
            while j < T and m[j] == target_val:
                j += 1
            if (not target_val) and i > 0 and j < T and (j - i) <= lim:
                m[i:j] = True
            elif target_val and (j - i) < lim:
                m[i:j] = False
            i = j
    return m


def _normalize_floor_n(floor_n: np.ndarray | None) -> np.ndarray:
    """Normalizuje jednotkový vektor 'nahoru' podlahy v OpenCV souřadnicích kamery (výchozí [0, -1, 0])."""
    if floor_n is None:
        return np.array([0.0, -1.0, 0.0], dtype=np.float32)
    n = np.asarray(floor_n, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-6:
        return np.array([0.0, -1.0, 0.0], dtype=np.float32)
    return (n / norm).astype(np.float32)


def _lower_body_visibility(
    w_obs: np.ndarray,
    ix: dict[str, int],
    uv_obs: np.ndarray | None = None,
    img_w: float | None = None,
    img_h: float | None = None,
    thr: float = 0.35,
) -> np.ndarray:
    """H7: Per-frame váha viditelnosti dolní poloviny těla `vis_lower_t ∈ [0, 1]` s okrajovým ořezem."""
    T = len(w_obs)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    valid = np.asarray(w_obs, dtype=np.float32) > float(thr)
    if uv_obs is not None and img_w is not None and img_h is not None and float(img_w) > 0.0 and float(img_h) > 0.0:
        uv = np.asarray(uv_obs, dtype=np.float32)
        wf, hf = float(img_w), float(img_h)
        in_raw = np.isfinite(uv).all(-1) & (uv[..., 0] >= 0.0) & (uv[..., 0] <= wf) & (uv[..., 1] >= 0.0) & (uv[..., 1] <= hf)
        n_val = int(valid.sum())
        if not (n_val > 0 and int((valid & ~in_raw).sum()) > 0.5 * n_val):
            ex, ey = max(3.0, 0.008 * wf), max(4.0, 0.015 * hf)
            valid &= in_raw & (uv[..., 0] > ex) & (uv[..., 0] < wf - ex) & (uv[..., 1] < hf - ey)

    def _v(nm: str) -> np.ndarray:
        k = ix.get(nm)
        return valid[:, k].astype(np.float32) if k is not None else np.zeros(T, dtype=np.float32)

    hip_v = 0.5 * (_v("hip_l") + _v("hip_r"))
    knee_v = 0.5 * (_v("knee_l") + _v("knee_r"))
    foot_v = 0.5 * (
        np.maximum(np.maximum(_v("ankle_l"), _v("heel_l")), _v("toe_l"))
        + np.maximum(np.maximum(_v("ankle_r"), _v("heel_r")), _v("toe_r"))
    )
    vis = np.clip(0.25 * hip_v + 0.35 * knee_v + 0.40 * foot_v, 0.0, 1.0).astype(np.float32)
    if T >= 5:
        vis = np.convolve(np.pad(vis, (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid").astype(np.float32)
    return np.clip(vis, 0.0, 1.0).astype(np.float32)


def _estimate_full_hpx(
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    ix: dict[str, int],
    img_h: float | None = None,
    img_w: float | None = None,
) -> np.ndarray:
    """Per-frame anatomický odhad celkové výšky postavy v pixelech `hpx_t (T,)` i pro oříznuté záběry."""
    uv = np.asarray(uv_obs, dtype=np.float64)
    w = np.asarray(w_obs, dtype=np.float64)
    T = len(uv)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    vis_lower = _lower_body_visibility(w, ix, uv_obs=uv, img_w=img_w, img_h=img_h)
    ys = np.where(w > 0.0, uv[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    h_raw = np.full(T, np.nan, dtype=np.float64)
    if has_y.any():
        h_raw[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)

    thr = 0.30
    ish_l, ish_r = ix.get("shoulder_l"), ix.get("shoulder_r")
    iht, ink = ix.get("head_top"), ix.get("neck")
    iel_l, iel_r = ix.get("elbow_l"), ix.get("elbow_r")
    h_out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ests: list[float] = []
        if ish_l is not None and ish_r is not None and w[t, ish_l] > thr and w[t, ish_r] > thr:
            d_sh = float(np.linalg.norm(uv[t, ish_l] - uv[t, ish_r]))
            if d_sh > 5.0:
                ests.append(d_sh / 0.23)
        if iht is not None and ink is not None and w[t, iht] > thr and w[t, ink] > thr:
            d_hn = float(np.linalg.norm(uv[t, iht] - uv[t, ink]))
            if d_hn > 5.0:
                ests.append(d_hn / 0.17)
        if ish_l is not None and ish_r is not None and iel_l is not None and iel_r is not None:
            if min(w[t, ish_l], w[t, ish_r], w[t, iel_l], w[t, iel_r]) > thr:
                d_se = float(np.linalg.norm(0.5 * (uv[t, ish_l] + uv[t, ish_r]) - 0.5 * (uv[t, iel_l] + uv[t, iel_r])))
                if d_se > 5.0:
                    ests.append(d_se / 0.18)
        hr = float(h_raw[t]) if np.isfinite(h_raw[t]) and h_raw[t] > 20.0 else np.nan
        ha = float(np.median(ests)) if ests else np.nan
        vl = float(vis_lower[t])
        h_out[t] = (vl * hr + (1.0 - vl) * max(hr, ha)) if (np.isfinite(hr) and np.isfinite(ha)) else (ha if np.isfinite(ha) else hr)

    fb = float(np.nanmedian(h_out)) if np.isfinite(h_out).any() else (
        max(float(img_h) * 0.5, 50.0) if img_h is not None and float(img_h) > 0.0 else 200.0
    )
    return np.maximum(np.where(np.isfinite(h_out) & (h_out > 20.0), h_out, max(fb, 50.0)), 50.0).astype(np.float32)


def resolve_floor_gate(
    cam: dict | None,
    floor_n: np.ndarray | None,
    vis_lower_np: np.ndarray | None,
    f_t: np.ndarray,
    cy_t: np.ndarray,
    img_h: float | None = None,
) -> tuple[np.ndarray, bool]:
    """H3: Hradlo podlahy — vypne podlahu u ořezu nohou, neplatné výšky kamery (<0,2 m / >3 m),
    zástupné geometrie ingestu (1,2 m / 0° / 0°) a nekalibrovaných teleobjektivů (`f > 3·H_img`)."""
    fn_default = _normalize_floor_n(floor_n)
    if vis_lower_np is not None and len(vis_lower_np) > 0:
        if int((np.asarray(vis_lower_np, dtype=np.float32) >= 0.35).sum()) < min(3, len(vis_lower_np)):
            return fn_default, False
    h_img = float(img_h) if (img_h is not None and float(img_h) > 0.0) else (2.0 * float(np.median(cy_t)) if len(cy_t) > 0 else 0.0)
    f_med = float(np.median(f_t)) if len(f_t) > 0 else 0.0

    if isinstance(cam, dict):
        if cam.get("geom_known") is False or cam.get("geom_source") == "assumed_ingest" or bool(cam.get("tele_likely")):
            return fn_default, False
        intr = cam.get("intrinsics") if isinstance(cam.get("intrinsics"), dict) else {}
        f_val = float(intr["f_px"]) if ("f_px" in intr and intr["f_px"] is not None) else f_med
        h_val = (2.0 * float(intr["cy"])) if ("cy" in intr and intr["cy"] is not None and float(intr["cy"]) > 0) else h_img
        if h_val > 0.0 and f_val > 3.0 * h_val:
            return fn_default, False
        pw = cam.get("pose_world")
        if isinstance(pw, dict):
            if pw.get("geom_known") is False or pw.get("geom_source") == "assumed_ingest":
                return fn_default, False
            if "rotvec" not in pw or "position_m" not in pw:
                return fn_default, False
            cam_h = float(pw.get("height_m", pw["position_m"][1]))
            tilt_d, roll_d = float(pw.get("tilt_deg", 0.0)), float(pw.get("roll_deg", 0.0))
            src_s = str(pw.get("source", "")).lower()
            if abs(cam_h - 1.2) < 1e-3 and abs(tilt_d) < 1e-3 and abs(roll_d) < 1e-3 and ("podlaha" not in src_s and "ground" not in src_s):
                return fn_default, False
            if (not np.isfinite(cam_h)) or cam_h < 0.20 or cam_h > 3.0:
                return fn_default, False
            if floor_n is None:
                R_wc = _Rot.from_rotvec(np.asarray(pw["rotvec"], dtype=np.float64)).as_matrix()
                fn_cam = -R_wc[1].astype(np.float32) if R_wc[1, 1] > 0 else R_wc[1].astype(np.float32)
                return _normalize_floor_n(fn_cam), True
            return fn_default, True

    if floor_n is None and h_img > 0.0 and f_med > 3.0 * h_img:
        return fn_default, False
    return fn_default, True


def _pelvis_yaw_deg_and_rate(
    X0: np.ndarray,
    ix: dict[str, int],
    fps: float,
    floor_n: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rozvinutý úhel natočení pánve (deg) kolem `floor_n` a vyhlazená rychlost otáčení (deg/s, okno ~7 snímků)."""
    T = len(X0)
    if T < 2 or "hip_l" not in ix or "hip_r" not in ix:
        return np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    vh = (X0[:, ix["hip_l"]] - X0[:, ix["hip_r"]]).astype(np.float64)
    up = _normalize_floor_n(floor_n).astype(np.float64)
    vh_h = vh - (vh @ up)[:, None] * up[None, :]
    vh_h /= np.maximum(np.linalg.norm(vh_h, axis=-1, keepdims=True), 1e-6)
    dyaw = np.degrees(np.arctan2(np.cross(vh_h[:-1], vh_h[1:]) @ up, np.clip((vh_h[:-1] * vh_h[1:]).sum(-1), -1.0, 1.0)))
    yaw_deg = np.concatenate([[0.0], np.cumsum(dyaw)]).astype(np.float32)
    yaw_dps = np.zeros(T, dtype=np.float32)
    yaw_dps[1:] = np.abs(np.diff(yaw_deg)) * float(fps)
    yaw_dps[0] = yaw_dps[1]
    k = min(7, T)
    return yaw_deg, np.convolve(yaw_dps, np.ones(k) / k, mode="same").astype(np.float32)


def _detect_foot_2d_swing(
    uv_obs: np.ndarray | None,
    w_obs: np.ndarray | None,
    ix: dict[str, int],
    hpx_arr: np.ndarray | None = None,
    conf_thr: float = 0.35,
    lift_thr: float = 0.030,
    spd_thr: float = 0.015,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """H2: Nezávislá 2D detekce švihu pro L a P nohu z `uv_obs` (`ankle/heel/toe`)."""
    if uv_obs is None or w_obs is None or len(uv_obs) == 0:
        return [], [], []
    T = len(uv_obs)
    if hpx_arr is None:
        ys = np.where(w_obs > 0, uv_obs[..., 1], np.nan)
        has_y = np.isfinite(ys).any(axis=1)
        hpx = np.full(T, np.nan, dtype=np.float64)
        if has_y.any():
            hpx[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)
        hmed = float(np.nanmedian(hpx)) if np.isfinite(hpx).any() else 200.0
        hpx_f = np.where(np.isfinite(hpx) & (hpx > 20.0), hpx, max(hmed, 50.0)).astype(np.float32)
    else:
        hpx_f = np.maximum(np.asarray(hpx_arr, dtype=np.float32), 20.0)

    win_half = 20
    swings, lifts, spds = [], [], []
    for side in ("l", "r"):
        k_ank, k_heel, k_toe = ix.get(f"ankle_{side}"), ix.get(f"heel_{side}"), ix.get(f"toe_{side}")
        kps = [k for k in (k_ank, k_heel, k_toe) if k is not None]
        if not kps:
            swings.append(np.zeros(T, dtype=bool))
            lifts.append(np.zeros(T, dtype=np.float32))
            spds.append(np.zeros(T, dtype=np.float32))
            continue
        lift_per: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        spd_per: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k_i in kps:
            ok = w_obs[:, k_i] > conf_thr
            y = uv_obs[:, k_i, 1].astype(np.float32)
            l_k, s_k = np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
            if ok.any():
                y_seg = float(np.percentile(y[ok], 90))
                for t in range(T):
                    if not ok[t]:
                        continue
                    t0, t1 = max(0, t - win_half), min(T, t + win_half + 1)
                    ok_w = ok[t0:t1]
                    y_base = float(np.percentile(y[t0:t1][ok_w], 90)) if int(ok_w.sum()) >= 5 else y_seg
                    l_k[t] = max(0.0, (y_base - float(y[t])) / float(hpx_f[t]))
                if T > 1:
                    both = ok[1:] & ok[:-1]
                    d_uv = np.linalg.norm(uv_obs[1:, k_i] - uv_obs[:-1, k_i], axis=-1) / hpx_f[1:]
                    s_k[1:] = np.where(both, d_uv, 0.0)
                    s_k[0] = s_k[1]
            lift_per[k_i], spd_per[k_i] = (l_k, ok), (s_k, ok)

        lift_s = lift_per[k_ank][0].copy() if k_ank is not None else np.zeros(T, dtype=np.float32)
        spd_s = spd_per[k_ank][0].copy() if k_ank is not None else np.zeros(T, dtype=np.float32)
        ht_keys = [k for k in (k_heel, k_toe) if k is not None]
        if ht_keys:
            l_sum, s_sum, cnt = np.zeros(T, np.float32), np.zeros(T, np.float32), np.zeros(T, np.float32)
            for k_i in ht_keys:
                ok_k = lift_per[k_i][1].astype(np.float32)
                l_sum += lift_per[k_i][0] * ok_k
                s_sum += spd_per[k_i][0] * ok_k
                cnt += ok_k
            has_ht = cnt > 0
            lift_s = np.where(has_ht, np.maximum(lift_s, l_sum / np.maximum(cnt, 1.0)), lift_s)
            spd_s = np.where(has_ht, np.maximum(spd_s, s_sum / np.maximum(cnt, 1.0)), spd_s)
        swings.append((lift_s > lift_thr) | (spd_s > spd_thr))
        lifts.append(lift_s)
        spds.append(spd_s)
    return swings, lifts, spds


def _detect_foot_anchors(
    X0: np.ndarray,
    ix: dict[str, int],
    fps: float,
    contact_prob: np.ndarray | None = None,
    floor_n: np.ndarray | None = None,
    lock_standing_horiz: bool = False,
    lower_vis: np.ndarray | None = None,
    uv_obs: np.ndarray | None = None,
    w_obs: np.ndarray | None = None,
    hpx_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """H1+H2: Detekce opory chodidel podél `floor_n` s 2D detekcí švihu a uvolněním při otočkách."""
    T = len(X0)
    fn = _normalize_floor_n(floor_n)
    F = X0[:, [ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r")]]
    pel = 0.5 * (X0[:, ix["hip_l"]] + X0[:, ix["hip_r"]])

    vp = np.zeros(T, dtype=np.float32)
    if T > 1:
        vp[1:] = np.linalg.norm(np.diff(pel, axis=0), axis=-1) * float(fps)
        vp[0] = vp[1]
    vps = np.convolve(vp, np.ones(min(7, T)) / min(7, T), mode="same")
    F_h = np.einsum("tfi,i->tf", F, fn)
    F_horiz = F - F_h[..., None] * fn[None, None, :]
    yaw_deg, yaw_dps_s = _pelvis_yaw_deg_and_rate(X0, ix, fps, floor_n=fn)

    standing = _morph_clean((vps < 0.18) & (yaw_dps_s < 30.0) & (((pel @ fn) - F_h.min(axis=1)) >= 0.62), min_run=5, max_gap=2)
    turning_25 = np.array(
        [float(np.max(yaw_deg[max(0, t - 5):min(T, t + 6)]) - np.min(yaw_deg[max(0, t - 5):min(T, t + 6)])) > 25.0 for t in range(T)],
        dtype=bool,
    ) if T > 2 else np.zeros(T, dtype=bool)
    swings_2d, lifts_2d, spds_2d = _detect_foot_2d_swing(uv_obs, w_obs, ix, hpx_arr=hpx_arr)
    has_2d_swing = len(swings_2d) == 2

    vf = np.zeros((T, 4), dtype=np.float32)
    if T > 1:
        vf[1:] = np.linalg.norm(np.diff(F_horiz, axis=0), axis=-1) * float(fps)
        vf[0] = vf[1]
    if T >= 3:
        for j in range(4):
            vf[:, j] = np.convolve(vf[:, j], np.ones(3) / 3.0, mode="same")

    lv_ok = (np.asarray(lower_vis, dtype=np.float32) >= 0.5) if (lower_vis is not None and len(lower_vis) == T) else None
    h_ground = float(np.percentile((F_h[lv_ok] if (lv_ok is not None and lv_ok.any()) else F_h).min(axis=1), 5))
    target = F.copy()
    w_xz = np.zeros((T, 4), dtype=np.float32)
    w_y = np.zeros((T, 4), dtype=np.float32)
    w_vel = np.zeros((T, 4), dtype=np.float32)

    side_specs = ((0, 2), (1, 3))
    c_masks, dh_sides, fv_sides = [], [], []
    for si, side_idx in enumerate(side_specs):
        f_h = np.minimum(F_h[:, side_idx[0]], F_h[:, side_idx[1]])
        f_v = np.minimum(vf[:, side_idx[0]], vf[:, side_idx[1]])
        above_g = f_h - h_ground
        f_h_ref = f_h[lv_ok] if (lv_ok is not None and lv_ok.any()) else f_h
        f_min = min(float(np.percentile(f_h_ref, 10)), h_ground + 0.05)
        rng_h = max(0.0, float(np.percentile(f_h_ref, 95)) - f_min)
        dh = np.maximum(0.0, f_h - f_min)
        thr_near = float(np.clip(0.40 * rng_h, 0.018, 0.035)) if rng_h > 0.025 else 0.040
        thr_walk = float(np.clip(0.45 * rng_h, 0.025, 0.050)) if rng_h > 0.025 else 0.055

        raw_c = (standing & (dh < thr_near) & (above_g < 0.075)) | ((~standing) & (dh < thr_walk) & (above_g < 0.075) & (f_v < 0.60))
        if contact_prob is not None and len(contact_prob) == T:
            p_side = np.maximum(contact_prob[:, side_idx[0]], contact_prob[:, side_idx[1]])
            raw_c |= (~standing) & (p_side > 0.60) & (dh < thr_walk) & (above_g < 0.075) & (f_v < 0.70)
        if has_2d_swing:
            raw_c &= ~swings_2d[si]
        c_mask = _morph_clean(raw_c, min_run=3, max_gap=2)
        if has_2d_swing:
            c_mask &= ~swings_2d[si]
        c_masks.append(c_mask)
        dh_sides.append(dh)
        fv_sides.append(f_v)

    both_turn = turning_25 & c_masks[0] & c_masks[1]
    if both_turn.any():
        sc_l_arr = (lifts_2d[0] + 2.0 * spds_2d[0]) if has_2d_swing else np.zeros(T, dtype=np.float32)
        sc_r_arr = (lifts_2d[1] + 2.0 * spds_2d[1]) if has_2d_swing else np.zeros(T, dtype=np.float32)
        if T >= 5:
            ker = np.ones(5, dtype=np.float32) / 5.0
            sc_l_arr = np.convolve(np.pad(sc_l_arr, (2, 2), mode="edge"), ker, mode="valid")
            sc_r_arr = np.convolve(np.pad(sc_r_arr, (2, 2), mode="edge"), ker, mode="valid")
        for t in np.nonzero(both_turn)[0]:
            sc_l, sc_r = float(sc_l_arr[t]), float(sc_r_arr[t])
            if abs(sc_l - sc_r) < 1e-4:
                sc_l = float(dh_sides[0][t] + 0.1 * fv_sides[0][t])
                sc_r = float(dh_sides[1][t] + 0.1 * fv_sides[1][t])
            c_masks[0 if sc_l >= sc_r else 1][t] = False

    for si, side_idx in enumerate(side_specs):
        c_mask = c_masks[si]
        i = 0
        while i < T:
            if not c_mask[i]:
                i += 1
                continue
            j = i
            while j < T and c_mask[j]:
                j += 1
            seg_stand = bool(standing[i:j].mean() >= 0.5)
            spread_thr = 0.14 if (turning_25[i:j].any() and float(vps[i:j].mean()) < 0.25) else 0.09
            for fi in side_idx:
                seg_h, seg_horiz = F_h[i:j, fi], F_horiz[i:j, fi]
                h_med = float(np.median(seg_h))
                h_anch = h_ground if abs(h_med - h_ground) < 0.06 else h_med
                w_vel[i:j, fi] = 1.0
                if seg_stand and not lock_standing_horiz:
                    target[i:j, fi] = seg_horiz + h_anch * fn[None, :]
                    w_y[i:j, fi], w_xz[i:j, fi] = 0.5, 0.0
                else:
                    w_y[i:j, fi] = 1.0
                    horiz_med = np.median(seg_horiz, axis=0)
                    spread = float(np.percentile(np.linalg.norm(seg_horiz - horiz_med, axis=-1), 90))
                    if spread < spread_thr:
                        target[i:j, fi] = horiz_med[None, :] + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.5 if seg_stand else 1.0
                    else:
                        target[i:j, fi] = _smooth_1d_tridiag(seg_horiz, lam=30.0) + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.4 if seg_stand else 0.6
            i = j
    return target, w_xz, w_y, w_vel, standing


def boost_swing_foot_weights(
    w_eff: torch.Tensor,
    w_raw: torch.Tensor,
    ix: dict[str, int],
    swings_2d: list[np.ndarray],
    w_xz: torch.Tensor | None = None,
    turning_mask: np.ndarray | None = None,
    boost: float = 2.0,
) -> torch.Tensor:
    """H2: Na švihové noze (2D švih nebo uvolněná noha při otočce) zruší útlum a zesílí 2D váhu chodidla."""
    out = w_eff.clone()
    dev, T = w_raw.device, len(w_raw)
    turn_t = torch.as_tensor(turning_mask, dtype=torch.bool, device=dev) if (turning_mask is not None and len(turning_mask) == T) else None
    for si, (side, side_idx) in enumerate((("l", (0, 2)), ("r", (1, 3)))):
        sw_t = torch.as_tensor(swings_2d[si], dtype=torch.bool, device=dev) if len(swings_2d) == 2 else torch.zeros(T, dtype=torch.bool, device=dev)
        if turn_t is not None and w_xz is not None:
            sw_t = sw_t | (turn_t & (torch.maximum(w_xz[:, side_idx[0]], w_xz[:, side_idx[1]]) <= 1e-4))
        if sw_t.any():
            for pt, mult in ((f"ankle_{side}", max(boost * 1.25, 2.4)), (f"heel_{side}", boost), (f"toe_{side}", boost)):
                if pt in ix:
                    ip = ix[pt]
                    out[:, ip] = torch.where(sw_t & (w_raw[:, ip] > 0.35), torch.maximum(out[:, ip], w_raw[:, ip] * float(mult)), out[:, ip])
    return out


def compute_depth_scale(pel_ls: np.ndarray, z_ref: float = 4.5) -> float:
    """H6: Hloubkové škálování metrických priorů `(z_ref / z_med)^2 <= 1.0`, aby na teleobjektivech nepřebily `L_2d`."""
    if len(pel_ls) == 0:
        return 1.0
    z_med = float(np.median(np.maximum(np.asarray(pel_ls, dtype=np.float64)[:, 2], 0.5)))
    return float(min(1.0, (float(z_ref) / max(z_med, 1.0)) ** 2))


def yaw_rate_and_accel_loss(
    R: torch.Tensor,
    kp3: torch.Tensor,
    ih_r: int,
    ih_l: int,
    is_r: int,
    is_l: int,
    fn_t: torch.Tensor,
    fps: float,
    yaw_lim_rad_s: float,
    yaw_acc_lim_rad_s2: float,
    w_rot_sm: torch.Tensor | None = None,
) -> torch.Tensor:
    """C10 + H7: Penalizace úhlové rychlosti (>320 °/s), úhlového zrychlení (>1800 °/s²) a vyhlazení rotace."""
    T = len(R)
    if T < 2:
        return R.new_zeros(())

    def _yr(ia: int, ib: int) -> torch.Tensor:
        d = kp3[:, ib] - kp3[:, ia]
        d_h = d - (d * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
        sin_a = (torch.cross(d_h[:-1], d_h[1:], dim=-1) * fn_t[None, :]).sum(dim=-1)
        return torch.atan2(sin_a, (d_h[:-1] * d_h[1:]).sum(dim=-1) + 1e-8) * float(fps)

    R_rel = R[:-1].transpose(-1, -2) @ R[1:]
    tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    ang_s = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * float(fps)
    yr_hip, yr_sh = _yr(ih_r, ih_l), _yr(is_r, is_l)
    loss_rot = (
        torch.relu(ang_s - yaw_lim_rad_s).pow(2).mean()
        + torch.relu(yr_hip.abs() - yaw_lim_rad_s).pow(2).mean()
        + torch.relu(yr_sh.abs() - yaw_lim_rad_s).pow(2).mean()
    ) * 2.5
    if T > 2:
        r_diff2 = (R_rel[1:] - R_rel[:-1]).pow(2).mean(dim=(-1, -2))
        loss_rot = loss_rot + ((w_rot_sm * r_diff2).mean() if w_rot_sm is not None else r_diff2.mean()) * 10.0
        ya_hip = (yr_hip[1:] - yr_hip[:-1]).abs() * float(fps)
        ya_sh = (yr_sh[1:] - yr_sh[:-1]).abs() * float(fps)
        loss_rot = loss_rot + (
            torch.relu(ya_hip - yaw_acc_lim_rad_s2).pow(2).mean()
            + torch.relu(ya_sh - yaw_acc_lim_rad_s2).pow(2).mean()
        ) * (2.5 / max(float(fps) * float(fps), 1.0))
    return loss_rot


def clamp_balloon_rotation(
    R_seq: np.ndarray,
    R_b: np.ndarray,
    t: int,
    max_yaw_deg: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """H5: Omezí jednosnímkový skok yaw (kolem svislé osy Y) v ballooningu na <= `max_yaw_deg` vůči sousedům."""
    T = len(R_seq)
    if T <= 1:
        R_c = np.asarray(R_b, dtype=np.float32)
        return R_c, _Rot.from_matrix(R_c.astype(np.float64) @ np.asarray(R_seq[t], dtype=np.float64).T).as_rotvec().astype(np.float32)
    if 0 < t < T - 1:
        Rm, Rp = np.asarray(R_seq[t - 1], dtype=np.float64), np.asarray(R_seq[t + 1], dtype=np.float64)
        R_ref = Rm @ _Rot.from_rotvec(0.5 * _Rot.from_matrix(Rm.T @ Rp).as_rotvec()).as_matrix()
    else:
        R_ref = np.asarray(R_seq[t - 1 if t > 0 else t + 1], dtype=np.float64)

    dR = np.asarray(R_b, dtype=np.float64) @ R_ref.T
    yaw_deg, pitch_deg, roll_deg = _Rot.from_matrix(dR).as_euler("YXZ", degrees=True)
    if abs(yaw_deg) > max_yaw_deg:
        dR = _Rot.from_euler("YXZ", [float(np.clip(yaw_deg, -max_yaw_deg, max_yaw_deg)), pitch_deg, roll_deg], degrees=True).as_matrix()
    R_clamped = (dR @ R_ref).astype(np.float32)
    d_rv = _Rot.from_matrix(R_clamped.astype(np.float64) @ np.asarray(R_seq[t], dtype=np.float64).T).as_rotvec()
    return R_clamped, d_rv.astype(np.float32)


def apply_clamped_balloon_rotation(
    R_out: np.ndarray,
    R_b: np.ndarray,
    t: int,
    max_yaw_deg: float = 5.0,
    blend_radius: int = 3,
) -> None:
    """H5: Zapíše omezenou rotaci `R_b` na snímek `t` a plynule rozlije korekci přes ±`blend_radius` sousedů."""
    T = len(R_out)
    R_clamped, d_rv = clamp_balloon_rotation(R_out, R_b, t, max_yaw_deg=max_yaw_deg)
    R_out[t] = R_clamped
    rad = int(max(0, blend_radius))
    if rad > 0 and float(np.linalg.norm(d_rv)) > 1e-4:
        for dt in range(-rad, rad + 1):
            tn = t + dt
            if dt != 0 and 0 <= tn < T:
                w_bl = 0.5 * (1.0 + math.cos(math.pi * abs(dt) / (rad + 1)))
                R_step = _Rot.from_rotvec(d_rv.astype(np.float64) * w_bl).as_matrix()
                R_out[tn] = (R_step @ R_out[tn].astype(np.float64)).astype(np.float32)
