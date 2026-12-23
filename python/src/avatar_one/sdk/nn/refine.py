"""Lehké IK doladění výstupu fit-net (čisté funkce bez souborového I/O).

  1. `clean_detections`: vyčištění surových 2D detekcí (1snímkové výkyvy + L/P záměny → váha 0).
  2. `solve_root_ls`: přesná 3×3 robustní (IRLS Huber) lineární soustava pro 3D pozici pánve (tx, ty, tz).
  3. `refine_segment`: 2fázové doladění (geodetická plynulost rotace pánve i ramen ≤ 260 °/s, směr L/P,
     kotva k fit-netu a `pel_ls`, ROM meze + 2. fáze foot-lock polish jen na dolních končetinách).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from avatar_one.sdk.fit.contour_slices import (
    compute_signed_distance_field,
    exp_frame_aggregate,
    part_and_slice_contour_loss_torch,
    vertex_part_indices,
)
from avatar_one.sdk.fit.physics_losses import (
    capsule_self_collision_torch,
    weighted_wrist_instability_loss_torch,
)
from avatar_one.sdk.nn.anchor_propagate import (
    adaptive_tilt_rate_deg_s,
    align_upright_rotations,
    bidirectional_anchor_warmstart,
    compute_frontal_ratio,
    silhouette_pose_accept_gate,
    standing_floor_weights,
)
from avatar_one.sdk.nn.kin import Kin, rotvec_to_R
from avatar_one.sdk.nn.masks import complete_mask_missing_limbs
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.yaw_explore import YawExploreConfig, YawSplit, hpx_from_obs, segment_stats, twist_settings, yaw_sweep_apply


def clean_detections(
    kd: np.ndarray,
    sc: np.ndarray,
    ix: dict[str, int],
    thr: float = 0.3,
    img_w: float | None = None,
    img_h: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vyčistí surové 2D detekce (T,K,2) + skóre (T,K): nízká jistota, kinematické sirotky a okrajové halucinace nohou,
    1snímkové výkyvy a L/P záměny → váha 0."""
    T, K, _ = kd.shape
    kp = np.asarray(kd, dtype=np.float32).copy()
    score = np.asarray(sc, dtype=np.float32).copy()
    ok = np.isfinite(kp).all(-1) & np.isfinite(score) & (score > thr)

    # 1) Potlačení bodů mimo rozměry obrazu (pokud jsou známy)
    has_bounds = (img_w is not None and img_h is not None and float(img_w) > 0.0 and float(img_h) > 0.0)
    if has_bounds:
        w_f, h_f = float(img_w), float(img_h)
        in_bounds = (kp[..., 0] >= 0.0) & (kp[..., 0] <= w_f) & (kp[..., 1] >= 0.0) & (kp[..., 1] <= h_f)
        n_ok = int(ok.sum())
        if n_ok > 0 and int((ok & ~in_bounds).sum()) > 0.5 * n_ok:
            has_bounds = False
        else:
            ok &= in_bounds

    # 2) Kinematické prořezání sirotků (i bez znalosti rozměrů): chybí-li kyčel I koleno, spodní chodidlo je halucinace
    for s in ("l", "r"):
        hip_k = ix.get(f"hip_{s}")
        knee_k = ix.get(f"knee_{s}")
        hip_ok = ok[:, hip_k] if hip_k is not None else np.zeros(T, dtype=bool)
        knee_ok = ok[:, knee_k] if knee_k is not None else np.zeros(T, dtype=bool)
        both_missing = (~hip_ok) & (~knee_ok)
        for cname in (f"ankle_{s}", f"heel_{s}", f"toe_{s}"):
            ck = ix.get(cname)
            if ck is not None:
                ok[:, ck] &= ~both_missing

    # 3) Okrajová halucinace dolních kloubů (~3–4 % od hrany obrazu), pokud chybí rodičovský kloub
    if has_bounds:
        w_f, h_f = float(img_w), float(img_h)
        mx, my = 0.03 * w_f, 0.04 * h_f
        near_border = (
            (kp[..., 0] < mx) | (kp[..., 0] > w_f - mx)
            | (kp[..., 1] < my) | (kp[..., 1] > h_f - my)
        )
        for s in ("l", "r"):
            hip_k = ix.get(f"hip_{s}")
            knee_k = ix.get(f"knee_{s}")
            hip_ok = ok[:, hip_k] if hip_k is not None else np.zeros(T, dtype=bool)
            if knee_k is not None:
                ok[:, knee_k] &= ~(near_border[:, knee_k] & (~hip_ok))
            knee_ok = ok[:, knee_k] if knee_k is not None else np.zeros(T, dtype=bool)
            parent_missing = (~hip_ok) | (~knee_ok)
            for cname in (f"ankle_{s}", f"heel_{s}", f"toe_{s}"):
                ck = ix.get(cname)
                if ck is not None:
                    ok[:, ck] &= ~(near_border[:, ck] & parent_missing)

    ys = np.where(ok, kp[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx = float(np.nanmedian(np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1))) if has_y.any() else 100.0
    if not np.isfinite(hpx) or hpx < 10.0:
        hpx = 100.0

    if T > 2:
        both = ok[:-2] & ok[1:-1] & ok[2:]
        mid = 0.5 * (kp[:-2] + kp[2:])
        d = np.linalg.norm(kp[1:-1] - mid, axis=-1)
        ok[1:-1] &= ~(both & (d > 0.12 * hpx))

        for la, ra in (("ankle_l", "ankle_r"), ("hip_l", "hip_r")):
            if la not in ix or ra not in ix:
                continue
            il, ir = ix[la], ix[ra]
            A = kp[:, [il, ir]]
            b_ok = ok[:-1, il] & ok[:-1, ir] & ok[1:, il] & ok[1:, ir]
            same = np.linalg.norm(A[1:] - A[:-1], axis=-1).sum(-1)
            cross = np.linalg.norm(A[1:] - A[:-1, ::-1], axis=-1).sum(-1)
            sw = b_ok & (cross < 0.5 * same) & (same > 0.10 * hpx)
            if sw.any():
                idx = np.nonzero(sw)[0]
                ok[idx + 1, il] = False
                ok[idx + 1, ir] = False

    w = np.where(ok, np.clip(score, 0.0, 1.0), 0.0).astype(np.float32)
    return np.nan_to_num(kp, nan=0.0, posinf=0.0, neginf=0.0), w


from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl, _smooth_1d_tridiag, _smooth_R_geodesic


def _lower_body_visibility(
    w_obs: np.ndarray,
    ix: dict[str, int],
    uv_obs: np.ndarray | None = None,
    img_w: float | None = None,
    img_h: float | None = None,
    thr: float = 0.35,
) -> np.ndarray:
    """Per-frame váha viditelnosti dolní poloviny těla `vis_lower_t ∈ [0, 1]` s jemným vyhlazením pro zoom-in/out."""
    T = len(w_obs)
    if T == 0:
        return np.zeros(0, dtype=np.float32)
    w = np.asarray(w_obs, dtype=np.float32)
    valid = w > float(thr)
    if uv_obs is not None and img_w is not None and img_h is not None and float(img_w) > 0.0 and float(img_h) > 0.0:
        uv = np.asarray(uv_obs, dtype=np.float32)
        in_img = (
            np.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0.0) & (uv[..., 0] <= float(img_w))
            & (uv[..., 1] >= 0.0) & (uv[..., 1] <= float(img_h))
        )
        valid = valid & in_img

    def _vis(name: str) -> np.ndarray:
        k = ix.get(name)
        return valid[:, k].astype(np.float32) if k is not None else np.zeros(T, dtype=np.float32)

    hip_vis = 0.5 * (_vis("hip_l") + _vis("hip_r"))
    knee_vis = 0.5 * (_vis("knee_l") + _vis("knee_r"))
    foot_l = np.maximum(np.maximum(_vis("ankle_l"), _vis("heel_l")), _vis("toe_l"))
    foot_r = np.maximum(np.maximum(_vis("ankle_r"), _vis("heel_r")), _vis("toe_r"))
    foot_vis = 0.5 * (foot_l + foot_r)
    vis = np.clip(0.25 * hip_vis + 0.35 * knee_vis + 0.40 * foot_vis, 0.0, 1.0).astype(np.float32)
    if T >= 5:
        vp = np.pad(vis, (2, 2), mode="edge")
        vis = np.convolve(vp, np.ones(5, dtype=np.float32) / 5.0, mode="valid").astype(np.float32)
    return np.clip(vis, 0.0, 1.0).astype(np.float32)


def _estimate_full_hpx(
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    ix: dict[str, int],
    img_h: float | None = None,
) -> np.ndarray:
    """Per-frame anatomický odhad celkové výšky postavy v pixelech `hpx_t (T,)` i pro oříznuté záběry."""
    uv = np.asarray(uv_obs, dtype=np.float64)
    w = np.asarray(w_obs, dtype=np.float64)
    T = len(uv)
    if T == 0:
        return np.zeros(0, dtype=np.float32)

    vis_lower = _lower_body_visibility(w, ix)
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
            if w[t, ish_l] > thr and w[t, ish_r] > thr and w[t, iel_l] > thr and w[t, iel_r] > thr:
                sh_m = 0.5 * (uv[t, ish_l] + uv[t, ish_r])
                el_m = 0.5 * (uv[t, iel_l] + uv[t, iel_r])
                d_se = float(np.linalg.norm(sh_m - el_m))
                if d_se > 5.0:
                    ests.append(d_se / 0.18)
        hr = float(h_raw[t]) if np.isfinite(h_raw[t]) and h_raw[t] > 20.0 else np.nan
        ha = float(np.median(ests)) if ests else np.nan
        vl = float(vis_lower[t])
        if np.isfinite(hr) and np.isfinite(ha):
            h_out[t] = vl * hr + (1.0 - vl) * max(hr, ha)
        elif np.isfinite(ha):
            h_out[t] = ha
        elif np.isfinite(hr):
            h_out[t] = hr

    fallback = float(np.nanmedian(h_out)) if np.isfinite(h_out).any() else (
        max(float(img_h) * 0.5, 50.0) if img_h is not None and float(img_h) > 0.0 else 200.0
    )
    h_out = np.where(np.isfinite(h_out) & (h_out > 20.0), h_out, max(fallback, 50.0))
    return np.maximum(h_out, 50.0).astype(np.float32)


def solve_root_ls(kp_local: np.ndarray, uv_obs: np.ndarray, w_obs: np.ndarray,
                  f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                  pel_fallback: np.ndarray | None = None, lam_smooth: float = 1.5,
                  hpx_arr: np.ndarray | None = None) -> np.ndarray:
    """Přesná 3×3 robustní (IRLS Huber) lineární soustava pro 3D pozici pánve (tx, ty, tz) v OpenCV kameře."""
    T, K, _ = kp_local.shape
    rx = (uv_obs[..., 0] - cx_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    ry = (uv_obs[..., 1] - cy_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    pel = np.zeros((T, 3), dtype=np.float32) if pel_fallback is None else np.asarray(pel_fallback, dtype=np.float32).copy()

    for t in range(T):
        w0 = np.asarray(w_obs[t], dtype=np.float64)
        if (w0 > 0).sum() < 4:
            if t > 0:
                pel[t] = pel[t - 1]
            continue
        px, py, pz = kp_local[t, :, 0], kp_local[t, :, 1], kp_local[t, :, 2]
        w = w0.copy()
        sol = pel[t].astype(np.float64)
        for _ in range(3):
            sw = np.sqrt(np.maximum(w, 0.0))
            A = np.zeros((2 * K, 3), dtype=np.float64)
            rhs = np.zeros(2 * K, dtype=np.float64)
            A[:K, 0] = sw
            A[:K, 2] = -sw * rx[t]
            rhs[:K] = sw * (rx[t] * pz - px)
            A[K:, 1] = sw
            A[K:, 2] = -sw * ry[t]
            rhs[K:] = sw * (ry[t] * pz - py)
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            sol[2] = max(sol[2], 0.35)
            z_i = np.maximum(pz + sol[2], 0.1)
            err = np.hypot((px + sol[0]) / z_i - rx[t], (py + sol[1]) / z_i - ry[t])
            # Huber práh škálovaný výškou postavy v radiánech (~3 % výšky), aby fungoval i na teleobjektivech
            if hpx_arr is not None and t < len(hpx_arr):
                hpx_t = float(hpx_arr[t])
            else:
                hpx_t = float(np.ptp(uv_obs[t, w0 > 0, 1])) if (w0 > 0).sum() >= 2 else 200.0
            delta = 0.03 * max(hpx_t, 50.0) / max(float(f_t[t]), 1.0)
            w = w0 * np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-6))
        pel[t] = sol.astype(np.float32)

    if lam_smooth > 0 and T >= 3:
        pel = _smooth_1d_tridiag(pel, lam_smooth)
        pel[:, 2] = np.maximum(pel[:, 2], 0.35)
    return pel


def _morph_clean(mask: np.ndarray, min_run: int = 4, max_gap: int = 6) -> np.ndarray:
    m = mask.astype(bool).copy()
    T = len(m)
    if T < 3:
        return m
    i = 0
    while i < T:
        if not m[i]:
            j = i
            while j < T and not m[j]:
                j += 1
            if i > 0 and j < T and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < T:
        if m[i]:
            j = i
            while j < T and m[j]:
                j += 1
            if (j - i) < min_run:
                m[i:j] = False
            i = j
        else:
            i += 1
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


def _vertical_balance_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    floor_n_t: torch.Tensor,
    w_bal: torch.Tensor | None = None,
    deadzone_m: float = 0.04,
) -> torch.Tensor:
    """Vertikální rovnováha: projekce těžiště (CoM) podél `floor_n_t` na rovinu podlahy nad oporu chodidel.

    Penalizuje odchylku těžiště od středu opory chodidel přesahující `deadzone_m` (výchozí 4 cm).
    """
    req_com = ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "head_top", "knee_l", "knee_r")
    if any(k not in ix for k in req_com):
        return kp3.new_zeros(())
    if all(k in ix for k in ("heel_l", "heel_r", "toe_l", "toe_r")):
        foot_mid = 0.25 * (
            kp3[:, ix["heel_l"]] + kp3[:, ix["heel_r"]]
            + kp3[:, ix["toe_l"]] + kp3[:, ix["toe_r"]]
        )
    elif "ankle_l" in ix and "ankle_r" in ix:
        foot_mid = 0.5 * (kp3[:, ix["ankle_l"]] + kp3[:, ix["ankle_r"]])
    else:
        return kp3.new_zeros(())

    com = (
        0.17 * kp3[:, ix["hip_l"]] + 0.17 * kp3[:, ix["hip_r"]]
        + 0.17 * kp3[:, ix["shoulder_l"]] + 0.17 * kp3[:, ix["shoulder_r"]]
        + 0.08 * kp3[:, ix["head_top"]]
        + 0.12 * kp3[:, ix["knee_l"]] + 0.12 * kp3[:, ix["knee_r"]]
    )
    diff = com - foot_mid  # (T, 3)
    diff_n = (diff * floor_n_t[None, :]).sum(dim=-1, keepdim=True)
    diff_horiz = diff - diff_n * floor_n_t[None, :]
    dist_horiz = torch.sqrt((diff_horiz * diff_horiz).sum(dim=-1) + 1e-8)
    excess = torch.relu(dist_horiz - float(deadzone_m))
    if w_bal is not None:
        return (w_bal * excess.pow(2)).sum() / w_bal.sum().clamp(min=1.0)
    return excess.pow(2).mean()


def _posture_prior_losses(
    q: torch.Tensor,
    kin: Kin,
    standing_t: torch.Tensor | None = None,
    kp3: torch.Tensor | None = None,
    ix: dict[str, int] | None = None,
    fn_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anatomické posturální priory: (hip_hyperextension, relaxed_arm, torso_twist)."""
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    zero = q.new_zeros(())

    # 1) Stojící hyperextenze kyčle (záklon < -4° při téměř propnutém koleni < 20°)
    l_hip = zero
    w_stand = (0.5 + 0.5 * standing_t) if standing_t is not None else None
    ws = standing_t if standing_t is not None else torch.ones(len(q), dtype=q.dtype, device=q.device)
    for s in ("l", "r"):
        ihf, ikf = dix.get(f"hip_flexion_{s}"), dix.get(f"knee_flexion_{s}")
        if ihf is not None and ikf is not None:
            straight_w = torch.clamp(1.0 - torch.relu(q[:, ikf]) / math.radians(20.0), 0.0, 1.0)
            hyp = torch.relu(-q[:, ihf] - math.radians(4.0))
            term = straight_w * hyp.pow(2)
            if w_stand is not None:
                term = term * w_stand
            l_hip = l_hip + term.mean()

    # 2) Prior uvolněných paží jen pro skutečně svisle spuštěné paže (drop > 18 cm, dffbf4c) bez boje s gesty
    l_arm = zero
    for s in ("l", "r"):
        ief = dix.get(f"elbow_flexion_{s}")
        isf = dix.get(f"shoulder_flexion_{s}")
        ipr = dix.get(f"sternoclavicular_protraction_{s}")
        if kp3 is not None and ix is not None and fn_t is not None and f"elbow_{s}" in ix and f"wrist_{s}" in ix:
            drop = ((kp3[:, ix[f"elbow_{s}"]] - kp3[:, ix[f"wrist_{s}"]]) * fn_t[None, :]).sum(dim=-1)
            w_hang = (torch.sigmoid(15.0 * (drop - 0.18)) * ws).detach()
            if ief is not None:
                l_arm = l_arm + (w_hang * torch.relu(q[:, ief] - math.radians(15.0)).pow(2)).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * (w_hang * torch.relu(q[:, isf] - math.radians(15.0)).pow(2)).mean()
        else:
            if ief is not None:
                l_arm = l_arm + torch.relu(q[:, ief] - math.radians(15.0)).pow(2).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * torch.relu(q[:, isf] - math.radians(15.0)).pow(2).mean()
        if ipr is not None:
            l_arm = l_arm + 1.5 * (ws * torch.relu(q[:, ipr].abs() - math.radians(6.0)).pow(2)).mean()

    # 3) Penalizace nadměrného celkového zkroucení trupu (|lumbar_twist + thoracic_twist| > 15°)
    l_twist = zero
    ilt, itt = dix.get("lumbar_twist"), dix.get("thoracic_twist")
    if ilt is not None and itt is not None:
        tot_tw = q[:, ilt] + q[:, itt]
        l_twist = torch.relu(tot_tw.abs() - math.radians(15.0)).pow(2).mean()

    return l_hip, l_arm, l_twist


def _detect_foot_anchors(
    X0: np.ndarray,
    ix: dict[str, int],
    fps: float,
    contact_prob: np.ndarray | None = None,
    floor_n: np.ndarray | None = None,
    lock_standing_horiz: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detekce opory chodidel podél `floor_n` (světové nahoru v OpenCV kameře) s hysterezí.

    Vrací `(target_xyz, w_horiz_pos, w_up, w_vel, standing)` v pořadí `(heel_l, heel_r, toe_l, toe_r)`.
    Pro stojící snímky s `lock_standing_horiz=False` nepřibíjí chodidla horizontálně k surovému `X0`,
    ale ukotví jejich výšku k podlaze a rychlost prokluzu, aby se chodidla mohla srovnat pod těžiště.
    """
    T = len(X0)
    fn = _normalize_floor_n(floor_n)
    fnames = ("heel_l", "heel_r", "toe_l", "toe_r")
    F = X0[:, [ix[n] for n in fnames]]
    pel = 0.5 * (X0[:, ix["hip_l"]] + X0[:, ix["hip_r"]])

    vp = np.zeros(T, dtype=np.float32)
    if T > 1:
        vp[1:] = np.linalg.norm(np.diff(pel, axis=0), axis=-1) * fps
        vp[0] = vp[1]
    k = min(7, T)
    vps = np.convolve(vp, np.ones(k) / k, mode="same")
    # Výška podél světového "nahoru" `fn` (vyšší bod = větší h) a horizontální složka kolmá k `fn`
    F_h = np.einsum("tfi,i->tf", F, fn)  # (T, 4)
    F_horiz = F - F_h[..., None] * fn[None, None, :]  # (T, 4, 3)
    standing = _morph_clean((vps < 0.18) & (((pel @ fn) - F_h.min(axis=1)) >= 0.62), min_run=5, max_gap=5)

    vf = np.zeros((T, 4), dtype=np.float32)
    if T > 1:
        vf[1:] = np.linalg.norm(np.diff(F_horiz, axis=0), axis=-1) * fps
        vf[0] = vf[1]
    if T >= 3:
        for j in range(4):
            vf[:, j] = np.convolve(vf[:, j], np.ones(3) / 3, mode="same")

    h_ground = float(np.percentile(F_h.min(axis=1), 5))
    target = F.copy()
    w_xz = np.zeros((T, 4), dtype=np.float32)
    w_y = np.zeros((T, 4), dtype=np.float32)
    w_vel = np.zeros((T, 4), dtype=np.float32)

    for side_idx in ((0, 2), (1, 3)):
        f_h = np.minimum(F_h[:, side_idx[0]], F_h[:, side_idx[1]])
        f_v = np.minimum(vf[:, side_idx[0]], vf[:, side_idx[1]])
        above_g = f_h - h_ground
        near_g = above_g < 0.075
        raw_c = (standing & near_g) | ((~standing) & (above_g < 0.055) & (f_v < 0.65))
        if contact_prob is not None and len(contact_prob) == T:
            p_side = np.maximum(contact_prob[:, side_idx[0]], contact_prob[:, side_idx[1]])
            raw_c = raw_c | ((~standing) & (p_side > 0.65) & (above_g < 0.07) & (f_v < 0.65))
        c_mask = _morph_clean(raw_c, min_run=3, max_gap=6)

        i = 0
        while i < T:
            if not c_mask[i]:
                i += 1
                continue
            j = i
            while j < T and c_mask[j]:
                j += 1
            seg_stand = bool(standing[i:j].mean() >= 0.5)
            for fi in side_idx:
                seg_h = F_h[i:j, fi]
                seg_horiz = F_horiz[i:j, fi]
                h_med = float(np.median(seg_h))
                h_anch = h_ground if abs(h_med - h_ground) < 0.06 else h_med
                w_vel[i:j, fi] = 1.0
                if seg_stand and not lock_standing_horiz:
                    # Fáze 1 ve stoje: kotva výšky k rovině podlahy s mírnou vahou, horizontálně volné pro srovnání pod CoM
                    target[i:j, fi] = seg_horiz + h_anch * fn[None, :]
                    w_y[i:j, fi] = 0.5
                    w_xz[i:j, fi] = 0.0
                else:
                    w_y[i:j, fi] = 1.0
                    horiz_med = np.median(seg_horiz, axis=0)
                    spread = float(np.percentile(np.linalg.norm(seg_horiz - horiz_med, axis=-1), 90))
                    if spread < 0.09:
                        target[i:j, fi] = horiz_med[None, :] + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.5 if seg_stand else 1.0
                    else:
                        sm_h = _smooth_1d_tridiag(seg_horiz, lam=30.0)
                        target[i:j, fi] = sm_h + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.4 if seg_stand else 0.6
            i = j

    return target, w_xz, w_y, w_vel, standing


def _standing_floor_weight(
    kp3_np: np.ndarray,
    q_np: np.ndarray,
    ix: dict[str, int],
    dof_ix: dict[str, int],
    floor_n: np.ndarray | None = None,
    kind: str = "",
) -> float:
    """Určí váhu podlahy a stojící olovnice ∈ [0.05, 1.0]: 1.0 pro stání/chůzi, 0.05–0.15 pro sed, kladinu či akrobacii."""
    return standing_floor_weights(kp3_np, q_np, ix, dof_ix, _normalize_floor_n(floor_n), kind=kind)[0]


def _torso_twist_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    fn_t: torch.Tensor,
    deadzone_deg: float = 10.0,
) -> torch.Tensor:
    """Půdorysné srovnání ramen vůči pánvi kolem `fn_t` (z ithaca-avatar4 6eb7f35):
    mrtvá zóna ±10° pro přirozenou chůzi; přetrvávající zkroucení v klouzavém okně 15 snímků dostává až 5× trest.
    """
    if not all(k in ix for k in ("shoulder_l", "shoulder_r", "hip_l", "hip_r")):
        return kp3.new_zeros(())
    sh = kp3[:, ix["shoulder_l"]] - kp3[:, ix["shoulder_r"]]
    hp = kp3[:, ix["hip_l"]] - kp3[:, ix["hip_r"]]
    sh_h = sh - (sh * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    hp_h = hp - (hp * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    cr = torch.cross(hp_h, sh_h, dim=-1)
    sin_a = (cr * fn_t[None, :]).sum(dim=-1)
    cos_a = (hp_h * sh_h).sum(dim=-1)
    ang = torch.atan2(sin_a, cos_a + 1e-8).abs()
    ex = torch.relu(ang - math.radians(deadzone_deg))
    if len(ex) >= 5:
        k = min(15, len(ex))
        pad = k // 2
        ex_pad = torch.nn.functional.pad(ex[None, None, :], (pad, k - 1 - pad), mode="replicate")
        pers = torch.nn.functional.avg_pool1d(ex_pad, kernel_size=k, stride=1)[0, 0]
        mult = 1.0 + 4.0 * torch.clamp(pers / math.radians(15.0), 0.0, 1.0)
        return (mult * ex.pow(2)).mean()
    return ex.pow(2).mean()


def _clamp_dpel(d: torch.Tensor) -> torch.Tensor:
    """Clamp dpel XZ ±3 cm, Y ±6 cm (d0bc98c: brání horizontálnímu ujíždění pánve při boční chůzi!)."""
    return torch.stack([d[:, 0].clamp(-0.03, 0.03), d[:, 1].clamp(-0.06, 0.06), d[:, 2].clamp(-0.03, 0.03)], dim=-1)


def refine_segment(q_nn: np.ndarray, R_nn: np.ndarray, pel_nn: np.ndarray, bone: np.ndarray,
                   uv_obs: np.ndarray, w_obs: np.ndarray,
                   f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                   kin: Kin, fps: float = 30.0, contact_prob: np.ndarray | None = None,
                   steps: int = 50, H: float = 1.70,
                   floor_n: np.ndarray | None = None,
                   max_tilt_rate_deg_s: float = 20.0,
                   kind: str = "",
                   img_w: float | None = None,
                   img_h: float | None = None,
                   on_progress=None,
                   progress_every: int = 10,
                   anchor_init_fn=None, stats: dict | None = None,
                   yaw_cfg: YawExploreConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dvoufázové IK doladění výstupu fit-net nad segmentem → `(q_ref, R_ref, pel_ref)` v OpenCV kameře.
    `yaw_cfg` (výchozí z env `AVATAR_YAW_*`) řídí průzkum yaw kolem páteře; `stats` (out) dostane 2D chyby a yaw metriky."""
    T = len(q_nn)
    if T < 2:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), np.asarray(pel_nn, np.float32)

    ix = {n: i for i, n in enumerate(kin.kp_names)}
    dof_ix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    dev = kin.offset.device
    fn_np = _normalize_floor_n(floor_n)
    fn_t = torch.as_tensor(fn_np, dtype=torch.float32, device=dev)
    ycfg = yaw_cfg if yaw_cfg is not None else YawExploreConfig.from_env()

    vis_lower_np = _lower_body_visibility(w_obs, ix, uv_obs=uv_obs, img_w=img_w, img_h=img_h)
    cropped_np = vis_lower_np < 0.5
    any_cropped = bool(cropped_np.any())
    only_leg_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_"))]
    lumbar_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith("lumbar_")]

    q_init_np = np.asarray(q_nn, dtype=np.float32).copy()
    # Jemné geodetické předvyhlazení R_nn (lam=5, iters=2 z ithaca-avatar4 f46374d): odstraní 1-2snímkové skoky bez rozmazání otoček
    R_sm_np = _smooth_R_geodesic(R_nn, lam=5.0, iters=2)

    # Na oříznutých snímcích bez viditelné dolní poloviny těla srovnáme neviditelné nohy + bedra do neutrálu
    # a předvyrovnáme počáteční orientaci pánve do vzpřímeného yaw kolem `fn_np` (eliminuje FitNet ~90° kolaps).
    if any_cropped:
        if only_leg_idx:
            q_init_np[np.ix_(cropped_np, only_leg_idx)] = 0.0
        if lumbar_idx:
            q_init_np[np.ix_(cropped_np, lumbar_idx)] = 0.0
    R_sm_np = align_upright_rotations(R_sm_np, cropped_np, uv_obs, w_obs, ix, fn_np, kind=kind)

    qt0 = torch.as_tensor(q_init_np, dtype=torch.float32, device=dev)
    Rt0 = torch.as_tensor(R_sm_np, dtype=torch.float32, device=dev)
    bt = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
    Hh = torch.full((T,), H, dtype=torch.float32, device=dev)
    off0 = kin.offset[0] * H

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3, device=dev), qt0, Hh, bt)
        kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).cpu().numpy()

    hpx_est_np = _estimate_full_hpx(uv_obs, w_obs, ix, img_h=img_h) if any_cropped else None
    pel_ls = solve_root_ls(kp_loc0, uv_obs, w_obs, f_t, cx_t, cy_t, pel_fallback=pel_nn, lam_smooth=1.5, hpx_arr=hpx_est_np)
    if steps > 0:
        q_init_np, R_sm_np, pel_ls, _pinfo = bidirectional_anchor_warmstart(
            q_init_np, R_sm_np, pel_ls, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, solve_root_ls,
            H=H, hpx_arr=hpx_est_np, on_progress=on_progress, anchor_init_fn=anchor_init_fn,
        )
        if _pinfo.get("repaired", 0) > 0 or anchor_init_fn is not None:
            qt0 = torch.as_tensor(q_init_np, dtype=torch.float32, device=dev)
            Rt0 = torch.as_tensor(R_sm_np, dtype=torch.float32, device=dev)
            with torch.no_grad():
                Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3, device=dev), qt0, Hh, bt)
                kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).cpu().numpy()
    if steps > 0 and ycfg.sweep:  # A) yaw sweep kolem osy páteře (fn) před Fází 1
        Rt0, kp_loc0, pel_ls = yaw_sweep_apply(Rt0, kp_loc0, pel_ls, uv_obs, w_obs, f_t, cx_t, cy_t, hpx_est_np, fn_np, fps, ycfg,
                                               solve_root_ls, pel_nn, stats, kin=kin, qt0=qt0, bt=bt, Hh=Hh)
    X0 = kp_loc0 + pel_ls[:, None, :]
    floor_w, floor_w_t_np = standing_floor_weights(X0, q_init_np, ix, dof_ix, fn_np, kind=kind, fps=fps)
    if any_cropped:
        floor_w_t_np = (floor_w_t_np * vis_lower_np).astype(np.float32)
        floor_w = float(floor_w * float(np.mean(vis_lower_np)))
    f_tgt_np, w_xz_np, w_y_np, w_vel_np, standing_np = _detect_foot_anchors(
        X0, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=False
    )
    if any_cropped:
        w_xz_np, w_y_np, w_vel_np = w_xz_np * vis_lower_np[:, None], w_y_np * vis_lower_np[:, None], w_vel_np * vis_lower_np[:, None]
    if steps <= 0:
        return np.asarray(q_init_np, np.float32), np.asarray(R_sm_np, np.float32), pel_ls

    # Dvourychlostní kubická C² B-spline parametrizace (z ithaca-avatar4 dffbf4c/d0bc98c):
    # stride=3 pro nohy, paže i klíční kosti (přesná 2D poloha ramen/předloktí), stride=5 pro trup, hlavu, rotaci a pánev
    leg_idx = [i for i, d_ in enumerate(kin.t.dofs)
               if d_.name.startswith(("hip_", "knee_", "ankle_", "shoulder_", "elbow_", "forearm_", "sternoclavicular_"))]
    leg_set = set(leg_idx)
    up_idx = [i for i in range(qt0.shape[1]) if i not in leg_set]
    B_lo = _bspline_basis(T, stride=5, device=dev)
    B_hi = _bspline_basis(T, stride=3, device=dev)
    q_up_ctrl = _fit_ctrl(B_lo, qt0[:, up_idx]).detach().requires_grad_(True)
    q_leg_ctrl = _fit_ctrl(B_hi, qt0[:, leg_idx]).detach().requires_grad_(True)
    drot_ctrl = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, device=dev, requires_grad=True)
    ysp = YawSplit(Rt0, fn_t, B_lo.shape[1], ycfg, 0.025)  # B) yaw/tilt rozklad kotvy rotace
    z_med = float(np.median(pel_ls[:, 2])) if len(pel_ls) > 0 else 3.0
    pel_sc = torch.tensor([1.0, 1.0, max(1.0, min(10.0, z_med / 3.0))], dtype=torch.float32, device=dev)
    pel_ls_t = torch.as_tensor(pel_ls, dtype=torch.float32, device=dev)
    pel_ctrl = _fit_ctrl(B_lo, pel_ls_t / pel_sc).detach().requires_grad_(True)

    uv_t = torch.as_tensor(uv_obs, dtype=torch.float32, device=dev)
    w_t = torch.as_tensor(w_obs, dtype=torch.float32, device=dev)
    fa = torch.as_tensor(f_t, dtype=torch.float32, device=dev)[:, None]
    ca = torch.as_tensor(cx_t, dtype=torch.float32, device=dev)[:, None]
    da = torch.as_tensor(cy_t, dtype=torch.float32, device=dev)[:, None]

    hpx_arr = hpx_from_obs(uv_obs, w_obs, hpx_est_np)
    hpx_t = torch.as_tensor(hpx_arr, dtype=torch.float32, device=dev)[:, None]
    z0_c = np.maximum(X0[..., 2], 0.1)
    uv0 = np.stack([f_t[:, None] * X0[..., 0] / z0_c + cx_t[:, None], f_t[:, None] * X0[..., 1] / z0_c + cy_t[:, None]], axis=-1)
    init_err_2d = float((w_obs * (np.linalg.norm(uv0 - uv_obs, axis=-1) / np.maximum(hpx_arr[:, None], 50.0))).sum() / max(float(w_obs.sum()), 1.0))
    vis_lower_t = torch.as_tensor(vis_lower_np, dtype=torch.float32, device=dev)
    invis_lower_t = (1.0 - vis_lower_t).clamp(0.0, 1.0)

    f_idx = torch.tensor([ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r")], device=dev)
    f_tgt = torch.as_tensor(f_tgt_np, dtype=torch.float32, device=dev)
    w_xz = torch.as_tensor(w_xz_np, dtype=torch.float32, device=dev)
    w_y = torch.as_tensor(w_y_np, dtype=torch.float32, device=dev)
    w_vel = torch.as_tensor(w_vel_np, dtype=torch.float32, device=dev)
    standing_t = torch.as_tensor(standing_np.astype(np.float32), dtype=torch.float32, device=dev)
    both_stance = ((w_y[:, 0] + w_y[:, 2]) > 0) & ((w_y[:, 1] + w_y[:, 3]) > 0)
    w_bal = torch.maximum(standing_t, 0.35 * both_stance.to(torch.float32))

    w_t_eff = w_t.clone()
    # Zvýšená váha spolehlivých koncových kloubů (lokty 1.6x, zápěstí 2.0x z ithaca-avatar4 f46374d)
    limb_boost = {
        "wrist_l": 2.0, "wrist_r": 2.0, "elbow_l": 1.6, "elbow_r": 1.6,
        "ankle_l": 1.6, "ankle_r": 1.6, "knee_l": 1.45, "knee_r": 1.45,
        "nose": 1.4, "head_top": 1.6, "shoulder_l": 1.35, "shoulder_r": 1.35,
    }
    for kname, mult in limb_boost.items():
        if kname in ix:
            ia_ = ix[kname]
            w_t_eff[:, ia_] = torch.where(w_t[:, ia_] > 0.35, w_t_eff[:, ia_] * float(mult), w_t_eff[:, ia_])
    if any_cropped:
        # Na oříznutých záběrech posílit spolehlivé body obličeje a ramen
        for kname in ("nose", "eye_l", "eye_r", "ear_l", "ear_r", "shoulder_l", "shoulder_r"):
            if kname in ix:
                ia_ = ix[kname]
                boost_c = 1.0 + 0.6 * invis_lower_t
                w_t_eff[:, ia_] = torch.where(w_t[:, ia_] > 0.35, w_t_eff[:, ia_] * boost_c, w_t_eff[:, ia_])
    good_fit_gate = max(0.0, min(1.0, (0.08 - init_err_2d) / 0.04))
    if floor_w > 0.2 and good_fit_gate > 0.0:
        for fi_loc, fn_ in enumerate(("heel_l", "heel_r", "toe_l", "toe_r")):
            w_t_eff[:, ix[fn_]] = w_t_eff[:, ix[fn_]] * (1.0 - 0.85 * good_fit_gate * floor_w * w_xz[:, fi_loc])
        w_t_eff[:, ix["ankle_l"]] = w_t_eff[:, ix["ankle_l"]] * (1.0 - 0.65 * good_fit_gate * floor_w * torch.maximum(w_xz[:, 0], w_xz[:, 2]))
        w_t_eff[:, ix["ankle_r"]] = w_t_eff[:, ix["ankle_r"]] * (1.0 - 0.65 * good_fit_gate * floor_w * torch.maximum(w_xz[:, 1], w_xz[:, 3]))

    ih_l, ih_r = ix["hip_l"], ix["hip_r"]
    is_l, is_r = ix["shoulder_l"], ix["shoulder_r"]
    wo = (uv_t[:, ih_l, 0] - uv_t[:, ih_r, 0]) + (uv_t[:, is_l, 0] - uv_t[:, is_r, 0])
    cs = torch.minimum(torch.minimum(w_t[:, ih_l], w_t[:, ih_r]), torch.minimum(w_t[:, is_l], w_t[:, is_r]))
    side_mask = (cs > 0.4) & (wo.abs() > 0.08 * hpx_t[:, 0])
    side_sign = torch.sign(wo)
    yaw_lim_rad_s = math.radians(260.0)

    def _yaw_rate_t(P, ia, ib):
        d = P[:, ib] - P[:, ia]
        d_h = d - (d * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
        # Úhlová rychlost v rovině kolmé na `fn_t`
        cr = torch.cross(d_h[:-1], d_h[1:], dim=-1)
        sin_a = (cr * fn_t[None, :]).sum(dim=-1)
        cos_a = (d_h[:-1] * d_h[1:]).sum(dim=-1)
        return torch.atan2(sin_a, cos_a + 1e-8).abs() * fps

    def _foot_err_decomp(diff_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rozklad rozdílu `(..., 3)` na horizontální (kolmé k `fn_t`) a vertikální (podél `fn_t`) čtverec."""
        up_comp = (diff_xyz * fn_t).sum(dim=-1)
        horiz_vec = diff_xyz - up_comp.unsqueeze(-1) * fn_t
        return (horiz_vec * horiz_vec).sum(dim=-1), up_comp * up_comp

    eff_tilt_rate = adaptive_tilt_rate_deg_s(uv_obs, w_obs, ix, hpx_arr, max_tilt_rate_deg_s)
    anc_s = max(0.08, 1.0 / (1.0 + max(0.0, (init_err_2d - 0.04) / 0.03) ** 2))
    opt = torch.optim.Adam([
        {"params": [q_up_ctrl, q_leg_ctrl], "lr": 0.045},
        {"params": [drot_ctrl], "lr": 0.025},
        {"params": [pel_ctrl], "lr": 0.025},
    ] + ysp.param_groups())
    tw_dz, tw_qw = twist_settings(ycfg, kind, q_init_np, dof_ix, stats)  # C) volnější torze trupu při chůzi

    for st in range(steps):
        scale = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps - 1)))
        for pg, base_lr in zip(opt.param_groups, (0.045, 0.025, 0.025, 0.025 * ycfg.yaw_lr_mult)):
            pg["lr"] = base_lr * scale

        q = torch.empty((T, qt0.shape[1]), dtype=torch.float32, device=dev)
        q[:, up_idx] = B_lo @ q_up_ctrl
        q[:, leg_idx] = B_hi @ q_leg_ctrl
        d_rot = ysp.d_rot(B_lo, drot_ctrl)
        pel = (B_lo @ pel_ctrl) * pel_sc

        R = Rt0 @ rotvec_to_R(d_rot)
        Rw, Pw, sf = kin.fk(R, pel - (R @ off0), q, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)

        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([fa * kp3[..., 0] / z_c + ca, fa * kp3[..., 1] / z_c + da], -1)
        d2 = (uv - uv_t).norm(dim=-1) / hpx_t
        h2 = torch.where(d2 < 0.015, 0.5 * d2 * d2 / 0.015, d2 - 0.0075)
        L_2d_frame = (w_t_eff * h2).sum(dim=-1) / w_t_eff.sum(dim=-1).clamp(min=1.0)
        L_2d = exp_frame_aggregate(L_2d_frame)
        L_anc = 0.05 * (q - qt0).pow(2).mean() + (0.35 * anc_s) * ysp.anchor(d_rot) + (0.60 * anc_s) * (pel - pel_ls_t).pow(2).mean()

        F_cur = kp3[:, f_idx]
        ehoriz, eup = _foot_err_decomp(F_cur - f_tgt)
        L_foot = (
            12.0 * (w_xz * ehoriz).sum() / w_xz.sum().clamp(min=1.0)
            + 20.0 * (w_y * eup).sum() / w_y.sum().clamp(min=1.0)
        )
        if T > 1:
            w_vel_m = torch.minimum(w_vel[1:], w_vel[:-1])
            w_y_m = torch.minimum(w_y[1:], w_y[:-1])
            vhoriz, vup = _foot_err_decomp((F_cur[1:] - F_cur[:-1]) * fps)
            L_foot = L_foot + (
                4.0 * (w_vel_m * vhoriz).sum() / w_vel_m.sum().clamp(min=1.0)
                + 6.0 * (w_y_m * vup).sum() / w_y_m.sum().clamp(min=1.0)
            )

        R_rel = R[:-1].transpose(-1, -2) @ R[1:]
        tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
        ang_s = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * fps
        L_rot = (torch.relu(ang_s - yaw_lim_rad_s).pow(2).mean()
                 + torch.relu(_yaw_rate_t(kp3, ih_r, ih_l) - yaw_lim_rad_s).pow(2).mean()
                 + torch.relu(_yaw_rate_t(kp3, is_r, is_l) - yaw_lim_rad_s).pow(2).mean()) * 2.5
        if T > 2:
            L_rot = L_rot + (R_rel[1:] - R_rel[:-1]).pow(2).mean() * 10.0

        L_sm = torch.tensor(0.0, device=dev)
        if T > 2:
            qa = q[2:] - 2.0 * q[1:-1] + q[:-2]
            pa = pel[2:] - 2.0 * pel[1:-1] + pel[:-2]
            L_sm = 1.2 * qa.pow(2).mean() + 18.0 * pa.pow(2).mean()

        L_side = torch.tensor(0.0, device=dev)
        if side_mask.any():
            wp = (uv[:, ih_l, 0] - uv[:, ih_r, 0]) + (uv[:, is_l, 0] - uv[:, is_r, 0])
            L_side = torch.relu(0.02 - side_sign[side_mask] * wp[side_mask] / hpx_t[side_mask, 0]).mean()

        L_bal = _vertical_balance_loss(kp3, ix, fn_t, w_bal=w_bal, deadzone_m=0.04)
        L_hip_hyp, L_arm, L_twist_q = _posture_prior_losses(q, kin, standing_t=standing_t, kp3=kp3, ix=ix, fn_t=fn_t)
        L_twist_plan = _torso_twist_loss(kp3, ix, fn_t, deadzone_deg=tw_dz)
        L_instab = weighted_wrist_instability_loss_torch(kp3, kin.kp_names, floor_n=fn_t, height=float(H), fps=fps, obs_w=w_t)
        # Omezovač rychlosti náklonu trupu (<= max_tilt_rate_deg_s °/s) — na 3D ose trupu i přímo na páteři
        L_tilt_rate = torch.tensor(0.0, device=dev)
        if T > 1 and eff_tilt_rate > 0.0:
            t_vec = 0.5 * (kp3[:, is_l] + kp3[:, is_r]) - 0.5 * (kp3[:, ih_l] + kp3[:, ih_r])
            t_h = t_vec - (t_vec * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
            L_torso = max(0.30 * float(H), 0.35)
            tilt_rate = (t_h[1:] - t_h[:-1]).norm(dim=-1) * (float(fps) / L_torso)
            lim_rad_s = math.radians(max(2.0, float(eff_tilt_rate)))
            L_tilt_rate = 30.0 * torch.relu(tilt_rate - lim_rad_s).pow(2).mean() + 0.8 * tilt_rate.pow(2).mean()
            spine_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name in ("lumbar_bend", "lumbar_flexion", "thoracic_bend", "thoracic_flexion")]
            if spine_idx:
                sp_rate = (q[1:, spine_idx] - q[:-1, spine_idx]).abs() * float(fps)
                L_tilt_rate = L_tilt_rate + 35.0 * torch.relu(sp_rate - lim_rad_s).pow(2).mean()
        w_inst = float(w_bal.mean().item())
        L_posture = floor_w * (8.0 * L_bal + 6.0 * L_hip_hyp + 0.35 * L_arm + 4.5 * w_inst * L_instab + 3.0 * tw_qw * L_twist_q + 2.5 * L_twist_plan + L_tilt_rate)

        L_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(H))
        L_rom = (torch.relu(kin.rom_lo - q) + torch.relu(q - kin.rom_hi)).pow(2).mean()
        L_invis = kp3.new_zeros(())
        if any_cropped and only_leg_idx:
            # Neutrální postoj pro neviditelné dolní končetiny a bedra mimo záběr (brání skládání nohou do trupu)
            L_invis = 2.0 * (invis_lower_t[:, None] * q[:, only_leg_idx].pow(2)).mean()
            if lumbar_idx:
                L_invis = L_invis + 1.0 * (invis_lower_t[:, None] * q[:, lumbar_idx].pow(2)).mean()
        loss = 22.0 * L_2d + L_anc + floor_w * L_foot + L_rot + L_sm + 1.5 * L_side + L_posture + L_invis + 8.0 * L_coll + 6.0 * L_rom
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q_leg_ctrl], 1.0)
        torch.nn.utils.clip_grad_norm_([q_up_ctrl, drot_ctrl, pel_ctrl] + ysp.params(), 1.0)
        opt.step()
        if on_progress is not None and (st == 0 or (st + 1) % max(1, int(progress_every)) == 0 or st == steps - 1):
            with torch.no_grad():
                q_snap = torch.empty((T, qt0.shape[1]), dtype=torch.float32, device=dev)
                q_snap[:, up_idx] = B_lo @ q_up_ctrl
                q_snap[:, leg_idx] = B_hi @ q_leg_ctrl
                R_snap = Rt0 @ rotvec_to_R(ysp.d_rot(B_lo, drot_ctrl))
                pel_snap = (B_lo @ pel_ctrl) * pel_sc
                on_progress({
                    "phase": "Refine Phase 1",
                    "phase_id": "refine_1",
                    "step": st + 1,
                    "total_steps": int(steps),
                    "loss": float(loss.item()),
                    "q": q_snap.clamp(kin.rom_lo, kin.rom_hi).cpu().numpy().astype(np.float32),
                    "R": R_snap.cpu().numpy().astype(np.float32),
                    "pel": pel_snap.cpu().numpy().astype(np.float32),
                    "bone": np.asarray(bone, dtype=np.float32),
                })

    with torch.no_grad():
        q = torch.empty((T, qt0.shape[1]), dtype=torch.float32, device=dev)
        q[:, up_idx] = B_lo @ q_up_ctrl
        q[:, leg_idx] = B_hi @ q_leg_ctrl
        d_rot = ysp.d_rot(B_lo, drot_ctrl)
        pel = (B_lo @ pel_ctrl) * pel_sc
    _sargs = (uv_obs, w_obs, f_t, cx_t, cy_t, hpx_arr, fn_np, fps)
    if stats is not None:
        stats.update(init_err_2d=stats.get("sweep_err0", init_err_2d), init_err_2d_used=init_err_2d, **segment_stats(kin, q, Rt0 @ rotvec_to_R(d_rot), pel, bt, Hh, *_sargs, "p1_"))
        stats.update({k.replace("p1_", "final_"): v for k, v in list(stats.items()) if k.startswith("p1_")})

    # Fáze 2: foot-lock polish jen na dolních končetinách (only_leg_idx: hip/knee/ankle) + omezený B-spline posun pánve (d0bc98c)
    if only_leg_idx and steps >= 20 and (not any_cropped or float(vis_lower_np.mean()) >= 0.25):
        with torch.no_grad():
            R_fix = (Rt0 @ rotvec_to_R(d_rot)).detach()
            q_fix = q.clamp(kin.rom_lo, kin.rom_hi).detach()
            pel_fix = pel.detach()
            Rw1, Pw1, sf1 = kin.fk(R_fix, pel_fix - (R_fix @ off0), q_fix, Hh, bt)
            X1 = kin.keypoints(Rw1, Pw1, sf1, Hh).cpu().numpy()
        f_tgt2_np, w_xz2_np, w_y2_np, w_vel2_np, stand2_np = _detect_foot_anchors(
            X1, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=True
        )
        if (w_xz2_np.sum() > 0) or (w_y2_np.sum() > 0):
            f_tgt2 = torch.as_tensor(f_tgt2_np, dtype=torch.float32, device=dev)
            w_xz2 = torch.as_tensor(w_xz2_np, dtype=torch.float32, device=dev)
            w_y2 = torch.as_tensor(w_y2_np, dtype=torch.float32, device=dev)
            w_vel2 = torch.as_tensor(w_vel2_np, dtype=torch.float32, device=dev)
            stand2_t = torch.as_tensor(stand2_np.astype(np.float32), dtype=torch.float32, device=dev)
            both2 = ((w_y2[:, 0] + w_y2[:, 2]) > 0) & ((w_y2[:, 1] + w_y2[:, 3]) > 0)
            w_bal2 = torch.maximum(stand2_t, 0.35 * both2.to(torch.float32))
            w_vel2_m = torch.minimum(w_vel2[1:], w_vel2[:-1])
            w_y2_m = torch.minimum(w_y2[1:], w_y2[:-1])
            floor_w2, fw2_np = standing_floor_weights(X1, q_fix.cpu().numpy(), ix, dof_ix, fn_np, kind=kind, fps=fps)
            if any_cropped:
                fw2_np = (fw2_np * vis_lower_np).astype(np.float32)
                floor_w2 = float(floor_w2 * float(np.mean(vis_lower_np)))
            fw2_t = torch.as_tensor(fw2_np, dtype=torch.float32, device=dev)
            fw2_m = torch.minimum(fw2_t[1:], fw2_t[:-1])
            fw2_mean = float(fw2_t.mean().item())

            q_leg_ctrl2 = _fit_ctrl(B_hi, q_fix[:, only_leg_idx]).detach().requires_grad_(True)
            dpel_ctrl2 = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, device=dev, requires_grad=True)
            n_pol = max(30, steps)
            opt2 = torch.optim.Adam([{"params": [q_leg_ctrl2], "lr": 0.01}, {"params": [dpel_ctrl2], "lr": 0.005}])
            for sp_ in range(n_pol):
                sc_ = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * sp_ / max(1, n_pol - 1)))
                opt2.param_groups[0]["lr"] = 0.01 * sc_
                opt2.param_groups[1]["lr"] = 0.005 * sc_
                q_leg = B_hi @ q_leg_ctrl2
                dpel = _clamp_dpel(B_lo @ dpel_ctrl2)
                q_cur = q_fix.clone()
                q_cur[:, only_leg_idx] = q_leg
                pel_cur = pel_fix + dpel
                Rw2, Pw2, sf2 = kin.fk(R_fix, pel_cur - (R_fix @ off0), q_cur, Hh, bt)
                kp3_2 = kin.keypoints(Rw2, Pw2, sf2, Hh)
                Fc = kp3_2[:, f_idx]
                z2 = kp3_2[..., 2].clamp(min=0.1)
                uv2 = torch.stack([fa * kp3_2[..., 0] / z2 + ca, fa * kp3_2[..., 1] / z2 + da], -1)
                d2_2 = (uv2 - uv_t).norm(dim=-1) / hpx_t
                h2_2 = torch.where(d2_2 < 0.02, 0.5 * d2_2 * d2_2 / 0.02, d2_2 - 0.01)
                L_2d_2 = (w_t_eff * h2_2).sum() / w_t_eff.sum().clamp(min=1.0)
                ehoriz2, eup2 = _foot_err_decomp(Fc - f_tgt2)
                Lf = (
                    12.0 * (fw2_t[:, None] * w_xz2 * ehoriz2).sum() / w_xz2.sum().clamp(min=1.0)
                    + 28.0 * (fw2_t[:, None] * w_y2 * eup2).sum() / w_y2.sum().clamp(min=1.0)
                )
                if T > 1:
                    vhoriz2, vup2 = _foot_err_decomp((Fc[1:] - Fc[:-1]) * fps)
                    Lf = Lf + (
                        8.0 * (fw2_m[:, None] * w_vel2_m * vhoriz2).sum() / w_vel2_m.sum().clamp(min=1.0)
                        + 10.0 * (fw2_m[:, None] * w_y2_m * vup2).sum() / w_y2_m.sum().clamp(min=1.0)
                    )
                L_bal2 = fw2_mean * _vertical_balance_loss(kp3_2, ix, fn_t, w_bal=w_bal2 * fw2_t, deadzone_m=0.04)
                L_hip2 = fw2_mean * _posture_prior_losses(q_cur, kin, standing_t=stand2_t * fw2_t)[0]
                L_fl2 = kp3_2.new_zeros(())
                if floor_w2 > 0.5:
                    fh_min2 = (Fc * fn_t[None, None, :]).sum(dim=-1).amin(dim=-1)
                    L_fl2 = 45.0 * (fw2_t * (fh_min2 - torch.quantile(fh_min2.detach(), 0.08)).pow(2)).mean()
                L_coll2 = capsule_self_collision_torch(kp3_2, kin.kp_names, height=float(H))
                L_keep = 0.08 * (q_leg - q_fix[:, only_leg_idx]).pow(2).mean() + 0.6 * dpel.pow(2).mean()
                L_rom2 = (torch.relu(kin.rom_lo[only_leg_idx] - q_leg) + torch.relu(q_leg - kin.rom_hi[only_leg_idx])).pow(2).mean() * 10.0
                L_sm2 = (q_leg[2:] - 2.0 * q_leg[1:-1] + q_leg[:-2]).pow(2).mean() * 1.5 if T > 2 else 0.0
                loss2 = 12.0 * L_2d_2 + Lf + L_fl2 + 6.0 * L_bal2 + 4.0 * L_hip2 + 6.0 * L_coll2 + L_keep + L_rom2 + L_sm2
                if not torch.isfinite(loss2):
                    break
                opt2.zero_grad()
                loss2.backward()
                torch.nn.utils.clip_grad_norm_([q_leg_ctrl2, dpel_ctrl2], 1.0)
                opt2.step()
                if on_progress is not None and (sp_ == 0 or (sp_ + 1) % max(1, int(progress_every)) == 0 or sp_ == n_pol - 1):
                    with torch.no_grad():
                        q_leg_s = (B_hi @ q_leg_ctrl2).clamp(kin.rom_lo[only_leg_idx], kin.rom_hi[only_leg_idx])
                        dpel_s = _clamp_dpel(B_lo @ dpel_ctrl2)
                        q_snap2 = q_fix.clone()
                        q_snap2[:, only_leg_idx] = q_leg_s
                        on_progress({
                            "phase": "Refine Phase 2 (foot-lock)",
                            "phase_id": "refine_2",
                            "step": sp_ + 1,
                            "total_steps": int(n_pol),
                            "loss": float(loss2.item()),
                            "q": q_snap2.cpu().numpy().astype(np.float32),
                            "R": R_fix.cpu().numpy().astype(np.float32),
                            "pel": (pel_fix + dpel_s).cpu().numpy().astype(np.float32),
                            "bone": np.asarray(bone, dtype=np.float32),
                        })
            with torch.no_grad():
                q_leg_f = B_hi @ q_leg_ctrl2
                dpel_f = _clamp_dpel(B_lo @ dpel_ctrl2)
                q_out = q_fix.clone()
                q_out[:, only_leg_idx] = q_leg_f.clamp(kin.rom_lo[only_leg_idx], kin.rom_hi[only_leg_idx])
                if stats is not None:
                    stats.update(segment_stats(kin, q_out, R_fix, pel_fix + dpel_f, bt, Hh, *_sargs, "final_"))
                return q_out.cpu().numpy().astype(np.float32), R_fix.cpu().numpy().astype(np.float32), (pel_fix + dpel_f).cpu().numpy().astype(np.float32)

    with torch.no_grad():
        R_out = (Rt0 @ rotvec_to_R(d_rot)).cpu().numpy().astype(np.float32)
        q_out = q.clamp(kin.rom_lo, kin.rom_hi).cpu().numpy().astype(np.float32)
        pel_out = pel.cpu().numpy().astype(np.float32)
    return q_out, R_out, pel_out


def refine_shape_silhouette(
    q_in: np.ndarray,
    R_in: np.ndarray,
    pel_in: np.ndarray,
    bone_in: np.ndarray,
    girth_in: np.ndarray,
    frames: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    masks: dict[int, np.ndarray],
    mask_scale: float,
    mesh,
    H: float = 1.70,
    uv_obs: np.ndarray | None = None,
    w_obs: np.ndarray | None = None,
    floor_n: np.ndarray | None = None,
    kind: str = "",
    steps_shape: int = 20,
    steps_pose: int = 18,
    n_frames: int = 18,
    lock_shape: bool = False,
    on_progress=None,
    progress_every: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dvoukolové siluetové dotažení tvaru (Kolo 2a) a pózy (Kolo 2b) přímo proti masce popředí.

    Portováno z `ithaca-avatar4` (9ebf525 + 55c109d + d0bc98c) nad nativním DQS `Mesh` a
    `part_and_slice_contour_loss_torch` (vč. symetrické penalizace `nedoplni_rezy`).

    Vrací `(q_out, R_out, pel_out, bone_out, girth_out)` v OpenCV souřadnicích kamery.
    """
    T = len(q_in)
    q_out = np.asarray(q_in, dtype=np.float32).copy()
    R_out = np.asarray(R_in, dtype=np.float32).copy()
    pel_out = np.asarray(pel_in, dtype=np.float32).copy()
    bone_out = np.asarray(bone_in, dtype=np.float32).copy()
    girth_out = np.asarray(girth_in, dtype=np.float32).copy()

    if T < 2 or not masks or (steps_shape <= 0 and steps_pose <= 0):
        return q_out, R_out, pel_out, bone_out, girth_out

    valid = [i for i in range(T) if int(frames[i]) in masks and np.asarray(masks[int(frames[i])]).any()]
    if len(valid) < 2:
        return q_out, R_out, pel_out, bone_out, girth_out

    n_eff = min(len(valid), max(8, min(int(n_frames), max(12, T // 6))))
    idx = sorted({valid[int(x)] for x in np.linspace(0, len(valid) - 1, n_eff)})
    n = len(idx)
    dev = mesh.k.offset.device
    sc_m = float(mask_scale)

    # Předvýpočet SDF a vnitřních bodů masky pro vybrané snímky (v % výšky siluety)
    # Bezregresní frustum pravidlo: na celotělových snímcích (`not is_cropped`) zůstává výpočet bitově shodný;
    # na oříznutých snímcích (`is_cropped`) se použije border-open SDF + měkký soft-frustum jen na dotčených hranách.
    _m0 = np.asarray(masks[int(frames[idx[0]])]).shape[:2]
    vis_lower_sil = _lower_body_visibility(
        w_obs, {nm: i for i, nm in enumerate(mesh.k.kp_names)}, uv_obs=uv_obs,
        img_w=_m0[1] / sc_m if sc_m > 0 else None, img_h=_m0[0] / sc_m if sc_m > 0 else None,
    ) if w_obs is not None else np.ones(T, dtype=np.float32)
    hpx_sil_est = _estimate_full_hpx(uv_obs, w_obs, {nm: i for i, nm in enumerate(mesh.k.kp_names)}) * sc_m if (uv_obs is not None and w_obs is not None) else None

    sdf_tensors: list[torch.Tensor] = []
    inner_pts: list[torch.Tensor | None] = []
    h_px_list: list[float] = []
    w_mask_list: list[float] = []
    h_mask_list: list[float] = []
    crop_borders_list: list[tuple[bool, bool, bool, bool]] = []  # (top, bottom, left, right)
    is_cropped_list: list[bool] = []
    rng = np.random.default_rng(42)

    ix_sil = {nm: j for j, nm in enumerate(mesh.k.kp_names)}
    for i in idx:
        mb = np.asarray(masks[int(frames[i])]) > 0
        if uv_obs is not None and w_obs is not None:
            mb = complete_mask_missing_limbs(mb, uv_obs[i], w_obs[i], ix_sil, scale=sc_m)
        hm, wm = mb.shape[:2]
        ys_m, xs_m = np.nonzero(mb)
        h_mask = max(float(ys_m.max() - ys_m.min() + 1), 24.0) if len(ys_m) >= 10 else max(float(hm) * 0.5, 24.0)
        z_i = max(float(pel_out[i, 2]), 0.35)
        h_geom = float(f_t[i] * sc_m * float(H) / z_i)
        touch_t = bool(mb[:2, :].any())
        touch_b = bool(mb[-2:, :].any())
        touch_l = bool(mb[:, :2].any())
        touch_r = bool(mb[:, -2:].any())
        # Spodní hrana je ořez jen pokud nejsou spolehlivě vidět chodidla nebo je maska výrazně nižší než celé tělo
        vl_i = float(vis_lower_sil[i])
        if vl_i >= 0.70 and h_mask >= 0.78 * h_geom:
            touch_b = False
        is_crop = (touch_t or touch_b or touch_l or touch_r) and (vl_i < 0.70 or h_mask < 0.78 * h_geom)
        is_cropped_list.append(is_crop)
        crop_borders_list.append((touch_t, touch_b, touch_l, touch_r) if is_crop else (False, False, False, False))

        if is_crop:
            h_anat = float(hpx_sil_est[i]) if hpx_sil_est is not None else h_geom
            h_px = max(h_mask, h_anat, 0.75 * h_geom)
            sdf = compute_signed_distance_field(mb, open_borders=True, norm_height=h_px) * 100.0
        else:
            h_px = h_mask
            sdf = compute_signed_distance_field(mb) * 100.0
        sdf_tensors.append(torch.as_tensor(sdf, dtype=torch.float32, device=dev)[None, None])
        h_px_list.append(h_px)
        w_mask_list.append(float(wm))
        h_mask_list.append(float(hm))
        if len(ys_m) >= 32:
            if is_crop:
                bm_px = max(4, int(round(0.03 * min(hm, wm))))
                ok_in = np.ones(len(ys_m), dtype=bool)
                if touch_t:
                    ok_in &= ys_m >= bm_px
                if touch_b:
                    ok_in &= ys_m < hm - bm_px
                if touch_l:
                    ok_in &= xs_m >= bm_px
                if touch_r:
                    ok_in &= xs_m < wm - bm_px
                ys_use, xs_use = (ys_m[ok_in], xs_m[ok_in]) if int(ok_in.sum()) >= 32 else (ys_m, xs_m)
            else:
                ys_use, xs_use = ys_m, xs_m
            take = rng.choice(len(ys_use), size=min(120, len(ys_use)), replace=False)
            pts = np.stack([xs_use[take].astype(np.float32), ys_use[take].astype(np.float32)], axis=-1)
            inner_pts.append(torch.as_tensor(pts, dtype=torch.float32, device=dev))
        else:
            inner_pts.append(None)

    part_idx = vertex_part_indices(mesh).to(dev)
    ix = {nm: i for i, nm in enumerate(mesh.k.kp_names)}
    dof_ix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    fn_np = _normalize_floor_n(floor_n)
    fn_t = torch.as_tensor(fn_np, dtype=torch.float32, device=dev)

    qt = torch.as_tensor(q_out[idx], dtype=torch.float32, device=dev)
    Rt = torch.as_tensor(R_out[idx], dtype=torch.float32, device=dev)
    pel_s0 = torch.as_tensor(pel_out[idx], dtype=torch.float32, device=dev)
    Hh = torch.full((n,), float(H), dtype=torch.float32, device=dev)
    off0 = torch.tensor([0.0, float(mesh.k.offset[0, 1].item()), 0.0], dtype=torch.float32, device=dev) * float(H)

    fa = torch.as_tensor(f_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]
    ca = torch.as_tensor(cx_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]
    da = torch.as_tensor(cy_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]

    def _sil_frame_losses(Vt: torch.Tensor, Nr: torch.Tensor) -> list[torch.Tensor]:
        z_v = Vt[..., 2].clamp(min=0.1)
        u_v = fa * Vt[..., 0] / z_v + ca
        v_v = fa * Vt[..., 1] / z_v + da
        ls: list[torch.Tensor] = []
        for j in range(n):
            wm_j, hm_j = w_mask_list[j], h_mask_list[j]
            gx = (u_v[j] / wm_j) * 2.0 - 1.0
            gy = (v_v[j] / hm_j) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1)[None, None]
            sdf_val = F.grid_sample(
                sdf_tensors[j], grid, mode="bilinear", padding_mode="border", align_corners=False
            )[0, 0, 0]
            w_rim = torch.exp(-(Nr[j, :, 2] / 0.25) ** 2)
            if is_cropped_list[j]:
                ct, cb, cl, cr = crop_borders_list[j]
                s_px = max(2.0, 0.015 * min(wm_j, hm_j))
                m_crop = max(4.0, 0.03 * min(wm_j, hm_j))
                u_det, v_det, z_det = u_v[j].detach(), v_v[j].detach(), Vt[j, :, 2].detach()
                w_fr = (z_det > 0.15).to(dtype=Vt.dtype)
                # Měkký soft-frustum JEN na skutečně oříznutých hranách (na neoříznutých hranách = 1.0)
                if cl:
                    w_fr = w_fr * torch.sigmoid((u_det - m_crop) / s_px)
                if cr:
                    w_fr = w_fr * torch.sigmoid(((wm_j - m_crop) - u_det) / s_px)
                if ct:
                    w_fr = w_fr * torch.sigmoid((v_det - m_crop) / s_px)
                if cb:
                    w_fr = w_fr * torch.sigmoid(((hm_j - m_crop) - v_det) / s_px)
                w_rim_eff = w_rim * w_fr
                loss_rim = (w_rim_eff * (sdf_val ** 2)).sum() / w_rim_eff.sum().clamp(min=1.0)
                ps = part_and_slice_contour_loss_torch(
                    u_v[j], v_v[j], sdf_val, w_rim, part_idx=part_idx, n_horiz=24, n_vert=12,
                    slice_thr_pct=1.5, vertex_weight=w_fr, under_weight=0.10,
                )
                loss_out = (w_fr * (F.relu(sdf_val) ** 2)).sum() / w_fr.sum().clamp(min=1.0)
                loss_in = Vt.new_zeros(())
                if inner_pts[j] is not None:
                    vis_idx = torch.nonzero(w_fr > 0.25, as_tuple=False).reshape(-1)
                    if len(vis_idx) >= 16:
                        sel_v = vis_idx[::max(1, len(vis_idx) // 256)]
                        uv_sub = torch.stack([u_v[j, sel_v], v_v[j, sel_v]], dim=-1)
                        d_in = torch.cdist(inner_pts[j], uv_sub).amin(dim=1) * (100.0 / h_px_list[j])
                        loss_in = (F.relu(d_in - 1.5) ** 2).mean()
                ls.append(0.05 * (loss_rim + 0.45 * ps["casti_exp"] + 0.45 * ps["rezy_exp"] + 0.30 * loss_out + 0.25 * loss_in))
            else:
                loss_rim = (w_rim * (sdf_val ** 2)).sum() / w_rim.sum().clamp(min=1.0)
                ps = part_and_slice_contour_loss_torch(
                    u_v[j], v_v[j], sdf_val, w_rim, part_idx=part_idx, n_horiz=24, n_vert=12,
                    slice_thr_pct=1.5,
                )
                loss_out = (F.relu(sdf_val) ** 2).mean()
                loss_in = Vt.new_zeros(())
                if inner_pts[j] is not None:
                    uv_sub = torch.stack([u_v[j, ::4], v_v[j, ::4]], dim=-1)
                    d_in = torch.cdist(inner_pts[j], uv_sub).amin(dim=1) * (100.0 / h_px_list[j])
                    loss_in = (F.relu(d_in - 1.5) ** 2).mean()
                # Škálování 0.05 převede siluetový loss (% výšky) na řád 0.1–2.0 v rovnováze s 2D kotvou a regularizací
                ls.append(0.05 * (loss_rim + 0.45 * ps["casti_exp"] + 0.45 * ps["rezy_exp"] + 0.30 * loss_out + 0.50 * loss_in))
        return ls

    # --- Kolo 2a: kalibrace tvaru (obvody, délky kostí) a globální hloubky Z proti siluetě + 2D kotvě ---
    head_neck = {"krk", "hlava"}
    arm_sec = {"nadloktí", "předloktí"}
    lo_g = torch.tensor(
        [math.log(0.92 if nm in head_neck else (0.80 if nm in arm_sec else 0.76)) for nm in FN.BODY],
        dtype=torch.float32, device=dev,
    )
    hi_g = torch.tensor(
        [math.log(1.08 if nm in head_neck else (1.14 if nm in arm_sec else 1.22)) for nm in FN.BODY],
        dtype=torch.float32, device=dev,
    )
    lo_z, hi_z = (math.log(0.96), math.log(1.04)) if any(is_cropped_list) else (math.log(0.86), math.log(1.14))
    wide_b = {0, 5}
    lo_b = torch.tensor([math.log(0.90 if i in wide_b else 0.92) for i in range(len(bone_out))],
                        dtype=torch.float32, device=dev)
    hi_b = torch.tensor([math.log(1.10 if i in wide_b else 1.08) for i in range(len(bone_out))],
                        dtype=torch.float32, device=dev)

    eff_lock_shape = bool(lock_shape) or (compute_frontal_ratio(R_out[idx]) < 0.60)
    log_g0 = torch.log(torch.as_tensor(girth_out, dtype=torch.float32, device=dev).clamp(0.76, 1.22)).clamp(lo_g, hi_g)
    log_g = log_g0.clone().detach().requires_grad_(not eff_lock_shape)
    log_sz = torch.tensor(0.0, dtype=torch.float32, device=dev, requires_grad=True)
    log_b = torch.zeros(len(bone_out), dtype=torch.float32, device=dev, requires_grad=not eff_lock_shape)
    bone_base = torch.as_tensor(bone_out, dtype=torch.float32, device=dev)
    with torch.no_grad():
        kp_in_np = mesh.k.keypoints(*mesh.k.fk(Rt, pel_s0 - (Rt @ off0), qt, Hh, bone_base[None].expand(n, -1)), Hh).cpu().numpy()

    uv_sub_a, w_sub_a, hpx_sub_a = None, None, None
    if uv_obs is not None and w_obs is not None:
        uv_sub_a = torch.as_tensor(np.asarray(uv_obs[idx], dtype=np.float32) * sc_m, dtype=torch.float32, device=dev)
        w_sub_a = torch.as_tensor(np.asarray(w_obs[idx], dtype=np.float32), dtype=torch.float32, device=dev)
        hpx_sub_a = torch.as_tensor(h_px_list, dtype=torch.float32, device=dev)[:, None]

    if steps_shape > 0:
        opt_p = [{"params": [log_sz], "lr": 0.018}]
        if not eff_lock_shape:
            opt_p.append({"params": [log_g], "lr": 0.04})
            opt_p.append({"params": [log_b], "lr": 0.015})
        opt_a = torch.optim.Adam(opt_p)
        n_sa = int(steps_shape)
        for st_a in range(n_sa):
            g_cur = torch.exp(log_g.clamp(lo_g, hi_g))[None].expand(n, -1)
            b_cur = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b)))[None].expand(n, -1)
            sz_cur = torch.exp(log_sz.clamp(lo_z, hi_z))
            pel_s = pel_s0 * sz_cur
            rp_s = pel_s - (Rt @ off0)
            Vt = mesh.vertices(Rt, rp_s, qt, Hh, bone=b_cur, girth=g_cur)
            Nr = mesh.normals(Vt)
            Rw_s, Pw_s, sf_s = mesh.k.fk(Rt, rp_s, qt, Hh, b_cur)
            kp_s = mesh.k.keypoints(Rw_s, Pw_s, sf_s, Hh)
            L_coll = capsule_self_collision_torch(kp_s, mesh.k.kp_names, height=float(H))
            ls = _sil_frame_losses(Vt, Nr)
            L_2d_shape = Vt.new_zeros(())
            if uv_sub_a is not None and w_sub_a is not None and hpx_sub_a is not None:
                z_ks = kp_s[..., 2].clamp(min=0.1)
                uv_ks = torch.stack([fa * kp_s[..., 0] / z_ks + ca, fa * kp_s[..., 1] / z_ks + da], dim=-1)
                d2_ks = (uv_ks - uv_sub_a).norm(dim=-1) / hpx_sub_a
                h2_ks = torch.where(d2_ks < 0.02, 0.5 * d2_ks * d2_ks / 0.02, d2_ks - 0.01)
                L_2d_shape = (w_sub_a * h2_ks).sum() / w_sub_a.sum().clamp(min=1.0)
            loss_a = (
                exp_frame_aggregate(torch.stack(ls))
                + 15.0 * L_2d_shape
                + 1.5 * L_coll
                + 0.05 * (log_g - log_g0).pow(2).mean()
                + 0.15 * log_sz.pow(2)
                + 0.25 * log_b.pow(2).mean()
            )
            if not torch.isfinite(loss_a):
                break
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            if on_progress is not None and (st_a == 0 or (st_a + 1) % max(1, int(progress_every)) == 0 or st_a == n_sa - 1):
                with torch.no_grad():
                    sz_snap = float(torch.exp(log_sz.clamp(lo_z, hi_z)).item())
                    g_snap = torch.exp(log_g.clamp(lo_g, hi_g)).cpu().numpy().astype(np.float32) if not eff_lock_shape else girth_out
                    b_snap = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b))).cpu().numpy().astype(np.float32) if not eff_lock_shape else bone_out
                    on_progress({
                        "phase": "Kolo 2a (shape)",
                        "phase_id": "sil_shape",
                        "step": st_a + 1,
                        "total_steps": n_sa,
                        "loss": float(loss_a.item()),
                        "q": q_out,
                        "R": R_out,
                        "pel": (pel_out * sz_snap).astype(np.float32),
                        "bone": b_snap,
                        "girth": g_snap,
                    })

    with torch.no_grad():
        sz_f = float(torch.exp(log_sz.clamp(lo_z, hi_z)).item())
        pel_out = (pel_out * sz_f).astype(np.float32)
        if not eff_lock_shape:
            girth_out = torch.exp(log_g.clamp(lo_g, hi_g)).cpu().numpy().astype(np.float32)
            bone_out = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b))).cpu().numpy().astype(np.float32)

    # --- Kolo 2b: celotělové C² B-spline dotažení (q, d_rot, pel) přímo proti obrysu siluety ---
    if steps_pose > 0 and T >= 6:
        B_sil = _bspline_basis(T, stride=6, device=dev)
        B_sub = B_sil[idx]
        M_s = B_sil.shape[1]
        dq_ctrl = torch.zeros((M_s, qt.shape[1]), dtype=torch.float32, device=dev, requires_grad=True)
        dr_ctrl = torch.zeros((M_s, 3), dtype=torch.float32, device=dev, requires_grad=True)
        dp_ctrl = torch.zeros((M_s, 3), dtype=torch.float32, device=dev, requires_grad=True)

        g_fix = torch.as_tensor(girth_out, dtype=torch.float32, device=dev)[None].expand(n, -1)
        b_fix = torch.as_tensor(bone_out, dtype=torch.float32, device=dev)[None].expand(n, -1)
        pel_sub0 = torch.as_tensor(pel_out[idx], dtype=torch.float32, device=dev)

        with torch.no_grad():
            Rw0, Pw0, sf0 = mesh.k.fk(Rt, pel_sub0 - (Rt @ off0), qt, Hh, b_fix)
            kp0_np = mesh.k.keypoints(Rw0, Pw0, sf0, Hh).cpu().numpy()
        floor_w_s = _standing_floor_weight(kp0_np, q_out[idx], ix, dof_ix, floor_n=fn_np, kind=kind)
        if any(is_cropped_list):
            floor_w_s = float(floor_w_s * float(np.mean(vis_lower_sil[idx])))
        f_cols = [ix[k] for k in ("heel_l", "heel_r", "toe_l", "toe_r") if k in ix]
        f_idx_s = torch.tensor(f_cols, device=dev) if f_cols else None

        uv_sub, w_sub, hpx_sub = None, None, None
        if uv_obs is not None and w_obs is not None:
            uv_s_np = np.asarray(uv_obs[idx], dtype=np.float32) * sc_m
            w_s_np = np.asarray(w_obs[idx], dtype=np.float32)
            uv_sub = torch.as_tensor(uv_s_np, dtype=torch.float32, device=dev)
            w_sub = torch.as_tensor(w_s_np, dtype=torch.float32, device=dev)
            for kn_, m_ in (("wrist_l", 2.0), ("wrist_r", 2.0), ("elbow_l", 1.6), ("elbow_r", 1.6), ("ankle_l", 1.5), ("ankle_r", 1.5)):
                if kn_ in ix:
                    w_sub[:, ix[kn_]] = torch.where(w_sub[:, ix[kn_]] > 0.35, w_sub[:, ix[kn_]] * m_, w_sub[:, ix[kn_]])
            hpx_sub = torch.as_tensor(h_px_list, dtype=torch.float32, device=dev)[:, None]

        # Širší rozsah dotažení na pažích (±0.50 rad ≈ 29°), ostatní ±0.25 rad (9ebf525)
        arm_dof_lim = torch.tensor(
            [0.50 if d_.name.startswith(("shoulder_", "elbow_", "sternoclavicular_")) else 0.25 for d_ in mesh.k.t.dofs],
            dtype=torch.float32, device=dev,
        )[None, :]

        z_med_s = float(np.median(pel_out[idx, 2])) if len(idx) > 0 else 3.0
        dp_lim = torch.tensor([0.06, 0.06, 0.06 * max(1.0, min(10.0, z_med_s / 3.0))], dtype=torch.float32, device=dev)
        sil0_loss: float | None = None
        sil1_loss: float | None = None
        opt_b = torch.optim.Adam([
            {"params": [dq_ctrl], "lr": 0.010},
            {"params": [dr_ctrl], "lr": 0.005},
            {"params": [dp_ctrl], "lr": 0.004},
        ])
        n_sb = int(steps_pose)
        for st_b in range(n_sb):
            dq_s = torch.clamp(B_sub @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim)
            dr_s = (B_sub @ dr_ctrl).clamp(-0.12, 0.12)
            dp_s = torch.clamp(B_sub @ dp_ctrl, min=-dp_lim, max=dp_lim)
            q_cur = (qt + dq_s).clamp(mesh.k.rom_lo, mesh.k.rom_hi)
            R_cur = Rt @ rotvec_to_R(dr_s)
            pel_cur = pel_sub0 + dp_s
            rp_cur = pel_cur - (R_cur @ off0)

            Vt = mesh.vertices(R_cur, rp_cur, q_cur, Hh, bone=b_fix, girth=g_fix)
            Nr = mesh.normals(Vt)
            Rw_b, Pw_b, sf_b = mesh.k.fk(R_cur, rp_cur, q_cur, Hh, b_fix)
            kp_b = mesh.k.keypoints(Rw_b, Pw_b, sf_b, Hh)

            ls_b = _sil_frame_losses(Vt, Nr)
            L_2d_a = Vt.new_zeros(())
            if uv_sub is not None and w_sub is not None and hpx_sub is not None:
                z_k = kp_b[..., 2].clamp(min=0.1)
                uv_k = torch.stack([fa * kp_b[..., 0] / z_k + ca, fa * kp_b[..., 1] / z_k + da], dim=-1)
                d2_k = (uv_k - uv_sub).norm(dim=-1) / hpx_sub
                h2_k = torch.where(d2_k < 0.02, 0.5 * d2_k * d2_k / 0.02, d2_k - 0.01)
                L_2d_a = (w_sub * h2_k).sum() / w_sub.sum().clamp(min=1.0)

            L_coll_a = capsule_self_collision_torch(kp_b, mesh.k.kp_names, height=float(H))
            L_rom_a = (torch.relu(mesh.k.rom_lo - (qt + dq_s)) + torch.relu((qt + dq_s) - mesh.k.rom_hi)).pow(2).mean()
            L_tw_a = _torso_twist_loss(kp_b, ix, fn_t, deadzone_deg=10.0)
            L_bal_a = _vertical_balance_loss(kp_b, ix, fn_t, deadzone_m=0.05)
            L_fl_a = Vt.new_zeros(())
            if f_idx_s is not None and floor_w_s > 0.5:
                fh_min = (kp_b[:, f_idx_s] * fn_t[None, None, :]).sum(dim=-1).amin(dim=-1)
                L_fl_a = 20.0 * (fh_min - torch.quantile(fh_min.detach(), 0.1)).pow(2).mean()

            L_reg = 0.45 * dq_ctrl.pow(2).mean() + 2.0 * dr_ctrl.pow(2).mean() + 2.5 * dp_ctrl.pow(2).mean()
            if M_s > 2:
                L_reg = (
                    L_reg
                    + 1.0 * (dq_ctrl[2:] - 2.0 * dq_ctrl[1:-1] + dq_ctrl[:-2]).pow(2).mean()
                    + 5.0 * (dr_ctrl[2:] - 2.0 * dr_ctrl[1:-1] + dr_ctrl[:-2]).pow(2).mean()
                    + 6.0 * (dp_ctrl[2:] - 2.0 * dp_ctrl[1:-1] + dp_ctrl[:-2]).pow(2).mean()
                )
            sil_b = exp_frame_aggregate(torch.stack(ls_b))
            if sil0_loss is None:
                sil0_loss = float(sil_b.item())
            sil1_loss = float(sil_b.item())
            loss_b = (
                sil_b
                + 15.0 * L_2d_a
                + 5.0 * L_coll_a
                + 12.0 * L_rom_a
                + floor_w_s * (1.2 * L_tw_a + L_bal_a + L_fl_a)
                + L_reg
            )
            if not torch.isfinite(loss_b):
                break
            opt_b.zero_grad()
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_([dq_ctrl, dr_ctrl, dp_ctrl], 1.0)
            opt_b.step()
            if on_progress is not None and (st_b == 0 or (st_b + 1) % max(1, int(progress_every)) == 0 or st_b == n_sb - 1):
                with torch.no_grad():
                    dq_f = torch.clamp(B_sil @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim).cpu().numpy()
                    dr_f = (B_sil @ dr_ctrl).clamp(-0.12, 0.12)
                    dp_f = torch.clamp(B_sil @ dp_ctrl, min=-dp_lim, max=dp_lim).cpu().numpy()
                    lo_np = mesh.k.rom_lo.cpu().numpy()
                    hi_np = mesh.k.rom_hi.cpu().numpy()
                    q_snap_b = np.clip(q_out + dq_f, lo_np, hi_np).astype(np.float32)
                    R_snap_b = (torch.as_tensor(R_out, device=dev) @ rotvec_to_R(dr_f)).cpu().numpy().astype(np.float32)
                    pel_snap_b = (pel_out + dp_f).astype(np.float32)
                    on_progress({
                        "phase": "Kolo 2b (silhouette)",
                        "phase_id": "sil_pose",
                        "step": st_b + 1,
                        "total_steps": n_sb,
                        "loss": float(loss_b.item()),
                        "q": q_snap_b,
                        "R": R_snap_b,
                        "pel": pel_snap_b,
                        "bone": bone_out,
                        "girth": girth_out,
                    })

        with torch.no_grad():
            dq_full = torch.clamp(B_sil @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim).cpu().numpy()
            dr_full = (B_sil @ dr_ctrl).clamp(-0.12, 0.12)
            dp_full = torch.clamp(B_sil @ dp_ctrl, min=-dp_lim, max=dp_lim).cpu().numpy()
            lo_all = mesh.k.rom_lo.cpu().numpy()
            hi_all = mesh.k.rom_hi.cpu().numpy()
            q_out = np.clip(q_out + dq_full, lo_all, hi_all).astype(np.float32)
            R_out = (torch.as_tensor(R_out, device=dev) @ rotvec_to_R(dr_full)).cpu().numpy().astype(np.float32)
            pel_out = (pel_out + dp_full).astype(np.float32)
        if not silhouette_pose_accept_gate(
            mesh.k, idx, kp_in_np, q_out, R_out, pel_out, bone_out, uv_obs, w_obs,
            f_t, cx_t, cy_t, h_px_list, sc_m, float(H), sil_loss_before=sil0_loss, sil_loss_after=sil1_loss,
            mesh=mesh, q_before=q_in, R_before=R_in, pel_before=pel_in, bone_before=bone_in,
            girth_before=girth_in, girth_after=girth_out, sdf_tensors=sdf_tensors, on_progress=on_progress,
        ):
            return (np.asarray(q_in, np.float32).copy(), np.asarray(R_in, np.float32).copy(),
                    np.asarray(pel_in, np.float32).copy(), np.asarray(bone_in, np.float32).copy(),
                    np.asarray(girth_in, np.float32).copy())

    return q_out, R_out, pel_out, bone_out, girth_out
