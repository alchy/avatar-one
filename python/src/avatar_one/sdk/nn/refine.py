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

from avatar_one.sdk.fit.physics_losses import capsule_self_collision_torch
from avatar_one.sdk.nn.kin import Kin, rotvec_to_R


def clean_detections(kd: np.ndarray, sc: np.ndarray, ix: dict[str, int], thr: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Vyčistí surové 2D detekce (T,K,2) + skóre (T,K): nízká jistota, 1snímkové výkyvy a L/P záměny → váha 0."""
    T, K, _ = kd.shape
    kp = np.asarray(kd, dtype=np.float32).copy()
    score = np.asarray(sc, dtype=np.float32).copy()
    ok = np.isfinite(kp).all(-1) & np.isfinite(score) & (score > thr)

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


def _smooth_1d_tridiag(x: np.ndarray, lam: float) -> np.ndarray:
    T = len(x)
    if T < 3 or lam <= 0:
        return x.copy()
    A = np.zeros((T, T), dtype=np.float64)
    A[0, 0] = 1.0 + lam
    A[0, 1] = -lam
    A[-1, -1] = 1.0 + lam
    A[-1, -2] = -lam
    for t in range(1, T - 1):
        A[t, t - 1] = -lam
        A[t, t] = 1.0 + 2.0 * lam
        A[t, t + 1] = -lam
    return np.linalg.solve(A, x.astype(np.float64)).astype(np.float32)


def solve_root_ls(kp_local: np.ndarray, uv_obs: np.ndarray, w_obs: np.ndarray,
                  f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                  pel_fallback: np.ndarray | None = None, lam_smooth: float = 1.5) -> np.ndarray:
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
            delta = 0.03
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


def _detect_foot_anchors(X0: np.ndarray, ix: dict[str, int], fps: float,
                         contact_prob: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detekce opory chodidel s hysterezí → (target_xyz, w_xz, w_y) v pořadí (heel_l, heel_r, toe_l, toe_r)."""
    T = len(X0)
    fnames = ("heel_l", "heel_r", "toe_l", "toe_r")
    F = X0[:, [ix[n] for n in fnames]]
    pel = 0.5 * (X0[:, ix["hip_l"]] + X0[:, ix["hip_r"]])

    vp = np.zeros(T, dtype=np.float32)
    if T > 1:
        vp[1:] = np.linalg.norm(np.diff(pel, axis=0), axis=-1) * fps
        vp[0] = vp[1]
    k = min(7, T)
    vps = np.convolve(vp, np.ones(k) / k, mode="same")
    standing = _morph_clean(vps < 0.18, min_run=5, max_gap=5)

    vf = np.zeros((T, 4), dtype=np.float32)
    if T > 1:
        vf[1:] = np.linalg.norm(np.diff(F[..., [0, 2]], axis=0), axis=-1) * fps
        vf[0] = vf[1]
    if T >= 3:
        for j in range(4):
            vf[:, j] = np.convolve(vf[:, j], np.ones(3) / 3, mode="same")

    y_ground = float(np.percentile(F[..., 1].max(axis=1), 95))
    target = F.copy()
    w_xz = np.zeros((T, 4), dtype=np.float32)
    w_y = np.zeros((T, 4), dtype=np.float32)

    for side_idx in ((0, 2), (1, 3)):
        f_y = np.maximum(F[:, side_idx[0], 1], F[:, side_idx[1], 1])
        f_v = np.minimum(vf[:, side_idx[0]], vf[:, side_idx[1]])
        near_g = (y_ground - f_y) < 0.075
        raw_c = (standing & near_g) | ((~standing) & ((y_ground - f_y) < 0.055) & (f_v < 0.45))
        if contact_prob is not None and len(contact_prob) == T:
            p_side = np.maximum(contact_prob[:, side_idx[0]], contact_prob[:, side_idx[1]])
            raw_c = raw_c | ((~standing) & (p_side > 0.65) & ((y_ground - f_y) < 0.07) & (f_v < 0.55))
        c_mask = _morph_clean(raw_c, min_run=4, max_gap=6)

        i = 0
        while i < T:
            if not c_mask[i]:
                i += 1
                continue
            j = i
            while j < T and c_mask[j]:
                j += 1
            for fi in side_idx:
                seg_F = F[i:j, fi]
                y_med = float(np.median(seg_F[:, 1]))
                y_anch = y_ground if abs(y_ground - y_med) < 0.05 else y_med
                target[i:j, fi, 1] = y_anch
                w_y[i:j, fi] = 1.0
                xz_med = np.median(seg_F[:, [0, 2]], axis=0)
                spread = float(np.percentile(np.linalg.norm(seg_F[:, [0, 2]] - xz_med, axis=-1), 90))
                if spread < 0.09:
                    target[i:j, fi, 0] = xz_med[0]
                    target[i:j, fi, 2] = xz_med[1]
                    w_xz[i:j, fi] = 1.0
                else:
                    sm_xz = _smooth_1d_tridiag(seg_F[:, [0, 2]], lam=30.0)
                    target[i:j, fi, 0] = sm_xz[:, 0]
                    target[i:j, fi, 2] = sm_xz[:, 1]
                    w_xz[i:j, fi] = 0.6
            i = j

    return target, w_xz, w_y


def refine_segment(q_nn: np.ndarray, R_nn: np.ndarray, pel_nn: np.ndarray, bone: np.ndarray,
                   uv_obs: np.ndarray, w_obs: np.ndarray,
                   f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                   kin: Kin, fps: float = 30.0, contact_prob: np.ndarray | None = None,
                   steps: int = 50, H: float = 1.70) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dvoufázové IK doladění výstupu fit-net nad segmentem → `(q_ref, R_ref, pel_ref)` v OpenCV kameře."""
    T = len(q_nn)
    if T < 2:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), np.asarray(pel_nn, np.float32)

    ix = {n: i for i, n in enumerate(kin.kp_names)}
    dev = kin.offset.device
    qt0 = torch.as_tensor(q_nn, dtype=torch.float32, device=dev)
    Rt0 = torch.as_tensor(R_nn, dtype=torch.float32, device=dev)
    bt = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
    Hh = torch.full((T,), H, dtype=torch.float32, device=dev)
    off0 = kin.offset[0] * H

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3, device=dev), qt0, Hh, bt)
        kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).cpu().numpy()

    pel_ls = solve_root_ls(kp_loc0, uv_obs, w_obs, f_t, cx_t, cy_t, pel_fallback=pel_nn, lam_smooth=1.5)
    X0 = kp_loc0 + pel_ls[:, None, :]
    f_tgt_np, w_xz_np, w_y_np = _detect_foot_anchors(X0, ix, fps, contact_prob=contact_prob)
    if steps <= 0:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), pel_ls

    q = qt0.clone().detach().requires_grad_(True)
    d_rot = torch.zeros(T, 3, dtype=torch.float32, device=dev, requires_grad=True)
    pel_ls_t = torch.as_tensor(pel_ls, dtype=torch.float32, device=dev)
    pel = pel_ls_t.clone().detach().requires_grad_(True)

    uv_t = torch.as_tensor(uv_obs, dtype=torch.float32, device=dev)
    w_t = torch.as_tensor(w_obs, dtype=torch.float32, device=dev)
    fa = torch.as_tensor(f_t, dtype=torch.float32, device=dev)[:, None]
    ca = torch.as_tensor(cx_t, dtype=torch.float32, device=dev)[:, None]
    da = torch.as_tensor(cy_t, dtype=torch.float32, device=dev)[:, None]

    ys = np.where(w_obs > 0, uv_obs[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx_arr = np.full(T, np.nan, dtype=np.float64)
    if has_y.any():
        hpx_arr[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)
    hpx_med = float(np.nanmedian(hpx_arr)) if np.isfinite(hpx_arr).any() else 200.0
    hpx_arr = np.where(np.isfinite(hpx_arr) & (hpx_arr > 20.0), hpx_arr, max(hpx_med, 50.0))
    hpx_t = torch.as_tensor(hpx_arr, dtype=torch.float32, device=dev)[:, None]

    f_idx = torch.tensor([ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r")], device=dev)
    f_tgt = torch.as_tensor(f_tgt_np, dtype=torch.float32, device=dev)
    w_xz = torch.as_tensor(w_xz_np, dtype=torch.float32, device=dev)
    w_y = torch.as_tensor(w_y_np, dtype=torch.float32, device=dev)

    w_t_eff = w_t.clone()
    # Zvýšená váha koncových kloubů (zápěstí, lokty, kotníky, kolena, nos) pro přesné přichycení končetin k videu
    limb_boost = {
        "wrist_l": 1.7, "wrist_r": 1.7, "elbow_l": 1.45, "elbow_r": 1.45,
        "ankle_l": 1.6, "ankle_r": 1.6, "knee_l": 1.45, "knee_r": 1.45,
        "nose": 1.4, "shoulder_l": 1.3, "shoulder_r": 1.3,
    }
    for kname, mult in limb_boost.items():
        if kname in ix:
            w_t_eff[:, ix[kname]] = w_t_eff[:, ix[kname]] * float(mult)
    for fi_loc, fn_ in enumerate(("heel_l", "heel_r", "toe_l", "toe_r")):
        w_t_eff[:, ix[fn_]] = w_t_eff[:, ix[fn_]] * (1.0 - 0.65 * w_xz[:, fi_loc])
    w_t_eff[:, ix["ankle_l"]] = w_t_eff[:, ix["ankle_l"]] * (1.0 - 0.35 * torch.maximum(w_xz[:, 0], w_xz[:, 2]))
    w_t_eff[:, ix["ankle_r"]] = w_t_eff[:, ix["ankle_r"]] * (1.0 - 0.35 * torch.maximum(w_xz[:, 1], w_xz[:, 3]))

    ih_l, ih_r = ix["hip_l"], ix["hip_r"]
    is_l, is_r = ix["shoulder_l"], ix["shoulder_r"]
    wo = (uv_t[:, ih_l, 0] - uv_t[:, ih_r, 0]) + (uv_t[:, is_l, 0] - uv_t[:, is_r, 0])
    cs = torch.minimum(torch.minimum(w_t[:, ih_l], w_t[:, ih_r]), torch.minimum(w_t[:, is_l], w_t[:, is_r]))
    side_mask = (cs > 0.4) & (wo.abs() > 0.08 * hpx_t[:, 0])
    side_sign = torch.sign(wo)
    yaw_lim_rad_s = math.radians(260.0)

    def _yaw_rate_t(P, ia, ib):
        d = P[:, ib] - P[:, ia]
        h = torch.stack([d[:, 0], d[:, 2]], -1)
        cr = h[1:, 0] * h[:-1, 1] - h[1:, 1] * h[:-1, 0]
        dt = (h[1:] * h[:-1]).sum(-1)
        return torch.atan2(cr, dt + 1e-8).abs() * fps

    opt = torch.optim.Adam([
        {"params": [q], "lr": 0.045},
        {"params": [d_rot], "lr": 0.025},
        {"params": [pel], "lr": 0.025},
    ])

    for st in range(steps):
        scale = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps - 1)))
        for pg, base_lr in zip(opt.param_groups, (0.045, 0.025, 0.025)):
            pg["lr"] = base_lr * scale

        R = Rt0 @ rotvec_to_R(d_rot)
        Rw, Pw, sf = kin.fk(R, pel - (R @ off0), q, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)

        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([fa * kp3[..., 0] / z_c + ca, fa * kp3[..., 1] / z_c + da], -1)
        d2 = (uv - uv_t).norm(dim=-1) / hpx_t
        h2 = torch.where(d2 < 0.015, 0.5 * d2 * d2 / 0.015, d2 - 0.0075)
        L_2d = (w_t_eff * h2).sum() / w_t_eff.sum().clamp(min=1.0)
        L_anc = 0.05 * (q - qt0).pow(2).mean() + 0.35 * d_rot.pow(2).mean() + 0.60 * (pel - pel_ls_t).pow(2).mean()

        F_cur = kp3[:, f_idx]
        exz = (F_cur[..., [0, 2]] - f_tgt[..., [0, 2]]).pow(2).sum(-1)
        ey = (F_cur[..., 1] - f_tgt[..., 1]).pow(2)
        L_foot = 16.0 * (w_xz * exz).sum() / w_xz.sum().clamp(min=1.0) \
            + 30.0 * (w_y * ey).sum() / w_y.sum().clamp(min=1.0)
        if T > 1:
            w_xz_m = torch.minimum(w_xz[1:], w_xz[:-1])
            w_y_m = torch.minimum(w_y[1:], w_y[:-1])
            vxz = ((F_cur[1:, :, [0, 2]] - F_cur[:-1, :, [0, 2]]) * fps).pow(2).sum(-1)
            vy = ((F_cur[1:, :, 1] - F_cur[:-1, :, 1]) * fps).pow(2)
            L_foot = L_foot + 4.0 * (w_xz_m * vxz).sum() / w_xz_m.sum().clamp(min=1.0) \
                + 6.0 * (w_y_m * vy).sum() / w_y_m.sum().clamp(min=1.0)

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

        L_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(H))
        L_rom = (torch.relu(kin.rom_lo - q) + torch.relu(q - kin.rom_hi)).pow(2).mean()
        loss = 22.0 * L_2d + L_anc + L_foot + L_rot + L_sm + 1.5 * L_side + 3.0 * L_coll + 6.0 * L_rom
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q, d_rot, pel], 1.0)
        opt.step()

    # Fáze 2: foot-lock polish jen na dolních končetinách (DOF hip/knee/ankle) + mikro-posun pánve
    leg_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_"))]
    if leg_idx and steps >= 20:
        with torch.no_grad():
            R_fix = (Rt0 @ rotvec_to_R(d_rot)).detach()
            q_fix = q.clamp(kin.rom_lo, kin.rom_hi).detach()
            pel_fix = pel.detach()
            Rw1, Pw1, sf1 = kin.fk(R_fix, pel_fix - (R_fix @ off0), q_fix, Hh, bt)
            X1 = kin.keypoints(Rw1, Pw1, sf1, Hh).cpu().numpy()
        f_tgt2_np, w_xz2_np, w_y2_np = _detect_foot_anchors(X1, ix, fps, contact_prob=contact_prob)
        if (w_xz2_np.sum() > 0) or (w_y2_np.sum() > 0):
            f_tgt2 = torch.as_tensor(f_tgt2_np, dtype=torch.float32, device=dev)
            w_xz2 = torch.as_tensor(w_xz2_np, dtype=torch.float32, device=dev)
            w_y2 = torch.as_tensor(w_y2_np, dtype=torch.float32, device=dev)
            w_xz2_m = torch.minimum(w_xz2[1:], w_xz2[:-1])
            w_y2_m = torch.minimum(w_y2[1:], w_y2[:-1])

            q_leg = q_fix[:, leg_idx].clone().detach().requires_grad_(True)
            dpel = torch.zeros_like(pel_fix, requires_grad=True)
            n_pol = max(40, steps)
            opt2 = torch.optim.Adam([{"params": [q_leg], "lr": 0.008}, {"params": [dpel], "lr": 0.004}])
            for sp_ in range(n_pol):
                sc_ = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * sp_ / max(1, n_pol - 1)))
                opt2.param_groups[0]["lr"] = 0.008 * sc_
                opt2.param_groups[1]["lr"] = 0.004 * sc_
                q_cur = q_fix.clone()
                q_cur[:, leg_idx] = q_leg
                pel_cur = pel_fix + dpel
                Rw2, Pw2, sf2 = kin.fk(R_fix, pel_cur - (R_fix @ off0), q_cur, Hh, bt)
                kp3_2 = kin.keypoints(Rw2, Pw2, sf2, Hh)
                Fc = kp3_2[:, f_idx]
                z2 = kp3_2[..., 2].clamp(min=0.1)
                uv2 = torch.stack([fa * kp3_2[..., 0] / z2 + ca, fa * kp3_2[..., 1] / z2 + da], -1)
                d2_2 = (uv2 - uv_t).norm(dim=-1) / hpx_t
                L_2d_2 = (w_t_eff * d2_2).sum() / w_t_eff.sum().clamp(min=1.0)
                exz = (Fc[..., [0, 2]] - f_tgt2[..., [0, 2]]).pow(2).sum(-1)
                ey = (Fc[..., 1] - f_tgt2[..., 1]).pow(2)
                Lf = 16.0 * (w_xz2 * exz).sum() / w_xz2.sum().clamp(min=1.0) \
                    + 35.0 * (w_y2 * ey).sum() / w_y2.sum().clamp(min=1.0)
                if T > 1:
                    vxz = ((Fc[1:, :, [0, 2]] - Fc[:-1, :, [0, 2]]) * fps).pow(2).sum(-1)
                    vy = ((Fc[1:, :, 1] - Fc[:-1, :, 1]) * fps).pow(2)
                    Lf = Lf + 8.0 * (w_xz2_m * vxz).sum() / w_xz2_m.sum().clamp(min=1.0) \
                        + 10.0 * (w_y2_m * vy).sum() / w_y2_m.sum().clamp(min=1.0)
                L_keep = 0.05 * (q_leg - q_fix[:, leg_idx]).pow(2).mean() + 0.2 * dpel.pow(2).mean()
                L_rom2 = (torch.relu(kin.rom_lo[leg_idx] - q_leg) + torch.relu(q_leg - kin.rom_hi[leg_idx])).pow(2).mean() * 10.0
                L_sm2 = (q_leg[2:] - 2.0 * q_leg[1:-1] + q_leg[:-2]).pow(2).mean() * 1.5 if T > 2 else 0.0
                loss2 = 12.0 * L_2d_2 + Lf + L_keep + L_rom2 + L_sm2
                if not torch.isfinite(loss2):
                    break
                opt2.zero_grad()
                loss2.backward()
                torch.nn.utils.clip_grad_norm_([q_leg, dpel], 1.0)
                opt2.step()
            with torch.no_grad():
                q_out = q_fix.clone()
                q_out[:, leg_idx] = q_leg.clamp(kin.rom_lo[leg_idx], kin.rom_hi[leg_idx])
                return q_out.cpu().numpy().astype(np.float32), R_fix.cpu().numpy().astype(np.float32), (pel_fix + dpel).cpu().numpy().astype(np.float32)

    with torch.no_grad():
        R_out = (Rt0 @ rotvec_to_R(d_rot)).cpu().numpy().astype(np.float32)
        q_out = q.clamp(kin.rom_lo, kin.rom_hi).cpu().numpy().astype(np.float32)
        pel_out = pel.cpu().numpy().astype(np.float32)
    return q_out, R_out, pel_out
