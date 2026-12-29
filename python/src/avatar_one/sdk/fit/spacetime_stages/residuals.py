"""Sestavení pásových normálních rovnic (rezidua a analytické Jacobiány) pro `spacetime/1`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kinematic_model import KinematicModel, _rotvec_to_mat_batch
from avatar_one.sdk.core import anatomy as anat_mod
from avatar_one.sdk.core import collision as col_mod
from avatar_one.sdk.core.camera import Camera

from .priors import (
    FrameSDF,
    MocapPrior,
    SpaceTimeConfig,
    _anatomy_residuals_and_jac,
    _huber_weights,
    _neck_clavicle_residuals_and_jac,
    _sample_flow,
    _seg_closest_points,
    capsule_rim_points,
    project_with_jacobian,
)


@dataclass
class ResidualContext:
    """Předpočítaný kontext klipu pro vyhodnocení reziduí a Jacobiánů v `assemble_normal_equations`."""

    height: float
    dt: float
    cams: list[Camera]
    kp_target: np.ndarray
    kp_weight: np.ndarray
    person_h: np.ndarray
    cfg: SpaceTimeConfig
    sdfs: list[FrameSDF | None]
    flows: list[np.ndarray]
    g_n: np.ndarray | None
    g_d: float
    P_horiz: np.ndarray
    foot_ki: np.ndarray
    still_scale: np.ndarray
    head_top_ki: int | None
    max_tilt_rate_rad_s: float
    head_dofs: list[int]
    torso_dofs: list[int]
    tw_dofs: list[int]
    anat: anat_mod.Anatomy
    mocap_prior: MocapPrior | None
    col: col_mod.Collider
    col_pairs_caps: list[tuple[int, int, int]]


def assemble_normal_equations(
    ctx: ResidualContext,
    km: KinematicModel,
    contacts: np.ndarray | None,
    rp: np.ndarray,
    rr: np.ndarray,
    q_: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Sestaví bloky pásové matice normálních rovnic `(H_diag, H_off1, H_off2)`, gradient a celkovou cenu."""
    T, D = len(q_), km.D
    cfg, height, dt, cams = ctx.cfg, ctx.height, ctx.dt, ctx.cams
    kp_target, kp_weight, person_h = ctx.kp_target, ctx.kp_weight, ctx.person_h
    sdfs, flows, g_n, g_d, P_horiz = ctx.sdfs, ctx.flows, ctx.g_n, ctx.g_d, ctx.P_horiz
    foot_ki, still_scale, head_top_ki = ctx.foot_ki, ctx.still_scale, ctx.head_top_ki
    max_tilt_rate_rad_s = ctx.max_tilt_rate_rad_s
    head_dofs, torso_dofs, tw_dofs = ctx.head_dofs, ctx.torso_dofs, ctx.tw_dofs
    anat, mocap_prior, col, col_pairs_caps = ctx.anat, ctx.mocap_prior, ctx.col, ctx.col_pairs_caps

    fk = km.fk_batch(rp, rr, q_, height)
    K = fk["K"]  # (T, n_kp, 3)
    JK = km.point_jacobian(fk, K, km.kp_seg)  # (T, n_kp, 3, D)

    H_diag = np.zeros((T, D, D), float)
    H_off1 = np.zeros((max(T - 1, 0), D, D), float)  # blok (t, t+1)
    H_off2 = np.zeros((max(T - 2, 0), D, D), float)  # blok (t, t+2)
    grad = np.zeros((T, D), float)
    cost = 0.0

    def add_local(t_idx: int, r: np.ndarray, J: np.ndarray, w: float):
        nonlocal cost
        if len(r) == 0:
            return
        rw = r * w
        Jw = J * w
        cost += 0.5 * float(rw @ rw)
        H_diag[t_idx] += Jw.T @ Jw
        grad[t_idx] += Jw.T @ rw

    def add_pair(t0: int, t1: int, r: np.ndarray, J0: np.ndarray, J1: np.ndarray, w: float):
        nonlocal cost
        if len(r) == 0:
            return
        rw = r * w
        J0w, J1w = J0 * w, J1 * w
        cost += 0.5 * float(rw @ rw)
        H_diag[t0] += J0w.T @ J0w
        H_diag[t1] += J1w.T @ J1w
        H_off1[t0] += J0w.T @ J1w
        grad[t0] += J0w.T @ rw
        grad[t1] += J1w.T @ rw

    def add_triple(t0: int, r: np.ndarray, J0: np.ndarray, J1: np.ndarray, J2: np.ndarray, w: float):
        nonlocal cost
        if len(r) == 0:
            return
        rw = r * w
        J0w, J1w, J2w = J0 * w, J1 * w, J2 * w
        cost += 0.5 * float(rw @ rw)
        H_diag[t0] += J0w.T @ J0w
        H_diag[t0 + 1] += J1w.T @ J1w
        H_diag[t0 + 2] += J2w.T @ J2w
        H_off1[t0] += J0w.T @ J1w
        H_off1[t0 + 1] += J1w.T @ J2w
        H_off2[t0] += J0w.T @ J2w
        grad[t0] += J0w.T @ rw
        grad[t0 + 1] += J1w.T @ rw
        grad[t0 + 2] += J2w.T @ rw

    # 1) 2D klíčové body (Huber) + uložení promítnutých bodů a Jacobiánů pro optický tok
    uv_all = np.zeros((T, km.n_kp, 2), float)
    J_uv_all = np.zeros((T, km.n_kp, 2, D), float)
    for t in range(T):
        uv, z, J_cam = project_with_jacobian(cams[t], K[t])
        J_uv = np.einsum("kij,kjd->kid", J_cam, JK[t])
        uv_all[t] = uv
        J_uv_all[t] = J_uv

        vis = kp_weight[t] > 0
        if vis.any():
            diff = (uv[vis] - kp_target[t, vis]) / person_h[t]
            rn = np.linalg.norm(diff, axis=1)
            hw = _huber_weights(rn, cfg.huber_kp) * kp_weight[t, vis]
            r_kp = (diff * hw[:, None]).ravel()
            J_kp = (J_uv[vis] * (hw / person_h[t])[:, None, None]).reshape(-1, D)
            add_local(t, r_kp, J_kp, cfg.w_kp)

        beh = z < 0.2
        if beh.any():
            r_b = 0.2 - z[beh]
            J_b = -np.einsum("j,kjd->kd", cams[t].R[2], JK[t, beh])
            add_local(t, r_b, J_b, 20.0)

    # 2) SDF siluety na obrysových bodech kapslí (vně masky -> tlačí dovnitř)
    if cfg.w_sdf_out > 0 and any(s is not None for s in sdfs):
        rim_pts, rim_segs = capsule_rim_points(km, fk, cams, height, n_axial=3)
        J_rim = km.point_jacobian(fk, rim_pts, rim_segs)
        M_rim = rim_pts.shape[1]
        w_norm = cfg.w_sdf_out / np.sqrt(max(M_rim, 1))
        for t in range(T):
            if sdfs[t] is None:
                continue
            uv_r, z_r, Jc_r = project_with_jacobian(cams[t], rim_pts[t])
            val, g_uv = sdfs[t].sample(uv_r, "out")
            active = (val > 0.5) & (z_r > 0.2)
            if active.any():
                r_s = val[active] / person_h[t]
                g_p = np.einsum("mi,mij->mj", g_uv[active], Jc_r[active])
                J_s = np.einsum("mj,mjd->md", g_p, J_rim[t, active]) / person_h[t]
                add_local(t, r_s, J_s, w_norm)

    # 3) Optický tok (DIS) jako přímý cíl 2D rychlosti kloubů (t -> t+1)
    if cfg.w_flow > 0 and flows:
        for t in range(T - 1):
            vis = (kp_weight[t] > 0.4) & (kp_weight[t + 1] > 0.4)
            if not vis.any():
                continue
            fl = _sample_flow(flows[t], uv_all[t, vis])
            r_fl = ((uv_all[t + 1, vis] - uv_all[t, vis]) - fl) / person_h[t]
            rn = np.linalg.norm(r_fl, axis=1)
            hw = _huber_weights(rn, 0.04)
            r_vec = (r_fl * hw[:, None]).ravel()
            sc = (hw / person_h[t])[:, None, None]
            J0 = (-J_uv_all[t, vis] * sc).reshape(-1, D)
            J1 = (J_uv_all[t + 1, vis] * sc).reshape(-1, D)
            add_pair(t, t + 1, r_vec, J0, J1, cfg.w_flow / np.sqrt(max(int(vis.sum()), 1)))

    # 4) Kontakty chodidel a neprostupnost podlahy
    if g_n is not None:
        for t in range(T):
            Pf = K[t, foot_ki]
            hf = Pf @ g_n + g_d
            pen = hf < 0.0
            if pen.any():
                r_flr = hf[pen] / height
                J_flr = np.einsum("j,fjd->fd", g_n, JK[t, foot_ki[pen]]) / height
                add_local(t, r_flr, J_flr, cfg.w_foot_floor)
            if contacts is not None and contacts[t].any():
                c_idx = np.where(contacts[t])[0]
                r_ch = hf[c_idx] / height
                J_ch = np.einsum("j,fjd->fd", g_n, JK[t, foot_ki[c_idx]]) / height
                add_local(t, r_ch, J_ch, cfg.w_foot_lock)
        if contacts is not None:
            for t in range(T - 1):
                both = contacts[t] & contacts[t + 1]
                if not both.any():
                    continue
                c_idx = np.where(both)[0]
                ki_c = foot_ki[c_idx]
                diff_3d = K[t + 1, ki_c] - K[t, ki_c]
                r_sl = (diff_3d / height).ravel()
                J0 = (-JK[t, ki_c] / height).reshape(-1, D)
                J1 = (JK[t + 1, ki_c] / height).reshape(-1, D)
                add_pair(t, t + 1, r_sl, J0, J1, cfg.w_foot_lock)

    # 5) Setrvačnost těžiště (zrychlení CoM v půdorysu -> nulové zuby) + stabilizace hlavy
    com = fk["com"]
    J_com = km.com_jacobian(fk)
    if cfg.w_com_acc > 0 and T >= 3:
        com_h = com @ P_horiz.T
        J_com_h = np.einsum("ij,tjd->tid", P_horiz, J_com)
        for t in range(T - 2):
            acc_h = (com_h[t + 2] - 2.0 * com_h[t + 1] + com_h[t]) / (dt * dt)
            w_c = cfg.w_com_acc * np.sqrt(still_scale[t + 1]) * 0.06
            inv_dt2 = 1.0 / (dt * dt)
            add_triple(
                t,
                acc_h,
                J_com_h[t] * inv_dt2,
                -2.0 * J_com_h[t + 1] * inv_dt2,
                J_com_h[t + 2] * inv_dt2,
                w_c,
            )

    if head_top_ki is not None:
        H_pts = K[:, head_top_ki]
        JH_pts = JK[:, head_top_ki]
        if cfg.w_head_acc > 0 and T >= 3:
            inv_dt2 = 1.0 / (dt * dt)
            for t in range(T - 2):
                acc_hd = (H_pts[t + 2] - 2.0 * H_pts[t + 1] + H_pts[t]) * inv_dt2
                w_ha = cfg.w_head_acc * np.sqrt(still_scale[t + 1]) * 0.045
                add_triple(
                    t,
                    acc_hd,
                    JH_pts[t] * inv_dt2,
                    -2.0 * JH_pts[t + 1] * inv_dt2,
                    JH_pts[t + 2] * inv_dt2,
                    w_ha,
                )
        if cfg.w_head_com > 0:
            com_h = com @ P_horiz.T
            J_com_h = np.einsum("ij,tjd->tid", P_horiz, J_com)
            hd_h = H_pts @ P_horiz.T
            J_hd_h = np.einsum("ij,tjd->tid", P_horiz, JH_pts)
            for t in range(T):
                diff_hc = hd_h[t] - com_h[t]
                dist_hc = float(np.linalg.norm(diff_hc))
                if dist_hc > 0.10:
                    ex = dist_hc - 0.10
                    n_hc = diff_hc / max(dist_hc, 1e-6)
                    J_hc = (n_hc @ (J_hd_h[t] - J_com_h[t]))[None, :]
                    add_local(t, np.array([ex]), J_hc, cfg.w_head_com)

    # Rovnováha CoM s dynamicky zesilovanými závažími na zápěstích + pádová/kolizní bariéra při náklonu
    wl_ki = km.kp_idx.get("wrist_l")
    wr_ki = km.kp_idx.get("wrist_r")
    shl_ki = km.kp_idx.get("shoulder_l")
    shr_ki = km.kp_idx.get("shoulder_r")
    weight_amp_t = np.ones(T, dtype=float)
    if cfg.w_com_balance > 0 and len(foot_ki) > 0:
        mw0 = max(0.0, float(cfg.wrist_weight_frac))
        feet_mid = K[:, foot_ki].mean(axis=1)
        J_feet_mid = JK[:, foot_ki].mean(axis=1)
        feet_h = feet_mid @ P_horiz.T
        J_feet_h = np.einsum("ij,tjd->tid", P_horiz, J_feet_mid)
        com_base_h = com @ P_horiz.T
        for t in range(T):
            dz = 0.045 if still_scale[t] > 2.2 else 0.11
            base_ex = max(0.0, float(np.linalg.norm(com_base_h[t] - feet_h[t])) - dz)
            amp = float(np.clip(1.0 + 4.0 * (base_ex / 0.08) ** 2, 1.0, 8.0))
            weight_amp_t[t] = amp
            mw_t = mw0 * amp
            if mw_t > 0.0 and wl_ki is not None and wr_ki is not None:
                inv_m = 1.0 / (1.0 + 2.0 * mw_t)
                c_eff_t = (com[t] + mw_t * (K[t, wl_ki] + K[t, wr_ki])) * inv_m
                Jc_eff_t = (J_com[t] + mw_t * (JK[t, wl_ki] + JK[t, wr_ki])) * inv_m
            else:
                c_eff_t, Jc_eff_t = com[t], J_com[t]
            c_h = P_horiz @ c_eff_t
            Jc_h = P_horiz @ Jc_eff_t
            diff_cf = c_h - feet_h[t]
            dist_cf = float(np.linalg.norm(diff_cf))
            if dist_cf > dz:
                ex = dist_cf - dz
                accel_mult = float(np.sqrt(1.0 + 4.0 * (ex / 0.08) ** 2))
                if dist_cf > 0.11:
                    accel_mult *= float(1.0 + 2.0 * np.sqrt(amp) * ((dist_cf - 0.11) / 0.06))
                n_cf = diff_cf / max(dist_cf, 1e-6)
                J_cf = (n_cf @ (Jc_h - J_feet_h[t]))[None, :]
                add_local(t, np.array([ex]), J_cf, cfg.w_com_balance * accel_mult)

    # Moment dynamicky zesílených závaží na zápěstích kolem ramen
    if cfg.w_wrist_instab > 0 and wl_ki is not None and wr_ki is not None and shl_ki is not None and shr_ki is not None:
        for w_ki, s_ki in ((wl_ki, shl_ki), (wr_ki, shr_ki)):
            lev_h = (K[:, w_ki] - K[:, s_ki]) @ P_horiz.T
            J_lev_h = np.einsum("ij,tjd->tid", P_horiz, JK[:, w_ki] - JK[:, s_ki])
            for t in range(T):
                d_lev = float(np.linalg.norm(lev_h[t]))
                w_dz = 0.09
                if d_lev > w_dz:
                    ex_w = d_lev - w_dz
                    w_mult = float(np.sqrt(weight_amp_t[t] * (1.0 + 2.0 * (ex_w / 0.14) ** 2)))
                    n_lev = lev_h[t] / max(d_lev, 1e-6)
                    J_w = (n_lev @ J_lev_h[t])[None, :]
                    add_local(t, np.array([ex_w]), J_w, cfg.w_wrist_instab * w_mult)

    # Vzpřímená osa trupu (shoulder_mid nad hip_mid) + fyzikální limit rychlosti náklonu (max °/s)
    hl_ki = km.kp_idx.get("hip_l")
    hr_ki = km.kp_idx.get("hip_r")
    if shl_ki is not None and shr_ki is not None and hl_ki is not None and hr_ki is not None:
        torso_vec = 0.5 * (K[:, shl_ki] + K[:, shr_ki]) - 0.5 * (K[:, hl_ki] + K[:, hr_ki])
        J_torso = 0.5 * (JK[:, shl_ki] + JK[:, shr_ki]) - 0.5 * (JK[:, hl_ki] + JK[:, hr_ki])
        torso_h = torso_vec @ P_horiz.T
        J_torso_h = np.einsum("ij,tjd->tid", P_horiz, J_torso)
        L_torso = max(0.30 * float(height), 0.35)
        if cfg.w_spine_upright > 0:
            sp_dz = 0.035 * (float(height) / 1.70)
            for t in range(T):
                d_sp = float(np.linalg.norm(torso_h[t]))
                if d_sp > sp_dz:
                    ex_sp = d_sp - sp_dz
                    sp_mult = float(np.sqrt(1.0 + 3.0 * (ex_sp / 0.08) ** 2))
                    n_sp = torso_h[t] / max(d_sp, 1e-6)
                    add_local(t, np.array([ex_sp]), (n_sp @ J_torso_h[t])[None, :], cfg.w_spine_upright * sp_mult)
        if cfg.w_tilt_rate > 0 and T >= 2:
            inv_l_dt = 1.0 / (L_torso * dt)
            for t in range(T - 1):
                d_th = torso_h[t + 1] - torso_h[t]
                rate_vec = d_th * inv_l_dt
                rate_mag = float(np.linalg.norm(rate_vec))
                J0_r = -J_torso_h[t] * inv_l_dt
                J1_r = J_torso_h[t + 1] * inv_l_dt
                sc_t = float(np.sqrt(0.5 * (still_scale[t] + still_scale[t + 1])))
                add_pair(t, t + 1, rate_vec, J0_r, J1_r, 0.25 * cfg.w_tilt_rate * sc_t)
                if rate_mag > max_tilt_rate_rad_s:
                    ex_r = rate_mag - max_tilt_rate_rad_s
                    n_r = rate_vec / max(rate_mag, 1e-6)
                    add_pair(t, t + 1, np.array([ex_r]), (n_r @ J0_r)[None, :], (n_r @ J1_r)[None, :], cfg.w_tilt_rate)

    # 6) Časová plynulost úhlů q a kořene (1. a 2. diference; silnější pro krk/hlavu i trup)
    w_vq = np.full(km.n_dof, cfg.w_vel_q)
    w_aq = np.full(km.n_dof, cfg.w_acc_q)
    for hdi in head_dofs:
        w_vq[hdi] *= cfg.head_dof_smooth
        w_aq[hdi] *= cfg.head_dof_smooth
    for tdi in torso_dofs:
        w_vq[tdi] *= cfg.torso_dof_smooth
        w_aq[tdi] *= cfg.torso_dof_smooth
    w_v_vec = np.concatenate([
        np.full(3, cfg.w_vel_root / height),
        np.full(3, cfg.w_vel_root * 1.1),
        w_vq,
    ])
    w_a_vec = np.concatenate([
        np.full(3, cfg.w_acc_root / height),
        np.full(3, cfg.w_acc_root * 1.1),
        w_aq,
    ])
    R_root = _rotvec_to_mat_batch(rr)
    for t in range(T - 1):
        dpos = rp[t + 1] - rp[t]
        drot = Rotation.from_matrix(R_root[t + 1] @ R_root[t].T).as_rotvec()
        dq = q_[t + 1] - q_[t]
        r_v = np.concatenate([dpos, drot, dq]) * w_v_vec
        sc = np.sqrt(0.5 * (still_scale[t] + still_scale[t + 1]))
        W_v = np.diag(w_v_vec)
        add_pair(t, t + 1, r_v, -W_v, W_v, sc)

    for t in range(T - 2):
        ddpos = rp[t + 2] - 2.0 * rp[t + 1] + rp[t]
        dr1 = Rotation.from_matrix(R_root[t + 1] @ R_root[t].T).as_rotvec()
        dr2 = Rotation.from_matrix(R_root[t + 2] @ R_root[t + 1].T).as_rotvec()
        ddrot = dr2 - dr1
        ddq = q_[t + 2] - 2.0 * q_[t + 1] + q_[t]
        r_a = np.concatenate([ddpos, ddrot, ddq]) * w_a_vec
        sc = np.sqrt(still_scale[t + 1])
        W_a = np.diag(w_a_vec)
        add_triple(t, r_a, W_a, -2.0 * W_a, W_a, sc)

    # 7) Anatomie + ochrana krku/klíčních kostí + ROM + torze trupu + mocap prior (čistě v prostoru q)
    if cfg.w_anat > 0:
        r_an, J_an_q = _anatomy_residuals_and_jac(anat, q_)
        r_nc, J_nc_q = _neck_clavicle_residuals_and_jac(km, q_)
        if r_nc.shape[1] > 0:
            r_an = np.concatenate([r_an, r_nc], axis=1)
            J_an_q = np.concatenate([J_an_q, J_nc_q], axis=1)
        for t in range(T):
            J_full = np.zeros((r_an.shape[1], D), float)
            J_full[:, 6:] = J_an_q[t]
            add_local(t, r_an[t], J_full, cfg.w_anat)

    if cfg.w_rom > 0:
        for t in range(T):
            lo_v = np.maximum(km.lo - q_[t], 0.0)
            hi_v = np.maximum(q_[t] - km.hi, 0.0)
            act_lo = lo_v > 0
            act_hi = hi_v > 0
            if act_lo.any():
                idx_l = np.where(act_lo)[0]
                J_l = np.zeros((len(idx_l), D), float)
                J_l[np.arange(len(idx_l)), 6 + idx_l] = -1.0
                add_local(t, lo_v[idx_l], J_l, cfg.w_rom)
            if act_hi.any():
                idx_h = np.where(act_hi)[0]
                J_h = np.zeros((len(idx_h), D), float)
                J_h[np.arange(len(idx_h)), 6 + idx_h] = 1.0
                add_local(t, hi_v[idx_h], J_h, cfg.w_rom)

    if cfg.w_torso_tw > 0 and tw_dofs:
        free = np.radians(20.0)
        for t in range(T):
            tot = float(q_[t, tw_dofs].sum())
            if abs(tot) > free:
                ex = (abs(tot) - free) * np.sign(tot)
                J_tw = np.zeros((1, D), float)
                for di in tw_dofs:
                    J_tw[0, 6 + di] = 1.0
                add_local(t, np.array([ex]), J_tw, cfg.w_torso_tw)

    if cfg.w_prior > 0 and mocap_prior is not None:
        r_pr, W_pr = mocap_prior.residual_and_jac(q_)
        J_pr = np.zeros((W_pr.shape[0], D), float)
        J_pr[:, 6:] = W_pr
        w_p = cfg.w_prior / np.sqrt(W_pr.shape[0])
        H_pr = (J_pr * w_p).T @ (J_pr * w_p)
        for t in range(T):
            rw = r_pr[t] * w_p
            cost += 0.5 * float(rw @ rw)
            H_diag[t] += H_pr
            grad[t] += (J_pr * w_p).T @ rw

    # 8) Kolize kapslí s analytickým Jacobiánem
    if cfg.w_col > 0 and col_pairs_caps:
        R_c = fk["R"][:, km.cap_seg]
        O_c = fk["O"][:, km.cap_seg]
        Aw = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_a * height)
        Bw = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_b * height)
        R_rad = km.cap_r * height * col.k
        pi_arr = np.array([x[0] for x in col_pairs_caps], int)
        c1_arr = np.array([x[1] for x in col_pairs_caps], int)
        c2_arr = np.array([x[2] for x in col_pairs_caps], int)
        R_sum = R_rad[c1_arr] + R_rad[c2_arr]
        thr_arr = col.base[pi_arr] + col.tol_pairs[pi_arr]

        for t in range(T):
            c1p, c2p, _s, _tt, dist, diff = _seg_closest_points(
                Aw[t, c1_arr], Bw[t, c1_arr], Aw[t, c2_arr], Bw[t, c2_arr]
            )
            pen = R_sum - dist - thr_arr
            act = pen > 0.0
            if not act.any():
                continue
            idx_a = np.where(act)[0]
            n_dir = diff[idx_a] / np.maximum(dist[idx_a, None], 1e-6)
            s1 = km.cap_seg[c1_arr[idx_a]]
            s2 = km.cap_seg[c2_arr[idx_a]]
            fk_t = {k: v[t:t + 1] for k, v in fk.items()}
            J1 = km.point_jacobian(fk_t, c1p[idx_a][None], s1)[0]
            J2 = km.point_jacobian(fk_t, c2p[idx_a][None], s2)[0]
            J_pen = -np.einsum("ai,aid->ad", n_dir, J1 - J2)
            add_local(t, pen[idx_a], J_pen, cfg.w_col)

    return H_diag, H_off1, H_off2, grad, cost
