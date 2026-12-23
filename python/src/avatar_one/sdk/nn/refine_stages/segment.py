"""Dvoufázové B-spline IK doladění výstupu FitNetu nad segmentem (`refine_segment`: Fáze 1 + Fáze 2 foot-lock)."""

from __future__ import annotations

import math

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl, _smooth_R_geodesic
from avatar_one.sdk.nn.anchor_propagate import (
    adaptive_tilt_rate_deg_s, align_upright_rotations, bidirectional_anchor_warmstart, standing_floor_weights,
)
from avatar_one.sdk.nn.foot_turn_anchors import (
    YAW_ACC_LIM_DEG_S2, YAW_LIM_DEG_S, _detect_foot_2d_swing, _detect_foot_anchors, _pelvis_yaw_deg_and_rate,
    boost_swing_foot_weights, compute_depth_scale, resolve_floor_gate, yaw_rate_and_accel_loss,
)
from avatar_one.sdk.nn.refine_stages.detections import _estimate_full_hpx, _lower_body_visibility, solve_root_ls
from avatar_one.sdk.nn.refine_stages.posture_priors import (
    _clamp_dpel, _posture_prior_losses, _torso_twist_loss, _vertical_balance_loss,
)
from avatar_one.sdk.nn.yaw_explore import (
    YawExploreConfig, YawSplit, hpx_from_obs, segment_stats, twist_settings, yaw_sweep_apply,
)
from avatar_one.sdk.physics.contour_slices import exp_frame_aggregate
from avatar_one.sdk.physics.losses import capsule_self_collision_torch, weighted_wrist_instability_loss_torch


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
                   yaw_cfg: YawExploreConfig | None = None,
                   cam: dict | None = None,
                   yaw_lim_deg_s: float = YAW_LIM_DEG_S,
                   yaw_acc_lim_deg_s2: float = YAW_ACC_LIM_DEG_S2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dvoufázové IK doladění výstupu fit-net nad segmentem → `(q_ref, R_ref, pel_ref)` v OpenCV kameře.
    `yaw_cfg` (výchozí z env `AVATAR_YAW_*`) řídí průzkum yaw kolem páteře; `stats` (out) dostane 2D chyby a yaw metriky."""
    T = len(q_nn)
    if T < 2:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), np.asarray(pel_nn, np.float32)

    ix = {n: i for i, n in enumerate(kin.kp_names)}
    dof_ix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    dev = kin.offset.device
    vis_lower_np = _lower_body_visibility(w_obs, ix, uv_obs=uv_obs, img_w=img_w, img_h=img_h)
    fn_np, floor_enabled = resolve_floor_gate(cam, floor_n, vis_lower_np, f_t, cy_t, img_h=img_h)
    fn_t = torch.as_tensor(fn_np, dtype=torch.float32, device=dev)
    ycfg = yaw_cfg if yaw_cfg is not None else YawExploreConfig.from_env()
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

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3, device=dev), qt0, Hh, bt)
        kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).cpu().numpy()

    hpx_est_np = _estimate_full_hpx(uv_obs, w_obs, ix, img_h=img_h, img_w=img_w) if any_cropped else None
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
    hpx_arr = hpx_from_obs(uv_obs, w_obs, hpx_est_np)
    depth_scale = compute_depth_scale(pel_ls, z_ref=4.5)
    if floor_enabled:
        floor_w, floor_w_t_np = standing_floor_weights(X0, q_init_np, ix, dof_ix, fn_np, kind=kind, fps=fps)
        if any_cropped:
            floor_w_t_np = (floor_w_t_np * vis_lower_np).astype(np.float32)
            floor_w = float(floor_w * float(np.mean(vis_lower_np)))
    else:
        floor_w, floor_w_t_np = 0.0, np.zeros(T, dtype=np.float32)
    swings_2d, _, _ = _detect_foot_2d_swing(uv_obs, w_obs, ix, hpx_arr=hpx_arr)
    yaw_deg_np, yaw_dps_s_np = _pelvis_yaw_deg_and_rate(X0, ix, fps, floor_n=fn_np)
    turning_25_np = np.array(
        [float(np.max(yaw_deg_np[max(0, t_ - 5):min(T, t_ + 6)]) - np.min(yaw_deg_np[max(0, t_ - 5):min(T, t_ + 6)])) > 25.0 for t_ in range(T)],
        dtype=bool,
    ) if T > 2 else np.zeros(T, dtype=bool)
    f_tgt_np, w_xz_np, w_y_np, w_vel_np, standing_np = _detect_foot_anchors(
        X0, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=False,
        lower_vis=vis_lower_np, uv_obs=uv_obs, w_obs=w_obs, hpx_arr=hpx_arr,
    )
    if any_cropped:
        w_xz_np, w_y_np, w_vel_np = w_xz_np * vis_lower_np[:, None], w_y_np * vis_lower_np[:, None], w_vel_np * vis_lower_np[:, None]
    if stats is not None:
        stats["floor_enabled"] = bool(floor_enabled)
        stats["depth_scale"] = round(float(depth_scale), 4)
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
    w_t_eff = boost_swing_foot_weights(w_t_eff, w_t, ix, swings_2d, w_xz=w_xz, turning_mask=turning_25_np)
    raw_still = np.clip((40.0 - yaw_dps_s_np) / 20.0, 0.0, 1.0)
    w_yaw_still = 1.0 - vis_lower_np * (1.0 - raw_still)
    w_rot_sm = torch.as_tensor(0.35 + 0.65 * w_yaw_still[1:-1], dtype=torch.float32, device=dev) if T > 2 else None
    w_q_anc_t = torch.full((T, qt0.shape[1]), 0.05, dtype=torch.float32, device=dev)
    if len(swings_2d) == 2:
        for si_, side_s in ((0, "_l"), (1, "_r")):
            sw_m = swings_2d[si_] | (turning_25_np & (np.maximum(w_xz_np[:, si_], w_xz_np[:, si_ + 2]) <= 1e-4))
            if sw_m.any():
                s_cols = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_")) and d_.name.endswith(side_s)]
                if s_cols:
                    w_q_anc_t[np.ix_(sw_m, s_cols)] = 0.008

    ih_l, ih_r = ix["hip_l"], ix["hip_r"]
    is_l, is_r = ix["shoulder_l"], ix["shoulder_r"]
    wo = (uv_t[:, ih_l, 0] - uv_t[:, ih_r, 0]) + (uv_t[:, is_l, 0] - uv_t[:, is_r, 0])
    cs = torch.minimum(torch.minimum(w_t[:, ih_l], w_t[:, ih_r]), torch.minimum(w_t[:, is_l], w_t[:, is_r]))
    side_mask = (cs > 0.4) & (wo.abs() > 0.08 * hpx_t[:, 0])
    side_sign = torch.sign(wo)
    yaw_lim_rad_s = math.radians(float(yaw_lim_deg_s))
    yaw_acc_lim_rad_s2 = math.radians(float(yaw_acc_lim_deg_s2))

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
        Rw, Pw, sf = kin.fk(R, kin.pelvis_to_root(R, pel, Hh), q, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)

        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([fa * kp3[..., 0] / z_c + ca, fa * kp3[..., 1] / z_c + da], -1)
        d2 = (uv - uv_t).norm(dim=-1) / hpx_t
        h2 = torch.where(d2 < 0.015, 0.5 * d2 * d2 / 0.015, d2 - 0.0075)
        L_2d_frame = (w_t_eff * h2).sum(dim=-1) / w_t_eff.sum(dim=-1).clamp(min=1.0)
        L_2d = exp_frame_aggregate(L_2d_frame)
        L_anc = (
            (w_q_anc_t * (q - qt0).pow(2)).mean()
            + (0.35 * anc_s) * ysp.anchor(d_rot)
            + (0.60 * depth_scale * anc_s) * (pel - pel_ls_t).pow(2).mean()
        )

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

        L_rot = depth_scale * yaw_rate_and_accel_loss(
            R, kp3, ih_r, ih_l, is_r, is_l, fn_t, fps, yaw_lim_rad_s, yaw_acc_lim_rad_s2, w_rot_sm=w_rot_sm,
        )

        L_sm = torch.tensor(0.0, device=dev)
        if T > 2:
            qa = q[2:] - 2.0 * q[1:-1] + q[:-2]
            pa = pel[2:] - 2.0 * pel[1:-1] + pel[:-2]
            L_sm = 1.2 * qa.pow(2).mean() + (18.0 * depth_scale) * pa.pow(2).mean()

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
    if floor_enabled and only_leg_idx and steps >= 20 and (not any_cropped or float(vis_lower_np.mean()) >= 0.25):
        with torch.no_grad():
            R_fix = (Rt0 @ rotvec_to_R(d_rot)).detach()
            q_fix = q.clamp(kin.rom_lo, kin.rom_hi).detach()
            pel_fix = pel.detach()
            Rw1, Pw1, sf1 = kin.fk(R_fix, kin.pelvis_to_root(R_fix, pel_fix, Hh), q_fix, Hh, bt)
            X1 = kin.keypoints(Rw1, Pw1, sf1, Hh).cpu().numpy()
        f_tgt2_np, w_xz2_np, w_y2_np, w_vel2_np, stand2_np = _detect_foot_anchors(
            X1, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=True,
            lower_vis=vis_lower_np, uv_obs=uv_obs, w_obs=w_obs, hpx_arr=hpx_arr,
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
            w_t2_eff = boost_swing_foot_weights(w_t_eff, w_t, ix, swings_2d, w_xz=w_xz2, turning_mask=turning_25_np)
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
                Rw2, Pw2, sf2 = kin.fk(R_fix, kin.pelvis_to_root(R_fix, pel_cur, Hh), q_cur, Hh, bt)
                kp3_2 = kin.keypoints(Rw2, Pw2, sf2, Hh)
                Fc = kp3_2[:, f_idx]
                z2 = kp3_2[..., 2].clamp(min=0.1)
                uv2 = torch.stack([fa * kp3_2[..., 0] / z2 + ca, fa * kp3_2[..., 1] / z2 + da], -1)
                d2_2 = (uv2 - uv_t).norm(dim=-1) / hpx_t
                h2_2 = torch.where(d2_2 < 0.02, 0.5 * d2_2 * d2_2 / 0.02, d2_2 - 0.01)
                L_2d_2 = (w_t2_eff * h2_2).sum() / w_t2_eff.sum().clamp(min=1.0)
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


__all__ = ["refine_segment"]
