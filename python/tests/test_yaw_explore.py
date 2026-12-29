"""Testy průzkumu natočení kolem osy páteře (`yaw_explore`) a integrace s `refine_segment`."""

from __future__ import annotations

import math

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn.refine import refine_segment, solve_root_ls
from avatar_one.sdk.nn.yaw_explore import (
    YawExploreConfig,
    YawSplit,
    is_locomotion,
    rot_about_axis_np,
    twist_settings,
    yaw_sweep_apply,
)


def _synth_walk_observations(kin: Kin, T: int = 32, H: float = 1.70):
    dof_ix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    q_gt = np.zeros((T, len(kin.t.dofs)), dtype=np.float32)
    t = np.linspace(0.0, 3.5 * math.pi, T, dtype=np.float32)
    q_gt[:, dof_ix["hip_flexion_l"]] = 0.45 * np.sin(t)
    q_gt[:, dof_ix["hip_flexion_r"]] = -0.45 * np.sin(t)
    q_gt[:, dof_ix["shoulder_flexion_l"]] = -0.35 * np.sin(t)
    q_gt[:, dof_ix["shoulder_flexion_r"]] = 0.35 * np.sin(t)

    fn = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    # Skutečné natočení +25° kolem osy páteře, ale init je o -25° mimo (0°)
    R_gt = rot_about_axis_np(np.array([0.0, 1.0, 0.0]), np.full(T, math.radians(25.0))).astype(np.float32)
    R_bad = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    pel_gt = np.tile(np.array([[0.0, 0.10, 3.20]], dtype=np.float32), (T, 1))
    bone = np.ones(12, dtype=np.float32)

    with torch.no_grad():
        qt = torch.as_tensor(q_gt)
        bt = torch.as_tensor(bone)[None].expand(T, -1)
        Hh = torch.full((T,), H, dtype=torch.float32)
        off0 = kin.offset[0] * H
        Rt_gt = torch.as_tensor(R_gt)
        Rw, Pw, sf = kin.fk(Rt_gt, torch.as_tensor(pel_gt) - (Rt_gt @ off0), qt, Hh, bt)
        X_gt = kin.keypoints(Rw, Pw, sf, Hh).numpy()

    f_t = np.full(T, 900.0, dtype=np.float32)
    cx_t = np.full(T, 540.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)
    uv_obs = np.stack([
        f_t[:, None] * X_gt[..., 0] / X_gt[..., 2] + cx_t[:, None],
        f_t[:, None] * X_gt[..., 1] / X_gt[..., 2] + cy_t[:, None],
    ], axis=-1).astype(np.float32)
    w_obs = np.ones((T, X_gt.shape[1]), dtype=np.float32)
    return q_gt, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, fn


def test_yaw_sweep_recovers_spine_rotation():
    kin = Kin(device="cpu")
    q_gt, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, fn = _synth_walk_observations(kin)
    T = len(q_gt)
    qt0 = torch.as_tensor(q_gt)
    Rt0 = torch.as_tensor(R_bad)
    bt = torch.as_tensor(bone)[None].expand(T, -1)
    Hh = torch.full((T,), 1.70, dtype=torch.float32)
    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3), qt0, Hh, bt)
        kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).numpy()
    pel_ls = solve_root_ls(kp_loc0, uv_obs, w_obs, f_t, cx_t, cy_t, pel_fallback=pel_gt)

    stats: dict = {}
    cfg = YawExploreConfig(sweep=True, sweep_minifit_steps=0)
    Rt_new, _, _ = yaw_sweep_apply(
        Rt0, kp_loc0, pel_ls, uv_obs, w_obs, f_t, cx_t, cy_t, None, fn, 30.0,
        cfg, solve_root_ls, pel_gt, stats, kin=kin, qt0=qt0, bt=bt, Hh=Hh,
    )
    assert stats.get("sweep_applied") is True
    assert stats["sweep_err"] < stats["sweep_err0"] * 0.5
    assert stats["sweep_mean_abs_deg"] > 15.0
    assert Rt_new.shape == (T, 3, 3)


def test_yaw_split_and_locomotion_detection():
    kin = Kin(device="cpu")
    q_gt, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, fn = _synth_walk_observations(kin)
    dof_ix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    assert is_locomotion("", q_gt, dof_ix) is True
    assert is_locomotion("", np.zeros_like(q_gt), dof_ix) is False

    cfg_on = YawExploreConfig(anchor_split=True, yaw_anchor_w=0.25, twist_loco=True)
    cfg_off = YawExploreConfig(sweep=False, anchor_split=False, twist_loco=False)
    dz_on, qw_on = twist_settings(cfg_on, "001-walk", q_gt, dof_ix)
    dz_off, qw_off = twist_settings(cfg_off, "001-walk", q_gt, dof_ix)
    assert dz_on == 15.0 and qw_on == 0.5
    assert dz_off == 10.0 and qw_off == 1.0

    Rt0 = torch.as_tensor(R_bad)
    fn_t = torch.as_tensor(fn, dtype=torch.float32)
    d_yaw = torch.zeros((len(q_gt), 3), dtype=torch.float32)
    d_yaw[:, 1] = 0.3
    ys_on = YawSplit(Rt0, fn_t, 6, cfg_on, 0.025)
    ys_off = YawSplit(Rt0, fn_t, 6, cfg_off, 0.025)
    assert float(ys_on.anchor(d_yaw)) < float(ys_off.anchor(d_yaw)) * 0.4
    assert torch.allclose(ys_off.anchor(d_yaw), d_yaw.pow(2).mean())

    st_on: dict = {}
    st_off: dict = {}
    refine_segment(q_gt, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, steps=20, stats=st_on, yaw_cfg=cfg_on)
    refine_segment(q_gt, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, steps=20, stats=st_off, yaw_cfg=cfg_off)
    assert st_on["final_err_2d"] < st_off["final_err_2d"]
