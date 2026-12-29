"""Tests for Kimodo-inspired kinematic motion constraints, IK projection, and evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.metrics import evaluate_motion_clip
from avatar_one.sdk.nn.motion_constraints import (
    EndEffectorTarget,
    FootPinSpan,
    KinematicConstraintSet,
    Waypoint2D,
    evaluate_constraint_following,
    project_kinematic_constraints,
)
from avatar_one.sdk.nn.motion_gen import MotionControlNet, generate_controlled_clip


def _fk_kp(clip: MotionClip, kin: Kin) -> np.ndarray:
    with torch.no_grad():
        rr = rotvec_to_R(torch.as_tensor(np.asarray(clip.root_rot, np.float32)))
        rp = torch.as_tensor(np.asarray(clip.root_pos, np.float32))
        q = torch.as_tensor(np.asarray(clip.q, np.float32))
        ht = torch.full((clip.T,), float(clip.height), dtype=torch.float32)
        rw, pw, sf = kin.fk(rr, rp, q, ht)
        return kin.keypoints(rw, pw, sf, ht).cpu().numpy().astype(np.float64)


def _make_smooth_walk_clip(kin: Kin, T: int = 60, fps: float = 30.0, height: float = 1.70, hover_y: float = 0.0) -> MotionClip:
    """Smooth synthetic walking clip along +Z with controllable floor hover and skating."""
    t = np.arange(T, dtype=np.float64) / fps
    ph = 2.0 * np.pi * 0.9 * t
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    q = np.zeros((T, kin.ndof), dtype=np.float64)
    q[:, dix["hip_flexion_l"]] = 0.25 * np.sin(ph)
    q[:, dix["hip_flexion_r"]] = -0.25 * np.sin(ph)
    q[:, dix["knee_flexion_l"]] = 0.45 * np.clip(np.cos(ph), 0.0, 1.0) ** 1.5
    q[:, dix["knee_flexion_r"]] = 0.45 * np.clip(-np.cos(ph), 0.0, 1.0) ** 1.5
    q[:, dix["ankle_dorsiflexion_l"]] = -0.15 * np.sin(ph)
    q[:, dix["ankle_dorsiflexion_r"]] = 0.15 * np.sin(ph)

    rp = np.stack([np.zeros(T), np.full(T, 0.01 + hover_y), 0.85 * t], axis=-1)
    rr = np.zeros((T, 3), dtype=np.float64)
    cf = np.stack([(np.cos(ph) <= 0.1), (np.cos(ph) >= -0.1)], axis=-1).astype(np.uint8)
    clip = MotionClip(frames=np.arange(T, dtype=int), fps=fps, q=q, root_pos=rp, root_rot=rr, height=height, contact_feet=cf)
    kp = _fk_kp(clip, kin)
    clip.root_pos[:, 1] -= float(np.min(kp[:, :, 1])) - hover_y
    return clip


def test_stage_a_waypoints_yaw_c1_continuity_and_wraparound() -> None:
    kin = Kin(device="cpu")
    clip = _make_smooth_walk_clip(kin, T=60)
    orig_rp = clip.root_pos.copy()

    # Include out-of-order frames and yaw crossing +-pi boundary
    wps = (
        Waypoint2D(frame=59, x=-0.35, z=1.90, yaw_rad=-2.80),
        Waypoint2D(frame=0, x=0.05, z=0.00, yaw_rad=0.10),
        Waypoint2D(frame=30, x=0.65, z=1.05, yaw_rad=1.80),
    )
    cs = KinematicConstraintSet(waypoints=wps, auto_pin_contacts=False)
    out = project_kinematic_constraints(clip, cs, kin=kin, ik_steps=0)

    # Input must not be mutated
    assert np.allclose(clip.root_pos, orig_rp)
    assert out.height == clip.height

    metrics = evaluate_constraint_following(out, cs, kin=kin)
    assert metrics["waypoint_err_cm"] < 0.05
    assert metrics["yaw_err_deg"] < 0.05
    assert metrics["joint_limit_violation_rad"] == 0.0

    # C1 smoothness: no velocity spike across interior waypoint (frame 30)
    v_xz = np.linalg.norm(np.diff(out.root_pos[:, [0, 2]], axis=0), axis=-1) * clip.fps
    a_xz = np.abs(np.diff(v_xz)) * clip.fps
    assert float(np.max(a_xz)) < 6.0


def test_stage_b_explicit_foot_pin_and_auto_contacts_crush_skate() -> None:
    kin = Kin(device="cpu")
    clip = _make_smooth_walk_clip(kin, T=60, hover_y=0.04)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    kp_before = _fk_kp(clip, kin)

    # Explicit target for right foot during its actual stance [26..40] + floor_y=0.0
    r_mid = 0.5 * (kp_before[26:41, kix["heel_r"], [0, 2]].mean(0) + kp_before[26:41, kix["toe_r"], [0, 2]].mean(0))
    target_xz = (float(r_mid[0] - 0.04), float(r_mid[1] + 0.04))
    cs = KinematicConstraintSet(
        foot_pins=(FootPinSpan(foot="right", start_frame=26, end_frame=40, target_xz=target_xz, floor_y=0.0),),
        auto_pin_contacts=True,
    )

    m_before = evaluate_constraint_following(clip, cs, kin=kin)
    out = project_kinematic_constraints(clip, cs, kin=kin, ik_steps=25, lr=0.04)
    m_after = evaluate_constraint_following(out, cs, kin=kin)

    assert m_before["foot_skate_cm_s"] > 12.0
    assert m_after["foot_skate_cm_s"] < m_before["foot_skate_cm_s"] * 0.20
    assert m_after["foot_skate_cm_s"] < 5.0
    assert m_after["joint_limit_violation_rad"] == 0.0

    # Verify explicit pin target_xz and floor contact Y ≈ 0.0
    kp_after = _fk_kp(out, kin)
    r_center = 0.5 * (kp_after[26:41, kix["heel_r"], [0, 2]] + kp_after[26:41, kix["toe_r"], [0, 2]])
    assert float(np.linalg.norm(r_center.mean(0) - np.array(target_xz))) < 0.025
    assert abs(float(kp_after[26:41, kix["heel_r"], 1].mean())) < 0.02
    assert abs(float(kp_after[26:41, kix["toe_r"], 1].mean())) < 0.02

    # Smoothness: ryv stays well-behaved within mocap-compatible band (< 270 m/s^3)
    mq = evaluate_motion_clip(out, template=kin.t)
    assert math.isfinite(mq["ryv_ms3"]) and mq["ryv_ms3"] < 270.0


def test_stage_b_end_effector_targets_and_temporal_window() -> None:
    kin = Kin(device="cpu")
    clip = _make_smooth_walk_clip(kin, T=48)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    kp0 = _fk_kp(clip, kin)

    wr_tgt = tuple((kp0[24, kix["wrist_r"]] + np.array([-0.06, 0.42, 0.24])).tolist())
    ht_tgt = tuple((kp0[34, kix["head_top"]] + np.array([0.05, -0.05, 0.06])).tolist())
    cs = KinematicConstraintSet(
        effectors=(
            EndEffectorTarget(keypoint="wrist_r", frame=24, target_xyz=wr_tgt, radius_frames=6, weight=1.0),
            EndEffectorTarget(keypoint="head_top", frame=34, target_xyz=ht_tgt, radius_frames=5, weight=1.0),
        ),
        auto_pin_contacts=False,
    )

    m_before = evaluate_constraint_following(clip, cs, kin=kin)
    out = project_kinematic_constraints(clip, cs, kin=kin, ik_steps=20, lr=0.04)
    m_after = evaluate_constraint_following(out, cs, kin=kin)

    assert m_before["effector_err_cm"] > 20.0
    assert m_after["effector_err_cm"] < 2.5
    assert m_after["joint_limit_violation_rad"] == 0.0

    # Far outside effector windows (frame 0..6), joint angles stay close to original clip
    assert float(np.max(np.abs(out.q[:6] - clip.q[:6]))) < 0.05


def test_uniform_height_proportions_and_joint_limit_clamping() -> None:
    kin = Kin(device="cpu")
    height = 1.92
    clip = _make_smooth_walk_clip(kin, T=30, height=height)
    # Inject deliberate out-of-ROM angles
    clip.q[:, 0] = 5.0
    clip.q[:, 34] = -1.5

    cs = KinematicConstraintSet(
        waypoints=(Waypoint2D(frame=29, x=0.3, z=1.1, yaw_rad=0.25),),
        auto_pin_contacts=True,
    )
    m_before = evaluate_constraint_following(clip, cs, kin=kin)
    assert m_before["joint_limit_violation_rad"] > 1.0

    out = project_kinematic_constraints(clip, cs, kin=kin, ik_steps=15, lr=0.04)
    m_after = evaluate_constraint_following(out, cs, kin=kin)
    assert m_after["joint_limit_violation_rad"] == 0.0
    assert out.height == height

    # Verify rigid segment lengths match canonical uniform scale exactly (never alter bone proportions!)
    kp_a = _fk_kp(clip, kin)
    kp_b = _fk_kp(out, kin)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    for a, b in (("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r")):
        len_a = np.linalg.norm(kp_a[:, kix[a]] - kp_a[:, kix[b]], axis=-1)
        len_b = np.linalg.norm(kp_b[:, kix[a]] - kp_b[:, kix[b]], axis=-1)
        assert np.allclose(len_a, len_b, atol=1e-4)


def test_generate_controlled_clip_constraints_integration_and_default_compat() -> None:
    torch.manual_seed(7)
    kin = Kin(device="cpu")
    net = MotionControlNet(n_dof=kin.ndof, hidden=64).eval()

    # Default constraints=None must match identically across repeated calls and omit "constraints" meta
    c_def1 = generate_controlled_clip(net, kin=kin, n_frames=40, walk_speed=0.85, polish_steps=5)
    c_def2 = generate_controlled_clip(net, kin=kin, n_frames=40, walk_speed=0.85, polish_steps=5, constraints=None)
    assert "constraints" not in c_def1.meta
    assert np.array_equal(c_def1.q, c_def2.q)
    assert np.array_equal(c_def1.root_pos, c_def2.root_pos)
    assert np.array_equal(c_def1.root_rot, c_def2.root_rot)

    # Now generate with full Kimodo constraint set (waypoints + end-effector + auto foot-pin)
    kp_base = _fk_kp(c_def1, kin)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    hand_tgt = tuple((kp_base[20, kix["hand_tip_r"]] + np.array([-0.04, 0.35, 0.18])).tolist())
    cs = KinematicConstraintSet(
        waypoints=(
            Waypoint2D(frame=0, x=0.0, z=0.0, yaw_rad=0.0),
            Waypoint2D(frame=39, x=0.35, z=1.15, yaw_rad=0.30),
        ),
        effectors=(EndEffectorTarget(keypoint="hand_tip_r", frame=20, target_xyz=hand_tgt, radius_frames=6),),
        auto_pin_contacts=True,
    )
    c_con = generate_controlled_clip(net, kin=kin, n_frames=40, walk_speed=0.85, polish_steps=5, constraints=cs)
    cm = c_con.meta["constraints"]
    expected_keys = {"waypoint_err_cm", "yaw_err_deg", "foot_skate_cm_s", "effector_err_cm", "joint_limit_violation_rad"}
    assert set(cm.keys()) == expected_keys
    assert all(isinstance(v, float) and math.isfinite(v) for v in cm.values())
    assert cm["waypoint_err_cm"] < 0.05
    assert cm["yaw_err_deg"] < 0.05
    assert cm["effector_err_cm"] < 3.5
    assert cm["foot_skate_cm_s"] < 8.0
    assert cm["joint_limit_violation_rad"] == 0.0


def test_validation_and_edge_cases() -> None:
    kin = Kin(device="cpu")
    clip = _make_smooth_walk_clip(kin, T=12)

    # Empty constraints with auto_pin_contacts=False leaves valid clip intact
    out_noop = project_kinematic_constraints(clip, KinematicConstraintSet(auto_pin_contacts=False), kin=kin)
    assert np.allclose(out_noop.q, clip.q, atol=1e-6)
    assert np.allclose(out_noop.root_pos, clip.root_pos, atol=1e-6)

    # Unknown keypoint & invalid foot raise ValueError
    with pytest.raises(ValueError, match="Unknown keypoint"):
        project_kinematic_constraints(
            clip, KinematicConstraintSet(effectors=(EndEffectorTarget("not_a_kp", 3, (0.0, 1.0, 0.0)),)), kin=kin,
        )
    with pytest.raises(ValueError, match="Invalid foot"):
        project_kinematic_constraints(
            clip, KinematicConstraintSet(foot_pins=(FootPinSpan("middle", 1, 5),)), kin=kin,
        )

    # Single-frame clip edge case
    one = MotionClip(
        frames=np.array([0]), fps=30.0,
        q=clip.q[:1].copy(), root_pos=clip.root_pos[:1].copy(), root_rot=clip.root_rot[:1].copy(),
    )
    one_cs = KinematicConstraintSet(waypoints=(Waypoint2D(0, 0.4, -0.2, yaw_rad=0.5),), auto_pin_contacts=False)
    one_out = project_kinematic_constraints(one, one_cs, kin=kin)
    m_one = evaluate_constraint_following(one_out, one_cs, kin=kin)
    assert m_one["waypoint_err_cm"] < 1e-3 and m_one["yaw_err_deg"] < 1e-3
