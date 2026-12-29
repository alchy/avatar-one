"""Tests for expressive hand/arm gesture layering (`hand_gestures.py`) and inverse-dynamics effort (`joint_effort.py`)."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from avatar_one.sdk.core import MotionClip, load_template
from avatar_one.sdk.core.kinematics import keypoints_batch
from avatar_one.sdk.physics.capsules import capsule_self_collision_np
from avatar_one.sdk.physics.joint_effort import REGIONS, compute_clip_joint_effort
from avatar_one.sdk.runtime import AvatarRuntime
from avatar_one.sdk.runtime.behavior import BehaviorCue, BehaviorProgram
from avatar_one.sdk.runtime.hand_gestures import GESTURE_CATALOG, apply_hand_gesture, upper_body_dof_indices

REPO = pathlib.Path(__file__).resolve().parents[2]
RIG_PATH = REPO / "templates" / "species" / "human-rig.json"


@pytest.fixture(scope="module")
def rig():
    return load_template(RIG_PATH)


def _make_clip(rig, T: int = 60, fps: float = 30.0, height: float | None = None, contacts: bool = True) -> MotionClip:
    q = np.zeros((T, len(rig.dofs)), dtype=np.float64)
    rp = np.zeros((T, 3), dtype=np.float64)
    rr = np.zeros((T, 3), dtype=np.float64)
    cf = np.ones((T, 2), dtype=np.uint8) if contacts else None
    cp = np.ones((T, 4), dtype=np.uint8) if contacts else None
    return MotionClip(
        frames=np.arange(T, dtype=int), fps=fps, q=q, root_pos=rp, root_rot=rr,
        height=rig.default_height if height is None else height, contact_pts=cp, contact_feet=cf,
    )


def _lower_body_dof_indices(rig) -> list[int]:
    upper = set(upper_body_dof_indices(rig))
    return [i for i in range(len(rig.dofs)) if i not in upper]


# --------------------------------------------------------------------------- Hand gestures & behavior tests


def test_gesture_catalog_has_all_six_required_gestures():
    expected = {
        "idle_breathing", "conversational_open", "point_emphasis",
        "carry_load_yield", "two_hand_present", "thoughtful_chin",
    }
    assert expected <= set(GESTURE_CATALOG.keys())
    for name in expected:
        spec = GESTURE_CATALOG[name]
        assert spec.name == name
        assert spec.default_duration_s > 0.5
        assert len(spec.phases) >= 3


@pytest.mark.parametrize("gesture", sorted(GESTURE_CATALOG.keys()))
@pytest.mark.parametrize("side", ("both", "l", "r"))
def test_apply_hand_gesture_preserves_invariants_rom_and_collision_clearance(rig, gesture: str, side: str):
    base = _make_clip(rig, T=60, fps=30.0, height=1.74)
    dix = {d.name: i for i, d in enumerate(rig.dofs)}
    # Populate non-zero lower-limb stance DOFs & root motion to ensure bit-exact preservation
    base.q[:, dix["hip_flexion_l"]] = 0.22
    base.q[:, dix["knee_flexion_l"]] = 0.35
    base.q[:, dix["ankle_dorsiflexion_r"]] = -0.10
    base.root_pos[:, 2] = np.linspace(0.0, 0.4, 60)
    q_before = base.q.copy()

    out = apply_hand_gesture(rig, base, gesture, side=side, start_s=0.2, duration_s=1.4, weight=1.0)

    # Input clip is not mutated
    assert np.array_equal(base.q, q_before)
    # Uniform height, root, contacts, and lower-limb stance DOFs are bit-for-bit untouched
    assert out.height == base.height
    assert np.array_equal(out.root_pos, base.root_pos)
    assert np.array_equal(out.root_rot, base.root_rot)
    assert np.array_equal(out.contact_feet, base.contact_feet)
    assert np.array_equal(out.contact_pts, base.contact_pts)
    lower_idx = _lower_body_dof_indices(rig)
    assert len(lower_idx) == 12
    assert np.array_equal(out.q[:, lower_idx], base.q[:, lower_idx])

    # Strict template ROM clamping
    lo, hi = rig.rom
    assert np.all(out.q >= lo[None, :] - 1e-9)
    assert np.all(out.q <= hi[None, :] + 1e-9)

    # Frames outside [0.2, 1.6] s are untouched; interior frames have non-trivial upper-body gesture
    t_s = out.frames / out.fps
    outside = (t_s <= 0.2) | (t_s >= 1.6)
    assert np.allclose(out.q[outside], base.q[outside], atol=1e-12)
    assert float(np.max(np.abs(out.q - base.q))) > np.deg2rad(2.0)

    # Collision check on neutral stance clip (zero capsule penetration across all gestures, esp. thoughtful_chin)
    neutral = _make_clip(rig, T=60, fps=30.0)
    gest_neutral = apply_hand_gesture(rig, neutral, gesture, side=side, start_s=0.1, duration_s=1.8, weight=1.0)
    X = np.concatenate([gest_neutral.root_pos, gest_neutral.root_rot, gest_neutral.q], axis=1)
    kp = keypoints_batch(rig, X, gest_neutral.height)
    _, stats = capsule_self_collision_np(kp, [k.name for k in rig.keypoints], height=gest_neutral.height)
    assert stats["max_pen_mm"] <= 1.0, f"{gesture} ({side}) collided: {stats}"


def test_gesture_kinematic_signatures_and_c2_smoothness(rig):
    dix = {d.name: i for i, d in enumerate(rig.dofs)}
    base = _make_clip(rig, T=90, fps=30.0)

    # 1. carry_load_yield: early grip tighten (+) then wrist ulnar deviation (-) and extension yield (-) + shoulder brace
    c_load = apply_hand_gesture(rig, base, "carry_load_yield", side="both", start_s=0.0, duration_s=3.0)
    wf_r = c_load.q[:, dix["wrist_flexion_r"]]
    wr_r = c_load.q[:, dix["wrist_radial_dev_r"]]
    sc_r = c_load.q[:, dix["sternoclavicular_elevation_r"]]
    assert float(np.max(wf_r[:25])) > 0.03          # pre-lift grip tightening
    assert float(np.min(wf_r[25:70])) < -0.25       # wrist extension yield under load
    assert float(np.min(wr_r[25:70])) < -0.22       # wrist ulnar deviation under load
    assert float(np.min(sc_r[25:70])) < -0.06       # shoulder stabilization brace

    # 2. point_emphasis: pre-extension elbow gather then forward reach extension + wrist settle
    c_pt = apply_hand_gesture(rig, base, "point_emphasis", side="r", start_s=0.3, duration_s=2.0)
    sh_fl = c_pt.q[:, dix["shoulder_flexion_r"]]
    el_fl = c_pt.q[:, dix["elbow_flexion_r"]]
    # Early anticipation bends elbow more than mid-extension plateau while shoulder rises to full point
    assert float(np.max(el_fl[12:26])) > float(np.mean(el_fl[35:55])) + 0.15
    assert float(np.max(sh_fl[35:55])) > np.deg2rad(65.0)
    # C2 boundary continuity: tiny jump at start/end boundary frames
    dq_start = float(np.max(np.abs(c_pt.q[10] - c_pt.q[9])))
    assert dq_start < 0.02

    # 3. two_hand_present: exact bilateral L/R symmetry when side="both"
    c_pres = apply_hand_gesture(rig, base, "two_hand_present", side="both", start_s=0.0, duration_s=2.4)
    for prefix in ("shoulder_flexion", "shoulder_abduction", "elbow_flexion", "wrist_flexion", "wrist_radial_dev"):
        assert np.allclose(c_pres.q[:, dix[f"{prefix}_l"]], c_pres.q[:, dix[f"{prefix}_r"]], atol=1e-9)

    # 4. conversational_open: asymmetric L vs R amplitude + thoracic twist
    c_conv = apply_hand_gesture(rig, base, "conversational_open", side="both", start_s=0.0, duration_s=2.4)
    assert float(np.max(np.abs(c_conv.q[:, dix["thoracic_twist"]]))) > np.deg2rad(8.0)
    assert float(np.max(np.abs(c_conv.q[:, dix["shoulder_flexion_r"]]))) > float(np.max(np.abs(c_conv.q[:, dix["shoulder_flexion_l"]]))) + 0.1

    # 5. ROM clamping even under extreme base pose + weight > 1.0
    near_lim = _make_clip(rig, T=30, fps=30.0)
    near_lim.q[:, dix["elbow_flexion_r"]] = rig.rom[1][dix["elbow_flexion_r"]] - 0.02
    clamped = apply_hand_gesture(rig, near_lim, "thoughtful_chin", side="r", weight=1.5)
    assert np.all(clamped.q <= rig.rom[1][None, :] + 1e-9)
    assert np.all(clamped.q >= rig.rom[0][None, :] - 1e-9)

    with pytest.raises(ValueError):
        apply_hand_gesture(rig, base, "nonexistent_gesture")
    with pytest.raises(ValueError):
        apply_hand_gesture(rig, base, "point_emphasis", side="middle")


def test_behavior_program_hand_gesture_action_roundtrip_execute_and_clip(rig):
    prog = BehaviorProgram(
        name="handcraft_demo",
        cues=[
            BehaviorCue(t_s=0.1, duration_s=1.0, kind="hand_gesture", hand_gesture="point_emphasis", side="r", weight=1.0),
            BehaviorCue(t_s=1.1, duration_s=1.0, kind="hand_gesture", gesture="carry_load_yield", side="both", weight=0.9),
        ],
    )
    d = prog.to_dict()
    prog2 = BehaviorProgram.from_dict(d)
    assert len(prog2.cues) == 2
    assert prog2.cues[0].resolved_hand_gesture() == "point_emphasis"
    assert prog2.cues[1].resolved_hand_gesture() == "carry_load_yield"

    rt = AvatarRuntime(rig)
    frames = prog2.execute(rt, fps=20.0)
    dix = {df.name: i for i, df in enumerate(rig.dofs)}
    lo, hi = rig.rom
    sh_peak = max(float(f.pose.q[dix["shoulder_flexion_r"]]) for f in frames)
    wr_ulnar = min(float(f.pose.q[dix["wrist_radial_dev_r"]]) for f in frames)
    assert sh_peak > np.deg2rad(55.0)
    assert wr_ulnar < -0.15
    assert any(f.perception.active_action == "hand_gesture:point_emphasis" for f in frames)
    assert all(np.all(f.pose.q >= lo - 1e-9) and np.all(f.pose.q <= hi + 1e-9) for f in frames)

    base = _make_clip(rig, T=66, fps=30.0)
    out_clip = prog2.apply_to_clip(rig, base)
    assert np.array_equal(out_clip.q[:, _lower_body_dof_indices(rig)], base.q[:, _lower_body_dof_indices(rig)])
    assert float(np.max(out_clip.q[:, dix["shoulder_flexion_r"]])) > np.deg2rad(55.0)


# --------------------------------------------------------------------------- Inverse-dynamics joint effort tests


def test_joint_effort_schema_mass_scaling_and_edge_cases(rig):
    stand = _make_clip(rig, T=20, fps=30.0)
    res72 = compute_clip_joint_effort(rig, stand, body_mass_kg=72.0)
    res96 = compute_clip_joint_effort(rig, stand, body_mass_kg=96.0)

    assert res72["joint_torque_nm"].shape == (20, len(rig.segments))
    assert res72["joint_torque_nm"].dtype == np.float32
    assert np.all(np.isfinite(res72["joint_torque_nm"]))
    assert set(res72["region_effort"].keys()) == set(REGIONS)
    for r in REGIONS:
        arr = res72["region_effort"][r]
        assert arr.shape == (20,) and arr.dtype == np.float32
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0

    # Summary is strictly JSON-serializable with required keys
    summary = res72["summary"]
    json.dumps(summary)
    assert {"mean_power_w", "peak_torque_nm", "peak_joint", "region_mean_effort"} <= set(summary.keys())
    assert set(summary["region_mean_effort"].keys()) == set(REGIONS)
    assert summary["mean_power_w"] == 0.0
    # Torques scale linearly with body mass
    assert res96["summary"]["peak_torque_nm"] == pytest.approx(res72["summary"]["peak_torque_nm"] * (96.0 / 72.0), rel=1e-3)

    # Short / empty edge cases (T = 0, 1, 2, 3)
    for T_edge in (0, 1, 2, 3):
        out = compute_clip_joint_effort(rig, _make_clip(rig, T=T_edge, fps=30.0))
        assert out["joint_torque_nm"].shape == (T_edge, len(rig.segments))
        assert np.all(np.isfinite(out["joint_torque_nm"]))


def test_joint_effort_biomechanical_regimes(rig):
    dix = {d.name: i for i, d in enumerate(rig.dofs)}

    # Quiet standing baseline
    stand = _make_clip(rig, T=45, fps=30.0)
    e_stand = compute_clip_joint_effort(rig, stand)

    # 1. Dynamic deep squat -> high legs effort, peak at knee/hip, positive mechanical power
    squat = _make_clip(rig, T=45, fps=30.0)
    s = np.sin(np.pi * np.linspace(0.0, 1.0, 45))
    for sd in ("l", "r"):
        squat.q[:, dix[f"hip_flexion_{sd}"]] = np.deg2rad(65.0) * s
        squat.q[:, dix[f"knee_flexion_{sd}"]] = np.deg2rad(105.0) * s
        squat.q[:, dix[f"ankle_dorsiflexion_{sd}"]] = np.deg2rad(18.0) * s
    squat.q[:, dix["lumbar_flexion"]] = np.deg2rad(20.0) * s
    squat.root_pos[:, 1] = -0.32 * s
    e_squat = compute_clip_joint_effort(rig, squat)
    assert e_squat["summary"]["region_mean_effort"]["legs"] > 3.0 * e_stand["summary"]["region_mean_effort"]["legs"]
    assert e_squat["summary"]["peak_torque_nm"] > 70.0
    assert e_squat["summary"]["mean_power_w"] > 50.0

    # 2. Forward trunk bow -> high core (lumbar) torque & effort
    bow = _make_clip(rig, T=25, fps=30.0)
    bow.q[:, dix["lumbar_flexion"]] = np.deg2rad(40.0)
    bow.q[:, dix["thoracic_flexion"]] = np.deg2rad(20.0)
    e_bow = compute_clip_joint_effort(rig, bow)
    assert e_bow["summary"]["peak_joint"] == "lumbar"
    assert e_bow["summary"]["region_mean_effort"]["core"] > 4.0 * e_stand["summary"]["region_mean_effort"]["core"]

    # 3. Expressive arm gesture increases arm effort vs quiet standing
    gest_clip = apply_hand_gesture(rig, stand, "point_emphasis", side="r", start_s=0.1, duration_s=1.2)
    e_gest = compute_clip_joint_effort(rig, gest_clip)
    assert float(e_gest["region_effort"]["arms"].max()) > float(e_stand["region_effort"]["arms"].max()) + 0.05
    assert e_gest["summary"]["mean_power_w"] > 0.5

    # 4. Single-leg stance loads stance hip much more than swing hip
    one_leg = _make_clip(rig, T=25, fps=30.0)
    one_leg.q[:, dix["hip_flexion_r"]] = np.deg2rad(55.0)
    one_leg.q[:, dix["knee_flexion_r"]] = np.deg2rad(75.0)
    one_leg.contact_feet[:, 1] = 0
    e_1leg = compute_clip_joint_effort(rig, one_leg)
    tau_hl = float(e_1leg["joint_torque_nm"][12, rig.segment_index("thigh_l")])
    tau_hr = float(e_1leg["joint_torque_nm"][12, rig.segment_index("thigh_r")])
    assert tau_hl > 1.8 * tau_hr

    # 5. Aerial free-fall flight (both explicit contact_feet=0 and auto-detected contact_feet=None)
    ts = np.arange(31, dtype=np.float64) / 30.0
    aerial = _make_clip(rig, T=31, fps=30.0)
    aerial.root_pos[:, 1] = 0.25 + 2.5 * ts - 0.5 * 9.81 * (ts ** 2)
    aerial.contact_feet = np.zeros((31, 2), dtype=np.uint8)
    e_air = compute_clip_joint_effort(rig, aerial)
    assert e_air["summary"]["peak_torque_nm"] < 1.0
    assert e_air["summary"]["region_mean_effort"]["legs"] < 0.02

    aerial_auto = _make_clip(rig, T=31, fps=30.0, contacts=False)
    aerial_auto.root_pos[:, 1] = 0.25 + 2.5 * ts - 0.5 * 9.81 * (ts ** 2)
    e_air_auto = compute_clip_joint_effort(rig, aerial_auto)
    assert e_air_auto["summary"]["region_mean_effort"]["legs"] < 0.05

    # 6. Noisy clip smoothing keeps torques finite and bounded
    rng = np.random.default_rng(7)
    noisy = _make_clip(rig, T=45, fps=30.0)
    noisy.root_pos += rng.normal(0.0, 0.003, size=noisy.root_pos.shape)
    noisy.q += rng.normal(0.0, 0.008, size=noisy.q.shape)
    e_noisy = compute_clip_joint_effort(rig, noisy)
    assert np.all(np.isfinite(e_noisy["joint_torque_nm"]))
    assert e_noisy["summary"]["peak_torque_nm"] < 120.0
