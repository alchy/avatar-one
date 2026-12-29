"""Samostatné testy jádra `avatar-one` SDK (bez závislosti na externích repozitářích)."""

from __future__ import annotations

import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk import VERSION
from avatar_one.sdk.core import (
    Camera, HeadBank, HeadPoseTrack, MotionClip, Pose,
    center_of_mass, keypoint_positions, load_a4_warm_start, load_template,
)
from avatar_one.sdk.events import AvatarIntent, AvatarPerception
from avatar_one.sdk.fit import spacetime as st
from avatar_one.sdk.workflow import Pipeline, Review, Stage, emit_event, evaluate_metrics, rate_metric

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def test_version_and_template():
    import tomllib

    assert VERSION == "1.1.0"
    pyproj = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == VERSION
    assert len(TPL.dofs) == 40
    assert len(TPL.keypoints) == 25


def test_fk_and_analytic_jacobian():
    km = st.KinematicModel(TPL)
    rng = np.random.default_rng(7)
    lo, hi = TPL.rom
    rp = np.array([[0.1, -0.05, 3.2]])
    rr = np.array([[0.15, 2.8, -0.1]])
    q = rng.uniform(lo * 0.4, hi * 0.4, (1, len(TPL.dofs)))

    fk = km.fk_batch(rp, rr, q, 1.70)
    pose = Pose(rp[0], rr[0], q[0], 1.70)
    assert np.allclose(fk["K"][0], keypoint_positions(TPL, pose), atol=1e-12)
    assert np.allclose(fk["com"][0], center_of_mass(TPL, pose), atol=1e-12)

    JK = km.point_jacobian(fk, fk["K"], km.kp_seg)[0]
    eps = 1e-6
    for d in (0, 3, 6, 15, 28):
        rp_p, rr_p, q_p = rp.copy(), rr.copy(), q.copy()
        rp_m, rr_m, q_m = rp.copy(), rr.copy(), q.copy()
        if d < 3:
            rp_p[0, d] += eps
            rp_m[0, d] -= eps
        elif d < 6:
            dw = np.zeros((1, 3))
            dw[0, d - 3] = eps
            rr_p = st._so3_left_update(rr, dw)
            rr_m = st._so3_left_update(rr, -dw)
        else:
            q_p[0, d - 6] += eps
            q_m[0, d - 6] -= eps
        num = (km.fk_batch(rp_p, rr_p, q_p, 1.70)["K"][0] - km.fk_batch(rp_m, rr_m, q_m, 1.70)["K"][0]) / (2 * eps)
        assert np.allclose(JK[:, :, d], num, atol=1e-5)


def test_motion_clip_and_warm_start(tmp_path):
    T = 10
    Rg = Rotation.from_euler("xyz", [0.1, -0.15, 0.04]).as_matrix()
    sh = np.array([0.3, 0.0, -1.0])
    gd = 0.8
    rp_g = np.stack([np.linspace(0, 0.4, T), np.zeros(T), np.linspace(0, 0.8, T)], axis=1)
    rr_g = np.tile(np.array([0.0, 1.0, 0.0]), (T, 1))
    q = np.zeros((T, 40))

    mc = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp_g, root_rot=rr_g,
                    ground_R=Rg, ground_shift=sh, ground_d=gd)
    rp_c, rr_c = mc.to_camera_frame()
    mc2 = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=np.zeros_like(rp_g), root_rot=np.zeros_like(rr_g),
                     ground_R=Rg, ground_shift=sh, ground_d=gd)
    mc2.set_from_camera_frame(rp_c, rr_c, q)
    assert np.allclose(mc2.root_pos, rp_g, atol=1e-10)

    c_pts, c_feet = mc.compute_contacts(TPL)
    assert c_pts.shape == (T, 4) and c_feet.shape == (T, 2)

    nn_p = tmp_path / "seg.nn.npz"
    np.savez_compressed(nn_p, frame=np.arange(T), q_ref=np.full((T, 40), 0.2, np.float32),
                        root_pos_ref=rp_g.astype(np.float32), root_rot_ref=rr_g.astype(np.float32))
    ws = load_a4_warm_start(nn_p, np.arange(T), Rg, sh, gd)
    assert ws is not None and ws["source"] == "a4_refined"


def test_head_bank_and_events(tmp_path):
    T = 5
    p = tmp_path / "arr.npz"
    np.savez_compressed(
        p, frame=np.arange(T),
        head_pos_cam=np.zeros((T, 3)), head_rot_cam=np.zeros((T, 3)),
        head_pos_world=np.zeros((T, 3)), head_rot_world=np.zeros((T, 3)),
        cam_fx=np.full(T, 1662.8), cam_fy=np.full(T, 1662.8),
        cam_cx=np.full(T, 960.0), cam_cy=np.full(T, 540.0),
    )
    ht = HeadPoseTrack.from_arrays_npz(p)
    assert ht.cam_fx[0] == 1662.8
    hb = HeadBank(subject="011-model-intro")
    assert hb.iod_m > 0.06
    ev = emit_event("fit.motion", "done", 1.0, "ok")
    assert ev["schema"] == "ithaca-job-events/1"
    assert Review("ok").verdict == "ok"


def test_spacetime_converges_standalone():
    km = st.KinematicModel(TPL)
    T = 16
    cam = Camera.from_hfov(640, 480, 55.0)
    rng = np.random.default_rng(42)
    tt = np.linspace(0, 1.0, T)
    rp_gt = np.stack([0.2 * tt, np.zeros(T), 3.2 - 0.3 * tt], axis=1)
    rr_gt = np.tile(np.array([0.0, np.pi, 0.0]), (T, 1))
    q_gt = np.zeros((T, 40))
    q_gt[:, TPL.dof_index("hip_flexion_l")] = 0.3 * np.sin(2 * np.pi * tt)
    q_gt[:, TPL.dof_index("hip_flexion_r")] = -0.3 * np.sin(2 * np.pi * tt)

    fk_gt = km.fk_batch(rp_gt, rr_gt, q_gt, 1.70)
    kp_list = []
    for t in range(T):
        uv, _ = cam.project(fk_gt["K"][t])
        uv_n = uv + rng.normal(0, 2.0, uv.shape)
        kp_list.append({n: (float(uv_n[i, 0]), float(uv_n[i, 1]), 0.9) for i, n in enumerate(km.kp_names)})

    rp_init = rp_gt + rng.normal(0, 0.05, rp_gt.shape)
    rr_init = rr_gt + rng.normal(0, 0.06, rr_gt.shape)
    q_init = np.clip(q_gt + rng.normal(0, 0.15, q_gt.shape), km.lo[None], km.hi[None])

    res = st.solve_spacetime(TPL, rp_init, rr_init, q_init, kp_list, [cam] * T, 1.70, fps=30.0,
                             cfg=st.SpaceTimeConfig(max_iters=12, use_viterbi=False))
    assert res["cost_final"] < res["cost_init"] * 0.25


def test_pipeline_and_brain_events():
    seen = []

    def s1(ctx):
        seen.append("s1")
        ctx["x"] = 42
        return Review("ok", metrics={"kp_pct": 0.8})

    def s2(ctx):
        seen.append(f"s2:{ctx['x']}")
        return Review("ok")

    out = Pipeline([Stage("fit.motion", "Motion", s1), Stage("fit.head", "Head", s2)]).run({})
    assert seen == ["s1", "s2:42"]
    assert out["fit.motion"].verdict == "ok" and out["fit.head"].verdict == "ok"

    intent = AvatarIntent(turn_id=1, phase="speaking", spoken_text="Ahoj", stance="confident",
                          polarity="yes", gesture_hint="nod", gaze_hint="user", mood={"smile": 0.5})
    line = intent.to_ndjson()
    intent2 = AvatarIntent.from_ndjson(line)
    assert intent2.to_dict()["format"] == "ithaca-avatar-intent/1"
    assert intent2.gesture_hint == "nod" and intent2.mood["smile"] == 0.5
    perc = AvatarPerception(playback_event="speaking_started", turn_id=1, speaking=True)
    assert perc.to_dict()["format"] == "ithaca-avatar-perception/1" and perc.speaking is True
    assert rate_metric("kp_pct", 0.85) == "ok"
    assert rate_metric("iou_cap", 0.80) == "ok"
    v_ok, _ = evaluate_metrics({"kp_pct": 0.9, "iou_cap": 0.80, "anat": 0.005, "com_teeth": 0})
    assert v_ok == "ok"
    v_rej, _ = evaluate_metrics({"kp_pct": 5.5, "anat": 0.05, "com_teeth": 5})
    assert v_rej == "reject"
