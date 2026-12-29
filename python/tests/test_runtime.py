"""Testy vertikálního průřezu `avatar_one.sdk.runtime` + CLI `runtime-demo` (tělo + hlava/mimika + mozek)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from avatar_one.sdk.core import MotionClip, load_template
from avatar_one.sdk.events import AvatarIntent
from avatar_one.sdk.runtime import AvatarRuntime, apply_foot_locking

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def test_runtime_steps_body_head_and_visemes():
    T = 20
    q = np.zeros((T, 40))
    rp = np.stack([np.zeros(T), np.zeros(T), np.linspace(0, 0.5, T)], axis=1)
    rr = np.zeros((T, 3))
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    rt = AvatarRuntime(TPL, clip=clip)

    intent = AvatarIntent(
        turn_id=7, phase="speaking", spoken_text="Ahoj",
        polarity="yes", gesture_hint="nod", gaze_hint="up_think",
        visemes=[{"t": 0.0, "viseme": "AA", "weight": 0.9}, {"t": 0.35, "viseme": "REST", "weight": 0.0}],
        mood={"qud_question": 0.8, "phrase_end_t_s": 0.35, "blink_trigger": 1.0},
    )
    rt.apply_intent(intent)

    ev_names = []
    max_jaw, max_blink, max_nod = 0.0, 0.0, 0.0
    ix_nod = TPL.dof_index("atlanto_nod")
    for _ in range(25):
        rf = rt.step(1.0 / 30.0)
        max_jaw = max(max_jaw, rf.face.jaw_open)
        max_blink = max(max_blink, rf.face.blink)
        max_nod = max(max_nod, abs(float(rf.pose.q[ix_nod])))
        for e in rf.events:
            ev_names.append(e.playback_event)

    assert "speaking_started" in ev_names
    assert "speaking_done" in ev_names
    assert max_jaw > 0.5
    assert max_blink > 0.7
    assert max_nod > 0.08


def test_workflow_runtime_demo_cli_streams_ndjson():
    env = dict(os.environ, PYTHONPATH=str(REPO / "python" / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "runtime-demo", "--frames", "35", "--fps", "30"],
        env=env, capture_output=True, text=True, check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    schemas = {ln.get("schema") or ln.get("format") for ln in lines}
    assert "ithaca-job-events/1" in schemas
    assert "ithaca-avatar-intent/1" in schemas
    assert "ithaca-avatar-perception/1" in schemas


def test_ik_foot_locking_and_state_machine():
    T = 12
    q = np.zeros((T, len(TPL.dofs)), dtype=float)
    q[:, TPL.dof_index("knee_flexion_l")] = 0.25
    q[:, TPL.dof_index("hip_flexion_l")] = np.linspace(0.0, 0.22, T)  # umělý prokluz levé nohy
    rp = np.zeros((T, 3), dtype=float)
    rr = np.zeros((T, 3), dtype=float)
    cf = np.zeros((T, 2), dtype=bool)
    cf[:, 0] = True  # levá noha je ukotvena na zemi
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, contact_feet=cf)

    locked, stats = apply_foot_locking(TPL, clip, strength=0.95, iters=3)
    assert stats["slip_before_mm"] > 30.0
    assert stats["slip_after_mm"] < stats["slip_before_mm"] * 0.35

    # Ověření plynulého stavového automatu walk -> idle -> walk
    rt = AvatarRuntime(TPL, clip=locked, foot_lock=True)
    f_walk = rt.step(0.05)
    assert f_walk.perception.active_action == "walk"
    rt.set_state("idle", blend_s=0.2)
    f_mid = rt.step(0.1)
    f_idle = rt.step(0.15)
    assert abs(float(f_idle.pose.q[TPL.dof_index("knee_flexion_l")])) < 0.05


def test_yaw_only_view_matrix_keeps_vertical_axis():
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.runtime.preview import _yaw_only_view_matrix

    # Default camera diag(-1, -1, 1) -> diag(-1, 1, -1)
    M0 = _yaw_only_view_matrix(np.diag([-1.0, -1.0, 1.0]))
    assert np.allclose(M0, np.diag([-1.0, 1.0, -1.0]), atol=1e-6)

    # Pitched (-7.5 deg, +11.4 deg) and rolled cameras must never tilt world +Y
    R_base = np.diag([-1.0, -1.0, 1.0])
    for pitch_deg, roll_deg, yaw_deg in [(-7.5, 0.0, 0.0), (11.4, 3.2, 25.0), (-15.0, -4.0, -60.0)]:
        R_tilt = Rotation.from_euler("xyz", [pitch_deg, yaw_deg, roll_deg], degrees=True).as_matrix()
        M = _yaw_only_view_matrix(R_tilt @ R_base)
        assert np.allclose(M @ np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-6)
        assert np.allclose(M @ M.T, np.eye(3), atol=1e-6)
        assert abs(float(np.linalg.det(M)) - 1.0) < 1e-6


def test_extract_video_segment_and_scan_clips_downstream(tmp_path: pathlib.Path):
    import cv2
    from avatar_one.sdk.perception.video import extract_video_segment
    from avatar_one.sdk.runtime.preview import scan_available_clips
    from avatar_one.sdk.workflow.cli_helpers import _load_clip_from_arrays_npz

    vid = tmp_path / "sample_extract.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 240))
    for _ in range(6):
        vw.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    vw.release()

    def _dummy_det(_bgr: np.ndarray):
        xy = np.zeros((25, 2), dtype=np.float32)
        sc = np.zeros((25,), dtype=np.float32)
        xy[7] = [140.0, 80.0]; sc[7] = 0.9
        xy[8] = [180.0, 80.0]; sc[8] = 0.9
        xy[13] = [145.0, 150.0]; sc[13] = 0.9
        xy[14] = [175.0, 150.0]; sc[14] = 0.9
        return xy, sc

    meta_root = tmp_path / "meta"
    info = extract_video_segment(vid, meta_root, max_frames=6, detector=_dummy_det)
    arr_p = pathlib.Path(info["arrays_path"])
    assert arr_p.is_file()

    with np.load(arr_p, allow_pickle=False) as d:
        for key in ("fps", "q", "root_pos", "root_rot", "R_cw", "t_cw", "ground_R", "ground_d"):
            assert key in d.files, f"Missing {key}"
        assert d["q"].shape == (6, 40)
        assert d["root_pos"].shape == (6, 3)
        assert d["R_cw"].shape == (6, 3, 3)

    clip = _load_clip_from_arrays_npz(arr_p)
    assert clip.T == 6
    assert clip.q.shape == (6, 40)

    idx = scan_available_clips([meta_root])
    assert idx["count"] == 1
    assert idx["clips"][0]["frames"] == 6

    # Also verify scan_available_clips falls back to d["frame"] when q/q_fit/q_track are absent
    bare_p = tmp_path / "bare" / "segments" / "0-4.arrays.npz"
    bare_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bare_p, frame=np.arange(5, dtype=np.int32))
    idx_bare = scan_available_clips([tmp_path / "bare"])
    assert idx_bare["count"] == 1
    assert idx_bare["clips"][0]["frames"] == 5


def test_resolve_body_shape_video_isolation(tmp_path: pathlib.Path):
    from avatar_one.sdk.runtime.preview import resolve_body_shape

    body_dir = tmp_path / "body"
    shapes_dir = body_dir / "shapes"
    shapes_dir.mkdir(parents=True)
    (body_dir / "body_shape.json").write_text(
        json.dumps({"video": "subject_a", "bone_vec": [0.1] * 8, "girth_vec": [0.2] * 10}),
        encoding="utf-8",
    )
    (shapes_dir / "subject_b.json").write_text(
        json.dumps({"video": "subject_b", "bone_vec": [0.3] * 8, "girth_vec": [0.4] * 10}),
        encoding="utf-8",
    )

    b_a, g_a, _ = resolve_body_shape(base_dir=tmp_path, video_stem="subject_a", strict_video=True)
    assert b_a is not None and np.allclose(b_a, 0.1)
    b_b, g_b, _ = resolve_body_shape(base_dir=tmp_path, video_stem="subject_b", strict_video=True)
    assert b_b is not None and np.allclose(b_b, 0.3)
    b_c, g_c, _ = resolve_body_shape(base_dir=tmp_path, video_stem="subject_c", strict_video=True)
    assert b_c is None and g_c is None


def test_run_behavior_json_out_writes_json_not_npz(tmp_path: pathlib.Path):
    env = dict(os.environ, PYTHONPATH=str(REPO / "python" / "src"))
    out_json = tmp_path / "preview_frames.json"
    proc = subprocess.run(
        [
            sys.executable, "-m", "avatar_one.sdk.workflow", "run-behavior",
            "--program", str(REPO / "examples" / "behaviors" / "studio_welcome.json"),
            "--fps", "12", "--out", str(out_json),
        ],
        env=env, capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0
    assert out_json.is_file()
    assert not pathlib.Path(str(out_json) + ".npz").exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["format"] == "ithaca-preview/1"
    assert data["n_frames"] > 0
