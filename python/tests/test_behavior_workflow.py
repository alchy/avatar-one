"""Testy programovatelného chování (`ithaca-behavior/1`), extrakce gest a všech 6 CLI akcí editoru."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from avatar_one.sdk.core import MotionClip, load_template
from avatar_one.sdk.runtime import AvatarRuntime
from avatar_one.sdk.runtime.behavior import (
    BEHAVIOR_FORMAT,
    GESTURE_LIB_FORMAT,
    BehaviorProgram,
    extract_gestures_from_clip,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL_PATH = REPO / "templates" / "species" / "human-ragdoll.json"
WELCOME_PATH = REPO / "examples" / "behaviors" / "studio_welcome.json"


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "python" / "src")
    env["ITHACA_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    return subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _parse_ndjson_lines(stdout: str) -> list[dict]:
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            out.append(json.loads(line))
    return out


def test_behavior_program_roundtrip_and_execute():
    tpl = load_template(TPL_PATH)
    prog = BehaviorProgram.load(WELCOME_PATH)
    assert prog.name == "studio_welcome"
    assert len(prog.cues) >= 3
    assert len(prog.rules) >= 2

    d = prog.to_dict()
    assert d["format"] == BEHAVIOR_FORMAT
    prog2 = BehaviorProgram.from_dict(d)
    assert len(prog2.cues) == len(prog.cues)

    rt = AvatarRuntime(tpl)
    frames = prog.execute(rt, fps=20.0)
    assert len(frames) >= 40
    assert max(f.face.jaw_open for f in frames) > 0.25
    assert max(0.5 * (f.face.smile_l + f.face.smile_r) for f in frames) > 0.15


def test_extract_gestures_from_clip():
    tpl = load_template(TPL_PATH)
    T = 24
    t = np.linspace(0.0, 1.0, T)
    q = np.zeros((T, len(tpl.dofs)), dtype=float)
    q[:, tpl.dof_index("shoulder_flexion_r")] = 0.9 * np.sin(np.pi * t)
    q[:, tpl.dof_index("elbow_flexion_r")] = 0.6 * np.sin(np.pi * t)
    q[:, tpl.dof_index("cervical_flexion")] = 0.35 * np.sin(2.0 * np.pi * t)
    rp = np.zeros((T, 3), dtype=float)
    rp[:, 1] = 0.92
    rp[:, 2] = 0.5 * t  # lokomoce > 0.35 m
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=np.zeros((T, 3)))

    lib = extract_gestures_from_clip(tpl, clip)
    assert lib["format"] == GESTURE_LIB_FORMAT
    kinds = {g["kind"] for g in lib["gestures"]}
    assert "arm_gesture_r" in kinds
    assert "locomotion" in kinds


def test_cli_list_actions():
    p = _run_cli(["list-actions"])
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout.strip())
    assert data["format"] == "ithaca-actions/1"
    ids = {a["id"] for a in data["actions"]}
    assert {"fit-motion", "fit-body", "train-nn", "fit-head", "run-behavior", "runtime-demo"} <= ids


def test_cli_fit_motion_and_body_demo(tmp_path: pathlib.Path):
    out_npz = tmp_path / "fit.npz"
    p1 = _run_cli(["fit-motion", "--max-iters", "5", "--out", str(out_npz)])
    assert p1.returncode == 0, p1.stderr
    assert out_npz.is_file()
    evs1 = _parse_ndjson_lines(p1.stdout)
    assert any(e.get("stage") == "fit.done" and e.get("status") == "ok" for e in evs1)

    body_dir = tmp_path / "body"
    p2 = _run_cli(["fit-body", "--arrays", str(out_npz), "--out-dir", str(body_dir)])
    assert p2.returncode == 0, p2.stderr
    assert (body_dir / "proportions.json").is_file()
    assert (body_dir / "gestures.json").is_file()
    evs2 = _parse_ndjson_lines(p2.stdout)
    assert any(e.get("stage") == "body.done" and e.get("status") == "ok" for e in evs2)


def test_cli_train_nn_and_fit_head_and_behavior(tmp_path: pathlib.Path):
    ckpt = tmp_path / "fitnet.pt"
    p_nn = _run_cli(["train-nn", "--steps", "3", "--out", str(ckpt)])
    assert p_nn.returncode == 0, p_nn.stderr
    assert ckpt.is_file()
    evs_nn = _parse_ndjson_lines(p_nn.stdout)
    assert any(e.get("stage") == "nn.done" and e.get("status") == "ok" for e in evs_nn)

    head_dir = tmp_path / "head"
    p_hd = _run_cli(["fit-head", "--out-dir", str(head_dir)])
    assert p_hd.returncode == 0, p_hd.stderr
    assert (head_dir / "head_fit_summary.json").is_file()
    evs_hd = _parse_ndjson_lines(p_hd.stdout)
    assert any(e.get("stage") == "head.done" and e.get("status") == "ok" for e in evs_hd)

    beh_out = tmp_path / "beh.npz"
    p_bh = _run_cli(["run-behavior", "--program", str(WELCOME_PATH), "--fps", "20", "--out", str(beh_out)])
    assert p_bh.returncode == 0, p_bh.stderr
    assert beh_out.is_file()
    evs_bh = _parse_ndjson_lines(p_bh.stdout)
    assert any(e.get("format") == "ithaca-avatar-intent/1" for e in evs_bh)
    assert any(e.get("stage") == "behavior.done" and e.get("status") == "ok" for e in evs_bh)


def test_cli_scan_clips_and_export_preview(tmp_path: pathlib.Path):
    idx_out = tmp_path / "clips.json"
    p_sc = _run_cli(["scan-clips", "--out", str(idx_out)])
    assert p_sc.returncode == 0, p_sc.stderr
    assert idx_out.is_file()
    idx_data = json.loads(idx_out.read_text(encoding="utf-8"))
    assert idx_data["format"] == "ithaca-clips/1"

    prev_out = tmp_path / "preview.json"
    p_ep = _run_cli(["export-preview", "--out", str(prev_out)])
    assert p_ep.returncode == 0, p_ep.stderr
    assert prev_out.is_file()
    prev_data = json.loads(prev_out.read_text(encoding="utf-8"))
    assert prev_data["format"] == "ithaca-preview/1"
    assert prev_data["n_frames"] == 24
    assert len(prev_data["edges"]) >= 18
    assert len(prev_data["frames"][0]["kp"]) == 25
    assert len(prev_data["frames"][0]["capsules"]) >= 10
    assert len(prev_data["frames"][0]["contact_feet"]) == 2
    assert len(prev_data["frames"][0]["root_vel_xz"]) == 2


def test_runtime_smooth_transition_between_clips():
    tpl = load_template(TPL_PATH)
    q_a = np.zeros((10, len(tpl.dofs)), dtype=float)
    q_b = np.zeros((10, len(tpl.dofs)), dtype=float)
    idx_sh = tpl.dof_index("shoulder_flexion_r")
    q_a[:, idx_sh] = 0.0
    q_b[:, idx_sh] = 1.0
    c_a = MotionClip(frames=np.arange(10), fps=30.0, q=q_a, root_pos=np.zeros((10, 3)), root_rot=np.zeros((10, 3)))
    c_b = MotionClip(frames=np.arange(10), fps=30.0, q=q_b, root_pos=np.zeros((10, 3)), root_rot=np.zeros((10, 3)))

    rt = AvatarRuntime(tpl, clip=c_a)
    f0 = rt.step(0.05)
    assert abs(f0.pose.q[idx_sh]) < 0.05
    rt.transition_to_clip(c_b, blend_s=0.4)
    f_mid = rt.step(0.2)
    assert 0.35 < f_mid.pose.q[idx_sh] < 0.65
    f_end = rt.step(0.25)
    assert f_end.pose.q[idx_sh] > 0.95


def test_cli_import_video_and_fit_motion_in_place(tmp_path: pathlib.Path):
    import cv2

    # 1. import-video na syntetickém 10snímkovém MP4 do izolovaného adresáře
    vid = tmp_path / "mini_import.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for i in range(10):
        frame = np.full((120, 160, 3), 240, dtype=np.uint8)
        cv2.circle(frame, (50 + i * 5, 60), 18, (80, 110, 180), -1)
        vw.write(frame)
    vw.release()
    assert vid.is_file()

    idx_out = tmp_path / "clips_index.json"
    p_imp = _run_cli(["import-video", "--video", str(vid), "--out", str(idx_out)])
    assert p_imp.returncode == 0, p_imp.stderr
    evs_imp = _parse_ndjson_lines(p_imp.stdout)
    assert any(e.get("stage") == "import.done" and e.get("status") == "ok" for e in evs_imp)
    assert idx_out.is_file()
    idx_data = json.loads(idx_out.read_text(encoding="utf-8"))
    assert any(c.get("video") == "mini_import" and c.get("frames") == 10 for c in idx_data["clips"])

    # 2. fit-motion --in-place --no-preview na izolované kopii .npz
    out_npz = tmp_path / "seg_inplace.arrays.npz"
    p_gen = _run_cli(["fit-motion", "--max-iters", "4", "--out", str(out_npz), "--no-preview"])
    assert p_gen.returncode == 0, p_gen.stderr
    assert out_npz.is_file()

    p_ip = _run_cli(["fit-motion", "--arrays", str(out_npz), "--max-iters", "4", "--in-place", "--no-preview"])
    assert p_ip.returncode == 0, p_ip.stderr
    evs_ip = _parse_ndjson_lines(p_ip.stdout)
    assert any(e.get("stage") == "fit.done" and e.get("status") == "ok" for e in evs_ip)
    with np.load(out_npz, allow_pickle=True) as d:
        assert "q_fit" in d and "root_pos_fit" in d
        assert str(d["solver"]) == "spacetime/1"

    # 3. export-video (MP4) na izolovaném demo klipu
    mp4_out = tmp_path / "demo_3d.mp4"
    p_ev = _run_cli(["export-video", "--mode", "studio", "--out", str(mp4_out)])
    assert p_ev.returncode == 0, p_ev.stderr
    assert mp4_out.is_file() and mp4_out.stat().st_size > 1000
    evs_ev = _parse_ndjson_lines(p_ev.stdout)
    assert any(e.get("stage") == "video.done" and e.get("status") == "ok" for e in evs_ev)
