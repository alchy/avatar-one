"""Integration tests for biomechanics effort, kinematic constraints & hand gestures in L5 services and 3D viewer."""

from __future__ import annotations

import json
import math
import pathlib
import shutil

import numpy as np

from avatar_one.sdk.physics.joint_effort import REGIONS
from avatar_one.sdk.workflow.cli_helpers import _default_template
from avatar_one.sdk.workflow.services import (
    GenMotionConfig,
    MotionMetricsConfig,
    run_gen_motion,
    run_motion_metrics,
)
from avatar_one.web.viewer3d import (
    load_latest_preview_3d,
    render_viewer3d_script,
    render_viewer3d_section,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
_KP_NAMES = [
    "nose", "eye_l", "eye_r", "ear_l", "ear_r", "head_top", "neck",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hand_tip_l", "hand_tip_r", "hip_l", "hip_r", "knee_l", "knee_r",
    "ankle_l", "ankle_r", "heel_l", "heel_r", "toe_l", "toe_r",
]


def _assert_valid_biomechanics_summary(bio: dict) -> None:
    assert isinstance(bio, dict)
    assert math.isfinite(float(bio["peak_torque_nm"])) and float(bio["peak_torque_nm"]) >= 0.0
    assert math.isfinite(float(bio["mean_power_w"])) and float(bio["mean_power_w"]) >= 0.0
    assert isinstance(bio["peak_joint"], str) and len(bio["peak_joint"]) > 0
    rme = bio["region_mean_effort"]
    assert set(rme.keys()) == set(REGIONS)
    for reg in REGIONS:
        val = float(rme[reg])
        assert math.isfinite(val) and 0.0 <= val <= 1.0


def test_run_motion_metrics_returns_biomechanics_and_survives_single_frame(tmp_path: pathlib.Path) -> None:
    """`run_motion_metrics` emits finite `biomechanics` summary for demo clips and 1-frame clips."""
    mm_out = tmp_path / "metrics_demo.json"
    res = run_motion_metrics(MotionMetricsConfig(existing=True, no_masks=True, out=mm_out, repo=tmp_path))
    assert res.ok and mm_out.is_file()

    payload = res.metrics
    assert payload["format"] == "ithaca-motion-metrics/1"
    assert "biomechanics" in payload
    _assert_valid_biomechanics_summary(payload["biomechanics"])
    assert float(payload["biomechanics"]["peak_torque_nm"]) > 0.0

    # Existing metrics keys remain intact alongside effort summary keys
    m = payload["metrics"]
    for key in ("kroky_n", "skluz_ms", "ryv_ms3", "mean_power_w", "peak_torque_nm"):
        assert key in m and math.isfinite(float(m[key]))

    saved = json.loads(mm_out.read_text(encoding="utf-8"))
    assert saved["biomechanics"] == payload["biomechanics"]

    # Tiny 1-frame clip must never crash biomechanics estimation
    tpl = _default_template(REPO)
    n_dof = len(tpl.dofs)
    tiny_npz = tmp_path / "tiny_1f.arrays.npz"
    np.savez_compressed(
        tiny_npz,
        frame=np.array([0], dtype=np.int32),
        fps=np.float32(30.0),
        q_fit=np.zeros((1, n_dof), dtype=np.float32),
        root_pos_fit=np.array([[0.0, 0.94, 0.0]], dtype=np.float32),
        root_rot_fit=np.zeros((1, 3), dtype=np.float32),
        height=np.float32(tpl.default_height),
    )
    res_tiny = run_motion_metrics(MotionMetricsConfig(arrays=tiny_npz, existing=True, no_masks=True, repo=tmp_path))
    assert res_tiny.ok
    _assert_valid_biomechanics_summary(res_tiny.metrics["biomechanics"])


def test_run_gen_motion_with_waypoints_contacts_and_hand_gesture(tmp_path: pathlib.Path) -> None:
    """`run_gen_motion` wires waypoints, auto_pin_contacts, hand_gesture, and biomechanics summary."""
    gen_out = tmp_path / "data" / "derived" / "editor" / "preview_frames.json"
    res = run_gen_motion(
        GenMotionConfig(
            frames=24,
            fps=30.0,
            walk_speed=0.8,
            polish=2,
            waypoints=((0, 0.0, 0.0), (20, 0.4, 0.6)),
            auto_pin_contacts=True,
            hand_gesture="conversational_open",
            gesture_side="both",
            gesture_weight=0.9,
            threads=1,
            out=gen_out,
            repo=tmp_path,
        )
    )
    assert res.ok and gen_out.is_file()
    assert res.metrics["frames"] == 24
    assert res.metrics["hand_gesture"] == "conversational_open"
    assert res.metrics["gesture_side"] == "both"
    assert math.isclose(float(res.metrics["gesture_weight"]), 0.9, abs_tol=1e-6)

    _assert_valid_biomechanics_summary(res.metrics["biomechanics"])
    assert math.isfinite(float(res.metrics["mean_power_w"]))
    assert math.isfinite(float(res.metrics["peak_torque_nm"]))

    c_metrics = res.metrics.get("constraints")
    assert isinstance(c_metrics, dict)
    for k in ("waypoint_err_cm", "yaw_err_deg", "foot_skate_cm_s", "joint_limit_violation_rad"):
        assert k in c_metrics and math.isfinite(float(c_metrics[k]))
    assert float(c_metrics["waypoint_err_cm"]) < 2.0
    assert float(c_metrics["joint_limit_violation_rad"]) <= 1e-4

    # Generated preview loads seamlessly into the 3D web viewer with finite biomechanics
    loaded = load_latest_preview_3d(tmp_path)
    assert loaded["ok"] is True and loaded["source"] == "preview"
    bio_3d = loaded["biomechanics"]
    assert set(REGIONS) <= set(bio_3d.keys())
    for reg in REGIONS:
        assert math.isfinite(float(bio_3d[reg])) and 0.0 <= float(bio_3d[reg]) <= 1.0


def test_load_latest_preview_3d_exposes_biomechanics_and_hud_markup(tmp_path: pathlib.Path) -> None:
    """`load_latest_preview_3d` computes or forwards `{legs, core, arms, neck}` effort and HUD renders it."""
    ed = tmp_path / "data" / "derived" / "editor"
    ed.mkdir(parents=True)

    frames = []
    for t in range(8):
        ang = 0.45 * t
        kp = []
        for name in _KP_NAMES:
            if name in ("ankle_l", "toe_l", "heel_l", "knee_l"):
                kp.append([-0.1, 0.25 + 0.08 * math.sin(ang), 0.18 * math.cos(ang) + 0.04 * t])
            elif name in ("wrist_r", "elbow_r", "hand_tip_r"):
                kp.append([0.32 + 0.06 * math.sin(2.0 * ang), 1.15 + 0.10 * math.cos(ang), 0.12 + 0.04 * t])
            else:
                kp.append([0.0, 1.0, 0.04 * t])
        frames.append({
            "frame": t,
            "kp": kp,
            "capsules": [[0.0, 0.9, 0.0, 0.0, 1.3, 0.0, 0.09]],
            "contact_feet": [1, int(t % 2 == 0)],
            "root_vel_xz": [0.0, 1.1],
            "face": {"jaw_open": 0.0, "smile": 0.2, "brow_raise": 0.0, "blink": 0.0, "gaze_yaw": 0.0, "gaze_pitch": 0.0},
        })
    preview = {
        "format": "ithaca-preview/1",
        "fit_id": "synth/bio_walk",
        "label": "Synthetic Biomechanics Walk",
        "solver": "motion_gen/1",
        "fps": 30.0,
        "n_frames": len(frames),
        "keypoint_names": list(_KP_NAMES),
        "edges": [[5, 0], [0, 6]],
        "frames": frames,
    }
    (ed / "preview.json").write_text(json.dumps(preview), encoding="utf-8")

    out = load_latest_preview_3d(tmp_path)
    bio = out["biomechanics"]
    assert set(REGIONS) <= set(bio.keys())
    for reg in REGIONS:
        val = float(bio[reg])
        assert math.isfinite(val) and 0.0 <= val <= 1.0
    assert bio["legs"] > 0.0 and bio["arms"] > 0.0
    assert bio["peak_region"] in REGIONS

    # Explicit biomechanics metadata in preview.json is forwarded and normalized
    preview_meta = {
        **preview,
        "fit_id": "synth/bio_meta",
        "biomechanics": {
            "mean_power_w": 48.5,
            "peak_torque_nm": 72.1,
            "peak_joint": "hip_l",
            "region_mean_effort": {"legs": 0.62, "core": 0.28, "arms": 0.41, "neck": 0.12},
        },
    }
    (ed / "preview.json").write_text(json.dumps(preview_meta), encoding="utf-8")
    out_meta = load_latest_preview_3d(tmp_path)
    assert out_meta["biomechanics"]["legs"] == 0.62
    assert out_meta["biomechanics"]["arms"] == 0.41
    assert out_meta["biomechanics"]["peak_region"] == "legs"
    assert out_meta["biomechanics"]["peak_torque_nm"] == 72.1

    # Fallback rest pose still exposes finite zeroed biomechanics
    empty_repo = tmp_path / "empty"
    rig_dst = empty_repo / "templates" / "species" / "human-rig.json"
    rig_dst.parent.mkdir(parents=True)
    shutil.copyfile(REPO / "templates" / "species" / "human-rig.json", rig_dst)
    fb = load_latest_preview_3d(empty_repo)
    assert fb["source"] == "fallback"
    assert all(fb["biomechanics"][r] == 0.0 for r in REGIONS)

    # HUD HTML + JS wire up the biomechanics readout
    assert 'id="v3d-bio-val"' in render_viewer3d_section()
    js = render_viewer3d_script()
    assert "v3d-bio-val" in js and "d.biomechanics" in js
