"""Unit tests for the interactive 3D Avatar, Capsule/Skeleton & Eye-Gaze web viewport."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from avatar_one.web import create_server
from avatar_one.web.ui import render_studio_html
from avatar_one.web.viewer3d import (
    find_latest_glb,
    load_latest_preview_3d,
    render_viewer3d_script,
    render_viewer3d_section,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
WEB_DIR = REPO / "python" / "src" / "avatar_one" / "web"

_KP_NAMES = [
    "nose", "eye_l", "eye_r", "ear_l", "ear_r", "head_top", "neck",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hand_tip_l", "hand_tip_r", "hip_l", "hip_r", "knee_l", "knee_r",
    "ankle_l", "ankle_r", "heel_l", "heel_r", "toe_l", "toe_r",
]


def _make_synthetic_preview(
    fit_id: str,
    label: str,
    *,
    solver: str = "spacetime/1",
    iou_pct: float = 81.4,
    n_frames: int = 4,
) -> dict:
    frames = []
    for t in range(n_frames):
        dz = round(0.05 * t, 4)
        kp = [[0.0, 1.56, 0.08 + dz] if i == 0 else [0.02 * (i % 3 - 1), max(0.02, 1.65 - 0.06 * i), dz] for i in range(25)]
        caps = [[0.0, 0.9, dz, 0.0, 1.3, dz, 0.09] for _ in range(19)]
        frames.append({
            "frame": t,
            "kp": kp,
            "capsules": caps,
            "contact_feet": [1, int(t % 2 == 0)],
            "root_vel_xz": [0.0, 0.45],
            "face": {
                "jaw_open": 0.1,
                "smile": 0.35,
                "brow_raise": 0.05,
                "blink": 0.0,
                "gaze_yaw": round(0.1 * t, 3),
                "gaze_pitch": -0.05,
            },
            "overlay_image": "/tmp/should_be_stripped.jpg",
            "outline_2d": [[0.1, 0.2]],
        })
    return {
        "format": "ithaca-preview/1",
        "fit_id": fit_id,
        "label": label,
        "solver": solver,
        "fps": 25.0,
        "n_frames": n_frames,
        "iou_pct": iou_pct,
        "kp_err_px": 6.2,
        "foot_slip_mm": 4.1,
        "collision_mm": 0.0,
        "keypoint_names": list(_KP_NAMES),
        "edges": [[5, 0], [0, 6], [6, 7], [6, 8]],
        "footprints": [{"side": "L", "x": -0.08, "z": 0.0}, {"side": "R", "x": 0.08, "z": 0.12}],
        "frames": frames,
    }


def test_load_latest_preview_3d_synthetic_and_fit_id_selection(tmp_path: pathlib.Path) -> None:
    """Loads newest preview.json (editor/ or cache/*/), supports ?fit_id= selection & detects GLB."""
    ed = tmp_path / "data" / "derived" / "editor"
    cache_dir = ed / "cache" / "walk_cached"
    cache_dir.mkdir(parents=True)
    p_old = cache_dir / "preview.json"
    p_old.write_text(json.dumps(_make_synthetic_preview("fit/older", "Older Cached Walk", iou_pct=77.0, n_frames=5)), encoding="utf-8")
    t_old = time.time() - 120.0
    os.utime(p_old, (t_old, t_old))

    p_new = ed / "preview.json"
    p_new.write_text(json.dumps(_make_synthetic_preview("fit/newest", "Newest Preview", iou_pct=84.2, n_frames=3)), encoding="utf-8")

    exp_dir = ed / "exports"
    exp_dir.mkdir(parents=True)
    glb = exp_dir / "avatar_101_grafted.glb"
    glb.write_bytes(b"glTF\x02\x00\x00\x00\x10\x00\x00\x00")

    latest = load_latest_preview_3d(tmp_path)
    assert latest["ok"] is True
    assert latest["source"] == "preview"
    assert latest["fit_id"] == "fit/newest"
    assert latest["label"] == "Newest Preview"
    assert latest["fps"] == 25.0
    assert latest["n_frames"] == 3
    assert latest["metrics"] == {"iou_pct": 84.2, "kp_err_px": 6.2, "foot_slip_mm": 4.1, "collision_mm": 0.0}
    assert latest["has_glb"] is True
    assert latest["glb_url"] == "/api/avatar.glb"
    assert latest["glb_name"] == "avatar_101_grafted.glb"
    assert len(latest["available_fits"]) == 2
    f0 = latest["frames"][0]
    assert set(f0.keys()) >= {"frame", "kp", "capsules", "contact_feet", "face"}
    assert "overlay_image" not in f0 and "outline_2d" not in f0

    selected = load_latest_preview_3d(tmp_path, fit_id="fit/older")
    assert selected["fit_id"] == "fit/older"
    assert selected["n_frames"] == 5
    assert selected["metrics"]["iou_pct"] == 77.0
    assert find_latest_glb(tmp_path) == glb


def test_load_latest_preview_3d_rest_pose_fallback_from_human_rig(tmp_path: pathlib.Path) -> None:
    """Falls back cleanly to a 19-capsule / 25-KP rest pose from templates/species/human-rig.json."""
    rig_dst = tmp_path / "templates" / "species" / "human-rig.json"
    rig_dst.parent.mkdir(parents=True)
    shutil.copyfile(REPO / "templates" / "species" / "human-rig.json", rig_dst)

    fb = load_latest_preview_3d(tmp_path)
    assert fb["ok"] is True
    assert fb["source"] == "fallback"
    assert fb["n_frames"] == 1
    assert len(fb["frames"]) == 1
    assert len(fb["frames"][0]["capsules"]) == 19
    assert len(fb["frames"][0]["kp"]) == 25
    assert len(fb["keypoint_names"]) == 25
    assert len(fb["edges"]) == 22
    assert fb["frames"][0]["contact_feet"] == [1, 1]
    assert {"gaze_yaw", "gaze_pitch", "smile", "blink"} <= set(fb["frames"][0]["face"].keys())
    assert fb["has_glb"] is False
    assert fb["glb_url"] == ""


def test_http_preview_3d_glb_and_html_viewport(tmp_path: pathlib.Path) -> None:
    """HTTP GET /api/preview-3d, /api/avatar.glb, and / serve the interactive 3D gaze viewport."""
    cache_dir = tmp_path / "data" / "derived" / "editor" / "cache" / "demo_walk"
    cache_dir.mkdir(parents=True)
    (cache_dir / "preview.json").write_text(
        json.dumps(_make_synthetic_preview("demo/walk", "Demo Walk Fit", n_frames=6)),
        encoding="utf-8",
    )
    exp_dir = tmp_path / "data" / "derived" / "editor" / "exports"
    exp_dir.mkdir(parents=True)
    (exp_dir / "demo_avatar.glb").write_bytes(b"glTF\x02\x00\x00\x00")

    srv = create_server(host="127.0.0.1", port=0, repo_root=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/preview-3d", timeout=5) as r:
            assert r.status == 200
            d = json.loads(r.read().decode("utf-8"))
            assert d["ok"] is True and d["fit_id"] == "demo/walk" and d["n_frames"] == 6
            assert d["has_glb"] is True and d["glb_url"] == "/api/avatar.glb"

        with urlopen(f"http://127.0.0.1:{port}/api/preview-3d?fit_id=demo_walk", timeout=5) as r:
            assert r.status == 200
            d2 = json.loads(r.read().decode("utf-8"))
            assert d2["fit_id"] == "demo/walk"

        with urlopen(f"http://127.0.0.1:{port}/api/avatar.glb", timeout=5) as r:
            assert r.status == 200
            assert "model/gltf-binary" in (r.headers.get("Content-Type") or "")
            assert r.read().startswith(b"glTF")

        with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            assert r.status == 200
            page = r.read().decode("utf-8")
            for token in (
                'id="viewer-3d-card"',
                'id="v3d-canvas"',
                'id="v3d-gaze-mouse"',
                "Sledování pohledu očí myší",
                "Kapsle těla",
                "Kostra (25 KP)",
                "Stopy &amp; kontakty chodidel",
                "/api/preview-3d",
                'id="v3d-scrub"',
                'id="v3d-play-btn"',
            ):
                assert token in page, f"Missing 3D viewer token: {token}"
            assert ":8775" not in page and ":8765" not in page
    finally:
        srv.shutdown()
        srv.server_close()

    # Empty repo without GLB returns fallback on /api/preview-3d and 404 on /api/avatar.glb
    empty_root = tmp_path / "empty_repo"
    rig_dst = empty_root / "templates" / "species" / "human-rig.json"
    rig_dst.parent.mkdir(parents=True)
    shutil.copyfile(REPO / "templates" / "species" / "human-rig.json", rig_dst)
    srv2 = create_server(host="127.0.0.1", port=0, repo_root=empty_root)
    p2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        with urlopen(f"http://127.0.0.1:{p2}/api/preview-3d", timeout=5) as r:
            fb = json.loads(r.read().decode("utf-8"))
            assert fb["source"] == "fallback" and len(fb["frames"][0]["capsules"]) == 19
        with pytest.raises(HTTPError) as exc:
            urlopen(f"http://127.0.0.1:{p2}/api/avatar.glb", timeout=5)
        assert exc.value.code == 404
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_live_repo_preview_3d_and_web_line_limits() -> None:
    """Checks live repo payload, widget helpers, and enforces all web module line budgets."""
    live = load_latest_preview_3d(REPO)
    assert live["ok"] is True
    assert live["n_frames"] >= 1
    assert len(live["frames"][0]["kp"]) == 25
    assert "v3d-canvas" in render_viewer3d_section()
    assert "initViewer3D" in render_viewer3d_script()
    assert "v3d-canvas" in render_studio_html("127.0.0.1:8766")

    for fp in sorted(WEB_DIR.glob("*.py")):
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 350, f"{fp.name}: {n_lines} > 350"
    assert len((WEB_DIR / "ui.py").read_text(encoding="utf-8").splitlines()) <= 240
    assert len((WEB_DIR / "viewer3d.py").read_text(encoding="utf-8").splitlines()) <= 340
    assert len((WEB_DIR / "server.py").read_text(encoding="utf-8").splitlines()) <= 330
    assert len((WEB_DIR / "ui_styles.py").read_text(encoding="utf-8").splitlines()) <= 230
