"""Unit tests for per-subject AvatarProject isolation and CLI --avatar-id wiring."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from avatar_one.sdk.workflow import cli_export, cli_head
from avatar_one.sdk.workflow import __main__ as wf_main
from avatar_one.sdk.workflow.project import (
    AvatarProject,
    get_project,
    list_projects,
    sanitize_avatar_id,
)

REPO = pathlib.Path(__file__).resolve().parents[2]


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "python" / "src")
    return subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_sanitize_avatar_id():
    assert sanitize_avatar_id("av_alpha") == "av_alpha"
    assert sanitize_avatar_id("  subject-01  ") == "subject-01"
    assert sanitize_avatar_id("../evil/path name!") == "evil_path_name"
    assert sanitize_avatar_id("///a/b///") == "a_b"
    with pytest.raises(ValueError):
        sanitize_avatar_id("")
    with pytest.raises(ValueError):
        sanitize_avatar_id("...///___")


def test_project_creation_paths_and_stage_tracking(tmp_path: pathlib.Path):
    proj = get_project(tmp_path, "av_alpha")
    assert isinstance(proj, AvatarProject)
    assert proj.avatar_id == "av_alpha"
    assert proj.root_dir == tmp_path / "data" / "avatars" / "av_alpha"
    assert proj.project_json_path.is_file()
    assert proj.body_dir.is_dir()
    assert proj.head_dir.is_dir()
    assert proj.exports_dir.is_dir()

    # Canonical layout paths
    assert proj.body_shape_path == proj.root_dir / "body" / "shape.json"
    assert proj.body_texture_path == proj.root_dir / "body" / "texture_uv.png"
    assert proj.body_bump_path == proj.root_dir / "body" / "texture_uv_bump.png"
    assert proj.head_deformed_path == proj.root_dir / "head" / "deformed.npz"
    assert proj.head_texture_path == proj.root_dir / "head" / "texture_uv.png"
    assert proj.head_bump_path == proj.root_dir / "head" / "texture_uv_bump.png"
    assert proj.head_render_path == proj.root_dir / "head" / "render.png"
    assert proj.head_fit_summary_path == proj.root_dir / "head" / "fit_summary.json"
    assert proj.glb_path == proj.root_dir / "exports" / "av_alpha.glb"

    meta = proj.load_meta()
    assert meta["avatar_id"] == "av_alpha"
    assert meta["created_at"]
    assert meta["updated_at"]
    assert meta["source_videos"] == []
    assert meta["stage_status"] == {}
    assert meta["metrics"] == {}

    proj.update_stage("fit_body", "ok", metrics={"iou_after": 0.91}, source_video="/tmp/alpha.mp4")
    proj.update_stage("fit_head", "ok", metrics={"flips": 0}, source_video="/tmp/alpha_head.mp4")
    # Duplicate source video should not be added twice
    proj.update_stage("bake_body", "ok", metrics={"coverage_pct": 94.5}, source_video="/tmp/alpha.mp4")

    meta2 = json.loads(proj.project_json_path.read_text(encoding="utf-8"))
    assert meta2["stage_status"] == {"fit_body": "ok", "fit_head": "ok", "bake_body": "ok"}
    assert meta2["metrics"]["fit_body"]["iou_after"] == 0.91
    assert meta2["metrics"]["fit_head"]["flips"] == 0
    assert meta2["metrics"]["bake_body"]["coverage_pct"] == 94.5
    assert meta2["source_videos"] == ["/tmp/alpha.mp4", "/tmp/alpha_head.mp4"]


def test_list_projects_and_cli_list_avatars(tmp_path: pathlib.Path):
    assert list_projects(tmp_path) == []

    p_b = get_project(tmp_path, "av_beta")
    p_a = get_project(tmp_path, "av_alpha")
    p_a.update_stage("fit_body", "ok", metrics={"iou_after": 0.88})
    p_b.glb_path.write_bytes(b"glTF")

    listed = list_projects(tmp_path)
    assert [item["avatar_id"] for item in listed] == ["av_alpha", "av_beta"]
    assert listed[0]["stage_status"] == {"fit_body": "ok"}
    assert listed[0]["artifacts"]["glb"] is False
    assert listed[1]["artifacts"]["glb"] is True

    proc = _run_cli(["list-avatars", "--root", str(tmp_path)])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["format"] == "ithaca-avatars/1"
    assert payload["count"] == 2
    assert [a["avatar_id"] for a in payload["avatars"]] == ["av_alpha", "av_beta"]


def test_strict_isolation_between_av_alpha_and_av_beta_export_glb(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """av_alpha's head/deformed.npz and body/shape.json must NEVER leak into av_beta's export-glb."""
    av_alpha = get_project(tmp_path, "av_alpha")
    av_beta = get_project(tmp_path, "av_beta")

    # Populate av_alpha with distinct body shape, texture, and head mesh + texture
    alpha_bone = [0.11, -0.05, 0.08]
    alpha_girth = [0.22, 0.15, -0.10]
    av_alpha.body_shape_path.write_text(
        json.dumps({"bone_vec": alpha_bone, "girth_vec": alpha_girth}),
        encoding="utf-8",
    )
    av_alpha.body_texture_path.write_bytes(b"\x89PNG\r\n\x1a\nALPHA_BODY")
    np.savez_compressed(
        av_alpha.head_deformed_path,
        positions=np.zeros((10, 3), dtype=np.float32),
        triangles=np.zeros((4, 3), dtype=np.int32),
    )
    av_alpha.head_texture_path.write_bytes(b"\x89PNG\r\n\x1a\nALPHA_HEAD")

    # Also pollute the legacy global editor dir to verify --avatar-id never falls back to it
    ed_dir = tmp_path / "data" / "derived" / "editor"
    (ed_dir / "body").mkdir(parents=True, exist_ok=True)
    (ed_dir / "body" / "body_shape.json").write_text(
        json.dumps({"bone_vec": [0.99, 0.99, 0.99], "girth_vec": [0.99, 0.99, 0.99]}),
        encoding="utf-8",
    )
    (ed_dir / "body_texture_uv.png").write_bytes(b"\x89PNG\r\n\x1a\nLEGACY")
    np.savez_compressed(
        ed_dir / "head_deformed.npz",
        positions=np.ones((10, 3), dtype=np.float32),
        triangles=np.zeros((4, 3), dtype=np.int32),
    )

    # av_beta has NO body shape, NO texture, NO head mesh yet
    assert av_beta.load_body_shape() == (None, None)
    b_a, g_a = av_alpha.load_body_shape()
    assert np.allclose(b_a, alpha_bone)
    assert np.allclose(g_a, alpha_girth)

    # Intercept export_avatar_glb to inspect exact inputs resolved by _cmd_export_glb
    captured: list[dict] = []

    def _fake_export_glb(
        rig,
        out_path,
        texture_path=None,
        bone=None,
        girth=None,
        head_npz=None,
        head_texture_path=None,
        graft_head=True,
    ):
        captured.append({
            "out_path": pathlib.Path(out_path),
            "texture_path": pathlib.Path(texture_path) if texture_path is not None else None,
            "bone": bone,
            "girth": girth,
            "head_npz": pathlib.Path(head_npz) if head_npz is not None else None,
            "head_texture_path": pathlib.Path(head_texture_path) if head_texture_path is not None else None,
        })
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out_path).write_bytes(b"glTF_FAKE")
        return {"n_verts": 100, "n_tris": 180, "bytes": 2048}

    monkeypatch.setattr(cli_export, "REPO", tmp_path)
    monkeypatch.setattr("avatar_one.sdk.export.glb.export_avatar_glb", _fake_export_glb)
    monkeypatch.setattr("avatar_one.sdk.runtime.preview._find_base_rig", lambda: tmp_path / "fake_rig.npz")
    monkeypatch.setattr("avatar_one.sdk.runtime.preview._find_body_rig", lambda: tmp_path / "fake_rig.npz")

    # Export av_alpha
    rc_a = cli_export._cmd_export_glb(
        argparse.Namespace(
            avatar_id="av_alpha",
            avatar="",
            shape="",
            head_npz="",
            head_texture="",
            graft_head=False,
            no_graft=False,
            out="",
        )
    )
    assert rc_a == 0
    assert len(captured) == 1
    call_a = captured[0]
    assert call_a["out_path"] == av_alpha.glb_path
    assert call_a["texture_path"] == av_alpha.body_texture_path
    assert call_a["head_npz"] == av_alpha.head_deformed_path
    assert call_a["head_texture_path"] == av_alpha.head_texture_path
    assert np.allclose(call_a["bone"], alpha_bone)
    assert np.allclose(call_a["girth"], alpha_girth)

    # Export av_beta — must receive None for everything missing, NEVER av_alpha's or legacy files!
    rc_b = cli_export._cmd_export_glb(
        argparse.Namespace(
            avatar_id="av_beta",
            avatar="",
            shape="",
            head_npz="",
            head_texture="",
            graft_head=True,
            no_graft=False,
            out="",
        )
    )
    assert rc_b == 0
    assert len(captured) == 2
    call_b = captured[1]
    assert call_b["out_path"] == av_beta.glb_path
    assert call_b["texture_path"] is None
    assert call_b["bone"] is None
    assert call_b["girth"] is None
    assert call_b["head_npz"] is None
    assert call_b["head_texture_path"] is None

    # Verify both project.json files updated independently
    assert av_alpha.load_meta()["stage_status"]["export_glb"] == "ok"
    assert av_alpha.load_meta()["metrics"]["export_glb"]["has_head"] is True
    assert av_beta.load_meta()["stage_status"]["export_glb"] == "ok"
    assert av_beta.load_meta()["metrics"]["export_glb"]["has_head"] is False


def test_fit_head_and_fit_body_and_export_preview_with_avatar_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """CLI handlers with --avatar-id write into isolated project directories and update project.json."""
    monkeypatch.setattr(cli_head, "REPO", tmp_path)
    monkeypatch.setattr(wf_main, "REPO", tmp_path)

    # 1) fit-head --avatar-id av_alpha (synthetic demo path, no global clip auto-pick)
    rc_hd = cli_head._cmd_fit_head(
        argparse.Namespace(
            avatar_id="av_alpha",
            meta_dir="",
            video="",
            template_mesh="",
            max_views=4,
            bake_res=256,
            out_dir="",
        )
    )
    assert rc_hd == 0
    av_alpha = get_project(tmp_path, "av_alpha")
    assert av_alpha.head_fit_summary_path.is_file()
    assert av_alpha.head_deformed_path.is_file()
    assert av_alpha.load_meta()["stage_status"]["fit_head"] == "ok"

    # av_beta must remain completely untouched
    av_beta = get_project(tmp_path, "av_beta")
    assert not av_beta.head_fit_summary_path.is_file()
    assert not av_beta.head_deformed_path.is_file()
    assert "fit_head" not in av_beta.load_meta()["stage_status"]

    # 2) fit-body --avatar-id av_beta (demo clip)
    rc_fb = wf_main._cmd_fit_body(
        argparse.Namespace(
            avatar_id="av_beta",
            arrays="",
            out_dir="",
        )
    )
    assert rc_fb == 0
    assert (av_beta.body_dir / "proportions.json").is_file()
    assert (av_beta.body_dir / "gestures.json").is_file()
    assert av_beta.load_meta()["stage_status"]["fit_body"] == "ok"
    assert "fit_body" not in av_alpha.load_meta()["stage_status"]

    # 3) export-preview --avatar-id av_alpha uses av_alpha's body/shape.json if present
    av_alpha.body_shape_path.write_text(
        json.dumps({"bone_vec": [0.05] * 8, "girth_vec": [0.02] * 8}),
        encoding="utf-8",
    )
    prev_out = tmp_path / "preview_alpha.json"
    rc_ep = wf_main._cmd_export_preview(
        argparse.Namespace(
            avatar_id="av_alpha",
            arrays="",
            video="",
            avatar="",
            program="",
            out=str(prev_out),
        )
    )
    assert rc_ep == 0
    assert prev_out.is_file()
    data = json.loads(prev_out.read_text(encoding="utf-8"))
    assert data["format"] == "ithaca-preview/1"
