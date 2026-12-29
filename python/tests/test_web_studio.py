"""Unit tests for the modular avatar-one presentation web studio (http://127.0.0.1:8766/)."""

from __future__ import annotations

import json
import pathlib
import socket
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from avatar_one.web import collect_status, create_server
from avatar_one.web.jobs import VALID_STEPS, JobManager, WorkflowJob
from avatar_one.web.ui import render_studio_html


def test_web_studio_endpoints():
    """Web server serves dark Studio HTML, /api/status, /api/clips, /api/jobs, and /api/upload."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    srv = create_server(host="127.0.0.1", port=0, repo_root=repo_root)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "Avatar One Studio" in html
            assert ":8775" not in html
            assert ":8765" not in html
            assert "Workflow (Video" in html
            assert "infer-nn" in html
            assert "motion-metrics" in html

        with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert st["schema"] == "avatar-one-web-status/1"
            assert "motion" in st and "head" in st and "git" in st

        with urlopen(f"http://127.0.0.1:{port}/api/clips", timeout=5) as r:
            assert r.status == 200
            cl = json.loads(r.read().decode("utf-8"))
            assert "clips" in cl and "count" in cl

        with urlopen(f"http://127.0.0.1:{port}/api/jobs", timeout=5) as r:
            assert r.status == 200
            jb = json.loads(r.read().decode("utf-8"))
            assert "uploaded_videos" in jb and "jobs" in jb
    finally:
        srv.shutdown()
        srv.server_close()

    # Isolated upload + job manager check inside a temporary repo root
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = pathlib.Path(td)
        srv2 = create_server(host="127.0.0.1", port=0, repo_root=tmp_repo)
        p2 = srv2.server_address[1]
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            payload = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
            req = Request(
                f"http://127.0.0.1:{p2}/api/upload",
                data=payload,
                headers={"X-Filename": "my test clip.mp4", "Content-Length": str(len(payload))},
                method="POST",
            )
            with urlopen(req, timeout=5) as r:
                assert r.status == 200
                up = json.loads(r.read().decode("utf-8"))
                assert up["ok"] is True
                assert up["name"] == "my_test_clip.mp4"
                assert pathlib.Path(up["path"]).is_file()

            with urlopen(f"http://127.0.0.1:{p2}/api/jobs", timeout=5) as r:
                jb2 = json.loads(r.read().decode("utf-8"))
                assert any(v["name"] == "my_test_clip.mp4" for v in jb2["uploaded_videos"])
        finally:
            srv2.shutdown()
            srv2.server_close()

    direct = collect_status(repo_root)
    assert direct["schema"] == "avatar-one-web-status/1"


def test_ui_html_fixes():
    """Verify Head filter, XSS escaping, no dead :8775/:8765 sibling links, and infer-nn/motion-metrics buttons."""
    html = render_studio_html()
    assert ":8775" not in html
    assert ":8765" not in html
    assert "setClipCat('face_head')" in html
    assert "head_turnaround" not in html
    assert "function escHtml(" in html
    assert "CLIPS.slice(0, 80)" not in html
    assert 'id="wf-outputs"' in html
    assert "runAction('infer-nn'" in html
    assert "runAction('motion-metrics'" in html
    assert 'value="infer-nn"' in html
    assert 'value="motion-metrics"' in html


def test_job_manager_prerequisites_and_export_glb_texture():
    """Single-step jobs validate prerequisites; export-glb uses body_texture_uv.png unless preset selected."""
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = pathlib.Path(td)
        mgr = JobManager(tmp_repo)

        assert "infer-nn" in VALID_STEPS and "motion-metrics" in VALID_STEPS
        for step in ("fit-motion", "infer-nn", "motion-metrics", "fit-body", "bake-body"):
            with pytest.raises(ValueError, match="arrays_path"):
                mgr.start_pipeline(steps=[step])

        with pytest.raises(ValueError, match="meta_dir"):
            mgr.start_pipeline(steps=["fit-head"])

        # export-glb uses body_texture_uv.png whenever it exists on disk (even without bake-body in steps)
        uv_path = mgr.ed_dir / "body_texture_uv.png"
        uv_path.parent.mkdir(parents=True, exist_ok=True)
        uv_path.write_bytes(b"\x89PNG\r\n\x1a\n")

        job = WorkflowJob(
            id="test1",
            video_path="",
            arrays_path="",
            meta_dir="",
            steps=["export-glb"],
        )
        cmd_auto = mgr._build_step_cmd(job, "export-glb", max_frames=90, avatar="")
        assert str(uv_path) in cmd_auto

        cmd_preset = mgr._build_step_cmd(job, "export-glb", max_frames=90, avatar="102")
        assert str(uv_path) not in cmd_preset
        assert "102" in cmd_preset

        job_arr = WorkflowJob(
            id="test2",
            video_path="/tmp/demo.mp4",
            arrays_path="/tmp/0-59.arrays.npz",
            meta_dir="/tmp/meta",
            steps=["infer-nn", "motion-metrics"],
        )
        cmd_inf = mgr._build_step_cmd(job_arr, "infer-nn", max_frames=90, avatar="101")
        assert "infer-nn" in cmd_inf and "/tmp/0-59.arrays.npz" in cmd_inf
        cmd_mm = mgr._build_step_cmd(job_arr, "motion-metrics", max_frames=90, avatar="")
        assert "motion-metrics" in cmd_mm and "/tmp/0-59.arrays.npz" in cmd_mm


def test_upload_rejects_truncated_and_action_returns_409_when_busy():
    """Truncated uploads fail with 400 and clean up .part; /api/action export-glb returns 409 when a job is active."""
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = pathlib.Path(td)
        srv = create_server(host="127.0.0.1", port=0, repo_root=tmp_repo)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1) Send a raw truncated HTTP POST /api/upload (declares 100 bytes, sends 10, closes write half)
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                raw_req = (
                    b"POST /api/upload HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"X-Filename: truncated.mp4\r\n"
                    b"Content-Length: 100\r\n"
                    b"Connection: close\r\n"
                    b"\r\n"
                    b"0123456789"
                )
                sock.sendall(raw_req)
                sock.shutdown(socket.SHUT_WR)
                resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp += chunk
            assert b"400" in resp.splitlines()[0]
            raw_dir = tmp_repo / "data" / "raw" / "video"
            assert not (raw_dir / "truncated.mp4").exists()
            assert not (raw_dir / ".truncated.mp4.part").exists()

            # 2) Prerequisite failure via HTTP /api/workflow/run returns 400
            req_bad = Request(
                f"http://127.0.0.1:{port}/api/workflow/run",
                data=json.dumps({"steps": ["fit-motion"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(req_bad, timeout=5)
            assert exc_info.value.code == 400

            # 3) Simulate an active job on the server's JobManager -> /api/action export-glb must return 409
            job_mgr = srv.job_manager
            assert isinstance(job_mgr, JobManager)
            with job_mgr.lock:
                job_mgr.jobs.append(
                    WorkflowJob(
                        id="busy1",
                        video_path="",
                        arrays_path="",
                        meta_dir="",
                        steps=["fit-motion"],
                        status="running",
                    )
                )
            req_act = Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({"action": "export-glb", "params": {"avatar": "101"}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as exc_info2:
                urlopen(req_act, timeout=5)
            assert exc_info2.value.code == 409
        finally:
            srv.shutdown()
            srv.server_close()
