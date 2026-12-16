"""Unit tests for the modular avatar-one presentation web studio (http://127.0.0.1:8766/)."""

from __future__ import annotations

import json
import pathlib
import tempfile
import threading
import time
from urllib.request import Request, urlopen

from avatar_one.web import collect_status, create_server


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
            assert "127.0.0.1:8775" in html
            assert "Workflow (Video" in html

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
