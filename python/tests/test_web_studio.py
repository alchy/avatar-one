"""Unit tests for the modular avatar-one presentation web studio (http://127.0.0.1:8766/)."""

from __future__ import annotations

import json
import pathlib
import threading
from urllib.request import urlopen

from avatar_one.web import collect_status, create_server


def test_web_studio_endpoints():
    """Web server serves dark Studio HTML, /api/status JSON, and /api/clips JSON."""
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

        with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert st["schema"] == "avatar-one-web-status/1"
            assert "motion" in st and "head" in st and "git" in st

        with urlopen(f"http://127.0.0.1:{port}/api/clips", timeout=5) as r:
            assert r.status == 200
            cl = json.loads(r.read().decode("utf-8"))
            assert "clips" in cl and "count" in cl
    finally:
        srv.shutdown()
        srv.server_close()

    direct = collect_status(repo_root)
    assert direct["schema"] == "avatar-one-web-status/1"
