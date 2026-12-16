"""Lightweight HTTP server for the avatar-one presentation web studio (port 8766)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import pathlib
import subprocess
import sys
from urllib.parse import unquote, urlparse

from avatar_one.web.data import collect_clips, collect_status
from avatar_one.web.ui import render_studio_html

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]


def _make_handler(repo_root: pathlib.Path):
    ed_root = (repo_root / "data" / "derived" / "editor").resolve()

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(200, render_studio_html().encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/status":
                self._send_json(200, collect_status(repo_root))
                return
            if path == "/api/clips":
                self._send_json(200, collect_clips(repo_root))
                return
            if path.startswith("/media/"):
                rel = unquote(path[len("/media/"):]).lstrip("/")
                target = (ed_root / rel).resolve()
                try:
                    target.relative_to(ed_root)
                except ValueError:
                    self._send_json(403, {"error": "forbidden"})
                    return
                if not target.is_file():
                    self._send_json(404, {"error": "not found"})
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix.lower() == ".glb":
                    ctype = "model/gltf-binary"
                self._send_bytes(200, target.read_bytes(), ctype or "application/octet-stream")
                return

            self._send_json(404, {"error": "not found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/action":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception as exc:
                self._send_json(400, {"ok": False, "detail": f"bad json: {exc}"})
                return

            action = str(body.get("action") or "")
            params = body.get("params") or {}
            if action == "export-glb":
                av = str(params.get("avatar") or "101")
                graft = bool(params.get("graft_head", True))
                out_name = f"avatar_{av}_{'grafted' if graft else 'body'}.glb"
                out_p = ed_root / "exports" / out_name
                cmd = [
                    sys.executable, "-m", "avatar_one.sdk.workflow", "export-glb",
                    "--avatar", av, "--out", str(out_p),
                ]
                if graft:
                    cmd.append("--graft-head")
                res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
                if res.returncode == 0:
                    self._send_json(200, {"ok": True, "detail": out_name, "file": str(out_p)})
                else:
                    self._send_json(500, {"ok": False, "detail": (res.stderr or res.stdout)[-300:]})
                return

            self._send_json(400, {"ok": False, "detail": f"neznámá akce: {action}"})

    return StudioHandler


def create_server(host: str = "127.0.0.1", port: int = 8766, repo_root: pathlib.Path | None = None) -> ThreadingHTTPServer:
    root = (repo_root or REPO_ROOT).resolve()
    return ThreadingHTTPServer((host, int(port)), _make_handler(root))
