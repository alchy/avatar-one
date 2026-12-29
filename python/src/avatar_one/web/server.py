"""Lightweight HTTP server for the avatar-one presentation web studio."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import pathlib
import re
import subprocess
import sys
from urllib.parse import parse_qs, unquote, urlparse
import uuid

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.web.data import collect_clips, collect_status
from avatar_one.web.jobs import JobManager, VALID_STEPS
from avatar_one.web.ui import render_studio_html
from avatar_one.web.viewer3d import find_latest_glb, load_latest_preview_3d

_ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
_STREAM_CHUNK_BYTES = 64 * 1024


def _sanitize_filename(name: str) -> str:
    base = pathlib.Path(name).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", pathlib.Path(base).stem).strip("._") or "video"
    ext = pathlib.Path(base).suffix.lower()
    if ext not in _ALLOWED_VIDEO_EXT:
        raise ValueError(f"Nepodporovaný formát videa '{ext}' (povolené: {', '.join(sorted(_ALLOWED_VIDEO_EXT))})")
    return f"{stem}{ext}"


def _sanitize_avatar_param(raw: object) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "", str(raw or "")) or "101"


def _subprocess_env(repo_root: pathlib.Path) -> dict[str, str]:
    env = os.environ.copy()
    py_src = str(repo_root / "python" / "src")
    env["PYTHONPATH"] = f"{py_src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_src
    env["ITHACA_THREADS"] = env.get("ITHACA_THREADS", "4")
    return env


def _pick_default_arrays(repo_root: pathlib.Path, explicit_arrays: str) -> str:
    if explicit_arrays and pathlib.Path(explicit_arrays).is_file():
        return str(pathlib.Path(explicit_arrays).resolve())
    for c in collect_clips(repo_root).get("clips") or []:
        ap = str(c.get("arrays_path") or "")
        if ap and pathlib.Path(ap).is_file():
            return ap
    return ""


def _make_handler(repo_root: pathlib.Path, job_mgr: JobManager):
    ed_root = (repo_root / "data" / "derived" / "editor").resolve()
    raw_dir = (repo_root / "data" / "raw" / "video").resolve()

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

        def _stream_file(self, target: pathlib.Path, content_type: str) -> None:
            size = target.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with target.open("rb") as f:
                while True:
                    chunk = f.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                srv_addr = self.server.server_address
                host_lbl = self.headers.get("Host") or f"{srv_addr[0]}:{srv_addr[1]}"
                self._send_bytes(200, render_studio_html(host_label=host_lbl).encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/status":
                self._send_json(200, collect_status(repo_root))
                return
            if path == "/api/clips":
                self._send_json(200, collect_clips(repo_root))
                return
            if path == "/api/jobs":
                self._send_json(200, job_mgr.snapshot())
                return
            if path == "/api/preview-3d":
                qs = parse_qs(parsed.query)
                fit_id = (qs.get("fit_id") or [""])[0]
                self._send_json(200, load_latest_preview_3d(repo_root, fit_id=fit_id))
                return
            if path == "/api/avatar.glb":
                glb_p = find_latest_glb(repo_root)
                if glb_p is None:
                    self._send_json(404, {"error": "glb not found"})
                    return
                self._stream_file(glb_p, "model/gltf-binary")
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
                self._stream_file(target, ctype or "application/octet-stream")
                return

            self._send_json(404, {"error": "not found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/upload":
                try:
                    raw_name = unquote(self.headers.get("X-Filename") or "upload.mp4")
                    safe_name = _sanitize_filename(raw_name)
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0 or length > _MAX_UPLOAD_BYTES:
                        self._send_json(400, {"ok": False, "detail": f"Neplatná velikost souboru ({length} B)"})
                        return
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    dest = raw_dir / safe_name
                    tmp = raw_dir / f".{safe_name}.{uuid.uuid4().hex[:8]}.part"
                    rem = length
                    try:
                        with tmp.open("wb") as f:
                            while rem > 0:
                                chunk = self.rfile.read(min(rem, 1024 * 1024))
                                if not chunk:
                                    break
                                f.write(chunk)
                                rem -= len(chunk)
                        if rem != 0:
                            tmp.unlink(missing_ok=True)
                            self._send_json(400, {
                                "ok": False,
                                "detail": f"Přerušené nahrávání (chybí {rem} B z {length} B)",
                            })
                            return
                        tmp.replace(dest)
                    except Exception:
                        tmp.unlink(missing_ok=True)
                        raise
                    self._send_json(200, {
                        "ok": True,
                        "name": safe_name,
                        "path": str(dest.resolve()),
                        "size_mb": round(dest.stat().st_size / (1024.0 * 1024.0), 2),
                    })
                except Exception as exc:
                    self._send_json(400, {"ok": False, "detail": str(exc)})
                return

            if parsed.path == "/api/workflow/run":
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    steps = list(body.get("steps") or list(VALID_STEPS))
                    raw_av = str(body.get("avatar") or "")
                    safe_av = _sanitize_avatar_param(raw_av) if raw_av else ""
                    job = job_mgr.start_pipeline(
                        steps=steps,
                        video_path=str(body.get("video_path") or ""),
                        arrays_path=str(body.get("arrays_path") or ""),
                        meta_dir=str(body.get("meta_dir") or ""),
                        max_frames=int(body.get("max_frames") or 90),
                        avatar=safe_av,
                    )
                    self._send_json(200, {"ok": True, "job": job.to_dict()})
                except RuntimeError as exc:
                    self._send_json(409, {"ok": False, "detail": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "detail": str(exc)})
                return

            if parsed.path == "/api/jobs/cancel":
                cancelled = job_mgr.cancel_active()
                self._send_json(200, {"ok": True, "cancelled": cancelled})
                return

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
            if action in ("export-glb", "infer-nn", "motion-metrics"):
                if job_mgr.active_job is not None:
                    self._send_json(409, {
                        "ok": False,
                        "detail": "Jiná úloha workflow už běží — počkej na dokončení nebo ji zruš.",
                    })
                    return
                av = _sanitize_avatar_param(params.get("avatar"))
                env = _subprocess_env(repo_root)

                if action == "export-glb":
                    graft = bool(params.get("graft_head", True))
                    out_name = f"avatar_{av}_{'grafted' if graft else 'body'}.glb"
                    out_p = ed_root / "exports" / out_name
                    cmd = [
                        sys.executable, "-m", "avatar_one.sdk.workflow", "export-glb",
                        "--avatar", av, "--out", str(out_p),
                    ]
                    if graft:
                        cmd.append("--graft-head")
                    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=90)
                    if res.returncode == 0:
                        self._send_json(200, {"ok": True, "detail": out_name, "file": str(out_p)})
                    else:
                        self._send_json(500, {"ok": False, "detail": (res.stderr or res.stdout)[-300:]})
                    return

                arrays_p = _pick_default_arrays(repo_root, str(params.get("arrays") or ""))
                if action == "infer-nn":
                    refine_n = max(0, min(int(params.get("refine", 10)), 80))
                    out_p = ed_root / "preview_frames.json"
                    cmd = [
                        sys.executable, "-m", "avatar_one.sdk.workflow", "infer-nn",
                        "--refine", str(refine_n), "--avatar", av, "--no-live-preview", "--out", str(out_p),
                    ]
                    if arrays_p:
                        cmd += ["--arrays", arrays_p]
                    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=180)
                    if res.returncode == 0:
                        self._send_json(200, {"ok": True, "detail": f"FitNet náhled ({out_p.name})", "file": str(out_p)})
                    else:
                        self._send_json(500, {"ok": False, "detail": (res.stderr or res.stdout)[-300:]})
                    return

                out_m = ed_root / "motion_metrics.json"
                mode_m = "existing" if bool(params.get("existing", False)) else "infer"
                refine_m = max(0, min(int(params.get("refine_steps", 10)), 80))
                cmd = [
                    sys.executable, "-m", "avatar_one.sdk.workflow", "motion-metrics",
                    "--mode", mode_m, "--refine-steps", str(refine_m), "--out", str(out_m),
                ]
                if arrays_p:
                    cmd += ["--arrays", arrays_p]
                res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=180)
                if res.returncode == 0:
                    self._send_json(200, {"ok": True, "detail": f"Metriky uloženy ({out_m.name})", "file": str(out_m)})
                else:
                    self._send_json(500, {"ok": False, "detail": (res.stderr or res.stdout)[-300:]})
                return

            self._send_json(400, {"ok": False, "detail": f"neznámá akce: {action}"})

    return StudioHandler


def create_server(host: str = "127.0.0.1", port: int = 8766, repo_root: pathlib.Path | None = None) -> ThreadingHTTPServer:
    root = (repo_root or REPO_ROOT).resolve()
    mgr = JobManager(root)
    srv = ThreadingHTTPServer((host, int(port)), _make_handler(root, mgr))
    srv.job_manager = mgr  # type: ignore[attr-defined]
    return srv
