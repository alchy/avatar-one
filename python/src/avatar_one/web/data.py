"""Live data collector for the avatar-one presentation web studio."""

from __future__ import annotations

import json
import pathlib
import subprocess
import threading
import time

from avatar_one.sdk import VERSION

_GIT_TTL_SECONDS = 30.0
_GIT_CACHE_LOCK = threading.Lock()
_GIT_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


def _git_short_info(repo_root: pathlib.Path) -> dict[str, str]:
    key = str(repo_root.resolve())
    now = time.monotonic()
    with _GIT_CACHE_LOCK:
        cached = _GIT_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _GIT_TTL_SECONDS:
            return dict(cached[1])
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "log", "-1", "--format=%h%n%D%n%s"],
            capture_output=True, text=True, timeout=3,
        )
        branch = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        lines = proc.stdout.splitlines()
        sha = lines[0].strip() if len(lines) >= 1 else ""
        msg = lines[2].strip() if len(lines) >= 3 else ""
        info = {"sha": sha or "unknown", "branch": branch or "main", "subject": msg}
    except Exception:
        info = {"sha": "unknown", "branch": "main", "subject": ""}
    with _GIT_CACHE_LOCK:
        _GIT_CACHE[key] = (now, info)
    return dict(info)


def _read_json(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def collect_clips(repo_root: pathlib.Path) -> dict:
    ed = repo_root / "data" / "derived" / "editor"
    idx = _read_json(ed / "clips_index.json")
    clips = idx.get("clips") or []
    cats: dict[str, int] = {}
    for c in clips:
        cat = str(c.get("category") or "other")
        cats[cat] = cats.get(cat, 0) + 1
    return {
        "count": len(clips),
        "categories": cats,
        "clips": clips,
    }


def collect_status(repo_root: pathlib.Path) -> dict:
    """Gather current project metrics, media galleries, exports, and clips for the web UI."""
    ed = repo_root / "data" / "derived" / "editor"
    pf = _read_json(ed / "preview_frames.json")
    hf = _read_json(ed / "head_fit_summary.json")
    mm = _read_json(ed / "motion_metrics.json")
    clips_info = collect_clips(repo_root)

    media_specs = [
        ("studio_gl", "OpenGL 3D UV Studio", "shot_live_studio_gl.png", "studio"),
        ("studio_compare", "1:1 Srovnání s videem", "shot_live_compare.png", "motion"),
        ("walkmap", "0-Collision + Mapa chůze", "shot_gl_0coll_walkmap.png", "motion"),
        ("neural_gl", "MotionControlNet (0 mm kolize)", "shot_neural_trained_gl.png", "motion"),
        ("head_render", "3D Hlava (Front + 3/4 Profile)", "head_render.png", "head"),
        ("head_uv", "Direct Multi-View UV Atlas hlavy", "head_texture.png", "head"),
        ("head_studio", "Editor 3. Head & Mimic", "shot_live_head.png", "head"),
        ("body_uv", "Aktivní 3D UV textura těla", "body_texture_uv.png", "avatar"),
    ]
    media: dict[str, dict] = {}
    for key, title, fname, group in media_specs:
        fp = ed / fname
        if fp.is_file():
            st = fp.stat()
            media[key] = {
                "key": key,
                "title": title,
                "group": group,
                "file": fname,
                "url": f"/media/{fname}?v={int(st.st_mtime)}",
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": int(st.st_mtime),
            }

    avatars: list[dict] = []
    av_dir = ed / "avatars"
    if av_dir.is_dir():
        for fp in sorted(av_dir.glob("avatar_*.png")):
            st = fp.stat()
            avatars.append({
                "id": fp.stem.replace("avatar_", ""),
                "name": fp.stem,
                "url": f"/media/avatars/{fp.name}?v={int(st.st_mtime)}",
                "size_kb": round(st.st_size / 1024.0, 1),
            })

    exports: list[dict] = []
    exp_dir = ed / "exports"
    if exp_dir.is_dir():
        for fp in sorted(exp_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if fp.is_file() and fp.suffix.lower() in (".glb", ".mp4", ".png", ".json"):
                st = fp.stat()
                exports.append({
                    "name": fp.name,
                    "ext": fp.suffix.lower().lstrip("."),
                    "url": f"/media/exports/{fp.name}?v={int(st.st_mtime)}",
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": int(st.st_mtime),
                })

    mm_vals = mm.get("metrics") if isinstance(mm.get("metrics"), dict) else {}
    return {
        "schema": "avatar-one-web-status/1",
        "ts": int(time.time()),
        "version": VERSION,
        "git": _git_short_info(repo_root),
        "motion": {
            "label": pf.get("label") or mm.get("clip") or "—",
            "solver": pf.get("solver") or mm.get("solver") or "spacetime/1",
            "n_frames": int(pf.get("n_frames") or mm_vals.get("n_frames") or 0),
            "iou_pct": pf.get("iou_pct") if pf.get("iou_pct") is not None else (round(100.0 * float(mm_vals["iou"]), 1) if "iou" in mm_vals else None),
            "kp_err_px": pf.get("kp_err_px"),
            "collision_mm": pf.get("collision_mm"),
            "footprint_err_mm": pf.get("footprint_err_mm"),
            "foot_slip_mm": pf.get("foot_slip_mm"),
            "kroky_n": mm_vals.get("kroky_n"),
            "ryv_ms3": mm_vals.get("ryv_ms3"),
        },
        "head": {
            "subject": hf.get("subject") or "—",
            "holdout_lm_px": hf.get("holdout_lm_px"),
            "fit_lm_px": (hf.get("fit_after") or {}).get("landmark_mean_px"),
            "flips": hf.get("flips", 0),
            "bake_coverage_pct": hf.get("bake_coverage_pct"),
            "n_views": hf.get("n_views") or hf.get("views_selected") or 0,
            "yaw_range_deg": hf.get("yaw_range_deg") or [],
        },
        "clips_summary": {
            "count": clips_info["count"],
            "categories": clips_info["categories"],
        },
        "media": media,
        "avatars": avatars,
        "exports": exports,
    }
