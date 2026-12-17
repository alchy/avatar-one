"""Per-subject AvatarProject directory and metadata management.

Each subject lives in an isolated directory under ``<repo>/data/avatars/<avatar_id>/``:

    data/avatars/<avatar_id>/
        project.json
        body/
            shape.json
            texture_uv.png
            texture_uv_bump.png
        head/
            deformed.npz
            texture_uv.png
            texture_uv_bump.png
            render.png
            fit_summary.json
        exports/
            <avatar_id>.glb

This prevents any cross-subject leakage of fitted body shapes, head meshes, or
baked textures between subjects.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import pathlib
import re
from typing import Any


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_ID_LEN = 64


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sanitize_avatar_id(raw: str) -> str:
    """Sanitize a raw subject identifier into a filesystem-safe avatar_id.

    Strips path separators and unsafe characters, collapses runs into ``_``,
    and raises ``ValueError`` if no alphanumeric character remains.
    """
    if not isinstance(raw, str):
        raise ValueError("avatar_id must be a string")
    cleaned = _SAFE_ID_RE.sub("_", raw.strip()).strip("_-")
    if len(cleaned) > _MAX_ID_LEN:
        cleaned = cleaned[:_MAX_ID_LEN].rstrip("_-")
    if not cleaned or not any(ch.isalnum() for ch in cleaned):
        raise ValueError(f"Invalid avatar_id: {raw!r}")
    return cleaned


@dataclass
class AvatarProject:
    """Isolated per-subject workspace under ``<repo>/data/avatars/<avatar_id>/``."""

    avatar_id: str
    root_dir: pathlib.Path

    @property
    def project_json_path(self) -> pathlib.Path:
        return self.root_dir / "project.json"

    @property
    def body_dir(self) -> pathlib.Path:
        return self.root_dir / "body"

    @property
    def body_shape_path(self) -> pathlib.Path:
        return self.body_dir / "shape.json"

    @property
    def body_texture_path(self) -> pathlib.Path:
        return self.body_dir / "texture_uv.png"

    @property
    def body_bump_path(self) -> pathlib.Path:
        return self.body_dir / "texture_uv_bump.png"

    @property
    def head_dir(self) -> pathlib.Path:
        return self.root_dir / "head"

    @property
    def head_deformed_path(self) -> pathlib.Path:
        return self.head_dir / "deformed.npz"

    @property
    def head_texture_path(self) -> pathlib.Path:
        return self.head_dir / "texture_uv.png"

    @property
    def head_bump_path(self) -> pathlib.Path:
        return self.head_dir / "texture_uv_bump.png"

    @property
    def head_render_path(self) -> pathlib.Path:
        return self.head_dir / "render.png"

    @property
    def head_fit_summary_path(self) -> pathlib.Path:
        return self.head_dir / "fit_summary.json"

    @property
    def exports_dir(self) -> pathlib.Path:
        return self.root_dir / "exports"

    @property
    def glb_path(self) -> pathlib.Path:
        return self.exports_dir / f"{self.avatar_id}.glb"

    def ensure_dirs(self) -> None:
        """Create the project directory tree if it does not already exist."""
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.body_dir.mkdir(parents=True, exist_ok=True)
        self.head_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def _default_meta(self) -> dict[str, Any]:
        now = _utc_now_iso()
        return {
            "avatar_id": self.avatar_id,
            "created_at": now,
            "updated_at": now,
            "source_videos": [],
            "stage_status": {},
            "metrics": {},
        }

    def load_meta(self) -> dict[str, Any]:
        """Load metadata from ``project.json`` (or return a fresh default dict)."""
        if self.project_json_path.is_file():
            try:
                data = json.loads(self.project_json_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    meta = self._default_meta()
                    meta.update(data)
                    meta["avatar_id"] = self.avatar_id
                    if not isinstance(meta.get("source_videos"), list):
                        meta["source_videos"] = []
                    if not isinstance(meta.get("stage_status"), dict):
                        meta["stage_status"] = {}
                    if not isinstance(meta.get("metrics"), dict):
                        meta["metrics"] = {}
                    return meta
            except Exception:
                pass
        return self._default_meta()

    def save_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        """Atomically persist metadata to ``project.json``."""
        self.root_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(meta)
        meta["avatar_id"] = self.avatar_id
        meta["updated_at"] = _utc_now_iso()
        if "created_at" not in meta or not meta["created_at"]:
            meta["created_at"] = meta["updated_at"]
        tmp_path = self.project_json_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.project_json_path)
        return meta

    def update_stage(
        self,
        stage: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        source_video: str | pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """Record stage status and optional metrics/source video in ``project.json``."""
        meta = self.load_meta()
        meta["stage_status"][str(stage)] = str(status)
        if metrics is not None:
            meta["metrics"][str(stage)] = dict(metrics)
        if source_video:
            v_str = str(source_video)
            if v_str not in meta["source_videos"]:
                meta["source_videos"].append(v_str)
        return self.save_meta(meta)

    def load_body_shape(self) -> tuple[Any, Any]:
        """Load ``(bone_vec, girth_vec)`` strictly from this project's ``body/shape.json``.

        Never falls back to global editor directories or other subjects.
        """
        if not self.body_shape_path.is_file():
            return None, None
        try:
            import numpy as np

            bs = json.loads(self.body_shape_path.read_text(encoding="utf-8"))
            bv = bs.get("bone_vec")
            gv = bs.get("girth_vec")
            if bv is not None and gv is not None:
                return np.asarray(bv, dtype=np.float32), np.asarray(gv, dtype=np.float32)
        except Exception:
            pass
        return None, None

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of metadata and present artifacts."""
        meta = self.load_meta()
        return {
            **meta,
            "root_dir": str(self.root_dir),
            "artifacts": {
                "body_shape": self.body_shape_path.is_file(),
                "body_texture": self.body_texture_path.is_file(),
                "body_bump": self.body_bump_path.is_file(),
                "head_deformed": self.head_deformed_path.is_file(),
                "head_texture": self.head_texture_path.is_file(),
                "head_bump": self.head_bump_path.is_file(),
                "head_render": self.head_render_path.is_file(),
                "head_fit_summary": self.head_fit_summary_path.is_file(),
                "glb": self.glb_path.is_file(),
            },
        }


def get_project(repo_root: pathlib.Path, avatar_id: str) -> AvatarProject:
    """Return (and initialize if needed) the ``AvatarProject`` for ``avatar_id``."""
    clean_id = sanitize_avatar_id(avatar_id)
    root_dir = pathlib.Path(repo_root) / "data" / "avatars" / clean_id
    proj = AvatarProject(avatar_id=clean_id, root_dir=root_dir)
    proj.ensure_dirs()
    if not proj.project_json_path.is_file():
        proj.save_meta(proj._default_meta())
    return proj


def list_projects(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """List all avatar projects found under ``<repo_root>/data/avatars/``."""
    avatars_dir = pathlib.Path(repo_root) / "data" / "avatars"
    if not avatars_dir.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for entry in sorted(avatars_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        if not (entry / "project.json").is_file():
            continue
        proj = AvatarProject(avatar_id=entry.name, root_dir=entry)
        results.append(proj.summary())
    return results
