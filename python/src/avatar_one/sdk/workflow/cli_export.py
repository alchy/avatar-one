"""Tenký CLI adaptér L5 pro import videa a export `.glb` / `.mp4` (`avatar_one.sdk.workflow`)."""

from __future__ import annotations

import pathlib
import sys

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow.cli_fit import _cmd_bake_body  # noqa: F401
from avatar_one.sdk.workflow.cli_nn import _cmd_gen_motion  # noqa: F401
from avatar_one.sdk.workflow.cli_runtime import _cmd_demo_tour  # noqa: F401

_DEFAULT_REPO = REPO_ROOT
REPO = _DEFAULT_REPO


def _get_repo() -> pathlib.Path:
    if REPO != _DEFAULT_REPO:
        return REPO
    main_mod = sys.modules.get("avatar_one.sdk.workflow.__main__")
    if main_mod is not None:
        main_repo = getattr(main_mod, "REPO", None)
        if main_repo is not None and main_repo != _DEFAULT_REPO:
            return main_repo
    return REPO


def _cmd_import_video(args) -> int:
    from avatar_one.sdk.workflow.services.export_service import ImportVideoConfig, run_import_video

    cfg = ImportVideoConfig(
        video=getattr(args, "video", "") or "",
        extract=bool(getattr(args, "extract", False)),
        start_frame=int(getattr(args, "start_frame", 0)),
        max_frames=int(getattr(args, "max_frames", 90)),
        stride=int(getattr(args, "stride", 1)),
        fov_deg=float(getattr(args, "fov", 0.0) or 0.0),
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_import_video(cfg).exit_code


def _cmd_export_glb(args) -> int:
    from avatar_one.sdk.workflow.services.export_service import ExportGlbConfig, run_export_glb

    cfg = ExportGlbConfig(
        avatar=getattr(args, "avatar", "") or "",
        shape=getattr(args, "shape", "") or None,
        head_npz=getattr(args, "head_npz", "") or None,
        head_texture=getattr(args, "head_texture", "") or None,
        graft_head=bool(getattr(args, "graft_head", False)),
        no_graft=bool(getattr(args, "no_graft", False)),
        avatar_id=getattr(args, "avatar_id", "") or "",
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_export_glb(cfg).exit_code


def _cmd_export_video(args) -> int:
    from avatar_one.sdk.workflow.services.export_service import ExportVideoConfig, run_export_video

    cfg = ExportVideoConfig(
        arrays=getattr(args, "arrays", "") or None,
        avatar=str(getattr(args, "avatar", "") or ""),
        mode=str(getattr(args, "mode", "studio") or "studio"),
        yaw=float(getattr(args, "yaw", 0.0) or 0.0),
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_export_video(cfg).exit_code
