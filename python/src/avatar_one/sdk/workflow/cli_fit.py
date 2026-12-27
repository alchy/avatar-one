"""Tenký CLI adaptér L5 pro fit pohybu, fit těla a UV bake těla (`avatar_one.sdk.workflow`)."""

from __future__ import annotations

import pathlib
import sys

from avatar_one.sdk.core.paths import REPO_ROOT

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


def _cmd_fit_motion(args) -> int:
    from avatar_one.sdk.workflow.services.fit_service import FitMotionConfig, run_fit_motion

    cfg = FitMotionConfig(
        arrays=getattr(args, "arrays", "") or None,
        warm_start=getattr(args, "warm_start", "") or None,
        fit_proportions=bool(getattr(args, "fit_proportions", False)),
        max_iters=int(getattr(args, "max_iters", 15)),
        max_tilt_rate=float(getattr(args, "max_tilt_rate", 20.0)),
        auto_tilt_rate=not bool(getattr(args, "no_auto_tilt_rate", False)),
        in_place=bool(getattr(args, "in_place", False)),
        enable_physics=not bool(getattr(args, "no_physics", False)),
        enable_preview=not bool(getattr(args, "no_preview", False)),
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_fit_motion(cfg).exit_code


def _cmd_fit_body(args) -> int:
    from avatar_one.sdk.workflow.services.fit_service import FitBodyConfig, run_fit_body

    cfg = FitBodyConfig(
        arrays=getattr(args, "arrays", "") or None,
        avatar_id=getattr(args, "avatar_id", "") or "",
        out_dir=getattr(args, "out_dir", "") or None,
        repo=_get_repo(),
    )
    return run_fit_body(cfg).exit_code


def _cmd_bake_body(args) -> int:
    from avatar_one.sdk.workflow.services.fit_service import BakeBodyConfig, run_bake_body

    cfg = BakeBodyConfig(
        arrays=getattr(args, "arrays", "") or None,
        video=getattr(args, "video", "") or None,
        resolution=int(getattr(args, "resolution", 1024)),
        views=int(getattr(args, "views", 14)),
        avatar_id=getattr(args, "avatar_id", "") or "",
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_bake_body(cfg).exit_code
