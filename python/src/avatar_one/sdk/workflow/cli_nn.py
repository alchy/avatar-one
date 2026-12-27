"""Tenký CLI adaptér L5 pro trénink/inferenci FitNet, MotionControlNet a svalové RL."""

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


def _cmd_train_nn(args) -> int:
    from avatar_one.sdk.workflow.services.nn_service import TrainNnConfig, run_train_nn

    cfg = TrainNnConfig(
        arrays=tuple(getattr(args, "arrays", None) or ()),
        use_all=bool(getattr(args, "all", False)),
        no_replay=bool(getattr(args, "no_replay", False)),
        scratch=bool(getattr(args, "scratch", False)),
        steps=int(getattr(args, "steps", 20)),
        lr=float(getattr(args, "lr", 3e-4)),
        ckpt_in=getattr(args, "ckpt_in", "") or None,
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_train_nn(cfg).exit_code


def _cmd_infer_nn(args) -> int:
    from avatar_one.sdk.workflow.services.nn_service import InferNnConfig, run_infer_nn

    cfg = InferNnConfig(
        arrays=getattr(args, "arrays", "") or None,
        video=getattr(args, "video", "") or None,
        body_shape=getattr(args, "body_shape", "") or None,
        ckpt=getattr(args, "ckpt", "") or None,
        refine=int(getattr(args, "refine", 35)),
        out=getattr(args, "out", "") or None,
        progress_every=int(getattr(args, "progress_every", 2) or 2),
        live_preview=not bool(getattr(args, "no_live_preview", False)),
        repo=_get_repo(),
    )
    return run_infer_nn(cfg).exit_code


def _cmd_gen_motion(args) -> int:
    from avatar_one.sdk.workflow.services.nn_service import GenMotionConfig, run_gen_motion

    cfg = GenMotionConfig(
        ckpt=getattr(args, "ckpt", "") or None,
        train_arrays=tuple(getattr(args, "train_arrays", None) or ()),
        train_all=bool(getattr(args, "train_all", False)),
        scratch=bool(getattr(args, "scratch", False)),
        train_steps=int(getattr(args, "train_steps", 120)),
        walk_speed=float(getattr(args, "walk_speed", 0.9)),
        turn_rate=float(getattr(args, "turn_rate", 0.0)),
        arm_l=float(getattr(args, "arm_l", 0.0)),
        arm_r=float(getattr(args, "arm_r", 0.0)),
        frames=int(getattr(args, "frames", 60)),
        fps=float(getattr(args, "fps", 30.0)),
        polish=int(getattr(args, "polish", 15)),
        avatar=getattr(args, "avatar", "") or "",
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_gen_motion(cfg).exit_code


def _cmd_train_muscle_rl(args) -> int:
    from avatar_one.sdk.workflow.services.nn_service import TrainMuscleRlConfig, run_train_muscle_rl

    cfg = TrainMuscleRlConfig(
        arrays=getattr(args, "arrays", "") or "",
        episodes=int(getattr(args, "episodes", 80)),
        steps=int(getattr(args, "steps", 120)),
        lr=float(getattr(args, "lr", 8e-3)),
        out=getattr(args, "out", "") or None,
        repo=_get_repo(),
    )
    return run_train_muscle_rl(cfg).exit_code
