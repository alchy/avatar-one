"""Tenký CLI adaptér L5 `motion-metrics` (`avatar_one.sdk.workflow`)."""

from __future__ import annotations

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow.cli_helpers import get_workflow_repo
from avatar_one.sdk.workflow.services.metrics_service import (
    MotionMetricsConfig,
    _compute_dqs_vertices_for_clip,
    _load_cached_gt_masks_for_clip,
    _resolve_clip_floor_normal,
    run_motion_metrics,
)

REPO = REPO_ROOT


def _cmd_motion_metrics(args) -> int:
    cfg = MotionMetricsConfig(
        arrays=getattr(args, "arrays", "") or None,
        ckpt=getattr(args, "ckpt", "") or None,
        refine_steps=int(getattr(args, "refine_steps", 35)),
        silhouette_steps=int(getattr(args, "silhouette_steps", 0)),
        existing=bool(getattr(args, "existing", False)),
        mode=str(getattr(args, "mode", "infer") or "infer"),
        video=getattr(args, "video", "") or None,
        no_masks=bool(getattr(args, "no_masks", False)),
        out=getattr(args, "out", "") or None,
        repo=get_workflow_repo(REPO),
    )
    return run_motion_metrics(cfg).exit_code


__all__ = [
    "_cmd_motion_metrics",
    "_compute_dqs_vertices_for_clip",
    "_load_cached_gt_masks_for_clip",
    "_resolve_clip_floor_normal",
]
