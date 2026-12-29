"""Tenký CLI adaptér L5 pro 3D fit hlavy, expresní render a přišití krku (`avatar_one.sdk.workflow`)."""

from __future__ import annotations

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow.cli_helpers import get_workflow_repo

REPO = REPO_ROOT


def _cmd_fit_head(args) -> int:
    from avatar_one.sdk.workflow.services.head_service import FitHeadConfig, run_fit_head

    cfg = FitHeadConfig(
        meta_dir=getattr(args, "meta_dir", "") or None,
        video=getattr(args, "video", "") or None,
        template_mesh=getattr(args, "template_mesh", "") or None,
        max_views=int(getattr(args, "max_views", 8)),
        bake_res=int(getattr(args, "bake_res", 1024)),
        avatar_id=getattr(args, "avatar_id", "") or "",
        out_dir=getattr(args, "out_dir", "") or None,
        repo=get_workflow_repo(REPO),
    )
    return run_fit_head(cfg).exit_code


def _cmd_render_head(args) -> int:
    from avatar_one.sdk.workflow.services.head_service import RenderHeadConfig, run_render_head

    cfg = RenderHeadConfig(
        mesh=getattr(args, "mesh", "") or None,
        texture=getattr(args, "texture", "") or None,
        jaw_open=float(getattr(args, "jaw_open", 0.0)),
        smile=float(getattr(args, "smile", 0.15)),
        brow_raise=float(getattr(args, "brow_raise", 0.0)),
        blink=float(getattr(args, "blink", 0.0)),
        gaze_yaw=float(getattr(args, "gaze_yaw", 0.0)),
        gaze_pitch=float(getattr(args, "gaze_pitch", 0.0)),
        size=int(getattr(args, "size", 512)),
        out=getattr(args, "out", "") or None,
        repo=get_workflow_repo(REPO),
    )
    return run_render_head(cfg).exit_code


def _cmd_fit_head_stitch(args) -> int:
    from avatar_one.sdk.workflow.services.head_service import FitHeadStitchConfig, run_fit_head_stitch

    cfg = FitHeadStitchConfig(
        bank_dir=getattr(args, "bank_dir", "") or None,
        out_dir=getattr(args, "out_dir", "") or None,
        params_json=getattr(args, "params_json", "") or None,
        scale_override=float(getattr(args, "scale_override", 1.0)),
        neck_y_offset_mm=float(getattr(args, "neck_y_offset_mm", 0.0)),
        save_fitted=getattr(args, "save_fitted", "") or "",
        body_source=str(getattr(args, "body_source", "auto") or "auto"),
        repo=get_workflow_repo(REPO),
    )
    return run_fit_head_stitch(cfg).exit_code
