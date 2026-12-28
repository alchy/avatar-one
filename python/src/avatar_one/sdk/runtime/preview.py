"""Veřejná fasáda exportu 2D/3D náhledu `ithaca-preview/1` (`avatar_one.sdk.runtime.preview_stages`)."""

from __future__ import annotations

import sys
import types

from avatar_one.sdk.body.kinematic_model import KinematicModel  # noqa: F401
from avatar_one.sdk.contracts import CLIPS_FORMAT as CLIP_INDEX_FORMAT, PREVIEW_FORMAT  # noqa: F401
from avatar_one.sdk.core.camera import Camera  # noqa: F401
from avatar_one.sdk.core.dqs_raster import _clip_poly_to_viewport, _rasterize_dqs_mesh  # noqa: F401
from avatar_one.sdk.core.kinematics import Pose, keypoint_positions  # noqa: F401
from avatar_one.sdk.core.motion import MotionClip  # noqa: F401
from avatar_one.sdk.core.paths import REPO_ROOT, find_video_for_meta  # noqa: F401
from avatar_one.sdk.core.species import Template  # noqa: F401
from avatar_one.sdk.runtime import preview_stages as _preview_stages
from avatar_one.sdk.runtime.preview_stages import (  # noqa: F401
    SKELETON_EDGE_NAMES,
    _PIPELINE_HASH_FILES,
    _compute_dqs_mesh,
    _find_base_rig,
    _find_body_rig,
    _find_video_for_meta,
    _render_video_overlays,
    _yaw_only_view_matrix,
    assets_hash as _assets_hash,
    compute_pipeline_fingerprint,
    diagnostics as _diagnostics,
    export_clip_preview,
    exporter as _exporter,
    render_2d3d as _render_2d3d,
    render_panels as _render_panels,
    resolve_body_shape,
    scan_available_clips,
    skeleton_edges,
)

__all__ = [
    "CLIP_INDEX_FORMAT",
    "PREVIEW_FORMAT",
    "SKELETON_EDGE_NAMES",
    "compute_pipeline_fingerprint",
    "export_clip_preview",
    "resolve_body_shape",
    "scan_available_clips",
    "skeleton_edges",
]

_STAGE_MODULES = (_preview_stages, _assets_hash, _render_2d3d, _render_panels, _diagnostics, _exporter)


class _PreviewFacade(types.ModuleType):
    """Přeposílá `setattr` / `monkeypatch.setattr` na podřízené moduly `preview_stages/`."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for mod in _STAGE_MODULES:
            if hasattr(mod, name):
                setattr(mod, name, value)


sys.modules[__name__].__class__ = _PreviewFacade
