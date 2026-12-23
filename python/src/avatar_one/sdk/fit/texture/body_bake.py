"""Veřejná fasáda zapékání UV textury 3D těla, 3D UV renderu a exportu `ITHM` v1 (`body_bake_stages/`)."""

from __future__ import annotations

import logging

from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import sanitize_body_shape
from avatar_one.sdk.fit.texture.bake_masks import bake_foreground_mask
from avatar_one.sdk.head.ithm import match_head_skin_to_body, write_ithm_v1
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv as _load_full_rig_and_uv

from .body_bake_stages import (
    BodyBakeResult,
    _aces_tonemap,
    _delight_bgr_sh1,
    _pull_push_fill,
    _rasterize_uv_atlas,
    _render_zbuffer_camera,
    bake_body_texture,
    export_preview_mesh_bin,
    generate_body_bump_map,
    render_textured_dqs_sequence,
)

_LOG = logging.getLogger(__name__)

__all__ = [
    "BodyBakeResult",
    "Camera",
    "Mesh",
    "MotionClip",
    "_LOG",
    "_aces_tonemap",
    "_delight_bgr_sh1",
    "_load_full_rig_and_uv",
    "_pull_push_fill",
    "_rasterize_uv_atlas",
    "_render_zbuffer_camera",
    "bake_body_texture",
    "bake_foreground_mask",
    "export_preview_mesh_bin",
    "generate_body_bump_map",
    "match_head_skin_to_body",
    "render_textured_dqs_sequence",
    "sanitize_body_shape",
    "write_ithm_v1",
]
