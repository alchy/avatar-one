"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.head.direct_bake`."""

from __future__ import annotations

from avatar_one.sdk.head.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    _bilinear_sample_rgb,
    _delight_sh1,
    _dilate_uv_padding,
    _pull_push_fill_rgb,
    _rasterize_cam_zbuf,
    _rasterize_uv_surface,
    _vertex_normals,
    bake_head_texture_direct,
)

__all__ = [
    "DirectBakeResult",
    "TextureViewFrame",
    "bake_head_texture_direct",
]
