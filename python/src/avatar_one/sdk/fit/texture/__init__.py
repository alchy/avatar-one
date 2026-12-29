"""Direct multi-view UV texture baking from calibrated video frames."""

from __future__ import annotations

from avatar_one.sdk.head.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    bake_head_texture_direct,
)

from .body_bake_stages.uv_atlas import generate_body_normal_map
from .delight import delight_baked_albedo, synthesize_multiscale_detail_maps

__all__ = [
    "DirectBakeResult",
    "TextureViewFrame",
    "bake_head_texture_direct",
    "delight_baked_albedo",
    "generate_body_normal_map",
    "synthesize_multiscale_detail_maps",
]
