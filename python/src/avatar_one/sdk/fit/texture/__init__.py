"""Direct multi-view UV texture baking from calibrated video frames."""

from __future__ import annotations

from avatar_one.sdk.head.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    bake_head_texture_direct,
)

__all__ = [
    "DirectBakeResult",
    "TextureViewFrame",
    "bake_head_texture_direct",
]
