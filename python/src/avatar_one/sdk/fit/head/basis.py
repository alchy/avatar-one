"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.head.basis`."""

from __future__ import annotations

from avatar_one.sdk.head.basis import (
    AnchorSpec,
    HeadDeformBasis,
    count_flipped_triangles,
    triangle_normals_unnorm,
    wendland_c2,
)

__all__ = [
    "AnchorSpec",
    "HeadDeformBasis",
    "count_flipped_triangles",
    "triangle_normals_unnorm",
    "wendland_c2",
]
