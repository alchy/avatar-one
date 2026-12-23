"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.head.pack_graft` a `avatar_one.sdk.head.meridian_fairing`."""

from __future__ import annotations

from avatar_one.sdk.head.meridian_fairing import (
    NeckFitParams,
    _fair_neck_by_vertex_normals,
    _remesh_and_smooth_neck_collar,
)
from avatar_one.sdk.head.pack_graft import (
    StitchedHeadResult,
    _count_flipped_triangles,
    _fourier_profile_eval,
    _fourier_profile_fit,
    estimate_head_ratio_from_masks,
    graft_head_pack_to_body,
    stitch_head_pack_to_body,
)

__all__ = [
    "NeckFitParams",
    "StitchedHeadResult",
    "estimate_head_ratio_from_masks",
    "graft_head_pack_to_body",
    "stitch_head_pack_to_body",
]
