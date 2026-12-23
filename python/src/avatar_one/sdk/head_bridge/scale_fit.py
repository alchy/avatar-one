"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.head.scale_fit`."""

from __future__ import annotations

from avatar_one.sdk.head.scale_fit import (
    DEFAULT_HEAD_SCALE_CORRECTION,
    HeadScaleReport,
    _signed_distance_transform,
    compute_volume_prior_scale,
    estimate_head_scale_from_video,
    find_gt_masks_for_arrays,
)

__all__ = [
    "DEFAULT_HEAD_SCALE_CORRECTION",
    "HeadScaleReport",
    "compute_volume_prior_scale",
    "estimate_head_scale_from_video",
    "find_gt_masks_for_arrays",
]
