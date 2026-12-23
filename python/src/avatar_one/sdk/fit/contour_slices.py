"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.physics.contour_slices`."""

from __future__ import annotations

from avatar_one.sdk.physics.contour_slices import (  # noqa: F401
    PART_NAMES,
    SEGMENT_ESCAPE_ALPHA,
    SEGMENT_ESCAPE_WEIGHTS,
    _seg_name_to_part_id,
    compute_outer_distance_field,
    compute_signed_distance_field,
    exp_frame_aggregate,
    keypoint_part_indices,
    part_and_slice_contour_loss_torch,
    segment_contour_escape_loss_torch,
    skeleton_inside_margin_loss_torch,
    vertex_part_indices,
)

__all__ = [
    "PART_NAMES",
    "SEGMENT_ESCAPE_ALPHA",
    "SEGMENT_ESCAPE_WEIGHTS",
    "_seg_name_to_part_id",
    "compute_outer_distance_field",
    "compute_signed_distance_field",
    "exp_frame_aggregate",
    "keypoint_part_indices",
    "part_and_slice_contour_loss_torch",
    "segment_contour_escape_loss_torch",
    "skeleton_inside_margin_loss_torch",
    "vertex_part_indices",
]
