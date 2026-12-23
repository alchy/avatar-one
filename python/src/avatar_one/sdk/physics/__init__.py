"""Vrstva L2 `avatar_one.sdk.physics`: kolize kapslí, obrysové řezy, stopy chůze, rovnováha a DIS flow."""

from __future__ import annotations

from avatar_one.sdk.physics.contour_slices import (
    PART_NAMES,
    SEGMENT_ESCAPE_ALPHA,
    SEGMENT_ESCAPE_WEIGHTS,
    compute_outer_distance_field,
    compute_signed_distance_field,
    exp_frame_aggregate,
    keypoint_part_indices,
    part_and_slice_contour_loss_torch,
    segment_contour_escape_loss_torch,
    skeleton_inside_margin_loss_torch,
    vertex_part_indices,
)
from avatar_one.sdk.physics.losses import (
    CAPSULE_SPECS,
    COLLISION_PAIRS,
    arm_torso_lateral_repulsion_torch,
    capsule_self_collision_np,
    capsule_self_collision_residuals_np,
    capsule_self_collision_torch,
    com_lateral_centering_loss_torch,
    compute_3d_posture_diagnostics,
    compute_dis_flow_at_joints,
    compute_grid_pixel_flow_stillness,
    compute_joint_silhouette_dynamics,
    dis_flow_joint_consistency_loss_torch,
    extract_footprints_and_loss_np,
    footprint_map_loss_torch,
    gravity_floor_projection_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    root_rotation_and_pelvis_smoothness_loss_torch,
    segment_distance_np,
    segment_distance_torch,
    standing_knee_ankle_loss_torch,
    still_flow_freeze_and_overlay_loss_torch,
    torch,
    weighted_wrist_instability_loss_torch,
)

if torch is not None:
    from avatar_one.sdk.physics.losses import SinCosKinCouplingNet

__all__ = [
    "CAPSULE_SPECS",
    "COLLISION_PAIRS",
    "PART_NAMES",
    "SEGMENT_ESCAPE_ALPHA",
    "SEGMENT_ESCAPE_WEIGHTS",
    "arm_torso_lateral_repulsion_torch",
    "capsule_self_collision_np",
    "capsule_self_collision_residuals_np",
    "capsule_self_collision_torch",
    "com_lateral_centering_loss_torch",
    "compute_3d_posture_diagnostics",
    "compute_dis_flow_at_joints",
    "compute_grid_pixel_flow_stillness",
    "compute_joint_silhouette_dynamics",
    "compute_outer_distance_field",
    "compute_signed_distance_field",
    "dis_flow_joint_consistency_loss_torch",
    "exp_frame_aggregate",
    "extract_footprints_and_loss_np",
    "footprint_map_loss_torch",
    "gravity_floor_projection_loss_torch",
    "head_feet_pelvis_shoulder_coupling_loss_torch",
    "keypoint_part_indices",
    "part_and_slice_contour_loss_torch",
    "root_rotation_and_pelvis_smoothness_loss_torch",
    "segment_contour_escape_loss_torch",
    "segment_distance_np",
    "segment_distance_torch",
    "skeleton_inside_margin_loss_torch",
    "standing_knee_ankle_loss_torch",
    "still_flow_freeze_and_overlay_loss_torch",
    "vertex_part_indices",
    "weighted_wrist_instability_loss_torch",
]
if torch is not None:
    __all__.append("SinCosKinCouplingNet")
