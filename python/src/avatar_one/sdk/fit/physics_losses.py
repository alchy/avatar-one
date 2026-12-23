"""Fyzikální ztrátové funkce — zpětně kompatibilní fasáda nad `sdk.physics.losses` a `sdk.fit.physics_refine`."""

from __future__ import annotations

from avatar_one.sdk.fit.physics_refine import (
    fit_adaptive_3d_joint_splines,
    refine_clip_physics,
    smooth_clip_3d_joint_splines,
)
from avatar_one.sdk.physics.losses import (
    CAPSULE_SPECS,
    COLLISION_PAIRS,
    _PAIR_TOLERANCE_M,
    _ep_np,
    _ep_torch,
    _pair_tol_m,
    _resolve_capsule_indices,
    _resolve_endpoint,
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
    "_PAIR_TOLERANCE_M",
    "_pair_tol_m",
    "_resolve_endpoint",
    "_resolve_capsule_indices",
    "_ep_np",
    "_ep_torch",
    "segment_distance_np",
    "capsule_self_collision_np",
    "capsule_self_collision_residuals_np",
    "extract_footprints_and_loss_np",
    "segment_distance_torch",
    "capsule_self_collision_torch",
    "arm_torso_lateral_repulsion_torch",
    "weighted_wrist_instability_loss_torch",
    "footprint_map_loss_torch",
    "standing_knee_ankle_loss_torch",
    "head_feet_pelvis_shoulder_coupling_loss_torch",
    "compute_grid_pixel_flow_stillness",
    "still_flow_freeze_and_overlay_loss_torch",
    "gravity_floor_projection_loss_torch",
    "com_lateral_centering_loss_torch",
    "root_rotation_and_pelvis_smoothness_loss_torch",
    "compute_dis_flow_at_joints",
    "dis_flow_joint_consistency_loss_torch",
    "compute_3d_posture_diagnostics",
    "compute_joint_silhouette_dynamics",
    "fit_adaptive_3d_joint_splines",
    "smooth_clip_3d_joint_splines",
    "refine_clip_physics",
]
if torch is not None:
    __all__.append("SinCosKinCouplingNet")
