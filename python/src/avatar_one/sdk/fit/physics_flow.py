"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.physics.flow` a `balance`."""

from __future__ import annotations

from avatar_one.sdk.physics.balance import (  # noqa: F401
    com_lateral_centering_loss_torch,
    compute_3d_posture_diagnostics,
    gravity_floor_projection_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    torch,
)
from avatar_one.sdk.physics.flow import (  # noqa: F401
    compute_dis_flow_at_joints,
    compute_grid_pixel_flow_stillness,
    compute_joint_silhouette_dynamics,
    dis_flow_joint_consistency_loss_torch,
    still_flow_freeze_and_overlay_loss_torch,
)

if torch is not None:
    from avatar_one.sdk.physics.balance import SinCosKinCouplingNet  # noqa: F401

__all__ = [
    "com_lateral_centering_loss_torch",
    "compute_3d_posture_diagnostics",
    "compute_dis_flow_at_joints",
    "compute_grid_pixel_flow_stillness",
    "compute_joint_silhouette_dynamics",
    "dis_flow_joint_consistency_loss_torch",
    "gravity_floor_projection_loss_torch",
    "head_feet_pelvis_shoulder_coupling_loss_torch",
    "still_flow_freeze_and_overlay_loss_torch",
]
if torch is not None:
    __all__.append("SinCosKinCouplingNet")
