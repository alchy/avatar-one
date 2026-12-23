"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.physics.capsules` a `footprints`."""

from __future__ import annotations

from avatar_one.sdk.physics.capsules import (  # noqa: F401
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
    segment_distance_np,
    segment_distance_torch,
    torch,
)
from avatar_one.sdk.physics.footprints import (  # noqa: F401
    extract_footprints_and_loss_np,
    footprint_map_loss_torch,
    weighted_wrist_instability_loss_torch,
)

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
]
