"""Veřejná fasáda časoprostorového řešiče fitu pohybu (`spacetime/1`, implementace v `spacetime_stages/`)."""

from __future__ import annotations

from avatar_one.sdk.body.kinematic_model import (
    KinematicModel,
    _mat_to_rotvec_batch,
    _rodrigues_batch,
    _rotvec_to_mat_batch,
    _so3_left_update,
)
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose
from avatar_one.sdk.core.species import Template

from .spacetime_stages import (
    LEG_NAMES,
    PROP_GROUPS,
    FrameSDF,
    MocapPrior,
    ResidualContext,
    SpaceTimeConfig,
    _anatomy_residuals_and_jac,
    _huber_weights,
    _mirror_arm_pose,
    _sample_flow,
    _scales_to_template_dict,
    _seg_closest_points,
    _swap_leg_kp,
    assemble_normal_equations,
    build_sparse_H,
    capsule_rim_points,
    compute_optical_flow,
    optimize_clip_proportions,
    project_with_jacobian,
    solve_spacetime,
    viterbi_disambiguate,
)

__all__ = [
    "Camera",
    "FrameSDF",
    "KinematicModel",
    "LEG_NAMES",
    "MocapPrior",
    "PROP_GROUPS",
    "Pose",
    "ResidualContext",
    "SpaceTimeConfig",
    "Template",
    "_anatomy_residuals_and_jac",
    "_huber_weights",
    "_mat_to_rotvec_batch",
    "_mirror_arm_pose",
    "_rodrigues_batch",
    "_rotvec_to_mat_batch",
    "_sample_flow",
    "_scales_to_template_dict",
    "_seg_closest_points",
    "_so3_left_update",
    "_swap_leg_kp",
    "assemble_normal_equations",
    "build_sparse_H",
    "capsule_rim_points",
    "compute_optical_flow",
    "optimize_clip_proportions",
    "project_with_jacobian",
    "solve_spacetime",
    "viterbi_disambiguate",
]
