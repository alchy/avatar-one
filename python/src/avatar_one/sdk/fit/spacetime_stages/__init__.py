"""Stupně časoprostorového řešiče `spacetime/1` (priory, Viterbi + proporce, rezidua, pásový LM solver)."""

from __future__ import annotations

from .priors import (
    FrameSDF,
    MocapPrior,
    SpaceTimeConfig,
    _anatomy_residuals_and_jac,
    _huber_weights,
    _sample_flow,
    _seg_closest_points,
    capsule_rim_points,
    compute_optical_flow,
    project_with_jacobian,
)
from .residuals import ResidualContext, assemble_normal_equations
from .solver import build_sparse_H, solve_spacetime
from .viterbi import (
    LEG_NAMES,
    PROP_GROUPS,
    _mirror_arm_pose,
    _scales_to_template_dict,
    _swap_leg_kp,
    optimize_clip_proportions,
    viterbi_disambiguate,
)

__all__ = [
    "FrameSDF",
    "LEG_NAMES",
    "MocapPrior",
    "PROP_GROUPS",
    "ResidualContext",
    "SpaceTimeConfig",
    "_anatomy_residuals_and_jac",
    "_huber_weights",
    "_mirror_arm_pose",
    "_sample_flow",
    "_scales_to_template_dict",
    "_seg_closest_points",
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
