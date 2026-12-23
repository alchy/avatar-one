"""Veřejná fasáda IK a siluetového doladění výstupu FitNetu (`avatar_one.sdk.nn.refine_stages`)."""

from __future__ import annotations

from avatar_one.sdk.body.kin import Kin, rotvec_to_R  # noqa: F401
from avatar_one.sdk.core.bspline import (  # noqa: F401
    _bspline_basis,
    _fit_ctrl,
    _smooth_1d_tridiag,
    _smooth_R_geodesic,
)
from avatar_one.sdk.nn.foot_turn_anchors import (  # noqa: F401
    YAW_ACC_LIM_DEG_S2,
    YAW_LIM_DEG_S,
    _detect_foot_2d_swing,
    _detect_foot_anchors,
    _pelvis_yaw_deg_and_rate,
    boost_swing_foot_weights,
    compute_depth_scale,
    resolve_floor_gate,
    yaw_rate_and_accel_loss,
)
from avatar_one.sdk.nn.refine_stages import (  # noqa: F401
    _clamp_dpel,
    _estimate_full_hpx,
    _lower_body_visibility,
    _morph_clean,
    _normalize_floor_n,
    _posture_prior_losses,
    _standing_floor_weight,
    _torso_twist_loss,
    _vertical_balance_loss,
    clean_detections,
    refine_segment,
    refine_shape_silhouette,
    solve_root_ls,
)
from avatar_one.sdk.nn.yaw_explore import YawExploreConfig, YawSplit  # noqa: F401
from avatar_one.sdk.perception.masks import complete_mask_missing_limbs  # noqa: F401

__all__ = [
    "clean_detections",
    "refine_segment",
    "refine_shape_silhouette",
    "solve_root_ls",
]
