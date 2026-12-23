"""Modulární fáze IK a siluetového doladění výstupu FitNetu (`refine_stages`)."""

from __future__ import annotations

from avatar_one.sdk.nn.refine_stages.detections import (
    _estimate_full_hpx,
    _lower_body_visibility,
    clean_detections,
    solve_root_ls,
)
from avatar_one.sdk.nn.refine_stages.posture_priors import (
    _clamp_dpel,
    _morph_clean,
    _normalize_floor_n,
    _posture_prior_losses,
    _standing_floor_weight,
    _torso_twist_loss,
    _vertical_balance_loss,
)
from avatar_one.sdk.nn.refine_stages.segment import refine_segment
from avatar_one.sdk.nn.refine_stages.silhouette import refine_shape_silhouette

__all__ = [
    "_clamp_dpel",
    "_estimate_full_hpx",
    "_lower_body_visibility",
    "_morph_clean",
    "_normalize_floor_n",
    "_posture_prior_losses",
    "_standing_floor_weight",
    "_torso_twist_loss",
    "_vertical_balance_loss",
    "clean_detections",
    "refine_segment",
    "refine_shape_silhouette",
    "solve_root_ls",
]
