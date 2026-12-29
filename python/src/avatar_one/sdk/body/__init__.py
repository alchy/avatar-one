"""Vrstva L1 `avatar_one.sdk.body`: kostra + FK (`Kin`, `KinematicModel`), DQS `Mesh`, konstanty a assety těla."""

from __future__ import annotations

from avatar_one.sdk.core.body_assets import (
    find_base_rig,
    find_body_rig,
    find_final_body_meshes,
    find_final_body_rig,
    is_final_body_rig,
)
from avatar_one.sdk.body.constants import BODY, BODY_SEG, BONES, BONE_SEG
from avatar_one.sdk.body.kin import DEFAULT_TEMPLATE, Kin, rot6d_to_R, rotvec_to_R
from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.body.mesh import (
    BodyShapeFit,
    Mesh,
    N_COARSE,
    N_SIL_SLICES,
    SECTIONS,
    dqs,
    fit_body_shape_to_silhouette,
    prepare_silhouette,
    rim_weight,
    silhouette_frame_loss,
)

__all__ = [
    "BODY",
    "BODY_SEG",
    "BONES",
    "BONE_SEG",
    "BodyShapeFit",
    "DEFAULT_TEMPLATE",
    "Kin",
    "KinematicModel",
    "Mesh",
    "N_COARSE",
    "N_SIL_SLICES",
    "SECTIONS",
    "dqs",
    "find_base_rig",
    "find_body_rig",
    "find_final_body_meshes",
    "find_final_body_rig",
    "fit_body_shape_to_silhouette",
    "is_final_body_rig",
    "prepare_silhouette",
    "rim_weight",
    "rot6d_to_R",
    "rotvec_to_R",
    "silhouette_frame_loss",
]
