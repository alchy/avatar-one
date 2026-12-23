"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.body.mesh`."""

from __future__ import annotations

from avatar_one.sdk.body.mesh import *  # noqa: F401,F403
from avatar_one.sdk.body.mesh import (  # noqa: F401
    BodyShapeFit,
    Mesh,
    N_COARSE,
    N_SIL_SLICES,
    SECTIONS,
    _lookup_frame_item,
    _mat_to_quat,
    _qmul,
    _rasterize_spline,
    _resample_polyline,
    _sample_sdt,
    dqs,
    fit_body_shape_to_silhouette,
    prepare_silhouette,
    rim_weight,
    silhouette_frame_loss,
)

__all__ = [
    "BodyShapeFit",
    "Mesh",
    "N_COARSE",
    "N_SIL_SLICES",
    "SECTIONS",
    "dqs",
    "fit_body_shape_to_silhouette",
    "prepare_silhouette",
    "rim_weight",
    "silhouette_frame_loss",
]
