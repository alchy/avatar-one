"""Clean multi-view 3D head shape fitting over shared HeadPoseTrack and C2 basis."""

from avatar_one.sdk.fit.head.basis import (
    AnchorSpec,
    HeadDeformBasis,
    count_flipped_triangles,
    wendland_c2,
)
from avatar_one.sdk.fit.head.multiview_lm import (
    HeadFitResult,
    HeadViewObservation,
    fit_head_multiview,
)

__all__ = [
    "AnchorSpec",
    "HeadDeformBasis",
    "HeadFitResult",
    "HeadViewObservation",
    "count_flipped_triangles",
    "fit_head_multiview",
    "wendland_c2",
]
