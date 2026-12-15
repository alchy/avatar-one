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
from avatar_one.sdk.fit.head.turnaround_fit import (
    TurnaroundClipData,
    build_default_head_basis,
    load_turnaround_clip,
    run_turnaround_head_fit_and_bake,
)

__all__ = [
    "AnchorSpec",
    "HeadDeformBasis",
    "HeadFitResult",
    "HeadViewObservation",
    "TurnaroundClipData",
    "build_default_head_basis",
    "count_flipped_triangles",
    "fit_head_multiview",
    "load_turnaround_clip",
    "run_turnaround_head_fit_and_bake",
    "wendland_c2",
]
