"""Clean multi-view 3D head shape fitting over shared HeadPoseTrack and C2 basis."""

from __future__ import annotations

from avatar_one.sdk.fit.head.multiview_lm import (
    HeadFitResult,
    HeadViewObservation,
    fit_head_multiview,
)
from avatar_one.sdk.fit.head.turnaround_fit import (
    TurnaroundClipData,
    build_default_head_basis,
    load_head_template_obj,
    load_turnaround_clip,
    render_head_preview_sheet,
    resolve_default_head_template,
    run_turnaround_head_fit_and_bake,
)
from avatar_one.sdk.head.basis import (
    AnchorSpec,
    HeadDeformBasis,
    count_flipped_triangles,
    wendland_c2,
)
from avatar_one.sdk.head.expression import (
    HeadExpressionParams,
    apply_head_expression,
)
from avatar_one.sdk.head.fourier_graft import (
    GraftResult,
    graft_head_to_body,
)

__all__ = [
    "AnchorSpec",
    "GraftResult",
    "HeadDeformBasis",
    "HeadExpressionParams",
    "HeadFitResult",
    "HeadViewObservation",
    "TurnaroundClipData",
    "apply_head_expression",
    "build_default_head_basis",
    "count_flipped_triangles",
    "fit_head_multiview",
    "graft_head_to_body",
    "load_head_template_obj",
    "load_turnaround_clip",
    "render_head_preview_sheet",
    "resolve_default_head_template",
    "run_turnaround_head_fit_and_bake",
    "wendland_c2",
]
