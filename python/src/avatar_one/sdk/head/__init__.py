"""Vrstva L1 `avatar_one.sdk.head`: kontrakt hlavy, C2 báze, mimika, `ITHM` I/O, Fourier graft a spline šev krku."""

from __future__ import annotations

from avatar_one.sdk.core.head_bank import FORMAT, HeadBank, HeadPoseTrack
from avatar_one.sdk.head.basis import (
    AnchorSpec,
    HeadDeformBasis,
    count_flipped_triangles,
    triangle_normals_unnorm,
    wendland_c2,
)
from avatar_one.sdk.head.contract import HeadBankInfo, HeadGraftReport, HeadPack
from avatar_one.sdk.head.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    bake_head_texture_direct,
)
from avatar_one.sdk.head.expression import (
    HeadExpressionParams,
    apply_head_expression,
    estimate_eye_centers,
)
from avatar_one.sdk.head.fourier_graft import GraftResult, graft_head_to_body
from avatar_one.sdk.head.hair_layer import (
    CranialHairGroom,
    export_hair_layer_ithm,
    extract_cranial_scalp_zones,
    generate_cranial_hair_ribbons,
    simulate_hair_ftlx_sequence,
)
from avatar_one.sdk.head.ithm import compute_smooth_vertex_normals, match_head_skin_to_body, write_ithm_v1
from avatar_one.sdk.head.loader import (
    DEFAULT_AVATAR_BANKS_ROOT,
    default_avatar_banks_root,
    default_head_bank_dir,
    discover_head_banks,
    inspect_head_bank,
    load_head_pack,
)
from avatar_one.sdk.head.meridian_fairing import NeckFitParams
from avatar_one.sdk.head.neck_stitch import (
    Attached,
    BandRemesh,
    BandSurface,
    attach,
    remesh_band,
)
from avatar_one.sdk.head.stitch_metrics import band_metrics, seam_metrics
from avatar_one.sdk.head.pack_graft import (
    StitchedHeadResult,
    estimate_head_ratio_from_masks,
    graft_head_pack_to_body,
    stitch_head_pack_to_body,
)
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv
from avatar_one.sdk.head.scale_fit import (
    DEFAULT_HEAD_SCALE_CORRECTION,
    HeadScaleReport,
    compute_volume_prior_scale,
    estimate_head_scale_from_video,
    find_gt_masks_for_arrays,
)
from avatar_one.sdk.head.spline_cut import (
    Basis,
    Cut,
    Frame,
    Rim,
    SurfaceModel,
    boundary_loops,
    cut_function,
    cut_levelset,
)

__all__ = [
    "AnchorSpec",
    "Attached",
    "BandRemesh",
    "BandSurface",
    "Basis",
    "CranialHairGroom",
    "Cut",
    "DEFAULT_AVATAR_BANKS_ROOT",
    "DEFAULT_HEAD_SCALE_CORRECTION",
    "DirectBakeResult",
    "FORMAT",
    "Frame",
    "GraftResult",
    "HeadBank",
    "HeadBankInfo",
    "HeadDeformBasis",
    "HeadExpressionParams",
    "HeadGraftReport",
    "HeadPack",
    "HeadPoseTrack",
    "HeadScaleReport",
    "NeckFitParams",
    "Rim",
    "StitchedHeadResult",
    "SurfaceModel",
    "TextureViewFrame",
    "apply_head_expression",
    "attach",
    "bake_head_texture_direct",
    "band_metrics",
    "boundary_loops",
    "compute_smooth_vertex_normals",
    "compute_volume_prior_scale",
    "count_flipped_triangles",
    "cut_function",
    "cut_levelset",
    "default_avatar_banks_root",
    "default_head_bank_dir",
    "discover_head_banks",
    "estimate_eye_centers",
    "estimate_head_ratio_from_masks",
    "estimate_head_scale_from_video",
    "export_hair_layer_ithm",
    "extract_cranial_scalp_zones",
    "find_gt_masks_for_arrays",
    "generate_cranial_hair_ribbons",
    "graft_head_pack_to_body",
    "graft_head_to_body",
    "inspect_head_bank",
    "load_full_rig_and_uv",
    "load_head_pack",
    "match_head_skin_to_body",
    "remesh_band",
    "seam_metrics",
    "simulate_hair_ftlx_sequence",
    "stitch_head_pack_to_body",
    "triangle_normals_unnorm",
    "wendland_c2",
    "write_ithm_v1",
]
