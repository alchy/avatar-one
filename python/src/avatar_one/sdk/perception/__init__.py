"""`avatar_one.sdk.perception` (L2) – extrakce videa, 2D keypointů, kamery a masek popředí."""

from __future__ import annotations

from avatar_one.sdk.perception.masks import (
    MASK_CACHE_VER,
    ForegroundMasks,
    complete_mask_missing_limbs,
    compute_mask_iou,
    extract_foreground_masks,
    extract_mask_contours,
    extract_mask_spline,
    filter_disconnected_by_pose,
    find_mask_cache,
    find_u2net_onnx,
    load_cached_clip_masks,
    mask_cache_is_fresh,
    mask_cache_version,
    segment_person_onnx,
    segment_person_opencv,
)
from avatar_one.sdk.perception.video import (
    N_DOF_DEFAULT,
    RAGDOLL_25_NAMES,
    clean_kp2d_teleports,
    estimate_camera_intrinsics,
    extract_video_segment,
    map_wholebody133_to_ragdoll25,
)

__all__ = [
    "ForegroundMasks",
    "MASK_CACHE_VER",
    "N_DOF_DEFAULT",
    "RAGDOLL_25_NAMES",
    "clean_kp2d_teleports",
    "complete_mask_missing_limbs",
    "compute_mask_iou",
    "estimate_camera_intrinsics",
    "extract_foreground_masks",
    "extract_mask_contours",
    "extract_mask_spline",
    "extract_video_segment",
    "filter_disconnected_by_pose",
    "find_mask_cache",
    "find_u2net_onnx",
    "load_cached_clip_masks",
    "map_wholebody133_to_ragdoll25",
    "mask_cache_is_fresh",
    "mask_cache_version",
    "segment_person_onnx",
    "segment_person_opencv",
]
