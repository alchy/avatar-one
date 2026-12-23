"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.perception.masks`."""

from __future__ import annotations

import sys
import types

import avatar_one.sdk.perception.masks as _perc_masks
from avatar_one.sdk.perception.masks import *  # noqa: F401,F403
from avatar_one.sdk.perception.masks import (  # noqa: F401
    MASK_CACHE_VER,
    ForegroundMasks,
    _LIMB_CHAINS,
    _clean_largest_component,
    complete_mask_missing_limbs,
    compute_mask_iou,
    extract_foreground_masks,
    extract_mask_contours,
    extract_mask_spline,
    filter_disconnected_by_pose,
    find_mask_cache,
    find_u2net_onnx,
    mask_cache_is_fresh,
    mask_cache_version,
    segment_person_onnx,
    segment_person_opencv,
)

__all__ = list(_perc_masks.__all__)


class _MasksShimModule(types.ModuleType):
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if hasattr(_perc_masks, name):
            setattr(_perc_masks, name, value)


sys.modules[__name__].__class__ = _MasksShimModule
