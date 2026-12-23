"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.perception.video`."""

from __future__ import annotations

import sys
import types

import avatar_one.sdk.perception.video as _perc_video
from avatar_one.sdk.perception.video import *  # noqa: F401,F403
from avatar_one.sdk.perception.video import (  # noqa: F401
    N_DOF_DEFAULT,
    RAGDOLL_25_NAMES,
    _COCO133_TO_RAGDOLL,
    _LOG,
    _build_default_detector,
    clean_kp2d_teleports,
    estimate_camera_intrinsics,
    extract_video_segment,
    map_wholebody133_to_ragdoll25,
)

__all__ = list(_perc_video.__all__)


class _VideoShimModule(types.ModuleType):
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if hasattr(_perc_video, name):
            setattr(_perc_video, name, value)


sys.modules[__name__].__class__ = _VideoShimModule
