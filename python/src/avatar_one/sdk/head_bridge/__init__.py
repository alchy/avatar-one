"""Zpětně kompatibilní bridge pro import a přišití zapečených hlav (`avatar_one.sdk.head`)."""

from __future__ import annotations

from avatar_one.sdk.head.contract import HeadBankInfo, HeadGraftReport, HeadPack
from avatar_one.sdk.head.loader import (
    DEFAULT_AVATAR_BANKS_ROOT,
    default_head_bank_dir,
    discover_head_banks,
    load_head_pack,
)
from avatar_one.sdk.head.meridian_fairing import NeckFitParams
from avatar_one.sdk.head.pack_graft import (
    StitchedHeadResult,
    estimate_head_ratio_from_masks,
    graft_head_pack_to_body,
    stitch_head_pack_to_body,
)
from avatar_one.sdk.head.scale_fit import (
    HeadScaleReport,
    compute_volume_prior_scale,
    estimate_head_scale_from_video,
)

__all__ = [
    "DEFAULT_AVATAR_BANKS_ROOT",
    "HeadBankInfo",
    "HeadGraftReport",
    "HeadPack",
    "HeadScaleReport",
    "NeckFitParams",
    "StitchedHeadResult",
    "compute_volume_prior_scale",
    "default_head_bank_dir",
    "discover_head_banks",
    "estimate_head_ratio_from_masks",
    "estimate_head_scale_from_video",
    "graft_head_pack_to_body",
    "load_head_pack",
    "stitch_head_pack_to_body",
]
