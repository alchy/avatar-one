"""Izolovaný bridge pro import a přišití zapečených hlav z `ithaca-avatar-editor` (HEAD-IMPORTER.md).

Tento balíček je záměrně přísně oddělený od tělového a pohybového jádra (`sdk/core`, `sdk/fit`, `sdk/nn`).
Tělové ani pohybové moduly tento balíček NIKDY neimportují — integrace probíhá výhradně přes úzké hooky
při přišití krku, náhledu nebo exportu GLB.
"""

from avatar_one.sdk.head_bridge.contract import HeadBankInfo, HeadGraftReport, HeadPack
from avatar_one.sdk.head_bridge.graft import (
    NeckFitParams,
    StitchedHeadResult,
    estimate_head_ratio_from_masks,
    graft_head_pack_to_body,
    stitch_head_pack_to_body,
)
from avatar_one.sdk.head_bridge.loader import (
    DEFAULT_AVATAR_BANKS_ROOT,
    default_head_bank_dir,
    discover_head_banks,
    load_head_pack,
)
from avatar_one.sdk.head_bridge.scale_fit import (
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
