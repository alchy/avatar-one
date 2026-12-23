"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.body.kin`."""

from __future__ import annotations

from avatar_one.sdk.body.kin import *  # noqa: F401,F403
from avatar_one.sdk.body.kin import DEFAULT_TEMPLATE, Kin, _base, rot6d_to_R, rotvec_to_R  # noqa: F401

__all__ = ["DEFAULT_TEMPLATE", "Kin", "rot6d_to_R", "rotvec_to_R"]
