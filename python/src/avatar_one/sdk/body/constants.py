"""Kanonické konstanty segmentů kostí (`BONES`, `BONE_SEG`) a obvodů těla (`BODY`, `BODY_SEG`)."""

from __future__ import annotations

BONES = (
    "pánev (šířka kyčlí)", "bederní páteř", "hrudní páteř", "krk", "hlava",
    "klíční kost (šířka ramen)", "nadloktí", "předloktí", "ruka", "stehno", "holeň", "chodidlo",
)
BONE_SEG = (
    "pelvis", "spine_lower", "spine_upper", "neck", "head", "clavicle",
    "upperarm", "forearm", "hand", "thigh", "shank", "foot",
)
BODY = ("boky", "pas", "hrudník", "krk", "hlava", "nadloktí", "předloktí", "stehno", "lýtko")
BODY_SEG = (
    ("pelvis",), ("spine_lower",), ("spine_upper",), ("neck",), ("head",),
    ("upperarm",), ("forearm",), ("thigh",), ("shank",),
)

__all__ = ["BODY", "BODY_SEG", "BONES", "BONE_SEG"]
