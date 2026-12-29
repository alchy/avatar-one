"""Kanonické konstanty segmentů kostí (`BONES`, `BONE_SEG`), obvodů těla (`BODY`, `BODY_SEG`) a anatomických mezí."""

from __future__ import annotations

import os

import numpy as np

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

# Kanonické anatomické meze v lineárním prostoru (1.0 = výchozí šablona) sdílené mezi L3 `nn`, `fit` a L4 `runtime`
# BODY:  [boky, pas, hrudník, krk, hlava, nadloktí, předloktí, stehno, lýtko]
GIRTH_LO = np.array([0.86, 0.86, 0.86, 0.92, 0.96, 0.88, 0.88, 0.86, 0.86], dtype=np.float32)
GIRTH_HI = np.array([1.15, 1.14, 1.15, 1.06, 1.04, 1.12, 1.12, 1.15, 1.14], dtype=np.float32)
# BONES: [pánev, bederní, hrudní, krk, hlava, klíční, nadloktí, předloktí, ruka, stehno, holeň, chodidlo]
BONE_LO = np.array([0.90, 0.90, 0.90, 0.94, 0.96, 0.90, 0.90, 0.90, 0.92, 0.90, 0.90, 0.92], dtype=np.float32)
BONE_HI = np.array([1.10, 1.10, 1.10, 1.06, 1.04, 1.10, 1.10, 1.10, 1.08, 1.10, 1.10, 1.08], dtype=np.float32)


def sanitize_body_shape(
    bone: np.ndarray | list[float] | None,
    girth: np.ndarray | list[float] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Ořízne a zjemní tvar těla do anatomicky realistických mezí (shodné ve fitu i renderu -> 0 px post-fit skok)."""
    b_out = None
    g_out = None
    if bone is not None:
        b = np.asarray(bone, dtype=np.float32).reshape(-1)
        if b.shape[0] == len(BONE_LO):
            b_out = np.clip(np.where(np.isfinite(b), b, 1.0), BONE_LO, BONE_HI).astype(np.float32)
    if girth is not None:
        g = np.asarray(girth, dtype=np.float32).reshape(-1)
        if g.shape[0] == len(GIRTH_LO):
            g_out = np.clip(np.where(np.isfinite(g), g, 1.0), GIRTH_LO, GIRTH_HI).astype(np.float32)
            # Idempotentní omezení skoku mezi sousedními segmenty končetin (max rozdíl 0.18 -> 2. volání dá identický vektor)
            for ia, ib in ((5, 6), (7, 8)):
                diff = float(g_out[ia] - g_out[ib])
                if abs(diff) > 0.18:
                    mid = 0.5 * float(g_out[ia] + g_out[ib])
                    half = 0.09 if diff > 0.0 else -0.09
                    g_out[ia] = np.float32(mid + half)
                    g_out[ib] = np.float32(mid - half)
    return b_out, g_out


def allow_nonuniform_body_shape() -> bool:
    """Vrací True pouze pokud je explicitně povolena neuniformní deformace (`AVATAR_ONE_NONUNIFORM_SHAPE=1`)."""
    return os.environ.get("AVATAR_ONE_NONUNIFORM_SHAPE", "").strip().lower() in ("1", "true", "yes", "on")


__all__ = [
    "BODY",
    "BODY_SEG",
    "BONES",
    "BONE_HI",
    "BONE_LO",
    "BONE_SEG",
    "GIRTH_HI",
    "GIRTH_LO",
    "allow_nonuniform_body_shape",
    "sanitize_body_shape",
]
