"""Maska popředí pro pečení UV textury těla (`body_bake`) se záložní projekcí 3D meshe."""

from __future__ import annotations

import numpy as np

from avatar_one.sdk.fit.body_shape import extract_clean_silhouette


def bake_foreground_mask(bgr: np.ndarray, mesh_hint: np.ndarray) -> tuple[np.ndarray, bool]:
    """Vrátí `(mask 0/255, has_clean_fg_mask)` pro jeden pohled pečení.

    Kontrastní segmentace (`extract_clean_silhouette`) na snímku bez kontrastu postavy vůči pozadí
    (nebo se záběrem celým vyplněným postavou) nenajde žádné popředí -> záložně použijeme projekci 3D meshe
    (`mesh_hint`), jinak by pečení nemělo žádné texely. Záložní maska se nepovažuje za „čistou“ masku
    popředí, takže volající ponechá filtr bílého studiového pozadí aktivní.
    """
    gt_mask, _ = extract_clean_silhouette(bgr, hint_mask=mesh_hint)
    n_hint = int((mesh_hint > 0).sum())
    from_video = int((gt_mask > 0).sum()) >= max(50, int(0.05 * n_hint))
    if not from_video and n_hint > 0:
        gt_mask = mesh_hint
    has_clean = from_video and float((gt_mask == 0).mean()) > 0.05 and float((gt_mask > 0).mean()) > 0.01
    return gt_mask, bool(has_clean)
