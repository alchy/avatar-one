"""Testy pro pose-based filtr nespojitých komponent masky (`filter_disconnected_by_pose`)."""

from __future__ import annotations

import numpy as np

from avatar_one.sdk.nn.masks import filter_disconnected_by_pose


def test_filter_disconnected_by_pose_removes_background_blob() -> None:
    mask = np.zeros((120, 120), dtype=bool)
    mask[20:100, 45:75] = True  # hlavní postava
    mask[5:18, 5:18] = True     # studiové svítidlo / vodoznak mimo kostru
    kp = np.array([[60, 28], [60, 50], [60, 72], [60, 92]], dtype=np.float32)

    cleaned = filter_disconnected_by_pose(mask, kp, scale=1.0, radius=6)
    assert cleaned[50, 60]
    assert not cleaned[10, 10]


def test_filter_disconnected_by_pose_keeps_separated_limb_with_joint() -> None:
    mask = np.zeros((120, 120), dtype=bool)
    mask[25:95, 45:70] = True   # trup
    mask[40:55, 85:98] = True   # oddělená ruka obsahující zápěstí
    mask[5:15, 5:15] = True     # rušivý objekt v rohu
    kp = np.array([[58, 35], [58, 55], [58, 80], [90, 48]], dtype=np.float32)

    cleaned = filter_disconnected_by_pose(mask, kp, scale=1.0, radius=6)
    assert cleaned[55, 58]
    assert cleaned[48, 90]
    assert not cleaned[10, 10]


def test_filter_disconnected_by_pose_single_component_unchanged() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:50, 20:40] = True
    kp = np.array([[30, 15], [30, 25], [30, 35], [30, 45]], dtype=np.float32)

    cleaned = filter_disconnected_by_pose(mask, kp, scale=1.0, radius=6)
    assert np.array_equal(cleaned, mask)
