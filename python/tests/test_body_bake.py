"""Testy skutečného zapékání UV textury celého 3D těla (`sdk.fit.texture.body_bake`) a 3D UV renderu."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.texture.body_bake import (
    bake_body_texture,
    export_preview_mesh_bin,
    render_textured_dqs_sequence,
)
from avatar_one.sdk.runtime.preview import _find_base_rig


def test_bake_and_render_textured_dqs_body(tmp_path: pathlib.Path):
    rig = _find_base_rig()
    if rig is None:
        pytest.skip("base_rig.npz není v prostředí k dispozici")
    T = 2
    q = np.zeros((T, 40), dtype=np.float32)
    rp = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    rr = np.array([[0.0, np.pi, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)  # zepředu a zezadu
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    cam = Camera(width=320, height=480, f=550.0, cx=160.0, cy=240.0)
    cams = [cam, cam]
    # Barevný syntetický obrázek (teplý odstín těla)
    frames = [np.full((480, 320, 3), (120, 155, 200), dtype=np.uint8) for _ in range(T)]

    res = bake_body_texture(rig, clip, cams, frames, resolution=256, n_views=2)
    assert res.texture_bgr.shape == (256, 256, 3)
    assert res.coverage_pct > 30.0

    out_dir = tmp_path / "render"
    paths = render_textured_dqs_sequence(rig, res.texture_bgr, clip, out_dir, width=200, height=300)
    assert len(paths) == T
    for p in paths:
        img = cv2.imread(p)
        assert img is not None and img.shape == (300, 200, 3)

    import struct
    mesh_bin = tmp_path / "preview_mesh.bin"
    meta = export_preview_mesh_bin(rig, clip, mesh_bin, texture_path=tmp_path / "tex.png")
    assert mesh_bin.is_file() and mesh_bin.with_suffix(".json").is_file()
    assert meta["format"] == "ithaca-mesh/1"
    assert meta["n_frames"] == T and meta["n_verts"] > 15000 and meta["n_tris"] > 30000
    raw = mesh_bin.read_bytes()
    magic, ver, n_fr, n_v, n_t = struct.unpack("<4sIIII", raw[:20])
    assert magic == b"ITHM" and ver == 1 and n_fr == T and n_v == meta["n_verts"] and n_t == meta["n_tris"]
    expected_bytes = 20 + n_t * 3 * 4 + n_v * 2 * 4 + 2 * n_fr * n_v * 3 * 4
    assert len(raw) == expected_bytes


def test_bake_preserves_white_clothing_with_fg_mask():
    rig = _find_base_rig()
    if rig is None:
        pytest.skip("base_rig.npz není v prostředí k dispozici")
    T = 2
    q = np.zeros((T, 40), dtype=np.float32)
    rp = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    rr = np.array([[0.0, np.pi, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    cam = Camera(width=320, height=480, f=550.0, cx=160.0, cy=240.0)
    cams = [cam, cam]
    # Dark studio background with bright white-clad subject in the center
    frame = np.full((480, 320, 3), (25, 25, 30), dtype=np.uint8)
    cv2.rectangle(frame, (80, 40), (240, 440), (235, 235, 235), -1)
    frames = [frame.copy() for _ in range(T)]

    res = bake_body_texture(rig, clip, cams, frames, resolution=256, n_views=2)
    assert res.coverage_pct > 25.0
    covered_px = res.texture_bgr[res.coverage]
    assert float(covered_px.mean()) > 180.0
