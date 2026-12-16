"""Unit tests for standalone GLB export, head-to-neck grafting, and raw video extraction."""

from __future__ import annotations

import json
import pathlib
import struct
import tempfile

import cv2
import numpy as np

from avatar_one.sdk.export.glb import export_mesh_glb
from avatar_one.sdk.extract.video import (
    clean_kp2d_teleports,
    estimate_camera_intrinsics,
    extract_video_segment,
)
from avatar_one.sdk.fit.head.graft import graft_head_to_body


def _make_uv_sphere(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, n_lat: int = 12, n_lon: int = 20):
    thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = []
    for th in thetas:
        for ph in phis:
            verts.append([
                cx + rx * np.sin(th) * np.cos(ph),
                cy + ry * np.cos(th),
                cz + rz * np.sin(th) * np.sin(ph),
            ])
    tris = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + j2
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + j2
            tris.append([a, c, b])
            tris.append([b, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def test_export_mesh_glb_valid_header_and_png():
    """GLB exporter produces a spec-compliant glTF 2.0 binary with embedded PNG texture."""
    verts, tris = _make_uv_sphere(0.0, 0.9, 0.0, 0.2, 0.3, 0.15, n_lat=8, n_lon=12)
    # Per-corner UVs (M, 3, 2) to test seam deduplication path
    uv_corner = np.random.default_rng(1).uniform(0.05, 0.95, size=(len(tris), 3, 2)).astype(np.float32)
    tex_rgb = np.full((32, 32, 3), [210, 175, 150], dtype=np.uint8)

    with tempfile.TemporaryDirectory() as td:
        out_glb = pathlib.Path(td) / "test_avatar.glb"
        info = export_mesh_glb(verts, tris, out_glb, uv=uv_corner, texture_rgb=tex_rgb, name="UnitAvatar")
        assert out_glb.is_file()
        assert info["has_texture"] is True
        assert info["n_tris"] == len(tris)

        raw = out_glb.read_bytes()
        magic, ver, total_len = struct.unpack("<III", raw[:12])
        assert magic == 0x46546C67
        assert ver == 2
        assert total_len == len(raw)

        j_len, j_type = struct.unpack("<II", raw[12:20])
        assert j_type == 0x4E4F534A
        assert j_len % 4 == 0
        gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
        assert gltf["asset"]["version"] == "2.0"
        assert len(gltf["images"]) == 1
        assert gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0

        b_off = 20 + j_len
        b_len, b_type = struct.unpack("<II", raw[b_off : b_off + 8])
        assert b_type == 0x004E4942
        assert b_off + 8 + b_len == len(raw)


def test_graft_head_to_body_c1_fourier_seam():
    """Head-to-neck grafting aligns detail head, reduces radial seam gap, and produces 0 flips."""
    # Synthetic body: cylinder neck (r=0.055) + head sphere on top (y_top=1.70)
    y_vals = np.linspace(1.10, 1.70, 25)
    phis = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    b_verts = []
    for y in y_vals:
        if y < 1.38:
            r = 0.14
        elif y < 1.50:
            r = 0.055  # neck
        else:
            t = (y - 1.50) / 0.20
            r = 0.055 + 0.045 * np.sin(np.pi * t)
        for ph in phis:
            b_verts.append([r * np.cos(ph), y, r * np.sin(ph)])
    b_verts = np.asarray(b_verts, dtype=np.float64)
    n_lon = len(phis)
    b_tris = []
    for i in range(len(y_vals) - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + j2, (i + 1) * n_lon + j, (i + 1) * n_lon + j2
            b_tris.extend([[a, c, b], [b, c, d]])
    b_tris = np.asarray(b_tris, dtype=np.int32)

    # Synthetic detail head with slightly wider neck (r=0.070 vs body 0.055)
    h_y = np.linspace(-0.15, 0.15, 21)
    h_verts = []
    for y in h_y:
        r = 0.070 if y < -0.05 else 0.085 * np.cos(0.5 * np.pi * max((y + 0.05) / 0.22, 0.0)) + 0.015
        for ph in phis:
            h_verts.append([r * np.cos(ph), y, r * np.sin(ph)])
    h_verts = np.asarray(h_verts, dtype=np.float64)
    h_tris = []
    for i in range(len(h_y) - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + j2, (i + 1) * n_lon + j, (i + 1) * n_lon + j2
            h_tris.extend([[a, c, b], [b, c, d]])
    h_tris = np.asarray(h_tris, dtype=np.int32)

    res = graft_head_to_body(b_verts, b_tris, h_verts, h_tris)
    assert res.flipped_triangles == 0
    assert len(res.body_triangles) < len(b_tris)
    assert len(res.head_triangles) > 0
    assert res.seam_gap_after_mm < res.seam_gap_before_mm
    assert res.seam_gap_after_mm < 4.0


def test_extract_video_segment_standalone():
    """Standalone video extractor writes canonical video.json, focal.json, arrays.npz and cleans teleports."""
    fx, fy, cx, cy = estimate_camera_intrinsics(1080, 1920)
    assert fx == fy and cx == 540.0 and cy == 960.0

    # Teleport cleaner removes a 1-frame 200 px spike
    kp = np.zeros((5, 25, 2), dtype=np.float32)
    sc = np.ones((5, 25), dtype=np.float32) * 0.9
    kp[:, 0] = [[100, 100], [102, 100], [320, 320], [106, 100], [108, 100]]
    kp_c, sc_c = clean_kp2d_teleports(kp, sc, jump_px=80.0)
    assert np.allclose(kp_c[2, 0], [104.0, 100.0], atol=1e-3)
    assert sc_c[2, 0] <= 0.35

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        vid_p = td_p / "synth.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(vid_p), fourcc, 30.0, (160, 120))
        for _ in range(8):
            vw.write(np.full((120, 160, 3), 120, dtype=np.uint8))
        vw.release()

        call_idx = [0]

        def _fake_det(_bgr):
            xy = np.full((25, 2), 60.0 + call_idx[0], dtype=np.float32)
            sc_f = np.full((25,), 0.85, dtype=np.float32)
            call_idx[0] += 1
            return xy, sc_f

        out = extract_video_segment(vid_p, td_p / "meta", max_frames=6, detector=_fake_det)
        assert out["n_frames"] == 6
        arr_p = pathlib.Path(out["arrays_path"])
        assert arr_p.is_file()
        assert (pathlib.Path(out["meta_dir"]) / "video.json").is_file()
        assert (pathlib.Path(out["meta_dir"]) / "focal.json").is_file()
        with np.load(str(arr_p), allow_pickle=False) as z:
            assert z["kp2d_det"].shape == (6, 25, 2)
            assert z["kp2d_det_score"].shape == (6, 25)
            assert z["cam_fx"].shape == (6,)
