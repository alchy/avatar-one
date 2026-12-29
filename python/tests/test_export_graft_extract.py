"""Unit tests for standalone GLB export, head-to-neck grafting, and raw video extraction."""

from __future__ import annotations

import json
import pathlib
import struct
import tempfile

import cv2
import numpy as np

from avatar_one.sdk.export.glb import export_mesh_glb
from avatar_one.sdk.head.fourier_graft import graft_head_to_body
from avatar_one.sdk.perception.video import (
    clean_kp2d_teleports,
    estimate_camera_intrinsics,
    extract_video_segment,
)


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
    # Unused vertices below neck cut must be physically compacted out
    assert len(res.head_positions) < len(h_verts)
    assert int(res.head_triangles.max()) < len(res.head_positions)
    assert float(res.head_positions[:, 1].min()) >= res.y_cut_m - 0.025


def test_graft_neck_cut_ignores_dense_mouth_and_compacts_bust_uv():
    """Dense mouth vertices at y=1.497 must not beat true narrow neck; bust shoulders are cut and compacted."""
    y_vals = np.linspace(1.10, 1.70, 31)
    phis = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    b_verts = []
    for y in y_vals:
        if y < 1.38:
            r, cz = 0.14, 0.0
        elif y < 1.48:
            r, cz = 0.052, -0.042  # true narrow neck
        else:
            t = (y - 1.48) / 0.22
            r, cz = 0.055 + 0.045 * np.sin(np.pi * t), 0.0
        for ph in phis:
            b_verts.append([r * np.cos(ph), y, cz + r * np.sin(ph)])
    b_verts = np.asarray(b_verts, dtype=np.float64)
    n_lon = len(phis)
    b_tris = []
    for i in range(len(y_vals) - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + j2, (i + 1) * n_lon + j, (i + 1) * n_lon + j2
            b_tris.extend([[a, c, b], [b, c, d]])
    b_tris = np.asarray(b_tris, dtype=np.int32)

    # Inject 640 dense mouth-cavity vertices clustered at y=1.497, z=+0.045 (old unweighted-mean bug)
    rng = np.random.default_rng(9)
    mouth_cluster = np.column_stack([
        rng.normal(0.0, 0.010, 640),
        rng.normal(1.497, 0.004, 640),
        rng.normal(0.045, 0.008, 640),
    ])
    b_verts_mouth = np.vstack([b_verts, mouth_cluster])

    # Bust head mesh with wide shoulders (r=0.12 at bottom), narrow neck at frac ~0.30, cranium above
    h_y = np.linspace(-0.17, 0.17, 25)
    h_verts = []
    for y in h_y:
        frac = (y + 0.17) / 0.34
        if frac < 0.20:
            r = 0.12 - 0.30 * frac  # wide shoulders
        elif frac < 0.35:
            r = 0.050               # true narrow neck
        else:
            r = 0.050 + 0.045 * np.sin(np.pi * min((frac - 0.35) / 0.65, 1.0))
        for ph in phis:
            h_verts.append([r * np.cos(ph), y, r * np.sin(ph)])
    h_verts = np.asarray(h_verts, dtype=np.float64)
    h_uv = np.column_stack([np.linspace(0.0, 1.0, len(h_verts)), np.linspace(0.0, 1.0, len(h_verts))]).astype(np.float32)
    h_tris = []
    for i in range(len(h_y) - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + j2, (i + 1) * n_lon + j, (i + 1) * n_lon + j2
            h_tris.extend([[a, c, b], [b, c, d]])
    h_tris = np.asarray(h_tris, dtype=np.int32)

    res = graft_head_to_body(b_verts_mouth, b_tris, h_verts, h_tris, head_uv=h_uv)
    # Must cut at true neck (<= 1.485), NEVER at mouth (1.497)
    assert res.y_cut_m <= 1.485, f"Cut too high (near mouth): y_cut={res.y_cut_m:.4f}"
    assert res.y_cut_m >= 1.400
    assert len(res.head_positions) < len(h_verts)
    assert res.head_uv is not None and len(res.head_uv) == len(res.head_positions)

    # Joint-guided cut places y_cut near 0.55*neck_y + 0.45*head_y
    res_j = graft_head_to_body(
        b_verts_mouth, b_tris, h_verts, h_tris,
        neck_joint_pos=np.array([0.0, 1.394, -0.042]),
        head_joint_pos=np.array([0.0, 1.496, -0.015]),
    )
    assert 1.425 <= res_j.y_cut_m <= 1.455


def test_cli_head_saves_uv_in_head_deformed_npz(monkeypatch):
    """_cmd_fit_head persists template UV into head_deformed.npz so exported GLBs have textured heads."""
    import types
    from avatar_one.sdk.fit.head.multiview_lm import HeadFitResult
    from avatar_one.sdk.workflow import cli_head

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        meta_d = td_p / "meta"
        meta_d.mkdir()
        vid_p = td_p / "clip.mp4"
        vid_p.write_bytes(b"fake")
        tpl_p = td_p / "head_template.npz"
        verts, tris = _make_uv_sphere(0.0, 0.0, 0.0, 0.08, 0.11, 0.09, n_lat=6, n_lon=8)
        uv = np.zeros((len(tris), 3, 2), dtype=np.float32) + 0.5
        np.savez_compressed(
            str(tpl_p),
            positions=verts.astype(np.float32),
            triangles=tris.astype(np.int32),
            landmarks=np.array("{}"),
            uv=uv,
        )

        def _fake_fit(**kwargs):
            fit_res = HeadFitResult(
                theta=np.zeros(5, dtype=np.float64),
                head_to_neck_pos=np.zeros(3, dtype=np.float64),
                head_to_neck_rot=np.zeros(3, dtype=np.float64),
                positions=verts.copy(),
                accepted=True,
                flipped_triangles=0,
                metrics={},
            )
            return fit_res, None, {"accepted": True, "flipped_triangles": 0, "views_selected": 4}

        monkeypatch.setattr("avatar_one.sdk.fit.head.run_turnaround_head_fit_and_bake", _fake_fit)
        monkeypatch.setattr(
            "avatar_one.sdk.fit.head.render_head_preview_sheet",
            lambda *a, **k: td_p / "head_render.png",
        )
        args = types.SimpleNamespace(
            out_dir=str(td_p / "out"),
            meta_dir=str(meta_d),
            video=str(vid_p),
            template_mesh=str(tpl_p),
            bake_res=0,
            max_views=4,
        )
        rc = cli_head._cmd_fit_head(args)
        assert rc == 0
        out_npz = td_p / "out" / "head_deformed.npz"
        assert out_npz.is_file()
        with np.load(str(out_npz), allow_pickle=False) as z:
            assert "uv" in z
            assert z["uv"].shape == uv.shape


def test_export_avatar_glb_head_faces_same_direction_as_body(monkeypatch):
    """export_avatar_glb grafts head in SDK frame before M_gl so body toes and head nose point the same Z direction."""
    import torch
    from avatar_one.sdk.export.glb import export_avatar_glb

    # Build a synthetic SDK (+Z front) body with forward-pointing toes (+Z) and a synthetic (+Z front) head with nose (+Z)
    y_vals = np.linspace(0.0, 1.70, 25)
    phis = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    b_verts = []
    for y in y_vals:
        if y < 0.08:
            r, cz = 0.08, 0.14  # toes pointing +Z
        elif y < 1.38:
            r, cz = 0.14, 0.0
        elif y < 1.48:
            r, cz = 0.052, -0.02
        else:
            r, cz = 0.08, 0.0
        for ph in phis:
            b_verts.append([r * np.cos(ph), y, cz + r * np.sin(ph)])
    b_verts = np.asarray(b_verts, dtype=np.float32)
    n_lon = len(phis)
    b_tris = []
    for i in range(len(y_vals) - 1):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + j2, (i + 1) * n_lon + j, (i + 1) * n_lon + j2
            b_tris.extend([[a, c, b], [b, c, d]])
    b_tris = np.asarray(b_tris, dtype=np.int32)
    b_uv = np.zeros((len(b_tris), 3, 2), dtype=np.float32)

    # Synthetic head (+Z nose protrusion at y=0.02, z=+0.15)
    h_verts, h_tris = _make_uv_sphere(0.0, 0.0, 0.0, 0.07, 0.13, 0.08, n_lat=14, n_lon=20)
    nose_idx = int(np.argmax(h_verts[:, 2] - np.abs(h_verts[:, 0]) - np.abs(h_verts[:, 1])))
    h_verts[nose_idx, 2] = 0.16  # unmistakable +Z nose tip
    h_uv = np.zeros((len(h_verts), 2), dtype=np.float32)

    class _FakeKin:
        def fk(self, rr, rp, q, H, bone=None):
            P = torch.tensor([[[0.0, 1.394, -0.02], [0.0, 1.496, 0.0]]], dtype=torch.float32)
            R = torch.eye(3, dtype=torch.float32)[None, None].expand(1, 2, 3, 3)
            return R, P, None

    class _FakeMesh:
        seg_names = ["neck", "head"]
        k = _FakeKin()

        def vertices(self, rr, rp, q, H, bone=None, girth=None):
            return torch.tensor(b_verts, dtype=torch.float32)[None]

    monkeypatch.setattr(
        "avatar_one.sdk.fit.texture.body_bake._load_full_rig_and_uv",
        lambda _p: (_FakeMesh(), b_tris, b_uv),
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        head_npz = td_p / "head_deformed.npz"
        np.savez_compressed(
            str(head_npz),
            positions=h_verts.astype(np.float32),
            triangles=h_tris.astype(np.int32),
            uv=h_uv,
        )
        out_glb = td_p / "avatar.glb"
        export_avatar_glb(td_p / "fake_rig.npz", out_glb, head_npz=head_npz, graft_head=True)

        raw = out_glb.read_bytes()
        j_len = struct.unpack("<I", raw[12:16])[0]
        gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
        b_off = 20 + j_len + 8
        prims = gltf["meshes"][0]["primitives"]
        assert len(prims) == 2

        def _read_pos(pr):
            acc = gltf["accessors"][pr["attributes"]["POSITION"]]
            bv = gltf["bufferViews"][acc["bufferView"]]
            return np.frombuffer(raw, dtype=np.float32, count=acc["count"] * 3, offset=b_off + bv["byteOffset"]).reshape(-1, 3)

        body_gl = _read_pos(prims[0])
        head_gl = _read_pos(prims[1])
        feet_z = float(body_gl[body_gl[:, 1] < 0.08, 2].mean())
        torso_z = float(body_gl[(body_gl[:, 1] > 0.5) & (body_gl[:, 1] < 1.2), 2].mean())
        body_front_sign = np.sign(feet_z - torso_z)

        # Nose tip is the extreme Z protrusion relative to head centroid
        head_cz = float(head_gl[:, 2].mean())
        nose_z_delta = head_gl[:, 2] - head_cz
        head_front_sign = np.sign(nose_z_delta[int(np.argmax(np.abs(nose_z_delta)))])
        assert body_front_sign != 0.0
        assert head_front_sign == body_front_sign, (
            f"Head faces opposite Z direction from body! body={body_front_sign}, head={head_front_sign}"
        )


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
