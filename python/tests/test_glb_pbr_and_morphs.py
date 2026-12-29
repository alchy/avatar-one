"""Unit & integration tests for GLB PBR tangent-space normal maps and glTF 2.0 facial morph targets."""

from __future__ import annotations

import json
import pathlib
import struct

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from avatar_one.sdk.core.body_assets import find_final_body_rig
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE
from avatar_one.sdk.core.species import load_template
from avatar_one.sdk.export.glb import (
    GlbPrimitive,
    export_avatar_glb,
    export_primitives_glb,
    synthesize_tangent_normal_png,
)

EXPECTED_MORPHS = ["jawOpen", "mouthSmile", "browInnerUp", "eyeBlink"]


def _parse_glb(glb_path: pathlib.Path) -> tuple[dict, bytes]:
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
    j_len, j_type = struct.unpack("<II", raw[12:20])
    assert j_type == 0x4E4F534A and j_len % 4 == 0
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack("<II", raw[b_off : b_off + 8])
    assert b_type == 0x004E4942 and b_len % 4 == 0 and b_off + 8 + b_len == len(raw)
    bin_bytes = raw[b_off + 8 : b_off + 8 + b_len]
    for bv in gltf["bufferViews"]:
        assert bv["byteOffset"] % 4 == 0 and bv["byteOffset"] + bv["byteLength"] <= b_len
    return gltf, bin_bytes


def _read_vec3(gltf: dict, bin_bytes: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    assert acc["componentType"] == 5126 and acc["type"] == "VEC3"
    bv = gltf["bufferViews"][acc["bufferView"]]
    arr = np.frombuffer(bin_bytes, dtype=np.float32, count=acc["count"] * 3, offset=bv["byteOffset"]).reshape(-1, 3)
    assert np.allclose(arr.min(axis=0), acc["min"], atol=1e-6) and np.allclose(arr.max(axis=0), acc["max"], atol=1e-6)
    return arr


def _read_png_tex(gltf: dict, bin_bytes: bytes, tex_idx: int) -> tuple[bytes, np.ndarray]:
    img = gltf["images"][gltf["textures"][tex_idx]["source"]]
    assert img["mimeType"] == "image/png"
    bv = gltf["bufferViews"][img["bufferView"]]
    png_bytes = bin_bytes[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3
    return png_bytes, bgr


def _patterned_bgr(size: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    w = 128.0 + 48.0 * np.sin(xx * 0.45) * np.cos(yy * 0.35)
    return np.clip(np.round(np.stack([w * 0.85, w * 0.95, w * 1.05], axis=-1)), 0, 255).astype(np.uint8)


def _write_synthetic_rig(rig_path: pathlib.Path) -> tuple[int, int, int]:
    tpl = load_template(DEFAULT_SPECIES_TEMPLATE)
    seg_names = [s.name for s in tpl.segments]
    pel_i, neck_i, head_i = seg_names.index("pelvis"), seg_names.index("neck"), seg_names.index("head")
    n_segs, n_th = len(tpl.segments), 25
    ths = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=True)
    y_body, y_head = np.linspace(0.0, 1.45, 16), np.linspace(1.45, 1.70, 24)

    def _build_band(ys: np.ndarray, is_head: bool, v_off: int) -> tuple[list, list, list, list]:
        verts, uvs, ws, tris = [], [], [], []
        for iy, y in enumerate(ys):
            t_y = iy / (len(ys) - 1)
            r = (0.052 if iy == 0 else 0.052 + 0.044 * np.sin(np.pi * t_y)) if is_head else (0.052 if y > 1.36 else 0.16)
            vc = (0.55 if is_head else 0.05) + 0.40 * t_y
            for it, th in enumerate(ths):
                nose = 0.018 * np.exp(-((y - 1.56) / 0.025) ** 2 - ((th - 0.5 * np.pi) / 0.35) ** 2) if is_head else 0.0
                verts.append([r * np.cos(th), y, r * np.sin(th) + nose])
                uvs.append([0.05 + 0.90 * (it / (n_th - 1)), vc])
                w = np.zeros(n_segs, dtype=np.float32)
                w[neck_i if (iy == 0 if is_head else y > 1.35) else (head_i if is_head else pel_i)] = 1.0
                ws.append(w)
        for iy in range(len(ys) - 1):
            for it in range(n_th - 1):
                a = v_off + iy * n_th + it
                tris.extend([[a, a + n_th + 1, a + 1], [a, a + n_th, a + n_th + 1]])
        return verts, uvs, ws, tris

    v_b, uv_b, w_b, t_b = _build_band(y_body, False, 0)
    n_body = len(v_b)
    v_h, uv_h, w_h, t_h = _build_band(y_head, True, n_body)
    np.savez_compressed(
        rig_path,
        V=np.asarray(v_b + v_h, dtype=np.float32),
        T=np.asarray(t_b + t_h, dtype=np.int32),
        W=np.asarray(w_b + w_h, dtype=np.float32),
        UV=np.asarray(uv_b + uv_h, dtype=np.float32),
        q_rest=np.zeros(len(tpl.dofs), dtype=np.float32),
        height=np.float32(1.70),
        template=np.array(DEFAULT_SPECIES_TEMPLATE.read_text(encoding="utf-8")),
        n_body=np.int64(n_body),
    )
    return n_body, len(t_b), len(t_h)


def _assert_avatar_pbr_and_morphs(glb_path: pathlib.Path, min_disp: dict[str, float]) -> None:
    gltf, bin_bytes = _parse_glb(glb_path)
    mesh0 = gltf["meshes"][0]
    assert len(mesh0["primitives"]) == 2 and [m["name"] for m in gltf["materials"]] == ["Body_mat", "Head_mat"]
    assert mesh0["extras"]["targetNames"] == EXPECTED_MORPHS and mesh0["weights"] == [0.0, 0.0, 0.0, 0.0]

    for mat in gltf["materials"]:
        assert mat["normalTexture"]["scale"] == pytest.approx(1.0)
        _, nrm_bgr = _read_png_tex(gltf, bin_bytes, mat["normalTexture"]["index"])
        assert float(nrm_bgr[..., 0].min()) > 128.0 and float(np.std(nrm_bgr[..., 2])) > 0.5

    p_body, p_head = mesh0["primitives"]
    v_body = _read_vec3(gltf, bin_bytes, p_body["attributes"]["POSITION"])
    v_head = _read_vec3(gltf, bin_bytes, p_head["attributes"]["POSITION"])
    seam_h = cKDTree(v_body).query(v_head, k=1)[0] < 5e-4
    assert int(seam_h.sum()) >= 20
    for ti, t_name in enumerate(EXPECTED_MORPHS):
        assert float(np.abs(_read_vec3(gltf, bin_bytes, p_body["targets"][ti]["POSITION"])).max()) == 0.0
        d_h = _read_vec3(gltf, bin_bytes, p_head["targets"][ti]["POSITION"])
        assert float(np.linalg.norm(d_h, axis=1).max()) > min_disp[t_name], f"Too small delta on {t_name}"
        assert float(np.linalg.norm(d_h[seam_h], axis=1).max()) < 1e-6


def test_synthesize_tangent_normal_png_flat_and_patterned(tmp_path: pathlib.Path) -> None:
    assert synthesize_tangent_normal_png(None) is None
    assert synthesize_tangent_normal_png(tmp_path / "missing.png") is None

    flat_png = synthesize_tangent_normal_png(np.full((32, 32, 3), 120, dtype=np.uint8), strength=1.5)
    assert flat_png is not None
    flat_bgr = cv2.imdecode(np.frombuffer(flat_png, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.all(flat_bgr[..., 2] == 128) and np.all(flat_bgr[..., 1] == 128) and np.all(flat_bgr[..., 0] == 255)

    pat_bgr, pat_path = _patterned_bgr(64), tmp_path / "pat.png"
    cv2.imwrite(str(pat_path), pat_bgr)
    png_arr = synthesize_tangent_normal_png(pat_bgr, strength=1.5)
    png_path = synthesize_tangent_normal_png(pat_path, strength=1.5)
    png_strong = synthesize_tangent_normal_png(pat_bgr, strength=3.0)
    assert png_arr is not None and png_arr == png_path and png_strong is not None

    nrm = cv2.imdecode(np.frombuffer(png_arr, dtype=np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    nrm_s = cv2.imdecode(np.frombuffer(png_strong, dtype=np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    nx, ny, nz = (nrm[..., 2] - 128.0) / 127.0, (nrm[..., 1] - 128.0) / 127.0, (nrm[..., 0] - 128.0) / 127.0
    assert float(nrm[..., 0].min()) > 128.0
    assert np.allclose(np.sqrt(nx * nx + ny * ny + nz * nz), 1.0, atol=0.03)
    assert float(np.abs(nrm_s[..., 2] - 128.0).mean()) > float(np.abs(nrm[..., 2] - 128.0).mean())


def test_morph_targets_watertight_across_uv_split_seams(tmp_path: pathlib.Path) -> None:
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    uv_corner = np.array(
        [[[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]], [[0.6, 0.6], [0.9, 0.9], [0.6, 0.9]]], dtype=np.float32
    )
    d_jaw = np.array([[0.0, -0.01, 0.0], [0.02, -0.03, 0.01], [-0.01, 0.02, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    d_smile = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, -0.01], [-0.02, 0.01, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    nrm_png = synthesize_tangent_normal_png(_patterned_bgr(32))

    out_glb = tmp_path / "uv_split_morphs.glb"
    info = export_primitives_glb(
        [
            GlbPrimitive("Body", pos, tris, uv=pos[:, :2], normal_png_bytes=nrm_png, normal_scale=0.85),
            GlbPrimitive(
                "Head", pos, tris, uv=uv_corner, normal_png_bytes=nrm_png,
                morph_targets=[("jawOpen", d_jaw), ("mouthSmile", d_smile)],
            ),
        ],
        out_glb,
    )
    assert info["has_normal_map"] is True and info["morph_target_names"] == ["jawOpen", "mouthSmile"]

    gltf, bin_bytes = _parse_glb(out_glb)
    mesh0 = gltf["meshes"][0]
    assert len(mesh0["primitives"]) == 2 and mesh0["weights"] == [0.0, 0.0]
    assert mesh0["extras"]["targetNames"] == ["jawOpen", "mouthSmile"]
    assert gltf["materials"][0]["normalTexture"]["scale"] == pytest.approx(0.85)

    p_body, p_head = mesh0["primitives"]
    zero_bvs = {gltf["accessors"][t["POSITION"]]["bufferView"] for t in p_body["targets"]}
    assert len(zero_bvs) == 1 and gltf["bufferViews"][next(iter(zero_bvs))]["byteStride"] == 12
    for t in p_body["targets"]:
        assert np.all(_read_vec3(gltf, bin_bytes, t["POSITION"]) == 0.0)

    v_head = _read_vec3(gltf, bin_bytes, p_head["attributes"]["POSITION"])
    assert len(v_head) == 6  # vertices 1 & 2 split across UV seam
    for t in p_head["targets"]:
        d_head = _read_vec3(gltf, bin_bytes, t["POSITION"])
        for i in range(len(v_head)):
            for j in range(i + 1, len(v_head)):
                if np.allclose(v_head[i], v_head[j], atol=1e-6):
                    assert np.array_equal(d_head[i], d_head[j])


def test_export_avatar_glb_synthetic_normal_maps_and_face_morphs(tmp_path: pathlib.Path) -> None:
    rig_p, body_tex_p, head_tex_p = tmp_path / "synth_rig.npz", tmp_path / "body.png", tmp_path / "head.png"
    _, n_tb, n_th = _write_synthetic_rig(rig_p)
    cv2.imwrite(str(body_tex_p), _patterned_bgr(64))
    cv2.imwrite(str(head_tex_p), _patterned_bgr(64))

    out_glb = tmp_path / "avatar_pbr_morph.glb"
    info = export_avatar_glb(
        rig_p, out_glb, texture_path=body_tex_p, head_texture_path=head_tex_p,
        include_normal_map=True, include_face_morphs=True,
    )
    assert info["n_primitives"] == 2 and info["n_tris"] == n_tb + n_th and info["has_normal_map"] is True
    _assert_avatar_pbr_and_morphs(out_glb, {k: 1e-4 for k in EXPECTED_MORPHS})

    # Explicit normal_texture_path embeds exact bytes even if include_normal_map=False; default omits both.
    custom_nrm_p = tmp_path / "custom_nrm.png"
    custom_nrm = synthesize_tangent_normal_png(_patterned_bgr(32), strength=2.5)
    assert custom_nrm is not None
    custom_nrm_p.write_bytes(custom_nrm)
    out_custom, out_plain = tmp_path / "custom_nrm.glb", tmp_path / "plain.glb"
    export_avatar_glb(rig_p, out_custom, texture_path=body_tex_p, normal_texture_path=custom_nrm_p)
    g_c, b_c = _parse_glb(out_custom)
    assert _read_png_tex(g_c, b_c, g_c["materials"][0]["normalTexture"]["index"])[0] == custom_nrm
    assert "targets" not in g_c["meshes"][0]["primitives"][0]

    export_avatar_glb(rig_p, out_plain, texture_path=body_tex_p)
    g_p, _ = _parse_glb(out_plain)
    assert all("normalTexture" not in m for m in g_p["materials"])
    assert "extras" not in g_p["meshes"][0] and "targets" not in g_p["meshes"][0]["primitives"][0]


def test_export_avatar_glb_real_default_body_rig_pbr_and_morphs(tmp_path: pathlib.Path) -> None:
    rig_p = find_final_body_rig()
    if rig_p is None:
        pytest.skip("default_body_rig.npz not available")

    body_tex_p = tmp_path / "body_tex.png"
    cv2.imwrite(str(body_tex_p), _patterned_bgr(128))
    out_glb = tmp_path / "real_avatar_pbr_morph.glb"
    info = export_avatar_glb(rig_p, out_glb, texture_path=body_tex_p, include_normal_map=True, include_face_morphs=True)
    assert info["n_primitives"] == 2 and info["n_tris"] == 115900 and info["has_normal_map"] is True
    _assert_avatar_pbr_and_morphs(
        out_glb, {"jawOpen": 0.010, "mouthSmile": 0.002, "browInnerUp": 0.001, "eyeBlink": 0.0002}
    )
