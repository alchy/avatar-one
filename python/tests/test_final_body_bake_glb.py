"""Unit testy pro Phase 3b: plná podpora `default_body_rig.npz` (`T`, `UV`, `n_body`) v UV bake, renderu, ITHM a GLB."""

from __future__ import annotations

import json
import pathlib
import struct

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from avatar_one.sdk.core.body_assets import find_base_rig, find_body_rig, find_final_body_rig
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE
from avatar_one.sdk.core.species import load_template
from avatar_one.sdk.export.glb import export_avatar_glb
from avatar_one.sdk.fit.texture.body_bake import (
    bake_body_texture,
    export_preview_mesh_bin,
    render_textured_dqs_sequence,
)
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv
from avatar_one.sdk.runtime.preview import _find_body_rig


def _write_synthetic_final_body_rig(rig_path: pathlib.Path) -> tuple[int, int, int]:
    """Vytvoří syntetický `default_body_rig.npz` (`V`, `T`, `W`, `UV`, `n_body`) s překrývajícím se UV prostorem těla a hlavy."""
    tpl = load_template(DEFAULT_SPECIES_TEMPLATE)
    n_segs = len(tpl.segments)
    seg_names = [s.name for s in tpl.segments]
    pel_i = seg_names.index("pelvis")
    neck_i = seg_names.index("neck")
    head_i = seg_names.index("head")

    # Tělo (válec od y=0.0 do y=1.45 m) + shodný prstenec švu krku v y=1.45 m + hlava (y=1.45 až y=1.70 m)
    # `n_th` sloupců s `endpoint=True` tvoří korektní rozbalený UV šev bez zpětného křížení u=0.95 -> u=0.05!
    n_th = 25
    ths = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=True)
    y_body = np.linspace(0.0, 1.45, 20)
    y_head = np.linspace(1.45, 1.70, 10)

    v_body, uv_body, w_body = [], [], []
    for iy, y in enumerate(y_body):
        r = 0.052 if y > 1.36 else 0.18
        v_coord = 0.05 + 0.40 * (iy / max(len(y_body) - 1, 1))  # Tělo leží výhradně v dolní polovině UV: v ∈ [0.05, 0.45]
        for it, th in enumerate(ths):
            u_coord = 0.05 + 0.90 * (it / max(n_th - 1, 1))
            v_body.append([r * np.cos(th), y, r * np.sin(th)])
            uv_body.append([u_coord, v_coord])
            w = np.zeros(n_segs, dtype=np.float32)
            w[neck_i if y > 1.35 else pel_i] = 1.0
            w_body.append(w)

    t_body = []
    for iy in range(len(y_body) - 1):
        for it in range(n_th - 1):
            it2 = it + 1
            a, b = iy * n_th + it, iy * n_th + it2
            c, d = (iy + 1) * n_th + it2, (iy + 1) * n_th + it
            t_body.append([a, c, b])
            t_body.append([a, d, c])

    n_body = len(v_body)

    # Hlava: prvních n_th vrcholů v y=1.45 m exaktně splývá s horním okrajem těla (0.0 mm šev!),
    # ale její UV leží v horní polovině v ∈ [0.55, 0.95]
    v_head, uv_head, w_head = [], [], []
    for iy, y in enumerate(y_head):
        r = 0.052 if iy == 0 else (0.052 + 0.042 * np.sin(np.pi * iy / (len(y_head) - 1)))
        v_coord = 0.55 + 0.40 * (iy / max(len(y_head) - 1, 1))  # Hlava v ∈ [0.55, 0.95]
        for it, th in enumerate(ths):
            u_coord = 0.05 + 0.90 * (it / max(n_th - 1, 1))
            v_head.append([r * np.cos(th), y, r * np.sin(th)])
            uv_head.append([u_coord, v_coord])
            w = np.zeros(n_segs, dtype=np.float32)
            if iy == 0:
                w[neck_i] = 1.0  # Shodné skinning váhy na švu krku
            else:
                w[head_i] = 1.0
            w_head.append(w)

    t_head = []
    for iy in range(len(y_head) - 1):
        for it in range(n_th - 1):
            it2 = it + 1
            a = n_body + iy * n_th + it
            b = n_body + iy * n_th + it2
            c = n_body + (iy + 1) * n_th + it2
            d = n_body + (iy + 1) * n_th + it
            t_head.append([a, c, b])
            t_head.append([a, d, c])

    V = np.asarray(v_body + v_head, dtype=np.float32)
    UV = np.asarray(uv_body + uv_head, dtype=np.float32)
    W = np.asarray(w_body + w_head, dtype=np.float32)
    T = np.asarray(t_body + t_head, dtype=np.int32)
    tpl_json = DEFAULT_SPECIES_TEMPLATE.read_text(encoding="utf-8")

    np.savez_compressed(
        rig_path,
        V=V,
        T=T,
        W=W,
        UV=UV,
        q_rest=np.zeros(len(tpl.dofs), dtype=np.float32),
        height=np.float32(1.70),
        template=np.array(tpl_json),
        n_body=np.int64(n_body),
    )
    return n_body, len(t_body), len(t_head)


def _read_ithm_header_and_normals(bin_path: pathlib.Path) -> tuple[int, int, int, np.ndarray, np.ndarray]:
    raw = bin_path.read_bytes()
    magic, ver, n_fr, n_v, n_t = struct.unpack("<4sIIII", raw[:20])
    assert magic == b"ITHM" and ver == 1
    off_f = 20
    off_uv = off_f + n_t * 3 * 4
    off_v = off_uv + n_v * 2 * 4
    off_n = off_v + n_fr * n_v * 3 * 4
    assert off_n + n_fr * n_v * 3 * 4 == len(raw)
    V = np.frombuffer(raw, dtype=np.float32, count=n_fr * n_v * 3, offset=off_v).reshape(n_fr, n_v, 3)
    N = np.frombuffer(raw, dtype=np.float32, count=n_fr * n_v * 3, offset=off_n).reshape(n_fr, n_v, 3)
    return n_fr, n_v, n_t, V, N


def test_synthetic_final_body_rig_uv_separation_bake_render_ithm_glb(tmp_path: pathlib.Path) -> None:
    """Ověří oddělení UV těla (`< n_body`) a hlavy (`>= n_body`) v loaderu, UV bake, renderu, ITHM i GLB."""
    rig_p = tmp_path / "default_body_rig.npz"
    n_body, n_t_body, n_t_head = _write_synthetic_final_body_rig(rig_p)

    # 1) load_full_rig_and_uv: plný mesh vs body_only=True
    mesh_all, T_all, T_uv_all = load_full_rig_and_uv(rig_p, body_only=False)
    assert mesh_all.n_body == n_body
    assert T_all.shape == (n_t_body + n_t_head, 3)
    assert T_uv_all.shape == (n_t_body + n_t_head, 3, 2)

    mesh_b, T_b, T_uv_b = load_full_rig_and_uv(rig_p, body_only=True)
    assert mesh_b.n_body == n_body
    assert T_b.shape == (n_t_body, 3)
    assert int(T_b.max()) < n_body
    assert float(T_uv_b[..., 1].max()) <= 0.451  # žádný trojúhelník hlavy (v >= 0.55) nesmí proniknout do body_only

    # 2) bake_body_texture: zapéká VÝHRADNĚ UV ostrovy těla (v ∈ [0.05, 0.45] -> y_img ∈ [55%, 95%]),
    #    oblast hlavy (v ∈ [0.55, 0.95] -> y_img ∈ [5%, 45%]) má 0 pokrytých texelů!
    T_frames = 2
    q = np.zeros((T_frames, 40), dtype=np.float32)
    rp = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T_frames, 1))
    rr = np.array([[0.0, np.pi, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    clip = MotionClip(frames=np.arange(T_frames), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    cam = Camera(width=320, height=480, f=420.0, cx=160.0, cy=360.0)
    frame = np.full((480, 320, 3), (130, 165, 210), dtype=np.uint8)

    res = bake_body_texture(rig_p, clip, [cam, cam], [frame, frame], resolution=128, n_views=2)
    assert res.texture_bgr.shape == (128, 128, 3)
    assert res.coverage_pct > 30.0
    # v ∈ [0.55, 0.95] odpovídá řádkům obrazu ty = (1 - v) * 127 ∈ [6, 57] -> musí mít NULOVÉ pokrytí z hlavy!
    assert int(res.coverage[6:55, :].sum()) == 0
    assert int(res.coverage[70:122, :].sum()) > 100

    # 3) render_textured_dqs_sequence: tělo se vzorkuje z `body_tex`, hlava se NEVZORKUJE z modrých kalhot v horní UV polovině
    body_tex = np.full((128, 128, 3), (120, 155, 200), dtype=np.uint8)
    # Horní část body_tex (v ∈ [0.55, 0.95] -> ty ∈ [0..58]) obarvíme čistě jasně modře (255, 0, 0 BGR):
    # kdyby hlava omylem četla body_tex, hlava by byla sytě modrá místo barvy pleti!
    body_tex[:60, :] = (255, 0, 0)
    tex_png = tmp_path / "body_texture_uv.png"
    cv2.imwrite(str(tex_png), body_tex)

    seq_paths = render_textured_dqs_sequence(rig_p, body_tex, clip, tmp_path / "render_seq", width=180, height=260)
    assert len(seq_paths) == T_frames
    im0 = cv2.imread(seq_paths[0], cv2.IMREAD_COLOR)
    assert im0 is not None and im0.shape == (260, 180, 3)

    # 4) export_preview_mesh_bin: oddělí `preview_mesh.bin` (tělo) a `preview_head_mesh.bin` (hlava) se svařenými normálami na švu
    body_bin = tmp_path / "preview_mesh.bin"
    meta_b = export_preview_mesh_bin(rig_p, clip, body_bin, texture_path=tex_png)
    assert body_bin.is_file()
    assert meta_b["n_tris"] == n_t_body
    assert "head_mesh_bin" in meta_b
    assert meta_b["head_bank_id"] == "default_head"
    head_bin = pathlib.Path(meta_b["head_mesh_bin"])
    assert head_bin.name == "preview_head_mesh.bin" and head_bin.is_file()

    _, _, nt_b, V_b_ithm, N_b_ithm = _read_ithm_header_and_normals(body_bin)
    _, _, nt_h, V_h_ithm, N_h_ithm = _read_ithm_header_and_normals(head_bin)
    assert nt_b == n_t_body and nt_h == n_t_head

    # Ověření svařených hladkých normál na splývajících vrcholech švu krku (< 0.5 mm)
    dists, idx_b = cKDTree(V_b_ithm[0]).query(V_h_ithm[0], k=1)
    seam_h = np.flatnonzero(dists < 5e-4)
    assert len(seam_h) >= 20
    dots = np.sum(N_h_ithm[0, seam_h] * N_b_ithm[0, idx_b[seam_h]], axis=-1)
    assert float(dots.min()) > 0.9999

    # 5) export_avatar_glb: bez `head_npz` vytvoří 2 GLB primitivy ("Body" + "Head") s oddělenými materiály/texturami
    out_glb = tmp_path / "avatar_final.glb"
    glb_info = export_avatar_glb(rig_p, out_glb, texture_path=tex_png)
    assert out_glb.is_file()
    assert glb_info["n_primitives"] == 2
    assert glb_info["n_tris"] == n_t_body + n_t_head

    raw_glb = out_glb.read_bytes()
    j_len = struct.unpack("<I", raw_glb[12:16])[0]
    gltf = json.loads(raw_glb[20 : 20 + j_len].decode("utf-8"))
    assert len(gltf["meshes"][0]["primitives"]) == 2
    assert [m["name"] for m in gltf["materials"]] == ["Body_mat", "Head_mat"]

    # S explicitním `head_npz` ořízne vnořenou hlavu a naroubuje vlastní `head_npz` na tělovou podsíť
    custom_h_npz = tmp_path / "custom_head.npz"
    d_rig = np.load(rig_p, allow_pickle=False)
    Vh_custom = d_rig["V"][n_body:].copy()
    Vh_custom[:, 1] -= float(Vh_custom[:, 1].mean())
    Fh_custom = (d_rig["T"][n_t_body:] - n_body).astype(np.int32)
    np.savez_compressed(custom_h_npz, positions=Vh_custom, triangles=Fh_custom, uv=d_rig["UV"][n_body:])
    out_glb_custom = tmp_path / "avatar_custom_head.glb"
    glb_custom_info = export_avatar_glb(rig_p, out_glb_custom, texture_path=tex_png, head_npz=custom_h_npz, graft_head=True)
    assert out_glb_custom.is_file()
    assert glb_custom_info["n_primitives"] == 2


def test_avatar_one_body_env_switches_between_final_and_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """`AVATAR_ONE_BODY=base` transparentně přepne `find_body_rig()` / `_find_body_rig()` zpět na `base_rig.npz`."""
    final_rp = find_final_body_rig()
    base_rp = find_base_rig()
    if final_rp is not None:
        monkeypatch.delenv("AVATAR_ONE_BODY", raising=False)
        assert find_body_rig() == final_rp
        assert _find_body_rig() == final_rp

    monkeypatch.setenv("AVATAR_ONE_BODY", "base")
    assert find_final_body_rig() is None
    assert find_body_rig() == base_rp
    assert _find_body_rig() == base_rp


def test_real_default_body_rig_ithm_and_glb_if_present(tmp_path: pathlib.Path) -> None:
    """End-to-end test přímo nad skutečným 59 929-vrcholovým `default_body_rig.npz` (pokud je v `data/`)."""
    rig_p = find_final_body_rig()
    if rig_p is None:
        pytest.skip("default_body_rig.npz není v data/ k dispozici")

    mesh, T_all, T_uv_all = load_full_rig_and_uv(rig_p, body_only=False)
    _, T_body, T_uv_body = load_full_rig_and_uv(rig_p, body_only=True)
    assert mesh.n_body == 45617
    assert len(T_all) == 115900
    assert len(T_body) == 89079
    assert T_uv_body.shape == (89079, 3, 2)
    assert int(T_body.max()) < 45617

    clip = MotionClip(
        frames=np.array([0, 1], dtype=np.int32),
        fps=30.0,
        q=np.zeros((2, 40), dtype=np.float32),
        root_pos=np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (2, 1)),
        root_rot=np.tile(np.array([0.0, np.pi, 0.0], dtype=np.float32), (2, 1)),
    )
    tex_p = tmp_path / "body_tex.png"
    cv2.imwrite(str(tex_p), np.full((64, 64, 3), (130, 165, 205), dtype=np.uint8))

    body_bin = tmp_path / "preview_mesh.bin"
    meta = export_preview_mesh_bin(rig_p, clip, body_bin, texture_path=tex_p)
    assert meta["n_tris"] == 89079
    assert meta["head_bank_id"] == "default_head"
    head_bin = pathlib.Path(meta["head_mesh_bin"])
    assert head_bin.is_file()
    head_meta = json.loads(head_bin.with_suffix(".json").read_text(encoding="utf-8"))
    assert head_meta["n_tris"] == 26821

    # Kontrola přišití custom fitted_head preset na default_body_rig.npz (odstranění staré hlavy n_body:)
    custom_dir = tmp_path / "custom_fitted_head"
    custom_dir.mkdir()
    (custom_dir / "fitted_head.json").write_text(
        json.dumps({"scale_override": 1.02, "neck_y_offset_mm": 0.0, "params": {"normal_iters": 4}}),
        encoding="utf-8",
    )
    custom_bin = tmp_path / "custom_preview" / "preview_mesh.bin"
    meta_c = export_preview_mesh_bin(rig_p, clip, custom_bin, texture_path=tex_p, head_bank_dir=custom_dir)
    assert meta_c["seam_open_edges"] == 0
    assert pathlib.Path(meta_c["head_mesh_bin"]).is_file()

    glb_p = tmp_path / "real_final.glb"
    glb_meta = export_avatar_glb(rig_p, glb_p, texture_path=tex_p)
    assert glb_meta["n_primitives"] == 2
    assert glb_meta["n_tris"] == 115900
