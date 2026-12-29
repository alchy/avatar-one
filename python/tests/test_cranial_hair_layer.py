"""Unit and integration tests for 3D Multi-Zone Cranial Hair Layer & FTL-XPBD physics (`sdk/head/hair_layer.py`)."""

from __future__ import annotations

import json
import pathlib
import struct

import numpy as np
import pytest

import avatar_one.sdk.head as head_pkg
from avatar_one.sdk.core.body_assets import find_final_body_rig
from avatar_one.sdk.head.hair_layer import (
    CranialHairGroom,
    ZONE_NAMES,
    export_hair_layer_ithm,
    extract_cranial_scalp_zones,
    generate_cranial_hair_ribbons,
    simulate_hair_ftlx_sequence,
)
from avatar_one.sdk.head.loader import default_head_bank_dir, load_head_pack


def _make_synthetic_head_with_neck(
    n_lat: int = 24, n_lon: int = 36, r_head: float = 0.095, r_neck: float = 0.042
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic ellipsoid cranium + cylindrical anatomical neck mesh (+Y up, +Z forward)."""
    thetas = np.linspace(0.05, np.pi - 0.05, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")
    x = 0.85 * r_head * np.sin(tt) * np.sin(pp)
    y = 1.05 * r_head * np.cos(tt)
    z = 1.02 * r_head * np.sin(tt) * np.cos(pp)
    # Subtle nose bump on front (+Z) near equator
    nose_bump = 0.014 * np.exp(-((tt - 0.52 * np.pi) / 0.18) ** 2 - (np.sin(0.5 * pp) / 0.18) ** 2)
    z = z + nose_bump
    v_head = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    tris: list[list[int]] = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + jn, (i + 1) * n_lon + j, (i + 1) * n_lon + jn
            tris.append([a, c, b])
            tris.append([b, c, d])

    # Lower anatomical neck cylinder strictly below chin/cranium
    ny = 6
    ys = np.linspace(-0.18, -0.095, ny)
    yy, pp2 = np.meshgrid(ys, phis, indexing="ij")
    v_neck = np.stack([r_neck * np.sin(pp2), yy, r_neck * np.cos(pp2) - 0.008], axis=-1).reshape(-1, 3)
    off = len(v_head)
    for i in range(ny - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = off + i * n_lon + j, off + i * n_lon + jn, off + (i + 1) * n_lon + j, off + (i + 1) * n_lon + jn
            tris.append([a, b, c])
            tris.append([b, d, c])
    return np.vstack([v_head, v_neck]).astype(np.float32), np.asarray(tris, dtype=np.int32)


def _rot_y(ang: float) -> np.ndarray:
    c, s = float(np.cos(ang)), float(np.sin(ang))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(ang: float) -> np.ndarray:
    c, s = float(np.cos(ang)), float(np.sin(ang))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def test_public_exports_identity() -> None:
    """Verify `sdk/head/__init__.py` re-exports all cranial hair symbols cleanly."""
    assert head_pkg.CranialHairGroom is CranialHairGroom
    assert head_pkg.extract_cranial_scalp_zones is extract_cranial_scalp_zones
    assert head_pkg.generate_cranial_hair_ribbons is generate_cranial_hair_ribbons
    assert head_pkg.simulate_hair_ftlx_sequence is simulate_hair_ftlx_sequence
    assert head_pkg.export_hair_layer_ithm is export_hair_layer_ithm


def test_scalp_zones_exclude_face_ears_and_neck_on_synthetic_and_default_head() -> None:
    """All 4 cranial zones are populated, pairwise disjoint, and 0 roots land on face/eyes/ears/neck."""
    V_syn, F_syn = _make_synthetic_head_with_neck()
    z_syn = extract_cranial_scalp_zones(V_syn, F_syn)

    seen: set[int] = set()
    for name in ZONE_NAMES:
        idx = z_syn[name]
        assert len(idx) > 0, f"Zone {name} empty on synthetic head"
        assert seen.isdisjoint(set(idx.tolist())), f"Zone {name} overlaps another zone"
        seen.update(idx.tolist())
    assert seen == set(z_syn["all_scalp"].tolist())

    # 0 roots on anatomical neck cylinder (y < -0.05) or front face (z > 0.03 and y < 0.04)
    scalp_pts = V_syn[z_syn["all_scalp"]]
    assert float(scalp_pts[:, 1].min()) > 0.0, "Stray scalp root detected on neck/lower face"
    assert not np.any((scalp_pts[:, 2] > 0.04) & (scalp_pts[:, 1] < 0.05)), "Stray root on facial mask / eyes"

    # Real canonical HeadPack (`assets/default_head`)
    hp = load_head_pack(default_head_bank_dir())
    z_hp = extract_cranial_scalp_zones(hp.positions, hp.triangles)
    for name in ZONE_NAMES:
        assert len(z_hp[name]) >= 40, f"Expected >=40 verts in {name} on default_head"
    assert set(z_hp["all_scalp"].tolist()).isdisjoint(set(hp.neck_boundary_indices.tolist()))
    hp_scalp = hp.positions[z_hp["all_scalp"]]
    # Nose tip on default_head is y~0.002, neck is y < -0.04 -> scalp strictly above nose!
    assert float(hp_scalp[:, 1].min()) > 0.015, "Scalp roots must stay strictly above neck/nose on default_head"

    # Axis permutation invariance (Z-up, Y-forward)
    V_zup = np.stack([-V_syn[:, 0], V_syn[:, 2], V_syn[:, 1]], axis=1)
    z_zup = extract_cranial_scalp_zones(V_zup, F_syn, up_axis=2, forward_axis=1)
    assert np.array_equal(z_zup["all_scalp"], z_syn["all_scalp"])
    for name in ZONE_NAMES:
        assert np.array_equal(z_zup[name], z_syn[name])


def test_scalp_zones_on_default_body_rig_head_if_available() -> None:
    """Verify cranial scalp extraction on `default_body_rig.npz` `V[n_body:]` leaves lower neck unobstructed."""
    rig_p = find_final_body_rig()
    if rig_p is None or not rig_p.is_file():
        pytest.skip("default_body_rig.npz not present")
    with np.load(rig_p, allow_pickle=False) as d:
        if "n_body" not in d.files:
            pytest.skip("rig lacks n_body")
        nb = int(d["n_body"])
        V_h = d["V"][nb:].astype(np.float32)
        T_all = d["T"].astype(np.int32)
        F_h = T_all[T_all.min(axis=1) >= nb] - nb

    z = extract_cranial_scalp_zones(V_h, F_h)
    for name in ZONE_NAMES:
        assert len(z[name]) >= 40
    y_min_neck = float(V_h[:, 1].min())
    y_max_crown = float(V_h[:, 1].max())
    # Lowest scalp vertex must stay strictly above lower 45% (neck/jaw/chin region)
    assert float(V_h[z["all_scalp"], 1].min()) > y_min_neck + 0.45 * (y_max_crown - y_min_neck)


def test_generate_cranial_hair_ribbons_styles_topology_and_clearance() -> None:
    """Verify all 3 styles, deterministic seeding, tapered UV ribbons, and sphere clearance."""
    hp = load_head_pack(default_head_bank_dir())
    grooms = {
        s: generate_cranial_hair_ribbons(hp.positions, hp.triangles, style=s, n_strands=48, segments_per_strand=6, seed=7)
        for s in ("short_crop", "medium_layered", "long_drape")
    }
    # Deterministic seed check
    g_rep = generate_cranial_hair_ribbons(hp.positions, hp.triangles, style="medium_layered", n_strands=48, segments_per_strand=6, seed=7)
    assert np.allclose(g_rep.V_rest, grooms["medium_layered"].V_rest)

    mean_len = {s: float(g.rest_lengths.sum(axis=1).mean()) for s, g in grooms.items()}
    assert mean_len["short_crop"] < mean_len["medium_layered"] < mean_len["long_drape"]

    for style, g in grooms.items():
        n_verts = 48 * 7 * 2
        assert g.V_rest.shape == (n_verts, 3)
        assert g.F.shape == (48 * 6 * 2, 3)
        assert g.UV.shape == (n_verts, 2)
        assert g.strand_roots.shape == (48, 3)
        assert g.strand_seg_idx.shape == (n_verts,)
        assert g.rest_lengths.shape == (48, 6)
        assert np.all(np.isfinite(g.V_rest))
        assert int(g.F.min()) >= 0 and int(g.F.max()) < n_verts
        assert float(g.UV.min()) >= 0.0 and float(g.UV.max()) <= 1.0
        # Monotonic root-to-tip v_along coordinate
        v_along = g.UV[:, 1].reshape(48, 7, 2)
        assert np.allclose(v_along[:, 0, :], 0.0) and np.allclose(v_along[:, -1, :], 1.0)
        assert np.all(np.diff(v_along[:, :, 0], axis=1) > 0.0)
        # All 4 cranial zones represented and 0 roots on neck
        assert set(g.strand_zones) == set(ZONE_NAMES)
        assert float(g.strand_roots[:, 1].min()) > 0.015, f"{style}: root landed too low"
        # All vertices clear of head & neck collision spheres
        d_head = np.linalg.norm(g.V_rest - g.head_sphere_center[None, :], axis=1)
        d_neck = np.linalg.norm(g.V_rest - g.neck_sphere_center[None, :], axis=1)
        assert float(d_head.min()) >= g.head_sphere_radius - 1e-4, f"{style}: head penetration"
        assert float(d_neck.min()) >= g.neck_sphere_radius - 1e-4, f"{style}: neck penetration"

    with pytest.raises(ValueError):
        generate_cranial_hair_ribbons(hp.positions, hp.triangles, style="invalid_style")


def test_simulate_hair_ftlx_sequence_rigidity_inextensibility_dynamics_and_collisions() -> None:
    """Verify FTL-XPBD root locking, inextensibility, dynamic swing lag, and zero skull/neck penetration."""
    V_syn, F_syn = _make_synthetic_head_with_neck()
    groom = generate_cranial_hair_ribbons(V_syn, F_syn, style="long_drape", n_strands=40, segments_per_strand=6, seed=11)

    T = 24
    R_seq = np.zeros((T, 3, 3), dtype=np.float64)
    P_seq = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        yaw = 0.55 * np.sin(2.0 * np.pi * t / 12.0)
        pitch = 0.28 * np.sin(2.0 * np.pi * t / 16.0)
        R_seq[t] = _rot_y(yaw) @ _rot_x(pitch)
        P_seq[t] = np.array([0.04 * np.sin(0.3 * t), 1.55, 0.02 * t], dtype=np.float64)

    V_seq = simulate_hair_ftlx_sequence(groom, R_seq, P_seq, fps=30.0, damping=0.82, stiffness=0.55)
    assert V_seq.shape == (T, groom.V_rest.shape[0], 3)
    assert np.all(np.isfinite(V_seq))

    root_mask = groom.strand_seg_idx == 0
    tip_mask = groom.strand_seg_idx == groom.segments_per_strand
    max_root_err = 0.0
    max_len_rel_err = 0.0
    max_tip_dyn = 0.0

    for t in range(T):
        Vt = V_seq[t].astype(np.float64)
        rigid_t = groom.V_rest.astype(np.float64) @ R_seq[t].T + P_seq[t][None, :]
        # 1) Root vertices lock rigidly to head transform
        max_root_err = max(max_root_err, float(np.max(np.linalg.norm(Vt[root_mask] - rigid_t[root_mask], axis=1))))
        # 2) Dynamic tip displacement relative to rigid rest pose
        max_tip_dyn = max(max_tip_dyn, float(np.max(np.linalg.norm(Vt[tip_mask] - rigid_t[tip_mask], axis=1))))
        # 3) Centerline inextensibility across segments
        mid = Vt.reshape(groom.n_strands, groom.segments_per_strand + 1, 2, 3).mean(axis=2)
        seg_l = np.linalg.norm(mid[:, 1:] - mid[:, :-1], axis=2)
        rel_err = np.abs(seg_l - groom.rest_lengths) / np.maximum(groom.rest_lengths, 1e-6)
        max_len_rel_err = max(max_len_rel_err, float(rel_err.max()))
        # 4) Zero head & neck collision penetration across all vertices
        c_ht = R_seq[t] @ groom.head_sphere_center + P_seq[t]
        c_nt = R_seq[t] @ groom.neck_sphere_center + P_seq[t]
        assert float(np.linalg.norm(Vt - c_ht[None, :], axis=1).min()) >= groom.head_sphere_radius - 1e-4
        assert float(np.linalg.norm(Vt - c_nt[None, :], axis=1).min()) >= groom.neck_sphere_radius - 1e-4

    assert max_root_err < 1e-5, f"Roots drifted from rigid head pose: {max_root_err}"
    assert max_len_rel_err < 0.03, f"Excessive FTL segment stretch: {max_len_rel_err}"
    assert max_tip_dyn > 0.005, f"Expected lively dynamic tip sway (>5 mm), got {max_tip_dyn:.4f} m"

    # Explicit head_sphere_radius_m override strictly enforced on distal nodes
    r_override = groom.head_sphere_radius + 0.012
    V_ov = simulate_hair_ftlx_sequence(groom, R_seq[:6], P_seq[:6], head_sphere_radius_m=r_override)
    distal_mask = groom.strand_seg_idx >= 1
    for t in range(6):
        c_ht = R_seq[t] @ groom.head_sphere_center + P_seq[t]
        assert float(np.linalg.norm(V_ov[t, distal_mask] - c_ht[None, :], axis=1).min()) >= r_override - 1e-4


def test_export_hair_layer_ithm_roundtrip_for_cpp_mesh_clip(tmp_path: pathlib.Path) -> None:
    """Verify `ITHM` v1 binary + JSON layout matches C++ `MeshClip::load` (`hair_mesh_bin`)."""
    V_syn, F_syn = _make_synthetic_head_with_neck()
    groom = generate_cranial_hair_ribbons(V_syn, F_syn, style="medium_layered", n_strands=32, segments_per_strand=5)
    T = 5
    R_seq = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], T, axis=0)
    P_seq = np.zeros((T, 3), dtype=np.float64)
    V_seq = simulate_hair_ftlx_sequence(groom, R_seq, P_seq, fps=25.0)

    out_lean = tmp_path / "preview_hair_mesh.bin"
    meta_lean = export_hair_layer_ithm(V_seq, groom, out_lean, fps=25.0, include_normals=False)
    assert out_lean.is_file() and out_lean.with_suffix(".json").is_file()
    assert meta_lean["format"] == "ithaca-mesh/1" and meta_lean["has_normals"] is False
    assert meta_lean["n_frames"] == T and meta_lean["n_verts"] == groom.V_rest.shape[0] and meta_lean["n_tris"] == groom.F.shape[0]
    raw = out_lean.read_bytes()
    magic, ver, nf, nv, nt = struct.unpack("<4sIIII", raw[:20])
    assert (magic, ver, nf, nv, nt) == (b"ITHM", 1, T, groom.V_rest.shape[0], groom.F.shape[0])
    expected_lean_bytes = 20 + nt * 3 * 4 + nv * 2 * 4 + nf * nv * 3 * 4
    assert len(raw) == expected_lean_bytes

    sidecar = json.loads(out_lean.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["hair_mesh_bin"] == str(out_lean.resolve()) and sidecar["hair_style"] == "medium_layered"

    out_norm = tmp_path / "preview_hair_norm.bin"
    meta_norm = export_hair_layer_ithm(V_seq, groom, out_norm, fps=25.0, include_normals=True)
    assert meta_norm["has_normals"] is True
    assert out_norm.stat().st_size == expected_lean_bytes + nf * nv * 3 * 4
