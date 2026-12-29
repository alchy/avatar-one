"""Unit & integration tests for Swing-Twist DQS and dynamic 3D cranial hair (`ITHM` v1) in `export_preview_mesh_bin`."""

from __future__ import annotations

import json
import math
import pathlib
import struct

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.body_assets import find_final_body_rig
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.texture.body_bake import export_preview_mesh_bin
from avatar_one.sdk.head.hair_layer import extract_cranial_scalp_zones
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv


def _read_ithm(
    bin_path: pathlib.Path,
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Read `ITHM` v1 binary mesh (both lean without normals and full with normals)."""
    raw = bin_path.read_bytes()
    magic, ver, n_fr, n_v, n_t = struct.unpack("<4sIIII", raw[:20])
    assert magic == b"ITHM" and ver == 1
    off_f = 20
    off_uv = off_f + n_t * 3 * 4
    off_v = off_uv + n_v * 2 * 4
    off_n = off_v + n_fr * n_v * 3 * 4
    n_bytes = n_fr * n_v * 3 * 4
    assert len(raw) in (off_n, off_n + n_bytes), f"Unexpected ITHM size {len(raw)} vs {off_n}/{off_n + n_bytes}"
    F = np.frombuffer(raw, dtype=np.uint32, count=n_t * 3, offset=off_f).reshape(n_t, 3)
    UV = np.frombuffer(raw, dtype=np.float32, count=n_v * 2, offset=off_uv).reshape(n_v, 2)
    V = np.frombuffer(raw, dtype=np.float32, count=n_fr * n_v * 3, offset=off_v).reshape(n_fr, n_v, 3)
    N = (
        np.frombuffer(raw, dtype=np.float32, count=n_fr * n_v * 3, offset=off_n).reshape(n_fr, n_v, 3)
        if len(raw) == off_n + n_bytes
        else None
    )
    return n_fr, n_v, n_t, F, UV, V, N


def test_preview_export_swing_twist_forearm_pronation(tmp_path: pathlib.Path) -> None:
    """`swing_twist=True` matches rest frame 0 (< 1e-5 m) and reduces forearm twist distortion on frame 1."""
    rig_p = find_final_body_rig()
    if rig_p is None:
        pytest.skip("default_body_rig.npz not present")

    mesh, _, _ = load_full_rig_and_uv(rig_p)
    dix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    q_rest = mesh.q_rest.cpu().numpy().astype(np.float32)

    q = np.stack([q_rest, q_rest.copy()], axis=0)
    q[1, dix["elbow_pronation_l"]] = math.radians(140.0)
    clip = MotionClip(
        frames=np.array([0, 1], dtype=np.int32),
        fps=30.0,
        q=q,
        root_pos=np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (2, 1)),
        root_rot=np.tile(np.array([0.0, np.pi, 0.0], dtype=np.float32), (2, 1)),
        height=float(mesh.h0),
    )

    bin_st = tmp_path / "st_on" / "preview_mesh.bin"
    bin_dqs = tmp_path / "st_off" / "preview_mesh.bin"
    export_preview_mesh_bin(rig_p, clip, bin_st, include_normals=False, swing_twist=True)
    export_preview_mesh_bin(rig_p, clip, bin_dqs, include_normals=False, swing_twist=False)

    nf_st, nv_st, nt_st, F_st, _, V_st, N_st = _read_ithm(bin_st)
    nf_dqs, nv_dqs, nt_dqs, F_dqs, _, V_dqs, N_dqs = _read_ithm(bin_dqs)
    assert (nf_st, nv_st, nt_st) == (nf_dqs, nv_dqs, nt_dqs)
    assert N_st is None and N_dqs is None
    assert np.array_equal(F_st, F_dqs)

    # Rest frame 0 geometry is identical (< 1e-5 m) after per-frame treadmill centroid alignment
    f0_st = V_st[0] - V_st[0].mean(axis=0, keepdims=True)
    f0_dqs = V_dqs[0] - V_dqs[0].mean(axis=0, keepdims=True)
    assert float(np.abs(f0_st - f0_dqs).max()) < 1e-5

    # Pure rest clip matches raw view-space positions (< 1e-5 m)
    rest_clip = MotionClip(
        frames=np.array([0], dtype=np.int32),
        fps=30.0,
        q=q[:1],
        root_pos=clip.root_pos[:1],
        root_rot=clip.root_rot[:1],
        height=float(mesh.h0),
    )
    bin_r_st = tmp_path / "rest_st" / "preview_mesh.bin"
    bin_r_dqs = tmp_path / "rest_dqs" / "preview_mesh.bin"
    export_preview_mesh_bin(rig_p, rest_clip, bin_r_st, include_normals=False, swing_twist=True)
    export_preview_mesh_bin(rig_p, rest_clip, bin_r_dqs, include_normals=False, swing_twist=False)
    _, _, _, _, _, Vr_st, _ = _read_ithm(bin_r_st)
    _, _, _, _, _, Vr_dqs, _ = _read_ithm(bin_r_dqs)
    assert float(np.abs(Vr_st - Vr_dqs).max()) < 1e-5

    # Frame 1 (140 deg forearm pronation): swing-twist drastically lowers peak triangle shear on forearm_l
    forearm_verts = np.flatnonzero(np.linalg.norm(V_st[1] - V_dqs[1], axis=1) > 1e-3)
    assert len(forearm_verts) > 50, "Expected forearm vertices to deform differently under swing-twist"
    tri_mask = np.isin(F_st, forearm_verts).any(axis=1)
    i0, i1 = F_st[tri_mask, 0], F_st[tri_mask, 1]
    e0 = np.maximum(np.linalg.norm(V_dqs[0, i1] - V_dqs[0, i0], axis=-1), 1e-6)
    r_dqs = np.linalg.norm(V_dqs[1, i1] - V_dqs[1, i0], axis=-1) / e0
    r_st = np.linalg.norm(V_st[1, i1] - V_st[1, i0], axis=-1) / e0
    assert float(r_st.max()) < float(r_dqs.max()) - 0.30
    assert float(r_st.min()) > float(r_dqs.min()) + 0.10


def test_preview_export_cranial_hair_layer_and_neck_clearance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`hair_style='medium_layered'` exports aligned `ITHM` v1 hair tracking the head with zero neck penetration."""
    rig_p = find_final_body_rig()
    if rig_p is None:
        pytest.skip("default_body_rig.npz not present")

    mesh, T_all, _ = load_full_rig_and_uv(rig_p)
    assert mesh.n_body is not None
    n_bi = int(mesh.n_body)
    dix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    q_rest = mesh.q_rest.cpu().numpy().astype(np.float32)

    T = 5
    q = np.tile(q_rest[None, :], (T, 1))
    for t in range(T):
        q[t, dix["cervical_flexion"]] = 0.22 * (t / max(T - 1, 1))
        q[t, dix["cervical_twist"]] = 0.42 * math.sin(0.8 * t)
        q[t, dix["atlanto_nod"]] = 0.18 * math.sin(1.1 * t)
    root_pos = np.array([[0.05 * t, 0.0, 3.0 - 0.04 * t] for t in range(T)], dtype=np.float32)
    root_rot = np.array([[0.0, math.pi + 0.12 * t, 0.0] for t in range(T)], dtype=np.float32)
    clip = MotionClip(
        frames=np.arange(T, dtype=np.int32),
        fps=30.0,
        q=q,
        root_pos=root_pos,
        root_rot=root_rot,
        height=float(mesh.h0),
    )

    body_bin = tmp_path / "preview_mesh.bin"
    meta = export_preview_mesh_bin(
        rig_p, clip, body_bin, include_normals=False, hair_style="medium_layered"
    )
    hair_bin = tmp_path / "preview_hair_mesh.bin"
    hair_json = tmp_path / "preview_hair_mesh.json"
    assert hair_bin.is_file() and hair_json.is_file()
    assert meta["hair_mesh_bin"] == str(hair_bin.resolve())
    assert meta["hair_style"] == "medium_layered"

    body_sidecar = json.loads(body_bin.with_suffix(".json").read_text(encoding="utf-8"))
    assert body_sidecar["hair_mesh_bin"] == str(hair_bin.resolve())
    hair_sidecar = json.loads(hair_json.read_text(encoding="utf-8"))
    assert hair_sidecar["format"] == "ithaca-mesh/1"
    assert hair_sidecar["has_normals"] is False
    assert hair_sidecar["hair_style"] == "medium_layered"

    nf_h, nv_h, nt_h, F_hair, UV_hair, V_hair, N_hair = _read_ithm(hair_bin)
    assert nf_h == T and nv_h > 0 and nt_h > 0 and N_hair is None
    assert int(F_hair.max()) < nv_h and np.all(np.isfinite(V_hair))

    head_bin = pathlib.Path(meta["head_mesh_bin"])
    nf_hd, _, _, _, _, V_head, _ = _read_ithm(head_bin)
    assert nf_hd == T

    # Reconstruct exact per-frame rigid head pose in view coords to verify root lock and collision clearance
    h_seg = mesh.seg_names.index("head")
    T_head_rig = (T_all[T_all.min(axis=1) >= n_bi] - n_bi).astype(np.int32)
    q_t = torch.tensor(q, dtype=torch.float32)
    rp_t = torch.tensor(root_pos, dtype=torch.float32)
    rr_t = torch.tensor(Rotation.from_rotvec(root_rot).as_matrix(), dtype=torch.float32)
    H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
    with torch.no_grad():
        V_all = mesh.vertices(rr_t, rp_t, q_t, H_t, swing_twist=True).cpu().numpy()
        Rp_all, Pp_all, _ = mesh.k.fk(rr_t, rp_t, q_t, H_t)
        eye1 = torch.eye(3, dtype=torch.float32)[None]
        z1 = torch.zeros((1, 3), dtype=torch.float32)
        vh_rest = mesh.vertices(eye1, z1, mesh.q_rest[None], H_t[:1])[0, n_bi:].cpu().numpy()
        R0_e, P0_e, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H_t[:1])
    M_view = np.diag([-1.0, 1.0, -1.0])
    V_v = np.einsum("ij,tvj->tvi", M_view, V_all).astype(np.float32)
    cxz = V_v[:, :, [0, 2]].mean(axis=(0, 1))
    shift = np.array([-cxz[0], -float(np.nanmin(V_v[:, :, 1])), -cxz[1]], dtype=np.float64)
    r0_h = R0_e[0, h_seg].cpu().numpy().astype(np.float64)
    p0_h = P0_e[0, h_seg].cpu().numpy().astype(np.float64)
    R_hv = np.einsum("ij,tjk,lk->til", M_view, Rp_all[:, h_seg].cpu().numpy().astype(np.float64), r0_h)
    P_hv = np.einsum("ij,tj->ti", M_view, Pp_all[:, h_seg].cpu().numpy().astype(np.float64)) + shift[None, :]

    vh_local = vh_rest.astype(np.float64) - p0_h[None, :]
    zones = extract_cranial_scalp_zones(vh_local, T_head_rig)
    c_head = zones["cranial_center"].astype(np.float64)
    r_head = float(zones["cranial_radius"])
    c_neck = zones["neck_center"].astype(np.float64)
    r_neck = float(zones["neck_radius"])
    y_min_local, y_max_local = float(vh_local[:, 1].min()), float(vh_local[:, 1].max())

    root_mask = UV_hair[:, 1] <= 1e-4
    assert int(root_mask.sum()) == 96 * 2
    roots_local_0 = (V_hair[0, root_mask].astype(np.float64) - P_hv[0][None, :]) @ R_hv[0]
    # All hair roots remain strictly on the upper cranial scalp above jaw/neck (unobstructed neck)
    assert float(roots_local_0[:, 1].min()) > y_min_local + 0.45 * (y_max_local - y_min_local)

    for t in range(T):
        Vt = V_hair[t].astype(np.float64)
        # 1) Root centerlines sit flush on animated head surface (~2 mm loft, < 3.5 mm) and lock rigidly (< 1e-4 m)
        root_mid = Vt[root_mask].reshape(-1, 2, 3).mean(axis=1)
        dists_to_head, _ = cKDTree(V_head[t]).query(root_mid, k=1)
        assert float(dists_to_head.max()) < 0.0035, f"Frame {t}: hair roots drifted ({dists_to_head.max():.4f} m)"
        pred_roots = roots_local_0 @ R_hv[t].T + P_hv[t][None, :]
        assert float(np.linalg.norm(Vt[root_mask] - pred_roots, axis=1).max()) < 1e-4
        # 2) Zero cranial & anatomical neck collision penetration on every frame
        c_ht = R_hv[t] @ c_head + P_hv[t]
        c_nt = R_hv[t] @ c_neck + P_hv[t]
        assert float(np.linalg.norm(Vt - c_ht[None, :], axis=1).min()) >= r_head - 1e-4
        assert float(np.linalg.norm(Vt - c_nt[None, :], axis=1).min()) >= r_neck - 1e-4

    # Env var `AVATAR_ONE_HAIR_STYLE` activates hair when `hair_style=None`; explicit `"off"` suppresses it
    clip2 = MotionClip(
        frames=clip.frames[:2], fps=clip.fps, q=q[:2], root_pos=root_pos[:2], root_rot=root_rot[:2], height=clip.height
    )
    monkeypatch.setenv("AVATAR_ONE_HAIR_STYLE", "short_crop")
    env_dir = tmp_path / "env_hair"
    meta_env = export_preview_mesh_bin(rig_p, clip2, env_dir / "preview_mesh.bin", include_normals=False)
    assert meta_env["hair_style"] == "short_crop" and pathlib.Path(meta_env["hair_mesh_bin"]).is_file()

    off_dir = tmp_path / "off_hair"
    meta_off = export_preview_mesh_bin(
        rig_p, clip2, off_dir / "preview_mesh.bin", include_normals=False, hair_style="off"
    )
    assert "hair_mesh_bin" not in meta_off and not (off_dir / "preview_hair_mesh.bin").exists()
