"""Testy L/R symetrické disambiguace končetin přes Z-bufferovaný 2D tok DQS meshe."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.infer import _find_coarse_rig
from avatar_one.sdk.nn.lr_flow_disambig import (
    _GROUP_LEGS,
    _triangle_groups,
    disambiguate_lr_by_flow,
    rasterize_mesh_flow,
    swap_limb_dofs,
)


def test_swap_limb_dofs_involution_and_disjoint() -> None:
    kin = Kin()
    rng = np.random.default_rng(7)
    lo = kin.rom_lo.cpu().numpy()
    hi = kin.rom_hi.cpu().numpy()
    q = rng.uniform(lo, hi, size=(10, len(lo))).astype(np.float32)

    q_legs = swap_limb_dofs(q, kin, "legs")
    assert np.allclose(swap_limb_dofs(q_legs, kin, "legs"), q)
    assert np.all(q_legs >= lo - 1e-6) and np.all(q_legs <= hi + 1e-6)

    q_arms = swap_limb_dofs(q, kin, "arms")
    assert np.allclose(swap_limb_dofs(q_arms, kin, "arms"), q)
    assert np.all(q_arms >= lo - 1e-6) and np.all(q_arms <= hi + 1e-6)
    # Nohy a ruce jsou disjunktní
    assert not np.allclose(q_legs, q)
    assert not np.allclose(q_arms, q)


def test_rasterize_mesh_flow_zbuffer_front_occludes_back() -> None:
    # Dva překrývající se trojúhelníky před kamerou: přední (z=2.0) jede +6 px, zadní (z=3.0) jede -6 px
    W, H = 80, 80
    fx, cx, cy = 100.0, 40.0, 40.0
    # Trojúhelník 0 (zadní, z=3.0)
    V0_back = np.array([[-0.6, -0.6, 3.0], [0.6, -0.6, 3.0], [0.0, 0.6, 3.0]], dtype=np.float32)
    V1_back = V0_back + np.array([-0.18, 0.0, 0.0], dtype=np.float32)  # du = -6 px
    # Trojúhelník 1 (přední, z=2.0)
    V0_front = np.array([[-0.4, -0.4, 2.0], [0.4, -0.4, 2.0], [0.0, 0.4, 2.0]], dtype=np.float32)
    V1_front = V0_front + np.array([0.12, 0.0, 0.0], dtype=np.float32)  # du = +6 px

    # Orientace n_z < 0 v OpenCV kameře (+x vpravo, +y dolů, +z dopředu): (p1-p0)x(p2-p0) má z < 0 -> prohodit [0, 2, 1]
    V0 = np.vstack([V0_back, V0_front])
    V1 = np.vstack([V1_back, V1_front])
    faces = np.array([[0, 2, 1], [3, 5, 4]], dtype=np.int64)
    tri_grp = np.array([_GROUP_LEGS, _GROUP_LEGS], dtype=np.uint8)

    flow, grp = rasterize_mesh_flow(V0, V1, faces, tri_grp, fx, cx, cy, fx, cx, cy, 1.0, W, H)
    # Středový pixel (40, 40) musí nést tok předního trojúhelníku (+6 px), ne zadního (-6 px)
    assert grp[40, 40] == _GROUP_LEGS
    assert flow[40, 40, 0] > 4.0


def test_disambiguate_lr_recovers_swapped_legs_and_skips_frontal() -> None:
    rig_p = _find_coarse_rig()
    if rig_p is None:
        pytest.skip("Chybí výchozí rig těla pro DQS mesh")

    kin = Kin()
    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    T = 16
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}

    # Boční chůze (yaw = 85° v OpenCV kameře, aby levá a pravá noha byly v zákrytu)
    q_gt = np.zeros((T, len(kin.t.dofs)), dtype=np.float32)
    q_gt[:, dix["hip_flexion_l"]] = 0.55 * np.sin(2.0 * np.pi * t)
    q_gt[:, dix["hip_flexion_r"]] = -0.55 * np.sin(2.0 * np.pi * t)
    q_gt[:, dix["knee_flexion_l"]] = np.maximum(0.0, -0.45 * np.cos(2.0 * np.pi * t))
    q_gt[:, dix["knee_flexion_r"]] = np.maximum(0.0, 0.45 * np.cos(2.0 * np.pi * t))

    Rx180 = Rotation.from_euler("x", np.pi).as_matrix().astype(np.float32)
    Ry_side = Rotation.from_euler("y", np.deg2rad(85.0)).as_matrix().astype(np.float32)
    R_side = np.repeat((Rx180 @ Ry_side)[None], T, axis=0).astype(np.float32)
    pel = np.repeat(np.array([[0.0, 0.0, 3.0]], dtype=np.float32), T, axis=0)
    bone = np.ones(len(FN.BONES), dtype=np.float32)
    girth = np.ones(len(FN.BODY), dtype=np.float32)
    frames = np.arange(T, dtype=np.int32)
    f_t = np.full(T, 900.0, dtype=np.float32)
    cx_t = np.full(T, 180.0, dtype=np.float32)
    cy_t = np.full(T, 140.0, dtype=np.float32)

    off0 = kin.offset[0] * 1.70
    with torch.no_grad():
        qt = torch.as_tensor(q_gt)
        Rt = torch.as_tensor(R_side)
        pt = torch.as_tensor(pel)
        bt = torch.as_tensor(bone)[None].expand(T, -1)
        gt = torch.as_tensor(girth)[None].expand(T, -1)
        Hh = torch.full((T,), 1.70)
        Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0), qt, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh).numpy()
        V_gt = mesh.vertices(Rt, pt - (Rt @ off0), qt, Hh, bone=bt, girth=gt).numpy()

    uv_obs = np.stack([
        f_t[:, None] * kp3[..., 0] / kp3[..., 2] + cx_t[:, None],
        f_t[:, None] * kp3[..., 1] / kp3[..., 2] + cy_t[:, None],
    ], axis=-1).astype(np.float32)
    w_obs = np.ones((T, kp3.shape[1]), dtype=np.float32)

    # Syntetická video pair_cache s přesným GT tokem z V_gt (včetně Z-buffer okluze)
    W, H_img = 360, 280
    faces_np = mesh.T.cpu().numpy()
    tri_grp = _triangle_groups(mesh)
    rng = np.random.default_rng(123)
    base_tex = rng.uniform(0.2, 0.8, size=(H_img, W, 3)).astype(np.float32)

    pair_cache = {}
    for ti in range(T - 1):
        F_gt, _ = rasterize_mesh_flow(
            V_gt[ti], V_gt[ti + 1], faces_np, tri_grp,
            float(f_t[ti]), float(cx_t[ti]), float(cy_t[ti]),
            float(f_t[ti + 1]), float(cx_t[ti + 1]), float(cy_t[ti + 1]),
            1.0, W, H_img,
        )
        pair_cache[(int(frames[ti]), int(frames[ti + 1]))] = {
            "im0": base_tex,
            "im1": base_tex,
            "fwd": F_gt,
            "fb_ok": np.ones((H_img, W), dtype=bool),
            "w_tex": np.ones((H_img, W), dtype=np.float32),
        }

    # Předáme PROHOZENÉ nohy + kontakty → musí je opravit zpět na GT!
    q_wrong = swap_limb_dofs(q_gt, kin, "legs")
    cp_gt = np.tile(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), (T, 1))
    cp_wrong = cp_gt[:, [1, 0, 3, 2]].copy()

    q_out, _, _, cp_out, info = disambiguate_lr_by_flow(
        q_wrong, R_side, pel, bone, girth, frames, f_t, cx_t, cy_t,
        uv_obs, w_obs, kin, mesh,
        pair_cache=pair_cache, pair_scale=1.0, pair_W=W, pair_H=H_img,
        cp_model=cp_wrong,
    )
    assert info["swapped_legs"] is True
    assert info["swapped_arms"] is False
    assert np.allclose(q_out, q_gt, atol=1e-5)
    assert cp_out is not None and np.allclose(cp_out, cp_gt)

    # Čelní pohled (yaw = 0°): musí přeskočit (zero-regression)
    R_front = np.repeat(Rx180[None], T, axis=0).astype(np.float32)
    with torch.no_grad():
        Rw_f, Pw_f, sf_f = kin.fk(torch.as_tensor(R_front), pt - (torch.as_tensor(R_front) @ off0), qt, Hh, bt)
        kp3_f = kin.keypoints(Rw_f, Pw_f, sf_f, Hh).numpy()
    uv_front = np.stack([
        f_t[:, None] * kp3_f[..., 0] / kp3_f[..., 2] + cx_t[:, None],
        f_t[:, None] * kp3_f[..., 1] / kp3_f[..., 2] + cy_t[:, None],
    ], axis=-1).astype(np.float32)
    q_front_out, _, _, _, info_f = disambiguate_lr_by_flow(
        q_wrong, R_front, pel, bone, girth, frames, f_t, cx_t, cy_t,
        uv_front, w_obs, kin, mesh,
        pair_cache=pair_cache, pair_scale=1.0, pair_W=W, pair_H=H_img,
    )
    assert info_f["status"] == "skipped"
    assert info_f["reason"] == "unambiguous_frontal"
    assert np.array_equal(q_front_out, q_wrong)
