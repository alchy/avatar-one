"""Testy obousměrné propagace pózy od snímku s nejmenším lossem vpřed i vzad."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.anchor_propagate import _eval_per_frame_loss, bidirectional_anchor_warmstart
from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn.refine import refine_segment, solve_root_ls


def _make_synthetic_sequence(kin: Kin, T: int = 12):
    D = len(kin.t.dofs)
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    q_gt = np.zeros((T, D), dtype=np.float32)
    q_gt[:, 0] = 0.08 * np.sin(2.0 * np.pi * t)
    if D > 6:
        q_gt[:, 6] = 0.25 * np.sin(2.0 * np.pi * t)

    # Mírná plynulá rotace kolem Y v OpenCV kameře
    rv = np.stack([np.zeros(T), 0.15 * np.sin(np.pi * t), np.zeros(T)], axis=-1)
    R_gt = Rotation.from_rotvec(rv).as_matrix().astype(np.float32)
    # OpenCV kamera: +Y dolů, takže postava stojící vzpřímeně má rotaci 180° kolem X
    Rx180 = Rotation.from_euler("x", np.pi).as_matrix().astype(np.float32)
    R_gt = np.einsum("ij,njk->nik", Rx180, R_gt).astype(np.float32)
    pel_gt = np.stack([0.12 * t, np.zeros(T), np.full(T, 3.2)], axis=-1).astype(np.float32)
    bone = np.ones(len(FN.BONES), dtype=np.float32)

    f_t = np.full(T, 1200.0, dtype=np.float32)
    cx_t = np.full(T, 960.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)

    with torch.no_grad():
        qt = torch.as_tensor(q_gt)
        Rt = torch.as_tensor(R_gt)
        pt = torch.as_tensor(pel_gt)
        bt = torch.as_tensor(bone)[None].expand(T, -1)
        Hh = torch.full((T,), 1.70)
        off0 = kin.offset[0] * 1.70
        Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0), qt, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh).numpy()

    uv_obs = np.stack([
        f_t[:, None] * kp3[..., 0] / kp3[..., 2] + cx_t[:, None],
        f_t[:, None] * kp3[..., 1] / kp3[..., 2] + cy_t[:, None],
    ], axis=-1).astype(np.float32)
    w_obs = np.ones((T, kp3.shape[1]), dtype=np.float32)
    return q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t


def test_bidirectional_propagation_repairs_bad_start_and_end_frames() -> None:
    kin = Kin()
    q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t = _make_synthetic_sequence(kin, T=12)

    q_bad = q_gt.copy()
    R_bad = R_gt.copy()
    pel_bad = pel_gt.copy()

    # Rozbijeme začátek (0, 1, 2) i konec (9, 10, 11) otočením o 180° + špatnými klouby
    Ry180 = Rotation.from_euler("y", np.pi).as_matrix().astype(np.float32)
    bad_frames = [0, 1, 2, 9, 10, 11]
    for bf in bad_frames:
        R_bad[bf] = R_gt[bf] @ Ry180
        q_bad[bf] = np.clip(q_gt[bf] + 0.7, -1.0, 1.0)
        pel_bad[bf] = pel_gt[bf] + np.array([0.4, -0.3, 0.8], dtype=np.float32)

    loss_before = _eval_per_frame_loss(
        q_bad, R_bad, pel_bad, bone, uv_obs, w_obs, f_t, cx_t, cy_t,
        np.full(12, 500.0, np.float32), kin, 1.70,
    )
    q_fix, R_fix, pel_fix, info = bidirectional_anchor_warmstart(
        q_bad, R_bad, pel_bad, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, solve_root_ls,
        polish_steps=14,
    )
    loss_after = _eval_per_frame_loss(
        q_fix, R_fix, pel_fix, bone, uv_obs, w_obs, f_t, cx_t, cy_t,
        np.full(12, 500.0, np.float32), kin, 1.70,
    )

    assert 3 <= info["anchor_idx"] <= 8
    assert info["repaired"] == len(bad_frames)
    for bf in bad_frames:
        assert loss_after[bf] < loss_before[bf] * 0.25
        # Zkontrolovat, že orientace už není otočená o 180° (trace(R_gt^T R_fix) > 2.0)
        tr = float(np.trace(R_gt[bf].T @ R_fix[bf]))
        assert tr > 2.0, f"Frame {bf} zůstala otočená (trace={tr:.2f})"


def test_zero_regression_when_all_frames_good() -> None:
    kin = Kin()
    q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t = _make_synthetic_sequence(kin, T=10)
    q_out, R_out, pel_out, info = bidirectional_anchor_warmstart(
        q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, solve_root_ls,
    )
    assert info["repaired"] == 0
    assert np.array_equal(q_out, q_gt)
    assert np.array_equal(R_out, R_gt)
    assert np.array_equal(pel_out, pel_gt)


def test_occluded_frame_inherits_neighbor() -> None:
    kin = Kin()
    q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t = _make_synthetic_sequence(kin, T=8)
    w_occ = w_obs.copy()
    w_occ[6] = 0.0
    q_bad = q_gt.copy()
    q_bad[6] = 1.5

    q_fix, R_fix, pel_fix, info = bidirectional_anchor_warmstart(
        q_bad, R_gt, pel_gt, bone, uv_obs, w_occ, f_t, cx_t, cy_t, kin, solve_root_ls,
    )
    assert info["repaired"] >= 1
    assert np.allclose(q_fix[6], q_fix[5])


def test_refine_segment_uses_bidirectional_anchor_on_corrupted_frame() -> None:
    kin = Kin()
    q_gt, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t = _make_synthetic_sequence(kin, T=10)
    Ry180 = Rotation.from_euler("y", np.pi).as_matrix().astype(np.float32)
    R_bad = R_gt.copy()
    R_bad[0] = R_gt[0] @ Ry180
    q_bad = q_gt.copy()
    q_bad[0] = q_gt[0] + 0.6

    q_ref, R_ref, pel_ref = refine_segment(
        q_bad, R_bad, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t, kin, steps=12,
    )
    tr0 = float(np.trace(R_gt[0].T @ R_ref[0]))
    assert tr0 > 2.0, f"refine_segment neopravil otočený snímek 0 (trace={tr0:.2f})"
