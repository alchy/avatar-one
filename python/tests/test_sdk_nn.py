"""Samostatné testy modulu `avatar_one.sdk.nn` (FitNet, torch FK, refine, predict_clip -> MotionClip)."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core import Pose, keypoint_positions, load_template
from avatar_one.sdk.nn import (
    Kin, build_model, clean_detections, predict_clip, refine_segment, rotvec_to_R, solve_root_ls, viterbi,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def test_torch_kin_matches_sdk_core():
    kin = Kin(TPL)
    rng = np.random.default_rng(11)
    lo, hi = TPL.rom
    for _ in range(5):
        q = rng.uniform(lo * 0.5, hi * 0.5)
        rv = rng.normal(scale=0.5, size=3)
        rp = rng.normal(scale=0.5, size=3)
        H = 1.72
        ref = keypoint_positions(TPL, Pose(rp, rv, q, H))
        qt = torch.tensor(q, dtype=torch.float32)[None]
        Rt = rotvec_to_R(torch.tensor(rv, dtype=torch.float32)[None])
        pt = torch.tensor(rp, dtype=torch.float32)[None]
        Ht = torch.tensor([H], dtype=torch.float32)
        Rw, Pw, sf = kin.fk(Rt, pt, qt, Ht)
        kp = kin.keypoints(Rw, Pw, sf, Ht)[0].numpy()
        assert np.allclose(kp, ref, atol=1e-5)


def test_viterbi_blocks_180_flip():
    T, K = 6, 2
    cost = np.zeros((T, K), dtype=np.float32)
    cost[:3, 0] = 0.0
    cost[:3, 1] = 2.0
    cost[3:, 0] = 0.5  # mírně dražší emise, ale bez skoku R
    cost[3:, 1] = 0.0
    q = np.zeros((T, K, 40), dtype=np.float32)
    order = np.zeros((T, K, 6), dtype=bool)
    R = np.zeros((T, K, 3, 3), dtype=np.float32)
    R[:, 0] = np.eye(3)
    R[:, 1] = np.diag([-1.0, 1.0, -1.0])  # otočeno o 180° kolem Y
    path = viterbi(cost, q, order, w_q=1.0, w_o=2.0, R_hyp=R, w_r=2.0)
    assert np.all(path == 0)


def test_clean_detections_and_telephoto_root_ls():
    kin = Kin(TPL)
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    q = np.zeros((T, 40), dtype=np.float32)
    R = np.tile(np.diag([1.0, -1.0, -1.0]).astype(np.float32), (T, 1, 1))
    pel_gt = np.tile(np.array([0.8, -0.1, 20.0], dtype=np.float32), (T, 1))
    f_t = np.full(T, 4000.0, dtype=np.float32)
    cx_t = np.full(T, 960.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)
    Rw, Pw, sf = kin.fk(torch.tensor(R), torch.zeros(T, 3), torch.tensor(q), torch.full((T,), 1.70))
    kp_loc = (kin.keypoints(Rw, Pw, sf, torch.full((T,), 1.70)) - Pw[:, :1]).numpy()
    X = kp_loc + pel_gt[:, None, :]
    uv = np.stack([f_t[:, None] * X[..., 0] / X[..., 2] + cx_t[:, None],
                   f_t[:, None] * X[..., 1] / X[..., 2] + cy_t[:, None]], -1)
    sc = np.ones((T, 25), dtype=np.float32)
    # vložit 1snímkový výkyv
    uv_noisy = uv.copy()
    uv_noisy[5, ix["wrist_l"]] += np.array([250.0, -200.0], dtype=np.float32)
    uv_c, w_c = clean_detections(uv_noisy, sc, ix)
    assert w_c[5, ix["wrist_l"]] == 0.0
    pel_est = solve_root_ls(kp_loc, uv_c, w_c, f_t, cx_t, cy_t, lam_smooth=0.0)
    assert np.allclose(pel_est, pel_gt, atol=1e-2)


def test_refine_and_predict_clip_returns_motion_clip():
    torch.set_num_threads(1)
    kin = Kin(TPL)
    m = build_model("gru", "vec").eval()
    T = 16
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-200, 200, 25)[None, :]
    sc = np.ones((T, 25), dtype=np.float32)
    mc = predict_clip(
        kp2d, sc, np.full(T, 1200.0), np.full(T, 960.0), np.full(T, 540.0),
        m, kin=kin, fps=30.0, refine_steps=5,
        ground_R=Rotation.from_euler("x", 0.05).as_matrix(),
    )
    assert mc.q.shape == (T, 40)
    assert mc.root_pos.shape == (T, 3)
    assert mc.root_rot.shape == (T, 3)
    assert mc.contact_pts.shape == (T, 4)
    assert mc.contact_feet.shape == (T, 2)
    assert mc.solver == "fitnet/1+refine"
