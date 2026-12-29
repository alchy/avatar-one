"""Testy vynucení uniformní škály napříč SDK a podpory Gen 3 `STJointFitNet` (`sttr-cnn` / `sttr-vec`)."""

from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.constants import BODY, BONES, allow_nonuniform_body_shape
from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import find_fitnet_checkpoint
from avatar_one.sdk.fit.body_shape import fit_dqs_body_shape
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.infer import predict_clip
from avatar_one.sdk.nn.model_sttr import build_cnn_mask_crops
from avatar_one.sdk.runtime.preview import _find_body_rig


def test_fit_dqs_body_shape_lock_shape_only_optimizes_uniform_scale():
    """Při `lock_shape=True` zůstávají všechny kosti i obvody přesně 1.0 a mění se jen celková škála."""
    rig_p = _find_body_rig()
    if rig_p is None:
        pytest.skip("Chybí výchozí rig těla (default_body_rig.npz / base_rig.npz)")
    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    t_len = 3
    q = np.zeros((t_len, 40), dtype=np.float32)
    rp = np.tile(np.array([0.0, 0.0, 3.6], dtype=np.float32), (t_len, 1))
    rr = np.tile(np.array([0.0, np.pi, 0.0], dtype=np.float32), (t_len, 1))
    clip = MotionClip(frames=np.arange(t_len), fps=30.0, q=q, root_pos=rp, root_rot=rr, height=1.70)
    cam = Camera(width=320, height=480, f=550.0, cx=160.0, cy=240.0, R=np.diag([-1.0, -1.0, 1.0]))
    cams = [cam] * t_len

    # Cílová postava je čistě uniformně o 8 % větší (height = 1.836 m, bone=1, girth=1)
    rr_m = torch.tensor(Rotation.from_rotvec(rr).as_matrix(), dtype=torch.float32)
    with torch.no_grad():
        v_gt = mesh.vertices(rr_m, torch.tensor(rp), torch.tensor(q), torch.full((t_len,), 1.70 * 1.08)).numpy()
    f_np = mesh.T.numpy()
    frames_bgr = []
    masks = []
    for ti in range(t_len):
        img = np.full((480, 320, 3), 252, dtype=np.uint8)
        msk = np.zeros((480, 320), dtype=np.uint8)
        uv, _ = cam.project(v_gt[ti])
        for tri in np.round(uv[f_np]).astype(np.int32):
            cv2.fillConvexPoly(img, tri, (60, 80, 110))
            cv2.fillConvexPoly(msk, tri, 255)
        frames_bgr.append(img)
        masks.append(msk)

    res = fit_dqs_body_shape(mesh, clip, cams, frames_bgr, n_views=3, steps=25, masks=masks, lock_shape=True)
    np.testing.assert_allclose(res.bone, np.ones(len(BONES), dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(res.girth, np.ones(len(BODY), dtype=np.float32), atol=1e-6)
    assert res.scale > 1.02
    assert res.iou_after >= res.iou_before
    d = res.to_dict()
    assert d["scale"] == round(float(res.scale), 4)


def test_allow_nonuniform_body_shape_env_toggle(monkeypatch):
    monkeypatch.delenv("AVATAR_ONE_NONUNIFORM_SHAPE", raising=False)
    assert allow_nonuniform_body_shape() is False
    monkeypatch.setenv("AVATAR_ONE_NONUNIFORM_SHAPE", "1")
    assert allow_nonuniform_body_shape() is True
    monkeypatch.setenv("AVATAR_ONE_NONUNIFORM_SHAPE", "0")
    assert allow_nonuniform_body_shape() is False


def test_sttr_gen3_model_checkpoint_roundtrip_and_predict_clip():
    """Generace 3 (`sttr-cnn`) projde sestavením, `load_checkpoint` i `predict_clip` s uniformním tvarem."""
    m = FN.build_model("sttr", "cnn", img_weight=2.0 / 3.0).eval()
    ck = {
        "variant": "sttr-cnn",
        "img_weight": 2.0 / 3.0,
        "state": {k: v.cpu() for k, v in m.state_dict().items()},
    }
    m_loaded = FN.load_checkpoint(ck, device="cpu").eval()
    assert m_loaded.variant == {"core": "sttr", "img": "cnn"}

    kin = Kin()
    t_len = 8
    kp2d = np.tile(np.linspace([910.0, 260.0], [980.0, 860.0], 25, dtype=np.float32)[None], (t_len, 1, 1))
    score = np.full((t_len, 25), 0.9, dtype=np.float32)
    f_t = np.full(t_len, 1100.0, dtype=np.float32)
    cx_t = np.full(t_len, 960.0, dtype=np.float32)
    cy_t = np.full(t_len, 540.0, dtype=np.float32)
    masks = {ti: np.pad(np.ones((200, 70), dtype=bool), ((40, 30), (100, 100))) for ti in range(t_len)}

    crops = build_cnn_mask_crops(
        np.arange(t_len, dtype=np.int32),
        (kp2d - np.stack([cx_t[:, None], cy_t[:, None]], -1)) / f_t[:, None, None],
        score,
        f_t,
        cx_t,
        cy_t,
        masks,
        mask_scale=0.25,
        crop_hw=(128, 128),
    )
    assert crops.shape == (1, t_len, 5, 128, 128)
    assert float(crops[:, :, 0].max()) > 0.5

    clip = predict_clip(
        kp2d, score, f_t, cx_t, cy_t, m_loaded, kin=kin,
        refine_steps=0, silhouette_steps=0, masks=masks, mask_scale=0.25,
    )
    assert clip.T == t_len
    assert clip.q.shape == (t_len, FN.N_DOF)
    assert clip.meta["fitnet_shape"]["bone_vec"] == [1.0] * len(BONES)
    assert clip.meta["fitnet_shape"]["girth_vec"] == [1.0] * len(BODY)

    # Pokud je k dispozici reálný Gen 3 checkpoint, ověříme i jeho přímé načtení
    real_gen3 = find_fitnet_checkpoint("m9_gen3_m2_core_anat")
    if real_gen3 is not None and real_gen3.is_file():
        ck_real = torch.load(real_gen3, weights_only=False, map_location="cpu")
        m_real = FN.load_checkpoint(ck_real, device="cpu").eval()
        assert m_real.variant == {"core": "sttr", "img": "cnn"}
        with torch.no_grad():
            out = m_real(
                torch.zeros(1, 6, 125),
                torch.zeros(1, 6, 5, 128, 128),
                torch.zeros(1, 6, 16),
                torch.zeros(1, 21),
            )
        assert out["hyp"].shape == (1, 6, 1, FN.D_HYP)
