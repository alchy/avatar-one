"""Testy fitu 3D tvaru těla (DQS `bone` + `girth`) proti Přesnému obrysu (`sdk.fit.body_shape`)."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import (
    BodyShapeResult,
    extract_clean_silhouette,
    fit_dqs_body_shape,
)
from avatar_one.sdk.nn.mesh import Mesh
from avatar_one.sdk.runtime.preview import _find_base_rig

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_extract_clean_silhouette_preserves_inner_hole():
    # Bílé studiové pozadí s tmavou postavou ve tvaru "A" (vnitřní díra mezi nohama)
    bgr = np.full((240, 160, 3), 250, dtype=np.uint8)
    cv2.rectangle(bgr, (55, 30), (105, 130), (40, 50, 60), -1)   # trup
    cv2.rectangle(bgr, (55, 130), (72, 220), (40, 50, 60), -1)   # levá noha
    cv2.rectangle(bgr, (88, 130), (105, 220), (40, 50, 60), -1)  # pravá noha

    mask, spline = extract_clean_silhouette(bgr)
    assert mask.shape == (240, 160)
    assert mask[80, 80] == 255   # trup je popředí
    assert mask[180, 62] == 255  # levá noha je popředí
    assert mask[180, 80] == 0    # mezera mezi nohama musí zůstat průhledná!
    assert len(spline) >= 20


def test_body_shape_result_serialization():
    res = BodyShapeResult(
        bone=np.ones(12, dtype=np.float32),
        girth=np.ones(9, dtype=np.float32),
        iou_before=0.72,
        iou_after=0.81,
        outline_err_before_px=11.0,
        outline_err_after_px=7.2,
        views_used=4,
    )
    d = res.to_dict()
    assert d["format"] == "ithaca-body-shape/1"
    assert len(d["bone_vec"]) == 12
    assert len(d["girth_vec"]) == 9
    assert d["iou_after"] > d["iou_before"]


def test_fit_dqs_body_shape_improves_or_keeps_iou():
    rig_p = _find_base_rig()
    if rig_p is None:
        return  # V prostředí bez base_rig.npz přeskočit
    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    T = 4
    q = np.zeros((T, 40), dtype=np.float32)
    rp = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    rr = np.tile(np.array([0.0, np.pi, 0.0], dtype=np.float32), (T, 1))
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    cam = Camera(width=320, height=480, f=550.0, cx=160.0, cy=240.0)
    cams = [cam] * T

    # Syntetické obrázky: vyprojektujeme mírně štíhlejší DQS mesh jako cílový obrys na bílém pozadí
    import torch
    from scipy.spatial.transform import Rotation
    g_gt = torch.full((T, 9), 0.85, dtype=torch.float32)
    rr_m = torch.tensor(Rotation.from_rotvec(rr).as_matrix(), dtype=torch.float32)
    with torch.no_grad():
        V_gt = mesh.vertices(rr_m, torch.tensor(rp), torch.tensor(q), torch.full((T,), 1.70), girth=g_gt).numpy()
    F_np = mesh.T.numpy()
    frames_bgr = []
    for t in range(T):
        img = np.full((480, 320, 3), 252, dtype=np.uint8)
        uv, _ = cam.project(V_gt[t])
        for tri in np.round(uv[F_np]).astype(np.int32):
            cv2.fillConvexPoly(img, tri, (60, 80, 110))
        frames_bgr.append(img)

    res = fit_dqs_body_shape(mesh, clip, cams, frames_bgr, n_views=2, steps=15)
    assert res.iou_after >= res.iou_before
    assert res.girth.shape == (9,)
    assert res.bone.shape == (12,)
