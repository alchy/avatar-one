"""Unit testy pro dvoukolové siluetové dotažení `refine_shape_silhouette` (Kolo 2a + 2b)."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest
import torch

from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.nn.infer import _find_coarse_rig
from avatar_one.sdk.nn.refine import refine_shape_silhouette


def _render_mask(mesh: Mesh, R: np.ndarray, pel: np.ndarray, q: np.ndarray,
                 bone: np.ndarray, girth: np.ndarray, f: float, cx: float, cy: float,
                 H_img: int, W_img: int, height_m: float = 1.70) -> np.ndarray:
    T = len(q)
    off0 = mesh.k.offset[0] * height_m
    Rt = torch.as_tensor(R, dtype=torch.float32)
    pt = torch.as_tensor(pel, dtype=torch.float32)
    qt = torch.as_tensor(q, dtype=torch.float32)
    Hh = torch.full((T,), height_m, dtype=torch.float32)
    bt = torch.as_tensor(bone, dtype=torch.float32)[None].expand(T, -1)
    gt = torch.as_tensor(girth, dtype=torch.float32)[None].expand(T, -1)
    with torch.no_grad():
        V = mesh.vertices(Rt, pt - (Rt @ off0), qt, Hh, bone=bt, girth=gt).numpy()
    F_tri = mesh.T.numpy()
    masks = {}
    for t in range(T):
        zv = np.maximum(V[t, :, 2], 0.1)
        uv = np.stack([f * V[t, :, 0] / zv + cx, f * V[t, :, 1] / zv + cy], -1)
        m = np.zeros((H_img, W_img), dtype=np.uint8)
        for tr in np.round(uv[F_tri]).astype(np.int32):
            cv2.fillConvexPoly(m, tr, 1)
        masks[t] = m > 0
    return masks


def test_refine_shape_silhouette_recovers_depth_and_improves_iou() -> None:
    rig_p = _find_coarse_rig()
    if rig_p is None:
        pytest.skip("base_rig.npz není k dispozici")
    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    T = 10
    D = len(mesh.k.t.dofs)
    q_gt = np.zeros((T, D), dtype=np.float32)
    R_gt = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    pel_gt = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    bone_gt = np.ones(12, dtype=np.float32)
    girth_gt = np.ones(9, dtype=np.float32)
    f, cx, cy = 420.0, 160.0, 120.0
    H_img, W_img = 240, 320

    gt_masks = _render_mask(mesh, R_gt, pel_gt, q_gt, bone_gt, girth_gt, f, cx, cy, H_img, W_img)

    # Rozladíme hloubku (+10 %) a obvody (0.85x) → Kolo 2a/2b musí zlepšit IoU
    pel_bad = pel_gt * 1.10
    girth_bad = np.full(9, 0.85, dtype=np.float32)
    bad_masks = _render_mask(mesh, R_gt, pel_bad, q_gt, bone_gt, girth_bad, f, cx, cy, H_img, W_img)
    iou_before = float(np.mean([(bad_masks[t] & gt_masks[t]).sum() / max((bad_masks[t] | gt_masks[t]).sum(), 1) for t in range(T)]))

    q_out, R_out, pel_out, bone_out, girth_out = refine_shape_silhouette(
        q_gt, R_gt, pel_bad, bone_gt, girth_bad,
        frames=np.arange(T, dtype=np.int32),
        f_t=np.full(T, f, dtype=np.float32),
        cx_t=np.full(T, cx, dtype=np.float32),
        cy_t=np.full(T, cy, dtype=np.float32),
        masks=gt_masks,
        mask_scale=1.0,
        mesh=mesh,
        steps_shape=14,
        steps_pose=8,
        n_frames=8,
    )

    after_masks = _render_mask(mesh, R_out, pel_out, q_out, bone_out, girth_out, f, cx, cy, H_img, W_img)
    iou_after = float(np.mean([(after_masks[t] & gt_masks[t]).sum() / max((after_masks[t] | gt_masks[t]).sum(), 1) for t in range(T)]))

    assert np.isfinite(q_out).all() and np.isfinite(pel_out).all()
    assert iou_after > iou_before + 0.03, f"Očekáváno zlepšení IoU: {iou_before:.3f} -> {iou_after:.3f}"
