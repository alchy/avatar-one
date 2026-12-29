"""Testy fitu 3D tvaru těla (DQS `bone` + `girth`) proti Přesnému obrysu (`sdk.fit.body_shape`)."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest

from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.body_shape import (
    BodyShapeResult,
    extract_clean_silhouette,
    fit_dqs_body_shape,
)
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
        pytest.skip("base_rig.npz není v prostředí k dispozici")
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


def test_tricolor_vertical_slices_and_exponential_frame_penalty():
    """3-zone vertical slice audit (head/torso/legs) isolates zone errors and penalizes sharp deviations exponentially."""
    import numpy as np
    from avatar_one.sdk.fit.body_shape import measure_tricolor_vertical_slices

    H, W = 240, 160
    gt = np.zeros((H, W), dtype=np.uint8)
    # Full standing silhouette y in [20, 220], x in [60, 100]
    gt[20:220, 60:100] = 255

    # 1) Exact match -> 0 error, 0 exponential penalty, weight 1.0
    a0 = measure_tricolor_vertical_slices(gt, gt, n_slices=24)
    assert a0.exp_penalty == 0.0
    assert a0.frame_weight == 1.0
    assert a0.head_err == 0.0 and a0.torso_err == 0.0 and a0.legs_err == 0.0

    # 2) Shift ONLY torso zone moderately (+12 px) vs sharply (+28 px)
    m_mod = gt.copy()
    m_mod[60:120, :] = 0
    m_mod[60:120, 72:112] = 255
    a_mod = measure_tricolor_vertical_slices(m_mod, gt, n_slices=24)

    m_sharp = gt.copy()
    m_sharp[60:120, :] = 0
    m_sharp[60:120, 88:128] = 255
    a_sharp = measure_tricolor_vertical_slices(m_sharp, gt, n_slices=24)

    assert a_mod.torso_err > a_mod.head_err and a_mod.torso_err > a_mod.legs_err
    assert a_sharp.exp_penalty > 4.0 * max(a_mod.exp_penalty, 1e-6), (
        f"Expected exponential penalty growth (>4x), got {a_mod.exp_penalty} -> {a_sharp.exp_penalty}"
    )
    assert a_sharp.frame_weight < a_mod.frame_weight < 1.0


def test_exp_frame_aggregate_and_part_slice_contour_losses():
    """Verify exp_frame_aggregate spikes/jumps, 6-part casti_exp, and 32-horiz + 16-vert rezy_exp."""
    import torch
    from avatar_one.sdk.physics.contour_slices import (
        PART_NAMES,
        exp_frame_aggregate,
        part_and_slice_contour_loss_torch,
    )

    # 1) exp_frame_aggregate penalizes spikes above median and sharp jumps much more than plain mean
    flat = torch.full((12,), 0.05)
    spiked = flat.clone()
    spiked[5] = 0.25
    l_flat = float(exp_frame_aggregate(flat).item())
    l_spiked = float(exp_frame_aggregate(spiked).item())
    assert abs(l_flat - 0.05) < 1e-5
    assert l_spiked > float(spiked.mean().item()) * 2.5

    # 2) 6-part casti_exp + 32 horizontal + 16 vertical slices rezy_exp
    N = 600
    u = torch.linspace(100.0, 220.0, N)
    v = torch.linspace(40.0, 440.0, N)
    w_rim = torch.ones(N)
    part_idx = torch.arange(N) % len(PART_NAMES)

    sdf_ok = torch.full((N,), 1.0)  # 1% of height (< 3% threshold)
    res_ok = part_and_slice_contour_loss_torch(u, v, sdf_ok, w_rim, part_idx=part_idx, n_horiz=32, n_vert=16)
    assert float(res_ok["casti_exp"]) == 0.0
    assert float(res_ok["rezy_exp"]) == 0.0

    # Inject sharp deviation (>3%) + sharp neighbor slice jump (>2%) on part 0 and middle slices
    sdf_bad = sdf_ok.clone()
    sdf_bad[250:320] = 8.5  # 8.5% deviation -> triggers both local >3% and jump >2%
    sdf_bad[part_idx == 0] = 7.0
    res_bad = part_and_slice_contour_loss_torch(u, v, sdf_bad, w_rim, part_idx=part_idx, n_horiz=32, n_vert=16)
    assert float(res_bad["casti_exp"]) > 0.2
    assert float(res_bad["rezy_h"]) > 0.2
    assert float(res_bad["rezy_v"]) > 0.2
    assert float(res_bad["rezy_exp"]) > 0.2
