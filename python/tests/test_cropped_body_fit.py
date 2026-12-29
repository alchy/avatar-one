"""Unit testy pro bezregresní fit oříznutých záběrů (hybridní kombinace Frustum + Kinematic-Chain)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.nn.infer import _find_coarse_rig
from avatar_one.sdk.physics.contour_slices import (
    compute_signed_distance_field,
    part_and_slice_contour_loss_torch,
)
from avatar_one.sdk.nn.refine import (
    _estimate_full_hpx,
    _lower_body_visibility,
    clean_detections,
    refine_segment,
    refine_shape_silhouette,
)
from avatar_one.sdk.runtime.preview import _clip_poly_to_viewport, _rasterize_dqs_mesh


def test_clean_detections_prunes_kinematic_orphans_and_border_hallucinations() -> None:
    kin = Kin()
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T, K = 6, len(kin.kp_names)
    kd = np.zeros((T, K, 2), dtype=np.float32)
    sc = np.zeros((T, K), dtype=np.float32)

    # Reprodukce 001-walk/0-89 fr 65 (640x360): viditelná hlava/ramena/lokty, halucinovaný toe_r na y=359
    kd[:, ix["nose"]] = (317.4, 124.1)
    kd[:, ix["head_top"]] = (314.5, 72.2)
    kd[:, ix["neck"]] = (323.2, 208.0)
    kd[:, ix["shoulder_l"]] = (392.9, 212.0)
    kd[:, ix["shoulder_r"]] = (253.4, 204.0)
    kd[:, ix["elbow_l"]] = (400.9, 329.0)
    kd[:, ix["elbow_r"]] = (249.1, 317.4)
    kd[:, ix["toe_r"]] = (240.3, 359.2)
    for k in ("nose", "head_top", "neck", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r"):
        sc[:, ix[k]] = 0.85
    sc[:, ix["toe_r"]] = 0.46

    # I bez rozměrů obrazu musí kinematické prořezání odstranit toe_r
    _, w_no_bounds = clean_detections(kd, sc, ix)
    assert float(w_no_bounds[:, ix["toe_r"]].max()) == 0.0
    assert float(w_no_bounds[:, ix["nose"]].min()) > 0.5

    # S rozměry obrazu zůstává chování stejně čisté a anatomický odhad výšky je ~600 px (ne 287 px)
    uv_c, w_c = clean_detections(kd, sc, ix, img_w=640.0, img_h=360.0)
    assert float(w_c[:, ix["toe_r"]].max()) == 0.0
    vis = _lower_body_visibility(w_c, ix, uv_c, 640.0, 360.0)
    assert float(vis.max()) == 0.0
    hpx = _estimate_full_hpx(uv_c, w_c, ix, img_h=360.0)
    assert float(np.median(hpx)) > 500.0


def test_border_open_sdf_and_soft_frustum_skips_offscreen_legs() -> None:
    # Maska oříznutá u spodní hrany obrazu s 1px zjemněním (H=100, W=100, řádek 99 = 0 jako u U2Net/rembg)
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:99, 35:65] = True

    sdf_closed = compute_signed_distance_field(mask, open_borders=False, norm_height=180.0)
    sdf_open = compute_signed_distance_field(mask, open_borders=True, norm_height=180.0)
    # Na spodní hraně uvnitř těla (y=98, x=50) vytváří closed falešnou konturu (~0), zatímco open_borders zůstane záporný
    assert sdf_closed[98, 50] > sdf_open[98, 50] + 0.03
    assert sdf_open[98, 50] < -0.05

    # part_and_slice_contour_loss_torch s vertex_weight=0 na stehnech/lýtkách je musí přeskočit
    N = 120
    u = torch.linspace(35.0, 65.0, N)
    v = torch.cat([torch.linspace(25.0, 90.0, 60), torch.linspace(120.0, 200.0, 60)])
    sdf_pct = torch.cat([torch.zeros(60), torch.full((60,), 40.0)])  # obří chyba na nohou mimo obraz
    w_rim = torch.ones(N)
    part_idx = torch.cat([torch.ones(60, dtype=torch.long), torch.full((60,), 4, dtype=torch.long)])
    vw = torch.cat([torch.ones(60), torch.zeros(60)])

    res_masked = part_and_slice_contour_loss_torch(u, v, sdf_pct, w_rim, part_idx=part_idx, vertex_weight=vw)
    res_unmasked = part_and_slice_contour_loss_torch(u, v, sdf_pct, w_rim, part_idx=part_idx, vertex_weight=None)
    assert float(res_masked["casti_exp"]) < 0.01
    assert float(res_unmasked["casti_exp"]) > 1.0


def test_refine_segment_cropped_closeup_stays_upright_without_folding_legs() -> None:
    kin = Kin()
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 16
    H = 1.70
    f, cx, cy = 576.0, 320.0, 180.0
    D = len(kin.t.dofs)

    # GT: vzpřímená postava v detailu (pelvis u y=340, nohy pod spodní hranou 360)
    q_gt = np.zeros((T, D), dtype=np.float32)
    R_gt = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    pel_gt = np.tile(np.array([0.0, 0.45, 1.55], dtype=np.float32), (T, 1))
    bone = np.ones(12, dtype=np.float32)
    off0 = kin.offset[0] * H
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(torch.as_tensor(R_gt), torch.as_tensor(pel_gt) - (torch.as_tensor(R_gt) @ off0),
                            torch.as_tensor(q_gt), torch.full((T,), H), torch.as_tensor(bone)[None].expand(T, -1))
        kp3_gt = kin.keypoints(Rw, Pw, sf, torch.full((T,), H)).numpy()
    uv_gt = np.stack([f * kp3_gt[..., 0] / kp3_gt[..., 2] + cx, f * kp3_gt[..., 1] / kp3_gt[..., 2] + cy], -1)

    # Viditelné jen horní klouby v rámečku [0..640, 0..360]
    w_obs = np.zeros((T, len(kin.kp_names)), dtype=np.float32)
    for k in ("nose", "eye_l", "eye_r", "ear_l", "ear_r", "head_top", "neck", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r"):
        if k in ix:
            w_obs[:, ix[k]] = 0.9

    # Zkažený vstup z FitNetu: zalomená kolena (1.0 rad) a bedra (0.9 rad)
    q_bad = np.zeros((T, D), dtype=np.float32)
    for i, d_ in enumerate(kin.t.dofs):
        if d_.name.startswith(("knee_", "hip_flexion")):
            q_bad[:, i] = 1.0
        elif d_.name.startswith("lumbar_"):
            q_bad[:, i] = 0.8

    q_ref, R_ref, pel_ref = refine_segment(
        q_bad, R_gt, pel_gt + np.array([0.0, 0.0, 0.3], dtype=np.float32), bone,
        uv_gt, w_obs, np.full(T, f, np.float32), np.full(T, cx, np.float32), np.full(T, cy, np.float32),
        kin, steps=35, H=H, img_w=640.0, img_h=360.0,
    )
    knee_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith("knee_")]
    assert float(np.max(np.abs(q_ref[:, knee_idx]))) < 0.25


def test_refine_shape_silhouette_cropped_closeup_improves_iou_without_leg_collapse() -> None:
    rig_p = _find_coarse_rig()
    if rig_p is None:
        pytest.skip("base_rig.npz není k dispozici")
    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    T = 10
    D = len(mesh.k.t.dofs)
    H = 1.70
    f, cx, cy = 480.0, 160.0, 120.0
    H_img, W_img = 240, 320

    q_gt = np.zeros((T, D), dtype=np.float32)
    R_gt = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    pel_gt = np.tile(np.array([0.0, 0.40, 1.70], dtype=np.float32), (T, 1))
    bone_gt = np.ones(12, dtype=np.float32)
    girth_gt = np.ones(9, dtype=np.float32)
    off0 = mesh.k.offset[0] * H

    def _render(R, pel, q, b, g):
        with torch.no_grad():
            V = mesh.vertices(torch.as_tensor(R), torch.as_tensor(pel) - (torch.as_tensor(R) @ off0),
                              torch.as_tensor(q), torch.full((T,), H),
                              bone=torch.as_tensor(b)[None].expand(T, -1),
                              girth=torch.as_tensor(g)[None].expand(T, -1)).numpy()
        F_tri = mesh.T.numpy()
        out = {}
        for t in range(T):
            m, _, _ = _rasterize_dqs_mesh(V[t], F_tri, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32),
                                          f, f, cx, cy, 1.0, W_img, H_img)
            out[t] = m > 0
        return out

    gt_masks = _render(R_gt, pel_gt, q_gt, bone_gt, girth_gt)
    assert gt_masks[0][-1, :].any(), "Maska má být oříznutá u spodní hrany"

    pel_bad = pel_gt * 1.12
    girth_bad = np.full(9, 0.85, dtype=np.float32)
    bad_masks = _render(R_gt, pel_bad, q_gt, bone_gt, girth_bad)
    iou_before = float(np.mean([(bad_masks[t] & gt_masks[t]).sum() / max((bad_masks[t] | gt_masks[t]).sum(), 1) for t in range(T)]))

    q_out, R_out, pel_out, bone_out, girth_out = refine_shape_silhouette(
        q_gt, R_gt, pel_bad, bone_gt, girth_bad,
        frames=np.arange(T, dtype=np.int32),
        f_t=np.full(T, f, np.float32), cx_t=np.full(T, cx, np.float32), cy_t=np.full(T, cy, np.float32),
        masks=gt_masks, mask_scale=1.0, mesh=mesh, H=H,
        steps_shape=14, steps_pose=8, n_frames=8,
    )
    after_masks = _render(R_out, pel_out, q_out, bone_out, girth_out)
    iou_after = float(np.mean([(after_masks[t] & gt_masks[t]).sum() / max((after_masks[t] | gt_masks[t]).sum(), 1) for t in range(T)]))
    assert iou_after > iou_before + 0.02, f"Očekáváno zlepšení IoU: {iou_before:.3f} -> {iou_after:.3f}"


def test_clip_poly_to_viewport_clips_offscreen_triangle() -> None:
    tri = np.array([[50.0, 80.0], [150.0, 80.0], [100.0, 250.0]], dtype=np.float32)
    clipped = _clip_poly_to_viewport(tri, W=200, H=100)
    assert len(clipped) >= 3
    assert int(clipped[:, 1].max()) <= 99
    assert int(clipped[:, 0].min()) >= 0 and int(clipped[:, 0].max()) <= 199
