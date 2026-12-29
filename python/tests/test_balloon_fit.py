"""Testy Initial Pose Fit Ballooning (CoM <-> outline kotva, L_out bariéra, kolizní únik, zero-regression)."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.balloon_fit import BalloonConfig, balloon_fit_frame, detect_scene_guards
from avatar_one.sdk.body.kin import Kin


def _make_standing_frame(kin: Kin):
    D = len(kin.t.dofs)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    q = np.zeros(D, dtype=np.float32)
    # Lehce oddálené paže od trupu (bezkolizní zdravý postoj)
    q[dix["shoulder_abduction_l"]] = 0.25
    q[dix["shoulder_abduction_r"]] = 0.25

    R = Rotation.from_euler("x", np.pi).as_matrix().astype(np.float32)
    pel = np.array([0.0, 0.0, 3.0], dtype=np.float32)
    bone = np.ones(len(FN.BONES), dtype=np.float32)
    girth = np.ones(len(FN.BODY), dtype=np.float32)
    f_val, cx_val, cy_val = 500.0, 240.0, 240.0

    off0 = kin.offset[0] * 1.70
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(
            torch.as_tensor(R)[None],
            torch.as_tensor(pel)[None] - (torch.as_tensor(R)[None] @ off0),
            torch.as_tensor(q)[None],
            torch.tensor([1.70]),
            torch.as_tensor(bone)[None],
        )
        kp3 = kin.keypoints(Rw, Pw, sf, torch.tensor([1.70]))[0].numpy()

    uv = np.stack([f_val * kp3[:, 0] / kp3[:, 2] + cx_val, f_val * kp3[:, 1] / kp3[:, 2] + cy_val], axis=-1).astype(np.float32)
    w = np.ones(len(kp3), dtype=np.float32)

    # Syntetická maska obrysu (outline) obalující zdravý postoj s rezervou od okrajů
    W_m, H_m = 480, 480
    mask = np.zeros((H_m, W_m), dtype=bool)
    x_min = max(10, int(np.floor(uv[:, 0].min())) - 24)
    x_max = min(W_m - 10, int(np.ceil(uv[:, 0].max())) + 24)
    y_min = max(10, int(np.floor(uv[:, 1].min())) - 18)
    y_max = min(H_m - 10, int(np.ceil(uv[:, 1].max())) + 18)
    mask[y_min:y_max, x_min:x_max] = True
    return q, R, pel, bone, girth, uv, w, f_val, cx_val, cy_val, mask


def test_balloon_healthy_pose_instant_skip() -> None:
    kin = Kin()
    q, R, pel, bone, girth, uv, w, f_val, cx_val, cy_val, mask = _make_standing_frame(kin)
    res = balloon_fit_frame(q, R, pel, bone, girth, uv, w, f_val, cx_val, cy_val, kin, mask=mask)
    assert res.accepted is False
    assert res.reason == "healthy_skip"
    assert np.array_equal(res.q, q)
    assert np.array_equal(res.pel, pel)


def test_balloon_aligns_centroid_and_pulls_inside_outline() -> None:
    kin = Kin()
    q, R, pel_gt, bone, girth, uv_gt, w, f_val, cx_val, cy_val, mask = _make_standing_frame(kin)

    # Posuneme avatara silně mimo obrys (těžiště i končetiny mimo outline)
    pel_bad = pel_gt + np.array([0.42, -0.18, 0.0], dtype=np.float32)
    res = balloon_fit_frame(
        q, R, pel_bad, bone, girth, uv_gt, w, f_val, cx_val, cy_val, kin,
        mask=mask, cfg=BalloonConfig(mesh_final_steps=0),
    )
    assert res.accepted is True
    assert res.centroid_after < res.centroid_before * 0.4
    assert res.out_after < res.out_before * 0.4


def test_balloon_escapes_arm_torso_collision() -> None:
    kin = Kin()
    q_ok, R, pel, bone, girth, uv_gt, w, f_val, cx_val, cy_val, mask = _make_standing_frame(kin)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}

    # Vrazíme levou paži dovnitř do trupu (silná kolize > 20 mm)
    q_coll = q_ok.copy()
    q_coll[dix["shoulder_abduction_l"]] = -0.45
    q_coll[dix["elbow_flexion_l"]] = 1.45
    q_coll[dix["shoulder_int_rotation_l"]] = 0.85

    res = balloon_fit_frame(
        q_coll, R, pel, bone, girth, uv_gt, w, f_val, cx_val, cy_val, kin,
        mask=mask, cfg=BalloonConfig(mesh_final_steps=0),
    )
    assert res.pen_before_mm >= 20.0
    assert res.accepted is True
    assert res.pen_after_mm < res.pen_before_mm * 0.5


def test_balloon_detects_loose_clothing_and_cropped_guards() -> None:
    kin = Kin()
    q, R, pel, bone, girth, uv, w, f_val, cx_val, cy_val, mask = _make_standing_frame(kin)
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}
    off0 = kin.offset[0] * 1.70
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(
            torch.as_tensor(R)[None],
            torch.as_tensor(pel)[None] - (torch.as_tensor(R)[None] @ off0),
            torch.as_tensor(q)[None],
            torch.tensor([1.70]),
            torch.as_tensor(bone)[None],
        )
        kp3 = kin.keypoints(Rw, Pw, sf, torch.tensor([1.70]))[0].numpy()

    # 1) Široká sukně ve spodní polovině masky -> is_loose_clothing=True
    skirt_mask = mask.copy()
    skirt_mask[240:360, 120:360] = True
    g_loose = detect_scene_guards(kp3, uv, w, ix, skirt_mask, 1.0, f_val, float(pel[2]))
    assert g_loose["is_loose_clothing"] is True

    # 2) Oříznutý záběr (neviditelné nohy + dotyk spodní hrany) -> is_cropped=True
    w_crop = w.copy()
    for nm in ("knee_l", "knee_r", "ankle_l", "ankle_r"):
        w_crop[ix[nm]] = 0.0
    crop_mask = mask.copy()
    crop_mask[-2:, 120:240] = True
    g_crop = detect_scene_guards(kp3, uv, w_crop, ix, crop_mask, 1.0, f_val, float(pel[2]))
    assert g_crop["is_cropped"] is True
