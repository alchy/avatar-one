"""Testy fyzikálních lossů: Self-Collision (kapsle) a Mapa chůze / Footprint Loss (NumPy + PyTorch)."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from avatar_one.sdk.core import Pose, keypoint_positions, load_template
from avatar_one.sdk.fit.physics_losses import (
    capsule_self_collision_np,
    capsule_self_collision_torch,
    extract_footprints_and_loss_np,
    footprint_map_loss_torch,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")
KP_NAMES = [k.name for k in TPL.keypoints]


def test_self_collision_zero_on_neutral_and_positive_with_grad_on_penetration():
    # Neutrální postoj -> žádné průniky
    p_ok = Pose.neutral(TPL, 1.70)
    kp_ok = keypoint_positions(TPL, p_ok)[None, :, :]
    loss_ok, st_ok = capsule_self_collision_np(kp_ok, KP_NAMES, height=1.70)
    assert loss_ok == 0.0 and st_ok["max_pen_mm"] == 0.0

    # Kolizní póza: protneme levé předloktí přímo skrz střed trupu
    kp_bad = kp_ok.copy()
    torso_mid = 0.25 * (
        kp_bad[0, TPL.keypoint_index("hip_l")]
        + kp_bad[0, TPL.keypoint_index("hip_r")]
        + kp_bad[0, TPL.keypoint_index("shoulder_l")]
        + kp_bad[0, TPL.keypoint_index("shoulder_r")]
    )
    kp_bad[0, TPL.keypoint_index("elbow_l")] = torso_mid + np.array([-0.03, 0.0, 0.02])
    kp_bad[0, TPL.keypoint_index("wrist_l")] = torso_mid + np.array([0.03, 0.0, 0.02])

    loss_bad, st_bad = capsule_self_collision_np(kp_bad, KP_NAMES, height=1.70)
    assert loss_bad > 0.005
    assert st_bad["max_pen_mm"] > 50.0
    assert "torso" in st_bad["worst_pair"]

    # PyTorch diferencovatelná verze musí přesně odpovídat NumPy a vracet nenulový gradient
    kp_t = torch.tensor(kp_bad, dtype=torch.float32, requires_grad=True)
    loss_t = capsule_self_collision_torch(kp_t, KP_NAMES, height=1.70)
    assert abs(float(loss_t.item()) - loss_bad) < 1e-4
    loss_t.backward()
    assert kp_t.grad is not None and float(kp_t.grad.abs().sum().item()) > 0.1


def test_footprint_map_loss_separates_clean_walk_from_chaotic_walk():
    T = 40
    kp_clean = np.zeros((T, len(KP_NAMES), 3), dtype=float)
    kp_chaos = np.zeros((T, len(KP_NAMES), 3), dtype=float)
    il, ir = TPL.keypoint_index("ankle_l"), TPL.keypoint_index("ankle_r")
    cf = np.zeros((T, 2), dtype=bool)

    # Čistá přímá chůze: 4 kroky střídavě L/R s nulovým prokluzem v opoře
    for k in range(4):
        t0, t1 = k * 10, (k + 1) * 10
        side = k % 2
        x_step = k * 0.45
        z_l, z_r = -0.10, 0.10
        if side == 0:
            cf[t0:t1 - 2, 0] = True
            kp_clean[t0:t1, il] = [x_step, 0.05, z_l]
            kp_clean[t0:t1, ir] = [x_step - 0.20, 0.14, z_r]
        else:
            cf[t0:t1 - 2, 1] = True
            kp_clean[t0:t1, ir] = [x_step, 0.05, z_r]
            kp_clean[t0:t1, il] = [x_step - 0.20, 0.14, z_l]

    # Chaotická chůze: cik-cak skoky + prokluz chodidla během kontaktu
    kp_chaos[:] = kp_clean
    rng = np.random.default_rng(7)
    kp_chaos[:, il, 0] += rng.normal(0.0, 0.18, size=T)
    kp_chaos[:, il, 2] += rng.normal(0.0, 0.22, size=T)
    kp_chaos[:, ir, 0] += rng.normal(0.0, 0.18, size=T)
    kp_chaos[:, ir, 2] += rng.normal(0.0, 0.22, size=T)

    loss_c, fp_c, st_c = extract_footprints_and_loss_np(kp_clean, KP_NAMES, contact_feet=cf)
    loss_x, fp_x, st_x = extract_footprints_and_loss_np(kp_chaos, KP_NAMES, contact_feet=cf)
    assert len(fp_c) == 4
    assert st_c["slip_mm"] < 1.0
    assert st_c["walk_map_score"] > 85.0
    assert loss_x > loss_c * 10.0
    assert st_x["walk_map_score"] < st_c["walk_map_score"] - 30.0

    # PyTorch footprint loss + gradient
    kp_t = torch.tensor(kp_chaos, dtype=torch.float32, requires_grad=True)
    cf_t = torch.tensor(cf.astype(np.float32))
    fl_t = footprint_map_loss_torch(kp_t, KP_NAMES, contact_feet=cf_t)
    assert float(fl_t.item()) > 0.01
    fl_t.backward()
    assert kp_t.grad is not None and float(kp_t.grad.abs().sum().item()) > 0.01


def test_refine_clip_physics_eliminates_arm_torso_collision():
    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.fit.physics_losses import refine_clip_physics

    T = 8
    q = np.zeros((T, len(TPL.dofs)), dtype=float)
    # Záměrně stočíme pravou paži dovnitř do trupu (průnik)
    dnames = {d.name for d in TPL.dofs}
    if "shoulder_abduction_r" in dnames:
        q[:, TPL.dof_index("shoulder_abduction_r")] = -0.55
    if "elbow_flexion_r" in dnames:
        q[:, TPL.dof_index("elbow_flexion_r")] = 1.4
    if "shoulder_rotation_r" in dnames:
        q[:, TPL.dof_index("shoulder_rotation_r")] = 1.1
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=np.zeros((T, 3)), root_rot=np.zeros((T, 3)))
    ref, st = refine_clip_physics(clip, steps=35, w_coll=80.0, w_foot=0.0, w_anchor=0.1)
    assert ref.T == T
    assert st["coll_after_mm"] <= st["coll_before_mm"]
    if st["coll_before_mm"] > 5.0:
        assert st["coll_after_mm"] < st["coll_before_mm"] * 0.4
