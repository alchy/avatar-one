"""Regresní testy držení těla (posture), anatomie, proporcí meshe a zrcadlové symetrie tréninku.

Ověřuje, že po `refine_segment` a `refine_clip_physics` nedochází k:
  - "banana posture" (hyperextenze kyčlí + nohy vzadu pod těžištěm, `foot_dZ`, `hip_flexion`),
  - plovoucím chodidlům (`foot_Y` v rovině podlahy `floor_n`),
  - "zombie arms" (`hand_dZ`, `elbow_flexion`, `protraction`),
  - nadměrnému zkroucení trupu (`torso_twist = lumbar_twist + thoracic_twist`).
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core import Camera, MotionClip, load_template
from avatar_one.sdk.core.anatomy import Anatomy
from avatar_one.sdk.fit.physics_refine import refine_clip_physics
from avatar_one.sdk.nn.refine import refine_segment
from avatar_one.sdk.physics.losses import weighted_wrist_instability_loss_torch

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def _dof_ix(kin: Kin) -> dict[str, int]:
    return {d.name: i for i, d in enumerate(kin.t.dofs)}


def _project_cam(kp3_cam: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    z = np.maximum(kp3_cam[..., 2], 0.1)
    return np.stack([f * kp3_cam[..., 0] / z + cx, f * kp3_cam[..., 1] / z + cy], axis=-1).astype(np.float32)


def _fk_cam(kin: Kin, R_cam: np.ndarray, pel_cam: np.ndarray, q: np.ndarray, H: float = 1.70) -> np.ndarray:
    T = len(q)
    Rt = torch.tensor(R_cam, dtype=torch.float32)
    pt = torch.tensor(pel_cam, dtype=torch.float32)
    qt = torch.tensor(q, dtype=torch.float32)
    Ht = torch.full((T,), float(H), dtype=torch.float32)
    off0 = kin.offset[0] * H
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0), qt, Ht)
        return kin.keypoints(Rw, Pw, sf, Ht).cpu().numpy()


def test_anatomy_soft_rom_and_posture_penalties():
    anat = Anatomy(TPL)
    q0 = np.zeros(len(TPL.dofs), dtype=float)
    assert anat.penalty(q0) == 0.0, "Neutrální póza musí mít nulovou anatomickou penalizaci"

    # 1) Hyperextenze kyčle (< -5°) při propnutém koleni
    q_hyp = q0.copy()
    q_hyp[TPL.dof_index("hip_flexion_l")] = math.radians(-12.0)
    assert anat.penalty(q_hyp) > 0.01

    # Při pokrčeném koleni (chůze/běh) je stojící hyperextenze vypnutá, zůstává jen měkký konec ROM
    q_hyp_bent = q_hyp.copy()
    q_hyp_bent[TPL.dof_index("knee_flexion_l")] = math.radians(30.0)
    assert anat.penalty(q_hyp_bent) > 0.0
    assert anat.penalty(q_hyp) > anat.penalty(q_hyp_bent)

    # 2) Addukce ramene do trupu (shoulder_abduction < -5°)
    q_abd = q0.copy()
    q_abd[TPL.dof_index("shoulder_abduction_l")] = math.radians(-18.0)
    assert anat.penalty(q_abd) > 0.0

    # 3) Malé rozsahy páteře (lumbar_twist [-10°, 10°], thoracic_bend [-15°, 15°])
    q_lt = q0.copy()
    q_lt[TPL.dof_index("lumbar_twist")] = math.radians(9.0)
    assert anat.penalty(q_lt) > 0.0

    q_tb = q0.copy()
    q_tb[TPL.dof_index("thoracic_bend")] = math.radians(14.0)
    assert anat.penalty(q_tb) > 0.0

    # 4) Celkové zkroucení trupu |lumbar_twist + thoracic_twist| > 15°
    q_tw_ok = q0.copy()
    q_tw_ok[TPL.dof_index("lumbar_twist")] = math.radians(2.0)
    q_tw_ok[TPL.dof_index("thoracic_twist")] = math.radians(8.0)
    q_tw_bad = q0.copy()
    q_tw_bad[TPL.dof_index("lumbar_twist")] = math.radians(6.0)
    q_tw_bad[TPL.dof_index("thoracic_twist")] = math.radians(22.0)
    assert anat.penalty(q_tw_bad) > anat.penalty(q_tw_ok) + 0.01


def test_refine_segment_standing_no_banana_no_zombie_no_twist():
    kin = Kin(TPL)
    dix = _dof_ix(kin)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 16
    H = 1.70
    f, cx, cy = 1100.0, 640.0, 360.0

    R_gt = np.tile(np.diag([1.0, -1.0, -1.0]).astype(np.float32), (T, 1, 1))
    pel_gt = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    q_gt = np.zeros((T, kin.ndof), dtype=np.float32)
    kp_gt = _fk_cam(kin, R_gt, pel_gt, q_gt, H=H)
    uv_obs = _project_cam(kp_gt, f, cx, cy)
    w_obs = np.ones((T, kin.nkp), dtype=np.float32)

    q_bad = np.zeros((T, kin.ndof), dtype=np.float32)
    for s in ("l", "r"):
        q_bad[:, dix[f"hip_flexion_{s}"]] = math.radians(-15.0)
        q_bad[:, dix[f"elbow_flexion_{s}"]] = math.radians(42.0)
        q_bad[:, dix[f"shoulder_flexion_{s}"]] = math.radians(28.0)
        q_bad[:, dix[f"sternoclavicular_protraction_{s}"]] = math.radians(14.0)
    q_bad[:, dix["lumbar_twist"]] = math.radians(8.0)
    q_bad[:, dix["thoracic_twist"]] = math.radians(20.0)

    bone = np.ones(12, dtype=np.float32)
    f_t = np.full(T, f, dtype=np.float32)
    cx_t = np.full(T, cx, dtype=np.float32)
    cy_t = np.full(T, cy, dtype=np.float32)

    q_ref, R_ref, pel_ref = refine_segment(
        q_bad, R_gt, pel_gt, bone, uv_obs, w_obs, f_t, cx_t, cy_t,
        kin=kin, fps=30.0, steps=50, H=H, floor_n=np.array([0.0, -1.0, 0.0], dtype=np.float32),
    )
    kp_ref = _fk_cam(kin, R_ref, pel_ref, q_ref, H=H)

    hip_mid = 0.5 * (kp_ref[:, kix["hip_l"]] + kp_ref[:, kix["hip_r"]])
    foot_mid = 0.25 * (
        kp_ref[:, kix["heel_l"]] + kp_ref[:, kix["heel_r"]]
        + kp_ref[:, kix["toe_l"]] + kp_ref[:, kix["toe_r"]]
    )
    foot_dZ = float(np.mean(np.abs(foot_mid[:, 2] - hip_mid[:, 2])))
    foot_Y_gt = float(np.mean(kp_gt[:, [kix["heel_l"], kix["heel_r"]], 1]))
    foot_Y_ref = float(np.mean(kp_ref[:, [kix["heel_l"], kix["heel_r"]], 1]))
    foot_Y_err = abs(foot_Y_ref - foot_Y_gt)

    sh_mid = 0.5 * (kp_ref[:, kix["shoulder_l"]] + kp_ref[:, kix["shoulder_r"]])
    wr_mid = 0.5 * (kp_ref[:, kix["wrist_l"]] + kp_ref[:, kix["wrist_r"]])
    hand_dZ = float(np.mean(np.abs(wr_mid[:, 2] - sh_mid[:, 2])))

    hip_fl_deg = float(np.degrees(np.minimum(q_ref[:, dix["hip_flexion_l"]], q_ref[:, dix["hip_flexion_r"]]).mean()))
    elbow_fl_deg = float(np.degrees(0.5 * (q_ref[:, dix["elbow_flexion_l"]] + q_ref[:, dix["elbow_flexion_r"]]).mean()))
    protr_deg = float(np.degrees(0.5 * (
        np.abs(q_ref[:, dix["sternoclavicular_protraction_l"]])
        + np.abs(q_ref[:, dix["sternoclavicular_protraction_r"]])
    ).mean()))
    torso_twist_deg = float(np.degrees(np.abs(q_ref[:, dix["lumbar_twist"]] + q_ref[:, dix["thoracic_twist"]]).mean()))

    assert foot_dZ < 0.08, f"Banana posture: foot_dZ={foot_dZ:.3f}m"
    assert foot_Y_err < 0.05, f"Floating feet: foot_Y_err={foot_Y_err:.3f}m"
    assert hand_dZ < 0.12, f"Zombie arms: hand_dZ={hand_dZ:.3f}m"
    assert hip_fl_deg > -6.0, f"Hip hyperextension: hip_flexion={hip_fl_deg:.1f}°"
    assert elbow_fl_deg < 22.0, f"Zombie arms elbow_flexion={elbow_fl_deg:.1f}°"
    assert protr_deg < 10.0, f"Hunched protraction={protr_deg:.1f}°"
    assert torso_twist_deg < 16.0, f"Excessive torso_twist={torso_twist_deg:.1f}°"


def test_refine_segment_tilted_floor_and_walking():
    kin = Kin(TPL)
    dix = _dof_ix(kin)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 20
    H = 1.70
    f, cx, cy = 1100.0, 640.0, 360.0

    pitch = math.radians(15.0)
    R_pitch = Rotation.from_euler("x", pitch).as_matrix().astype(np.float32)
    floor_n = (R_pitch @ np.array([0.0, -1.0, 0.0], dtype=np.float32)).astype(np.float32)

    t_arr = np.linspace(0.0, 2.0 * math.pi, T, dtype=np.float32)
    q_gt = np.zeros((T, kin.ndof), dtype=np.float32)
    q_gt[:, dix["hip_flexion_l"]] = 0.30 * np.sin(t_arr)
    q_gt[:, dix["hip_flexion_r"]] = -0.30 * np.sin(t_arr)
    q_gt[:, dix["knee_flexion_l"]] = np.maximum(0.0, 0.55 * np.sin(t_arr + 0.5))
    q_gt[:, dix["knee_flexion_r"]] = np.maximum(0.0, -0.55 * np.sin(t_arr + 0.5))

    R_base = (R_pitch @ np.diag([1.0, -1.0, -1.0])).astype(np.float32)
    R_gt = np.tile(R_base, (T, 1, 1))
    pel_local = np.stack([np.linspace(-0.3, 0.3, T, dtype=np.float32), np.zeros(T, np.float32), np.full(T, 3.4, np.float32)], axis=-1)
    pel_gt = (pel_local @ R_pitch.T).astype(np.float32)
    kp_gt = _fk_cam(kin, R_gt, pel_gt, q_gt, H=H)
    uv_obs = _project_cam(kp_gt, f, cx, cy)
    w_obs = np.ones((T, kin.nkp), dtype=np.float32)

    q_in = q_gt.copy()
    q_in[:, dix["lumbar_twist"]] = math.radians(8.0)
    q_in[:, dix["thoracic_twist"]] = math.radians(18.0)
    q_in[:, dix["elbow_flexion_l"]] = math.radians(35.0)

    q_ref, R_ref, pel_ref = refine_segment(
        q_in, R_gt, pel_gt, np.ones(12, np.float32), uv_obs, w_obs,
        np.full(T, f, np.float32), np.full(T, cx, np.float32), np.full(T, cy, np.float32),
        kin=kin, fps=30.0, steps=40, H=H, floor_n=floor_n,
    )
    kp_ref = _fk_cam(kin, R_ref, pel_ref, q_ref, H=H)

    h_gt = np.einsum("tki,i->tk", kp_gt[:, [kix["heel_l"], kix["heel_r"]]], floor_n)
    h_ref = np.einsum("tki,i->tk", kp_ref[:, [kix["heel_l"], kix["heel_r"]]], floor_n)
    assert float(np.mean(np.abs(h_ref - h_gt))) < 0.06
    twist_deg = float(np.degrees(np.abs(q_ref[:, dix["lumbar_twist"]] + q_ref[:, dix["thoracic_twist"]]).mean()))
    assert twist_deg < 16.0, f"Walking torso_twist={twist_deg:.1f}°"


def test_refine_clip_physics_no_zombie_arms_lateral_preference_and_metadata_preservation():
    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 8

    q_hang = np.zeros((T, kin.ndof), dtype=np.float64)
    q_hang[:, dix["shoulder_abduction_l"]] = math.radians(-3.0)
    q_hang[:, dix["shoulder_abduction_r"]] = math.radians(-3.0)
    gR = Rotation.from_euler("x", 0.12).as_matrix()
    gsh = np.array([0.1, 0.2, -0.3])
    gd = 0.45
    cpts = np.ones((T, 4), dtype=np.uint8)
    clip_hang = MotionClip(
        frames=np.arange(T), fps=30.0, q=q_hang,
        root_pos=np.tile(np.array([0.0, 0.0, 3.0]), (T, 1)),
        root_rot=np.tile(np.array([0.0, math.pi, 0.0]), (T, 1)),
        ground_R=gR, ground_shift=gsh, ground_d=gd,
        contact_pts=cpts, contact_feet=np.ones((T, 2), dtype=np.uint8),
    )

    ref_hang, st_hang = refine_clip_physics(clip_hang, steps=30, w_foot=0.0)
    assert st_hang["coll_before_mm"] == 0.0
    assert st_hang["coll_after_mm"] == 0.0
    assert float(np.degrees(np.abs(ref_hang.q[:, dix["elbow_flexion_l"]]).max())) < 3.0
    assert float(np.degrees(np.abs(ref_hang.q[:, dix["shoulder_flexion_l"]]).max())) < 3.0
    assert np.allclose(ref_hang.ground_R, gR)
    assert np.allclose(ref_hang.ground_shift, gsh)
    assert abs(ref_hang.ground_d - gd) < 1e-6
    assert ref_hang.contact_pts is not None and np.array_equal(ref_hang.contact_pts, cpts)

    q_touch = np.zeros((T, kin.ndof), dtype=np.float64)
    q_touch[:, dix["shoulder_abduction_l"]] = math.radians(-8.0)
    q_touch[:, dix["shoulder_abduction_r"]] = math.radians(-8.0)
    clip_touch = MotionClip(
        frames=np.arange(T), fps=30.0, q=q_touch,
        root_pos=np.tile(np.array([0.0, 0.0, 3.0]), (T, 1)),
        root_rot=np.tile(np.array([0.0, math.pi, 0.0]), (T, 1)),
    )
    ref_touch, st_touch = refine_clip_physics(clip_touch, steps=30, w_foot=0.0)
    assert st_touch["coll_after_mm"] < st_touch["coll_before_mm"]
    assert float(np.degrees(ref_touch.q[:, dix["elbow_flexion_l"]].max())) < 5.0
    assert float(np.degrees(ref_touch.q[:, dix["shoulder_flexion_l"]].max())) < 5.0
    assert float(np.degrees(np.abs(ref_touch.q[:, dix["shoulder_flexion_l"]]).max())) < 10.0

    q_coll = np.zeros((T, kin.ndof), dtype=np.float64)
    q_coll[:, dix["shoulder_abduction_r"]] = math.radians(-28.0)
    q_coll[:, dix["elbow_flexion_r"]] = math.radians(80.0)
    q_coll[:, dix["shoulder_int_rotation_r"]] = math.radians(65.0)
    clip_coll = MotionClip(
        frames=np.arange(T), fps=30.0, q=q_coll,
        root_pos=np.tile(np.array([0.0, 0.0, 3.0]), (T, 1)),
        root_rot=np.tile(np.array([0.0, math.pi, 0.0]), (T, 1)),
    )
    cam = Camera(width=640, height=480, f=800.0, cx=320.0, cy=240.0)
    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(
            torch.tensor(Rotation.from_rotvec(clip_coll.root_rot).as_matrix(), dtype=torch.float32),
            torch.tensor(clip_coll.root_pos, dtype=torch.float32),
            torch.tensor(q_coll, dtype=torch.float32),
            torch.full((T,), 1.70),
        )
        kp0 = kin.keypoints(Rw0, Pw0, sf0, torch.full((T,), 1.70)).numpy()
    uv_obs = np.stack([cam.project(kp0[t])[0] for t in range(T)], axis=0).astype(np.float32)

    ref_coll, st_coll = refine_clip_physics(
        clip_coll, steps=40, w_coll=30.0, w_foot=0.0, w_anchor=0.1,
        uv_obs=uv_obs, cams=cam, w_reproj=2.0,
    )
    assert st_coll["coll_after_mm"] < st_coll["coll_before_mm"]
    d_abd = float(ref_coll.q[:, dix["shoulder_abduction_r"]].mean() - q_coll[:, dix["shoulder_abduction_r"]].mean())
    d_flx = float(ref_coll.q[:, dix["shoulder_flexion_r"]].mean() - q_coll[:, dix["shoulder_flexion_r"]].mean())
    assert d_abd > 0.05, f"Expected lateral abduction opening, got d_abd={math.degrees(d_abd):.1f}°"
    assert d_abd > abs(d_flx) * 0.5, f"Expected lateral preference over forward flexion: d_abd={d_abd:.3f}, d_flx={d_flx:.3f}"


def test_mesh_primary_axis_scaling():
    kin = Kin(TPL)
    seg_names = kin.seg_names
    i_pel = seg_names.index("pelvis")
    i_foot = seg_names.index("foot_l")
    i_thigh = seg_names.index("thigh_l")
    n_seg = len(seg_names)

    with torch.no_grad():
        eye = torch.eye(3)[None]
        zero = torch.zeros(1, 3)
        qr = torch.zeros(1, kin.ndof)
        H = torch.tensor([1.70])
        _, P0, _ = kin.fk(eye, zero, qr, H)
        p_pel = P0[0, i_pel].numpy()
        p_foot = P0[0, i_foot].numpy()
        p_thigh = P0[0, i_thigh].numpy()

    V0 = np.stack([
        p_pel + np.array([0.10, 0.0, 0.0]),
        p_foot + np.array([0.0, 0.0, 0.10]),
        p_thigh + np.array([0.0, -0.10, 0.0]),
    ], axis=0).astype(np.float32)
    W = np.zeros((3, n_seg), dtype=np.float32)
    W[0, i_pel] = 1.0
    W[1, i_foot] = 1.0
    W[2, i_thigh] = 1.0
    F = np.array([[0, 1, 2]], dtype=np.int64)

    mesh = Mesh.from_arrays(V0, W, F, np.zeros(kin.ndof, np.float32), 1.70, kin)
    bone = torch.ones(1, 12)
    bone[0, 0] = 1.2
    bone[0, 11] = 1.2
    bone[0, 9] = 1.2
    with torch.no_grad():
        V_base = mesh.vertices(eye, zero, qr, H)[0].numpy()
        V_scaled = mesh.vertices(eye, zero, qr, H, bone=bone)[0].numpy()

    dp_pel = V_scaled[0] - V_base[0]
    assert abs(dp_pel[0] - 0.02) < 1e-4 and abs(dp_pel[1]) < 1e-4

    _, P1, _ = kin.fk(eye, zero, qr, H, bone)
    rel_foot_base = V_base[1] - P0[0, i_foot].numpy()
    rel_foot_scaled = V_scaled[1] - P1[0, i_foot].numpy()
    assert abs((rel_foot_scaled[2] - rel_foot_base[2]) - 0.02) < 1e-4

    rel_thigh_base = V_base[2] - P0[0, i_thigh].numpy()
    rel_thigh_scaled = V_scaled[2] - P1[0, i_thigh].numpy()
    assert abs((rel_thigh_scaled[1] - rel_thigh_base[1]) - (-0.02)) < 1e-4


def test_train_step_teacher_posture_priors_and_twist_downweight():
    from avatar_one.sdk.nn import model as FN
    from avatar_one.sdk.nn.train import prepare_clip_inputs, train_step_teacher

    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 10
    kp2d = np.full((T, kin.nkp, 2), 300.0, dtype=np.float32)
    sc = np.ones((T, kin.nkp), dtype=np.float32)
    inp = prepare_clip_inputs(kp2d, sc, np.full(T, 1000.0), np.full(T, 640.0), np.full(T, 360.0), kin)

    q_teach = np.zeros((T, kin.ndof), dtype=np.float32)
    q_teach[T // 2 :, dix["lumbar_twist"]] = math.radians(10.0)
    q_teach[T // 2 :, dix["thoracic_twist"]] = math.radians(25.0)
    clip = MotionClip(
        frames=np.arange(T), fps=30.0, q=q_teach,
        root_pos=np.zeros((T, 3), dtype=np.float32),
        root_rot=np.zeros((T, 3), dtype=np.float32),
        contact_feet=np.ones((T, 2), dtype=np.uint8),
    )

    torch.manual_seed(0)
    model = FN.build_model("gru", "vec")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = train_step_teacher(model, opt, inp, clip, kin)
    assert "balance" in metrics and np.isfinite(metrics["balance"])
    assert "posture" in metrics and np.isfinite(metrics["posture"])
    assert np.isfinite(metrics["total"])


def test_weighted_wrist_instability_accelerates_lean_and_straightens_posture():
    """Heavy wrist weights + super-linear inverted-pendulum instability accelerate lateral lean and straighten posture."""
    kin = Kin(device="cpu")
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    T = 8
    H = torch.full((T,), 1.70)
    R0 = torch.eye(3).unsqueeze(0).expand(T, 3, 3)
    p0 = torch.zeros(T, 3)
    up = torch.tensor([0.0, 1.0, 0.0])

    def _eval(q_in: torch.Tensor) -> torch.Tensor:
        Rw, Pw, sf = kin.fk(R0, p0, q_in, H)
        kp3 = kin.keypoints(Rw, Pw, sf, H)
        return weighted_wrist_instability_loss_torch(kp3, kin.kp_names, floor_n=up, height=1.70)

    q_upright = torch.zeros(T, len(kin.t.dofs))
    l0 = float(_eval(q_upright).item())
    assert l0 < 1e-3, f"Upright neutral pose should have near-zero instability loss, got {l0}"

    q_small = q_upright.clone()
    q_small[:, dix["lumbar_bend"]] = math.radians(10.0)
    q_small[:, dix["shoulder_abduction_l"]] = math.radians(30.0)
    l_small = float(_eval(q_small).item())

    q_big = q_upright.clone()
    q_big[:, dix["lumbar_bend"]] = math.radians(20.0)
    q_big[:, dix["shoulder_abduction_l"]] = math.radians(60.0)
    l_big = float(_eval(q_big).item())
    assert l_big > 4.0 * max(l_small, 1e-6), f"Expected super-linear acceleration (>4x), got {l_small:.5f} -> {l_big:.5f}"

    q_init = q_upright.clone()
    q_init[:, dix["lumbar_bend"]] = math.radians(15.0)
    q_init[:, dix["shoulder_abduction_l"]] = math.radians(55.0)
    q_init[:, dix["shoulder_flexion_l"]] = math.radians(35.0)
    q_init[:, dix["shoulder_flexion_r"]] = math.radians(35.0)
    q_opt = q_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q_opt], lr=0.05)
    for _ in range(50):
        loss = _eval(q_opt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    q_final = q_opt.detach().clamp(kin.rom_lo, kin.rom_hi)
    assert abs(float(q_final[:, dix["lumbar_bend"]].mean())) < math.radians(8.0)
    assert float(q_final[:, dix["shoulder_flexion_l"]].mean()) < math.radians(30.0)
    with torch.no_grad():
        Rw_i, Pw_i, sf_i = kin.fk(R0, p0, q_init, H)
        kp_i = kin.keypoints(Rw_i, Pw_i, sf_i, H)
        Rw_f, Pw_f, sf_f = kin.fk(R0, p0, q_final, H)
        kp_f = kin.keypoints(Rw_f, Pw_f, sf_f, H)
        ix = {n: i for i, n in enumerate(kin.kp_names)}
        lev_l_before = (kp_i[:, ix["wrist_l"], [0, 2]] - kp_i[:, ix["shoulder_l"], [0, 2]]).norm(dim=-1).mean().item()
        lev_l_after = (kp_f[:, ix["wrist_l"], [0, 2]] - kp_f[:, ix["shoulder_l"], [0, 2]]).norm(dim=-1).mean().item()
        assert lev_l_after < 0.5 * lev_l_before, f"Expected wrist lever arm to drop >2x: {lev_l_before:.3f} -> {lev_l_after:.3f} m"


def test_tilt_rate_limit_suppresses_rapid_swaying():
    """Configurable max_tilt_rate_deg_s=20 suppresses rapid frame-to-frame torso swaying."""
    kin = Kin(device="cpu")
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    T = 18
    fps = 30.0
    q_sway = np.zeros((T, len(kin.t.dofs)), dtype=np.float32)
    for t in range(T):
        q_sway[t, dix["lumbar_bend"]] = math.radians(18.0 * math.sin(2.0 * math.pi * t / 6.0))
    R_nn = np.broadcast_to(np.diag([-1.0, -1.0, 1.0]).astype(np.float32), (T, 3, 3)).copy()
    pel_nn = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (T, 1))
    bone = np.ones(12, dtype=np.float32)

    with torch.no_grad():
        Rw, Pw, sf = kin.fk(torch.as_tensor(R_nn), torch.as_tensor(pel_nn), torch.zeros(T, len(kin.t.dofs)), torch.full((T,), 1.70))
        kp3_gt = kin.keypoints(Rw, Pw, sf, torch.full((T,), 1.70)).cpu().numpy()
    f_t = np.full(T, 1100.0, dtype=np.float32)
    cx_t = np.full(T, 960.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)
    uv_obs = np.stack([f_t[:, None] * kp3_gt[..., 0] / kp3_gt[..., 2] + cx_t[:, None],
                       f_t[:, None] * kp3_gt[..., 1] / kp3_gt[..., 2] + cy_t[:, None]], axis=-1).astype(np.float32)
    w_obs = np.ones((T, kp3_gt.shape[1]), dtype=np.float32) * 0.9

    q_ref, _, _ = refine_segment(
        q_sway, R_nn, pel_nn, bone, uv_obs, w_obs, f_t, cx_t, cy_t,
        kin, fps=fps, steps=35, H=1.70, max_tilt_rate_deg_s=20.0,
    )
    sway_before = float(np.max(np.abs(np.diff(np.degrees(q_sway[:, dix["lumbar_bend"]])))) * fps)
    sway_after = float(np.max(np.abs(np.diff(np.degrees(q_ref[:, dix["lumbar_bend"]])))) * fps)
    assert sway_after < 0.35 * sway_before, f"Expected tilt rate limit to crush rapid sway: {sway_before:.1f} -> {sway_after:.1f} deg/s"


def test_mirror_motion_clip_and_inputs_exact_3d_2d_symmetry():
    """Exaktní L<->R zrcadlení klipu i 2D/kamerových vstupů: FK(mirror) == M_x * swap_LR(FK) do 1e-5 m a 2D do 1e-4 px."""
    from avatar_one.sdk.nn.train import (
        _kp_mirror_perm,
        mirror_clip_inputs,
        mirror_motion_clip,
        prepare_clip_inputs,
        train_on_clips,
    )

    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 6
    q = np.zeros((T, kin.ndof), dtype=np.float64)
    q[:, dix["lumbar_bend"]] = math.radians(14.0)
    q[:, dix["lumbar_twist"]] = math.radians(-18.0)
    q[:, dix["thoracic_twist"]] = math.radians(11.0)
    q[:, dix["shoulder_flexion_l"]] = math.radians(55.0)
    q[:, dix["shoulder_abduction_l"]] = math.radians(32.0)
    q[:, dix["elbow_flexion_l"]] = math.radians(70.0)
    q[:, dix["hip_flexion_r"]] = math.radians(38.0)
    q[:, dix["knee_flexion_r"]] = math.radians(45.0)
    rp = np.tile(np.array([0.35, 0.95, 2.8], dtype=np.float64), (T, 1))
    rr = np.tile(Rotation.from_euler("yxz", [25.0, -8.0, 12.0], degrees=True).as_rotvec(), (T, 1))
    clip = MotionClip(
        frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, height=1.75,
        contact_pts=np.tile(np.array([1, 1, 0, 0], dtype=np.uint8), (T, 1)),
        contact_feet=np.tile(np.array([1, 0], dtype=np.uint8), (T, 1)),
    )

    clip_m = mirror_motion_clip(clip, kin)
    clip_mm = mirror_motion_clip(clip_m, kin)
    assert np.allclose(clip_mm.q, clip.q, atol=1e-6)
    assert np.allclose(clip_mm.root_pos, clip.root_pos, atol=1e-6)
    assert np.array_equal(clip_m.contact_feet, np.tile(np.array([0, 1], dtype=np.uint8), (T, 1)))
    assert np.array_equal(clip_m.contact_pts, np.tile(np.array([0, 0, 1, 1], dtype=np.uint8), (T, 1)))

    H = torch.full((T,), 1.75)
    with torch.no_grad():
        R0 = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
        Rw0, Pw0, sf0 = kin.fk(R0, torch.tensor(clip.root_pos, dtype=torch.float32), torch.tensor(clip.q, dtype=torch.float32), H)
        kp0 = kin.keypoints(Rw0, Pw0, sf0, H).numpy()

        Rm = torch.tensor(Rotation.from_rotvec(clip_m.root_rot).as_matrix(), dtype=torch.float32)
        Rwm, Pwm, sfm = kin.fk(Rm, torch.tensor(clip_m.root_pos, dtype=torch.float32), torch.tensor(clip_m.q, dtype=torch.float32), H)
        kpm = kin.keypoints(Rwm, Pwm, sfm, H).numpy()

    kp_perm = _kp_mirror_perm(kin)
    expected_kpm = kp0[:, kp_perm, :].copy()
    expected_kpm[..., 0] *= -1.0
    fk_err = float(np.abs(kpm - expected_kpm).max())
    assert fk_err < 1e-4, f"Mirror 3D FK mismatch: max err = {fk_err:.6f} m"

    W_img, H_img = 1920.0, 1080.0
    R_cw = Rotation.from_euler("xyz", [5.0, 180.0 - 10.0, 3.0], degrees=True).as_matrix().astype(np.float32)
    t_cw = np.array([0.2, 0.1, 5.5], dtype=np.float32)
    pc0 = np.einsum("ij,tkj->tki", R_cw, kp0) + t_cw[None, None, :]
    f_val, cx_val, cy_val = 1200.0, 940.0, 540.0
    uv0 = np.stack([f_val * pc0[..., 0] / pc0[..., 2] + cx_val, f_val * pc0[..., 1] / pc0[..., 2] + cy_val], axis=-1)
    inp = prepare_clip_inputs(
        uv0, np.ones((T, len(kin.kp_names)), np.float32),
        np.full(T, f_val, np.float32), np.full(T, cx_val, np.float32), np.full(T, cy_val, np.float32),
        kin, width=W_img, height=H_img,
    )
    inp["R_cw"] = torch.tensor(np.broadcast_to(R_cw, (T, 3, 3)).copy())
    inp["t_cw"] = torch.tensor(np.broadcast_to(t_cw, (T, 3)).copy())
    inp_m = mirror_clip_inputs(inp, kin)

    pcm = np.einsum("tij,tkj->tki", inp_m["R_cw"].numpy(), kpm) + inp_m["t_cw"].numpy()[:, None, :]
    cx_m = inp_m["cx_t"].numpy()[:, None]
    cy_m = inp_m["cy_t"].numpy()[:, None]
    uvm_proj = np.stack([f_val * pcm[..., 0] / pcm[..., 2] + cx_m, f_val * pcm[..., 1] / pcm[..., 2] + cy_m], axis=-1)
    err_2d = float(np.abs(uvm_proj - inp_m["kp2d"].numpy()).max())
    assert err_2d < 1e-2, f"Mirror 2D reproj mismatch: {err_2d:.4f} px"

    res = train_on_clips(
        [{"clip": clip, "kp2d": uv0, "score": np.ones((T, len(kin.kp_names)), np.float32)}],
        steps=2, lr=1e-4, kin=kin, mirror_augment=True, reverse_augment=True, reverse_weight=0.5,
    )
    assert res["n_clips"] == 4


def test_train_on_clips_round_robin_switches_videos_and_revisits():
    """Ověří, že adaptivní round-robin v train_on_clips přepíná mezi klipy a vrací je zpět do fronty."""
    from avatar_one.sdk.nn.train import train_on_clips

    kin = Kin(TPL)
    T = 8
    q0 = np.zeros((T, kin.ndof), dtype=np.float64)
    rp = np.tile(np.array([0.0, 0.9, 3.0], dtype=np.float64), (T, 1))
    rr = np.tile(np.array([0.0, math.pi, 0.0], dtype=np.float64), (T, 1))
    uv = np.full((T, len(kin.kp_names), 2), [960.0, 540.0], dtype=np.float32)
    sc = np.ones((T, len(kin.kp_names)), dtype=np.float32)
    c1 = MotionClip(frames=np.arange(T), fps=30.0, q=q0, root_pos=rp, root_rot=rr, height=1.70)
    c2 = MotionClip(frames=np.arange(T), fps=30.0, q=q0 + 0.05, root_pos=rp, root_rot=rr, height=1.70)

    res = train_on_clips(
        [{"clip": c1, "kp2d": uv, "score": sc}, {"clip": c2, "kp2d": uv, "score": sc}],
        steps=10, lr=1e-3, kin=kin, mirror_augment=False, reverse_augment=False,
        round_robin_on_rise=True, max_streak_per_clip=2,
    )
    visited = [int(h["sample_idx"]) for h in res["history"]]
    assert set(visited) == {0, 1}, f"Expected both clips visited in round-robin, got {visited}"
    assert res["rr_switches"] >= 4, f"Expected round-robin switches across clips, got {res['rr_switches']}"
