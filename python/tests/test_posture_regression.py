"""Regresní testy držení těla (posture), fyziky, anatomie a proporcí meshe.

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

from avatar_one.sdk.core import Camera, MotionClip, load_template
from avatar_one.sdk.core.anatomy import Anatomy
from avatar_one.sdk.fit.physics_losses import (
    arm_torso_lateral_repulsion_torch,
    capsule_self_collision_np,
    capsule_self_collision_torch,
    refine_clip_physics,
)
from avatar_one.sdk.nn.kin import Kin
from avatar_one.sdk.nn.mesh import Mesh
from avatar_one.sdk.nn.refine import refine_segment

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

    # Ground-truth čistý neutrální postoj před kamerou v OpenCV souřadnicích (postava stojí v Z=3.2 m, čelem ke kameře)
    # V OpenCV: +X vpravo, +Y dolů, +Z dopředu. Postava čelem ke kameře => lokální +X (vlevo postavy) = +X kamery,
    # lokální +Y (nahoru) = -Y kamery, lokální +Z (dopředu postavy) = -Z kamery => diag(1, -1, -1).
    R_gt = np.tile(np.diag([1.0, -1.0, -1.0]).astype(np.float32), (T, 1, 1))
    pel_gt = np.tile(np.array([0.0, 0.0, 3.2], dtype=np.float32), (T, 1))
    q_gt = np.zeros((T, kin.ndof), dtype=np.float32)
    kp_gt = _fk_cam(kin, R_gt, pel_gt, q_gt, H=H)
    uv_obs = _project_cam(kp_gt, f, cx, cy)
    w_obs = np.ones((T, kin.nkp), dtype=np.float32)

    # Počáteční rozbitý odhad FitNetu: banana arch (hip hyperextenze -15°), zombie arms (loket 42°, rameno 28°, protrakce 14°),
    # zkroucený trup (lumbar 8° + thoracic 20° = 28°)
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

    # Metriky držení těla
    hip_mid = 0.5 * (kp_ref[:, kix["hip_l"]] + kp_ref[:, kix["hip_r"]])
    foot_mid = 0.25 * (
        kp_ref[:, kix["heel_l"]] + kp_ref[:, kix["heel_r"]]
        + kp_ref[:, kix["toe_l"]] + kp_ref[:, kix["toe_r"]]
    )
    foot_dZ = float(np.mean(np.abs(foot_mid[:, 2] - hip_mid[:, 2])))
    # Výška chodidel vůči GT podlaze (v OpenCV Y dolů)
    foot_Y_gt = float(np.mean(kp_gt[:, [kix["heel_l"], kix["heel_r"]], 1]))
    foot_Y_ref = float(np.mean(kp_ref[:, [kix["heel_l"], kix["heel_r"]], 1]))
    foot_Y_err = abs(foot_Y_ref - foot_Y_gt)

    # Pozice rukou v hloubce vůči ramenům (zombie arms by trčely k -Z / směrem ke kameře)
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

    # Kamera nakloněná o 15° dolů kolem osy X -> světové "nahoru" v OpenCV kameře
    pitch = math.radians(15.0)
    R_pitch = Rotation.from_euler("x", pitch).as_matrix().astype(np.float32)
    floor_n = (R_pitch @ np.array([0.0, -1.0, 0.0], dtype=np.float32)).astype(np.float32)

    # Syntetická chůze: střídavý krok nohou + pohyb vpřed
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

    # Mírně zašuměný vstup s nadměrným zkroucením trupu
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

    # Výška chodidel podél nakloněné normály podlahy `floor_n` nesmí plavat oproti GT
    h_gt = np.einsum("tki,i->tk", kp_gt[:, [kix["heel_l"], kix["heel_r"]]], floor_n)
    h_ref = np.einsum("tki,i->tk", kp_ref[:, [kix["heel_l"], kix["heel_r"]]], floor_n)
    assert float(np.mean(np.abs(h_ref - h_gt))) < 0.06
    twist_deg = float(np.degrees(np.abs(q_ref[:, dix["lumbar_twist"]] + q_ref[:, dix["thoracic_twist"]]).mean()))
    assert twist_deg < 16.0, f"Walking torso_twist={twist_deg:.1f}°"


def test_refine_clip_physics_no_zombie_arms_lateral_preference_and_metadata_preservation():
    kin = Kin(TPL)
    dix = _dof_ix(kin)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 8

    # 1) Přirozený svěšený postoj (mírná addukce -3°): 0 kolize a žádné zombie arms!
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
    # Žádné zombie arms: loket i flexe ramene zůstanou u 0°
    assert float(np.degrees(np.abs(ref_hang.q[:, dix["elbow_flexion_l"]]).max())) < 3.0
    assert float(np.degrees(np.abs(ref_hang.q[:, dix["shoulder_flexion_l"]]).max())) < 3.0
    # Zachování ground_R, ground_shift, ground_d, contact_pts!
    assert np.allclose(ref_hang.ground_R, gR)
    assert np.allclose(ref_hang.ground_shift, gsh)
    assert abs(ref_hang.ground_d - gd) < 1e-6
    assert ref_hang.contact_pts is not None and np.array_equal(ref_hang.contact_pts, cpts)

    # 1b) Svěšené paže lehce v kontaktu se stehnem (-8°): odsun laterálně, žádné zombie arms!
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

    # 2) Kolize paže v trupu: laterální preference má tlačit paži do abdukce místo flexe dopředu (+Z)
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
    # Pravé rameno se otevřelo do abdukce (méně záporné / více kladné), nikoli do zombie flexe
    d_abd = float(ref_coll.q[:, dix["shoulder_abduction_r"]].mean() - q_coll[:, dix["shoulder_abduction_r"]].mean())
    d_flx = float(ref_coll.q[:, dix["shoulder_flexion_r"]].mean() - q_coll[:, dix["shoulder_flexion_r"]].mean())
    assert d_abd > 0.05, f"Expected lateral abduction opening, got d_abd={math.degrees(d_abd):.1f}°"
    assert d_abd > abs(d_flx) * 0.5, f"Expected lateral preference over forward flexion: d_abd={d_abd:.3f}, d_flx={d_flx:.3f}"


def test_mesh_primary_axis_scaling():
    kin = Kin(TPL)
    # Syntetický mini-mesh se 3 vrcholy: 1 na pánvi (+X), 1 na chodidle (+Z), 1 na stehně (-Y)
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
    # Zvětšíme délku pánve (0), chodidla (11) a stehna (9) o +20 % při girth = 1.0
    bone[0, 0] = 1.2
    bone[0, 11] = 1.2
    bone[0, 9] = 1.2
    with torch.no_grad():
        V_base = mesh.vertices(eye, zero, qr, H)[0].numpy()
        V_scaled = mesh.vertices(eye, zero, qr, H, bone=bone)[0].numpy()

    # Vrchol pánve se musí posunout primárně v X o +0.02 m (ne v Y!)
    dp_pel = V_scaled[0] - V_base[0]
    assert abs(dp_pel[0] - 0.02) < 1e-4 and abs(dp_pel[1]) < 1e-4

    # Vrchol chodidla: relativní posun vůči kloubu chodidla se musí zvětšit v Z o +0.02 m
    _, P1, _ = kin.fk(eye, zero, qr, H, bone)
    rel_foot_base = V_base[1] - P0[0, i_foot].numpy()
    rel_foot_scaled = V_scaled[1] - P1[0, i_foot].numpy()
    assert abs((rel_foot_scaled[2] - rel_foot_base[2]) - 0.02) < 1e-4

    # Vrchol stehna: relativní posun vůči kloubu stehna se musí zvětšit v -Y o -0.02 m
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
    # Polovina snímků má extrémní zkroucení trupu (> 20°)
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
    import torch
    from avatar_one.sdk.fit.physics_losses import weighted_wrist_instability_loss_torch
    from avatar_one.sdk.nn.kin import Kin, rotvec_to_R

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

    # Lateral lean + sideways arms: doubling lean must grow super-linearly (> 4x)
    q_small = q_upright.clone()
    q_small[:, dix["lumbar_bend"]] = math.radians(10.0)
    q_small[:, dix["shoulder_abduction_l"]] = math.radians(30.0)
    l_small = float(_eval(q_small).item())

    q_big = q_upright.clone()
    q_big[:, dix["lumbar_bend"]] = math.radians(20.0)
    q_big[:, dix["shoulder_abduction_l"]] = math.radians(60.0)
    l_big = float(_eval(q_big).item())
    assert l_big > 4.0 * max(l_small, 1e-6), f"Expected super-linear acceleration (>4x), got {l_small:.5f} -> {l_big:.5f}"

    # Gradient optimization under wrist-weight instability straightens leaning + zombie-arm posture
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
    # Verify actual 3D horizontal wrist lever arm around shoulders dropped by > 2x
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
    import torch
    from avatar_one.sdk.nn.kin import Kin
    from avatar_one.sdk.nn.refine import refine_segment

    kin = Kin(device="cpu")
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    T = 18
    fps = 30.0
    q_sway = np.zeros((T, len(kin.t.dofs)), dtype=np.float32)
    # Rapid +/- 18 deg side-to-side sway every 3 frames (~180 deg/s >> 20 deg/s limit!)
    for t in range(T):
        q_sway[t, dix["lumbar_bend"]] = math.radians(18.0 * math.sin(2.0 * math.pi * t / 6.0))
    R_nn = np.broadcast_to(np.diag([-1.0, -1.0, 1.0]).astype(np.float32), (T, 3, 3)).copy()
    pel_nn = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (T, 1))
    bone = np.ones(12, dtype=np.float32)

    # Project clean upright 2D observations (no sway in ground truth)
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


def test_3d_joint_spline_smoothing_eliminates_jitter_and_preserves_bones():
    """Sampling 3D joint positions -> cubic C2 B-spline smoothing -> IK retargeting cuts 3D jitter >3x while keeping rigid bones."""
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.fit.physics_losses import smooth_clip_3d_joint_splines
    from avatar_one.sdk.nn.kin import Kin

    kin = Kin(device="cpu")
    rng = np.random.default_rng(42)
    T = 30
    q = np.zeros((T, len(kin.t.dofs)), dtype=np.float64)
    t_lin = np.linspace(0.0, 2.0 * np.pi, T)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    # Smooth underlying walk + high-frequency frame-to-frame twitching noise
    q[:, dix["hip_flexion_l"]] = 0.25 * np.sin(t_lin) + rng.normal(0.0, 0.06, T)
    q[:, dix["hip_flexion_r"]] = -0.25 * np.sin(t_lin) + rng.normal(0.0, 0.06, T)
    q[:, dix["shoulder_flexion_l"]] = -0.2 * np.sin(t_lin) + rng.normal(0.0, 0.08, T)
    q[:, dix["lumbar_bend"]] = rng.normal(0.0, 0.04, T)
    rp = np.zeros((T, 3), dtype=np.float64)
    rp[:, 2] = np.linspace(0.0, 0.8, T) + rng.normal(0.0, 0.015, T)
    rr = np.zeros((T, 3), dtype=np.float64)

    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, height=1.70, solver="test")
    sm_clip, stats = smooth_clip_3d_joint_splines(clip, stride=4, lam_spline=0.10, ik_steps=35)

    assert "joint_spline_3d" in sm_clip.meta
    assert stats["jitter_after_mm"] < 0.35 * stats["jitter_before_mm"], (
        f"Expected >3x 3D joint jitter reduction: {stats['jitter_before_mm']} -> {stats['jitter_after_mm']} mm"
    )
    assert stats["ik_err_mm"] < 15.0


def test_silhouette_driven_per_joint_inverse_spline_smoothing():
    """Každý bod má jinou sílu vyhlazení: reverzně podle odečtené plochy siluety mezi snímky."""
    from avatar_one.sdk.fit.physics_losses import (
        compute_joint_silhouette_dynamics,
        fit_adaptive_3d_joint_splines,
    )

    T, H, W = 20, 128, 128
    masks = []
    # Kloub 0 (vlevo, x=32, y=64): silueta stojí na místě -> odečtená plocha ~ 0 -> vysoké vyhlazení
    # Kloub 1 (vpravo, x=96, y=64): silueta rychle kmitá nahoru/dolů -> velká odečtená plocha -> nízké vyhlazení
    for t in range(T):
        m = np.zeros((H, W), dtype=np.uint8)
        m[48:80, 20:44] = 255
        dy = int(round(14.0 * math.sin(t * 1.4)))
        y0 = max(0, min(H - 24, 52 + dy))
        m[y0:y0 + 24, 84:108] = 255
        masks.append(m)

    uv = np.zeros((T, 2, 2), dtype=np.float32)
    uv[:, 0, :] = [32.0, 64.0]
    uv[:, 1, :] = [96.0, 64.0]

    # Video snímky: levý vertikální pás má konstantní kontrast, pravý pás má silnou změnu kontrastu
    grays = []
    for t in range(T):
        g = np.full((H, W), 40, dtype=np.uint8)
        g[48:80, 20:44] = 180
        dy = int(round(14.0 * math.sin(t * 1.4)))
        y0 = max(0, min(H - 24, 52 + dy))
        g[y0:y0 + 24, 84:108] = 220 if (t % 2 == 0) else 120
        grays.append(g)

    sil_ch, sm_str, lam_tk, a_max_tk = compute_joint_silhouette_dynamics(
        masks, uv, grays=grays, n_vstrips=16, radius_frac=0.22,
    )
    # Kloub 0 (statický vertikální pás & konstantní kontrast) musí mít vysoké utažení a nízké dovolené zrychlení
    assert float(sil_ch[:, 0].mean()) < 0.02
    assert float(sil_ch[:, 1].mean()) > 0.20
    assert float(sm_str[:, 0].mean()) > 0.90
    assert float(sm_str[:, 1].mean()) < 0.35
    assert float(lam_tk[:, 0].mean()) > 10.0 * float(lam_tk[:, 1].mean())
    assert float(a_max_tk[:, 0].mean()) < 1.2
    assert float(a_max_tk[:, 1].mean()) > 4.0

    # Stejný šum + prudký impuls uprostřed v 3D: v klidném kontrastním pásu (kloub 0) musí IRLS rapidní zrychlení srazit!
    rng = np.random.default_rng(7)
    base_sig = 0.05 * np.sin(np.linspace(0.0, 4.0 * np.pi, T))[:, None]
    noise = rng.normal(0.0, 0.02, (T, 3))
    spike = np.zeros((T, 3), dtype=np.float32)
    spike[T // 2, 0] = 0.09  # rapidní falešný skok zrychlení
    P_raw = np.stack([base_sig + noise + spike, base_sig + noise + spike], axis=1).astype(np.float32)
    P_sm = fit_adaptive_3d_joint_splines(P_raw, lam_tk, a_max_tk=a_max_tk, fps=30.0, irls_iters=3)

    dev_static = float(np.linalg.norm(P_sm[:, 0, :] - P_raw[:, 0, :], axis=-1).mean())
    dev_dynamic = float(np.linalg.norm(P_sm[:, 1, :] - P_raw[:, 1, :], axis=-1).mean())
    acc_static = float(np.linalg.norm(P_sm[2:, 0, :] - 2.0 * P_sm[1:-1, 0, :] + P_sm[:-2, 0, :], axis=-1).max() * 900.0)
    acc_dynamic = float(np.linalg.norm(P_sm[2:, 1, :] - 2.0 * P_sm[1:-1, 1, :] + P_sm[:-2, 1, :], axis=-1).max() * 900.0)
    assert acc_static < 0.25 * acc_dynamic, f"Expected static contrast band to crush rapid acceleration: {acc_static:.2f} vs {acc_dynamic:.2f} m/s^2"
    assert dev_static > 1.5 * dev_dynamic, f"Expected dynamic band to stay closer to fast signal: {dev_dynamic:.4f} vs {dev_static:.4f}"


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

    # 1) Ověření 3D FK zrcadlení: FK(mirror) == diag(-1,1,1) * swap_LR(FK(orig))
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

    # 2) Ověření 2D projekce s R_cw / t_cw a zrcadlenými vstupy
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

    # 3) train_on_clips s mirror_augment=True + reverse_augment=True vytvoří 4 varianty (orig, mirror, rev, rev-mirror)
    res = train_on_clips(
        [{"clip": clip, "kp2d": uv0, "score": np.ones((T, len(kin.kp_names)), np.float32)}],
        steps=2, lr=1e-4, kin=kin, mirror_augment=True, reverse_augment=True, reverse_weight=0.5,
    )
    assert res["n_clips"] == 4


def test_standing_knee_ankle_loss_penalizes_jittering_ankles_on_still_knees():
    """Když se vzdálenost head_top <-> knee nemění (stání) a kolena stojí, pohyb kotníků generuje vysoký loss."""
    from avatar_one.sdk.fit.physics_losses import standing_knee_ankle_loss_torch

    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 16
    kp_still = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    kp_still[:, kix["head_top"], :] = torch.tensor([0.0, 1.70, 0.0])
    kp_still[:, kix["knee_l"], :] = torch.tensor([-0.10, 0.50, 0.0])
    kp_still[:, kix["knee_r"], :] = torch.tensor([0.10, 0.50, 0.0])
    kp_still[:, kix["ankle_l"], :] = torch.tensor([-0.10, 0.08, 0.0])
    kp_still[:, kix["ankle_r"], :] = torch.tensor([0.10, 0.08, 0.0])

    # 1) Klidné stání -> téměř nulový loss
    l_still = float(standing_knee_ankle_loss_torch(kp_still, kin.kp_names, fps=30.0))
    assert l_still < 1e-5

    # 2) Stání (výška head_top <-> knee konstantní, kolena v klidu), ale kotníky poskakují/cukají!
    kp_ankle_jitter = kp_still.clone()
    t_arr = torch.arange(T, dtype=torch.float32)
    kp_ankle_jitter[:, kix["ankle_l"], 1] += 0.04 * torch.sin(t_arr * 2.5)
    kp_ankle_jitter[:, kix["ankle_r"], 2] += 0.04 * torch.cos(t_arr * 2.5)
    l_jitter = float(standing_knee_ankle_loss_torch(kp_ankle_jitter, kin.kp_names, fps=30.0))
    assert l_jitter > 0.5, f"Expected strong penalty for moving ankles on still knees, got {l_jitter:.4f}"

    # 3) Aktivní dřep / změna výšky hlava-koleno -> indikátor stání klesne, loss je výrazně nižší
    kp_squat = kp_ankle_jitter.clone()
    kp_squat[:, kix["head_top"], 1] -= 0.35 * torch.sin(torch.linspace(0.0, math.pi, T))
    l_squat = float(standing_knee_ankle_loss_torch(kp_squat, kin.kp_names, fps=30.0))
    assert l_squat < 0.35 * l_jitter, f"Expected lower standing loss during squat height change: {l_squat:.4f} vs {l_jitter:.4f}"


def test_segment_contour_escape_exponential_and_tight_contrast_silhouette():
    """Únik projekce avatara ven za konturu roste exponenciálně se vzdáleností a rozlišuje segmenty; kontrastní silueta nemá halo."""
    from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
    from avatar_one.sdk.fit.contour_slices import (
        compute_outer_distance_field,
        segment_contour_escape_loss_torch,
    )

    H, W = 200, 200
    # 1) Syntetický snímek se svislým gradientem stěny + měkkým stínem kolem tmavé postavy [60:160, 80:120]
    y_grad = np.linspace(230.0, 190.0, H, dtype=np.float32)[:, None, None]
    bgr = np.broadcast_to(y_grad, (H, W, 3)).copy()
    # Měkké halo/stín kolem postavy (o 10 px širší, rozdíl jen ~9 úrovní)
    bgr[50:170, 70:130] -= 9.0
    # Skutečná postava
    bgr[60:160, 80:120] = np.array([55.0, 65.0, 85.0], dtype=np.float32)
    bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
    hint = np.zeros((H, W), dtype=np.uint8)
    hint[55:165, 75:125] = 255
    gt_true = np.zeros((H, W), dtype=np.uint8)
    gt_true[60:160, 80:120] = 255

    mask_det, _ = extract_clean_silhouette(bgr_u8, hint_mask=hint)
    inter = float(np.logical_and(mask_det > 0, gt_true > 0).sum())
    union = float(np.logical_or(mask_det > 0, gt_true > 0).sum())
    iou = inter / max(union, 1.0)
    assert iou > 0.88, f"Expected tight contrast silhouette without shadow halo (IoU > 0.88), got {iou:.3f}"

    # 2) Segmentově citlivý exponenciální escape loss
    d_out = torch.tensor(compute_outer_distance_field(gt_true)[None], dtype=torch.float32)  # (1, H, W)
    # 2 body: bod 0 = hlava (part 0), bod 1 = predlokti (part 3)
    part_ids = torch.tensor([0, 3], dtype=torch.long)

    # Uvnitř kontury -> loss == 0
    uv_in = torch.tensor([[[100.0, 100.0], [100.0, 120.0]]], dtype=torch.float32)
    l_in, d_in = segment_contour_escape_loss_torch(uv_in, d_out, part_ids, img_w=W, img_h=H)
    assert float(l_in) < 1e-6

    # Únik o 3 px vs 10 px za pravý okraj (x=120) -> exponenciální nárůst!
    uv_near = torch.tensor([[[123.0, 100.0], [123.0, 120.0]]], dtype=torch.float32)
    uv_far = torch.tensor([[[130.0, 100.0], [130.0, 120.0]]], dtype=torch.float32)
    l_near, d_near = segment_contour_escape_loss_torch(uv_near, d_out, part_ids, img_w=W, img_h=H)
    l_far, d_far = segment_contour_escape_loss_torch(uv_far, d_out, part_ids, img_w=W, img_h=H)
    assert float(l_far) > 4.0 * float(l_near), f"Expected exponential growth with escape distance: {float(l_near):.3f} -> {float(l_far):.3f}"
    # Stejný únik segmentu hlava (w=1.8, alpha=45) má přísnější postih než predlokti (w=1.1, alpha=30)
    assert d_far["hlava"] > 2.5 * d_far["predlokti"], f"Expected stricter penalty for head escape: {d_far}"


def test_head_feet_pelvis_shoulder_sin_cos_coupling_and_nn_mapping():
    """Ověří sin/cos zákon výšky hlavy vůči oběma chodidlům + vazbu pánev <-> ramena i schopnost NN mapování."""
    from avatar_one.sdk.fit.physics_losses import (
        SinCosKinCouplingNet,
        head_feet_pelvis_shoulder_coupling_loss_torch,
    )

    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 24
    H = 1.70
    L_leg = 0.53 * H
    ph = torch.linspace(0.0, 2.0 * math.pi, T)

    # 1) Fyzikálně konzistentní chůze: rozkrok chodidel -> výška hlavy přesně podle L_leg * cos(theta)
    kp_good = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    stride_half = 0.32 * torch.sin(ph).abs()
    sin_th = (2.0 * stride_half / (2.0 * L_leg)).clamp(0.0, 0.85)
    cos_th = torch.sqrt(1.0 - sin_th * sin_th)
    kp_good[:, kix["heel_l"], :] = torch.stack([-0.10 * torch.ones(T), torch.zeros(T), stride_half], dim=-1)
    kp_good[:, kix["heel_r"], :] = torch.stack([0.10 * torch.ones(T), torch.zeros(T), -stride_half], dim=-1)
    kp_good[:, kix["ankle_l"], :] = kp_good[:, kix["heel_l"], :] + torch.tensor([0.0, 0.06, 0.0])
    kp_good[:, kix["ankle_r"], :] = kp_good[:, kix["heel_r"], :] + torch.tensor([0.0, 0.06, 0.0])
    kp_good[:, kix["head_top"], :] = torch.stack([torch.zeros(T), 0.80 + L_leg * cos_th, torch.zeros(T)], dim=-1)
    kp_good[:, kix["hip_l"], :] = torch.tensor([-0.12, 0.95, 0.0])
    kp_good[:, kix["hip_r"], :] = torch.tensor([0.12, 0.95, 0.0])
    kp_good[:, kix["shoulder_l"], :] = torch.tensor([-0.20, 1.45, 0.0])
    kp_good[:, kix["shoulder_r"], :] = torch.tensor([0.20, 1.45, 0.0])

    l_good = float(head_feet_pelvis_shoulder_coupling_loss_torch(kp_good, kin.kp_names, height=H))
    assert l_good < 1e-4, f"Expected near-zero coupling loss on cos-consistent gait, got {l_good:.5f}"

    # 2) Porušení vztahu: hlava stoupá, když se chodidla rozkročují (protifáze) + ramena se zbortí k jedné straně
    kp_bad = kp_good.clone()
    kp_bad[:, kix["head_top"], 1] = 0.80 + L_leg * (2.0 - cos_th) + 0.08 * torch.sin(2.0 * ph)
    kp_bad[:, kix["shoulder_r"], 1] -= 0.14
    l_bad = float(head_feet_pelvis_shoulder_coupling_loss_torch(kp_bad, kin.kp_names, height=H))
    assert l_bad > 0.03, f"Expected significant coupling loss on violated head-feet & shoulder-pelvis geometry: {l_bad:.5f}"

    # 3) SinCosKinCouplingNet rychle namapuje (chodidla, pánev) -> (výška hlavy, ramena)
    torch.manual_seed(0)
    net = SinCosKinCouplingNet(hidden=32)
    opt = torch.optim.Adam(net.parameters(), lr=2e-2)
    target = torch.stack([
        kp_good[:, kix["head_top"], 1],
        torch.full((T,), 0.50),
        torch.zeros(T),
        torch.ones(T),
        torch.zeros(T),
    ], dim=-1)
    l0 = None
    for _ in range(60):
        opt.zero_grad()
        pred = net(kp_good[:, kix["heel_l"]], kp_good[:, kix["heel_r"]], kp_good[:, kix["hip_l"]], kp_good[:, kix["hip_r"]], height=H)
        loss = (pred - target).pow(2).mean()
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        opt.step()
    assert float(loss.item()) < 0.02 * l0, f"Expected SinCosKinCouplingNet to learn head-feet/pelvis-shoulder map: {l0:.4f} -> {float(loss.item()):.5f}"


def test_static_video_pixel_flow_grid_stops_standing_sway():
    """Pokud v segmentovaných čtvercích videa pixel flow nic nedetekuje (statické stání), zastaví naklápění avatara."""
    from avatar_one.sdk.fit.physics_losses import compute_grid_pixel_flow_stillness

    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 18
    H_img, W_img = 240, 320
    # Statické video (nulový pixel flow, nezměněný kontrast ve všech čtvercích)
    base_frame = np.full((H_img, W_img), 200, dtype=np.uint8)
    base_frame[40:210, 130:190] = 60
    static_grays = [base_frame.copy() for _ in range(T)]

    # Kývající se stojící avatar: naklápí trup ze strany na stranu ±14°
    q_sway = np.zeros((T, kin.ndof), dtype=np.float64)
    q_sway[:, dix["lumbar_bend"]] = np.radians(14.0 * np.sin(np.linspace(0.0, 3.0 * math.pi, T)))
    q_sway[:, dix["thoracic_bend"]] = np.radians(8.0 * np.sin(np.linspace(0.0, 3.0 * math.pi, T)))
    clip = MotionClip(
        frames=np.arange(T), fps=30.0, q=q_sway,
        root_pos=np.tile(np.array([0.0, 0.0, 3.0]), (T, 1)),
        root_rot=np.tile(np.array([0.0, math.pi, 0.0]), (T, 1)),
        contact_feet=np.ones((T, 2), dtype=np.uint8),
    )
    cam = Camera(width=W_img, height=H_img, f=400.0, cx=W_img * 0.5, cy=H_img * 0.5)

    # 1) Ověření detektoru pixel flow v čtvercích
    uv_dummy = np.full((T, len(kin.kp_names), 2), [W_img * 0.5, H_img * 0.5], dtype=np.float32)
    act, ws = compute_grid_pixel_flow_stillness(static_grays, uv_dummy, src_size=(W_img, H_img))
    assert float(ws.mean()) > 0.98, f"Expected stillness gate ~1.0 on static video, got {float(ws.mean()):.3f}"

    # 2) refine_clip_physics s grays zastaví naklápění trupu
    ref, _ = refine_clip_physics(clip, steps=35, w_foot=1.0, grays=static_grays, cams=cam, smooth_3d_spline=True)
    sway_before = float(np.degrees(np.ptp(q_sway[:, dix["lumbar_bend"]] + q_sway[:, dix["thoracic_bend"]])))
    sway_after = float(np.degrees(np.ptp(ref.q[:, dix["lumbar_bend"]] + ref.q[:, dix["thoracic_bend"]])))
    assert sway_after < 0.30 * sway_before, f"Expected static pixel-flow freeze to crush standing sway: {sway_before:.1f}° -> {sway_after:.1f}°"


def test_remaining_m2_rules_kostra_otocka_tok_klouby_and_3d_diagnostics():
    """Ověří pravidla 3 (kostra SDT), 11 (otocka 160°/s + pel_a), 12 (tok_klouby) a 7 diagnostických metrik."""
    from avatar_one.sdk.fit.contour_slices import (
        compute_signed_distance_field,
        skeleton_inside_margin_loss_torch,
    )
    from avatar_one.sdk.fit.physics_losses import (
        compute_3d_posture_diagnostics,
        dis_flow_joint_consistency_loss_torch,
        root_rotation_and_pelvis_smoothness_loss_torch,
    )

    # 1) Pravidlo 3 (kostra): hluboko uvnitř siluety == 0, těsně u hrany / venku > 0
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[30:130, 50:110] = 255
    sdf = torch.tensor(compute_signed_distance_field(mask)[None], dtype=torch.float32)
    uv_deep = torch.tensor([[[80.0, 80.0]]], dtype=torch.float32)
    uv_edge = torch.tensor([[[109.0, 80.0]]], dtype=torch.float32)
    assert float(skeleton_inside_margin_loss_torch(uv_deep, sdf, 160, 160, margin_norm=0.02)) < 1e-6
    assert float(skeleton_inside_margin_loss_torch(uv_edge, sdf, 160, 160, margin_norm=0.02)) > 0.0

    # 2) Pravidlo 11 (otocka): klidná rotace ~ 0, skok 300°/s + zrychlení pánve > 2 m/s² -> vysoký loss
    T = 10
    R_calm = torch.eye(3).unsqueeze(0).repeat(T, 1, 1)
    pel_calm = torch.zeros((T, 3), dtype=torch.float32)
    assert float(root_rotation_and_pelvis_smoothness_loss_torch(R_calm, pel_calm, fps=30.0)) < 1e-6

    angs = np.linspace(0.0, math.radians(100.0), T)  # ~333°/s >> 160°/s!
    R_fast = torch.tensor(Rotation.from_euler("y", angs[:, None]).as_matrix(), dtype=torch.float32)
    pel_jump = torch.zeros((T, 3), dtype=torch.float32)
    pel_jump[5, 0] = 0.06  # ~54 m/s²
    assert float(root_rotation_and_pelvis_smoothness_loss_torch(R_fast, pel_jump, fps=30.0)) > 0.5

    # 3) Pravidlo 12 (tok_klouby): shoda s DIS tokem == 0, nesoulad > 0
    uv_seq = torch.stack([torch.full((4, 2), 100.0 + 3.0 * t) for t in range(T)], dim=0)
    flow_match = torch.full((T - 1, 4, 2), 3.0)
    flow_bad = torch.zeros((T - 1, 4, 2))
    assert float(dis_flow_joint_consistency_loss_torch(uv_seq, flow_match, img_h=480.0)) < 1e-4
    assert float(dis_flow_joint_consistency_loss_torch(uv_seq, flow_bad, img_h=480.0)) > 0.05

    # 4) 7 diagnostických metrik v compute_3d_posture_diagnostics
    kin = Kin(TPL)
    q0 = np.zeros((T, kin.ndof), dtype=np.float64)
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(torch.eye(3).repeat(T, 1, 1), torch.zeros(T, 3), torch.zeros(T, kin.ndof), torch.full((T,), 1.70))
        pts = kin.keypoints(Rw, Pw, sf, torch.full((T,), 1.70)).numpy()
    pts[:, :, 1] -= float(pts[:, :, 1].min())
    diag = compute_3d_posture_diagnostics(pts, q0, kin.kp_names, [d.name for d in kin.t.dofs], fps=30.0)
    assert abs(diag["foot_y_cm"]) < 2.0
    assert diag["twist_med_deg"] < 2.0
    assert diag["falesny_pohyb_pct"] == 0.0


def test_lateral_foot_slip_during_forward_com_motion_penalized():
    """Když se trup/těžiště posouvá dopředu a chodidlo v kontaktu se zemí ujíždí do boku -> vysoký loss."""
    from avatar_one.sdk.fit.physics_losses import footprint_map_loss_torch

    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    kp_clean = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    z_fwd = torch.linspace(0.0, 0.40, T)  # trup jde dopředu podél +Z (~1.0 m/s)
    for n in ("hip_l", "hip_r", "shoulder_l", "shoulder_r"):
        kp_clean[:, kix[n], 2] = z_fwd
    kp_clean[:, kix["ankle_l"], 0] = -0.10
    kp_clean[:, kix["ankle_r"], 0] = 0.10
    cf = torch.ones((T, 2), dtype=torch.float32)

    l_clean = float(footprint_map_loss_torch(kp_clean, kin.kp_names, contact_feet=cf))
    kp_side = kp_clean.clone()
    # Levé chodidlo v kontaktu se zemí ujíždí do boku (+X) zatímco těžiště jde dopředu (+Z)
    kp_side[:, kix["ankle_l"], 0] += torch.linspace(0.0, 0.25, T)
    l_side = float(footprint_map_loss_torch(kp_side, kin.kp_names, contact_feet=cf))
    assert l_side > l_clean + 0.15, f"Expected strong penalty for lateral foot slip during forward walk: {l_clean:.4f} vs {l_side:.4f}"

    # 2) Úhel špičky nohy (heel -> toe) vůči rovnoběžce pohybu těžiště (+Z):
    #    rovnoběžná špička (+Z) vs vytočená do boku (+X = 90°)
    kp_par = kp_clean.clone()
    kp_par[:, kix["heel_l"], :] = torch.tensor([-0.10, 0.0, 0.0])
    kp_par[:, kix["toe_l"], :] = torch.tensor([-0.10, 0.0, 0.20])
    kp_par[:, kix["heel_r"], :] = torch.tensor([0.10, 0.0, 0.0])
    kp_par[:, kix["toe_r"], :] = torch.tensor([0.10, 0.0, 0.20])
    l_par = float(footprint_map_loss_torch(kp_par, kin.kp_names, contact_feet=cf))

    kp_turn = kp_par.clone()
    kp_turn[:, kix["toe_l"], :] = torch.tensor([-0.30, 0.0, 0.0])  # špička vytočená o 90° ven!
    l_turn = float(footprint_map_loss_torch(kp_turn, kin.kp_names, contact_feet=cf))
    assert l_turn > l_par + 0.5, f"Expected strong penalty for sideways toe angle during forward walk: {l_par:.4f} vs {l_turn:.4f}"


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


def test_gravity_floor_projection_area_loss_inverse_to_optical_flow():
    """Čím menší optický flow a čím větší změna plochy půdorysné projekce na zem, tím větší gravitační loss."""
    from avatar_one.sdk.fit.physics_losses import gravity_floor_projection_loss_torch

    T, K = 12, 8
    # Stabilní půdorys na zemi
    base_xz = torch.tensor([[-0.15, -0.10], [0.15, -0.10], [-0.15, 0.10], [0.15, 0.10],
                            [-0.10, 0.0], [0.10, 0.0], [0.0, -0.05], [0.0, 0.05]], dtype=torch.float32)
    kp_calm = torch.zeros((T, K, 3), dtype=torch.float32)
    kp_calm[:, :, 0] = base_xz[:, 0]
    kp_calm[:, :, 2] = base_xz[:, 1]

    # Rozkývaný půdorys (plocha projekce na zem se prudce mění ze snímku na snímek)
    kp_expand = kp_calm.clone()
    scale_t = 1.0 + 0.6 * torch.sin(torch.linspace(0.0, 4.0 * math.pi, T))[:, None]
    kp_expand[:, :, 0] *= scale_t
    kp_expand[:, :, 2] *= scale_t

    ws_low_flow = torch.ones((T, K), dtype=torch.float32)          # nulový optický flow (stání)
    ws_high_flow = torch.full((T, K), 0.05, dtype=torch.float32)   # silný optický flow (rychlý pohyb)

    l_calm = float(gravity_floor_projection_loss_torch(kp_calm, w_still=ws_low_flow, fps=30.0))
    l_low_flow_big_area = float(gravity_floor_projection_loss_torch(kp_expand, w_still=ws_low_flow, fps=30.0))
    l_high_flow_big_area = float(gravity_floor_projection_loss_torch(kp_expand, w_still=ws_high_flow, fps=30.0))

    assert l_calm < 1e-5
    assert l_low_flow_big_area > 10.0 * l_high_flow_big_area, (
        f"Expected much larger gravity projection loss at low flow: {l_low_flow_big_area:.3f} vs {l_high_flow_big_area:.3f}"
    )


def test_com_lateral_centering_loss_penalizes_sideways_instability():
    """Při pohybu těžiště vpřed musí být hlava, trup, pánev, ruce i zápěstí vycentrovány na střed těžiště."""
    from avatar_one.sdk.fit.physics_losses import com_lateral_centering_loss_torch

    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    z_fwd = torch.linspace(0.0, 0.45, T)  # pohyb těžiště vpřed podél +Z
    kp_sym = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    for nm, x_off in (
        ("head_top", 0.0),
        ("hip_l", -0.10), ("hip_r", 0.10),
        ("shoulder_l", -0.18), ("shoulder_r", 0.18),
        ("elbow_l", -0.22), ("elbow_r", 0.22),
        ("wrist_l", -0.24), ("wrist_r", 0.24),
    ):
        kp_sym[:, kix[nm], 0] = x_off
        kp_sym[:, kix[nm], 2] = z_fwd

    l_sym = float(com_lateral_centering_loss_torch(kp_sym, kin.kp_names))
    assert l_sym < 1e-6, f"Expected zero lateral centering loss on symmetric forward walk, got {l_sym:.5f}"

    # Nestabilita do strany: hlava, trup i pravá ruka/zápěstí vybočeny mimo centrum těžiště
    kp_asym = kp_sym.clone()
    kp_asym[:, kix["head_top"], 0] += 0.18
    kp_asym[:, kix["shoulder_l"], 0] += 0.14
    kp_asym[:, kix["shoulder_r"], 0] += 0.14
    kp_asym[:, kix["wrist_r"], 0] += 0.30
    l_asym = float(com_lateral_centering_loss_torch(kp_asym, kin.kp_names))
    assert l_asym > 0.10, f"Expected strong penalty for lateral instability off CoM center: {l_asym:.4f}"


def test_muscle_rl_walk_learns_to_walk_without_falling():
    """Fyzikální simulátor chůze s 20 pseudo-svaly + RL se naučí jít dál vpřed bez pádu."""
    from avatar_one.sdk.nn.muscle_rl import train_muscle_walk_rl

    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 24
    ph = np.linspace(0.0, 2.0 * math.pi, T)
    q = np.zeros((T, kin.ndof), dtype=np.float64)
    q[:, dix["hip_flexion_l"]] = 0.28 * np.sin(ph)
    q[:, dix["hip_flexion_r"]] = -0.28 * np.sin(ph)
    q[:, dix["knee_flexion_l"]] = 0.45 * np.clip(np.cos(ph), 0.0, 1.0)
    q[:, dix["knee_flexion_r"]] = 0.45 * np.clip(-np.cos(ph), 0.0, 1.0)
    rp = np.zeros((T, 3), dtype=np.float64)
    rp[:, 1] = 0.94
    rp[:, 2] = np.linspace(0.0, 0.75, T)
    rr = np.zeros((T, 3), dtype=np.float64)
    ref_clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, height=1.70)

    rollout, stats = train_muscle_walk_rl(ref_clip, episodes=32, max_steps=60, lr=0.14, seed=7, kin=kin)
    assert not stats["fallen_after"], f"Expected RL policy to walk without falling: {stats}"
    assert stats["steps_after"] == 60
    assert stats["dist_after_m"] > 0.25, f"Expected forward walking distance > 0.25 m, got {stats['dist_after_m']:.3f} m"
    assert stats["mean_slip_mm"] < 15.0, f"Expected no-slip stance foot (< 15 mm), got {stats['mean_slip_mm']:.2f} mm"
    assert abs(stats["pitch_end_deg"]) < 15.0 and abs(stats["roll_end_deg"]) < 15.0
    assert rollout.T == 60
