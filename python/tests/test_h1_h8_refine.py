"""Unit testy pro H1–H7 + C10 opravy `refine_segment`, `foot_turn_anchors` a `balloon_fit`:
- H1/H2: 2D per-foot detekce švihu, uvolnění otočky na místě (>25° / >=30 °/s) místo piruety na obou zamčených nohách
- H3: hradlo podlahy (`resolve_floor_gate`) pro teleobjektiv, zástupný ingest, neplatnou výšku kamery a oříznuté nohy
- H5: `balloon_fit` omezení jednosnímkového skoku yaw (`<= max_yaw_jump_deg`) + plynulé rozlití do sousedů
- H6: hloubkové škálování metrických priorů (`compute_depth_scale`) na velké vzdálenosti
- H7: okrajové prořezání dolních končetin (`clean_detections`, `_lower_body_visibility`)
- C10: penalizace úhlové rychlosti (320 °/s) a úhlového zrychlení (1800 °/s²) se zachováním `yaw_explore`
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.balloon_fit import BalloonConfig, _clamp_balloon_rotation, balloon_warmstart_sequence
from avatar_one.sdk.nn.foot_turn_anchors import (
    YAW_ACC_LIM_DEG_S2,
    YAW_LIM_DEG_S,
    _detect_foot_2d_swing,
    _detect_foot_anchors,
    _lower_body_visibility,
    _pelvis_yaw_deg_and_rate,
    boost_swing_foot_weights,
    compute_depth_scale,
    resolve_floor_gate,
    yaw_rate_and_accel_loss,
)
from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn.refine import clean_detections, refine_segment
from avatar_one.sdk.nn.yaw_explore import YawExploreConfig


def _fk_cam(kin: Kin, R: np.ndarray, pel: np.ndarray, q: np.ndarray, H: float = 1.70) -> np.ndarray:
    T = len(q)
    Rt = torch.as_tensor(R, dtype=torch.float32)
    pt = torch.as_tensor(pel, dtype=torch.float32)
    qt = torch.as_tensor(q, dtype=torch.float32)
    Ht = torch.full((T,), float(H), dtype=torch.float32)
    bt = torch.ones((T, len(FN.BONES)), dtype=torch.float32)
    off0 = kin.offset[0] * float(H)
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0), qt, Ht, bt)
        return kin.keypoints(Rw, Pw, sf, Ht).cpu().numpy()


def _project_uv(kp3: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    z = np.maximum(kp3[..., 2], 0.1)
    return np.stack([f * kp3[..., 0] / z + cx, f * kp3[..., 1] / z + cy], axis=-1).astype(np.float32)


def test_h1_h2_turn_in_place_is_not_standing_and_never_locks_both_feet() -> None:
    """H1+H2: Otočka na místě (90° za 30 snímků @ 30 fps = 90 °/s) nesmí být 'standing' a nesmí zamknout obě nohy."""
    kin = Kin(device="cpu")
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 30
    fps = 30.0
    angles = np.linspace(0.0, math.radians(90.0), T, dtype=np.float32)
    # OpenCV kamera: +Y dolů -> rotace kolem světového nahoru [0, -1, 0]
    R_base = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    R_seq = np.stack([
        (Rotation.from_rotvec([0.0, -float(a), 0.0]).as_matrix() @ R_base).astype(np.float32)
        for a in angles
    ])
    pel = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (T, 1))
    q = np.zeros((T, kin.ndof), dtype=np.float32)
    X0 = _fk_cam(kin, R_seq, pel, q)

    yaw_deg, yaw_dps = _pelvis_yaw_deg_and_rate(X0, ix, fps, floor_n=np.array([0.0, -1.0, 0.0], np.float32))
    assert float(np.ptp(yaw_deg)) > 85.0
    assert float(np.median(yaw_dps)) > 75.0

    # Vytvoříme 2D pozorování, kde levá noha dělá přešlap v t=8..14 a pravá v t=18..24
    uv = _project_uv(X0, 1000.0, 540.0, 960.0)
    w = np.ones((T, kin.nkp), dtype=np.float32)
    for k in ("ankle_l", "heel_l", "toe_l"):
        uv[8:15, ix[k], 1] -= 42.0  # zdvih > 3 % výšky postavy (~600 px)
    for k in ("ankle_r", "heel_r", "toe_r"):
        uv[18:25, ix[k], 1] -= 42.0

    swings_2d, lifts_2d, _ = _detect_foot_2d_swing(uv, w, ix)
    assert swings_2d[0][10] and not swings_2d[1][10]
    assert swings_2d[1][21] and not swings_2d[0][21]
    assert float(lifts_2d[0][10]) > 0.03

    _, w_xz, w_y, w_vel, standing = _detect_foot_anchors(
        X0, ix, fps, floor_n=np.array([0.0, -1.0, 0.0], np.float32),
        lock_standing_horiz=True, uv_obs=uv, w_obs=w,
    )
    # H1: při otočce ~150 °/s nesmí být postava klasifikována jako stojící
    assert not bool(standing.any())
    # H2: na snímcích švihu musí být švihová noha plně uvolněná (w_xz = w_y = w_vel = 0)
    assert float(w_xz[8:15, 0].max()) == 0.0 and float(w_y[8:15, 0].max()) == 0.0 and float(w_vel[8:15, 0].max()) == 0.0
    assert float(w_xz[18:25, 1].max()) == 0.0 and float(w_y[18:25, 1].max()) == 0.0 and float(w_vel[18:25, 1].max()) == 0.0
    # H2: během aktivní otočky (>25° v okně) nesmí být v žádném snímku zamčené obě nohy najednou
    both_locked = ((w_y[:, 0] + w_y[:, 2]) > 0) & ((w_y[:, 1] + w_y[:, 3]) > 0)
    assert not bool(both_locked[4:-4].any())

    # H2: boost_swing_foot_weights obnoví a zesílí utlumenou 2D váhu na švihové noze
    w_t = torch.as_tensor(w)
    w_att = w_t * 0.15
    w_boosted = boost_swing_foot_weights(w_att, w_t, ix, swings_2d, w_xz=torch.as_tensor(w_xz))
    assert float(w_boosted[10, ix["ankle_l"]]) >= 1.5
    assert float(w_boosted[10, ix["heel_l"]]) >= 1.5


def test_h1_h2_refine_segment_steps_instead_of_spinning_on_pinned_feet() -> None:
    """Integrace H1+H2 v `refine_segment`: surová bloková rotace s 2D přešlapy udělá skutečné kroky místo piruety."""
    from avatar_one.sdk.fit.metrics.motion_quality import quality

    kin = Kin(device="cpu")
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    T = 36
    fps = 30.0
    f_val, cx_val, cy_val = 1000.0, 540.0, 540.0
    R_base = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    angles = np.linspace(0.0, math.radians(110.0), T, dtype=np.float32)
    R_gt = np.stack([(Rotation.from_rotvec([0.0, -float(a), 0.0]).as_matrix() @ R_base).astype(np.float32) for a in angles])
    pel_gt = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (T, 1))

    # GT má dva střídavé přešlapy (L v t~11, P v t~24), zatímco surový vstup z FitNetu je čistá tuhá bloková rotace (q_raw = 0)
    q_gt = np.zeros((T, kin.ndof), dtype=np.float32)
    b1 = np.exp(-0.5 * ((np.arange(T) - 11.0) / 3.0) ** 2).astype(np.float32)
    b2 = np.exp(-0.5 * ((np.arange(T) - 24.0) / 3.0) ** 2).astype(np.float32)
    q_gt[:, dix["hip_flexion_l"]] = 0.50 * b1
    q_gt[:, dix["knee_flexion_l"]] = 0.90 * b1
    q_gt[:, dix["ankle_dorsiflexion_l"]] = 0.40 * b1
    q_gt[:, dix["hip_flexion_r"]] = 0.50 * b2
    q_gt[:, dix["knee_flexion_r"]] = 0.90 * b2
    q_gt[:, dix["ankle_dorsiflexion_r"]] = 0.40 * b2
    X_gt = _fk_cam(kin, R_gt, pel_gt, q_gt)
    uv_obs = _project_uv(X_gt, f_val, cx_val, cy_val)
    w_obs = np.ones((T, kin.nkp), dtype=np.float32)

    q_raw = np.zeros_like(q_gt)
    X_raw = _fk_cam(kin, R_gt, pel_gt, q_raw)
    m_raw = quality(X_raw, np.arange(T), kin.kp_names, fps=fps, floor_n=(0.0, -1.0, 0.0))
    assert m_raw["kroky_n"] == 0 and m_raw["otoc_bez_kroku_100"] > 5.0

    q_ref, R_ref, pel_ref = refine_segment(
        q_raw, R_gt, pel_gt, np.ones(len(FN.BONES), np.float32), uv_obs, w_obs,
        np.full(T, f_val, np.float32), np.full(T, cx_val, np.float32), np.full(T, cy_val, np.float32),
        kin, fps=fps, steps=35,
    )
    X_ref = _fk_cam(kin, R_ref, pel_ref, q_ref)
    m_ref = quality(X_ref, np.arange(T), kin.kp_names, fps=fps, floor_n=(0.0, -1.0, 0.0))
    assert m_ref["kroky_n"] >= 2
    assert m_ref["otoc_bez_kroku_100"] == 0.0
    assert m_ref["sire_postoje_ptp_cm"] > 15.0
    assert m_ref["spin_stoj_100"] < 25.0


def test_h3_floor_gate_disables_invalid_camera_and_telephoto() -> None:
    """H3: `resolve_floor_gate` vypne podlahu u teleobjektivu, zástupného ingestu, výšky <0.2/>3.0 m a ořezu."""
    vis_ok = np.ones(20, dtype=np.float32)
    vis_crop = np.zeros(20, dtype=np.float32)
    f_norm = np.full(20, 1100.0, dtype=np.float32)
    f_tele = np.full(20, 12000.0, dtype=np.float32)
    cy = np.full(20, 540.0, dtype=np.float32)  # H_img = 1080

    # Normální kamera -> podlaha zapnutá
    _, en_ok = resolve_floor_gate(None, None, vis_ok, f_norm, cy, img_h=1080.0)
    assert en_ok is True

    # Oříznuté dolní končetiny -> podlaha vypnutá
    _, en_crop = resolve_floor_gate(None, None, vis_crop, f_norm, cy, img_h=1080.0)
    assert en_crop is False

    # Nekalibrovaný teleobjektiv (f = 12000 > 3 * 1080) -> podlaha vypnutá
    _, en_tele = resolve_floor_gate(None, None, vis_ok, f_tele, cy, img_h=1080.0)
    assert en_tele is False

    # Zástupná geometrie ingestu (1.2 m / 0° / 0°) a neplatná výška kamery (-0.05 m, 5.43 m) -> vypnuto
    cam_placeholder = {"pose_world": {"rotvec": [0.0, 0.0, 0.0], "position_m": [0.0, 1.2, 0.0], "height_m": 1.2}}
    cam_low = {"pose_world": {"rotvec": [0.1, 0.0, 0.0], "position_m": [0.0, -0.05, 0.0], "height_m": -0.05, "source": "ground"}}
    cam_high = {"pose_world": {"rotvec": [0.2, 0.0, 0.0], "position_m": [0.0, 5.43, 0.0], "height_m": 5.43, "source": "ground"}}
    cam_valid = {"pose_world": {"rotvec": [0.15, 0.0, 0.0], "position_m": [0.0, 1.45, 0.0], "height_m": 1.45, "tilt_deg": 8.6, "source": "ground"}}
    assert resolve_floor_gate(cam_placeholder, None, vis_ok, f_norm, cy)[1] is False
    assert resolve_floor_gate(cam_low, None, vis_ok, f_norm, cy)[1] is False
    assert resolve_floor_gate(cam_high, None, vis_ok, f_norm, cy)[1] is False
    fn_cal, en_cal = resolve_floor_gate(cam_valid, None, vis_ok, f_norm, cy)
    assert en_cal is True and np.isclose(np.linalg.norm(fn_cal), 1.0)


def test_h5_balloon_yaw_clamp_and_neighbor_blend() -> None:
    """H5: Ballooning omezí 1snímkový skok yaw na <= max_yaw_jump_deg (5°) a plynule rozlije korekci do okolí."""
    T = 11
    R_base = Rotation.from_euler("x", np.pi).as_matrix().astype(np.float32)
    R_seq = np.tile(R_base, (T, 1, 1))
    # Umělý 28° skok yaw kolem osy Y na kotevním snímku t=5 (s mírným 3° pitch, který musí zůstat zachován)
    R_wild = (Rotation.from_euler("YXZ", [28.0, 3.0, 0.0], degrees=True).as_matrix() @ R_base).astype(np.float32)

    R_clamped, d_rv = _clamp_balloon_rotation(R_seq, R_wild, t=5, max_yaw_deg=5.0)
    dR = R_clamped.astype(np.float64) @ R_base.astype(np.float64).T
    yaw_deg, pitch_deg, _ = Rotation.from_matrix(dR).as_euler("YXZ", degrees=True)
    assert abs(abs(yaw_deg) - 5.0) < 0.05
    assert abs(pitch_deg - 3.0) < 0.1
    assert float(np.linalg.norm(d_rv)) > 0.05

    # Ověření integrace v balloon_warmstart_sequence s monkeypatchnutým výsledkem snímku
    kin = Kin(device="cpu")
    q_in = np.zeros((T, kin.ndof), dtype=np.float32)
    pel_in = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float32), (T, 1))
    bone = np.ones(len(FN.BONES), dtype=np.float32)
    girth = np.ones(len(FN.BODY), dtype=np.float32)
    uv = _project_uv(_fk_cam(kin, R_seq, pel_in, q_in), 600.0, 240.0, 240.0)
    w = np.ones((T, kin.nkp), dtype=np.float32)

    import avatar_one.sdk.nn.balloon_fit as bf_mod
    from avatar_one.sdk.nn.balloon_fit import BalloonFrameResult

    orig_fn = bf_mod.balloon_fit_frame
    try:
        bf_mod.balloon_fit_frame = lambda *a, **kw: BalloonFrameResult(
            accepted=True, reason="accepted", q=q_in[5], R=R_wild, pel=pel_in[5],
            pen_before_mm=30.0, pen_after_mm=2.0, e2d_before=0.04, e2d_after=0.02,
            out_before=4.0, out_after=0.5, centroid_before=0.1, centroid_after=0.02,
            escape_used=False, elapsed_ms=1.0, guards={},
        )
        _, R_out, _, binfo = balloon_warmstart_sequence(
            q_in, R_seq, pel_in, bone, girth, np.arange(T), uv, w,
            np.full(T, 600.0, np.float32), np.full(T, 240.0, np.float32), np.full(T, 240.0, np.float32),
            kin, anchor_idx=5, cfg=BalloonConfig(max_yaw_jump_deg=5.0, yaw_blend_radius=3),
        )
    finally:
        bf_mod.balloon_fit_frame = orig_fn

    assert binfo["accepted"] >= 1
    yaws = [
        float(Rotation.from_matrix(R_out[t].astype(np.float64) @ R_base.astype(np.float64).T).as_euler("YXZ", degrees=True)[0])
        for t in range(T)
    ]
    assert abs(yaws[5]) <= 5.1
    # Sousední snímky t=4,6 dostaly plynulý nenulový blend (< t=5), vzdálené snímky t=0,10 zůstaly 0°
    assert 0.5 < yaws[4] < yaws[5] and 0.5 < yaws[6] < yaws[5]
    assert abs(yaws[0]) < 1e-4 and abs(yaws[10]) < 1e-4


def test_h6_h7_c10_depth_scale_edge_visibility_and_yaw_accel_with_yaw_explore() -> None:
    """H6+H7+C10: `compute_depth_scale`, okrajové prořezání `clean_detections`/`_lower_body_visibility` a C10 limity."""
    kin = Kin(device="cpu")
    ix = {n: i for i, n in enumerate(kin.kp_names)}

    # H6: do 4.5 m je depth_scale = 1.0, na teleobjektivu (22.5 m) klesne na (4.5/22.5)^2 = 0.04
    assert compute_depth_scale(np.array([[0.0, 0.0, 3.0]], dtype=np.float32)) == 1.0
    ds_tele = compute_depth_scale(np.array([[0.0, 0.0, 22.5]], dtype=np.float32))
    assert math.isclose(ds_tele, 0.04, rel_tol=1e-4)

    # H7: body dolních končetin nalepené na spodní hraně obrazu (y = 358..359 při H=360) nesmí projít jako viditelné
    T = 8
    kd = np.full((T, kin.nkp, 2), [320.0, 150.0], dtype=np.float32)
    sc = np.zeros((T, kin.nkp), dtype=np.float32)
    for nm in ("nose", "neck", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r"):
        sc[:, ix[nm]] = 0.9
    # Falešně zkolabované koleno+kotník na samé spodní hraně y=358.5 (H=360)
    kd[:, ix["knee_l"]] = [310.0, 358.5]
    kd[:, ix["ankle_l"]] = [310.0, 359.0]
    sc[:, ix["knee_l"]] = 0.55
    sc[:, ix["ankle_l"]] = 0.55
    uv_c, w_c = clean_detections(kd, sc, ix, img_w=640.0, img_h=360.0)
    assert float(w_c[:, ix["knee_l"]].max()) == 0.0
    assert float(w_c[:, ix["ankle_l"]].max()) == 0.0
    vis = _lower_body_visibility(sc, ix, uv_obs=kd, img_w=640.0, img_h=360.0)
    assert float(vis.max()) == 0.0

    # C10: mocap konstanty 320 °/s a 1800 °/s²; náhlý 1snímkový zvrat yaw má obří penalizaci úhlového zrychlení
    assert YAW_LIM_DEG_S == 320.0 and YAW_ACC_LIM_DEG_S2 == 1800.0
    fn_t = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32)
    R_base = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    # Hladká rotace 120 °/s (4°/sn. @ 30fps) -> nulový překrok 320 °/s i 1800 °/s²
    ang_smooth = np.linspace(0.0, math.radians(32.0), 9, dtype=np.float32)
    R_sm = np.stack([(Rotation.from_rotvec([0.0, -float(a), 0.0]).as_matrix() @ R_base).astype(np.float32) for a in ang_smooth])
    # Cik-cak kmitání +9° / -9° / +9° (rychlost 270 °/s < 320 °/s, ale zrychlení 16200 °/s² >> 1800 °/s²!)
    ang_zig = np.array([0, 9, 0, 9, 0, 9, 0, 9, 0], dtype=np.float32) * (math.pi / 180.0)
    R_zig = np.stack([(Rotation.from_rotvec([0.0, -float(a), 0.0]).as_matrix() @ R_base).astype(np.float32) for a in ang_zig])
    pel9 = np.tile(np.array([0.0, 0.0, 3.0], np.float32), (9, 1))
    q9 = np.zeros((9, kin.ndof), dtype=np.float32)
    kp_sm = torch.as_tensor(_fk_cam(kin, R_sm, pel9, q9))
    kp_zig = torch.as_tensor(_fk_cam(kin, R_zig, pel9, q9))
    lim_r, lim_a = math.radians(YAW_LIM_DEG_S), math.radians(YAW_ACC_LIM_DEG_S2)
    l_sm = float(yaw_rate_and_accel_loss(
        torch.as_tensor(R_sm), kp_sm, ix["hip_r"], ix["hip_l"], ix["shoulder_r"], ix["shoulder_l"], fn_t, 30.0, lim_r, lim_a,
    ))
    l_zig = float(yaw_rate_and_accel_loss(
        torch.as_tensor(R_zig), kp_zig, ix["hip_r"], ix["hip_l"], ix["shoulder_r"], ix["shoulder_l"], fn_t, 30.0, lim_r, lim_a,
    ))
    assert l_sm < 0.05
    assert l_zig > 1.5

    # C10 + yaw_explore: refine_segment se zapnutým YawExploreConfig opraví 25° yaw offset lépe než bez něj
    st_on: dict = {}
    st_off: dict = {}
    T_sw = 32
    R_gt25 = np.tile(Rotation.from_rotvec([0.0, math.radians(25.0), 0.0]).as_matrix().astype(np.float32), (T_sw, 1, 1))
    R_init_bad = np.broadcast_to(np.eye(3, dtype=np.float32), (T_sw, 3, 3)).copy()
    pel_sw = np.tile(np.array([0.0, 0.10, 3.20], np.float32), (T_sw, 1))
    q_sw = np.zeros((T_sw, kin.ndof), dtype=np.float32)
    dix_sw = {d.name: i for i, d in enumerate(kin.t.dofs)}
    t_sw = np.linspace(0.0, 3.5 * math.pi, T_sw, dtype=np.float32)
    q_sw[:, dix_sw["hip_flexion_l"]] = 0.45 * np.sin(t_sw)
    q_sw[:, dix_sw["hip_flexion_r"]] = -0.45 * np.sin(t_sw)
    q_sw[:, dix_sw["shoulder_flexion_l"]] = -0.35 * np.sin(t_sw)
    q_sw[:, dix_sw["shoulder_flexion_r"]] = 0.35 * np.sin(t_sw)
    uv_sw = _project_uv(_fk_cam(kin, R_gt25, pel_sw, q_sw), 900.0, 540.0, 540.0)
    w_sw = np.ones((T_sw, kin.nkp), np.float32)
    f_sw = np.full(T_sw, 900.0, np.float32)
    c_sw = np.full(T_sw, 540.0, np.float32)
    b_sw = np.ones(len(FN.BONES), np.float32)
    refine_segment(q_sw, R_init_bad, pel_sw, b_sw, uv_sw, w_sw, f_sw, c_sw, c_sw, kin, fps=30.0, steps=20, stats=st_on, yaw_cfg=YawExploreConfig(sweep=True, anchor_split=True))
    refine_segment(q_sw, R_init_bad, pel_sw, b_sw, uv_sw, w_sw, f_sw, c_sw, c_sw, kin, fps=30.0, steps=20, stats=st_off, yaw_cfg=YawExploreConfig(sweep=False, anchor_split=False, twist_loco=False))
    assert st_on["final_err_2d"] < st_on["init_err_2d"] * 0.7
    assert st_on["final_err_2d"] < st_off["final_err_2d"]
    assert st_on["floor_enabled"] is True and st_on["depth_scale"] == 1.0
