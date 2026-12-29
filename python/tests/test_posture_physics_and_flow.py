"""Regresní testy 3D splinů, siluetové dynamiky, DIS/pixel flow, fyzikální rovnováhy a RL chůze."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.core import Camera, MotionClip, load_template
from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
from avatar_one.sdk.fit.physics_refine import (
    fit_adaptive_3d_joint_splines,
    refine_clip_physics,
    smooth_clip_3d_joint_splines,
)
from avatar_one.sdk.nn.muscle_rl import train_muscle_walk_rl
from avatar_one.sdk.physics.contour_slices import (
    compute_outer_distance_field,
    compute_signed_distance_field,
    segment_contour_escape_loss_torch,
    skeleton_inside_margin_loss_torch,
)
from avatar_one.sdk.physics.losses import (
    SinCosKinCouplingNet,
    com_lateral_centering_loss_torch,
    compute_3d_posture_diagnostics,
    compute_grid_pixel_flow_stillness,
    compute_joint_silhouette_dynamics,
    dis_flow_joint_consistency_loss_torch,
    footprint_map_loss_torch,
    gravity_floor_projection_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    root_rotation_and_pelvis_smoothness_loss_torch,
    standing_knee_ankle_loss_torch,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def _dof_ix(kin: Kin) -> dict[str, int]:
    return {d.name: i for i, d in enumerate(kin.t.dofs)}


def test_3d_joint_spline_smoothing_eliminates_jitter_and_preserves_bones():
    """Sampling 3D joint positions -> cubic C2 B-spline smoothing -> IK retargeting cuts 3D jitter >3x while keeping rigid bones."""
    kin = Kin(device="cpu")
    rng = np.random.default_rng(42)
    T = 30
    q = np.zeros((T, len(kin.t.dofs)), dtype=np.float64)
    t_lin = np.linspace(0.0, 2.0 * np.pi, T)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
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
    T, H, W = 20, 128, 128
    masks = []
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
    assert float(sil_ch[:, 0].mean()) < 0.02
    assert float(sil_ch[:, 1].mean()) > 0.20
    assert float(sm_str[:, 0].mean()) > 0.90
    assert float(sm_str[:, 1].mean()) < 0.35
    assert float(lam_tk[:, 0].mean()) > 10.0 * float(lam_tk[:, 1].mean())
    assert float(a_max_tk[:, 0].mean()) < 1.2
    assert float(a_max_tk[:, 1].mean()) > 4.0

    rng = np.random.default_rng(7)
    base_sig = 0.05 * np.sin(np.linspace(0.0, 4.0 * np.pi, T))[:, None]
    noise = rng.normal(0.0, 0.02, (T, 3))
    spike = np.zeros((T, 3), dtype=np.float32)
    spike[T // 2, 0] = 0.09
    P_raw = np.stack([base_sig + noise + spike, base_sig + noise + spike], axis=1).astype(np.float32)
    P_sm = fit_adaptive_3d_joint_splines(P_raw, lam_tk, a_max_tk=a_max_tk, fps=30.0, irls_iters=3)

    dev_static = float(np.linalg.norm(P_sm[:, 0, :] - P_raw[:, 0, :], axis=-1).mean())
    dev_dynamic = float(np.linalg.norm(P_sm[:, 1, :] - P_raw[:, 1, :], axis=-1).mean())
    acc_static = float(np.linalg.norm(P_sm[2:, 0, :] - 2.0 * P_sm[1:-1, 0, :] + P_sm[:-2, 0, :], axis=-1).max() * 900.0)
    acc_dynamic = float(np.linalg.norm(P_sm[2:, 1, :] - 2.0 * P_sm[1:-1, 1, :] + P_sm[:-2, 1, :], axis=-1).max() * 900.0)
    assert acc_static < 0.25 * acc_dynamic, f"Expected static contrast band to crush rapid acceleration: {acc_static:.2f} vs {acc_dynamic:.2f} m/s^2"
    assert dev_static > 1.5 * dev_dynamic, f"Expected dynamic band to stay closer to fast signal: {dev_dynamic:.4f} vs {dev_static:.4f}"


def test_standing_knee_ankle_loss_penalizes_jittering_ankles_on_still_knees():
    """Když se vzdálenost head_top <-> knee nemění (stání) a kolena stojí, pohyb kotníků generuje vysoký loss."""
    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 16
    kp_still = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    kp_still[:, kix["head_top"], :] = torch.tensor([0.0, 1.70, 0.0])
    kp_still[:, kix["knee_l"], :] = torch.tensor([-0.10, 0.50, 0.0])
    kp_still[:, kix["knee_r"], :] = torch.tensor([0.10, 0.50, 0.0])
    kp_still[:, kix["ankle_l"], :] = torch.tensor([-0.10, 0.08, 0.0])
    kp_still[:, kix["ankle_r"], :] = torch.tensor([0.10, 0.08, 0.0])

    l_still = float(standing_knee_ankle_loss_torch(kp_still, kin.kp_names, fps=30.0))
    assert l_still < 1e-5

    kp_ankle_jitter = kp_still.clone()
    t_arr = torch.arange(T, dtype=torch.float32)
    kp_ankle_jitter[:, kix["ankle_l"], 1] += 0.04 * torch.sin(t_arr * 2.5)
    kp_ankle_jitter[:, kix["ankle_r"], 2] += 0.04 * torch.cos(t_arr * 2.5)
    l_jitter = float(standing_knee_ankle_loss_torch(kp_ankle_jitter, kin.kp_names, fps=30.0))
    assert l_jitter > 0.5, f"Expected strong penalty for moving ankles on still knees, got {l_jitter:.4f}"

    kp_squat = kp_ankle_jitter.clone()
    kp_squat[:, kix["head_top"], 1] -= 0.35 * torch.sin(torch.linspace(0.0, math.pi, T))
    l_squat = float(standing_knee_ankle_loss_torch(kp_squat, kin.kp_names, fps=30.0))
    assert l_squat < 0.35 * l_jitter, f"Expected lower standing loss during squat height change: {l_squat:.4f} vs {l_jitter:.4f}"


def test_segment_contour_escape_exponential_and_tight_contrast_silhouette():
    """Únik projekce avatara ven za konturu roste exponenciálně se vzdáleností a rozlišuje segmenty; kontrastní silueta nemá halo."""
    H, W = 200, 200
    y_grad = np.linspace(230.0, 190.0, H, dtype=np.float32)[:, None, None]
    bgr = np.broadcast_to(y_grad, (H, W, 3)).copy()
    bgr[50:170, 70:130] -= 9.0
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

    d_out = torch.tensor(compute_outer_distance_field(gt_true)[None], dtype=torch.float32)
    part_ids = torch.tensor([0, 3], dtype=torch.long)

    uv_in = torch.tensor([[[100.0, 100.0], [100.0, 120.0]]], dtype=torch.float32)
    l_in, _ = segment_contour_escape_loss_torch(uv_in, d_out, part_ids, img_w=W, img_h=H)
    assert float(l_in) < 1e-6

    uv_near = torch.tensor([[[123.0, 100.0], [123.0, 120.0]]], dtype=torch.float32)
    uv_far = torch.tensor([[[130.0, 100.0], [130.0, 120.0]]], dtype=torch.float32)
    l_near, _ = segment_contour_escape_loss_torch(uv_near, d_out, part_ids, img_w=W, img_h=H)
    l_far, d_far = segment_contour_escape_loss_torch(uv_far, d_out, part_ids, img_w=W, img_h=H)
    assert float(l_far) > 4.0 * float(l_near), f"Expected exponential growth with escape distance: {float(l_near):.3f} -> {float(l_far):.3f}"
    assert d_far["hlava"] > 2.5 * d_far["predlokti"], f"Expected stricter penalty for head escape: {d_far}"


def test_head_feet_pelvis_shoulder_sin_cos_coupling_and_nn_mapping():
    """Ověří sin/cos zákon výšky hlavy vůči oběma chodidlům + vazbu pánev <-> ramena i schopnost NN mapování."""
    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 24
    H = 1.70
    L_leg = 0.53 * H
    ph = torch.linspace(0.0, 2.0 * math.pi, T)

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

    kp_bad = kp_good.clone()
    kp_bad[:, kix["head_top"], 1] = 0.80 + L_leg * (2.0 - cos_th) + 0.08 * torch.sin(2.0 * ph)
    kp_bad[:, kix["shoulder_r"], 1] -= 0.14
    l_bad = float(head_feet_pelvis_shoulder_coupling_loss_torch(kp_bad, kin.kp_names, height=H))
    assert l_bad > 0.03, f"Expected significant coupling loss on violated head-feet & shoulder-pelvis geometry: {l_bad:.5f}"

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
    kin = Kin(TPL)
    dix = _dof_ix(kin)
    T = 18
    H_img, W_img = 240, 320
    base_frame = np.full((H_img, W_img), 200, dtype=np.uint8)
    base_frame[40:210, 130:190] = 60
    static_grays = [base_frame.copy() for _ in range(T)]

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

    uv_dummy = np.full((T, len(kin.kp_names), 2), [W_img * 0.5, H_img * 0.5], dtype=np.float32)
    _, ws = compute_grid_pixel_flow_stillness(static_grays, uv_dummy, src_size=(W_img, H_img))
    assert float(ws.mean()) > 0.98, f"Expected stillness gate ~1.0 on static video, got {float(ws.mean()):.3f}"

    ref, _ = refine_clip_physics(
        clip, steps=55, w_foot=1.0, grays=static_grays, cams=cam, smooth_3d_spline=True, template=TPL,
    )
    sway_before = float(np.degrees(np.ptp(q_sway[:, dix["lumbar_bend"]] + q_sway[:, dix["thoracic_bend"]])))
    sway_after = float(np.degrees(np.ptp(ref.q[:, dix["lumbar_bend"]] + ref.q[:, dix["thoracic_bend"]])))
    assert sway_after < 0.30 * sway_before, f"Expected static pixel-flow freeze to crush standing sway: {sway_before:.1f}° -> {sway_after:.1f}°"


def test_remaining_m2_rules_kostra_otocka_tok_klouby_and_3d_diagnostics():
    """Ověří pravidla 3 (kostra SDT), 11 (otocka 160°/s + pel_a), 12 (tok_klouby) a 7 diagnostických metrik."""
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[30:130, 50:110] = 255
    sdf = torch.tensor(compute_signed_distance_field(mask)[None], dtype=torch.float32)
    uv_deep = torch.tensor([[[80.0, 80.0]]], dtype=torch.float32)
    uv_edge = torch.tensor([[[109.0, 80.0]]], dtype=torch.float32)
    assert float(skeleton_inside_margin_loss_torch(uv_deep, sdf, 160, 160, margin_norm=0.02)) < 1e-6
    assert float(skeleton_inside_margin_loss_torch(uv_edge, sdf, 160, 160, margin_norm=0.02)) > 0.0

    T = 10
    R_calm = torch.eye(3).unsqueeze(0).repeat(T, 1, 1)
    pel_calm = torch.zeros((T, 3), dtype=torch.float32)
    assert float(root_rotation_and_pelvis_smoothness_loss_torch(R_calm, pel_calm, fps=30.0)) < 1e-6

    angs = np.linspace(0.0, math.radians(100.0), T)
    R_fast = torch.tensor(Rotation.from_euler("y", angs[:, None]).as_matrix(), dtype=torch.float32)
    pel_jump = torch.zeros((T, 3), dtype=torch.float32)
    pel_jump[5, 0] = 0.06
    assert float(root_rotation_and_pelvis_smoothness_loss_torch(R_fast, pel_jump, fps=30.0)) > 0.5

    uv_seq = torch.stack([torch.full((4, 2), 100.0 + 3.0 * t) for t in range(T)], dim=0)
    flow_match = torch.full((T - 1, 4, 2), 3.0)
    flow_bad = torch.zeros((T - 1, 4, 2))
    assert float(dis_flow_joint_consistency_loss_torch(uv_seq, flow_match, img_h=480.0)) < 1e-4
    assert float(dis_flow_joint_consistency_loss_torch(uv_seq, flow_bad, img_h=480.0)) > 0.05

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
    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    kp_clean = torch.zeros((T, len(kin.kp_names), 3), dtype=torch.float32)
    z_fwd = torch.linspace(0.0, 0.40, T)
    for n in ("hip_l", "hip_r", "shoulder_l", "shoulder_r"):
        kp_clean[:, kix[n], 2] = z_fwd
    kp_clean[:, kix["ankle_l"], 0] = -0.10
    kp_clean[:, kix["ankle_r"], 0] = 0.10
    cf = torch.ones((T, 2), dtype=torch.float32)

    l_clean = float(footprint_map_loss_torch(kp_clean, kin.kp_names, contact_feet=cf))
    kp_side = kp_clean.clone()
    kp_side[:, kix["ankle_l"], 0] += torch.linspace(0.0, 0.25, T)
    l_side = float(footprint_map_loss_torch(kp_side, kin.kp_names, contact_feet=cf))
    assert l_side > l_clean + 0.15, f"Expected strong penalty for lateral foot slip during forward walk: {l_clean:.4f} vs {l_side:.4f}"

    kp_par = kp_clean.clone()
    kp_par[:, kix["heel_l"], :] = torch.tensor([-0.10, 0.0, 0.0])
    kp_par[:, kix["toe_l"], :] = torch.tensor([-0.10, 0.0, 0.20])
    kp_par[:, kix["heel_r"], :] = torch.tensor([0.10, 0.0, 0.0])
    kp_par[:, kix["toe_r"], :] = torch.tensor([0.10, 0.0, 0.20])
    l_par = float(footprint_map_loss_torch(kp_par, kin.kp_names, contact_feet=cf))

    kp_turn = kp_par.clone()
    kp_turn[:, kix["toe_l"], :] = torch.tensor([-0.30, 0.0, 0.0])
    l_turn = float(footprint_map_loss_torch(kp_turn, kin.kp_names, contact_feet=cf))
    assert l_turn > l_par + 0.5, f"Expected strong penalty for sideways toe angle during forward walk: {l_par:.4f} vs {l_turn:.4f}"


def test_gravity_floor_projection_area_loss_inverse_to_optical_flow():
    """Čím menší optický flow a čím větší změna plochy půdorysné projekce na zem, tím větší gravitační loss."""
    T, K = 12, 8
    base_xz = torch.tensor([[-0.15, -0.10], [0.15, -0.10], [-0.15, 0.10], [0.15, 0.10],
                            [-0.10, 0.0], [0.10, 0.0], [0.0, -0.05], [0.0, 0.05]], dtype=torch.float32)
    kp_calm = torch.zeros((T, K, 3), dtype=torch.float32)
    kp_calm[:, :, 0] = base_xz[:, 0]
    kp_calm[:, :, 2] = base_xz[:, 1]

    kp_expand = kp_calm.clone()
    scale_t = 1.0 + 0.6 * torch.sin(torch.linspace(0.0, 4.0 * math.pi, T))[:, None]
    kp_expand[:, :, 0] *= scale_t
    kp_expand[:, :, 2] *= scale_t

    ws_low_flow = torch.ones((T, K), dtype=torch.float32)
    ws_high_flow = torch.full((T, K), 0.05, dtype=torch.float32)

    l_calm = float(gravity_floor_projection_loss_torch(kp_calm, w_still=ws_low_flow, fps=30.0))
    l_low_flow_big_area = float(gravity_floor_projection_loss_torch(kp_expand, w_still=ws_low_flow, fps=30.0))
    l_high_flow_big_area = float(gravity_floor_projection_loss_torch(kp_expand, w_still=ws_high_flow, fps=30.0))

    assert l_calm < 1e-5
    assert l_low_flow_big_area > 10.0 * l_high_flow_big_area, (
        f"Expected much larger gravity projection loss at low flow: {l_low_flow_big_area:.3f} vs {l_high_flow_big_area:.3f}"
    )


def test_com_lateral_centering_loss_penalizes_sideways_instability():
    """Při pohybu těžiště vpřed musí být hlava, trup, pánev, ruce i zápěstí vycentrovány na střed těžiště."""
    kin = Kin(TPL)
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    z_fwd = torch.linspace(0.0, 0.45, T)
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

    kp_asym = kp_sym.clone()
    kp_asym[:, kix["head_top"], 0] += 0.18
    kp_asym[:, kix["shoulder_l"], 0] += 0.14
    kp_asym[:, kix["shoulder_r"], 0] += 0.14
    kp_asym[:, kix["wrist_r"], 0] += 0.30
    l_asym = float(com_lateral_centering_loss_torch(kp_asym, kin.kp_names))
    assert l_asym > 0.10, f"Expected strong penalty for lateral instability off CoM center: {l_asym:.4f}"


def test_muscle_rl_walk_learns_to_walk_without_falling():
    """Fyzikální simulátor chůze s 20 pseudo-svaly + RL se naučí jít dál vpřed bez pádu."""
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
