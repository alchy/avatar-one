"""3D joint spline smoothing and physical clip refinement (`refine_clip_physics`)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from avatar_one.sdk.fit.physics_flow import (
    com_lateral_centering_loss_torch,
    compute_dis_flow_at_joints,
    compute_grid_pixel_flow_stillness,
    compute_joint_silhouette_dynamics,
    dis_flow_joint_consistency_loss_torch,
    gravity_floor_projection_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    still_flow_freeze_and_overlay_loss_torch,
)
from avatar_one.sdk.fit.physics_geometry import (
    arm_torso_lateral_repulsion_torch,
    capsule_self_collision_np,
    capsule_self_collision_torch,
    extract_footprints_and_loss_np,
    footprint_map_loss_torch,
)


def standing_knee_ankle_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    fps: float = 30.0,
) -> "torch.Tensor":
    """Loss proti cukání/poskakování kotníků při klidných kolenou a stání:

      1. Měří vzdálenost mezi bodem na hlavě (`head_top`) a koleny (`knee_l`, `knee_r`).
      2. Pokud se tato výška avatara v čase nemění (`|Δh_hk| ≈ 0`), indikuje to stání (`w_stand -> 1`).
      3. V tomto režimu (a obzvlášť pokud jsou kolena v klidu) přímo penalizuje rozdíl mezi pohybem
         kotníků/chodidel a pohybem kolen — kotníky se nemohou samovolně hýbat, když kolena stojí!
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "knee_l", "knee_r", "ankle_l", "ankle_r")
    if not all(n in kix for n in req) or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())

    head = kp3d[..., kix["head_top"], :]
    kl = kp3d[..., kix["knee_l"], :]
    kr = kp3d[..., kix["knee_r"], :]
    al = kp3d[..., kix["ankle_l"], :]
    ar = kp3d[..., kix["ankle_r"], :]

    # 1) Indikátor stání: stálá vzdálenost mezi hlavou a koleny
    d_hl = torch.sqrt((head - kl).pow(2).sum(dim=-1) + 1e-10)
    d_hr = torch.sqrt((head - kr).pow(2).sum(dim=-1) + 1e-10)
    h_hk = 0.5 * (d_hl + d_hr)  # (..., T)
    dh_dt = (h_hk[..., 1:] - h_hk[..., :-1]).abs() * float(fps)  # [m/s]
    w_stand = torch.exp(-(dh_dt / 0.08).pow(2))  # ~1 když se výška hlava-koleno nemění

    # 2) Pro každou nohu: když jsou kolena v klidu a kotníky se hýbou, nebo při stání rozdíl pohybu kolen a nohou
    tot = kp3d.new_zeros(())
    for knee_p, ankle_p in ((kl, al), (kr, ar)):
        dk = (knee_p[..., 1:, :] - knee_p[..., :-1, :]) * float(fps)   # [m/s]
        da = (ankle_p[..., 1:, :] - ankle_p[..., :-1, :]) * float(fps) # [m/s]
        vk = torch.sqrt(dk.pow(2).sum(dim=-1) + 1e-10)
        va = torch.sqrt(da.pow(2).sum(dim=-1) + 1e-10)
        # Brána klidného kolene (~1 když se koleno téměř nehýbe)
        w_knee_still = torch.exp(-(vk / 0.18).pow(2))
        # Přebytečný pohyb kotníku oproti kolenu + vektorový rozdíl pohybu nohy vs kolene při stání
        ex_ankle = torch.relu(va - 1.15 * vk)
        v_diff_sq = (da - dk).pow(2).sum(dim=-1)
        tot = tot + (
            w_stand * ((1.0 + 2.5 * w_knee_still) * ex_ankle.pow(2) + 0.30 * w_knee_still * v_diff_sq)
        ).mean()
    return 0.5 * tot


def root_rotation_and_pelvis_smoothness_loss_torch(
    R_root: "torch.Tensor",
    pel: "torch.Tensor",
    *,
    fps: float = 30.0,
    max_ang_vel_deg_s: float = 160.0,
    max_pel_acc_mps2: float = 2.0,
) -> "torch.Tensor":
    """Pravidlo 11 (`otocka`): tvrdý strop úhlové rychlosti pánve/kořene (`160 °/s`, p95 lidského mocapu),
    postih úhlového zrychlení `R_rel` a zrychlení pánve `pel_a > 2 m/s²`."""
    if torch is None or pel.shape[0] < 3:
        return pel.new_zeros(())
    fps_f = max(float(fps), 1.0)
    # Relativní rotace R_rel(t) = R(t)^T @ R(t+1) -> úhel otočení z trace
    R_rel = torch.matmul(R_root[:-1].transpose(-1, -2), R_root[1:])
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_a)  # (T-1,) [rad]
    ang_vel_deg_s = ang * (180.0 / float(np.pi) * fps_f)
    l_vel_cap = torch.relu(ang_vel_deg_s - float(max_ang_vel_deg_s)).pow(2).mean() * 1e-4

    # Úhlové zrychlení (změna rychlosti otočky mezi sousedními snímky)
    d_ang_acc = (ang[1:] - ang[:-1]) * fps_f
    l_ang_acc = d_ang_acc.pow(2).mean()

    # Zrychlení pánve pel_a > max_pel_acc_mps2 [m/s²]
    pel_acc = torch.sqrt((pel[2:] - 2.0 * pel[1:-1] + pel[:-2]).pow(2).sum(dim=-1) + 1e-10) * (fps_f ** 2)
    l_pel_acc = torch.relu(pel_acc - float(max_pel_acc_mps2)).pow(2).mean() * 0.05
    return l_vel_cap + 0.35 * l_ang_acc + l_pel_acc


def fit_adaptive_3d_joint_splines(
    P_raw: np.ndarray,
    lam_tk: np.ndarray,
    *,
    a_max_tk: np.ndarray | None = None,
    fps: float = 30.0,
    irls_iters: int = 3,
) -> np.ndarray:
    """Pro každý kloub `k` zvlášť proloží 3D trajektorii váženým kubickým vyhlazovacím splinem
    (Whittaker–Henderson) s iterativním utažením (IRLS) tam, kde zrychlení na křivce překračuje
    fyzikální mez `a_max_tk[t, k]` danou změnou kontury a kontrastu videa v pásu křivky:
        min_P  sum_t ||P_t - P_raw_t||^2 + sum_{t=1}^{T-2} lam_eff[t, k] * ||P_{t+1} - 2 P_t + P_{t-1}||^2

    `P_raw`: `(T, K, 3)`, `lam_tk`: `(T, K)` -> vrací `P_smooth (T, K, 3)` float32.
    """
    P = np.asarray(P_raw, dtype=np.float64)
    lam_base = np.asarray(lam_tk, dtype=np.float64)
    T, K, _ = P.shape
    if T < 3:
        return P.astype(np.float32)

    D2 = np.zeros((T - 2, T), dtype=np.float64)
    idx = np.arange(T - 2)
    D2[idx, idx] = 1.0
    D2[idx, idx + 1] = -2.0
    D2[idx, idx + 2] = 1.0
    I_T = np.eye(T, dtype=np.float64)
    fps2 = float(fps) * float(fps)
    n_it = max(1, int(irls_iters)) if a_max_tk is not None else 1

    P_out = np.empty_like(P)
    for k in range(K):
        w_k = np.maximum(lam_base[1:-1, k], 0.0).copy()
        a_lim_k = np.maximum(np.asarray(a_max_tk[1:-1, k], dtype=np.float64), 0.25) if a_max_tk is not None else None
        for _ in range(n_it):
            A_k = I_T + (D2.T * w_k[None, :]) @ D2
            P_k = np.linalg.solve(A_k, P[:, k, :])
            if a_lim_k is None:
                break
            # Zrychlení na křivce [m/s²]: nemůže existovat rapidní zrychlení bez změny kontrastu/kontury v pásu!
            acc_k = np.linalg.norm(P_k[2:] - 2.0 * P_k[1:-1] + P_k[:-2], axis=-1) * fps2
            excess = np.maximum(acc_k - a_lim_k, 0.0)
            if float(excess.max()) < 1e-3:
                break
            w_k = np.minimum(w_k * (1.0 + 3.5 * (excess / a_lim_k) ** 2), 250.0)
        P_out[:, k, :] = P_k
    return P_out.astype(np.float32)


def smooth_clip_3d_joint_splines(
    clip,
    stride: int = 4,
    lam_spline: float = 0.08,
    ik_steps: int = 35,
    lr: float = 0.03,
    record_samples: bool = True,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    grays: Sequence[np.ndarray] | None = None,
    cams: Sequence | None = None,
    lam_min: float = 0.04,
    lam_max: float = 22.0,
    sil_ref_change: float = 0.12,
):
    """3D Joint-Space Spline Smoothing řízené konturovým videem + IK aplikace zpět na animaci:

      1. Nasampluje 3D pozice všech kloubů avatara v čase přes FK: `P_raw (T, K, 3)`.
      2. Pokud jsou k dispozici konturové masky (`silhouette_masks` + `cams`), spočítá pro každý
         kloub `k` a snímek `t` lokální odečtenou plochu siluety mezi sousedními snímky a z ní
         **reverzní** sílu vyhlazení `smooth_strength[t, k]` a `lam_tk[t, k]` (každý bod se chová
         jinak!). Bez masek odvodí per-joint lokální dynamiku z 3D rychlosti kloubu (reverzně).
      3. Pro každý kloub zvlášť proloží vážený kubický vyhlazovací spline (`fit_adaptive_3d_joint_splines`).
      4. Aplikuje vyhlazené 3D křivky zpět na animaci `(q, root_pos, root_rot)` diferencovatelným IK,
         kde vše mimo křivku (s koridorem a vahou škálovanou per-joint, per-frame dle `smooth_strength`)
         tvoří přímý kvadratický + exponenciální loss.
    Vrací `(smoothed_clip, stats)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn.kin import Kin, rotvec_to_R
    from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl

    T = int(clip.T)
    if T < 5:
        return clip, {"jitter_before_mm": 0.0, "jitter_after_mm": 0.0, "ik_err_mm": 0.0}

    kin = Kin()
    kp_names = list(kin.kp_names)
    K = len(kp_names)
    kix = {n: i for i, n in enumerate(kp_names)}
    q0 = torch.tensor(clip.q, dtype=torch.float32)
    rp0 = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr0_mat = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H = torch.full((T,), float(clip.height), dtype=torch.float32)
    lo = kin.rom_lo.to(torch.float32)
    hi = kin.rom_hi.to(torch.float32)

    # 1) Nasamplování 3D pozic všech kloubů v čase
    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(rr0_mat, rp0, q0, H)
        P_raw = kin.keypoints(Rw0, Pw0, sf0, H)  # (T, K, 3)

    def _jitter_mm(P: torch.Tensor) -> float:
        if P.shape[0] < 3:
            return 0.0
        acc = P[2:] - 2.0 * P[1:-1] + P[:-2]
        return round(float(acc.norm(dim=-1).mean().item() * 1000.0), 2)

    jitter_before = _jitter_mm(P_raw)
    P_raw_np = P_raw.cpu().numpy()

    # 2) Per-joint, per-frame síla vyhlazení (reverzně k odečtené ploše siluety z videa)
    sil_driven = False
    if silhouette_masks is not None and len(silhouette_masks) >= T and cams is not None:
        cam_list = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        gR = np.asarray(clip.ground_R, dtype=np.float64)
        gsh = np.asarray(clip.ground_shift, dtype=np.float64)
        gd_vec = np.array([0.0, float(clip.ground_d), 0.0], dtype=np.float64)
        uv_j = np.zeros((T, K, 2), dtype=np.float32)
        for t in range(T):
            pw = (P_raw_np[t].astype(np.float64) + gsh - gd_vec) @ gR
            uv_t, _ = cam_list[t].project(pw)
            uv_j[t] = uv_t.astype(np.float32)
        src_sz = (int(getattr(cam_list[0], "width", 0)), int(getattr(cam_list[0], "height", 0)))
        sil_change, smooth_strength, lam_tk, a_max_tk = compute_joint_silhouette_dynamics(
            silhouette_masks[:T],
            uv_j,
            grays=grays[:T] if (grays is not None and len(grays) >= T) else None,
            src_size=src_sz if (src_sz[0] > 0 and src_sz[1] > 0) else None,
            ref_change=sil_ref_change,
            lam_min=lam_min,
            lam_max=lam_max,
        )
        # Doplnit grid DIS pixel-flow stillness: kde v čtvercích videa není pixel flow ani kontrast -> tvrdé zamknutí křivky!
        w_still_fl_arr = np.zeros((T, K), dtype=np.float32)
        if grays is not None and len(grays) >= T:
            _, w_still_fl_arr = compute_grid_pixel_flow_stillness(
                grays[:T],
                uv_j,
                silhouette_masks=silhouette_masks[:T],
                src_size=src_sz if (src_sz[0] > 0 and src_sz[1] > 0) else None,
            )
            smooth_strength = np.maximum(smooth_strength, w_still_fl_arr)
            lam_tk = np.maximum(lam_tk, 0.5 + 65.0 * (w_still_fl_arr ** 2)).astype(np.float32)
            a_max_tk = np.minimum(a_max_tk, 0.15 + 14.0 * (1.0 - w_still_fl_arr)).astype(np.float32)
        sil_driven = True
    else:
        w_still_fl_arr = np.zeros((T, K), dtype=np.float32)
        # Fallback bez masek: per-joint reverzní dynamika podle lokální 3D rychlosti každého kloubu
        vel = np.zeros((T, K), dtype=np.float32)
        if T >= 2:
            dv = np.linalg.norm(np.diff(P_raw_np, axis=0), axis=-1) * float(clip.fps)
            vel[0] = dv[0]
            vel[-1] = dv[-1]
            if T >= 3:
                vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        sil_change = np.clip(vel / 1.5, 0.0, 1.0).astype(np.float32)
        smooth_strength = (1.0 / (1.0 + (vel / 0.45) ** 2)).astype(np.float32)
        scale_lam = max(float(lam_spline) / 0.08, 0.25)
        lmin = max(float(lam_min) * scale_lam, 1e-3)
        lmax = max(float(lam_max) * scale_lam, lmin)
        lam_tk = (lmin * np.power(lmax / lmin, smooth_strength)).astype(np.float32)
        a_max_tk = (0.65 + 18.0 * sil_change).astype(np.float32)

    # 3) Utažení dolních končetin proti poskakování při chůzi + proložení váženým kubickým splinem + IRLS
    leg_kp_idx = [
        i for i, n in enumerate(kp_names)
        if n.startswith(("knee_", "ankle_", "heel_", "toe_"))
    ]
    if leg_kp_idx:
        lam_tk[:, leg_kp_idx] = np.minimum(lam_tk[:, leg_kp_idx] * 2.5, 45.0)
        a_max_tk[:, leg_kp_idx] = np.maximum(a_max_tk[:, leg_kp_idx] * 0.65, 0.50)
        smooth_strength[:, leg_kp_idx] = np.clip(smooth_strength[:, leg_kp_idx] * 1.15 + 0.10, 0.0, 1.0)
    P_sm_np = fit_adaptive_3d_joint_splines(P_raw_np, lam_tk, a_max_tk=a_max_tk, fps=float(clip.fps), irls_iters=3)

    # Zachovat ukotvení opěrných chodidel v kontaktu (pata/špička nesmí podklouznout kvůli vyhlazení)
    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        cf = np.asarray(clip.contact_feet, dtype=bool)
        for side_i, f_pair in enumerate((("heel_l", "toe_l"), ("heel_r", "toe_r"))):
            m = cf[:, side_i]
            i = 0
            while i < T:
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j < T and m[j]:
                    j += 1
                if (j - i) >= 2:
                    for fn in f_pair:
                        if fn in kix:
                            ki = kix[fn]
                            med_xyz = np.median(P_raw_np[i:j, ki, :], axis=0)
                            P_sm_np[i:j, ki, :] = med_xyz
                            smooth_strength[i:j, ki] = 1.0
                i = j
    P_smooth = torch.tensor(P_sm_np, dtype=torch.float32)
    s_t = torch.tensor(smooth_strength, dtype=torch.float32)  # (T, K) ∈ [0, 1]
    a_max_t = torch.tensor(a_max_tk, dtype=torch.float32)     # (T, K) [m/s²]
    ws_fl_t = torch.tensor(w_still_fl_arr, dtype=torch.float32)  # (T, K) ∈ [0, 1] DIS pixel-flow stillness
    fps2 = float(clip.fps) * float(clip.fps)

    # Pokud je trajektorie už v rámci 0.3 mm na vyhlazené křivce a bez nadměrného zrychlení, netřeba hýbat rigem
    max_dev_init = float((P_raw - P_smooth).norm(dim=-1).max().item())
    max_acc_ex_init = float(
        torch.relu((P_raw[2:] - 2.0 * P_raw[1:-1] + P_raw[:-2]).norm(dim=-1) * fps2 - a_max_t[1:-1]).max().item()
    )
    if max_dev_init < 3e-4 and max_acc_ex_init < 1e-2:
        new_meta = dict(clip.meta)
        if record_samples:
            new_meta["joint_spline_3d"] = {
                "n_frames": T, "n_joints": K, "silhouette_driven": sil_driven,
                "mean_sil_change": round(float(sil_change.mean()), 4),
                "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
                "jitter_before_mm": jitter_before, "jitter_after_mm": jitter_before, "ik_err_mm": 0.0,
            }
        return MotionClip(
            frames=clip.frames.copy(), fps=clip.fps, q=clip.q.copy(),
            root_pos=clip.root_pos.copy(), root_rot=clip.root_rot.copy(),
            height=clip.height, ground_R=clip.ground_R.copy(),
            ground_shift=clip.ground_shift.copy(), ground_d=float(clip.ground_d),
            contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
            contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
            solver=clip.solver, meta=new_meta,
        ), {
            "jitter_before_mm": jitter_before, "jitter_after_mm": jitter_before,
            "ik_err_mm": 0.0, "silhouette_driven": sil_driven,
            "mean_sil_change": round(float(sil_change.mean()), 4),
            "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
        }

    # 4) Diferencovatelné 3D-joint IK: vycentrovaná báze (nulová bias chyba u okrajů pro nenulové root_pos!)
    ik_stride = max(2, min(int(stride), 2))
    B_ik = _bspline_basis(T, stride=ik_stride)
    q_mean = q0.mean(dim=0, keepdim=True)
    rp_mean = rp0.mean(dim=0, keepdim=True)
    q_ctrl = _fit_ctrl(B_ik, q0 - q_mean, lam=1e-4).detach().requires_grad_(True)
    rp_ctrl = _fit_ctrl(B_ik, rp0 - rp_mean, lam=1e-4).detach().requires_grad_(True)
    drot_ctrl = torch.zeros((B_ik.shape[1], 3), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [q_ctrl], "lr": lr * 0.65},
        {"params": [rp_ctrl], "lr": lr * 0.30},
        {"params": [drot_ctrl], "lr": lr * 0.20},
    ], eps=1e-4)

    # Per-joint, per-frame koridor a váha: vysoká smooth_strength -> přísný úzký koridor (3 mm) a 5.7× vyšší váha
    tol_tk = (0.018 - 0.015 * s_t).clamp(min=0.0025)  # (T, K) v metrech
    w_tk = 0.35 + 1.65 * s_t                           # (T, K)

    for _ in range(int(ik_steps)):
        opt.zero_grad()
        q_c = torch.clamp(q_mean + B_ik @ q_ctrl, lo, hi)
        rp_c = rp_mean + B_ik @ rp_ctrl
        R_c = rr0_mat @ rotvec_to_R(B_ik @ drot_ctrl)
        Rw, Pw, sf = kin.fk(R_c, rp_c, q_c, H)
        P_cur = kin.keypoints(Rw, Pw, sf, H)
        # Vše co je mimo vyhlazenou 3D křivku (dle per-joint/per-frame síly vyhlazení) je přímý loss
        dist_sq = (P_cur - P_smooth).pow(2).sum(dim=-1)
        dist_curve = torch.sqrt(dist_sq + 1e-10)
        l_3d = (w_tk * dist_sq).mean()
        l_out_curve = (w_tk * torch.expm1(torch.clamp(60.0 * torch.relu(dist_curve - tol_tk), 0.0, 4.0))).mean()
        # Zrychlení na křivce [m/s²] s ohledem na změnu kontury/kontrastu videa v pásu křivky:
        # nemůže existovat rapidní zrychlení, pokud se nemění kontrast/kontura v pásu!
        acc_vec = P_cur[2:] - 2.0 * P_cur[1:-1] + P_cur[:-2]
        acc_sq = acc_vec.pow(2).sum(dim=-1)
        acc_mps2 = torch.sqrt(acc_sq + 1e-12) * fps2
        ex_acc = torch.relu(acc_mps2 - a_max_t[1:-1])
        l_acc_contrast = (
            w_tk[1:-1] * (0.04 * ex_acc * ex_acc + 0.15 * torch.expm1(torch.clamp(0.35 * ex_acc, 0.0, 4.0)))
        ).mean()
        # Extra tvrdý červený-spline loss: prudké zrychlení tam, kde DIS pixel-flow nic nedetekuje!
        ex_red_nf = torch.relu(acc_mps2 - 0.55)
        l_red_nf = (
            ws_fl_t[1:-1] * (0.08 * ex_red_nf.pow(2) + 0.25 * torch.expm1(torch.clamp(0.45 * ex_red_nf, 0.0, 3.5)))
        ).mean()
        l_acc_p = (s_t[1:-1] * acc_sq).mean()
        l_acc_q = (q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]).pow(2).mean()
        l_reg = 0.015 * (q_c - q0).pow(2).mean() + 0.05 * (B_ik @ drot_ctrl).pow(2).mean()
        loss = 100.0 * l_3d + 1.5 * l_out_curve + 1.2 * l_acc_contrast + 1.2 * l_red_nf + 40.0 * l_acc_p + 1.0 * l_acc_q + l_reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        q_f = torch.clamp(q_mean + B_ik @ q_ctrl, lo, hi)
        rp_f = rp_mean + B_ik @ rp_ctrl
        R_f = rr0_mat @ rotvec_to_R(B_ik @ drot_ctrl)
        Rw_f, Pw_f, sf_f = kin.fk(R_f, rp_f, q_f, H)
        P_final = kin.keypoints(Rw_f, Pw_f, sf_f, H)

    jitter_after = _jitter_mm(P_final)
    ik_err_mm = round(float((P_final - P_smooth).norm(dim=-1).mean().item() * 1000.0), 2)
    rr_final = Rotation.from_matrix(R_f.cpu().numpy()).as_rotvec().astype(np.float64)

    new_meta = dict(clip.meta)
    if record_samples:
        new_meta["joint_spline_3d"] = {
            "n_frames": T,
            "n_joints": K,
            "silhouette_driven": sil_driven,
            "mean_sil_change": round(float(sil_change.mean()), 4),
            "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
            "jitter_before_mm": jitter_before,
            "jitter_after_mm": jitter_after,
            "ik_err_mm": ik_err_mm,
        }

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_f.cpu().numpy().astype(np.float64),
        root_pos=rp_f.cpu().numpy().astype(np.float64),
        root_rot=rr_final,
        height=clip.height,
        ground_R=clip.ground_R.copy(),
        ground_shift=clip.ground_shift.copy(),
        ground_d=float(clip.ground_d),
        contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
        solver=clip.solver,
        meta=new_meta,
    )
    return out_clip, {
        "jitter_before_mm": jitter_before,
        "jitter_after_mm": jitter_after,
        "ik_err_mm": ik_err_mm,
        "silhouette_driven": sil_driven,
        "mean_sil_change": round(float(sil_change.mean()), 4),
        "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
    }


def refine_clip_physics(
    clip,
    template=None,
    steps: int = 45,
    lr: float = 0.025,
    w_coll: float = 12.0,
    w_foot: float = 12.0,
    w_smooth: float = 1.5,
    w_anchor: float = 0.35,
    w_lat: float = 1.5,
    uv_obs: np.ndarray | None = None,
    w_obs: np.ndarray | None = None,
    cams: Sequence | None = None,
    w_reproj: float = 6.0,
    smooth_3d_spline: bool = True,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    grays: Sequence[np.ndarray] | None = None,
):
    """Diferencovatelný fyzikální post-refiner nad `MotionClip` (PyTorch `Kin` + self-collision + mapa chůze).

    Odstraní průniky končetin/trupu (`coll -> ~0 mm`) se směrovou laterální preferencí pro paže a zklidní
    mapu došlapů chodidel při zachování 2D kotvy (`uv_obs`, `cams`) a `ground_*` / `contact_pts` metadat.
    Vrací `(refined_clip, stats)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn.kin import Kin

    torch.set_num_threads(4)
    kin = Kin()
    kp_names = list(kin.kp_names)
    T = clip.T

    q0 = torch.tensor(clip.q, dtype=torch.float32)
    rp0 = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr0 = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H = torch.full((T,), float(clip.height), dtype=torch.float32)
    lo = kin.rom_lo.to(torch.float32)
    hi = kin.rom_hi.to(torch.float32)

    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        cf_t = torch.tensor(np.asarray(clip.contact_feet, dtype=np.float32))
    else:
        cf_t = None

    # Volitelná 2D reprojekční kotva (brání odtažení končetin od 2D klíčových bodů z videa)
    use_reproj = uv_obs is not None and cams is not None and float(w_reproj) > 0.0
    if use_reproj:
        cam_list = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        uv_t = torch.tensor(np.asarray(uv_obs[:T], dtype=np.float32))
        if w_obs is not None:
            w2_t = torch.tensor(np.asarray(w_obs[:T], dtype=np.float32))
        else:
            w2_t = torch.isfinite(uv_t).all(dim=-1).to(torch.float32)
        uv_t = torch.nan_to_num(uv_t, nan=0.0, posinf=0.0, neginf=0.0)
        gR_t = torch.tensor(np.asarray(clip.ground_R, dtype=np.float32))
        gsh_t = torch.tensor(np.asarray(clip.ground_shift, dtype=np.float32))
        gd_vec = torch.tensor([0.0, float(clip.ground_d), 0.0], dtype=torch.float32)
        R_cw_t = torch.tensor(np.stack([c.R for c in cam_list[:T]]), dtype=torch.float32)
        t_cw_t = torch.tensor(np.stack([c.t for c in cam_list[:T]]), dtype=torch.float32)
        f_t = torch.tensor([float(c.f) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        cx_t = torch.tensor([float(c.cx) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        cy_t = torch.tensor([float(c.cy) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        img_h_t = torch.tensor([max(float(c.height), 1.0) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        if float(w2_t.sum()) < 1.0:
            use_reproj = False

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(rr0, rp0, q0, H)
        kp_init = kin.keypoints(Rw0, Pw0, sf0, H).cpu().numpy()

    # Volitelný segmentově citlivý exponenciální loss za průnik/únik projekce avatara za konturu
    # + grid DIS pixel-flow stillness freeze (zastaví naklápění při statickém stání!)
    use_contour_esc = silhouette_masks is not None and len(silhouette_masks) >= T and cams is not None
    use_flow_still = grays is not None and len(grays) >= T and cams is not None and T >= 2
    d_out_t = None
    kp_part_t = None
    esc_cam_params = None
    w_still_t = None
    torso_dof_idx = [
        i for i, d_ in enumerate(kin.t.dofs)
        if d_.name in ("lumbar_bend", "lumbar_flexion", "lumbar_twist", "thoracic_bend", "thoracic_flexion", "thoracic_twist")
    ]
    if use_contour_esc or use_flow_still:
        cam_list_e = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        gR_e_np = np.asarray(clip.ground_R, dtype=np.float64)
        gsh_e_np = np.asarray(clip.ground_shift, dtype=np.float64)
        gd_e_np = np.array([0.0, float(clip.ground_d), 0.0], dtype=np.float64)
        iw_e = float(max(getattr(cam_list_e[0], "width", 640.0), 1.0))
        ih_e = float(max(getattr(cam_list_e[0], "height", 480.0), 1.0))
        esc_cam_params = (
            torch.tensor(gR_e_np, dtype=torch.float32),
            torch.tensor(gsh_e_np, dtype=torch.float32),
            torch.tensor(gd_e_np, dtype=torch.float32),
            torch.tensor(np.stack([c.R for c in cam_list_e[:T]]), dtype=torch.float32),
            torch.tensor(np.stack([c.t for c in cam_list_e[:T]]), dtype=torch.float32),
            torch.tensor([float(c.f) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            torch.tensor([float(c.cx) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            torch.tensor([float(c.cy) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            iw_e,
            ih_e,
        )
        if use_contour_esc:
            from avatar_one.sdk.fit.contour_slices import (
                compute_outer_distance_field,
                compute_signed_distance_field,
                keypoint_part_indices,
            )
            d_out_arr = np.stack([compute_outer_distance_field(m) for m in silhouette_masks[:T]], axis=0)
            sdf_arr = np.stack([compute_signed_distance_field(m) for m in silhouette_masks[:T]], axis=0)
            d_out_t = torch.tensor(d_out_arr, dtype=torch.float32)
            sdf_t = torch.tensor(sdf_arr, dtype=torch.float32)
            kp_part_t = torch.tensor(keypoint_part_indices(kp_names), dtype=torch.long)
        else:
            sdf_t = None
        flow_uv_t = None
        if use_flow_still:
            uv_init = np.zeros((T, len(kp_names), 2), dtype=np.float32)
            for t in range(T):
                pw_t = (kp_init[t].astype(np.float64) + gsh_e_np - gd_e_np) @ gR_e_np
                uv_init[t] = cam_list_e[t].project(pw_t)[0].astype(np.float32)
            _, ws_fl = compute_grid_pixel_flow_stillness(
                grays[:T],
                uv_init,
                silhouette_masks=silhouette_masks[:T] if use_contour_esc else None,
                src_size=(int(iw_e), int(ih_e)),
            )
            w_still_t = torch.tensor(ws_fl, dtype=torch.float32)
            flow_uv_np = compute_dis_flow_at_joints(
                grays[:T],
                uv_init,
                src_size=(int(iw_e), int(ih_e)),
                frames=clip.frames[:T],
                kp_score=w_obs[:T] if w_obs is not None else None,
            )
            flow_uv_t = torch.tensor(flow_uv_np, dtype=torch.float32)
    else:
        sdf_t = None
        flow_uv_t = None

    _, coll_before = capsule_self_collision_np(kp_init, kp_names, height=float(clip.height))
    _, _, foot_before = extract_footprints_and_loss_np(kp_init, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl

    # Detekce kontaktních úseků pro tvrdé zamčení (X, Z) opěrného chodidla bez podkluzování
    kix = {n: i for i, n in enumerate(kp_names)}
    f_names = ("heel_l", "toe_l", "heel_r", "toe_r")
    has_feet = all(fn in kix for fn in f_names)
    f_idx_t = torch.tensor([kix[fn] for fn in f_names], dtype=torch.long) if has_feet else None
    f_anchor_xz = None
    f_lock_w = None
    y_floor_ref = 0.0
    if has_feet:
        F_init = kp_init[:, [kix[fn] for fn in f_names], :]  # (T, 4, 3)
        y_floor_ref = float(np.percentile(F_init[:, :, 1].min(axis=1), 10))
        if cf_t is not None:
            c_side = (cf_t.numpy() > 0.5)  # (T, 2)
        else:
            c_side = np.zeros((T, 2), dtype=bool)
            for s_i, (hi_l, ti_l) in enumerate(((0, 1), (2, 3))):
                fy = np.minimum(F_init[:, hi_l, 1], F_init[:, ti_l, 1])
                fv = np.zeros(T, dtype=np.float32)
                if T > 1:
                    df = np.linalg.norm(np.diff(F_init[:, hi_l, [0, 2]], axis=0), axis=-1) * float(clip.fps)
                    fv[1:] = df
                    fv[0] = df[0]
                c_side[:, s_i] = (fy < y_floor_ref + 0.05) & (fv < 0.35)
        anch = F_init[:, :, [0, 2]].copy().astype(np.float32)
        lw = np.zeros((T, 4), dtype=np.float32)
        for s_i, pair_fi in enumerate(((0, 1), (2, 3))):
            m = c_side[:, s_i]
            i = 0
            while i < T:
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j < T and m[j]:
                    j += 1
                if (j - i) >= 2:
                    for fi in pair_fi:
                        med_xz = np.median(F_init[i:j, fi, [0, 2]], axis=0)
                        anch[i:j, fi] = med_xz
                        lw[i:j, fi] = 1.0
                i = j
        f_anchor_xz = torch.tensor(anch, dtype=torch.float32)
        f_lock_w = torch.tensor(lw, dtype=torch.float32)

    # Dvourychlostní kubická C² B-spline na q (utažené nohy stride=4 proti poskakování!) + jemný posun pánve dpel
    leg_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_"))]
    leg_set = set(leg_idx)
    up_idx = [i for i in range(q0.shape[1]) if i not in leg_set]
    B_lo = _bspline_basis(T, stride=5)
    B_hi = _bspline_basis(T, stride=4)
    q_up_ctrl = _fit_ctrl(B_lo, q0[:, up_idx]).detach().requires_grad_(True)
    q_leg_ctrl = _fit_ctrl(B_hi, q0[:, leg_idx]).detach().requires_grad_(True)
    dpel_ctrl = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [q_up_ctrl, q_leg_ctrl], "lr": lr},
        {"params": [dpel_ctrl], "lr": lr * 0.25},
    ])

    for _ in range(int(steps)):
        opt.zero_grad()
        q_raw = torch.empty_like(q0)
        q_raw[:, up_idx] = B_lo @ q_up_ctrl
        q_raw[:, leg_idx] = B_hi @ q_leg_ctrl
        q_c = torch.clamp(q_raw, lo, hi)
        dpel = B_lo @ dpel_ctrl
        rp_cur = rp0 + dpel
        Rw, Pw, sf = kin.fk(rr0, rp_cur, q_c, H)
        kp = kin.keypoints(Rw, Pw, sf, H)  # (T, K, 3)

        l_coll = capsule_self_collision_torch(kp, kp_names, height=float(clip.height), margin_m=0.002)
        l_lat = arm_torso_lateral_repulsion_torch(kp, kp_names, height=float(clip.height), margin_m=0.002) if w_coll > 0.0 and w_lat > 0.0 else q_c.new_zeros(())
        l_foot = footprint_map_loss_torch(kp, kp_names, contact_feet=cf_t, horiz_axes=(0, 2))
        # Tvrdý foot-lock opěrných chodidel (X, Y, Z) + anti-bounce utažení nohou k podlaze
        if has_feet and f_idx_t is not None and f_anchor_xz is not None and f_lock_w is not None:
            F_cur = kp[:, f_idx_t, :]  # (T, 4, 3)
            h_fl = F_cur[:, :, 1] - y_floor_ref
            if float(f_lock_w.sum()) > 0.5:
                exz = (F_cur[:, :, [0, 2]] - f_anchor_xz).pow(2).sum(dim=-1)
                ey = h_fl.pow(2)
                l_foot = l_foot + 3.0 * (f_lock_w * exz).sum() / f_lock_w.sum().clamp(min=1.0)
                l_foot = l_foot + 4.0 * (f_lock_w * ey).sum() / f_lock_w.sum().clamp(min=1.0)
                if T > 1:
                    lw_m = torch.minimum(f_lock_w[1:], f_lock_w[:-1])
                    if float(lw_m.sum()) > 0.5:
                        vxz = (F_cur[1:, :, [0, 2]] - F_cur[:-1, :, [0, 2]]).pow(2).sum(dim=-1)
                        vy = (F_cur[1:, :, 1] - F_cur[:-1, :, 1]).pow(2)
                        l_foot = l_foot + 9.0 * (lw_m * vxz).sum() / lw_m.sum().clamp(min=1.0)
                        l_foot = l_foot + 6.0 * (lw_m * vy).sum() / lw_m.sum().clamp(min=1.0)
            if T >= 3:
                # Anti-bounce: potlačení vertikálního poskakování chodidel v čase
                acc_fy = F_cur[2:, :, 1] - 2.0 * F_cur[1:-1, :, 1] + F_cur[:-2, :, 1]
                l_foot = l_foot + 10.0 * (acc_fy * acc_fy).mean()
            l_foot = l_foot + 5.0 * torch.relu(-h_fl - 0.004).pow(2).mean() + 4.0 * torch.relu(h_fl.amin(dim=-1) - 0.004).pow(2).mean()
        # Standing knee-vs-ankle loss + sin/cos vazba + boční vycentrování hlavy/trupu/pánve/paží/zápěstí na střed těžiště
        l_foot = l_foot + 0.35 * standing_knee_ankle_loss_torch(kp, kp_names, fps=float(clip.fps))
        l_foot = l_foot + 0.50 * head_feet_pelvis_shoulder_coupling_loss_torch(kp, kp_names, height=float(clip.height))
        l_foot = l_foot + 0.60 * com_lateral_centering_loss_torch(kp, kp_names)

        l_anch = ((q_c - q0) ** 2).mean() + 2.5 * (dpel * dpel).mean()
        if T >= 3:
            acc_q = q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]
            l_sm = (acc_q * acc_q).mean() + 1.8 * (acc_q[:, leg_idx] * acc_q[:, leg_idx]).mean()
        else:
            l_sm = q_c.new_zeros(())

        loss = w_coll * (l_coll + w_lat * l_lat) + w_foot * l_foot + w_smooth * l_sm + w_anchor * l_anch
        if use_reproj:
            kp_w = (kp + gsh_t - gd_vec) @ gR_t
            pc = torch.einsum("tij,tkj->tki", R_cw_t, kp_w) + t_cw_t[:, None, :]
            z_c = pc[..., 2].clamp(min=0.15)
            uv = torch.stack([f_t * pc[..., 0] / z_c + cx_t, f_t * pc[..., 1] / z_c + cy_t], dim=-1)
            d2 = (uv - uv_t).norm(dim=-1) / img_h_t
            h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
            l_rep = (w2_t * h2).sum() / w2_t.sum().clamp(min=1.0)
            loss = loss + float(w_reproj) * l_rep
        # Pravidlo 11 (otocka): strop 160°/s pro rotaci kořene + zrychlení pánve pel_a > 2 m/s²
        loss = loss + 0.6 * root_rotation_and_pelvis_smoothness_loss_torch(rr0, rp_cur, fps=float(clip.fps))
        if esc_cam_params is not None and (use_contour_esc or use_flow_still):
            gR_e, gsh_e, gd_e, Rcw_e, tcw_e, f_e, cx_e, cy_e, iw_e, ih_e = esc_cam_params
            kp_we = (kp + gsh_e - gd_e) @ gR_e
            pce = torch.einsum("tij,tkj->tki", Rcw_e, kp_we) + tcw_e[:, None, :]
            ze = pce[..., 2].clamp(min=0.15)
            uve = torch.stack([f_e * pce[..., 0] / ze + cx_e, f_e * pce[..., 1] / ze + cy_e], dim=-1)
            if use_contour_esc and d_out_t is not None and kp_part_t is not None:
                from avatar_one.sdk.fit.contour_slices import (
                    segment_contour_escape_loss_torch,
                    skeleton_inside_margin_loss_torch,
                )
                l_esc, _ = segment_contour_escape_loss_torch(uve, d_out_t, kp_part_t, img_w=iw_e, img_h=ih_e)
                loss = loss + 3.5 * l_esc
                if sdf_t is not None:
                    l_kostra = skeleton_inside_margin_loss_torch(uve, sdf_t, img_w=iw_e, img_h=ih_e, margin_norm=0.012)
                    loss = loss + 2.0 * l_kostra
            if use_flow_still and w_still_t is not None:
                l_still_fl = still_flow_freeze_and_overlay_loss_torch(
                    kp, q_c, uve, w_still_t, torso_dof_idx, fps=float(clip.fps), img_h=ih_e,
                )
                dis_fn_hp = None
                if flow_uv_t is not None:
                    hp_px = (uve[:, :, 1].amax(dim=-1) - uve[:, :, 1].amin(dim=-1)).detach().clamp(min=32.0)
                    hp_pair = 0.5 * (hp_px[1:] + hp_px[:-1])
                    dis_fn_hp = torch.sqrt(flow_uv_t.pow(2).sum(dim=-1) + 1e-8).mean(dim=-1) / hp_pair
                l_grav_fp = gravity_floor_projection_loss_torch(
                    kp, w_still=w_still_t, dis_flow_norm_hp=dis_fn_hp, fps=float(clip.fps),
                )
                loss = loss + 4.0 * l_still_fl + 1.0 * l_grav_fp
                if flow_uv_t is not None:
                    l_tok_k = dis_flow_joint_consistency_loss_torch(uve, flow_uv_t, img_h=ih_e)
                    loss = loss + 1.5 * l_tok_k

        loss.backward()
        opt.step()

    with torch.no_grad():
        q_raw_f = torch.empty_like(q0)
        q_raw_f[:, up_idx] = B_lo @ q_up_ctrl
        q_raw_f[:, leg_idx] = B_hi @ q_leg_ctrl
        q_final = torch.clamp(q_raw_f, lo, hi).cpu().numpy().astype(np.float64)
        rp_final = (rp0 + B_lo @ dpel_ctrl).cpu().numpy().astype(np.float64)
        Rw1, Pw1, sf1 = kin.fk(rr0, torch.tensor(rp_final, dtype=torch.float32), torch.tensor(q_final, dtype=torch.float32), H)
        kp_after = kin.keypoints(Rw1, Pw1, sf1, H).cpu().numpy()
    _, coll_after = capsule_self_collision_np(kp_after, kp_names, height=float(clip.height))
    _, _, foot_after = extract_footprints_and_loss_np(kp_after, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_final,
        root_pos=rp_final,
        root_rot=clip.root_rot.copy(),
        height=clip.height,
        ground_R=clip.ground_R.copy(),
        ground_shift=clip.ground_shift.copy(),
        ground_d=float(clip.ground_d),
        contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
        solver=clip.solver,
        meta=dict(clip.meta),
    )
    stats = {
        "coll_before_mm": coll_before["max_pen_mm"],
        "coll_after_mm": coll_after["max_pen_mm"],
        "foot_slip_before_mm": foot_before["slip_mm"],
        "foot_slip_after_mm": foot_after["slip_mm"],
        "walk_score_before": foot_before["walk_map_score"],
        "walk_score_after": foot_after["walk_map_score"],
    }
    if smooth_3d_spline and T >= 5:
        out_clip, sp_stats = smooth_clip_3d_joint_splines(
            out_clip,
            stride=4,
            lam_spline=0.08,
            ik_steps=30,
            silhouette_masks=silhouette_masks,
            grays=grays,
            cams=cams,
        )
        stats["joint_3d_jitter_before_mm"] = sp_stats["jitter_before_mm"]
        stats["joint_3d_jitter_after_mm"] = sp_stats["jitter_after_mm"]
        stats["joint_3d_ik_err_mm"] = sp_stats["ik_err_mm"]
        stats["joint_3d_silhouette_driven"] = sp_stats.get("silhouette_driven", False)
        stats["joint_3d_mean_sil_change"] = sp_stats.get("mean_sil_change", 0.0)
        stats["joint_3d_mean_smooth_strength"] = sp_stats.get("mean_smooth_strength", 0.5)
    return out_clip, stats
