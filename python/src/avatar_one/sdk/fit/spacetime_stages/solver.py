"""Stupeň 2 časoprostorového fitu: řídký pásový Levenberg-Marquardt řešič `solve_spacetime`."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
from avatar_one.sdk.body.kinematic_model import KinematicModel, _so3_left_update
from avatar_one.sdk.core import anatomy as anat_mod
from avatar_one.sdk.core import collision as col_mod
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose
from avatar_one.sdk.core.species import Template

from .priors import FrameSDF, MocapPrior, SpaceTimeConfig, compute_optical_flow
from .residuals import ResidualContext, assemble_normal_equations
from .viterbi import PROP_GROUPS, optimize_clip_proportions, viterbi_disambiguate


_KP_WEIGHT_MULT: dict[str, float] = {
    "eye_l": 2.4,
    "eye_r": 2.4,
    "nose": 1.65,
    "ear_l": 1.45,
    "ear_r": 1.45,
    "head_top": 0.50,
    "shoulder_l": 0.85,
    "shoulder_r": 0.85,
    "wrist_l": 1.85,
    "wrist_r": 1.85,
    "elbow_l": 1.50,
    "elbow_r": 1.50,
    "hand_tip_l": 1.40,
    "hand_tip_r": 1.40,
    "ankle_l": 1.55,
    "ankle_r": 1.55,
    "knee_l": 1.35,
    "knee_r": 1.35,
    "hip_l": 1.20,
    "hip_r": 1.20,
}


def build_sparse_H(
    H_diag: np.ndarray,
    H_off1: np.ndarray,
    H_off2: np.ndarray,
    lam: float,
) -> sparse.csc_matrix:
    """Sestaví řídkou symetrickou pásovou matici H + lam * diag(H) (velikost T*D × T*D)."""
    T, D, _ = H_diag.shape
    blocks = [[None] * T for _ in range(T)]
    for t in range(T):
        hd = H_diag[t].copy()
        diag_scale = np.maximum(np.diag(hd), 1e-3)
        hd[np.arange(D), np.arange(D)] += lam * diag_scale
        blocks[t][t] = sparse.csc_matrix(hd)
    for t in range(T - 1):
        b1 = sparse.csc_matrix(H_off1[t])
        blocks[t][t + 1] = b1
        blocks[t + 1][t] = b1.T
    for t in range(T - 2):
        b2 = sparse.csc_matrix(H_off2[t])
        blocks[t][t + 2] = b2
        blocks[t + 2][t] = b2.T
    return sparse.bmat(blocks, format="csc")


def solve_spacetime(
    template: Template,
    root_pos_init: np.ndarray,
    root_rot_init: np.ndarray,
    q_init: np.ndarray,
    kp2d_list: list[dict],
    cams: list[Camera],
    height: float = 1.70,
    fps: float = 30.0,
    masks: list[np.ndarray | None] | None = None,
    grays: list[np.ndarray | None] | None = None,
    ground: tuple[np.ndarray, float] | None = None,
    contacts: np.ndarray | None = None,
    mocap_prior: MocapPrior | None = None,
    q_rest: np.ndarray | None = None,
    cfg: SpaceTimeConfig | None = None,
) -> dict:
    """Společná časoprostorová optimalizace celé trajektorie klipu (řídký pásový Levenberg-Marquardt).

    Vrací slovník:
      root_pos, root_rot, q, cost_init, cost_final, iters, viterbi_info, history, proportions
    """
    cfg = cfg or SpaceTimeConfig()
    km = KinematicModel(template)
    T = len(q_init)
    D = km.D
    dt = 1.0 / max(fps, 1.0)

    root_pos = np.asarray(root_pos_init, float).copy()
    root_rot = np.asarray(root_rot_init, float).copy()
    q = np.clip(np.asarray(q_init, float).copy(), km.lo[None, :], km.hi[None, :])

    # Předpočítat SDF siluet (jednou pro celý klip)
    sdfs: list[FrameSDF | None] = [None] * T
    if masks is not None:
        for t in range(T):
            if masks[t] is not None and np.asarray(masks[t]).sum() > 20:
                sdfs[t] = FrameSDF.from_mask(masks[t])

    # Předpočítat optický tok DIS (jednou pro celý klip)
    flows: list[np.ndarray] = []
    frame_flow_mag = np.full(T, 3.0, float)
    if grays is not None and all(g is not None for g in grays) and T >= 2:
        flows = compute_optical_flow(grays)
        for t in range(T - 1):
            mag = np.linalg.norm(flows[t], axis=-1)
            if masks is not None and masks[t] is not None and np.asarray(masks[t]).sum() > 20:
                frame_flow_mag[t] = float(np.percentile(mag[np.asarray(masks[t]) > 0], 80))
            else:
                frame_flow_mag[t] = float(np.percentile(mag, 80))
        frame_flow_mag[-1] = frame_flow_mag[-2]

    # Kolize a anatomie
    anat = anat_mod.Anatomy(template, q_rest=q_rest)
    col = col_mod.Collider(template, Pose(q=np.zeros(km.n_dof) if q_rest is None else q_rest, height=height))
    col_pairs_caps: list[tuple[int, int, int]] = []
    cap_by_seg: dict[int, list[int]] = {}
    for ci, si in enumerate(km.cap_seg):
        cap_by_seg.setdefault(int(si), []).append(ci)
    for pi, (si, sj) in enumerate(col.P):
        for c1 in cap_by_seg.get(si, ()):
            for c2 in cap_by_seg.get(sj, ()):
                col_pairs_caps.append((pi, c1, c2))

    # Stupeň 1: Globální Viterbi (L/P záměna nohou + hloubkové zrcadlení paží)
    viterbi_info = {}
    kp_used = kp2d_list
    if cfg.use_viterbi and T >= 2:
        q, kp_used, viterbi_info = viterbi_disambiguate(
            km, root_pos, root_rot, q, kp2d_list, cams, height, sdfs=sdfs, collider=col, anat=anat
        )

    # Předpočítat 2D detekce do pevných polí (T, n_kp, 2) a vah (T, n_kp) + výšky postavy v obraze
    kp_target = np.zeros((T, km.n_kp, 2), float)
    kp_weight = np.zeros((T, km.n_kp), float)
    person_h = np.full(T, 200.0, float)
    i_nk = km.kp_idx.get("neck")
    i_sl = km.kp_idx.get("shoulder_l")
    i_sr = km.kp_idx.get("shoulder_r")
    for t in range(T):
        kd = kp_used[t] or {}
        ys = [v[1] for v in kd.values()]
        if len(ys) >= 2:
            person_h[t] = max(float(np.ptp(ys)) * 1.15, 50.0)
        for name, (u, v, sc) in kd.items():
            if name in km.kp_idx and sc > 0.25:
                ki = km.kp_idx[name]
                kp_target[t, ki] = (u, v)
                kp_weight[t, ki] = float(sc) * _KP_WEIGHT_MULT.get(name, 1.0)
        # Potlačení COCO shoulder-midpoint `neck` (leží na spojnici ramen ~6.5 cm pod C7)
        if (
            i_nk is not None
            and i_sl is not None
            and i_sr is not None
            and kp_weight[t, i_nk] > 0.0
            and kp_weight[t, i_sl] > 0.0
            and kp_weight[t, i_sr] > 0.0
        ):
            v_sh_mid = 0.5 * (kp_target[t, i_sl, 1] + kp_target[t, i_sr, 1])
            if abs(kp_target[t, i_nk, 1] - v_sh_mid) < 0.028 * person_h[t]:
                kp_weight[t, i_nk] *= 0.15

    head_dof_names = ("cervical_flexion", "cervical_bend", "cervical_twist", "atlanto_nod")
    all_dof_names = [d.name for d in km.t.dofs]
    head_dofs = [km.t.dof_index(n) for n in head_dof_names if n in all_dof_names]
    head_top_ki = km.kp_idx.get("head_top")

    foot_names = ("heel_l", "toe_l", "heel_r", "toe_r")
    foot_ki = np.array([km.kp_idx[n] for n in foot_names], int)
    auto_contacts = ground is not None and contacts is None

    def _detect_contacts(km_cur: KinematicModel, rp_c: np.ndarray, rr_c: np.ndarray, q_c: np.ndarray) -> np.ndarray:
        gn = np.asarray(ground[0], float)
        gn = gn / np.maximum(np.linalg.norm(gn), 1e-9)
        gd_ = float(ground[1])
        fk_c = km_cur.fk_batch(rp_c, rr_c, q_c, height)
        Fc = fk_c["K"][:, foot_ki]
        hc = Fc @ gn + gd_
        vc = np.zeros((T, 4), float)
        if T > 1:
            dv = np.linalg.norm(np.diff(Fc, axis=0), axis=2) / dt
            vc[1:-1] = np.minimum(dv[:-1], dv[1:])
            vc[0], vc[-1] = dv[0], dv[-1]
        return (hc < 0.045) & (vc < 0.40)

    if auto_contacts:
        contacts = _detect_contacts(km, root_pos, root_rot, q)

    tw_dofs = [km.t.dof_index(n) for n in ("lumbar_twist", "thoracic_twist") if n in all_dof_names]
    torso_dofs = [
        km.t.dof_index(n)
        for n in (
            "lumbar_flexion",
            "lumbar_bend",
            "lumbar_twist",
            "thoracic_flexion",
            "thoracic_bend",
            "thoracic_twist",
        )
        if n in all_dof_names
    ]

    if grays is None and T >= 2:
        kp_disp = np.zeros(T, float)
        for t in range(T - 1):
            valid_m = (kp_weight[t] > 0.25) & (kp_weight[t + 1] > 0.25)
            if valid_m.any():
                d_px = np.linalg.norm(kp_target[t + 1, valid_m] - kp_target[t, valid_m], axis=-1)
                kp_disp[t] = float(np.median(d_px))
        kp_disp[-1] = kp_disp[-2]
        frame_flow_mag = kp_disp

    still_scale = 1.0 + (cfg.still_boost - 1.0) * np.exp(-frame_flow_mag / 1.5)
    eff_tilt_rate_deg_s = max(2.0, float(cfg.max_tilt_rate_deg_s))
    if cfg.auto_tilt_rate and T >= 2:
        med_h = float(np.median(person_h)) if np.isfinite(person_h).any() else 250.0
        dyn_ratio = float(np.percentile(frame_flow_mag, 90)) / max(med_h, 50.0)
        if dyn_ratio > 0.025:
            dyn_mult = float(np.clip(1.0 + 25.0 * (dyn_ratio - 0.025), 1.0, 3.0))
            eff_tilt_rate_deg_s = eff_tilt_rate_deg_s * dyn_mult
        elif dyn_ratio < 0.004:
            eff_tilt_rate_deg_s = max(8.0, eff_tilt_rate_deg_s * 0.65)
    max_tilt_rate_rad_s = float(np.radians(eff_tilt_rate_deg_s))

    if ground is not None:
        g_n = np.asarray(ground[0], float)
        g_n = g_n / np.maximum(np.linalg.norm(g_n), 1e-9)
        g_d = float(ground[1])
        ref = np.array([1.0, 0.0, 0.0]) if abs(g_n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        g_u = np.cross(g_n, ref)
        g_u /= np.linalg.norm(g_u)
        g_v = np.cross(g_n, g_u)
        P_horiz = np.stack([g_u, g_v], axis=0)
    else:
        g_n, g_d = None, 0.0
        P_horiz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    ctx = ResidualContext(
        height=height,
        dt=dt,
        cams=cams,
        kp_target=kp_target,
        kp_weight=kp_weight,
        person_h=person_h,
        cfg=cfg,
        sdfs=sdfs,
        flows=flows,
        g_n=g_n,
        g_d=g_d,
        P_horiz=P_horiz,
        foot_ki=foot_ki,
        still_scale=still_scale,
        head_top_ki=head_top_ki,
        max_tilt_rate_rad_s=max_tilt_rate_rad_s,
        head_dofs=head_dofs,
        torso_dofs=torso_dofs,
        tw_dofs=tw_dofs,
        anat=anat,
        mocap_prior=mocap_prior,
        col=col,
        col_pairs_caps=col_pairs_caps,
    )

    # --- Hlavní smyčka Levenberg-Marquardt ---
    H_diag, H_off1, H_off2, grad, cost = assemble_normal_equations(ctx, km, contacts, root_pos, root_rot, q)
    cost_init = cost
    lam = cfg.lm_init
    history = [float(cost)]
    proportions_opt: dict[str, float] = {g[0]: 1.0 for g in PROP_GROUPS}
    mid_iter = max(4, cfg.max_iters // 2)

    for it in range(cfg.max_iters):
        rebuilt = False
        can_fit_prop = bool(cfg.fit_proportions) and (
            allow_nonuniform_body_shape() or bool(getattr(cfg, "force_proportions", False))
        )
        if can_fit_prop and T >= 4 and it in (0, mid_iter):
            cur_tpl, proportions_opt = optimize_clip_proportions(
                template,
                root_pos,
                root_rot,
                q,
                kp_target,
                kp_weight,
                person_h,
                cams,
                height,
                huber_kp=cfg.huber_kp,
                w_prior=cfg.w_prop_prior,
            )
            km = KinematicModel(cur_tpl)
            ctx.anat = anat_mod.Anatomy(cur_tpl, q_rest=q_rest)
            ctx.col = col_mod.Collider(
                cur_tpl, Pose(q=np.zeros(km.n_dof) if q_rest is None else q_rest, height=height)
            )
            rebuilt = True
        if auto_contacts and it == mid_iter:
            contacts = _detect_contacts(km, root_pos, root_rot, q)
            rebuilt = True
        if rebuilt:
            H_diag, H_off1, H_off2, grad, cost = assemble_normal_equations(ctx, km, contacts, root_pos, root_rot, q)
        accepted = False
        for _ in range(6):
            H_sp = build_sparse_H(H_diag, H_off1, H_off2, lam)
            dx = -spsolve(H_sp, grad.ravel())
            if not np.all(np.isfinite(dx)):
                lam = min(lam * 10.0, 1e6)
                continue
            dx = dx.reshape(T, D)
            dx[:, :3] = np.clip(dx[:, :3], -0.25, 0.25)
            dx[:, 3:6] = np.clip(dx[:, 3:6], -0.35, 0.35)
            dx[:, 6:] = np.clip(dx[:, 6:], -0.5, 0.5)

            rp_new = root_pos + dx[:, :3]
            rr_new = _so3_left_update(root_rot, dx[:, 3:6])
            q_new = np.clip(q + dx[:, 6:], km.lo[None, :], km.hi[None, :])

            Hd2, Ho12, Ho22, g2, cost2 = assemble_normal_equations(ctx, km, contacts, rp_new, rr_new, q_new)
            if cost2 < cost:
                rel = (cost - cost2) / max(cost, 1e-12)
                root_pos, root_rot, q = rp_new, rr_new, q_new
                H_diag, H_off1, H_off2, grad, cost = Hd2, Ho12, Ho22, g2, cost2
                lam = max(lam * 0.3, 1e-6)
                history.append(float(cost))
                accepted = True
                if rel < cfg.tol:
                    return {
                        "root_pos": root_pos,
                        "root_rot": root_rot,
                        "q": q,
                        "cost_init": float(cost_init),
                        "cost_final": float(cost),
                        "iters": it + 1,
                        "viterbi_info": viterbi_info,
                        "history": history,
                        "proportions": proportions_opt,
                    }
                break
            lam = min(lam * 5.0, 1e6)
        if not accepted:
            break

    return {
        "root_pos": root_pos,
        "root_rot": root_rot,
        "q": q,
        "cost_init": float(cost_init),
        "cost_final": float(cost),
        "iters": len(history) - 1,
        "viterbi_info": viterbi_info,
        "history": history,
        "proportions": proportions_opt,
    }
