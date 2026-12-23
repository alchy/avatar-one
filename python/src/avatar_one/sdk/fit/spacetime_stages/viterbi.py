"""Stupeň 1 časoprostorového fitu: globální Viterbi disambiguace (L/P nohy + hloubkové zrcadlení paží) a sdílené proporce."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.core import anatomy as anat_mod
from avatar_one.sdk.core import collision as col_mod
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose
from avatar_one.sdk.core.species import Template, with_proportions

from .priors import FrameSDF, _huber_weights

LEG_NAMES = ("hip", "knee", "ankle", "heel", "toe")

PROP_GROUPS: list[tuple[str, tuple[str, ...], tuple[float, float]]] = [
    ("clavicle", ("clavicle",), (0.68, 1.22)),          # šířka ramen (modelky často 0,75–0,88× šablony)
    ("upperarm", ("upperarm",), (0.82, 1.18)),
    ("forearm", ("forearm",), (0.82, 1.18)),
    ("thigh", ("thigh",), (0.84, 1.16)),
    ("shank", ("shank",), (0.84, 1.16)),
    ("torso", ("spine_lower", "spine_upper"), (0.85, 1.15)),
]


def _swap_leg_kp(kp: dict) -> dict:
    out = dict(kp)
    for n in LEG_NAMES:
        kl, kr = f"{n}_l", f"{n}_r"
        if kl in kp and kr in kp:
            out[kl], out[kr] = kp[kr], kp[kl]
    return out


def _mirror_arm_pose(km: KinematicModel, pose: Pose, cam: Camera, side: str) -> Pose | None:
    """Zrcadlení lokte a zápěstí jedné paže podle roviny ramene kolmé na paprsek kamery (hloubková nejednoznačnost).

    Rychlá 3D IK paže (rameno 3 DOF + loket 1 DOF) na zrcadlené polohy lokte a zápěstí.
    """
    fk = km.fk_batch(pose.root_pos[None], pose.root_rot[None], pose.q[None], pose.height)
    K = fk["K"][0]
    i_sh = km.kp_idx[f"shoulder_{side}"]
    i_el = km.kp_idx[f"elbow_{side}"]
    i_wr = km.kp_idx[f"wrist_{side}"]
    sh, el, wr = K[i_sh], K[i_el], K[i_wr]
    v = sh - cam.center_world()
    vn = np.linalg.norm(v)
    if vn < 1e-6:
        return None
    v = v / vn
    # Zrcadlení podél paprsku v rovině ramene
    el_m = el - 2.0 * ((el - sh) @ v) * v
    wr_m = wr - 2.0 * ((wr - sh) @ v) * v
    if np.linalg.norm(wr_m - wr) < 0.08:
        return None  # paže leží v rovině ramene -> zrcadlo je skoro totožné

    dof_names = (
        f"shoulder_flexion_{side}",
        f"shoulder_abduction_{side}",
        f"shoulder_int_rotation_{side}",
        f"elbow_flexion_{side}",
    )
    didx = np.array([km.t.dof_index(n) for n in dof_names], int)
    lo, hi = km.lo[didx], km.hi[didx]
    q0 = pose.q.copy()

    def res(x):
        qx = q0.copy()
        qx[didx] = x
        f_ = km.fk_batch(pose.root_pos[None], pose.root_rot[None], qx[None], pose.height)
        K_ = f_["K"][0]
        return np.concatenate([K_[i_el] - el_m, K_[i_wr] - wr_m, 0.02 * (x - q0[didx])])

    x_init = np.clip(q0[didx], lo, hi)
    r = least_squares(res, x_init, bounds=(lo - 1e-6, hi + 1e-6), max_nfev=35)
    q_new = q0.copy()
    q_new[didx] = np.clip(r.x, lo, hi)
    # Ověření, že 3D cíl byl zhruba dosažen (< 7 cm RMS)
    f_chk = km.fk_batch(pose.root_pos[None], pose.root_rot[None], q_new[None], pose.height)["K"][0]
    rms = np.sqrt(0.5 * (np.sum((f_chk[i_el] - el_m) ** 2) + np.sum((f_chk[i_wr] - wr_m) ** 2)))
    if rms > 0.07:
        return None
    return Pose(pose.root_pos.copy(), pose.root_rot.copy(), q_new, pose.height)


def viterbi_disambiguate(
    km: KinematicModel,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    kp2d_list: list[dict],
    cams: list[Camera],
    height: float,
    sdfs: list[FrameSDF | None] | None = None,
    collider: col_mod.Collider | None = None,
    anat: anat_mod.Anatomy | None = None,
) -> tuple[np.ndarray, list[dict], dict]:
    """Stupeň 1: globální vyřešení diskrétních nejednoznačností přes celý klip pomocí Viterbiho DP.

    1) Záměna L/P nohou v detekcích `kp2d_list`: hledá globálně konzistentní přiřazení L/P
       (obrazová chyba detekce + plynulost 2D/3D kotníků a kolen).
    2) Hloubkové zrcadlení paží (L a P zvlášť): pro každý snímek porovná původní vs. zrcadlenou
       paži pomocí unární ceny (kolize + SDF silueta + hloubka před trupem) a párové ceny (3D rychlost
       zápěstí a lokte mezi snímky).
    """
    T = len(q)
    info = {"leg_swaps": 0, "arm_flips_fixed": 0}
    kp_out = [dict(k) for k in kp2d_list]

    # --- 1) Globální L/P přiřazení nohou (Viterbi nad 2 stavy: 0=původní, 1=prohozené) ---
    if T >= 2:
        fk0 = km.fk_batch(root_pos, root_rot, q, height)
        leg_kps = [f"{n}_{s}" for s in ("l", "r") for n in ("knee", "ankle", "heel", "toe")]
        dp = np.zeros((T, 2), float)
        back = np.zeros((T, 2), int)
        det_uv = np.full((T, 2, 4, 2), np.nan, float)  # (T, state, [kl, kr, al, ar], 2)
        track_pts = ("knee_l", "knee_r", "ankle_l", "ankle_r")
        for t in range(T):
            kps_pair = (kp2d_list[t], _swap_leg_kp(kp2d_list[t]))
            ys = [v[1] for v in kp2d_list[t].values()]
            ph = max(float(np.ptp(ys)) if len(ys) >= 2 else 200.0, 50.0)
            uv_proj, _ = cams[t].project(fk0["K"][t])
            for st in (0, 1):
                kd = kps_pair[st]
                err_sum, w_sum = 0.0, 0.0
                for name in leg_kps:
                    if name in kd and name in km.kp_idx:
                        u_d, v_d, sc = kd[name]
                        u_p, v_p = uv_proj[km.kp_idx[name]]
                        err_sum += sc * min(np.hypot(u_p - u_d, v_p - v_d) / ph, 0.5)
                        w_sum += sc
                dp[t, st] = (err_sum / max(w_sum, 1e-6)) + (0.015 if st == 1 else 0.0)
                for j, tn in enumerate(track_pts):
                    if tn in kd:
                        det_uv[t, st, j] = kd[tn][:2]
            if t > 0:
                prev_dp = dp[t - 1].copy()
                for st in (0, 1):
                    best_c, best_p = 1e18, 0
                    for pst in (0, 1):
                        diff = det_uv[t, st] - det_uv[t - 1, pst]
                        valid = ~np.isnan(diff[:, 0])
                        if valid.any():
                            jump = float(np.linalg.norm(diff[valid], axis=1).mean()) / ph
                        else:
                            jump = 0.0
                        cost = prev_dp[pst] + 1.2 * jump
                        if cost < best_c:
                            best_c, best_p = cost, pst
                    dp[t, st] += best_c
                    back[t, st] = best_p
        states = np.zeros(T, int)
        states[-1] = int(np.argmin(dp[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = back[t + 1, states[t + 1]]
        for t in range(T):
            if states[t] == 1:
                kp_out[t] = _swap_leg_kp(kp2d_list[t])
                info["leg_swaps"] += 1

    # --- 2) Globální hloubková konfigurace paží (Viterbi pro L a P zvlášť) ---
    q_out = q.copy()
    if T >= 3:
        for side in ("l", "r"):
            i_el = km.kp_idx[f"elbow_{side}"]
            i_wr = km.kp_idx[f"wrist_{side}"]
            dnames = (
                f"shoulder_flexion_{side}",
                f"shoulder_abduction_{side}",
                f"shoulder_int_rotation_{side}",
                f"elbow_flexion_{side}",
            )
            didx = np.array([km.t.dof_index(n) for n in dnames], int)

            cands_q: list[list[np.ndarray]] = []
            cands_p3: list[list[np.ndarray]] = []  # (2, 3) = [elbow, wrist] ve světě
            unary: list[list[float]] = []

            for t in range(T):
                p0 = Pose(root_pos[t], root_rot[t], q_out[t], height)
                pm = _mirror_arm_pose(km, p0, cams[t], side)
                qs_t = [p0.q] + ([pm.q] if pm is not None else [])
                p3_t, u_t = [], []
                for qc in qs_t:
                    fk_c = km.fk_batch(root_pos[t:t + 1], root_rot[t:t + 1], qc[None], height)
                    Kc = fk_c["K"][0]
                    p3_t.append(np.stack([Kc[i_el], Kc[i_wr]], axis=0))
                    uc = 0.0
                    if anat is not None:
                        uc += 2.0 * anat.penalty(qc)
                    if collider is not None:
                        uc += 5.0 * collider.loss(Pose(root_pos[t], root_rot[t], qc, height))
                    if sdfs is not None and sdfs[t] is not None:
                        uv_w, _ = cams[t].project(Kc[[i_el, i_wr]])
                        d_o, _ = sdfs[t].sample(uv_w, "out")
                        uc += 0.02 * float(d_o.mean())
                    if len(u_t) == 1:
                        uc += 0.25
                    u_t.append(uc)
                cands_q.append(qs_t)
                cands_p3.append(p3_t)
                unary.append(u_t)

            dp_v = [np.array(unary[0], float)]
            bp_v = []
            for t in range(1, T):
                nt = len(cands_q[t])
                np_ = len(cands_q[t - 1])
                cur = np.full(nt, 1e18, float)
                bp = np.zeros(nt, int)
                for j in range(nt):
                    for i in range(np_):
                        jump3 = float(np.linalg.norm(cands_p3[t][j] - cands_p3[t - 1][i], axis=1).sum())
                        c_tot = dp_v[t - 1][i] + 2.5 * jump3 + unary[t][j]
                        if c_tot < cur[j]:
                            cur[j] = c_tot
                            bp[j] = i
                dp_v.append(cur)
                bp_v.append(bp)

            path = np.zeros(T, int)
            path[-1] = int(np.argmin(dp_v[-1]))
            for t in range(T - 2, -1, -1):
                path[t] = bp_v[t][path[t + 1]]
            for t in range(T):
                if path[t] == 1:
                    q_out[t, didx] = cands_q[t][1][didx]
                    info["arm_flips_fixed"] += 1

    return q_out, kp_out, info


def _scales_to_template_dict(x: np.ndarray) -> dict[str, float]:
    out = {}
    for val, (_name, segs, _b) in zip(x, PROP_GROUPS):
        for s in segs:
            out[s] = float(val)
    return out


def optimize_clip_proportions(
    template: Template,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    kp_target: np.ndarray,
    kp_weight: np.ndarray,
    person_h: np.ndarray,
    cams: list[Camera],
    height: float,
    huber_kp: float = 0.035,
    w_prior: float = 0.35,
) -> tuple[Template, dict[str, float]]:
    """Sdílená optimalizace 6 skupin délek kostí (šířka ramen, paže, nohy, trup) přes všechny snímky klipu."""
    T = len(q)
    lo = np.array([g[2][0] for g in PROP_GROUPS], float)
    hi = np.array([g[2][1] for g in PROP_GROUPS], float)
    x0 = np.ones(len(PROP_GROUPS), float)

    # Podvzorkovat nejvýš 25 rovnoměrných snímků pro bleskový výpočet (< 0,15 s)
    sub = np.linspace(0, T - 1, min(T, 25)).astype(int)
    rp_s, rr_s, q_s = root_pos[sub], root_rot[sub], q[sub]
    kt_s, kw_s, ph_s = kp_target[sub], kp_weight[sub], person_h[sub]
    cams_s = [cams[i] for i in sub]

    def res(x):
        tpl_x = with_proportions(template, _scales_to_template_dict(x))
        km_x = KinematicModel(tpl_x)
        fk_x = km_x.fk_batch(rp_s, rr_s, q_s, height)
        K_x = fk_x["K"]
        parts = []
        for i in range(len(sub)):
            vis = kw_s[i] > 0
            if not vis.any():
                continue
            uv, _ = cams_s[i].project(K_x[i, vis])
            diff = (uv - kt_s[i, vis]) / ph_s[i]
            rn = np.linalg.norm(diff, axis=1)
            w = _huber_weights(rn, huber_kp) * kw_s[i, vis] * 12.0
            parts.append((diff * w[:, None]).ravel())
        # Vitruviánský prior kolem 1,0 (kalibrovaný vůči w_kp=12: 10% odchylka ~ 1px přes klip)
        prior_r = w_prior * np.sqrt(max(len(sub), 1)) * (x - 1.0)
        parts.append(prior_r)
        return np.concatenate(parts) if parts else prior_r

    r = least_squares(res, x0, bounds=(lo, hi), max_nfev=35)
    best_x = np.clip(r.x, lo, hi)
    scales_named = {g[0]: round(float(v), 4) for g, v in zip(PROP_GROUPS, best_x)}
    tpl_opt = with_proportions(template, _scales_to_template_dict(best_x))
    return tpl_opt, scales_named
