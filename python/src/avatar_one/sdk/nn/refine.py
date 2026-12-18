"""Lehké IK doladění výstupu fit-net (čisté funkce bez souborového I/O).

  1. `clean_detections`: vyčištění surových 2D detekcí (1snímkové výkyvy + L/P záměny → váha 0).
  2. `solve_root_ls`: přesná 3×3 robustní (IRLS Huber) lineární soustava pro 3D pozici pánve (tx, ty, tz).
  3. `refine_segment`: 2fázové doladění (geodetická plynulost rotace pánve i ramen ≤ 260 °/s, směr L/P,
     kotva k fit-netu a `pel_ls`, ROM meze + 2. fáze foot-lock polish jen na dolních končetinách).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from avatar_one.sdk.fit.contour_slices import exp_frame_aggregate
from avatar_one.sdk.fit.physics_losses import (
    capsule_self_collision_torch,
    weighted_wrist_instability_loss_torch,
)
from avatar_one.sdk.nn.kin import Kin, rotvec_to_R


def clean_detections(kd: np.ndarray, sc: np.ndarray, ix: dict[str, int], thr: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Vyčistí surové 2D detekce (T,K,2) + skóre (T,K): nízká jistota, 1snímkové výkyvy a L/P záměny → váha 0."""
    T, K, _ = kd.shape
    kp = np.asarray(kd, dtype=np.float32).copy()
    score = np.asarray(sc, dtype=np.float32).copy()
    ok = np.isfinite(kp).all(-1) & np.isfinite(score) & (score > thr)

    ys = np.where(ok, kp[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx = float(np.nanmedian(np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1))) if has_y.any() else 100.0
    if not np.isfinite(hpx) or hpx < 10.0:
        hpx = 100.0

    if T > 2:
        both = ok[:-2] & ok[1:-1] & ok[2:]
        mid = 0.5 * (kp[:-2] + kp[2:])
        d = np.linalg.norm(kp[1:-1] - mid, axis=-1)
        ok[1:-1] &= ~(both & (d > 0.12 * hpx))

        for la, ra in (("ankle_l", "ankle_r"), ("hip_l", "hip_r")):
            if la not in ix or ra not in ix:
                continue
            il, ir = ix[la], ix[ra]
            A = kp[:, [il, ir]]
            b_ok = ok[:-1, il] & ok[:-1, ir] & ok[1:, il] & ok[1:, ir]
            same = np.linalg.norm(A[1:] - A[:-1], axis=-1).sum(-1)
            cross = np.linalg.norm(A[1:] - A[:-1, ::-1], axis=-1).sum(-1)
            sw = b_ok & (cross < 0.5 * same) & (same > 0.10 * hpx)
            if sw.any():
                idx = np.nonzero(sw)[0]
                ok[idx + 1, il] = False
                ok[idx + 1, ir] = False

    w = np.where(ok, np.clip(score, 0.0, 1.0), 0.0).astype(np.float32)
    return np.nan_to_num(kp, nan=0.0, posinf=0.0, neginf=0.0), w


def _smooth_1d_tridiag(x: np.ndarray, lam: float) -> np.ndarray:
    T = len(x)
    if T < 3 or lam <= 0:
        return x.copy()
    A = np.zeros((T, T), dtype=np.float64)
    A[0, 0] = 1.0 + lam
    A[0, 1] = -lam
    A[-1, -1] = 1.0 + lam
    A[-1, -2] = -lam
    for t in range(1, T - 1):
        A[t, t - 1] = -lam
        A[t, t] = 1.0 + 2.0 * lam
        A[t, t + 1] = -lam
    return np.linalg.solve(A, x.astype(np.float64)).astype(np.float32)


def _smooth_R_geodesic(R_in: np.ndarray, lam: float = 15.0, iters: int = 4) -> np.ndarray:
    """Geodetické C² vyhlazení posloupnosti rotací R (T,3,3) na SO(3) (z ithaca-avatar4)."""
    from scipy.spatial.transform import Rotation as _Rot
    T = len(R_in)
    if T < 3 or lam <= 0:
        return np.asarray(R_in, dtype=np.float32).copy()
    R = np.asarray(R_in, dtype=np.float64).copy()
    for _ in range(iters):
        R_rel = np.einsum("nji,njk->nik", R[:-1], R[1:])
        w = _Rot.from_matrix(R_rel).as_rotvec()
        cum = np.vstack([np.zeros((1, 3)), np.cumsum(w, axis=0)])
        cum_sm = _smooth_1d_tridiag(cum, lam=lam).astype(np.float64)
        delta = cum_sm - cum
        R = np.einsum("nij,njk->nik", R, _Rot.from_rotvec(delta).as_matrix())
    return R.astype(np.float32)


def _bspline_basis(T: int, stride: int = 5, device="cpu") -> torch.Tensor:
    """Rovnoměrná kubická C² B-spline báze B (T, M) — brání cukání mezi snímky."""
    if T <= 4:
        return torch.eye(T, dtype=torch.float32, device=device)
    n_seg = max(2, int(round((T - 1) / max(2, stride))))
    M = n_seg + 3
    t = torch.linspace(0.0, float(n_seg) - 1e-6, T, device=device)
    seg = t.floor().long().clamp(0, n_seg - 1)
    u = t - seg.float()
    u2, u3 = u * u, u * u * u
    b0 = ((1.0 - u) ** 3) / 6.0
    b1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
    b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
    b3 = u3 / 6.0
    B = torch.zeros((T, M), dtype=torch.float32, device=device)
    ar = torch.arange(T, device=device)
    B[ar, seg] = b0
    B[ar, seg + 1] = b1
    B[ar, seg + 2] = b2
    B[ar, seg + 3] = b3
    return B


def _fit_ctrl(B: torch.Tensor, y: torch.Tensor, lam: float = 1e-3) -> torch.Tensor:
    """Nejmenší čtverce pro počáteční kontrolní body B-spline."""
    BtB = B.T @ B + lam * torch.eye(B.shape[1], dtype=B.dtype, device=B.device)
    return torch.linalg.solve(BtB, B.T @ y)


def solve_root_ls(kp_local: np.ndarray, uv_obs: np.ndarray, w_obs: np.ndarray,
                  f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                  pel_fallback: np.ndarray | None = None, lam_smooth: float = 1.5) -> np.ndarray:
    """Přesná 3×3 robustní (IRLS Huber) lineární soustava pro 3D pozici pánve (tx, ty, tz) v OpenCV kameře."""
    T, K, _ = kp_local.shape
    rx = (uv_obs[..., 0] - cx_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    ry = (uv_obs[..., 1] - cy_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    pel = np.zeros((T, 3), dtype=np.float32) if pel_fallback is None else np.asarray(pel_fallback, dtype=np.float32).copy()

    for t in range(T):
        w0 = np.asarray(w_obs[t], dtype=np.float64)
        if (w0 > 0).sum() < 4:
            if t > 0:
                pel[t] = pel[t - 1]
            continue
        px, py, pz = kp_local[t, :, 0], kp_local[t, :, 1], kp_local[t, :, 2]
        w = w0.copy()
        sol = pel[t].astype(np.float64)
        for _ in range(3):
            sw = np.sqrt(np.maximum(w, 0.0))
            A = np.zeros((2 * K, 3), dtype=np.float64)
            rhs = np.zeros(2 * K, dtype=np.float64)
            A[:K, 0] = sw
            A[:K, 2] = -sw * rx[t]
            rhs[:K] = sw * (rx[t] * pz - px)
            A[K:, 1] = sw
            A[K:, 2] = -sw * ry[t]
            rhs[K:] = sw * (ry[t] * pz - py)
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            sol[2] = max(sol[2], 0.35)
            z_i = np.maximum(pz + sol[2], 0.1)
            err = np.hypot((px + sol[0]) / z_i - rx[t], (py + sol[1]) / z_i - ry[t])
            # Huber práh škálovaný výškou postavy v radiánech (~3 % výšky), aby fungoval i na teleobjektivech
            hpx_t = float(np.ptp(uv_obs[t, w0 > 0, 1])) if (w0 > 0).sum() >= 2 else 200.0
            delta = 0.03 * max(hpx_t, 50.0) / max(float(f_t[t]), 1.0)
            w = w0 * np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-6))
        pel[t] = sol.astype(np.float32)

    if lam_smooth > 0 and T >= 3:
        pel = _smooth_1d_tridiag(pel, lam_smooth)
        pel[:, 2] = np.maximum(pel[:, 2], 0.35)
    return pel


def _morph_clean(mask: np.ndarray, min_run: int = 4, max_gap: int = 6) -> np.ndarray:
    m = mask.astype(bool).copy()
    T = len(m)
    if T < 3:
        return m
    i = 0
    while i < T:
        if not m[i]:
            j = i
            while j < T and not m[j]:
                j += 1
            if i > 0 and j < T and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < T:
        if m[i]:
            j = i
            while j < T and m[j]:
                j += 1
            if (j - i) < min_run:
                m[i:j] = False
            i = j
        else:
            i += 1
    return m


def _normalize_floor_n(floor_n: np.ndarray | None) -> np.ndarray:
    """Normalizuje jednotkový vektor 'nahoru' podlahy v OpenCV souřadnicích kamery (výchozí [0, -1, 0])."""
    if floor_n is None:
        return np.array([0.0, -1.0, 0.0], dtype=np.float32)
    n = np.asarray(floor_n, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-6:
        return np.array([0.0, -1.0, 0.0], dtype=np.float32)
    return (n / norm).astype(np.float32)


def _vertical_balance_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    floor_n_t: torch.Tensor,
    w_bal: torch.Tensor | None = None,
    deadzone_m: float = 0.04,
) -> torch.Tensor:
    """Vertikální rovnováha: projekce těžiště (CoM) podél `floor_n_t` na rovinu podlahy nad oporu chodidel.

    Penalizuje odchylku těžiště od středu opory chodidel přesahující `deadzone_m` (výchozí 4 cm).
    """
    req_com = ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "head_top", "knee_l", "knee_r")
    if any(k not in ix for k in req_com):
        return kp3.new_zeros(())
    if all(k in ix for k in ("heel_l", "heel_r", "toe_l", "toe_r")):
        foot_mid = 0.25 * (
            kp3[:, ix["heel_l"]] + kp3[:, ix["heel_r"]]
            + kp3[:, ix["toe_l"]] + kp3[:, ix["toe_r"]]
        )
    elif "ankle_l" in ix and "ankle_r" in ix:
        foot_mid = 0.5 * (kp3[:, ix["ankle_l"]] + kp3[:, ix["ankle_r"]])
    else:
        return kp3.new_zeros(())

    com = (
        0.17 * kp3[:, ix["hip_l"]] + 0.17 * kp3[:, ix["hip_r"]]
        + 0.17 * kp3[:, ix["shoulder_l"]] + 0.17 * kp3[:, ix["shoulder_r"]]
        + 0.08 * kp3[:, ix["head_top"]]
        + 0.12 * kp3[:, ix["knee_l"]] + 0.12 * kp3[:, ix["knee_r"]]
    )
    diff = com - foot_mid  # (T, 3)
    diff_n = (diff * floor_n_t[None, :]).sum(dim=-1, keepdim=True)
    diff_horiz = diff - diff_n * floor_n_t[None, :]
    dist_horiz = torch.sqrt((diff_horiz * diff_horiz).sum(dim=-1) + 1e-8)
    excess = torch.relu(dist_horiz - float(deadzone_m))
    if w_bal is not None:
        return (w_bal * excess.pow(2)).sum() / w_bal.sum().clamp(min=1.0)
    return excess.pow(2).mean()


def _posture_prior_losses(
    q: torch.Tensor,
    kin: Kin,
    standing_t: torch.Tensor | None = None,
    kp3: torch.Tensor | None = None,
    ix: dict[str, int] | None = None,
    fn_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anatomické posturální priory: (hip_hyperextension, relaxed_arm, torso_twist)."""
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    zero = q.new_zeros(())

    # 1) Stojící hyperextenze kyčle (záklon < -4° při téměř propnutém koleni < 20°)
    l_hip = zero
    w_stand = (0.5 + 0.5 * standing_t) if standing_t is not None else None
    ws = standing_t if standing_t is not None else torch.ones(len(q), dtype=q.dtype, device=q.device)
    for s in ("l", "r"):
        ihf, ikf = dix.get(f"hip_flexion_{s}"), dix.get(f"knee_flexion_{s}")
        if ihf is not None and ikf is not None:
            straight_w = torch.clamp(1.0 - torch.relu(q[:, ikf]) / math.radians(20.0), 0.0, 1.0)
            hyp = torch.relu(-q[:, ihf] - math.radians(4.0))
            term = straight_w * hyp.pow(2)
            if w_stand is not None:
                term = term * w_stand
            l_hip = l_hip + term.mean()

    # 2) Prior uvolněných paží jen pro skutečně svisle spuštěné paže (drop > 18 cm, dffbf4c) bez boje s gesty
    l_arm = zero
    for s in ("l", "r"):
        ief = dix.get(f"elbow_flexion_{s}")
        isf = dix.get(f"shoulder_flexion_{s}")
        ipr = dix.get(f"sternoclavicular_protraction_{s}")
        if kp3 is not None and ix is not None and fn_t is not None and f"elbow_{s}" in ix and f"wrist_{s}" in ix:
            drop = ((kp3[:, ix[f"elbow_{s}"]] - kp3[:, ix[f"wrist_{s}"]]) * fn_t[None, :]).sum(dim=-1)
            w_hang = torch.sigmoid(15.0 * (drop - 0.18)) * ws
            if ief is not None:
                l_arm = l_arm + (w_hang * torch.relu(q[:, ief] - math.radians(15.0)).pow(2)).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * (w_hang * torch.relu(q[:, isf] - math.radians(15.0)).pow(2)).mean()
        else:
            if ief is not None:
                l_arm = l_arm + torch.relu(q[:, ief] - math.radians(15.0)).pow(2).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * torch.relu(q[:, isf] - math.radians(15.0)).pow(2).mean()
        if ipr is not None:
            l_arm = l_arm + 1.5 * (ws * torch.relu(q[:, ipr].abs() - math.radians(6.0)).pow(2)).mean()

    # 3) Penalizace nadměrného celkového zkroucení trupu (|lumbar_twist + thoracic_twist| > 15°)
    l_twist = zero
    ilt, itt = dix.get("lumbar_twist"), dix.get("thoracic_twist")
    if ilt is not None and itt is not None:
        tot_tw = q[:, ilt] + q[:, itt]
        l_twist = torch.relu(tot_tw.abs() - math.radians(15.0)).pow(2).mean()

    return l_hip, l_arm, l_twist


def _detect_foot_anchors(
    X0: np.ndarray,
    ix: dict[str, int],
    fps: float,
    contact_prob: np.ndarray | None = None,
    floor_n: np.ndarray | None = None,
    lock_standing_horiz: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detekce opory chodidel podél `floor_n` (světové nahoru v OpenCV kameře) s hysterezí.

    Vrací `(target_xyz, w_horiz_pos, w_up, w_vel, standing)` v pořadí `(heel_l, heel_r, toe_l, toe_r)`.
    Pro stojící snímky s `lock_standing_horiz=False` nepřibíjí chodidla horizontálně k surovému `X0`,
    ale ukotví jejich výšku k podlaze a rychlost prokluzu, aby se chodidla mohla srovnat pod těžiště.
    """
    T = len(X0)
    fn = _normalize_floor_n(floor_n)
    fnames = ("heel_l", "heel_r", "toe_l", "toe_r")
    F = X0[:, [ix[n] for n in fnames]]
    pel = 0.5 * (X0[:, ix["hip_l"]] + X0[:, ix["hip_r"]])

    vp = np.zeros(T, dtype=np.float32)
    if T > 1:
        vp[1:] = np.linalg.norm(np.diff(pel, axis=0), axis=-1) * fps
        vp[0] = vp[1]
    k = min(7, T)
    vps = np.convolve(vp, np.ones(k) / k, mode="same")
    standing = _morph_clean(vps < 0.18, min_run=5, max_gap=5)

    # Výška podél světového "nahoru" `fn` (vyšší bod = větší h) a horizontální složka kolmá k `fn`
    F_h = np.einsum("tfi,i->tf", F, fn)  # (T, 4)
    F_horiz = F - F_h[..., None] * fn[None, None, :]  # (T, 4, 3)

    vf = np.zeros((T, 4), dtype=np.float32)
    if T > 1:
        vf[1:] = np.linalg.norm(np.diff(F_horiz, axis=0), axis=-1) * fps
        vf[0] = vf[1]
    if T >= 3:
        for j in range(4):
            vf[:, j] = np.convolve(vf[:, j], np.ones(3) / 3, mode="same")

    h_ground = float(np.percentile(F_h.min(axis=1), 5))
    target = F.copy()
    w_xz = np.zeros((T, 4), dtype=np.float32)
    w_y = np.zeros((T, 4), dtype=np.float32)
    w_vel = np.zeros((T, 4), dtype=np.float32)

    for side_idx in ((0, 2), (1, 3)):
        f_h = np.minimum(F_h[:, side_idx[0]], F_h[:, side_idx[1]])
        f_v = np.minimum(vf[:, side_idx[0]], vf[:, side_idx[1]])
        above_g = f_h - h_ground
        near_g = above_g < 0.075
        raw_c = (standing & near_g) | ((~standing) & (above_g < 0.055) & (f_v < 0.45))
        if contact_prob is not None and len(contact_prob) == T:
            p_side = np.maximum(contact_prob[:, side_idx[0]], contact_prob[:, side_idx[1]])
            raw_c = raw_c | ((~standing) & (p_side > 0.65) & (above_g < 0.07) & (f_v < 0.55))
        c_mask = _morph_clean(raw_c, min_run=4, max_gap=6)

        i = 0
        while i < T:
            if not c_mask[i]:
                i += 1
                continue
            j = i
            while j < T and c_mask[j]:
                j += 1
            seg_stand = bool(standing[i:j].mean() >= 0.5)
            for fi in side_idx:
                seg_h = F_h[i:j, fi]
                seg_horiz = F_horiz[i:j, fi]
                h_med = float(np.median(seg_h))
                h_anch = h_ground if abs(h_med - h_ground) < 0.06 else h_med
                w_vel[i:j, fi] = 1.0
                if seg_stand and not lock_standing_horiz:
                    # Fáze 1 ve stoje: kotva výšky k rovině podlahy s mírnou vahou, horizontálně volné pro srovnání pod CoM
                    target[i:j, fi] = seg_horiz + h_anch * fn[None, :]
                    w_y[i:j, fi] = 0.5
                    w_xz[i:j, fi] = 0.0
                else:
                    w_y[i:j, fi] = 1.0
                    horiz_med = np.median(seg_horiz, axis=0)
                    spread = float(np.percentile(np.linalg.norm(seg_horiz - horiz_med, axis=-1), 90))
                    if spread < 0.09:
                        target[i:j, fi] = horiz_med[None, :] + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.5 if seg_stand else 1.0
                    else:
                        sm_h = _smooth_1d_tridiag(seg_horiz, lam=30.0)
                        target[i:j, fi] = sm_h + h_anch * fn[None, :]
                        w_xz[i:j, fi] = 0.4 if seg_stand else 0.6
            i = j

    return target, w_xz, w_y, w_vel, standing


def _standing_floor_weight(
    kp3_np: np.ndarray,
    q_np: np.ndarray,
    ix: dict[str, int],
    dof_ix: dict[str, int],
    floor_n: np.ndarray | None = None,
    kind: str = "",
) -> float:
    """Určí váhu podlahy a stojící olovnice ∈ [0.05, 1.0]: 1.0 pro stání/chůzi, 0.05–0.15 pro sed, kladinu či akrobacii."""
    k_low = (kind or "").lower()
    if any(tok in k_low for tok in ("sit", "acro", "beam", "gym", "lie", "floor", "jump")):
        return 0.05
    if len(kp3_np) == 0:
        return 1.0
    up = _normalize_floor_n(floor_n)
    w = 1.0
    if "hip_flexion_l" in dof_ix and "hip_flexion_r" in dof_ix:
        hf = np.maximum(q_np[:, dof_ix["hip_flexion_l"]], q_np[:, dof_ix["hip_flexion_r"]])
        if float(np.median(hf)) > math.radians(55.0):
            w = min(w, 0.10)
    f_cols = [ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r") if n in ix]
    if f_cols and "hip_l" in ix and "hip_r" in ix:
        pel = 0.5 * (kp3_np[:, ix["hip_l"]] + kp3_np[:, ix["hip_r"]])
        feet_h = (kp3_np[:, f_cols] @ up).min(axis=-1)
        pel_h = pel @ up
        if float(np.median(pel_h - feet_h)) < 0.62:
            w = min(w, 0.10)
        if float(np.std(feet_h)) > 0.18:
            w = min(w, 0.15)
        if "head_top" in ix:
            hd_h = kp3_np[:, ix["head_top"]] @ up
            if float(np.percentile(hd_h - pel_h, 10)) < 0.15:
                w = min(w, 0.05)
    return float(w)


def _torso_twist_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    fn_t: torch.Tensor,
    deadzone_deg: float = 10.0,
) -> torch.Tensor:
    """Půdorysné srovnání ramen vůči pánvi kolem `fn_t` (z ithaca-avatar4 6eb7f35):
    mrtvá zóna ±10° pro přirozenou chůzi; přetrvávající zkroucení v klouzavém okně 15 snímků dostává až 5× trest.
    """
    if not all(k in ix for k in ("shoulder_l", "shoulder_r", "hip_l", "hip_r")):
        return kp3.new_zeros(())
    sh = kp3[:, ix["shoulder_l"]] - kp3[:, ix["shoulder_r"]]
    hp = kp3[:, ix["hip_l"]] - kp3[:, ix["hip_r"]]
    sh_h = sh - (sh * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    hp_h = hp - (hp * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    cr = torch.cross(hp_h, sh_h, dim=-1)
    sin_a = (cr * fn_t[None, :]).sum(dim=-1)
    cos_a = (hp_h * sh_h).sum(dim=-1)
    ang = torch.atan2(sin_a, cos_a + 1e-8).abs()
    ex = torch.relu(ang - math.radians(deadzone_deg))
    if len(ex) >= 5:
        k = min(15, len(ex))
        pad = k // 2
        ex_pad = torch.nn.functional.pad(ex[None, None, :], (pad, k - 1 - pad), mode="replicate")
        pers = torch.nn.functional.avg_pool1d(ex_pad, kernel_size=k, stride=1)[0, 0]
        mult = 1.0 + 4.0 * torch.clamp(pers / math.radians(15.0), 0.0, 1.0)
        return (mult * ex.pow(2)).mean()
    return ex.pow(2).mean()


def refine_segment(q_nn: np.ndarray, R_nn: np.ndarray, pel_nn: np.ndarray, bone: np.ndarray,
                   uv_obs: np.ndarray, w_obs: np.ndarray,
                   f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray,
                   kin: Kin, fps: float = 30.0, contact_prob: np.ndarray | None = None,
                   steps: int = 50, H: float = 1.70,
                   floor_n: np.ndarray | None = None,
                   max_tilt_rate_deg_s: float = 20.0,
                   kind: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dvoufázové IK doladění výstupu fit-net nad segmentem → `(q_ref, R_ref, pel_ref)` v OpenCV kameře."""
    T = len(q_nn)
    if T < 2:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), np.asarray(pel_nn, np.float32)

    ix = {n: i for i, n in enumerate(kin.kp_names)}
    dof_ix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    dev = kin.offset.device
    fn_np = _normalize_floor_n(floor_n)
    fn_t = torch.as_tensor(fn_np, dtype=torch.float32, device=dev)

    qt0 = torch.as_tensor(q_nn, dtype=torch.float32, device=dev)
    # Jemné geodetické předvyhlazení R_nn (lam=5, iters=2 z ithaca-avatar4 f46374d): odstraní 1-2snímkové skoky bez rozmazání otoček
    R_sm_np = _smooth_R_geodesic(R_nn, lam=5.0, iters=2)
    Rt0 = torch.as_tensor(R_sm_np, dtype=torch.float32, device=dev)
    bt = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
    Hh = torch.full((T,), H, dtype=torch.float32, device=dev)
    off0 = kin.offset[0] * H

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(Rt0, torch.zeros(T, 3, device=dev), qt0, Hh, bt)
        kp_loc0 = (kin.keypoints(Rw0, Pw0, sf0, Hh) - Pw0[:, :1]).cpu().numpy()

    pel_ls = solve_root_ls(kp_loc0, uv_obs, w_obs, f_t, cx_t, cy_t, pel_fallback=pel_nn, lam_smooth=1.5)
    X0 = kp_loc0 + pel_ls[:, None, :]
    floor_w = _standing_floor_weight(X0, q_nn, ix, dof_ix, floor_n=fn_np, kind=kind)
    f_tgt_np, w_xz_np, w_y_np, w_vel_np, standing_np = _detect_foot_anchors(
        X0, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=False
    )
    if steps <= 0:
        return np.asarray(q_nn, np.float32), np.asarray(R_nn, np.float32), pel_ls

    # Dvourychlostní kubická C² B-spline parametrizace (z ithaca-avatar4 dffbf4c/d0bc98c):
    # stride=3 pro nohy I paže (plný krok + přesná 2D poloha předloktí), stride=5 pro trup, hlavu, rotaci a pánev
    only_leg_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_"))]
    leg_idx = [i for i, d_ in enumerate(kin.t.dofs)
               if d_.name.startswith(("hip_", "knee_", "ankle_", "shoulder_", "elbow_", "forearm_"))]
    leg_set = set(leg_idx)
    up_idx = [i for i in range(qt0.shape[1]) if i not in leg_set]
    B_lo = _bspline_basis(T, stride=5, device=dev)
    B_hi = _bspline_basis(T, stride=3, device=dev)
    q_up_ctrl = _fit_ctrl(B_lo, qt0[:, up_idx]).detach().requires_grad_(True)
    q_leg_ctrl = _fit_ctrl(B_hi, qt0[:, leg_idx]).detach().requires_grad_(True)
    drot_ctrl = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, device=dev, requires_grad=True)
    pel_ls_t = torch.as_tensor(pel_ls, dtype=torch.float32, device=dev)
    pel_ctrl = _fit_ctrl(B_lo, pel_ls_t).detach().requires_grad_(True)

    uv_t = torch.as_tensor(uv_obs, dtype=torch.float32, device=dev)
    w_t = torch.as_tensor(w_obs, dtype=torch.float32, device=dev)
    fa = torch.as_tensor(f_t, dtype=torch.float32, device=dev)[:, None]
    ca = torch.as_tensor(cx_t, dtype=torch.float32, device=dev)[:, None]
    da = torch.as_tensor(cy_t, dtype=torch.float32, device=dev)[:, None]

    ys = np.where(w_obs > 0, uv_obs[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx_arr = np.full(T, np.nan, dtype=np.float64)
    if has_y.any():
        hpx_arr[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)
    hpx_med = float(np.nanmedian(hpx_arr)) if np.isfinite(hpx_arr).any() else 200.0
    hpx_arr = np.where(np.isfinite(hpx_arr) & (hpx_arr > 20.0), hpx_arr, max(hpx_med, 50.0))
    hpx_t = torch.as_tensor(hpx_arr, dtype=torch.float32, device=dev)[:, None]

    f_idx = torch.tensor([ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r")], device=dev)
    f_tgt = torch.as_tensor(f_tgt_np, dtype=torch.float32, device=dev)
    w_xz = torch.as_tensor(w_xz_np, dtype=torch.float32, device=dev)
    w_y = torch.as_tensor(w_y_np, dtype=torch.float32, device=dev)
    w_vel = torch.as_tensor(w_vel_np, dtype=torch.float32, device=dev)
    standing_t = torch.as_tensor(standing_np.astype(np.float32), dtype=torch.float32, device=dev)
    both_stance = ((w_y[:, 0] + w_y[:, 2]) > 0) & ((w_y[:, 1] + w_y[:, 3]) > 0)
    w_bal = torch.maximum(standing_t, 0.35 * both_stance.to(torch.float32))

    w_t_eff = w_t.clone()
    # Zvýšená váha spolehlivých koncových kloubů (lokty 1.6x, zápěstí 2.0x z ithaca-avatar4 f46374d)
    limb_boost = {
        "wrist_l": 2.0, "wrist_r": 2.0, "elbow_l": 1.6, "elbow_r": 1.6,
        "ankle_l": 1.6, "ankle_r": 1.6, "knee_l": 1.45, "knee_r": 1.45,
        "nose": 1.4, "shoulder_l": 1.3, "shoulder_r": 1.3,
    }
    for kname, mult in limb_boost.items():
        if kname in ix:
            ia_ = ix[kname]
            w_t_eff[:, ia_] = torch.where(w_t[:, ia_] > 0.35, w_t_eff[:, ia_] * float(mult), w_t_eff[:, ia_])
    if floor_w > 0.2:
        for fi_loc, fn_ in enumerate(("heel_l", "heel_r", "toe_l", "toe_r")):
            w_t_eff[:, ix[fn_]] = w_t_eff[:, ix[fn_]] * (1.0 - 0.85 * floor_w * w_xz[:, fi_loc])
        w_t_eff[:, ix["ankle_l"]] = w_t_eff[:, ix["ankle_l"]] * (1.0 - 0.65 * floor_w * torch.maximum(w_xz[:, 0], w_xz[:, 2]))
        w_t_eff[:, ix["ankle_r"]] = w_t_eff[:, ix["ankle_r"]] * (1.0 - 0.65 * floor_w * torch.maximum(w_xz[:, 1], w_xz[:, 3]))

    ih_l, ih_r = ix["hip_l"], ix["hip_r"]
    is_l, is_r = ix["shoulder_l"], ix["shoulder_r"]
    wo = (uv_t[:, ih_l, 0] - uv_t[:, ih_r, 0]) + (uv_t[:, is_l, 0] - uv_t[:, is_r, 0])
    cs = torch.minimum(torch.minimum(w_t[:, ih_l], w_t[:, ih_r]), torch.minimum(w_t[:, is_l], w_t[:, is_r]))
    side_mask = (cs > 0.4) & (wo.abs() > 0.08 * hpx_t[:, 0])
    side_sign = torch.sign(wo)
    yaw_lim_rad_s = math.radians(260.0)

    def _yaw_rate_t(P, ia, ib):
        d = P[:, ib] - P[:, ia]
        d_h = d - (d * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
        # Úhlová rychlost v rovině kolmé na `fn_t`
        cr = torch.cross(d_h[:-1], d_h[1:], dim=-1)
        sin_a = (cr * fn_t[None, :]).sum(dim=-1)
        cos_a = (d_h[:-1] * d_h[1:]).sum(dim=-1)
        return torch.atan2(sin_a, cos_a + 1e-8).abs() * fps

    def _foot_err_decomp(diff_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rozklad rozdílu `(..., 3)` na horizontální (kolmé k `fn_t`) a vertikální (podél `fn_t`) čtverec."""
        up_comp = (diff_xyz * fn_t).sum(dim=-1)
        horiz_vec = diff_xyz - up_comp.unsqueeze(-1) * fn_t
        return (horiz_vec * horiz_vec).sum(dim=-1), up_comp * up_comp

    opt = torch.optim.Adam([
        {"params": [q_up_ctrl, q_leg_ctrl], "lr": 0.045},
        {"params": [drot_ctrl], "lr": 0.025},
        {"params": [pel_ctrl], "lr": 0.025},
    ])

    for st in range(steps):
        scale = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, steps - 1)))
        for pg, base_lr in zip(opt.param_groups, (0.045, 0.025, 0.025)):
            pg["lr"] = base_lr * scale

        q = torch.empty((T, qt0.shape[1]), dtype=torch.float32, device=dev)
        q[:, up_idx] = B_lo @ q_up_ctrl
        q[:, leg_idx] = B_hi @ q_leg_ctrl
        d_rot = B_lo @ drot_ctrl
        pel = B_lo @ pel_ctrl

        R = Rt0 @ rotvec_to_R(d_rot)
        Rw, Pw, sf = kin.fk(R, pel - (R @ off0), q, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)

        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([fa * kp3[..., 0] / z_c + ca, fa * kp3[..., 1] / z_c + da], -1)
        d2 = (uv - uv_t).norm(dim=-1) / hpx_t
        h2 = torch.where(d2 < 0.015, 0.5 * d2 * d2 / 0.015, d2 - 0.0075)
        L_2d_frame = (w_t_eff * h2).sum(dim=-1) / w_t_eff.sum(dim=-1).clamp(min=1.0)
        L_2d = exp_frame_aggregate(L_2d_frame)
        L_anc = 0.05 * (q - qt0).pow(2).mean() + 0.35 * d_rot.pow(2).mean() + 0.60 * (pel - pel_ls_t).pow(2).mean()

        F_cur = kp3[:, f_idx]
        ehoriz, eup = _foot_err_decomp(F_cur - f_tgt)
        L_foot = (
            12.0 * (w_xz * ehoriz).sum() / w_xz.sum().clamp(min=1.0)
            + 20.0 * (w_y * eup).sum() / w_y.sum().clamp(min=1.0)
        )
        if T > 1:
            w_vel_m = torch.minimum(w_vel[1:], w_vel[:-1])
            w_y_m = torch.minimum(w_y[1:], w_y[:-1])
            vhoriz, vup = _foot_err_decomp((F_cur[1:] - F_cur[:-1]) * fps)
            L_foot = L_foot + (
                4.0 * (w_vel_m * vhoriz).sum() / w_vel_m.sum().clamp(min=1.0)
                + 6.0 * (w_y_m * vup).sum() / w_y_m.sum().clamp(min=1.0)
            )

        R_rel = R[:-1].transpose(-1, -2) @ R[1:]
        tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
        ang_s = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * fps
        L_rot = (torch.relu(ang_s - yaw_lim_rad_s).pow(2).mean()
                 + torch.relu(_yaw_rate_t(kp3, ih_r, ih_l) - yaw_lim_rad_s).pow(2).mean()
                 + torch.relu(_yaw_rate_t(kp3, is_r, is_l) - yaw_lim_rad_s).pow(2).mean()) * 2.5
        if T > 2:
            L_rot = L_rot + (R_rel[1:] - R_rel[:-1]).pow(2).mean() * 10.0

        L_sm = torch.tensor(0.0, device=dev)
        if T > 2:
            qa = q[2:] - 2.0 * q[1:-1] + q[:-2]
            pa = pel[2:] - 2.0 * pel[1:-1] + pel[:-2]
            L_sm = 1.2 * qa.pow(2).mean() + 18.0 * pa.pow(2).mean()

        L_side = torch.tensor(0.0, device=dev)
        if side_mask.any():
            wp = (uv[:, ih_l, 0] - uv[:, ih_r, 0]) + (uv[:, is_l, 0] - uv[:, is_r, 0])
            L_side = torch.relu(0.02 - side_sign[side_mask] * wp[side_mask] / hpx_t[side_mask, 0]).mean()

        L_bal = _vertical_balance_loss(kp3, ix, fn_t, w_bal=w_bal, deadzone_m=0.04)
        L_hip_hyp, L_arm, L_twist_q = _posture_prior_losses(q, kin, standing_t=standing_t, kp3=kp3, ix=ix, fn_t=fn_t)
        L_twist_plan = _torso_twist_loss(kp3, ix, fn_t, deadzone_deg=10.0)
        L_instab = weighted_wrist_instability_loss_torch(kp3, kin.kp_names, floor_n=fn_t, height=float(H), fps=fps)
        # Omezovač rychlosti náklonu trupu (<= max_tilt_rate_deg_s °/s) — na 3D ose trupu i přímo na páteři
        L_tilt_rate = torch.tensor(0.0, device=dev)
        if T > 1 and max_tilt_rate_deg_s > 0.0:
            t_vec = 0.5 * (kp3[:, is_l] + kp3[:, is_r]) - 0.5 * (kp3[:, ih_l] + kp3[:, ih_r])
            t_h = t_vec - (t_vec * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
            L_torso = max(0.30 * float(H), 0.35)
            tilt_rate = (t_h[1:] - t_h[:-1]).norm(dim=-1) * (float(fps) / L_torso)
            lim_rad_s = math.radians(max(2.0, float(max_tilt_rate_deg_s)))
            L_tilt_rate = 30.0 * torch.relu(tilt_rate - lim_rad_s).pow(2).mean() + 0.8 * tilt_rate.pow(2).mean()
            spine_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name in ("lumbar_bend", "lumbar_flexion", "thoracic_bend", "thoracic_flexion")]
            if spine_idx:
                sp_rate = (q[1:, spine_idx] - q[:-1, spine_idx]).abs() * float(fps)
                L_tilt_rate = L_tilt_rate + 35.0 * torch.relu(sp_rate - lim_rad_s).pow(2).mean()
        L_posture = floor_w * (8.0 * L_bal + 6.0 * L_hip_hyp + 0.35 * L_arm + 4.5 * L_instab + 3.0 * L_twist_q + 2.5 * L_twist_plan) + L_tilt_rate

        L_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(H))
        L_rom = (torch.relu(kin.rom_lo - q) + torch.relu(q - kin.rom_hi)).pow(2).mean()
        loss = 22.0 * L_2d + L_anc + floor_w * L_foot + L_rot + L_sm + 1.5 * L_side + L_posture + 3.0 * L_coll + 6.0 * L_rom
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q_up_ctrl, q_leg_ctrl, drot_ctrl, pel_ctrl], 1.0)
        opt.step()

    with torch.no_grad():
        q = torch.empty((T, qt0.shape[1]), dtype=torch.float32, device=dev)
        q[:, up_idx] = B_lo @ q_up_ctrl
        q[:, leg_idx] = B_hi @ q_leg_ctrl
        d_rot = B_lo @ drot_ctrl
        pel = B_lo @ pel_ctrl

    # Fáze 2: foot-lock polish jen na dolních končetinách (only_leg_idx: hip/knee/ankle) + omezený B-spline posun pánve (d0bc98c)
    if only_leg_idx and steps >= 20:
        with torch.no_grad():
            R_fix = (Rt0 @ rotvec_to_R(d_rot)).detach()
            q_fix = q.clamp(kin.rom_lo, kin.rom_hi).detach()
            pel_fix = pel.detach()
            Rw1, Pw1, sf1 = kin.fk(R_fix, pel_fix - (R_fix @ off0), q_fix, Hh, bt)
            X1 = kin.keypoints(Rw1, Pw1, sf1, Hh).cpu().numpy()
        f_tgt2_np, w_xz2_np, w_y2_np, w_vel2_np, stand2_np = _detect_foot_anchors(
            X1, ix, fps, contact_prob=contact_prob, floor_n=fn_np, lock_standing_horiz=True
        )
        if (w_xz2_np.sum() > 0) or (w_y2_np.sum() > 0):
            f_tgt2 = torch.as_tensor(f_tgt2_np, dtype=torch.float32, device=dev)
            w_xz2 = torch.as_tensor(w_xz2_np, dtype=torch.float32, device=dev)
            w_y2 = torch.as_tensor(w_y2_np, dtype=torch.float32, device=dev)
            w_vel2 = torch.as_tensor(w_vel2_np, dtype=torch.float32, device=dev)
            stand2_t = torch.as_tensor(stand2_np.astype(np.float32), dtype=torch.float32, device=dev)
            both2 = ((w_y2[:, 0] + w_y2[:, 2]) > 0) & ((w_y2[:, 1] + w_y2[:, 3]) > 0)
            w_bal2 = torch.maximum(stand2_t, 0.35 * both2.to(torch.float32))
            w_vel2_m = torch.minimum(w_vel2[1:], w_vel2[:-1])
            w_y2_m = torch.minimum(w_y2[1:], w_y2[:-1])

            q_leg_ctrl2 = _fit_ctrl(B_hi, q_fix[:, only_leg_idx]).detach().requires_grad_(True)
            dpel_ctrl2 = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, device=dev, requires_grad=True)
            n_pol = max(30, steps)
            opt2 = torch.optim.Adam([{"params": [q_leg_ctrl2], "lr": 0.01}, {"params": [dpel_ctrl2], "lr": 0.005}])
            for sp_ in range(n_pol):
                sc_ = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * sp_ / max(1, n_pol - 1)))
                opt2.param_groups[0]["lr"] = 0.01 * sc_
                opt2.param_groups[1]["lr"] = 0.005 * sc_
                q_leg = B_hi @ q_leg_ctrl2
                dpel_raw = B_lo @ dpel_ctrl2
                # Clamp dpel XZ ±3 cm, Y ±6 cm (d0bc98c: brání horizontálnímu ujíždění pánve při boční chůzi!)
                dpel = torch.stack([
                    dpel_raw[:, 0].clamp(-0.03, 0.03),
                    dpel_raw[:, 1].clamp(-0.06, 0.06),
                    dpel_raw[:, 2].clamp(-0.03, 0.03),
                ], dim=-1)
                q_cur = q_fix.clone()
                q_cur[:, only_leg_idx] = q_leg
                pel_cur = pel_fix + dpel
                Rw2, Pw2, sf2 = kin.fk(R_fix, pel_cur - (R_fix @ off0), q_cur, Hh, bt)
                kp3_2 = kin.keypoints(Rw2, Pw2, sf2, Hh)
                Fc = kp3_2[:, f_idx]
                z2 = kp3_2[..., 2].clamp(min=0.1)
                uv2 = torch.stack([fa * kp3_2[..., 0] / z2 + ca, fa * kp3_2[..., 1] / z2 + da], -1)
                d2_2 = (uv2 - uv_t).norm(dim=-1) / hpx_t
                h2_2 = torch.where(d2_2 < 0.02, 0.5 * d2_2 * d2_2 / 0.02, d2_2 - 0.01)
                L_2d_2 = (w_t_eff * h2_2).sum() / w_t_eff.sum().clamp(min=1.0)
                ehoriz2, eup2 = _foot_err_decomp(Fc - f_tgt2)
                Lf = (
                    12.0 * (w_xz2 * ehoriz2).sum() / w_xz2.sum().clamp(min=1.0)
                    + 28.0 * (w_y2 * eup2).sum() / w_y2.sum().clamp(min=1.0)
                )
                if T > 1:
                    vhoriz2, vup2 = _foot_err_decomp((Fc[1:] - Fc[:-1]) * fps)
                    Lf = Lf + (
                        8.0 * (w_vel2_m * vhoriz2).sum() / w_vel2_m.sum().clamp(min=1.0)
                        + 10.0 * (w_y2_m * vup2).sum() / w_y2_m.sum().clamp(min=1.0)
                    )
                L_bal2 = _vertical_balance_loss(kp3_2, ix, fn_t, w_bal=w_bal2, deadzone_m=0.04)
                L_hip2, _, _ = _posture_prior_losses(q_cur, kin, standing_t=stand2_t)
                # Tvrdé přisazení nejnižšího bodu chodidel k podlaze UVNITŘ fáze 2 (přes kolena/kyčle/kotníky, bez rozhození 2D paží!)
                L_fl2 = kp3_2.new_zeros(())
                if floor_w > 0.5:
                    fh_min2 = (Fc * fn_t[None, None, :]).sum(dim=-1).amin(dim=-1)
                    h_gnd2 = torch.quantile(fh_min2.detach(), 0.08)
                    L_fl2 = 45.0 * (fh_min2 - h_gnd2).pow(2).mean()
                L_keep = 0.08 * (q_leg - q_fix[:, only_leg_idx]).pow(2).mean() + 0.6 * dpel.pow(2).mean()
                L_rom2 = (torch.relu(kin.rom_lo[only_leg_idx] - q_leg) + torch.relu(q_leg - kin.rom_hi[only_leg_idx])).pow(2).mean() * 10.0
                L_sm2 = (q_leg[2:] - 2.0 * q_leg[1:-1] + q_leg[:-2]).pow(2).mean() * 1.5 if T > 2 else 0.0
                loss2 = 12.0 * L_2d_2 + Lf + L_fl2 + 6.0 * L_bal2 + 4.0 * L_hip2 + L_keep + L_rom2 + L_sm2
                if not torch.isfinite(loss2):
                    break
                opt2.zero_grad()
                loss2.backward()
                torch.nn.utils.clip_grad_norm_([q_leg_ctrl2, dpel_ctrl2], 1.0)
                opt2.step()
            with torch.no_grad():
                q_leg_f = B_hi @ q_leg_ctrl2
                dpel_f = B_lo @ dpel_ctrl2
                dpel_f = torch.stack([
                    dpel_f[:, 0].clamp(-0.03, 0.03),
                    dpel_f[:, 1].clamp(-0.06, 0.06),
                    dpel_f[:, 2].clamp(-0.03, 0.03),
                ], dim=-1)
                q_out = q_fix.clone()
                q_out[:, only_leg_idx] = q_leg_f.clamp(kin.rom_lo[only_leg_idx], kin.rom_hi[only_leg_idx])
                return q_out.cpu().numpy().astype(np.float32), R_fix.cpu().numpy().astype(np.float32), (pel_fix + dpel_f).cpu().numpy().astype(np.float32)

    with torch.no_grad():
        R_out = (Rt0 @ rotvec_to_R(d_rot)).cpu().numpy().astype(np.float32)
        q_out = q.clamp(kin.rom_lo, kin.rom_hi).cpu().numpy().astype(np.float32)
        pel_out = pel.cpu().numpy().astype(np.float32)
    return q_out, R_out, pel_out
