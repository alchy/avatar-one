"""Initial Pose Fit Ballooning: postupné nafukování avatara uvnitř obrysu (SDT) s kolizním únikem.

Klíčové principy:
1. Kotva těžiště: 2D projekce těžiště avatara (CoM) vychází z 2D těžiště siluety (outline).
2. Přísná bariéra vně obrysu (`L_out` >> `L_in`): maska/tělo avatara mimo obrys je vždy penalizováno.
3. Dvourychlostní homotopie `s in (0.45, 0.65, 0.85, 1.0)`: délka kostry `alpha_H: 0.75 -> 1.0`,
   obvody a poloměry kapslí `alpha_g: 0.35 -> 1.0` s offsetovanou SDT izolinií.
4. Lokalizace kolize -> únikový operátor (laterální abdukce, hloubkový posun, L/P permutace) jen na
   dotčené kinematické větvi (trup zmrazen) + kontrola stability a přísný zero-regression Accept Gate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from avatar_one.sdk.physics.capsules import (
    CAPSULE_SPECS,
    COLLISION_PAIRS,
    _ep_torch,
    _pair_tol_m,
    _resolve_capsule_indices,
    arm_torso_lateral_repulsion_torch,
    capsule_self_collision_np,
    segment_distance_torch,
)
from avatar_one.sdk.physics.contour_slices import (
    compute_signed_distance_field,
    part_and_slice_contour_loss_torch,
    skeleton_inside_margin_loss_torch,
    vertex_part_indices,
)
from avatar_one.sdk.nn.anchor_propagate import _eval_per_frame_loss
from avatar_one.sdk.nn.foot_turn_anchors import (
    apply_clamped_balloon_rotation,
    clamp_balloon_rotation as _clamp_balloon_rotation,
)
from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.nn.lr_flow_disambig import swap_limb_dofs


@dataclass
class BalloonConfig:
    scales: tuple[float, ...] = (0.45, 0.65, 0.85, 1.00)
    steps_per_stage: tuple[int, ...] = (10, 10, 12, 12)
    mesh_final_steps: int = 6
    max_escapes: int = 3
    pen_trigger_mm: float = 20.0
    out_trigger_pct: float = 2.0
    centroid_trigger_frac: float = 0.14
    max_rescue_frames: int = 3
    min_rescue_gap: int = 8
    max_yaw_jump_deg: float = 5.0
    yaw_blend_radius: int = 3
    offline_mode: bool = False


@dataclass
class BalloonFrameResult:
    accepted: bool
    reason: str
    q: np.ndarray
    R: np.ndarray
    pel: np.ndarray
    pen_before_mm: float
    pen_after_mm: float
    e2d_before: float
    e2d_after: float
    out_before: float
    out_after: float
    centroid_before: float
    centroid_after: float
    escape_used: bool
    elapsed_ms: float
    guards: dict[str, Any]


# Hierarchie tuhosti kapslí: 0=trup/hlava (zmrazeno), 1=nohy, 2=paže
_CAP_LEVEL: dict[str, int] = {
    "torso": 0, "head": 0,
    "thigh_l": 1, "thigh_r": 1, "shin_l": 1, "shin_r": 1,
    "upper_arm_l": 2, "upper_arm_r": 2, "forearm_l": 2, "forearm_r": 2,
}

_CAP_DOF_PREFIXES: dict[str, tuple[str, ...]] = {
    "upper_arm_l": ("shoulder_",),
    "upper_arm_r": ("shoulder_",),
    "forearm_l": ("shoulder_", "elbow_"),
    "forearm_r": ("shoulder_", "elbow_"),
    "thigh_l": ("hip_",),
    "thigh_r": ("hip_",),
    "shin_l": ("hip_", "knee_", "ankle_"),
    "shin_r": ("hip_", "knee_", "ankle_"),
}


def _capsule_branch_dofs(cap_name: str, kin: Kin) -> list[int]:
    """Namapuje kolizní kapsli na její kinematickou větev ze 40 DOF (trup/hlava zůstávají zmrazené)."""
    if _CAP_LEVEL.get(cap_name, 0) == 0:
        return []
    side = "_l" if cap_name.endswith("_l") else ("_r" if cap_name.endswith("_r") else "")
    pfxs = _CAP_DOF_PREFIXES.get(cap_name, ())
    return [i for i, d in enumerate(kin.t.dofs) if d.name.startswith(pfxs) and d.name.endswith(side)]


def _schedule_alphas(s: float) -> tuple[float, float]:
    """Dvourychlostní homotopie: délka kostry `alpha_H` doběhne do 1.0 při s=0.55, tloušťka `alpha_g` v s=1.0."""
    u = min(max(s / 0.55, 0.0), 1.0)
    smooth = u * u * (3.0 - 2.0 * u)
    alpha_H = 0.75 + 0.25 * smooth
    alpha_g = 0.35 + 0.65 * (max(s, 0.0) ** 0.85)
    return float(alpha_H), float(alpha_g)


def _compute_com_3d(kp3: torch.Tensor, ix: dict[str, int]) -> torch.Tensor:
    """Anatomické 3D těžiště avatara `(B, 3)` z klíčových bodů."""
    weights = (
        ("hip_l", 0.17), ("hip_r", 0.17),
        ("shoulder_l", 0.17), ("shoulder_r", 0.17),
        ("head_top", 0.08), ("knee_l", 0.12), ("knee_r", 0.12),
    )
    acc = torch.zeros_like(kp3[:, 0])
    w_tot = 0.0
    for nm, w in weights:
        k = ix.get(nm)
        if k is not None:
            acc = acc + w * kp3[:, k]
            w_tot += w
    return acc / max(w_tot, 1e-6) if w_tot > 0.0 else kp3.mean(dim=1)


def _scaled_capsule_collision(
    kp3: torch.Tensor,
    kp_names: list[str],
    height: float,
    alpha_r: float,
    skip_legs: bool = False,
) -> tuple[torch.Tensor, float, tuple[str, str] | None]:
    """Škálovaná kapslová kolize `(loss, max_pen_m, worst_pair)` s poloměrem `alpha_r * r_frac * H`."""
    caps_list, pairs_list = _resolve_capsule_indices(kp_names, height * alpha_r)
    total = kp3.new_zeros(())
    max_pen = 0.0
    worst_pair: tuple[str, str] | None = None
    leg_names = {"thigh_l", "thigh_r", "shin_l", "shin_r"}
    for i1, i2, pname in pairs_list:
        c1, c2 = pname.split("<->")
        if skip_legs and (c1 in leg_names or c2 in leg_names):
            continue
        ea1, eb1, r1 = caps_list[i1]
        ea2, eb2, r2 = caps_list[i2]
        a0, a1 = _ep_torch(kp3, ea1), _ep_torch(kp3, eb1)
        b0, b1 = _ep_torch(kp3, ea2), _ep_torch(kp3, eb2)
        tol = _pair_tol_m(pname) * float(alpha_r)
        dist = segment_distance_torch(a0, a1, b0, b1)
        pen = F.relu((r1 + r2 - tol) - dist)
        total = total + (pen / max(height, 0.5)).pow(2).mean()
        pm = float(pen.max().item())
        if pm > max_pen:
            max_pen = pm
            worst_pair = (c1, c2)
    return total, max_pen, worst_pair


def _sample_sdf_at_uv(sdf_t: torch.Tensor, u: torch.Tensor, v: torch.Tensor, W: int, H: int) -> torch.Tensor:
    """Bilineární vzorkování 2D SDF tenzoru `(1, 1, H, W)` v bodech `u, v (B, P)`."""
    gx = (u / max(float(W - 1), 1.0)) * 2.0 - 1.0
    gy = (v / max(float(H - 1), 1.0)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (B, P, 1, 2)
    sdf_b = sdf_t.expand(u.shape[0], -1, -1, -1)
    return F.grid_sample(sdf_b, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0, :, 0]


def _capsule_surface_sdf_loss(
    kp3: torch.Tensor,
    kp_names: list[str],
    height: float,
    alpha_g: float,
    sdf_t: torch.Tensor,
    f_m: float,
    cx_m: float,
    cy_m: float,
    W_m: int,
    H_m: int,
    *,
    is_loose: bool = False,
    skip_legs: bool = False,
) -> tuple[torch.Tensor, float]:
    """Vzorkuje osy a povrch kapslí v SDT: přísná bariéra `L_out` vně obrysu + offsetovaná izolinie uvnitř."""
    caps_list, _ = _resolve_capsule_indices(kp_names, height)
    cap_names = [spec[0] for spec in CAPSULE_SPECS]
    leg_names = {"thigh_l", "thigh_r", "shin_l", "shin_r"}
    pts_list: list[torch.Tensor] = []
    rho_list: list[float] = []
    for ci, (ea, eb, r_m) in enumerate(caps_list):
        cname = cap_names[ci] if ci < len(cap_names) else ""
        if skip_legs and cname in leg_names:
            continue
        p0 = _ep_torch(kp3, ea)
        p1 = _ep_torch(kp3, eb)
        mid = 0.5 * (p0 + p1)
        q1 = 0.25 * p0 + 0.75 * p1
        q3 = 0.75 * p0 + 0.25 * p1
        pts_list.extend([p0, q1, mid, q3, p1])
        rho_pct = float((r_m / max(height, 0.5)) * 100.0)
        rho_list.extend([rho_pct] * 5)

    if not pts_list:
        return kp3.new_zeros(()), 0.0

    pts = torch.stack(pts_list, dim=1)  # (B, P, 3)
    rho = torch.tensor(rho_list, dtype=torch.float32, device=kp3.device)[None, :]
    z = pts[..., 2].clamp(min=0.15)
    u = f_m * pts[..., 0] / z + cx_m
    v = f_m * pts[..., 1] / z + cy_m

    # Přidat 2D boční obálku kapslí (+/- alpha_g * r_px) kolmo na osu v obraze -> přesný test úniku mimo outline
    sdf_val = _sample_sdf_at_uv(sdf_t, u, v, W_m, H_m)  # v % výšky siluety (>0 venku, <0 uvnitř)
    # Offsetovaná SDT izolinie: při alpha_g < 1.0 leží očekávaná hranice uvnitř o (1 - alpha_g) * rho
    sdf_eff = sdf_val + (1.0 - alpha_g) * rho
    # Přísná jednosměrná bariéra mimo obrys ("maska mimo outline je spatne")
    out_raw = F.relu(sdf_val)
    loss_out = out_raw.pow(2).mean()
    # Jemné vyrovnání uvnitř obrysu (vypnuto pro volné oblečení)
    if is_loose:
        loss_in = kp3.new_zeros(())
    else:
        loss_in = 0.08 * F.relu(-sdf_eff - 3.5).pow(2).mean()
    return 18.0 * loss_out + loss_in, float(out_raw.mean().item())


def detect_scene_guards(
    kp3_np: np.ndarray,
    uv_t: np.ndarray,
    w_t: np.ndarray,
    ix: dict[str, int],
    mask: np.ndarray | None,
    mask_scale: float,
    f_val: float,
    pel_z: float,
    H: float = 1.70,
) -> dict[str, Any]:
    """Detekuje ořez (`is_cropped`), volné oblečení (`is_loose_clothing`) a silný profil (`is_profile`)."""
    leg_kps = [ix[k] for k in ("knee_l", "knee_r", "ankle_l", "ankle_r") if k in ix]
    vis_lower = float((w_t[leg_kps] > 0.35).mean()) if leg_kps else 1.0

    # Profil vs čelní pohled
    ratios: list[float] = []
    for a, b in (("hip_l", "hip_r"), ("shoulder_l", "shoulder_r")):
        if a in ix and b in ix:
            u = kp3_np[ix[b]] - kp3_np[ix[a]]
            ratios.append(float(abs(u[0]) / (math.hypot(float(u[0]), float(u[2])) + 1e-6)))
    frontal_ratio = float(np.median(ratios)) if ratios else 0.5
    is_profile = frontal_ratio < 0.45

    is_cropped = vis_lower < 0.5
    is_loose = False
    centroid_mask = None
    h_mask = 0.0

    if mask is not None and np.asarray(mask).any():
        mb = np.asarray(mask) > 0
        hm, wm = mb.shape[:2]
        ys, xs = np.nonzero(mb)
        if len(ys) >= 20:
            h_mask = max(float(ys.max() - ys.min() + 1), 24.0)
            centroid_mask = (float(xs.mean()), float(ys.mean()))
            touch = bool(mb[:2, :].any() or mb[-2:, :].any() or mb[:, :2].any() or mb[:, -2:].any())
            h_geom = float(f_val * mask_scale * H / max(float(pel_z), 0.35))
            if touch and (vis_lower < 0.70 or h_mask < 0.78 * h_geom):
                is_cropped = True
            # Detekce volných šatů / sukně: spodní polovina masky nepřirozeně široká
            y_mid = int(round(float(ys.min()) + 0.50 * h_mask))
            y_low = int(round(float(ys.min()) + 0.85 * h_mask))
            sub_m = mb[y_mid:max(y_mid + 1, y_low), :]
            if sub_m.any():
                _, x_sub = np.nonzero(sub_m)
                w_low = float(x_sub.max() - x_sub.min() + 1)
                if w_low > 0.48 * h_mask and not is_cropped:
                    is_loose = True

    return {
        "vis_lower": round(vis_lower, 3),
        "frontal_ratio": round(frontal_ratio, 3),
        "is_profile": is_profile,
        "is_cropped": is_cropped,
        "is_loose_clothing": is_loose,
        "centroid_mask": centroid_mask,
        "h_mask": h_mask,
    }


def balloon_fit_frame(
    q0: np.ndarray,
    R0: np.ndarray,
    pel0: np.ndarray,
    bone: np.ndarray,
    girth: np.ndarray,
    uv_t: np.ndarray,
    w_t: np.ndarray,
    f_val: float,
    cx_val: float,
    cy_val: float,
    kin: Kin,
    *,
    mask: np.ndarray | None = None,
    mask_scale: float = 1.0,
    mesh=None,
    H: float = 1.70,
    cfg: BalloonConfig | None = None,
) -> BalloonFrameResult:
    """Jednosnímkový homotopický ballooning s kotvou těžiště (CoM <-> outline), `L_out` a kolizním únikem."""
    t_start = time.perf_counter()
    cfg = cfg or BalloonConfig()
    dev = kin.offset.device
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}

    q_in = np.asarray(q0, dtype=np.float32).copy()
    R_in = np.asarray(R0, dtype=np.float32).copy()
    pel_in = np.asarray(pel0, dtype=np.float32).copy()
    bone_in = np.asarray(bone, dtype=np.float32)
    girth_in = np.asarray(girth, dtype=np.float32)

    bt = torch.as_tensor(bone_in, dtype=torch.float32, device=dev)[None]
    Hh_full = torch.full((1,), float(H), dtype=torch.float32, device=dev)
    off0_full = kin.offset[0] * float(H)

    with torch.no_grad():
        qt_in = torch.as_tensor(q_in, dtype=torch.float32, device=dev)[None]
        Rt_in = torch.as_tensor(R_in, dtype=torch.float32, device=dev)[None]
        pt_in = torch.as_tensor(pel_in, dtype=torch.float32, device=dev)[None]
        Rw0, Pw0, sf0 = kin.fk(Rt_in, pt_in - (Rt_in @ off0_full), qt_in, Hh_full, bt)
        kp3_0 = kin.keypoints(Rw0, Pw0, sf0, Hh_full)
        kp3_0_np = kp3_0[0].cpu().numpy()

    guards = detect_scene_guards(kp3_0_np, uv_t, w_t, ix, mask, mask_scale, f_val, float(pel_in[2]), H=H)
    skip_legs = bool(guards["is_cropped"] and guards["vis_lower"] < 0.5)

    ys_obs = np.where(w_t > 0.3, uv_t[:, 1], np.nan)
    hpx_src = float(np.nanmax(ys_obs) - np.nanmin(ys_obs)) if np.isfinite(ys_obs).sum() >= 2 else (
        float(guards["h_mask"] / max(mask_scale, 1e-3)) if guards["h_mask"] > 10.0 else 300.0
    )
    hpx_src = max(hpx_src, 60.0)

    # Předvýpočet SDF a těžiště obrysu (outline)
    sdf_t = None
    W_m, H_m = 0, 0
    f_m, cx_m, cy_m = f_val * mask_scale, cx_val * mask_scale, cy_val * mask_scale
    c_mask_t = None
    h_mask = max(float(guards["h_mask"]), hpx_src * mask_scale)
    if mask is not None and np.asarray(mask).any():
        mb = np.asarray(mask) > 0
        H_m, W_m = mb.shape[:2]
        sdf_np = compute_signed_distance_field(mb, open_borders=bool(guards["is_cropped"]), norm_height=h_mask) * 100.0
        sdf_t = torch.as_tensor(sdf_np, dtype=torch.float32, device=dev)[None, None]
        if guards["centroid_mask"] is not None:
            c_mask_t = torch.tensor(guards["centroid_mask"], dtype=torch.float32, device=dev)[None]

    # Diagnostika PŘED ballooningem
    _, pen0_m, worst0 = _scaled_capsule_collision(kp3_0, kin.kp_names, H, 1.0, skip_legs=skip_legs)
    pen_before_mm = pen0_m * 1000.0
    e2d_before = float(_eval_per_frame_loss(
        q_in[None], R_in[None], pel_in[None], bone_in,
        uv_t[None], w_t[None],
        np.array([f_val], np.float32), np.array([cx_val], np.float32), np.array([cy_val], np.float32),
        np.array([hpx_src], np.float32), kin, H,
    )[0])

    out_before = 0.0
    centroid_before = 0.0
    if sdf_t is not None:
        with torch.no_grad():
            _, out_before = _capsule_surface_sdf_loss(
                kp3_0, kin.kp_names, H, 1.0, sdf_t, f_m, cx_m, cy_m, W_m, H_m,
                is_loose=guards["is_loose_clothing"], skip_legs=skip_legs,
            )
            if c_mask_t is not None:
                com0 = _compute_com_3d(kp3_0, ix)
                c0_uv = torch.stack([f_m * com0[:, 0] / com0[:, 2].clamp(min=0.15) + cx_m,
                                     f_m * com0[:, 1] / com0[:, 2].clamp(min=0.15) + cy_m], dim=-1)
                centroid_before = float((c0_uv - c_mask_t).norm().item() / max(h_mask, 24.0))

    # Zero-regression trigger gate: zdravý snímek přeskočit okamžitě (< 2 ms)
    needs_balloon = (
        (pen_before_mm >= cfg.pen_trigger_mm)
        or (out_before >= cfg.out_trigger_pct)
        or (centroid_before >= cfg.centroid_trigger_frac and not guards["is_cropped"])
    )
    if not needs_balloon:
        return BalloonFrameResult(
            accepted=False, reason="healthy_skip", q=q_in, R=R_in, pel=pel_in,
            pen_before_mm=round(pen_before_mm, 2), pen_after_mm=round(pen_before_mm, 2),
            e2d_before=round(e2d_before, 5), e2d_after=round(e2d_before, 5),
            out_before=round(out_before, 3), out_after=round(out_before, 3),
            centroid_before=round(centroid_before, 4), centroid_after=round(centroid_before, 4),
            escape_used=False, elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            guards=guards,
        )

    # Počáteční zarovnání těžiště avatara na těžiště outline (pokud je velká odchylka na celotělovém čelním snímku)
    pel_start = pel_in.copy()
    if c_mask_t is not None and not guards["is_cropped"] and not guards["is_profile"] and centroid_before >= cfg.centroid_trigger_frac:
        with torch.no_grad():
            com0 = _compute_com_3d(kp3_0, ix)[0].cpu().numpy()
            c_m_np = c_mask_t[0].cpu().numpy()
            du_m = float(c_m_np[0] - (f_m * com0[0] / max(com0[2], 0.15) + cx_m))
            dv_m = float(c_m_np[1] - (f_m * com0[1] / max(com0[2], 0.15) + cy_m))
            pel_start[0] += du_m * max(float(pel_start[2]), 0.35) / max(f_m, 1.0)
            pel_start[1] += dv_m * max(float(pel_start[2]), 0.35) / max(f_m, 1.0)

    uv_tt = torch.as_tensor(uv_t, dtype=torch.float32, device=dev)[None]
    w_tt = torch.as_tensor(w_t, dtype=torch.float32, device=dev)[None]
    w_sum = w_tt.sum().clamp(min=1e-6)
    only_leg_idx = [i for i, d in enumerate(kin.t.dofs) if d.name.startswith(("hip_", "knee_", "ankle_"))]
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}

    def _run_balloon_candidate(
        q_seed: np.ndarray,
        R_seed: np.ndarray,
        pel_seed: np.ndarray,
        dof_mask: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_cur = torch.as_tensor(q_seed, dtype=torch.float32, device=dev)[None].clone().detach()
        R_base = torch.as_tensor(R_seed, dtype=torch.float32, device=dev)[None]
        drot_cur = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        pel_cur = torch.as_tensor(pel_seed, dtype=torch.float32, device=dev)[None].clone().detach()
        q_anc = qt_in.detach()
        pel_anc = torch.as_tensor(pel_seed, dtype=torch.float32, device=dev)[None].detach()

        for st_idx, (s_val, n_steps) in enumerate(zip(cfg.scales, cfg.steps_per_stage)):
            alpha_H, alpha_g = _schedule_alphas(float(s_val))
            H_s = float(H) * alpha_H
            Hh_s = torch.full((1,), H_s, dtype=torch.float32, device=dev)
            off0_s = kin.offset[0] * H_s

            q_var = q_cur.clone().detach().requires_grad_(True)
            drot_var = drot_cur.clone().detach().requires_grad_(True)
            pel_var = pel_cur.clone().detach().requires_grad_(True)
            params = [{"params": [q_var], "lr": 0.055}]
            if dof_mask is None:
                params.append({"params": [drot_var], "lr": 0.025 if not guards["is_profile"] else 0.012})
                params.append({"params": [pel_var], "lr": 0.030})
            opt = torch.optim.Adam(params)

            delta_2d = 0.015 + 0.08 * (1.0 - alpha_H)
            w_cent = 10.0 * (1.0 - 0.7 * float(s_val)) if (c_mask_t is not None and not guards["is_cropped"]) else 0.0
            w_anc_s = 0.03 + 0.08 * float(s_val)

            for _ in range(int(n_steps)):
                q_eff = q_var if dof_mask is None else (q_cur.detach() * (1.0 - dof_mask) + q_var * dof_mask)
                R_cur = R_base @ rotvec_to_R(drot_var)
                Rw, Pw, sf = kin.fk(R_cur, pel_var - (R_cur @ off0_s), q_eff, Hh_s, bt)
                kp3 = kin.keypoints(Rw, Pw, sf, Hh_s)

                z_c = kp3[..., 2].clamp(min=0.15)
                uv = torch.stack([f_val * kp3[..., 0] / z_c + cx_val, f_val * kp3[..., 1] / z_c + cy_val], dim=-1)
                d2 = (uv - uv_tt).norm(dim=-1) / hpx_src
                h2 = torch.where(d2 < delta_2d, 0.5 * d2 * d2 / delta_2d, d2 - 0.5 * delta_2d)
                l_2d = (w_tt * h2).sum() / w_sum

                l_coll, _, _ = _scaled_capsule_collision(kp3, kin.kp_names, H_s, alpha_g, skip_legs=skip_legs)
                l_lat = arm_torso_lateral_repulsion_torch(kp3, kin.kp_names, height=H_s)
                l_rom = (torch.relu(kin.rom_lo - q_eff) + torch.relu(q_eff - kin.rom_hi)).pow(2).mean()
                l_anc = w_anc_s * (q_eff - q_anc).pow(2).mean() + (0.50 if guards["is_profile"] else 0.25) * drot_var.pow(2).mean() + 0.30 * (pel_var - pel_anc).pow(2).mean()

                l_sdf = kp3.new_zeros(())
                l_cent = kp3.new_zeros(())
                if sdf_t is not None:
                    l_sdf, _ = _capsule_surface_sdf_loss(
                        kp3, kin.kp_names, H_s, alpha_g, sdf_t, f_m, cx_m, cy_m, W_m, H_m,
                        is_loose=guards["is_loose_clothing"], skip_legs=skip_legs,
                    )
                    if st_idx == 0:
                        uv_m = torch.stack([f_m * kp3[..., 0] / z_c + cx_m, f_m * kp3[..., 1] / z_c + cy_m], dim=-1)
                        l_sdf = l_sdf + 2.0 * skeleton_inside_margin_loss_torch(
                            uv_m, sdf_t[:, 0] / 100.0, float(W_m), float(H_m), margin_norm=0.015,
                        )
                    if w_cent > 0.0 and c_mask_t is not None:
                        com = _compute_com_3d(kp3, ix)
                        c_uv = torch.stack([f_m * com[:, 0] / com[:, 2].clamp(min=0.15) + cx_m,
                                            f_m * com[:, 1] / com[:, 2].clamp(min=0.15) + cy_m], dim=-1)
                        l_cent = w_cent * ((c_uv - c_mask_t).norm(dim=-1) / max(h_mask, 24.0)).pow(2).mean()

                l_invis = kp3.new_zeros(())
                if skip_legs and only_leg_idx:
                    l_invis = 2.0 * q_eff[:, only_leg_idx].pow(2).mean()

                loss = (
                    (22.0 if not guards["is_loose_clothing"] else 30.0) * l_2d
                    + (12.0 + 18.0 * float(s_val)) * l_coll
                    + 2.5 * l_lat
                    + l_sdf + l_cent + l_anc + l_invis + 10.0 * l_rom
                )
                if not torch.isfinite(loss):
                    break
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q_var, drot_var, pel_var], 1.0)
                opt.step()

            with torch.no_grad():
                q_next = q_var if dof_mask is None else (q_cur * (1.0 - dof_mask) + q_var * dof_mask)
                q_cur = q_next.clamp(kin.rom_lo, kin.rom_hi).detach()
                drot_cur = drot_var.detach()
                pel_cur = pel_var.detach()

        with torch.no_grad():
            q_f = q_cur[0].cpu().numpy().astype(np.float32)
            R_f = (R_base @ rotvec_to_R(drot_cur))[0].cpu().numpy().astype(np.float32)
            pel_f = pel_cur[0].cpu().numpy().astype(np.float32)
        return q_f, R_f, pel_f

    # 1) Primární průchod ballooningu
    q_best, R_best, pel_best = _run_balloon_candidate(q_in, R_in, pel_start)
    escape_used = False

    def _eval_cand(qc: np.ndarray, Rc: np.ndarray, pc: np.ndarray) -> tuple[float, float, float, float, tuple[str, str] | None]:
        with torch.no_grad():
            qt = torch.as_tensor(qc, dtype=torch.float32, device=dev)[None]
            Rt = torch.as_tensor(Rc, dtype=torch.float32, device=dev)[None]
            pt = torch.as_tensor(pc, dtype=torch.float32, device=dev)[None]
            Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0_full), qt, Hh_full, bt)
            kp3 = kin.keypoints(Rw, Pw, sf, Hh_full)
            _, pm, wp = _scaled_capsule_collision(kp3, kin.kp_names, H, 1.0, skip_legs=skip_legs)
            out_v, cent_v = 0.0, 0.0
            if sdf_t is not None:
                _, out_v = _capsule_surface_sdf_loss(
                    kp3, kin.kp_names, H, 1.0, sdf_t, f_m, cx_m, cy_m, W_m, H_m,
                    is_loose=guards["is_loose_clothing"], skip_legs=skip_legs,
                )
                if c_mask_t is not None:
                    com = _compute_com_3d(kp3, ix)
                    c_uv = torch.stack([f_m * com[:, 0] / com[:, 2].clamp(min=0.15) + cx_m,
                                        f_m * com[:, 1] / com[:, 2].clamp(min=0.15) + cy_m], dim=-1)
                    cent_v = float((c_uv - c_mask_t).norm().item() / max(h_mask, 24.0))
        e2d_v = float(_eval_per_frame_loss(
            qc[None], Rc[None], pc[None], bone_in, uv_t[None], w_t[None],
            np.array([f_val], np.float32), np.array([cx_val], np.float32), np.array([cy_val], np.float32),
            np.array([hpx_src], np.float32), kin, H,
        )[0])
        return pm * 1000.0, e2d_v, out_v, cent_v, wp

    pen_b, e2d_b, out_b, cent_b, worst_b = _eval_cand(q_best, R_best, pel_best)

    # 2) Únikový operátor na lokalizované větvi DOF, pokud přetrvává kolize >= 8 mm
    if pen_b >= 8.0 and worst_b is not None and cfg.max_escapes > 0:
        c1, c2 = worst_b
        branch_dofs = _capsule_branch_dofs(c1 if _CAP_LEVEL.get(c1, 0) >= _CAP_LEVEL.get(c2, 0) else c2, kin)
        if _CAP_LEVEL.get(c1, 0) == _CAP_LEVEL.get(c2, 0):
            branch_dofs = sorted(set(_capsule_branch_dofs(c1, kin) + _capsule_branch_dofs(c2, kin)))

        if branch_dofs:
            escape_used = True
            dof_mask = torch.zeros((1, len(kin.t.dofs)), dtype=torch.float32, device=dev)
            dof_mask[0, branch_dofs] = 1.0

            candidates: list[np.ndarray] = []
            # Tah C: laterální abdukční impuls (proti průniku do trupu / zkřížení nohou)
            q_abd = q_best.copy()
            for nm, delta in (("shoulder_abduction_l", 0.35), ("shoulder_abduction_r", 0.35),
                              ("hip_abduction_l", 0.20), ("hip_abduction_r", 0.20)):
                di = dix.get(nm)
                if di is not None and di in branch_dofs:
                    q_abd[di] = float(np.clip(q_abd[di] + delta, kin.rom_lo[di].item(), kin.rom_hi[di].item()))
            candidates.append(q_abd)

            # Tah B: L/P permutace pro symetrické kolize končetin (vypnuto na bočním profilu — 1-snímkový swap rozbíjí krok)
            if not guards["is_profile"] and _CAP_LEVEL.get(c1, 0) == _CAP_LEVEL.get(c2, 0) and _CAP_LEVEL.get(c1, 0) > 0:
                grp = "legs" if _CAP_LEVEL[c1] == 1 else "arms"
                candidates.append(swap_limb_dofs(q_best, kin, grp))

            # Tah A/D: hloubkový / lokální impuls na větvi
            q_dep = q_best.copy()
            for nm, delta in (("shoulder_flexion_l", 0.35), ("shoulder_flexion_r", 0.35),
                              ("hip_flexion_l", 0.25), ("hip_flexion_r", -0.25)):
                di = dix.get(nm)
                if di is not None and di in branch_dofs:
                    q_dep[di] = float(np.clip(q_dep[di] + delta, kin.rom_lo[di].item(), kin.rom_hi[di].item()))
            candidates.append(q_dep)

            best_score = pen_b * 0.05 + e2d_b * 10.0 + out_b * 0.5
            for q_cand_seed in candidates[:cfg.max_escapes]:
                qc, Rc, pc = _run_balloon_candidate(q_cand_seed, R_best, pel_best, dof_mask=dof_mask)
                pm, e2, ov, cv, wp = _eval_cand(qc, Rc, pc)
                sc = pm * 0.05 + e2 * 10.0 + ov * 0.5
                if pm < pen_b and sc < best_score:
                    q_best, R_best, pel_best = qc, Rc, pc
                    pen_b, e2d_b, out_b, cent_b, worst_b = pm, e2, ov, cv, wp
                    best_score = sc

    # 3) Volitelný jemný polish s plným coarse DQS meshem při s=1.0 (jen pokud je mesh + maska a ne volné šaty)
    if mesh is not None and sdf_t is not None and cfg.mesh_final_steps > 0 and not guards["is_loose_clothing"]:
        q_m = torch.as_tensor(q_best, dtype=torch.float32, device=dev)[None].clone().detach().requires_grad_(True)
        R_m = torch.as_tensor(R_best, dtype=torch.float32, device=dev)[None]
        pel_m = torch.as_tensor(pel_best, dtype=torch.float32, device=dev)[None].clone().detach().requires_grad_(True)
        gt_m = torch.as_tensor(girth_in, dtype=torch.float32, device=dev)[None]
        opt_m = torch.optim.Adam([{"params": [q_m], "lr": 0.02}, {"params": [pel_m], "lr": 0.015}])
        v_parts = vertex_part_indices(mesh).to(dev)
        for _ in range(int(cfg.mesh_final_steps)):
            rp_m = pel_m - (R_m @ off0_full)
            Vt = mesh.vertices(R_m, rp_m, q_m, Hh_full, bone=bt, girth=gt_m)
            Nr = mesh.normals(Vt)
            Rw, Pw, sf = kin.fk(R_m, rp_m, q_m, Hh_full, bt)
            kp3 = kin.keypoints(Rw, Pw, sf, Hh_full)
            l_coll, _, _ = _scaled_capsule_collision(kp3, kin.kp_names, H, 1.0, skip_legs=skip_legs)
            vz = Vt[0, :, 2].clamp(min=0.15)
            u = f_m * Vt[0, :, 0] / vz + cx_m
            v = f_m * Vt[0, :, 1] / vz + cy_m
            sdf_v = _sample_sdf_at_uv(sdf_t, u[None], v[None], W_m, H_m)[0]
            w_rim = torch.exp(-(Nr[0, :, 2] / 0.25) ** 2)
            ps = part_and_slice_contour_loss_torch(
                u, v, sdf_v, w_rim, part_idx=v_parts,
                under_weight=0.10 if guards["is_cropped"] else 0.35,
            )
            l_sil = ps["casti_exp"] + ps["rezy_exp"]
            l_rom = (torch.relu(kin.rom_lo - q_m) + torch.relu(q_m - kin.rom_hi)).pow(2).mean()
            loss_m = l_sil + 25.0 * l_coll + 10.0 * l_rom
            if not torch.isfinite(loss_m):
                break
            opt_m.zero_grad()
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_([q_m, pel_m], 1.0)
            opt_m.step()
        with torch.no_grad():
            qc = q_m.clamp(kin.rom_lo, kin.rom_hi)[0].cpu().numpy().astype(np.float32)
            pc = pel_m[0].cpu().numpy().astype(np.float32)
        pm, e2, ov, cv, wp = _eval_cand(qc, R_best, pc)
        if pm <= pen_b + 1.0 and ov <= out_b + 0.25:
            q_best, pel_best = qc, pc
            pen_b, e2d_b, out_b, cent_b = pm, e2, ov, cv

    # 4) Přísný Accept / Reject Gate (zero-regression)
    finite_ok = bool(np.isfinite(q_best).all() and np.isfinite(R_best).all() and np.isfinite(pel_best).all() and pel_best[2] > 0.25)
    e2d_tol = 0.015 if (pen_before_mm >= 35.0 and pen_b <= 0.5 * pen_before_mm) else 0.008
    e2d_ok = e2d_b <= e2d_before + e2d_tol
    out_ok = (sdf_t is None) or (out_b <= out_before + 0.35)

    coll_gain = (pen_before_mm >= 15.0) and (pen_b <= min(pen_before_mm - 8.0, 0.70 * pen_before_mm))
    out_gain = (sdf_t is not None) and (out_before >= cfg.out_trigger_pct) and ((out_before - out_b) >= max(0.5, 0.20 * out_before)) and (pen_b <= max(pen_before_mm + 2.0, 10.0))
    cent_gain = (centroid_before >= cfg.centroid_trigger_frac) and ((centroid_before - cent_b) >= 0.03) and (pen_b <= max(pen_before_mm + 2.0, 10.0))
    e2d_gain = (e2d_before - e2d_b) >= max(0.006, 0.12 * e2d_before) and (pen_b <= max(pen_before_mm + 2.0, 10.0))

    accepted = finite_ok and e2d_ok and out_ok and (coll_gain or out_gain or cent_gain or e2d_gain)
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    if not accepted:
        return BalloonFrameResult(
            accepted=False, reason="rejected_by_gate", q=q_in, R=R_in, pel=pel_in,
            pen_before_mm=round(pen_before_mm, 2), pen_after_mm=round(pen_b, 2),
            e2d_before=round(e2d_before, 5), e2d_after=round(e2d_b, 5),
            out_before=round(out_before, 3), out_after=round(out_b, 3),
            centroid_before=round(centroid_before, 4), centroid_after=round(cent_b, 4),
            escape_used=escape_used, elapsed_ms=elapsed_ms, guards=guards,
        )

    return BalloonFrameResult(
        accepted=True, reason="accepted", q=q_best, R=R_best, pel=pel_best,
        pen_before_mm=round(pen_before_mm, 2), pen_after_mm=round(pen_b, 2),
        e2d_before=round(e2d_before, 5), e2d_after=round(e2d_b, 5),
        out_before=round(out_before, 3), out_after=round(out_b, 3),
        centroid_before=round(centroid_before, 4), centroid_after=round(cent_b, 4),
        escape_used=escape_used, elapsed_ms=elapsed_ms, guards=guards,
    )


def balloon_warmstart_sequence(
    q_init: np.ndarray,
    R_init: np.ndarray,
    pel_init: np.ndarray,
    bone: np.ndarray,
    girth: np.ndarray,
    frames: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    kin: Kin,
    *,
    masks: dict[int, np.ndarray] | None = None,
    mask_scale: float = 1.0,
    mesh=None,
    H: float = 1.70,
    anchor_idx: int | None = None,
    cfg: BalloonConfig | None = None,
    on_progress=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Spustí ballooning na kotevním snímku `t*` + max `K_rescue` kolizních snímcích sekvence."""
    cfg = cfg or BalloonConfig()
    T = len(q_init)
    q_out = np.asarray(q_init, dtype=np.float32).copy()
    R_out = np.asarray(R_init, dtype=np.float32).copy()
    pel_out = np.asarray(pel_init, dtype=np.float32).copy()
    if T == 0:
        return q_out, R_out, pel_out, {"triggered": 0, "accepted": 0}

    dev = kin.offset.device
    off0 = kin.offset[0] * float(H)
    with torch.no_grad():
        qt = torch.as_tensor(q_out, dtype=torch.float32, device=dev)
        Rt = torch.as_tensor(R_out, dtype=torch.float32, device=dev)
        pt = torch.as_tensor(pel_out, dtype=torch.float32, device=dev)
        bt = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
        Hh = torch.full((T,), float(H), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(Rt, pt - (Rt @ off0), qt, Hh, bt)
        kp3_all = kin.keypoints(Rw, Pw, sf, Hh).cpu().numpy()

    # Rychlý celosekvenční sken kolizí (< 1 ms)
    pen_all = np.zeros(T, dtype=np.float32)
    for ti in range(T):
        c_info = capsule_self_collision_np(kp3_all[ti:ti + 1], kin.kp_names, height=float(H))
        stats = c_info[1] if isinstance(c_info, tuple) else c_info
        pen_all[ti] = float(stats.get("max_pen_mm", 0.0))

    targets: list[int] = []
    if anchor_idx is not None and 0 <= anchor_idx < T:
        targets.append(int(anchor_idx))
    for ti in np.argsort(pen_all)[::-1]:
        ti_int = int(ti)
        if pen_all[ti_int] < cfg.pen_trigger_mm:
            break
        if all(abs(ti_int - prev) >= cfg.min_rescue_gap for prev in targets):
            targets.append(ti_int)
            if len(targets) >= cfg.max_rescue_frames:
                break

    triggered = 0
    accepted_cnt = 0
    accepted_frames: list[int] = []
    for ti in targets:
        m_ti = masks.get(int(frames[ti])) if masks else None
        res = balloon_fit_frame(
            q_out[ti], R_out[ti], pel_out[ti], bone, girth,
            uv_obs[ti], w_obs[ti], float(f_t[ti]), float(cx_t[ti]), float(cy_t[ti]),
            kin, mask=m_ti, mask_scale=mask_scale, mesh=mesh, H=H, cfg=cfg,
        )
        if res.reason != "healthy_skip":
            triggered += 1
        if res.accepted:
            q_out[ti], pel_out[ti] = res.q, res.pel
            apply_clamped_balloon_rotation(
                R_out, res.R, ti, max_yaw_deg=cfg.max_yaw_jump_deg, blend_radius=cfg.yaw_blend_radius,
            )
            accepted_cnt += 1
            accepted_frames.append(ti)

    if accepted_cnt > 0 and on_progress is not None:
        on_progress({
            "phase": f"Ballooning (fixed {accepted_cnt} fr)",
            "phase_id": "balloon_init",
            "step": 1,
            "total_steps": 1,
            "loss": 0.0,
            "q": q_out,
            "R": R_out,
            "pel": pel_out,
            "bone": np.asarray(bone, dtype=np.float32),
            "girth": np.asarray(girth, dtype=np.float32),
        })

    return q_out, R_out, pel_out, {
        "triggered": triggered,
        "accepted": accepted_cnt,
        "accepted_frames": accepted_frames,
    }
