"""Obousměrná propagace pózy od nejlépe nafitovaného snímku (nejmenší loss) vpřed i vzad.

Když v sekvenci některé snímky mají rozbitý počáteční postoj (otočená pánev, překřížené
končetiny, okluze), zatímco jiný snímek `t*` v téže řadě sedí s nízkou 2D chybou, začneme
od `t* = argmin_t loss(t)` a opravujeme vadné snímky postupně vpřed (`t*+1 -> T-1`) i vzad
(`t*-1 -> 0`) s warm-startem z již opraveného souseda a přísným pravidlem accept-if-better.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.bspline import _smooth_1d_tridiag, _smooth_R_geodesic
from avatar_one.sdk.core.dqs_raster import _rasterize_dqs_mesh
from avatar_one.sdk.physics.losses import capsule_self_collision_np, capsule_self_collision_torch


def _compute_hpx(uv_obs: np.ndarray, w_obs: np.ndarray, hpx_arr: np.ndarray | None) -> np.ndarray:
    T = len(uv_obs)
    if hpx_arr is not None and len(hpx_arr) == T:
        return np.maximum(np.asarray(hpx_arr, dtype=np.float32), 50.0)
    ys = np.where(w_obs > 0.0, uv_obs[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    out = np.full(T, np.nan, dtype=np.float64)
    if has_y.any():
        out[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)
    med = float(np.nanmedian(out)) if np.isfinite(out).any() else 200.0
    out = np.where(np.isfinite(out) & (out > 20.0), out, max(med, 50.0))
    return np.maximum(out, 50.0).astype(np.float32)


def _eval_per_frame_loss(
    q_np: np.ndarray,
    R_np: np.ndarray,
    pel_np: np.ndarray,
    bone_np: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    hpx: np.ndarray,
    kin: Kin,
    H: float,
) -> np.ndarray:
    """Spočítá per-frame normalizovanou 2D Huber + ROM chybu pro celou řadu `(T,)`."""
    T = len(q_np)
    dev = kin.offset.device
    with torch.no_grad():
        qt = torch.as_tensor(q_np, dtype=torch.float32, device=dev)
        Rt = torch.as_tensor(R_np, dtype=torch.float32, device=dev)
        pt = torch.as_tensor(pel_np, dtype=torch.float32, device=dev)
        bt = torch.as_tensor(bone_np, dtype=torch.float32, device=dev)[None].expand(T, -1)
        Hh = torch.full((T,), float(H), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(Rt, kin.pelvis_to_root(Rt, pt, Hh), qt, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)

        fa = torch.as_tensor(f_t, dtype=torch.float32, device=dev)[:, None]
        ca = torch.as_tensor(cx_t, dtype=torch.float32, device=dev)[:, None]
        da = torch.as_tensor(cy_t, dtype=torch.float32, device=dev)[:, None]
        uv_t = torch.as_tensor(uv_obs, dtype=torch.float32, device=dev)
        w_t = torch.as_tensor(w_obs, dtype=torch.float32, device=dev)
        hpx_t = torch.as_tensor(hpx, dtype=torch.float32, device=dev)[:, None]

        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([fa * kp3[..., 0] / z_c + ca, fa * kp3[..., 1] / z_c + da], dim=-1)
        d2 = (uv - uv_t).norm(dim=-1) / hpx_t
        h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
        l_2d = (w_t * h2).sum(dim=-1) / w_t.sum(dim=-1).clamp(min=1e-6)
        l_rom = (torch.relu(kin.rom_lo - qt) + torch.relu(qt - kin.rom_hi)).pow(2).mean(dim=-1)
        loss = (l_2d + 0.5 * l_rom).cpu().numpy().astype(np.float64)

    n_vis = (np.asarray(w_obs) > 0.2).sum(axis=-1)
    loss[n_vis < 4] = np.inf
    return loss


def _polish_single_frame(
    q_prev: np.ndarray,
    R_prev: np.ndarray,
    pel_prev: np.ndarray,
    bone_np: np.ndarray,
    uv_t_np: np.ndarray,
    w_t_np: np.ndarray,
    f_val: float,
    cx_val: float,
    cy_val: float,
    hpx_val: float,
    kin: Kin,
    H: float,
    solve_root_fn,
    steps: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rychlé 1-snímkové doladění (q, R, pel) z warm-startu sousedního snímku."""
    dev = kin.offset.device
    bt = torch.as_tensor(bone_np, dtype=torch.float32, device=dev)[None]
    Hh = torch.full((1,), float(H), dtype=torch.float32, device=dev)

    q0_t = torch.as_tensor(q_prev, dtype=torch.float32, device=dev)[None]
    R0_t = torch.as_tensor(R_prev, dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        zero_pel = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        Rw0, Pw0, sf0 = kin.fk(R0_t, kin.pelvis_to_root(R0_t, zero_pel, Hh), q0_t, Hh, bt)
        kp_loc = kin.keypoints(Rw0, Pw0, sf0, Hh).cpu().numpy()

    pel_ls = solve_root_fn(
        kp_loc,
        uv_t_np[None],
        w_t_np[None],
        np.array([f_val], dtype=np.float32),
        np.array([cx_val], dtype=np.float32),
        np.array([cy_val], dtype=np.float32),
        pel_fallback=pel_prev[None],
        lam_smooth=0.0,
        hpx_arr=np.array([hpx_val], dtype=np.float32),
    )[0]

    if steps <= 0:
        return q_prev.copy(), R_prev.copy(), pel_ls.astype(np.float32)

    q_var = q0_t.clone().detach().requires_grad_(True)
    drot_var = torch.zeros((1, 3), dtype=torch.float32, device=dev, requires_grad=True)
    pel_var = torch.as_tensor(pel_ls, dtype=torch.float32, device=dev)[None].clone().detach().requires_grad_(True)
    pel_anc = pel_var.detach().clone()

    uv_t = torch.as_tensor(uv_t_np, dtype=torch.float32, device=dev)[None]
    w_t = torch.as_tensor(w_t_np, dtype=torch.float32, device=dev)[None]
    w_sum = w_t.sum().clamp(min=1e-6)

    opt = torch.optim.Adam([
        {"params": [q_var], "lr": 0.06},
        {"params": [drot_var], "lr": 0.04},
        {"params": [pel_var], "lr": 0.04},
    ])

    for _ in range(int(steps)):
        R_cur = R0_t @ rotvec_to_R(drot_var)
        Rw, Pw, sf = kin.fk(R_cur, kin.pelvis_to_root(R_cur, pel_var, Hh), q_var, Hh, bt)
        kp3 = kin.keypoints(Rw, Pw, sf, Hh)
        z_c = kp3[..., 2].clamp(min=0.1)
        uv = torch.stack([f_val * kp3[..., 0] / z_c + cx_val, f_val * kp3[..., 1] / z_c + cy_val], dim=-1)
        d2 = (uv - uv_t).norm(dim=-1) / max(float(hpx_val), 50.0)
        h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
        l_2d = (w_t * h2).sum() / w_sum
        l_anc = 0.12 * (q_var - q0_t).pow(2).mean() + 0.30 * drot_var.pow(2).mean() + 0.50 * (pel_var - pel_anc).pow(2).mean()
        l_rom = (torch.relu(kin.rom_lo - q_var) + torch.relu(q_var - kin.rom_hi)).pow(2).mean()
        l_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(H))
        loss = 20.0 * l_2d + l_anc + 8.0 * l_rom + 10.0 * l_coll
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q_var, drot_var, pel_var], 1.0)
        opt.step()

    with torch.no_grad():
        q_res = q_var.clamp(kin.rom_lo, kin.rom_hi)[0].cpu().numpy().astype(np.float32)
        R_res = (R0_t @ rotvec_to_R(drot_var))[0].cpu().numpy().astype(np.float32)
        pel_res = pel_var[0].cpu().numpy().astype(np.float32)
    return q_res, R_res, pel_res


def bidirectional_anchor_warmstart(
    q_init: np.ndarray,
    R_init: np.ndarray,
    pel_init: np.ndarray,
    bone: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    kin: Kin,
    solve_root_fn,
    *,
    H: float = 1.70,
    hpx_arr: np.ndarray | None = None,
    bad_ratio: float = 1.80,
    min_bad_loss: float = 0.045,
    polish_steps: int = 12,
    on_progress=None,
    anchor_init_fn=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Najde snímek `t*` s nejmenším lossem a opraví vadné snímky šířením vpřed i vzad.

    Zero-regression: pokud žádný snímek nepřekročí `max(min_bad_loss, best_loss * bad_ratio)`,
    vrátí původní pole beze změny.
    """
    T = len(q_init)
    q_out = np.asarray(q_init, dtype=np.float32).copy()
    R_out = np.asarray(R_init, dtype=np.float32).copy()
    pel_out = np.asarray(pel_init, dtype=np.float32).copy()
    if T < 2:
        return q_out, R_out, pel_out, {"repaired": 0, "anchor_idx": 0 if T == 1 else -1}

    hpx = _compute_hpx(uv_obs, w_obs, hpx_arr)
    loss_init = _eval_per_frame_loss(
        q_out, R_out, pel_out, bone, uv_obs, w_obs, f_t, cx_t, cy_t, hpx, kin, H,
    )
    if not np.isfinite(loss_init).any():
        return q_out, R_out, pel_out, {"repaired": 0, "anchor_idx": -1}

    anchor_idx = int(np.argmin(loss_init))
    best_loss_raw = float(loss_init[anchor_idx])
    if anchor_init_fn is not None:
        q_out, R_out, pel_out = anchor_init_fn(q_out, R_out, pel_out, anchor_idx)
        loss_init = _eval_per_frame_loss(
            q_out, R_out, pel_out, bone, uv_obs, w_obs, f_t, cx_t, cy_t, hpx, kin, H,
        )
    best_loss = float(loss_init[anchor_idx])
    # Práh good_thr odvozujeme z původního best_loss_raw (před 1-snímkovým ballooningem t*),
    # aby lokální doladění jednoho snímku nezpůsobilo falešné označení celé sekvence za vadnou.
    good_thr = min(max(float(min_bad_loss), best_loss_raw * float(bad_ratio)), 0.12)
    bad_mask = loss_init > good_thr
    if not bad_mask.any():
        return q_out, R_out, pel_out, {
            "repaired": 0,
            "anchor_idx": anchor_idx,
            "best_loss": round(best_loss, 5),
        }

    loss_cur = loss_init.copy()
    repaired = 0
    repaired_frames: list[int] = []

    sweeps = (
        range(anchor_idx + 1, T),          # vpřed: t*+1 -> T-1
        range(anchor_idx - 1, -1, -1),     # vzad:  t*-1 -> 0
    )
    for sweep in sweeps:
        prev = anchor_idx
        for t in sweep:
            if bad_mask[t]:
                n_vis = int((w_obs[t] > 0.2).sum())
                if n_vis < 4:
                    q_out[t] = q_out[prev]
                    R_out[t] = R_out[prev]
                    pel_out[t] = pel_out[prev]
                    repaired += 1
                    repaired_frames.append(t)
                else:
                    q_c, R_c, pel_c = _polish_single_frame(
                        q_out[prev], R_out[prev], pel_out[prev], bone,
                        uv_obs[t], w_obs[t],
                        float(f_t[t]), float(cx_t[t]), float(cy_t[t]), float(hpx[t]),
                        kin, H, solve_root_fn, steps=polish_steps,
                    )
                    l_c = float(_eval_per_frame_loss(
                        q_c[None], R_c[None], pel_c[None], bone,
                        uv_obs[t:t + 1], w_obs[t:t + 1],
                        f_t[t:t + 1], cx_t[t:t + 1], cy_t[t:t + 1], hpx[t:t + 1],
                        kin, H,
                    )[0])
                    if np.isfinite(l_c) and l_c < loss_cur[t]:
                        # Kolizní pojistka: nepřijmout opravu, která vrazí končetiny do trupu/sebe
                        dev_k = kin.offset.device
                        with torch.no_grad():
                            bt_1 = torch.as_tensor(bone, dtype=torch.float32, device=dev_k)[None]
                            H_1 = torch.tensor([float(H)], dtype=torch.float32, device=dev_k)
                            q_o1 = torch.as_tensor(q_out[t:t + 1], dtype=torch.float32, device=dev_k)
                            R_o1 = torch.as_tensor(R_out[t:t + 1], dtype=torch.float32, device=dev_k)
                            p_o1 = torch.as_tensor(pel_out[t:t + 1], dtype=torch.float32, device=dev_k)
                            kp_o1 = kin.keypoints(*kin.fk(R_o1, kin.pelvis_to_root(R_o1, p_o1, H_1), q_o1, H_1, bt_1), H_1).cpu().numpy()
                            q_c1 = torch.as_tensor(q_c[None], dtype=torch.float32, device=dev_k)
                            R_c1 = torch.as_tensor(R_c[None], dtype=torch.float32, device=dev_k)
                            p_c1 = torch.as_tensor(pel_c[None], dtype=torch.float32, device=dev_k)
                            kp_c1 = kin.keypoints(*kin.fk(R_c1, kin.pelvis_to_root(R_c1, p_c1, H_1), q_c1, H_1, bt_1), H_1).cpu().numpy()
                        _, st_o1 = capsule_self_collision_np(kp_o1, kin.kp_names, height=float(H))
                        _, st_c1 = capsule_self_collision_np(kp_c1, kin.kp_names, height=float(H))
                        if float(st_c1["max_pen_mm"]) <= max(float(st_o1["max_pen_mm"]) + 12.0, 22.0):
                            q_out[t] = q_c
                            R_out[t] = R_c
                            pel_out[t] = pel_c
                            loss_cur[t] = l_c
                            repaired += 1
                            repaired_frames.append(t)
            prev = t

    if repaired > 0:
        R_out = _smooth_R_geodesic(R_out, lam=3.0, iters=2)
        pel_out = _smooth_1d_tridiag(pel_out, lam=1.0)

    if repaired > 0 and on_progress is not None:
        fin = loss_cur[np.isfinite(loss_cur)]
        on_progress({
            "phase": f"Anchor prop (t*={anchor_idx}, fixed {repaired})",
            "phase_id": "anchor_prop",
            "step": 1,
            "total_steps": 1,
            "loss": float(np.median(fin)) if len(fin) > 0 else best_loss,
            "q": q_out,
            "R": R_out,
            "pel": pel_out,
            "bone": np.asarray(bone, dtype=np.float32),
        })

    return q_out, R_out, pel_out, {
        "repaired": repaired,
        "anchor_idx": anchor_idx,
        "best_loss": round(best_loss, 5),
        "repaired_frames": repaired_frames,
    }


def standing_floor_weights(
    kp3_np: np.ndarray,
    q_np: np.ndarray,
    ix: dict[str, int],
    dof_ix: dict[str, int],
    up: np.ndarray,
    kind: str = "",
    fps: float = 30.0,
) -> tuple[float, np.ndarray]:
    """Vrací `(floor_w, floor_w_t)` v `[0.05, 1.0]`: per-frame váha podlahy pro přechody sed↔stoj i akrobacii."""
    T = len(kp3_np)
    if T == 0:
        return 1.0, np.zeros(0, dtype=np.float32)
    k_low = (kind or "").lower()
    if any(tok in k_low for tok in ("sit", "acro", "beam", "gym", "lie", "floor", "jump", "yoga", "kneel", "squat")):
        return 0.05, np.full(T, 0.05, dtype=np.float32)
    wt = np.ones(T, dtype=np.float32)
    w = 1.0
    if "hip_flexion_l" in dof_ix and "hip_flexion_r" in dof_ix:
        hf = np.maximum(q_np[:, dof_ix["hip_flexion_l"]], q_np[:, dof_ix["hip_flexion_r"]])
        wt = np.where(hf > math.radians(55.0), np.minimum(wt, 0.05), wt)
        if float(np.median(hf)) > math.radians(55.0):
            w = min(w, 0.10)
    f_cols = [ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r") if n in ix]
    if f_cols and "hip_l" in ix and "hip_r" in ix:
        pel = 0.5 * (kp3_np[:, ix["hip_l"]] + kp3_np[:, ix["hip_r"]])
        feet_h = (kp3_np[:, f_cols] @ up).min(axis=-1)
        pel_h = pel @ up
        wt = np.where((pel_h - feet_h) < 0.62, np.minimum(wt, 0.05), wt)
        if float(np.median(pel_h - feet_h)) < 0.62:
            w = min(w, 0.10)
        if float(np.std(feet_h)) > 0.18:
            w = min(w, 0.15)
            wt = np.minimum(wt, 0.15)
        if "head_top" in ix:
            hd_h = kp3_np[:, ix["head_top"]] @ up
            wt = np.where((hd_h - pel_h) < 0.15, np.minimum(wt, 0.05), wt)
            if float(np.percentile(hd_h - pel_h, 10)) < 0.15:
                w = min(w, 0.05)
        # Geometrický detektor sedu i při kind="": stacionární pánev + šikmé nohy (>22°) nebo posun kotníků (>0.25 m)
        if "ankle_l" in ix and "ankle_r" in ix:
            vps_med = float(np.median(np.linalg.norm(np.diff(pel, axis=0), axis=-1) * float(fps))) if T > 1 else 0.0
            if vps_med < 0.15:
                v_l = kp3_np[:, ix["ankle_l"]] - kp3_np[:, ix["hip_l"]]
                v_r = kp3_np[:, ix["ankle_r"]] - kp3_np[:, ix["hip_r"]]
                c_l = np.clip((-v_l @ up) / np.maximum(np.linalg.norm(v_l, axis=-1), 1e-6), -1.0, 1.0)
                c_r = np.clip((-v_r @ up) / np.maximum(np.linalg.norm(v_r, axis=-1), 1e-6), -1.0, 1.0)
                leg_ang_deg = 0.5 * (np.degrees(np.arccos(c_l)) + np.degrees(np.arccos(c_r)))
                ank_mid = 0.5 * (kp3_np[:, ix["ankle_l"]] + kp3_np[:, ix["ankle_r"]])
                d_pa = ank_mid - pel
                d_pa_h = d_pa - (d_pa @ up)[:, None] * up[None, :]
                horiz_shift = np.linalg.norm(d_pa_h, axis=-1)
                s_ang = np.clip((leg_ang_deg - 22.0) / 8.0, 0.0, 1.0)
                s_sh = np.clip((horiz_shift - 0.25) / 0.10, 0.0, 1.0)
                low_pel = ((pel_h - feet_h) < 0.78).astype(np.float32)
                sit_s = np.maximum(np.minimum(s_ang, s_sh), low_pel * np.maximum(s_ang, s_sh))
                wt = np.minimum(wt, (1.0 - 0.95 * sit_s).astype(np.float32))
    return float(min(w, float(np.mean(wt)))), wt.astype(np.float32)


def align_upright_rotations(
    R_sm_np: np.ndarray,
    cropped_np: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    ix: dict[str, int],
    fn_np: np.ndarray,
    kind: str = "",
) -> np.ndarray:
    """Předvyrovná počáteční rotaci pánve k `fn_np` na oříznutých snímcích a při silném roll/pitch (>12°) u stojící osoby."""
    R_out = R_sm_np.copy()
    up_w = fn_np.astype(np.float64)
    cos_thr = math.cos(math.radians(12.0))
    allow_full = not any(tok in (kind or "").lower() for tok in ("acro", "beam", "gym", "lie", "floor", "yoga", "sit"))
    head_ks = [ix[k] for k in ("head_top", "nose", "neck") if k in ix]
    foot_ks = [ix[k] for k in ("ankle_l", "ankle_r", "heel_l", "heel_r", "toe_l", "toe_r") if k in ix]
    has_lr_torso = all(k in ix for k in ("hip_l", "hip_r", "shoulder_l", "shoulder_r"))
    hpx = _compute_hpx(uv_obs, w_obs, None) if has_lr_torso else None
    R_flip180 = 2.0 * np.outer(up_w, up_w) - np.eye(3, dtype=np.float64)
    flip_flags = np.zeros(len(R_out), dtype=bool)
    for ti in range(len(R_out)):
        do_align = bool(cropped_np[ti])
        if not do_align and allow_full and head_ks and foot_ks:
            if float(np.dot(R_out[ti, :, 1].astype(np.float64), up_w)) < cos_thr:
                hk = [k for k in head_ks if w_obs[ti, k] > 0.3]
                fk = [k for k in foot_ks if w_obs[ti, k] > 0.3]
                if hk and fk:
                    hy, hx = float(np.mean(uv_obs[ti, hk, 1])), float(np.mean(uv_obs[ti, hk, 0]))
                    fy, fx = float(np.mean(uv_obs[ti, fk, 1])), float(np.mean(uv_obs[ti, fk, 0]))
                    if (fy - hy) > max(30.0, 1.2 * abs(fx - hx)):
                        do_align = True
        if do_align:
            Ri = R_out[ti].astype(np.float64)
            fwd = Ri[:, 2] - float(np.dot(Ri[:, 2], up_w)) * up_w
            fnorm = float(np.linalg.norm(fwd))
            if fnorm <= 1e-4:
                right = Ri[:, 0] - float(np.dot(Ri[:, 0], up_w)) * up_w
                rnorm = float(np.linalg.norm(right))
                if rnorm > 1e-4:
                    right /= rnorm
                    fwd = np.cross(right, up_w)
                    fnorm = float(np.linalg.norm(fwd))
            if fnorm > 1e-4:
                fwd /= fnorm
                right = np.cross(up_w, fwd)
                rnorm = float(np.linalg.norm(right))
                if rnorm > 1e-4:
                    right /= rnorm
                    fwd = np.cross(right, up_w)
                    R_out[ti] = np.column_stack([right, up_w, fwd]).astype(np.float32)
        if has_lr_torso and hpx is not None:
            ihl, ihr, isl, isr = ix["hip_l"], ix["hip_r"], ix["shoulder_l"], ix["shoulder_r"]
            if min(w_obs[ti, ihl], w_obs[ti, ihr], w_obs[ti, isl], w_obs[ti, isr]) > 0.35:
                wo = float((uv_obs[ti, ihl, 0] - uv_obs[ti, ihr, 0]) + (uv_obs[ti, isl, 0] - uv_obs[ti, isr, 0]))
                thr_wo = 0.14 * float(hpx[ti])
                r22 = float(R_out[ti, 2, 2])
                if (wo < -thr_wo and r22 < -0.25) or (wo > thr_wo and r22 > 0.25):
                    flip_flags[ti] = True
    # Časová hystereze pro 180° flip (brání nespojitým 1-snímkovým skokům v chůzi/otočkách)
    if flip_flags.any():
        min_run = min(5, max(1, len(R_out)))
        i = 0
        any_flipped = False
        while i < len(R_out):
            if not flip_flags[i]:
                i += 1
                continue
            j = i
            while j < len(R_out) and flip_flags[j]:
                j += 1
            if (j - i) >= min_run:
                for ti in range(i, j):
                    R_out[ti] = (R_flip180 @ R_out[ti].astype(np.float64)).astype(np.float32)
                any_flipped = True
            i = j
        if any_flipped and len(R_out) >= 3:
            R_out = _smooth_R_geodesic(R_out, lam=2.0, iters=1)
    return R_out


def adaptive_tilt_rate_deg_s(
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    ix: dict[str, int],
    hpx_arr: np.ndarray,
    base_rate: float,
) -> float:
    """Při širokých gestech paží (`max_arm_span > 0.28 * hpx`) uvolní `max_tilt_rate_deg_s` na 55 °/s."""
    if base_rate <= 0.0 or base_rate >= 55.0:
        return float(base_rate)
    hpx_safe = np.maximum(np.asarray(hpx_arr, dtype=np.float64), 50.0)
    max_span = 0.0
    for s in ("l", "r"):
        iw, ish = ix.get(f"wrist_{s}"), ix.get(f"shoulder_{s}")
        if iw is not None and ish is not None:
            ok = (w_obs[:, iw] > 0.35) & (w_obs[:, ish] > 0.35)
            if ok.any():
                span = np.abs(uv_obs[ok, iw, 0] - uv_obs[ok, ish, 0]) / hpx_safe[ok]
                max_span = max(max_span, float(np.max(span)))
    return 55.0 if max_span > 0.28 else float(base_rate)


def compute_frontal_ratio(R_np: np.ndarray) -> float:
    """Medián `|R[:, 2, 2]|` (1.0 = čelem/zády ke kameře, < 0.45 = silný boční profil)."""
    if len(R_np) == 0:
        return 1.0
    return float(np.median(np.abs(np.asarray(R_np, dtype=np.float64)[:, 2, 2])))


def silhouette_pose_accept_gate(
    kin: Kin,
    idx: list[int],
    kp_before_np: np.ndarray,
    q_after: np.ndarray,
    R_after: np.ndarray,
    pel_after: np.ndarray,
    bone_after: np.ndarray,
    uv_obs: np.ndarray | None,
    w_obs: np.ndarray | None,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    h_px_list: list[float],
    mask_scale: float,
    H: float,
    sil_loss_before: float | None = None,
    sil_loss_after: float | None = None,
    *,
    mesh=None,
    q_before: np.ndarray | None = None,
    R_before: np.ndarray | None = None,
    pel_before: np.ndarray | None = None,
    bone_before: np.ndarray | None = None,
    girth_before: np.ndarray | None = None,
    girth_after: np.ndarray | None = None,
    sdf_tensors: list[torch.Tensor] | None = None,
    on_progress=None,
) -> bool:
    """Zero-regression accept gate po Kolu 2a/2b: kontroluje reálné rasterizované IoU, 2D `kp_err` a kolize."""
    n = len(idx)
    if n == 0:
        return True
    dev = kin.offset.device
    with torch.no_grad():
        qt = torch.as_tensor(q_after[idx], dtype=torch.float32, device=dev)
        Rt = torch.as_tensor(R_after[idx], dtype=torch.float32, device=dev)
        pt = torch.as_tensor(pel_after[idx], dtype=torch.float32, device=dev)
        bt = torch.as_tensor(bone_after, dtype=torch.float32, device=dev)[None].expand(n, -1)
        Hh = torch.full((n,), float(H), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(Rt, kin.pelvis_to_root(Rt, pt, Hh), qt, Hh, bt)
        kp_after_np = kin.keypoints(Rw, Pw, sf, Hh).cpu().numpy()

    def _reject() -> bool:
        if on_progress is not None and q_before is not None and R_before is not None and pel_before is not None:
            on_progress({
                "phase": "Kolo 2b (kept pre-sil)",
                "phase_id": "sil_pose",
                "step": 1,
                "total_steps": 1,
                "loss": float(sil_loss_before) if sil_loss_before is not None else 0.0,
                "q": np.asarray(q_before, dtype=np.float32),
                "R": np.asarray(R_before, dtype=np.float32),
                "pel": np.asarray(pel_before, dtype=np.float32),
                "bone": np.asarray(bone_before, dtype=np.float32) if bone_before is not None else np.asarray(bone_after, dtype=np.float32),
                "girth": np.asarray(girth_before, dtype=np.float32) if girth_before is not None else None,
            })
        return False

    iou_b, iou_a = None, None
    if (
        mesh is not None
        and sdf_tensors is not None
        and len(sdf_tensors) == n
        and q_before is not None
        and R_before is not None
        and pel_before is not None
        and bone_before is not None
    ):
        faces_np = np.asarray(getattr(mesh, "T", None))
        if faces_np is not None and faces_np.ndim == 2:
            with torch.no_grad():
                qb_t = torch.as_tensor(q_before[idx], dtype=torch.float32, device=dev)
                Rb_t = torch.as_tensor(R_before[idx], dtype=torch.float32, device=dev)
                pb_t = torch.as_tensor(pel_before[idx], dtype=torch.float32, device=dev)
                bb_t = torch.as_tensor(bone_before, dtype=torch.float32, device=dev)[None].expand(n, -1)
                gb_t = (
                    torch.as_tensor(girth_before, dtype=torch.float32, device=dev)[None].expand(n, -1)
                    if girth_before is not None else None
                )
                ga_t = (
                    torch.as_tensor(girth_after, dtype=torch.float32, device=dev)[None].expand(n, -1)
                    if girth_after is not None else None
                )
                Vb = mesh.vertices(Rb_t, mesh.k.pelvis_to_root(Rb_t, pb_t, Hh), qb_t, Hh, bone=bb_t, girth=gb_t).cpu().numpy()
                Va = mesh.vertices(Rt, mesh.k.pelvis_to_root(Rt, pt, Hh), qt, Hh, bone=bt, girth=ga_t).cpu().numpy()
            I3 = np.eye(3, dtype=np.float64)
            Z3 = np.zeros(3, dtype=np.float64)
            ib_list, ia_list = [], []
            over_top_b_list, over_top_a_list = [], []
            for j, ti in enumerate(idx):
                gt_m = sdf_tensors[j][0, 0].detach().cpu().numpy() < 0.0
                hm, wm = gt_m.shape[:2]
                mb, _, _ = _rasterize_dqs_mesh(
                    Vb[j], faces_np, I3, Z3, float(f_t[ti]), float(f_t[ti]),
                    float(cx_t[ti]), float(cy_t[ti]), float(mask_scale), wm, hm,
                )
                ma, _, _ = _rasterize_dqs_mesh(
                    Va[j], faces_np, I3, Z3, float(f_t[ti]), float(f_t[ti]),
                    float(cx_t[ti]), float(cy_t[ti]), float(mask_scale), wm, hm,
                )
                mb_b, ma_b = mb > 0, ma > 0
                ub = int((mb_b | gt_m).sum())
                ua = int((ma_b | gt_m).sum())
                if ub > 0 and ua > 0:
                    ib_list.append(float((mb_b & gt_m).sum()) / float(ub))
                    ia_list.append(float((ma_b & gt_m).sum()) / float(ua))
                if not bool(gt_m[:2, :].any()) and gt_m.any() and mb_b.any() and ma_b.any():
                    gy0 = float(np.nonzero(gt_m)[0].min())
                    hp_j = max(float(h_px_list[j]), 24.0)
                    over_top_b_list.append(max(0.0, (gy0 - float(np.nonzero(mb_b)[0].min())) / hp_j))
                    over_top_a_list.append(max(0.0, (gy0 - float(np.nonzero(ma_b)[0].min())) / hp_j))
            crown_gain = (
                float(np.mean(over_top_b_list) - np.mean(over_top_a_list))
                if (over_top_b_list and over_top_a_list) else 0.0
            )
            if ib_list and ia_list:
                iou_b = float(np.mean(ib_list))
                iou_a = float(np.mean(ia_list))
                if iou_a < iou_b - 0.010 and crown_gain < 0.012:
                    return _reject()
                if crown_gain < -0.018 and iou_a < iou_b + 0.025:
                    return _reject()

    err_b, err_a = None, None
    if uv_obs is not None and w_obs is not None:
        uv_s = np.asarray(uv_obs[idx], dtype=np.float64)
        w_s = np.asarray(w_obs[idx], dtype=np.float64)
        w_sum = max(float(w_s.sum()), 1e-6)
        hpx_s = np.maximum(np.asarray(h_px_list, dtype=np.float64) / max(float(mask_scale), 1e-6), 50.0)[:, None]
        fa = np.asarray(f_t[idx], dtype=np.float64)[:, None]
        ca = np.asarray(cx_t[idx], dtype=np.float64)[:, None]
        da = np.asarray(cy_t[idx], dtype=np.float64)[:, None]

        def _kp_err(kp3: np.ndarray) -> float:
            zc = np.maximum(kp3[..., 2], 0.1)
            uv = np.stack([fa * kp3[..., 0] / zc + ca, fa * kp3[..., 1] / zc + da], axis=-1)
            return float((w_s * (np.linalg.norm(uv - uv_s, axis=-1) / hpx_s)).sum() / w_sum)

        err_b = _kp_err(kp_before_np)
        err_a = _kp_err(kp_after_np)
        iou_gain = (iou_a - iou_b) if (iou_a is not None and iou_b is not None) else 0.0
        if err_a > err_b * 1.18 and (err_a - err_b) > 0.004 and iou_gain < 0.03:
            return _reject()

    _, st_b = capsule_self_collision_np(kp_before_np, kin.kp_names, height=float(H))
    _, st_a = capsule_self_collision_np(kp_after_np, kin.kp_names, height=float(H))
    coll_inc_mm = float(st_a["max_pen_mm"]) - float(st_b["max_pen_mm"])
    if coll_inc_mm > 25.0:
        iou_gain = (iou_a - iou_b) if (iou_a is not None and iou_b is not None) else 0.0
        small_sil_gain = (
            (iou_gain < 0.02)
            and (
                sil_loss_before is None
                or sil_loss_after is None
                or sil_loss_after > 0.85 * sil_loss_before
            )
        )
        small_kp_gain = err_b is None or err_a is None or err_a >= 0.85 * err_b
        if small_sil_gain and small_kp_gain:
            return _reject()
    return True
