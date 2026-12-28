"""Dvoukolové siluetové dotažení tvaru (Kolo 2a) a pózy (Kolo 2b) proti SDF masky popředí."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from avatar_one.sdk.body.constants import BONE_HI, BONE_LO, GIRTH_HI, GIRTH_LO, sanitize_body_shape
from avatar_one.sdk.body.kin import rotvec_to_R
from avatar_one.sdk.core.bspline import _bspline_basis
from avatar_one.sdk.nn.anchor_propagate import compute_frontal_ratio, silhouette_pose_accept_gate
from avatar_one.sdk.nn.refine_stages.detections import _estimate_full_hpx, _lower_body_visibility
from avatar_one.sdk.nn.refine_stages.head_eye_seating import (
    apply_silhouette_face_weights,
    crown_top_seating_loss,
    extract_mesh_face_vids_torch,
    hair_neck_zone_mask,
    mesh_face_2d_loss,
    neck_clavicle_preserve_loss,
    precompute_silhouette_targets,
)
from avatar_one.sdk.nn.refine_stages.posture_priors import (
    _normalize_floor_n, _standing_floor_weight, _torso_twist_loss, _vertical_balance_loss,
)
from avatar_one.sdk.physics.contour_slices import (
    exp_frame_aggregate, part_and_slice_contour_loss_torch, vertex_part_indices,
)
from avatar_one.sdk.physics.losses import capsule_self_collision_torch


def refine_shape_silhouette(
    q_in: np.ndarray,
    R_in: np.ndarray,
    pel_in: np.ndarray,
    bone_in: np.ndarray,
    girth_in: np.ndarray,
    frames: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    masks: dict[int, np.ndarray],
    mask_scale: float,
    mesh,
    H: float = 1.70,
    uv_obs: np.ndarray | None = None,
    w_obs: np.ndarray | None = None,
    floor_n: np.ndarray | None = None,
    kind: str = "",
    steps_shape: int = 20,
    steps_pose: int = 18,
    n_frames: int = 18,
    lock_shape: bool = False,
    on_progress=None,
    progress_every: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dvoukolové siluetové dotažení tvaru (Kolo 2a) a pózy (Kolo 2b) přímo proti masce popředí.

    Portováno z `ithaca-avatar4` (9ebf525 + 55c109d + d0bc98c) nad nativním DQS `Mesh` a
    `part_and_slice_contour_loss_torch` (vč. symetrické penalizace `nedoplni_rezy`).

    Vrací `(q_out, R_out, pel_out, bone_out, girth_out)` v OpenCV souřadnicích kamery.
    """
    T = len(q_in)
    q_out = np.asarray(q_in, dtype=np.float32).copy()
    R_out = np.asarray(R_in, dtype=np.float32).copy()
    pel_out = np.asarray(pel_in, dtype=np.float32).copy()
    bone_out = np.asarray(bone_in, dtype=np.float32).copy()
    girth_out = np.asarray(girth_in, dtype=np.float32).copy()

    if T < 2 or not masks or (steps_shape <= 0 and steps_pose <= 0):
        return q_out, R_out, pel_out, bone_out, girth_out

    valid = [i for i in range(T) if int(frames[i]) in masks and np.asarray(masks[int(frames[i])]).any()]
    if len(valid) < 2:
        return q_out, R_out, pel_out, bone_out, girth_out

    n_eff = min(len(valid), max(8, min(int(n_frames), max(12, T // 6))))
    idx = sorted({valid[int(x)] for x in np.linspace(0, len(valid) - 1, n_eff)})
    n = len(idx)
    dev = mesh.k.offset.device
    sc_m = float(mask_scale)

    # Předvýpočet SDF a vnitřních bodů masky pro vybrané snímky (v % výšky siluety)
    # Bezregresní frustum pravidlo: na celotělových snímcích (`not is_cropped`) zůstává výpočet bitově shodný;
    # na oříznutých snímcích (`is_cropped`) se použije border-open SDF + měkký soft-frustum jen na dotčených hranách.
    _m0 = np.asarray(masks[int(frames[idx[0]])]).shape[:2]
    vis_lower_sil = _lower_body_visibility(
        w_obs, {nm: i for i, nm in enumerate(mesh.k.kp_names)}, uv_obs=uv_obs,
        img_w=_m0[1] / sc_m if sc_m > 0 else None, img_h=_m0[0] / sc_m if sc_m > 0 else None,
    ) if w_obs is not None else np.ones(T, dtype=np.float32)
    hpx_sil_est = _estimate_full_hpx(uv_obs, w_obs, {nm: i for i, nm in enumerate(mesh.k.kp_names)}) * sc_m if (uv_obs is not None and w_obs is not None) else None

    ix_sil = {nm: j for j, nm in enumerate(mesh.k.kp_names)}
    (
        sdf_tensors, inner_pts, h_px_list, w_mask_list, h_mask_list,
        y_top_gt_list, crop_borders_list, is_cropped_list,
    ) = precompute_silhouette_targets(
        idx, frames, masks, sc_m, pel_out, f_t, float(H),
        vis_lower_sil, hpx_sil_est, uv_obs, w_obs, ix_sil, dev,
    )

    part_idx = vertex_part_indices(mesh).to(dev)
    upper_body_mask = part_idx <= 2  # hlava, trup, nadlokti
    hair_zone = hair_neck_zone_mask(mesh, dev)
    face_vids = extract_mesh_face_vids_torch(mesh, dev)
    ix = {nm: i for i, nm in enumerate(mesh.k.kp_names)}
    dof_ix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    fn_np = _normalize_floor_n(floor_n)
    fn_t = torch.as_tensor(fn_np, dtype=torch.float32, device=dev)

    qt = torch.as_tensor(q_out[idx], dtype=torch.float32, device=dev)
    Rt = torch.as_tensor(R_out[idx], dtype=torch.float32, device=dev)
    pel_s0 = torch.as_tensor(pel_out[idx], dtype=torch.float32, device=dev)
    Hh = torch.full((n,), float(H), dtype=torch.float32, device=dev)

    fa = torch.as_tensor(f_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]
    ca = torch.as_tensor(cx_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]
    da = torch.as_tensor(cy_t[idx] * sc_m, dtype=torch.float32, device=dev)[:, None]

    def _crown_top_loss_j(v_j: torch.Tensor, z_j: torch.Tensor, j: int, w_fr: torch.Tensor | None = None) -> torch.Tensor:
        return crown_top_seating_loss(
            v_j, z_j, y_top_gt_list[j], h_px_list[j], crop_borders_list[j][0], upper_body_mask, w_fr=w_fr,
        )

    def _sil_frame_losses(Vt: torch.Tensor, Nr: torch.Tensor) -> list[torch.Tensor]:
        z_v = Vt[..., 2].clamp(min=0.1)
        u_v = fa * Vt[..., 0] / z_v + ca
        v_v = fa * Vt[..., 1] / z_v + da
        ls: list[torch.Tensor] = []
        for j in range(n):
            wm_j, hm_j = w_mask_list[j], h_mask_list[j]
            gx = (u_v[j] / wm_j) * 2.0 - 1.0
            gy = (v_v[j] / hm_j) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1)[None, None]
            sdf_val = F.grid_sample(
                sdf_tensors[j], grid, mode="bilinear", padding_mode="border", align_corners=False
            )[0, 0, 0]
            # Asymetrický SDF v oblasti hlavy, krku a horních ramen: náš mesh má vždy holý anatomický krk,
            # takže pokud předloha ve videu zakrývá krk vlasy (sdf_val < 0), netrestáme krk za to, že je užší než vlasy;
            # přečnívání meshe VEN ze siluety (sdf_val > 0) zůstává plně penalizováno.
            sdf_rim = torch.where(hair_zone & (sdf_val < 0.0), sdf_val.clamp(min=-1.0) * 0.12, sdf_val)
            w_rim = torch.exp(-(Nr[j, :, 2] / 0.25) ** 2)
            if is_cropped_list[j]:
                ct, cb, cl, cr = crop_borders_list[j]
                s_px = max(2.0, 0.015 * min(wm_j, hm_j))
                m_crop = max(4.0, 0.03 * min(wm_j, hm_j))
                u_det, v_det, z_det = u_v[j].detach(), v_v[j].detach(), Vt[j, :, 2].detach()
                w_fr = (z_det > 0.15).to(dtype=Vt.dtype)
                # Měkký soft-frustum JEN na skutečně oříznutých hranách (na neoříznutých hranách = 1.0)
                if cl:
                    w_fr = w_fr * torch.sigmoid((u_det - m_crop) / s_px)
                if cr:
                    w_fr = w_fr * torch.sigmoid(((wm_j - m_crop) - u_det) / s_px)
                if ct:
                    w_fr = w_fr * torch.sigmoid((v_det - m_crop) / s_px)
                if cb:
                    w_fr = w_fr * torch.sigmoid(((hm_j - m_crop) - v_det) / s_px)
                w_rim_eff = w_rim * w_fr
                loss_rim = (w_rim_eff * (sdf_rim ** 2)).sum() / w_rim_eff.sum().clamp(min=1.0)
                ps = part_and_slice_contour_loss_torch(
                    u_v[j], v_v[j], sdf_rim, w_rim, part_idx=part_idx, n_horiz=24, n_vert=12,
                    slice_thr_pct=1.5, vertex_weight=w_fr, under_weight=0.10,
                )
                loss_out = (w_fr * (F.relu(sdf_val) ** 2)).sum() / w_fr.sum().clamp(min=1.0)
                loss_crown = _crown_top_loss_j(v_v[j], Vt[j, :, 2], j, w_fr=w_fr)
                loss_in = Vt.new_zeros(())
                if inner_pts[j] is not None:
                    vis_idx = torch.nonzero(w_fr > 0.25, as_tuple=False).reshape(-1)
                    if len(vis_idx) >= 16:
                        sel_v = vis_idx[::max(1, len(vis_idx) // 256)]
                        uv_sub_in = torch.stack([u_v[j, sel_v], v_v[j, sel_v]], dim=-1)
                        d_in = torch.cdist(inner_pts[j], uv_sub_in).amin(dim=1) * (100.0 / h_px_list[j])
                        loss_in = (F.relu(d_in - 1.5) ** 2).mean()
                ls.append(0.05 * (loss_rim + 0.45 * ps["casti_exp"] + 0.45 * ps["rezy_exp"] + 0.35 * loss_out + loss_crown + 0.20 * loss_in))
            else:
                loss_rim = (w_rim * (sdf_rim ** 2)).sum() / w_rim.sum().clamp(min=1.0)
                ps = part_and_slice_contour_loss_torch(
                    u_v[j], v_v[j], sdf_rim, w_rim, part_idx=part_idx, n_horiz=24, n_vert=12,
                    slice_thr_pct=1.5,
                )
                loss_out = (F.relu(sdf_val) ** 2).mean()
                loss_crown = _crown_top_loss_j(v_v[j], Vt[j, :, 2], j, w_fr=None)
                loss_in = Vt.new_zeros(())
                if inner_pts[j] is not None:
                    uv_sub_in = torch.stack([u_v[j, ::4], v_v[j, ::4]], dim=-1)
                    d_in = torch.cdist(inner_pts[j], uv_sub_in).amin(dim=1) * (100.0 / h_px_list[j])
                    loss_in = (F.relu(d_in - 1.5) ** 2).mean()
                # Škálování 0.05 převede siluetový loss (% výšky) na řád 0.1–2.0 v rovnováze s 2D kotvou a regularizací
                ls.append(0.05 * (loss_rim + 0.45 * ps["casti_exp"] + 0.45 * ps["rezy_exp"] + 0.35 * loss_out + loss_crown + 0.45 * loss_in))
        return ls

    # --- Kolo 2a: kalibrace tvaru (obvody, délky kostí), hloubky Z a XY usazení proti siluetě + 2D očím ---
    b_san0, g_san0 = sanitize_body_shape(bone_out, girth_out)
    if b_san0 is not None:
        bone_out = b_san0
    if g_san0 is not None:
        girth_out = g_san0
    g_abs_lo = torch.as_tensor(GIRTH_LO[: len(girth_out)], dtype=torch.float32, device=dev)
    g_abs_hi = torch.as_tensor(GIRTH_HI[: len(girth_out)], dtype=torch.float32, device=dev)
    b_abs_lo = torch.as_tensor(BONE_LO[: len(bone_out)], dtype=torch.float32, device=dev)
    b_abs_hi = torch.as_tensor(BONE_HI[: len(bone_out)], dtype=torch.float32, device=dev)
    lo_g, hi_g = torch.log(g_abs_lo), torch.log(g_abs_hi)
    lo_z, hi_z = (math.log(0.95), math.log(1.06)) if any(is_cropped_list) else (math.log(0.86), math.log(1.14))
    wide_b = {0, 5}
    lo_b = torch.tensor([math.log(0.90 if i in wide_b else 0.92) for i in range(len(bone_out))],
                        dtype=torch.float32, device=dev)
    hi_b = torch.tensor([math.log(1.10 if i in wide_b else 1.08) for i in range(len(bone_out))],
                        dtype=torch.float32, device=dev)

    eff_lock_shape = bool(lock_shape) or (compute_frontal_ratio(R_out[idx]) < 0.60)
    log_g0 = torch.log(torch.as_tensor(girth_out, dtype=torch.float32, device=dev).clamp(g_abs_lo, g_abs_hi)).clamp(lo_g, hi_g)
    log_g = log_g0.clone().detach().requires_grad_(not eff_lock_shape)
    log_sz = torch.tensor(0.0, dtype=torch.float32, device=dev, requires_grad=True)
    dp_xy_a = torch.zeros(2, dtype=torch.float32, device=dev, requires_grad=True)
    dp_xy_lim_a = 0.12
    log_b = torch.zeros(len(bone_out), dtype=torch.float32, device=dev, requires_grad=not eff_lock_shape)
    bone_base = torch.as_tensor(bone_out, dtype=torch.float32, device=dev).clamp(b_abs_lo, b_abs_hi)
    with torch.no_grad():
        kp_in_np = mesh.k.keypoints(*mesh.k.fk(Rt, mesh.k.pelvis_to_root(Rt, pel_s0, Hh), qt, Hh, bone_base[None].expand(n, -1)), Hh).cpu().numpy()

    uv_sub_a, w_sub_a_raw, w_sub_a, hpx_sub_a = None, None, None, None
    if uv_obs is not None and w_obs is not None:
        uv_sub_a = torch.as_tensor(np.asarray(uv_obs[idx], dtype=np.float32) * sc_m, dtype=torch.float32, device=dev)
        w_sub_a_raw = torch.as_tensor(np.asarray(w_obs[idx], dtype=np.float32), dtype=torch.float32, device=dev)
        hpx_sub_a = torch.as_tensor(h_px_list, dtype=torch.float32, device=dev)[:, None]
        w_sub_a = apply_silhouette_face_weights(w_sub_a_raw, uv_sub_a, hpx_sub_a, ix)

    if steps_shape > 0:
        opt_p = [{"params": [log_sz, dp_xy_a], "lr": 0.016}]
        if not eff_lock_shape:
            opt_p.append({"params": [log_g], "lr": 0.035})
            opt_p.append({"params": [log_b], "lr": 0.014})
        opt_a = torch.optim.Adam(opt_p)
        n_sa = int(steps_shape)
        for st_a in range(n_sa):
            g_vec = torch.exp(log_g.clamp(lo_g, hi_g)).clamp(g_abs_lo, g_abs_hi)
            b_vec = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b))).clamp(b_abs_lo, b_abs_hi)
            g_cur = g_vec[None].expand(n, -1)
            b_cur = b_vec[None].expand(n, -1)
            sz_cur = torch.exp(log_sz.clamp(lo_z, hi_z))
            dxy_cur = dp_xy_a.clamp(-dp_xy_lim_a, dp_xy_lim_a)
            pel_s = pel_s0 * sz_cur + torch.stack([dxy_cur[0], dxy_cur[1], dxy_cur.new_zeros(())])[None, :]
            rp_s = mesh.k.pelvis_to_root(Rt, pel_s, Hh)
            Vt = mesh.vertices(Rt, rp_s, qt, Hh, bone=b_cur, girth=g_cur)
            Nr = mesh.normals(Vt)
            Rw_s, Pw_s, sf_s = mesh.k.fk(Rt, rp_s, qt, Hh, b_cur)
            kp_s = mesh.k.keypoints(Rw_s, Pw_s, sf_s, Hh)
            L_coll = capsule_self_collision_torch(kp_s, mesh.k.kp_names, height=float(H))
            ls = _sil_frame_losses(Vt, Nr)
            L_2d_shape = Vt.new_zeros(())
            if uv_sub_a is not None and w_sub_a is not None and hpx_sub_a is not None:
                z_ks = kp_s[..., 2].clamp(min=0.1)
                uv_ks = torch.stack([fa * kp_s[..., 0] / z_ks + ca, fa * kp_s[..., 1] / z_ks + da], dim=-1)
                d2_ks = (uv_ks - uv_sub_a).norm(dim=-1) / hpx_sub_a
                h2_ks = torch.where(d2_ks < 0.02, 0.5 * d2_ks * d2_ks / 0.02, d2_ks - 0.01)
                L_2d_shape = (w_sub_a * h2_ks).sum() / w_sub_a.sum().clamp(min=1.0)
            L_face_a = mesh_face_2d_loss(Vt, face_vids, fa, ca, da, uv_sub_a, w_sub_a_raw, hpx_sub_a, ix)
            loss_a = (
                exp_frame_aggregate(torch.stack(ls))
                + 15.0 * L_2d_shape
                + 14.0 * L_face_a
                + 1.5 * L_coll
                + 0.06 * (log_g - log_g0).pow(2).mean()
                + 0.18 * log_sz.pow(2)
                + 0.80 * dxy_cur.pow(2).sum()
                + 0.28 * log_b.pow(2).mean()
            )
            if not torch.isfinite(loss_a):
                break
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            if on_progress is not None and (st_a == 0 or (st_a + 1) % max(1, int(progress_every)) == 0 or st_a == n_sa - 1):
                with torch.no_grad():
                    sz_snap = float(torch.exp(log_sz.clamp(lo_z, hi_z)).item())
                    dxy_snap = dp_xy_a.clamp(-dp_xy_lim_a, dp_xy_lim_a).cpu().numpy().astype(np.float32)
                    pel_snap = (pel_out * sz_snap).astype(np.float32)
                    pel_snap[:, 0] += dxy_snap[0]
                    pel_snap[:, 1] += dxy_snap[1]
                    g_snap = torch.exp(log_g.clamp(lo_g, hi_g)).clamp(g_abs_lo, g_abs_hi).cpu().numpy().astype(np.float32) if not eff_lock_shape else girth_out
                    b_snap = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b))).clamp(b_abs_lo, b_abs_hi).cpu().numpy().astype(np.float32) if not eff_lock_shape else bone_out
                    on_progress({
                        "phase": "Kolo 2a (shape)",
                        "phase_id": "sil_shape",
                        "step": st_a + 1,
                        "total_steps": n_sa,
                        "loss": float(loss_a.item()),
                        "q": q_out,
                        "R": R_out,
                        "pel": pel_snap,
                        "bone": b_snap,
                        "girth": g_snap,
                    })

    with torch.no_grad():
        sz_f = float(torch.exp(log_sz.clamp(lo_z, hi_z)).item())
        dxy_f = dp_xy_a.clamp(-dp_xy_lim_a, dp_xy_lim_a).cpu().numpy().astype(np.float32)
        pel_out = (pel_out * sz_f).astype(np.float32)
        pel_out[:, 0] += dxy_f[0]
        pel_out[:, 1] += dxy_f[1]
        if not eff_lock_shape:
            g_np = torch.exp(log_g.clamp(lo_g, hi_g)).clamp(g_abs_lo, g_abs_hi).cpu().numpy().astype(np.float32)
            b_np = (bone_base * torch.exp(log_b.clamp(lo_b, hi_b))).clamp(b_abs_lo, b_abs_hi).cpu().numpy().astype(np.float32)
            b_s, g_s = sanitize_body_shape(b_np, g_np)
            bone_out = b_s if b_s is not None else b_np
            girth_out = g_s if g_s is not None else g_np

    # --- Kolo 2b: celotělové C² B-spline dotažení (q, d_rot, pel) přímo proti obrysu siluety ---
    if steps_pose > 0 and T >= 6:
        B_sil = _bspline_basis(T, stride=6, device=dev)
        B_sub = B_sil[idx]
        M_s = B_sil.shape[1]
        dq_ctrl = torch.zeros((M_s, qt.shape[1]), dtype=torch.float32, device=dev, requires_grad=True)
        dr_ctrl = torch.zeros((M_s, 3), dtype=torch.float32, device=dev, requires_grad=True)
        dp_ctrl = torch.zeros((M_s, 3), dtype=torch.float32, device=dev, requires_grad=True)

        g_fix = torch.as_tensor(girth_out, dtype=torch.float32, device=dev)[None].expand(n, -1)
        b_fix = torch.as_tensor(bone_out, dtype=torch.float32, device=dev)[None].expand(n, -1)
        pel_sub0 = torch.as_tensor(pel_out[idx], dtype=torch.float32, device=dev)

        with torch.no_grad():
            Rw0, Pw0, sf0 = mesh.k.fk(Rt, mesh.k.pelvis_to_root(Rt, pel_sub0, Hh), qt, Hh, b_fix)
            kp0_np = mesh.k.keypoints(Rw0, Pw0, sf0, Hh).cpu().numpy()
        floor_w_s = _standing_floor_weight(kp0_np, q_out[idx], ix, dof_ix, floor_n=fn_np, kind=kind)
        if any(is_cropped_list):
            floor_w_s = float(floor_w_s * float(np.mean(vis_lower_sil[idx])))
        f_cols = [ix[k] for k in ("heel_l", "heel_r", "toe_l", "toe_r") if k in ix]
        f_idx_s = torch.tensor(f_cols, device=dev) if f_cols else None

        uv_sub, w_sub_raw, w_sub, hpx_sub = None, None, None, None
        if uv_obs is not None and w_obs is not None:
            uv_s_np = np.asarray(uv_obs[idx], dtype=np.float32) * sc_m
            w_s_np = np.asarray(w_obs[idx], dtype=np.float32)
            uv_sub = torch.as_tensor(uv_s_np, dtype=torch.float32, device=dev)
            w_sub_raw = torch.as_tensor(w_s_np, dtype=torch.float32, device=dev)
            hpx_sub = torch.as_tensor(h_px_list, dtype=torch.float32, device=dev)[:, None]
            w_sub = apply_silhouette_face_weights(w_sub_raw, uv_sub, hpx_sub, ix)

        # Širší rozsah na pažích (±0.50 rad), pevná ochrana klíčních kostí (±0.06 rad) a krku (±0.10 rad) proti krčení do vlasů
        arm_dof_lim = torch.tensor(
            [
                0.50 if d_.name.startswith(("shoulder_", "elbow_"))
                else (
                    0.06 if d_.name.startswith("sternoclavicular_")
                    else (0.10 if d_.name.startswith(("cervical_", "atlanto_")) else 0.25)
                )
                for d_ in mesh.k.t.dofs
            ],
            dtype=torch.float32, device=dev,
        )[None, :]

        z_med_s = float(np.median(pel_out[idx, 2])) if len(idx) > 0 else 3.0
        dp_lim = torch.tensor([0.08, 0.10, 0.08 * max(1.0, min(10.0, z_med_s / 3.0))], dtype=torch.float32, device=dev)
        sil0_loss: float | None = None
        sil1_loss: float | None = None
        opt_b = torch.optim.Adam([
            {"params": [dq_ctrl], "lr": 0.010},
            {"params": [dr_ctrl], "lr": 0.005},
            {"params": [dp_ctrl], "lr": 0.004},
        ])
        n_sb = int(steps_pose)
        for st_b in range(n_sb):
            dq_s = torch.clamp(B_sub @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim)
            dr_s = (B_sub @ dr_ctrl).clamp(-0.12, 0.12)
            dp_s = torch.clamp(B_sub @ dp_ctrl, min=-dp_lim, max=dp_lim)
            q_cur = (qt + dq_s).clamp(mesh.k.rom_lo, mesh.k.rom_hi)
            R_cur = Rt @ rotvec_to_R(dr_s)
            pel_cur = pel_sub0 + dp_s
            rp_cur = mesh.k.pelvis_to_root(R_cur, pel_cur, Hh)

            Vt = mesh.vertices(R_cur, rp_cur, q_cur, Hh, bone=b_fix, girth=g_fix)
            Nr = mesh.normals(Vt)
            Rw_b, Pw_b, sf_b = mesh.k.fk(R_cur, rp_cur, q_cur, Hh, b_fix)
            kp_b = mesh.k.keypoints(Rw_b, Pw_b, sf_b, Hh)

            ls_b = _sil_frame_losses(Vt, Nr)
            L_2d_a = Vt.new_zeros(())
            if uv_sub is not None and w_sub is not None and hpx_sub is not None:
                z_k = kp_b[..., 2].clamp(min=0.1)
                uv_k = torch.stack([fa * kp_b[..., 0] / z_k + ca, fa * kp_b[..., 1] / z_k + da], dim=-1)
                d2_k = (uv_k - uv_sub).norm(dim=-1) / hpx_sub
                h2_k = torch.where(d2_k < 0.02, 0.5 * d2_k * d2_k / 0.02, d2_k - 0.01)
                L_2d_a = (w_sub * h2_k).sum() / w_sub.sum().clamp(min=1.0)

            L_face_b = mesh_face_2d_loss(Vt, face_vids, fa, ca, da, uv_sub, w_sub_raw, hpx_sub, ix)
            L_neck_b = neck_clavicle_preserve_loss(q_cur, mesh.k)
            L_coll_a = capsule_self_collision_torch(kp_b, mesh.k.kp_names, height=float(H))
            L_rom_a = (torch.relu(mesh.k.rom_lo - (qt + dq_s)) + torch.relu((qt + dq_s) - mesh.k.rom_hi)).pow(2).mean()
            L_tw_a = _torso_twist_loss(kp_b, ix, fn_t, deadzone_deg=10.0)
            L_bal_a = _vertical_balance_loss(kp_b, ix, fn_t, deadzone_m=0.05)
            L_fl_a = Vt.new_zeros(())
            if f_idx_s is not None and floor_w_s > 0.5:
                fh_min = (kp_b[:, f_idx_s] * fn_t[None, None, :]).sum(dim=-1).amin(dim=-1)
                L_fl_a = 20.0 * (fh_min - torch.quantile(fh_min.detach(), 0.1)).pow(2).mean()

            L_reg = 0.45 * dq_ctrl.pow(2).mean() + 2.0 * dr_ctrl.pow(2).mean() + 2.5 * dp_ctrl.pow(2).mean()
            if M_s > 2:
                L_reg = (
                    L_reg
                    + 1.0 * (dq_ctrl[2:] - 2.0 * dq_ctrl[1:-1] + dq_ctrl[:-2]).pow(2).mean()
                    + 5.0 * (dr_ctrl[2:] - 2.0 * dr_ctrl[1:-1] + dr_ctrl[:-2]).pow(2).mean()
                    + 6.0 * (dp_ctrl[2:] - 2.0 * dp_ctrl[1:-1] + dp_ctrl[:-2]).pow(2).mean()
                )
            sil_b = exp_frame_aggregate(torch.stack(ls_b))
            if sil0_loss is None:
                sil0_loss = float(sil_b.item())
            sil1_loss = float(sil_b.item())
            loss_b = (
                sil_b
                + 15.0 * L_2d_a
                + 16.0 * L_face_b
                + 1.5 * L_neck_b
                + 5.0 * L_coll_a
                + 12.0 * L_rom_a
                + floor_w_s * (1.2 * L_tw_a + L_bal_a + L_fl_a)
                + L_reg
            )
            if not torch.isfinite(loss_b):
                break
            opt_b.zero_grad()
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_([dq_ctrl, dr_ctrl, dp_ctrl], 1.0)
            opt_b.step()
            if on_progress is not None and (st_b == 0 or (st_b + 1) % max(1, int(progress_every)) == 0 or st_b == n_sb - 1):
                with torch.no_grad():
                    dq_f = torch.clamp(B_sil @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim).cpu().numpy()
                    dr_f = (B_sil @ dr_ctrl).clamp(-0.12, 0.12)
                    dp_f = torch.clamp(B_sil @ dp_ctrl, min=-dp_lim, max=dp_lim).cpu().numpy()
                    lo_np = mesh.k.rom_lo.cpu().numpy()
                    hi_np = mesh.k.rom_hi.cpu().numpy()
                    q_snap_b = np.clip(q_out + dq_f, lo_np, hi_np).astype(np.float32)
                    R_snap_b = (torch.as_tensor(R_out, device=dev) @ rotvec_to_R(dr_f)).cpu().numpy().astype(np.float32)
                    pel_snap_b = (pel_out + dp_f).astype(np.float32)
                    on_progress({
                        "phase": "Kolo 2b (silhouette)",
                        "phase_id": "sil_pose",
                        "step": st_b + 1,
                        "total_steps": n_sb,
                        "loss": float(loss_b.item()),
                        "q": q_snap_b,
                        "R": R_snap_b,
                        "pel": pel_snap_b,
                        "bone": bone_out,
                        "girth": girth_out,
                    })

        with torch.no_grad():
            dq_full = torch.clamp(B_sil @ dq_ctrl, min=-arm_dof_lim, max=arm_dof_lim).cpu().numpy()
            dr_full = (B_sil @ dr_ctrl).clamp(-0.12, 0.12)
            dp_full = torch.clamp(B_sil @ dp_ctrl, min=-dp_lim, max=dp_lim).cpu().numpy()
            lo_all = mesh.k.rom_lo.cpu().numpy()
            hi_all = mesh.k.rom_hi.cpu().numpy()
            q_out = np.clip(q_out + dq_full, lo_all, hi_all).astype(np.float32)
            R_out = (torch.as_tensor(R_out, device=dev) @ rotvec_to_R(dr_full)).cpu().numpy().astype(np.float32)
            pel_out = (pel_out + dp_full).astype(np.float32)
        if not silhouette_pose_accept_gate(
            mesh.k, idx, kp_in_np, q_out, R_out, pel_out, bone_out, uv_obs, w_obs,
            f_t, cx_t, cy_t, h_px_list, sc_m, float(H), sil_loss_before=sil0_loss, sil_loss_after=sil1_loss,
            mesh=mesh, q_before=q_in, R_before=R_in, pel_before=pel_in, bone_before=bone_in,
            girth_before=girth_in, girth_after=girth_out, sdf_tensors=sdf_tensors, on_progress=on_progress,
        ):
            return (np.asarray(q_in, np.float32).copy(), np.asarray(R_in, np.float32).copy(),
                    np.asarray(pel_in, np.float32).copy(), np.asarray(bone_in, np.float32).copy(),
                    np.asarray(girth_in, np.float32).copy())

    return q_out, R_out, pel_out, bone_out, girth_out
