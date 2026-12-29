"""Čisté trénovací/destilační API `sdk.nn.train` pro `avatar-one` (bez vazeb na staré cesty a web)."""

from __future__ import annotations

import json
import math
import os
import pathlib
from typing import Callable, Sequence

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.nn import losses as L
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.model_sttr import build_cnn_mask_crops
from avatar_one.sdk.nn.refine import _posture_prior_losses, _vertical_balance_loss, clean_detections
from avatar_one.sdk.physics.contour_slices import exp_frame_aggregate
from avatar_one.sdk.physics.losses import (
    capsule_self_collision_np,
    capsule_self_collision_torch,
    com_lateral_centering_loss_torch,
    footprint_map_loss_torch,
    gravity_floor_projection_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    root_rotation_and_pelvis_smoothness_loss_torch,
    standing_knee_ankle_loss_torch,
    weighted_wrist_instability_loss_torch,
)


def prepare_clip_inputs(
    kp2d: np.ndarray,
    score: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    kin: Kin,
    width: float = 1920.0,
    height: float = 1080.0,
    is_cnn: bool = False,
    device="cpu",
    frames: np.ndarray | None = None,
    masks: dict[int, np.ndarray] | None = None,
    mask_scale: float = 1.0,
    crop_hw: tuple[int, int] | None = None,
    is_adaptive: bool = False,
) -> dict:
    """Převede 2D detekce a kameru na vstupní tenzory pro FitNet (1:1 sjednoceno mezi tréninkem a inferencí)."""
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = len(kp2d)
    fr = np.arange(T, dtype=np.int32) if frames is None else np.asarray(frames, dtype=np.int32)
    f_t = np.broadcast_to(np.asarray(f_t, dtype=np.float32), (T,)).copy()
    cx_t = np.broadcast_to(np.asarray(cx_t, dtype=np.float32), (T,)).copy()
    cy_t = np.broadcast_to(np.asarray(cy_t, dtype=np.float32), (T,)).copy()
    kp_c, w_c = clean_detections(kp2d, score, ix, img_w=width, img_h=height)
    flow = np.zeros_like(kp_c)
    fl_m = np.zeros_like(w_c, dtype=np.float32)
    if T > 1:
        fr_diff = np.diff(fr.astype(np.int64))
        pos_d = fr_diff[fr_diff > 0]
        f_step = max(1, int(round(float(np.median(pos_d))))) if len(pos_d) else 1
        no_gap = (fr_diff > 0) & (fr_diff <= f_step)
        fl_m[:-1] = ((w_c[:-1] > 0) & (w_c[1:] > 0) & no_gap[:, None]).astype(np.float32)
        flow[:-1] = np.where(fl_m[:-1, :, None] > 0, kp_c[1:] - kp_c[:-1], 0.0)
    max_dim = max(float(width), float(height), 1.0)
    scale_f = min(1.0, (2.5 * max_dim) / max(float(np.median(f_t)), 1.0))
    f_nn = (f_t * scale_f).astype(np.float32)
    rays = np.stack([
        (kp_c[..., 0] - cx_t[:, None]) / np.maximum(f_nn[:, None], 1.0),
        (kp_c[..., 1] - cy_t[:, None]) / np.maximum(f_nn[:, None], 1.0),
    ], -1) * (w_c > 0)[..., None]
    fl = np.clip(flow / np.maximum(f_nn[:, None, None], 1.0) * 100.0 * fl_m[..., None], -10.0, 10.0)
    kp_in = torch.tensor(np.concatenate([rays, w_c[..., None], fl], -1).reshape(1, T, -1), dtype=torch.float32, device=device)

    cam0 = np.array([
        math.log(max(float(f_nn[0]) / max(height, 1.0), 1e-3)), math.log(0.1), 1.0,
        1.0 / 1.7, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, width / max(height, 1.0),
    ], dtype=np.float32)
    stab = np.zeros((T, 4), dtype=np.float32)
    stab[:, 0] = np.log(np.maximum(f_nn, 1.0) / max(float(f_nn[0]), 1.0))
    stab[:, 1] = (cx_t - cx_t[0]) / max(height, 1.0)
    stab[:, 2] = (cy_t - cy_t[0]) / max(height, 1.0)
    cam_in = torch.tensor(np.concatenate([np.repeat(cam0[None], T, 0), stab], -1)[None], dtype=torch.float32, device=device)
    shape_in = torch.zeros(1, len(FN.SHAPE_IN), dtype=torch.float32, device=device)
    if is_cnn:
        eff_crop = crop_hw if crop_hw is not None else ((128, 128) if is_adaptive else FN.CROP)
        im_in = build_cnn_mask_crops(fr, rays, w_c, f_nn, cx_t, cy_t, masks, mask_scale, crop_hw=eff_crop, device=device)
    else:
        im_in = torch.zeros(1, T, FN.D_VEC_IMG, dtype=torch.float32, device=device)
    return {
        "kp_in": kp_in, "im_in": im_in, "cam_in": cam_in, "shape_in": shape_in,
        "kp2d": torch.tensor(kp_c, dtype=torch.float32, device=device),
        "w2d": torch.tensor(w_c, dtype=torch.float32, device=device),
        "kp_c": kp_c, "w_c": w_c,
        "f_t": torch.tensor(f_t, dtype=torch.float32, device=device),
        "f_nn": f_nn, "scale_f": float(scale_f), "frames": fr,
        "cx_t": torch.tensor(cx_t, dtype=torch.float32, device=device),
        "cy_t": torch.tensor(cy_t, dtype=torch.float32, device=device),
        "img_w": float(max(width, 1.0)),
        "img_h": float(max(height, 1.0)),
    }


def _dof_mirror_map(kin: Kin) -> tuple[np.ndarray, np.ndarray]:
    """Pro libovolnou šablonu v `kin` odvodí exaktní zrcadlovou permutaci a znaménka DOF pro odraz X -> -X."""
    dofs = kin.t.dofs
    n = len(dofs)
    name_to_i = {d.name: i for i, d in enumerate(dofs)}
    perm = np.arange(n, dtype=np.int64)
    sign = np.ones(n, dtype=np.float64)
    for i, d in enumerate(dofs):
        if d.name.endswith("_l"):
            partner = d.name[:-2] + "_r"
        elif d.name.endswith("_r"):
            partner = d.name[:-2] + "_l"
        else:
            partner = d.name
        j = name_to_i.get(partner, i)
        perm[i] = j
        # Při zrcadlení M_x = diag(-1, 1, 1) se osa rotace (pseudovektor) mění jako (ax, -ay, -az)
        a_src = np.asarray(dofs[j].axis, dtype=np.float64)
        a_ref = np.array([a_src[0], -a_src[1], -a_src[2]], dtype=np.float64)
        a_dst = np.asarray(d.axis, dtype=np.float64)
        sign[i] = 1.0 if float(np.dot(a_ref, a_dst)) >= 0.0 else -1.0
    return perm, sign


def _kp_mirror_perm(kin: Kin) -> np.ndarray:
    """Permutace indexů klíčových bodů L <-> R."""
    names = list(kin.kp_names)
    idx = {n: i for i, n in enumerate(names)}
    perm = np.arange(len(names), dtype=np.int64)
    for i, n in enumerate(names):
        if n.endswith("_l") and (n[:-2] + "_r") in idx:
            perm[i] = idx[n[:-2] + "_r"]
        elif n.endswith("_r") and (n[:-2] + "_l") in idx:
            perm[i] = idx[n[:-2] + "_l"]
    return perm


def mirror_motion_clip(clip: MotionClip, kin: Kin) -> MotionClip:
    """Exaktní zrcadlové otočení `MotionClip` (L <-> R, X -> -X) pro symetrický trénink na druhou stranu."""
    from scipy.spatial.transform import Rotation as _Rot

    perm, sign = _dof_mirror_map(kin)
    Mx = np.diag([-1.0, 1.0, 1.0])

    q_arr = np.asarray(clip.q, dtype=np.float64)
    q_mir = q_arr[:, perm] * sign[None, :]

    rp_mir = np.asarray(clip.root_pos, dtype=np.float64).copy()
    rp_mir[:, 0] *= -1.0

    R_root = _Rot.from_rotvec(np.asarray(clip.root_rot, dtype=np.float64)).as_matrix()
    R_root_mir = np.einsum("ij,tjk,kl->til", Mx, R_root, Mx)
    rr_mir = _Rot.from_matrix(R_root_mir).as_rotvec().astype(np.float64)

    gR_mir = Mx @ np.asarray(clip.ground_R, dtype=np.float64) @ Mx
    gsh_mir = np.asarray(clip.ground_shift, dtype=np.float64).copy()
    gsh_mir[0] *= -1.0

    c_pts_mir = None
    if clip.contact_pts is not None:
        cp = np.asarray(clip.contact_pts)
        c_pts_mir = cp[:, [2, 3, 0, 1]].copy() if cp.ndim == 2 and cp.shape[1] == 4 else cp.copy()

    c_feet_mir = None
    if clip.contact_feet is not None:
        cf = np.asarray(clip.contact_feet)
        c_feet_mir = cf[:, [1, 0]].copy() if cf.ndim == 2 and cf.shape[1] == 2 else cf.copy()

    meta = {**clip.meta, "mirrored": not bool(clip.meta.get("mirrored", False))}
    return MotionClip(
        frames=clip.frames.copy(), fps=float(clip.fps), q=q_mir, root_pos=rp_mir, root_rot=rr_mir,
        height=float(clip.height), ground_R=gR_mir, ground_shift=gsh_mir, ground_d=float(clip.ground_d),
        contact_pts=c_pts_mir, contact_feet=c_feet_mir, solver=clip.solver, meta=meta,
    )


def concat_orig_and_mirror_clip(clip: MotionClip, kin: Kin) -> MotionClip:
    """Spojí originální klip (`0..T-1`) a jeho zrcadlově otočený, horizontálně vycentrovaný protějšek (`T..2T-1`)."""
    clip_m = mirror_motion_clip(clip, kin)
    rp_orig = np.asarray(clip.root_pos, dtype=np.float64)
    rp_mir = np.asarray(clip_m.root_pos, dtype=np.float64).copy()
    dx_m = float(rp_orig[:, 0].mean() - rp_mir[:, 0].mean())
    dz_m = float(rp_orig[:, 2].mean() - rp_mir[:, 2].mean())
    rp_mir[:, 0] += dx_m
    rp_mir[:, 2] += dz_m

    c_pts = np.concatenate([clip.contact_pts, clip_m.contact_pts], axis=0) \
        if (clip.contact_pts is not None and clip_m.contact_pts is not None) else None
    c_feet = np.concatenate([clip.contact_feet, clip_m.contact_feet], axis=0) \
        if (clip.contact_feet is not None and clip_m.contact_feet is not None) else None

    meta = {**clip.meta, "orig_and_mirror": True, "orig_frames": int(clip.T), "mirror_shift_x": dx_m, "mirror_shift_z": dz_m}
    return MotionClip(
        frames=np.concatenate([clip.frames, clip.frames], axis=0), fps=float(clip.fps),
        q=np.concatenate([clip.q, clip_m.q], axis=0), root_pos=np.concatenate([rp_orig, rp_mir], axis=0),
        root_rot=np.concatenate([clip.root_rot, clip_m.root_rot], axis=0), height=float(clip.height),
        ground_R=clip.ground_R.copy(), ground_shift=clip.ground_shift.copy(), ground_d=float(clip.ground_d),
        contact_pts=c_pts, contact_feet=c_feet, solver=f"{clip.solver}+mirror", meta=meta,
    )


def mirror_clip_inputs(inputs: dict, kin: Kin) -> dict:
    """Exaktní horizontální zrcadlení 2D vstupů a kamery (`u' = W - u`, L <-> R klíčové body, `R_cw`, `t_cw`)."""
    kp_perm = _kp_mirror_perm(kin)
    dev = inputs["kp_in"].device
    is_cnn = inputs["im_in"].ndim == 5
    img_w = float(inputs.get("img_w", float(inputs["cx_t"].median().item()) * 2.0))
    img_h = float(inputs.get("img_h", 1080.0))

    kp2d = inputs["kp2d"].detach().cpu().numpy().copy()
    w2d = inputs["w2d"].detach().cpu().numpy().copy()
    f_t = inputs["f_t"].detach().cpu().numpy().copy()
    cx_t = inputs["cx_t"].detach().cpu().numpy().copy()
    cy_t = inputs["cy_t"].detach().cpu().numpy().copy()

    kp2d_m = kp2d[:, kp_perm, :].copy()
    valid = w2d[:, kp_perm] > 0.0
    kp2d_m[..., 0] = np.where(valid, img_w - kp2d_m[..., 0], kp2d_m[..., 0])
    w2d_m = w2d[:, kp_perm].copy()
    cx_m = img_w - cx_t

    fr = inputs.get("frames")
    crop_hw = tuple(inputs["im_in"].shape[-2:]) if is_cnn else None
    out = prepare_clip_inputs(
        kp2d_m, w2d_m, f_t, cx_m, cy_t, kin, width=img_w, height=img_h,
        is_cnn=is_cnn, device=dev, frames=fr, crop_hw=crop_hw,
    )
    if is_cnn:
        out["im_in"] = inputs["im_in"].flip(-1).clone()
    if "R_cw" in inputs and "t_cw" in inputs:
        Mx = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32, device=dev))
        out["R_cw"] = Mx @ inputs["R_cw"] @ Mx
        out["t_cw"] = inputs["t_cw"] @ Mx
    return out


def reverse_motion_clip(clip: MotionClip) -> MotionClip:
    """Časově obrácený `MotionClip` (couvání / reverzní pohyb pro tréninkovou augmentaci s 1/2 vahou)."""
    meta = {**clip.meta, "reversed": not bool(clip.meta.get("reversed", False))}
    return MotionClip(
        frames=clip.frames[::-1].copy(), fps=float(clip.fps), q=np.asarray(clip.q)[::-1].copy(),
        root_pos=np.asarray(clip.root_pos)[::-1].copy(), root_rot=np.asarray(clip.root_rot)[::-1].copy(),
        height=float(clip.height), ground_R=clip.ground_R.copy(), ground_shift=clip.ground_shift.copy(),
        ground_d=float(clip.ground_d),
        contact_pts=np.asarray(clip.contact_pts)[::-1].copy() if clip.contact_pts is not None else None,
        contact_feet=np.asarray(clip.contact_feet)[::-1].copy() if clip.contact_feet is not None else None,
        solver=clip.solver, meta=meta,
    )


def reverse_clip_inputs(inputs: dict, kin: Kin) -> dict:
    """Časově obrácené 2D vstupy a kamera (včetně správně přepočítaného toku `flow` pro couvání)."""
    dev = inputs["kp_in"].device
    is_cnn = inputs["im_in"].ndim == 5
    img_w = float(inputs.get("img_w", float(inputs["cx_t"].median().item()) * 2.0))
    img_h = float(inputs.get("img_h", 1080.0))

    kp2d = inputs["kp2d"].detach().cpu().numpy()[::-1].copy()
    w2d = inputs["w2d"].detach().cpu().numpy()[::-1].copy()
    f_t = inputs["f_t"].detach().cpu().numpy()[::-1].copy()
    cx_t = inputs["cx_t"].detach().cpu().numpy()[::-1].copy()
    cy_t = inputs["cy_t"].detach().cpu().numpy()[::-1].copy()

    fr = inputs.get("frames")
    fr_rev = (-np.asarray(fr, dtype=np.int64)[::-1]).astype(np.int32) if fr is not None else None
    crop_hw = tuple(inputs["im_in"].shape[-2:]) if is_cnn else None
    out = prepare_clip_inputs(
        kp2d, w2d, f_t, cx_t, cy_t, kin, width=img_w, height=img_h,
        is_cnn=is_cnn, device=dev, frames=fr_rev, crop_hw=crop_hw,
    )
    if is_cnn:
        out["im_in"] = inputs["im_in"].flip(1).clone()
    if "R_cw" in inputs and "t_cw" in inputs:
        out["R_cw"] = inputs["R_cw"].flip(0).clone()
        out["t_cw"] = inputs["t_cw"].flip(0).clone()
    return out


def _physics_warmup_factor(optimizer, warmup_steps: int, step: int | None) -> float:
    """Lineární warm-up faktor physics regularizérů podle počtu provedených kroků optimizéru."""
    if int(warmup_steps) <= 0:
        return 1.0
    if step is None:
        step = 0
        for st in optimizer.state.values():
            s = st.get("step") if isinstance(st, dict) else None
            if s is not None:
                step = int(float(s))
                break
    return float(min(1.0, max(0, int(step)) / float(warmup_steps)))


def train_step_teacher(
    model,
    optimizer: torch.optim.Optimizer,
    inputs: dict[str, torch.Tensor],
    clip: MotionClip,
    kin: Kin,
    w_q: float = 1.0,
    w_contact: float = 0.2,
    w_reproj: float = 6.0,
    w_collision: float = 2.0,
    w_footprint: float = 1.0,
    w_balance: float = 0.5,
    w_posture: float = 0.3,
    grad_clip: float = 1.0,
    loss_weight: float = 1.0,
    physics_warmup_steps: int = 100,
    physics_step: int | None = None,
) -> dict[str, float]:
    """Jeden trénovací krok destilace FitNet z `MotionClip/1` (`spacetime/1`) s 2D reprojekcí, physics a posturálními lossy.

    Physics/posturální regularizéry (kolize, footprint, balance, postura) se lineárně zahřívají:
    `factor = min(1, step / physics_warmup_steps)` (krok 0 -> 0), kde `step` je počet již provedených kroků
    optimizéru (`physics_step`, jinak odvozeno ze stavu optimizéru). `physics_warmup_steps <= 0` = plná váha ihned.
    Super-lineární physics lossy jinak z náhodné inicializace rozkmitají první Adam kroky.
    """
    model.train()
    phys_f = _physics_warmup_factor(optimizer, physics_warmup_steps, physics_step)
    dev = inputs["kp_in"].device
    out = model(inputs["kp_in"], inputs["im_in"], inputs["cam_in"], inputs["shape_in"])
    q_fit = torch.as_tensor(clip.q, dtype=torch.float32, device=dev)
    c_pts = torch.as_tensor(clip.contact_pts, dtype=torch.float32, device=dev) if clip.contact_pts is not None else None

    # Pravidlo 17 (`ucitel_q`): hladký filtr učitelských snímků
    # w_tc = exp(-pen_3d / 0.05) * sigmoid((22 - twist_deg) / 4)
    loss_dict = L.teacher_loss(out, q_fit, c_pts, kin=kin, w_q=0.0, w_contact=w_contact)
    q_all, _, _, _, conf = FN.unpack(out["hyp"])
    k_sel = conf[0].argmax(-1).detach()
    ar = torch.arange(len(k_sel), device=dev)
    q_pred = q_all[0][ar, k_sel]
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    ilt, itt = dix.get("lumbar_twist"), dix.get("thoracic_twist")
    frame_w = torch.ones(len(q_fit), dtype=torch.float32, device=dev)
    if ilt is not None and itt is not None:
        twist_deg = (q_fit[:, ilt] + q_fit[:, itt]).abs() * (180.0 / math.pi)
        frame_w = frame_w * torch.sigmoid((22.0 - twist_deg) / 4.0)
    with torch.no_grad():
        T_tc = len(q_fit)
        rp_tc = torch.as_tensor(np.asarray(clip.root_pos[:T_tc], np.float32), device=dev)
        rr_tc = rotvec_to_R(torch.as_tensor(np.asarray(clip.root_rot[:T_tc], np.float32), device=dev))
        H_tc = torch.full((T_tc,), float(clip.height), dtype=torch.float32, device=dev)
        Rw_tc, Pw_tc, sf_tc = kin.fk(rr_tc, rp_tc, q_fit, H_tc)
        kp_tc = kin.keypoints(Rw_tc, Pw_tc, sf_tc, H_tc).detach().cpu().numpy()
        pen_tc, _ = capsule_self_collision_np(kp_tc, kin.kp_names, height=float(clip.height))
        pen_t = torch.as_tensor(np.asarray(pen_tc, np.float32), device=dev)
        frame_w = frame_w * torch.exp(-pen_t / 0.05)
    per_frame_q = L.huber(q_pred - q_fit, 0.1).mean(dim=-1)
    l_tq = float(w_q) * (frame_w * per_frame_q).sum() / frame_w.sum().clamp(min=1.0)
    loss_dict["teacher_q"] = l_tq
    tot = loss_dict["total"] + l_tq

    b_log = out["bones"][0, :len(FN.BONES)] if "bones" in out else None
    if b_log is not None:
        l_bones = 0.10 * b_log.pow(2).mean()
        loss_dict["bones_prior"] = l_bones
        tot = tot + l_bones

    need_fk = (w_reproj > 0.0 or w_collision > 0.0 or w_footprint > 0.0 or w_balance > 0.0 or w_posture > 0.0)
    if need_fk:
        w_k = torch.softmax(conf[0], dim=-1)
        q_hat = (w_k.unsqueeze(-1) * q_all[0]).sum(dim=1)
        T = q_hat.shape[0]
        rp_t = torch.as_tensor(np.asarray(clip.root_pos[:T], np.float32), device=dev)
        rr_t = rotvec_to_R(torch.as_tensor(np.asarray(clip.root_rot[:T], np.float32), device=dev))
        Ht = torch.full((T,), float(clip.height), dtype=torch.float32, device=dev)
        bone_hat = torch.exp(b_log).clamp(0.88, 1.12).unsqueeze(0).expand(T, -1) if b_log is not None else None
        Rw, Pw, sf = kin.fk(rr_t, rp_t, q_hat, Ht, bone_hat)
        kp3 = kin.keypoints(Rw, Pw, sf, Ht)
        kp3_p = kin.keypoints(*kin.fk(rr_t, rp_t, q_hat, Ht, bone_hat.detach()), Ht) if bone_hat is not None else kp3
        has_wr = bool(clip.meta.get("has_world_root", True))
        cf_t = torch.as_tensor(np.asarray(clip.contact_feet[:T], np.float32), device=dev) \
            if clip.contact_feet is not None and len(clip.contact_feet) >= T else None

        if w_reproj > 0.0 and "kp2d" in inputs and "w2d" in inputs and "R_cw" in inputs and "t_cw" in inputs:
            R_cw_t = inputs["R_cw"][:T]
            t_cw_t = inputs["t_cw"][:T]
            pc = torch.einsum("tij,tkj->tki", R_cw_t, kp3) + t_cw_t[:, None, :]
            z_c = pc[..., 2].clamp(min=0.15)
            fa = inputs["f_t"][:T, None]
            ca = inputs["cx_t"][:T, None]
            da = inputs["cy_t"][:T, None]
            uv = torch.stack([fa * pc[..., 0] / z_c + ca, fa * pc[..., 1] / z_c + da], dim=-1)
            w2 = inputs["w2d"][:T]
            if float(w2.sum()) > 1.0:
                d2 = (uv - inputs["kp2d"][:T]).norm(dim=-1) / float(inputs.get("img_h", 1080.0))
                h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
                l_rep_frame = (w2 * h2).sum(dim=-1) / w2.sum(dim=-1).clamp(min=1.0)
                l_rep = exp_frame_aggregate(l_rep_frame)
                loss_dict["reproj_2d"] = l_rep
                tot = tot + float(w_reproj) * l_rep
        if w_collision > 0.0:
            l_coll = capsule_self_collision_torch(kp3_p, kin.kp_names, height=float(clip.height))
            loss_dict["collision"] = l_coll
            tot = tot + phys_f * float(w_collision) * l_coll
        if w_footprint > 0.0 and has_wr:
            l_foot = footprint_map_loss_torch(kp3_p, kin.kp_names, contact_feet=cf_t)
            l_ka = standing_knee_ankle_loss_torch(kp3_p, kin.kp_names, fps=float(clip.fps))
            loss_dict["footprint"] = l_foot
            loss_dict["standing_knee_ankle"] = l_ka
            tot = tot + phys_f * float(w_footprint) * (l_foot + 0.35 * l_ka)
        if w_balance > 0.0 and has_wr:
            ix = {n: i for i, n in enumerate(kin.kp_names)}
            up_ground = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
            w_bal = (cf_t[:, 0] * cf_t[:, 1]) if cf_t is not None else None
            dz = 0.04 if w_bal is not None else 0.06
            l_bal = _vertical_balance_loss(kp3_p, ix, up_ground, w_bal=w_bal, deadzone_m=dz)
            loss_dict["balance"] = l_bal
            tot = tot + phys_f * float(w_balance) * l_bal
        if w_posture > 0.0:
            l_hip, l_arm, l_tw = _posture_prior_losses(q_hat, kin)
            if has_wr:
                up_g = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
                l_instab = weighted_wrist_instability_loss_torch(
                    kp3_p, kin.kp_names, floor_n=up_g, height=float(clip.height), fps=float(clip.fps),
                )
                l_couple = head_feet_pelvis_shoulder_coupling_loss_torch(kp3_p, kin.kp_names, height=float(clip.height))
                l_otocka = root_rotation_and_pelvis_smoothness_loss_torch(rr_t, rp_t, fps=float(clip.fps))
                l_grav_fp = gravity_floor_projection_loss_torch(kp3_p, w_still=None, fps=float(clip.fps))
                l_com_lat = com_lateral_centering_loss_torch(kp3_p, kin.kp_names)
                l_post = (
                    l_hip + 0.25 * l_arm + 0.5 * l_tw + 0.45 * l_instab
                    + 0.60 * l_couple + 0.30 * l_otocka + 0.40 * l_grav_fp + 0.50 * l_com_lat
                )
                loss_dict["wrist_instab"] = l_instab
                loss_dict["head_feet_couple"] = l_couple
                loss_dict["otocka"] = l_otocka
                loss_dict["grav_floor_proj"] = l_grav_fp
                loss_dict["com_lat_center"] = l_com_lat
            else:
                l_post = l_hip + 0.25 * l_arm + 0.5 * l_tw
            loss_dict["posture"] = l_post
            tot = tot + phys_f * float(w_posture) * l_post
        loss_dict["total"] = tot
    else:
        loss_dict["total"] = tot

    if float(loss_weight) != 1.0:
        # Váha vzorku (např. 0.5 pro reverzní augmentaci) škáluje jen gradient; hlášený `total` zůstává
        # nevážený, aby byl `loss_start`/`loss_end` srovnatelný mezi různými augmentovanými vzorky.
        tot = tot * float(loss_weight)

    if torch.isfinite(tot):
        optimizer.zero_grad()
        tot.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return {k: float(v.detach().cpu()) for k, v in loss_dict.items()}


_RAG_KIN: Kin | None = None


def _ragdoll_kin() -> Kin:
    """Kešovaná šablona `human-ragdoll` pro 1:1 zarovnání pánve ze starších `.arrays.npz`."""
    global _RAG_KIN
    if _RAG_KIN is None:
        from avatar_one.sdk.core.paths import RAGDOLL_SPECIES_TEMPLATE

        _RAG_KIN = Kin(RAGDOLL_SPECIES_TEMPLATE, device="cpu")
    return _RAG_KIN


def _load_clip_sample(item, kin: Kin, is_cnn: bool, device="cpu", is_adaptive: bool = False) -> tuple[dict[str, torch.Tensor], MotionClip]:
    """Převod jedné položky `clips` (cesta na `.arrays.npz`, dict nebo `(MotionClip, kp2d, score, cam)`) na vstupy + MotionClip."""
    if isinstance(item, (str, os.PathLike)):
        p = pathlib.Path(item)
        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            q_fit = np.asarray(z["q_fit"] if "q_fit" in files else (z["q_track"] if "q_track" in files else z["q"]))
            T = len(q_fit)
            fr = np.asarray(z["frame"]) if "frame" in files else np.arange(T, dtype=np.int32)
            rp = np.asarray(z["root_pos_fit"] if "root_pos_fit" in files else (z["root_pos"] if "root_pos" in files else np.zeros((T, 3), np.float32)))
            rr = np.asarray(z["root_rot_fit"] if "root_rot_fit" in files else (z["root_rot"] if "root_rot" in files else np.zeros((T, 3), np.float32)))
            H_clip = float(np.asarray(z["height"]).reshape(-1)[0]) if "height" in files else 1.7
            sid = ""
            if "skeleton_id" in files:
                sv = z["skeleton_id"]
                sv0 = sv.item() if sv.ndim == 0 else (sv.reshape(-1)[0] if sv.size else "")
                sid = sv0.decode("utf-8", "ignore") if isinstance(sv0, (bytes, np.bytes_)) else str(sv0)
            c_pts = np.asarray(z["contact_pts"]) if "contact_pts" in files else None
            c_feet = np.asarray(z["contact_feet"]) if "contact_feet" in files else None
            fps_val = float(z["fps"]) if "fps" in files else 30.0
            kp2d = np.asarray(z["kp2d_det"][..., :2] if "kp2d_det" in files else z["kp2d"][..., :2])
            sc = np.asarray(z["kp2d_det_score"]) if "kp2d_det_score" in files else np.isfinite(kp2d).all(-1).astype(np.float32)
            f_t = np.asarray(z["cam_fx"]) if "cam_fx" in files else np.full(T, 1200.0, np.float32)
            cx_t = np.asarray(z["cam_cx"]) if "cam_cx" in files else np.full(T, 960.0, np.float32)
            cy_t = np.asarray(z["cam_cy"]) if "cam_cy" in files else np.full(T, 540.0, np.float32)
            rcw_np = np.asarray(z["R_cw"], float)[:T] if {"R_cw", "t_cw"} <= files else None
            tcw_np = np.asarray(z["t_cw"], float)[:T] if {"R_cw", "t_cw"} <= files else None
            hw_tup = (
                (np.asarray(z["head_rot_world"], float), np.asarray(z["head_rot_cam"], float),
                 np.asarray(z["head_pos_world"], float), np.asarray(z["head_pos_cam"], float))
                if (rcw_np is None and {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files) else None
            )
        if getattr(kin.t, "id", "") == "human-ragdoll-avatar" and sid != "human-ragdoll-avatar":
            from scipy.spatial.transform import Rotation as _Rot

            R_fit = _Rot.from_rotvec(np.asarray(rr, dtype=np.float64)).as_matrix()
            pel_w = _ragdoll_kin().root_to_pelvis(R_fit, np.asarray(rp, dtype=np.float64), H_clip)
            rp = kin.pelvis_to_root(R_fit, pel_w, H_clip).astype(np.float32)
        mc = MotionClip(
            frames=fr, fps=fps_val,
            q=q_fit, root_pos=rp, root_rot=rr, height=H_clip,
            contact_pts=c_pts, contact_feet=c_feet, solver="spacetime/1",
            meta={"has_world_root": ("root_rot_fit" in files or "root_rot" in files)},
        )
        est_w = max(64.0, float(np.median(cx_t)) * 2.0)
        est_h = max(64.0, float(np.median(cy_t)) * 2.0)
        masks_c, m_scale = None, 1.0
        if is_cnn:
            from avatar_one.sdk.nn.infer import _load_clip_masks_from_cache

            stem = p.parent.parent.name if p.parent.name == "segments" else p.parent.name
            masks_c, m_scale = _load_clip_masks_from_cache(stem, fr, kp2d, sc)
        inp = prepare_clip_inputs(
            kp2d, sc, f_t, cx_t, cy_t, kin, width=est_w, height=est_h, is_cnn=is_cnn, device=device,
            frames=fr, masks=masks_c, mask_scale=m_scale, is_adaptive=is_adaptive,
        )
        if rcw_np is not None and tcw_np is not None:
            inp["R_cw"] = torch.tensor(rcw_np, dtype=torch.float32, device=device)
            inp["t_cw"] = torch.tensor(tcw_np, dtype=torch.float32, device=device)
        elif hw_tup is not None:
            from scipy.spatial.transform import Rotation as _Rot
            R_hw = _Rot.from_rotvec(hw_tup[0]).as_matrix()
            R_hc = _Rot.from_rotvec(hw_tup[1]).as_matrix()
            R_cw = np.einsum("tij,tkj->tik", R_hc, R_hw)
            t_cw = hw_tup[3] - np.einsum("tij,tj->ti", R_cw, hw_tup[2])
            inp["R_cw"] = torch.tensor(R_cw, dtype=torch.float32, device=device)
            inp["t_cw"] = torch.tensor(t_cw, dtype=torch.float32, device=device)
        return inp, mc

    if isinstance(item, dict):
        mc = item["clip"]
        T = len(mc.q)
        kp2d = item["kp2d"]
        sc = item.get("score", np.isfinite(kp2d).all(-1).astype(np.float32))
        f_t = item.get("f_t", np.full(T, 1200.0, np.float32))
        cx_t = item.get("cx_t", np.full(T, 960.0, np.float32))
        cy_t = item.get("cy_t", np.full(T, 540.0, np.float32))
        inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, is_cnn=is_cnn, device=device, frames=mc.frames, is_adaptive=is_adaptive)
        return inp, mc

    mc, kp2d, sc, cam = item
    f_t, cx_t, cy_t = cam
    inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, is_cnn=is_cnn, device=device, frames=mc.frames, is_adaptive=is_adaptive)
    return inp, mc


def discover_corpus_clips(
    clips_index_path: str | os.PathLike | None = None,
    extra_clips: Sequence[str | os.PathLike] | None = None,
    min_frames: int = 12,
    extra_boost: float = 2.0,
) -> tuple[list[pathlib.Path], list[float], list[str]]:
    """Načte celý korpus dostupných `.arrays.npz` klipů z `clips_index.json` + případné nové `extra_clips`.

    Vrací `(paths, weights, clip_ids)`:
      - deduplikované existující soubory `.arrays.npz`,
      - váhy vzorkování podle `quality_score` (nové/vybrané `extra_clips` mají `extra_boost` pro rychlé doučení
        při současném replay všech starších klipů proti zapomínání).
    """
    by_path: dict[str, tuple[pathlib.Path, float, str]] = {}

    if clips_index_path is not None:
        idx_p = pathlib.Path(clips_index_path)
        if idx_p.is_file():
            try:
                data = json.loads(idx_p.read_text(encoding="utf-8"))
                for c in data.get("clips", []):
                    ap = c.get("arrays_path", "")
                    if not ap:
                        continue
                    p = pathlib.Path(ap)
                    if not p.is_file():
                        continue
                    if int(c.get("frames", 0)) < int(min_frames):
                        continue
                    key = str(p.resolve())
                    q_sc = max(10.0, float(c.get("quality_score", 50.0)))
                    cid = str(c.get("id") or f"{p.parent.parent.name}/{p.stem}")
                    by_path[key] = (p, q_sc, cid)
            except Exception:
                pass

    for item in (extra_clips or []):
        if not item:
            continue
        p = pathlib.Path(item)
        if not p.is_file():
            continue
        key = str(p.resolve())
        if key in by_path:
            orig_p, orig_w, orig_id = by_path[key]
            by_path[key] = (orig_p, orig_w * float(extra_boost), orig_id)
        else:
            cid = f"{p.parent.parent.name}/{p.stem}" if p.parent.name == "segments" else p.stem
            by_path[key] = (p, 100.0 * float(extra_boost), cid)

    ordered = list(by_path.values())
    paths = [x[0] for x in ordered]
    weights = [x[1] for x in ordered]
    ids = [x[2] for x in ordered]
    return paths, weights, ids


def train_on_clips(
    clips: list,
    steps: int = 200,
    lr: float = 1e-4,
    ckpt_in: str | os.PathLike | None = None,
    ckpt_out: str | os.PathLike | None = None,
    on_step: Callable[[int, int, dict[str, float]], None] | None = None,
    kin: Kin | None = None,
    w_q: float = 1.0,
    w_contact: float = 0.2,
    w_reproj: float = 6.0,
    clip_weights: Sequence[float] | None = None,
    clip_ids: Sequence[str] | None = None,
    threads: int = 2,
    seed: int = 0,
    device: str = "cpu",
    mirror_augment: bool = True,
    reverse_augment: bool = True,
    reverse_weight: float = 0.5,
    round_robin_on_rise: bool = True,
    max_streak_per_clip: int = 4,
    rise_tol: float = 0.02,
    physics_warmup_steps: int = 100,
    backbone_lr_scale: float = 1.0,
) -> dict:
    """Kumulativní učení/doučení FitNet nad seznamem klipů (naváže na `ckpt_in` i kumulativní statistiky)."""
    if not clips:
        raise ValueError("train_on_clips vyžaduje alespoň jeden klip")
    torch.set_num_threads(max(1, min(int(threads), 7)))
    torch.manual_seed(int(seed))
    kin = kin or Kin(device=device)

    resumed_from = ""
    if ckpt_in is not None and pathlib.Path(ckpt_in).exists():
        ck_meta = torch.load(ckpt_in, weights_only=False, map_location=device)
        model = FN.load_checkpoint(ck_meta, device=device)
        variant = str(ck_meta.get("variant", "gru-vec"))
        resumed_from = str(pathlib.Path(ckpt_in).resolve())
    else:
        variant = f"{FN.DEFAULT['core']}-{FN.DEFAULT['img']}"
        model = FN.build_model(FN.DEFAULT["core"], FN.DEFAULT["img"]).to(device)
        ck_meta = {"variant": variant}

    is_cnn = variant.endswith("cnn")
    is_adaptive = bool(getattr(model, "adaptive_pool", False)) or variant.startswith("sttr")
    base_samples = [_load_clip_sample(c, kin, is_cnn=is_cnn, device=device, is_adaptive=is_adaptive) for c in clips]
    samples: list[tuple[dict[str, torch.Tensor], MotionClip, float]] = []
    has_custom_w = clip_weights is not None and len(clip_weights) == len(base_samples)
    expanded_weights: list[float] = []
    rw = max(0.05, float(reverse_weight))
    for i_s, (inp_s, mc_s) in enumerate(base_samples):
        w_base = max(float(clip_weights[i_s]), 1e-3) if has_custom_w else 1.0
        samples.append((inp_s, mc_s, 1.0))
        expanded_weights.append(w_base)
        inp_m, mc_m = (mirror_clip_inputs(inp_s, kin), mirror_motion_clip(mc_s, kin)) if mirror_augment else (None, None)
        if inp_m is not None and mc_m is not None:
            samples.append((inp_m, mc_m, 1.0))
            expanded_weights.append(w_base)
        if reverse_augment:
            samples.append((reverse_clip_inputs(inp_s, kin), reverse_motion_clip(mc_s), rw))
            expanded_weights.append(w_base)
            if inp_m is not None and mc_m is not None:
                samples.append((reverse_clip_inputs(inp_m, kin), reverse_motion_clip(mc_m), rw))
                expanded_weights.append(w_base)
    w_arr = np.maximum(np.asarray(expanded_weights, dtype=np.float64), 1e-3)
    probs = w_arr / w_arr.sum()
    non_uniform_probs = has_custom_w and (float(np.ptp(w_arr)) > 1e-6 * float(w_arr.max()))

    if float(backbone_lr_scale) != 1.0:
        head_pf = ("hyp.", "hyp0.", "hyp_ief.", "bones.", "contact.")
        head_p = [p for n, p in model.named_parameters() if n.startswith(head_pf)]
        core_p = [p for n, p in model.named_parameters() if not n.startswith(head_pf)]
        b_lr = float(lr) * float(backbone_lr_scale)
        opt = torch.optim.Adam([{"params": head_p, "lr": float(lr), "base_lr": float(lr)}, {"params": core_p, "lr": b_lr, "base_lr": b_lr}])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    rng = np.random.default_rng(int(seed))

    from collections import deque

    history: list[dict[str, float]] = []
    rr_queue: deque[int] = deque(int(i) for i in rng.permutation(len(samples)))
    cur_idx = int(rng.choice(len(samples), p=probs)) if non_uniform_probs else rr_queue.popleft()
    streak = 0
    prev_loss_on_cur: float | None = None
    rr_switches = 0
    rr_rise_switches = 0
    max_st = max(1, int(max_streak_per_clip))

    for step in range(1, int(steps) + 1):
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, int(steps) - 1)))
        for pg in opt.param_groups:
            pg["lr"] = float(pg.get("base_lr", lr)) * scale

        inp, mc, lw_s = samples[cur_idx]
        metrics = train_step_teacher(
            model, opt, inp, mc, kin, w_q=w_q, w_contact=w_contact, w_reproj=w_reproj, loss_weight=lw_s,
            physics_warmup_steps=physics_warmup_steps,
        )
        cur_loss = float(metrics.get("total", 0.0))
        metrics["step"] = float(step)
        metrics["sample_idx"] = float(cur_idx)
        history.append(metrics)
        if on_step is not None:
            on_step(step, int(steps), metrics)

        streak += 1
        loss_rose = (prev_loss_on_cur is not None) and (cur_loss > prev_loss_on_cur * (1.0 + float(rise_tol)))
        should_switch = (len(samples) > 1) and (
            (round_robin_on_rise and loss_rose) or (streak >= max_st) or (not round_robin_on_rise)
        )
        if should_switch:
            if non_uniform_probs:
                p_draw = probs.copy()
                if loss_rose:
                    p_draw[cur_idx] = 0.0
                    p_sum = float(p_draw.sum())
                    p_draw = (p_draw / p_sum) if p_sum > 0.0 else probs
                cur_idx = int(rng.choice(len(samples), p=p_draw))
            else:
                rr_queue.append(cur_idx)
                cur_idx = rr_queue.popleft()
            streak = 0
            prev_loss_on_cur = None
            rr_switches += 1
            if loss_rose:
                rr_rise_switches += 1
        else:
            prev_loss_on_cur = cur_loss

    prev_cum = ck_meta.get("cumulative") if isinstance(ck_meta.get("cumulative"), dict) else {}
    prev_ids = set(prev_cum.get("trained_clip_ids", []))
    cur_ids = set(clip_ids) if clip_ids else {str(c) for c in clips if isinstance(c, (str, os.PathLike))}
    all_ids = sorted(prev_ids | cur_ids)
    total_steps = int(prev_cum.get("total_steps", 0)) + int(steps)
    runs = int(prev_cum.get("runs", 0)) + 1

    out_path = None
    if ckpt_out is not None:
        p_out = pathlib.Path(ckpt_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **ck_meta, "variant": variant,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "m2": {"steps": int(steps), "lr": float(lr), "n_clips": len(samples),
                   "loss_start": history[0]["total"], "loss_end": history[-1]["total"]},
            "cumulative": {"total_steps": total_steps, "runs": runs, "n_unique_clips": len(all_ids), "trained_clip_ids": all_ids},
        }
        tmp = p_out.with_suffix(p_out.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p_out)
        out_path = str(p_out)

    return {
        "steps": int(steps), "total_steps": total_steps, "runs": runs,
        "n_clips": len(samples), "n_unique_clips": len(all_ids), "resumed_from": resumed_from,
        "loss_start": history[0]["total"], "loss_end": history[-1]["total"],
        "rr_switches": rr_switches, "rr_rise_switches": rr_rise_switches,
        "ckpt_out": out_path, "history": history,
    }
