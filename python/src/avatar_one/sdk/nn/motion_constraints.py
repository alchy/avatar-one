"""Kimodo-inspired kinematic motion constraints, differentiable IK projection, and evaluation metrics.

Canonical 40-DOF `MotionClip` / `Kin` (`human-rig.json`, uniform `height` scaling only):
  - Stage A: Analytical minimum-jerk banded spline warping of root `(X, Z)` and facing yaw.
  - Stage B: Differentiable PyTorch IK (`dq` clamped to `[kin.rom_lo, kin.rom_hi]`, root `dy`).
  - Benchmark evaluation (`evaluate_constraint_following`) returning Kimodo-style metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip


@dataclass
class Waypoint2D:
    """Timed root floor `(X, Z)` and optional facing yaw in canonical `+Y`-up floor frame."""
    frame: int
    x: float
    z: float
    yaw_rad: float | None = None
    weight: float = 1.0


@dataclass
class FootPinSpan:
    """Pins left (`heel_l`/`toe_l`) or right (`heel_r`/`toe_r`) stance foot to zero slip and `floor_y`."""
    foot: str
    start_frame: int
    end_frame: int
    target_xz: tuple[float, float] | None = None
    floor_y: float = 0.0


@dataclass
class EndEffectorTarget:
    """Timed 3D keypoint target (e.g. `wrist_r`, `hand_tip_r`, `head_top`, `nose`) with window."""
    keypoint: str
    frame: int
    target_xyz: tuple[float, float, float]
    radius_frames: int = 6
    weight: float = 1.0


@dataclass
class KinematicConstraintSet:
    """Composable set of Kimodo-style root, foot-pin, and 3D end-effector constraints."""
    waypoints: Sequence[Waypoint2D] = ()
    foot_pins: Sequence[FootPinSpan] = ()
    effectors: Sequence[EndEffectorTarget] = ()
    auto_pin_contacts: bool = True


def _wrap_pi(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _resolve_idx(frames: np.ndarray, frame: int) -> int:
    if len(frames) <= 1:
        return 0
    f = int(frame)
    return int(np.argmin(np.abs(frames - f))) if int(frames[0]) <= f <= int(frames[-1]) else int(np.clip(f, 0, len(frames) - 1))


def _normalize_foot(foot: str) -> int:
    key = str(foot).strip().lower()
    if key in ("left", "l", "right", "r"):
        return 0 if key[0] == "l" else 1
    raise ValueError(f"Invalid foot name {foot!r}; expected 'left' or 'right'.")


def _extract_root_yaw(root_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R_mat = Rotation.from_rotvec(np.asarray(root_rot, dtype=np.float64)).as_matrix()
    return R_mat, np.unwrap(np.arctan2(R_mat[:, 0, 2], R_mat[:, 2, 2]))


def _solve_min_jerk_residual(
    T: int, idxs: Sequence[int], vals: Sequence[float], weights: Sequence[float],
    *, lam0: float = 1e-6, lam1: float = 1e-3, lam2: float = 1.0, lam3: float = 4.0, alpha: float = 1e5,
) -> np.ndarray:
    """Closed-form `O(T)` banded minimum-jerk spline residual matching `(idxs, vals, weights)`."""
    w_arr = [max(float(w), 0.0) for w in weights]
    if T <= 0 or not idxs or sum(w_arr) <= 0.0:
        return np.zeros(max(T, 0), dtype=np.float64)
    ab = np.zeros((4, T), dtype=np.float64)
    ab[3, :] = lam0
    for order, lam, c in ((1, lam1, (-1.0, 1.0)), (2, lam2, (1.0, -2.0, 1.0)), (3, lam3, (-1.0, 3.0, -3.0, 1.0))):
        if lam > 0.0 and T > order:
            n = T - order
            for a in range(order + 1):
                for b in range(a, order + 1):
                    ab[3 - (b - a), b:b + n] += lam * c[a] * c[b]
    rhs = np.zeros(T, dtype=np.float64)
    for idx, val, w in zip(idxs, vals, w_arr):
        if w > 0.0:
            ab[3, idx] += alpha * w
            rhs[idx] += alpha * w * float(val)
    return solveh_banded(ab, rhs, lower=False)


def _warp_root_stage_a(
    frames: np.ndarray, root_pos: np.ndarray, root_rot: np.ndarray, waypoints: Sequence[Waypoint2D],
) -> tuple[np.ndarray, np.ndarray]:
    """Stage A: Analytical minimum-jerk warping of root floor `(X, Z)` and facing yaw."""
    rp = np.asarray(root_pos, dtype=np.float64).copy()
    rr = np.asarray(root_rot, dtype=np.float64).copy()
    T = len(rp)
    ordered = sorted(
        ((_resolve_idx(frames, wp.frame), wp) for wp in waypoints if float(wp.weight) > 0.0),
        key=lambda item: item[0],
    )
    if T == 0 or not ordered:
        return rp, rr
    idxs = [idx for idx, _ in ordered]
    ws = [float(wp.weight) for _, wp in ordered]
    rp[:, 0] += _solve_min_jerk_residual(T, idxs, [float(wp.x) - rp[i, 0] for i, wp in ordered], ws)
    rp[:, 2] += _solve_min_jerk_residual(T, idxs, [float(wp.z) - rp[i, 2] for i, wp in ordered], ws)

    yaw_groups: dict[int, list[tuple[float, float]]] = {}
    for idx, wp in ordered:
        if wp.yaw_rad is not None:
            yaw_groups.setdefault(idx, []).append((float(wp.yaw_rad), float(wp.weight)))
    if yaw_groups:
        R_mat, yaw_orig = _extract_root_yaw(rr)
        y_idxs, y_vals, y_ws, dyaw_prev = [], [], [], 0.0
        for idx in sorted(yaw_groups):
            entries = yaw_groups[idx]
            tgt_yaw = math.atan2(sum(w * math.sin(a) for a, w in entries), sum(w * math.cos(a) for a, w in entries))
            dyaw_prev = dyaw_prev + float(_wrap_pi(tgt_yaw - (yaw_orig[idx] + dyaw_prev)))
            y_idxs.append(idx)
            y_vals.append(dyaw_prev)
            y_ws.append(sum(w for _, w in entries))
        dyaw = _solve_min_jerk_residual(T, y_idxs, y_vals, y_ws)
        c, s = np.cos(dyaw), np.sin(dyaw)
        Ry = np.zeros((T, 3, 3), dtype=np.float64)
        Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = c, s, 1.0, -s, c
        rr = Rotation.from_matrix(np.einsum("tij,tjk->tik", Ry, R_mat)).as_rotvec()
    return rp, rr


def _smooth_3tap_torch(x: torch.Tensor, passes: int = 1) -> torch.Tensor:
    """Differentiable 3-tap binomial temporal filter `[0.25, 0.5, 0.25]` with replicate edges."""
    if x.shape[0] < 3 or passes <= 0:
        return x
    z = x[:, None] if x.ndim == 1 else x
    w = torch.tensor([0.25, 0.5, 0.25], dtype=z.dtype, device=z.device).view(1, 1, 3).expand(z.shape[1], 1, 3)
    y = z.transpose(0, 1).unsqueeze(0)
    for _ in range(passes):
        y = F.conv1d(F.pad(y, (1, 1), mode="replicate"), w, groups=z.shape[1])
    out = y.squeeze(0).transpose(0, 1)
    return out[:, 0] if x.ndim == 1 else out


def _detect_auto_contacts(clip: MotionClip, kp_np: np.ndarray, kix: dict[str, int]) -> np.ndarray:
    T = len(kp_np)
    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        return np.asarray(clip.contact_feet, dtype=bool).copy()
    cf = np.zeros((T, 2), dtype=bool)
    for side, (hn, tn) in enumerate((("heel_l", "toe_l"), ("heel_r", "toe_r"))):
        if hn in kix and tn in kix:
            fy = np.minimum(kp_np[:, kix[hn], 1], kp_np[:, kix[tn], 1])
            cf[:, side] = fy <= (float(np.percentile(fy, 25)) + 0.05)
    return cf


def _extract_contact_runs(cf: np.ndarray) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    for side in (0, 1):
        pad = np.concatenate(([False], cf[:, side], [False]))
        starts = np.flatnonzero(pad[1:] & ~pad[:-1])
        ends = np.flatnonzero(~pad[1:] & pad[:-1]) - 1
        runs.extend((side, int(s), int(e)) for s, e in zip(starts, ends) if e > s)
    return runs


def _resolve_foot_spans(
    clip: MotionClip, constraints: KinematicConstraintSet, kp_np: np.ndarray, kix: dict[str, int],
) -> list[tuple[int, int, int, tuple[float, float] | None, float, bool]]:
    T = len(kp_np)
    frames = np.asarray(clip.frames, dtype=np.int64)
    spans: list[tuple[int, int, int, tuple[float, float] | None, float, bool]] = []
    explicit_mask = np.zeros((T, 2), dtype=bool)
    for sp in constraints.foot_pins:
        side = _normalize_foot(sp.foot)
        s, e = sorted((_resolve_idx(frames, sp.start_frame), _resolve_idx(frames, sp.end_frame)))
        explicit_mask[max(0, s - 2):min(T, e + 3), side] = True
        spans.append((side, s, e, sp.target_xz, float(sp.floor_y), True))
    if constraints.auto_pin_contacts and T >= 2:
        cf = _detect_auto_contacts(clip, kp_np, kix) & ~explicit_mask
        spans.extend((side, s, e, None, 0.0, False) for side, s, e in _extract_contact_runs(cf))
    return spans


def _fk_keypoints_batch(kin: Kin, rr: np.ndarray, rp: np.ndarray, q: np.ndarray, height: float) -> tuple[torch.Tensor, ...]:
    dev = kin.rom_lo.device
    rr_t = rotvec_to_R(torch.as_tensor(np.asarray(rr, dtype=np.float32), device=dev))
    rp_t, q_t = torch.as_tensor(np.asarray(rp, dtype=np.float32), device=dev), torch.as_tensor(np.asarray(q, dtype=np.float32), device=dev)
    Ht = torch.full((len(q),), float(height), dtype=torch.float32, device=dev)
    with torch.no_grad():
        return rr_t, rp_t, q_t, Ht, kin.keypoints(*kin.fk(rr_t, rp_t, q_t, Ht), Ht)


def _validate_effectors(effectors: Sequence[EndEffectorTarget], kix: dict[str, int]) -> list[EndEffectorTarget]:
    out = []
    for eff in effectors:
        if eff.keypoint not in kix:
            raise ValueError(f"Unknown keypoint {eff.keypoint!r}; valid keypoints: {list(kix)}")
        if float(eff.weight) > 0.0:
            out.append(eff)
    return out


def project_kinematic_constraints(
    clip: MotionClip, constraints: KinematicConstraintSet,
    *, kin: Kin | None = None, ik_steps: int = 20, lr: float = 0.04,
) -> MotionClip:
    """Project `clip` onto `constraints` via Stage A root warping + Stage B differentiable IK on `Kin`."""
    T = int(clip.T)
    if T == 0:
        return replace(clip, q=np.asarray(clip.q, float).copy(), root_pos=np.asarray(clip.root_pos, float).copy(), root_rot=np.asarray(clip.root_rot, float).copy())

    kin = kin or Kin(device="cpu")
    dev, kix = kin.rom_lo.device, {n: i for i, n in enumerate(kin.kp_names)}
    frames = np.asarray(clip.frames, dtype=np.int64)
    active_effs = _validate_effectors(constraints.effectors, kix)

    rp_a, rr_a = _warp_root_stage_a(frames, clip.root_pos, clip.root_rot, constraints.waypoints)
    q_clamped = np.clip(np.asarray(clip.q, dtype=np.float32), kin.rom_lo.cpu().numpy(), kin.rom_hi.cpu().numpy())
    rr_t, rp0, q0, Ht, kp0 = _fk_keypoints_batch(kin, rr_a, rp_a, q_clamped, float(clip.height))

    foot_pairs = ((kix["heel_l"], kix["toe_l"]), (kix["heel_r"], kix["toe_r"]))
    foot_ids = [foot_pairs[0][0], foot_pairs[0][1], foot_pairs[1][0], foot_pairs[1][1]]
    span_targets = []
    for side, s, e, tgt_xz, fy, is_expl in _resolve_foot_spans(clip, constraints, kp0.detach().cpu().numpy(), kix):
        hi, ti = foot_pairs[side]
        h_m, t_m = kp0[s:e + 1, hi, [0, 2]].mean(dim=0), kp0[s:e + 1, ti, [0, 2]].mean(dim=0)
        if tgt_xz is not None:
            shift = torch.tensor(tgt_xz, dtype=torch.float32, device=dev) - 0.5 * (h_m + t_m)
            h_m, t_m = h_m + shift, t_m + shift
        span_targets.append((hi, ti, s, e, h_m, t_m, fy, is_expl))

    eff_targets = []
    for eff in active_effs:
        ki, t0 = kix[eff.keypoint], _resolve_idx(frames, eff.frame)
        tgt = torch.tensor(eff.target_xyz, dtype=torch.float32, device=dev)
        rad = max(0, int(eff.radius_frames))
        ws, we = max(0, t0 - rad), min(T - 1, t0 + rad)
        if rad > 0:
            ts = torch.arange(ws, we + 1, dtype=torch.float32, device=dev)
            bw = 0.5 * (1.0 + torch.cos(math.pi * (ts - float(t0)).abs() / float(rad)))
            p_win = kp0[ws:we + 1, ki] + bw[:, None] * (tgt - kp0[t0, ki])[None, :]
        else:
            bw, p_win = torch.ones((1,), dtype=torch.float32, device=dev), tgt[None, :]
        eff_targets.append((ki, t0, ws, we, tgt, bw, p_win, float(eff.weight)))

    n_steps = max(0, int(ik_steps))
    if n_steps > 0 and (span_targets or eff_targets):
        min_floor_y = min([0.0] + [sp[6] for sp in span_targets])
        dq_raw = torch.zeros_like(q0, requires_grad=True)
        dy_raw = torch.zeros((T,), dtype=torch.float32, device=dev, requires_grad=True)
        lr_q, lr_y = float(lr), float(lr) * 0.25
        opt = torch.optim.Adam([{"params": [dq_raw], "lr": lr_q}, {"params": [dy_raw], "lr": lr_y}], betas=(0.45, 0.85))
        for step in range(n_steps):
            sc = 1.0 if n_steps <= 1 else (0.06 + 1.54 * 0.5 * (1.0 + math.cos(math.pi * step / (n_steps - 1))))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr_q * sc, lr_y * sc
            dq, dy = _smooth_3tap_torch(dq_raw, passes=1), _smooth_3tap_torch(dy_raw, passes=2)
            q_cur = (q0 + dq).clamp(kin.rom_lo, kin.rom_hi)
            rp_cur = torch.stack([rp0[:, 0], rp0[:, 1] + dy, rp0[:, 2]], dim=-1)
            kp = kin.keypoints(*kin.fk(rr_t, rp_cur, q_cur, Ht), Ht)

            loss = q_cur.new_zeros(())
            if span_targets:
                for hi, ti, s, e, h_tgt, t_tgt, fy, is_expl in span_targets:
                    hp, tp = kp[s:e + 1, hi], kp[s:e + 1, ti]
                    l_p = (hp[:, [0, 2]] - h_tgt).pow(2).sum() + (tp[:, [0, 2]] - t_tgt).pow(2).sum()
                    l_f = (hp[:, 1] - fy).pow(2).sum() + (tp[:, 1] - fy).pow(2).sum()
                    l_v = ((hp[1:, [0, 2]] - hp[:-1, [0, 2]]).pow(2).sum() + (tp[1:, [0, 2]] - tp[:-1, [0, 2]]).pow(2).sum()) if e > s else q_cur.new_zeros(())
                    loss = loss + (65.0 if is_expl else 40.0) * l_p + 150.0 * l_v + 55.0 * l_f
                loss = loss + 50.0 * torch.relu(min_floor_y - kp[:, foot_ids, 1]).pow(2).sum()
            for ki, t0, ws, we, tgt, bw, p_win, w_e in eff_targets:
                loss = loss + w_e * (65.0 * (kp[t0, ki] - tgt).pow(2).sum() + 20.0 * (bw[:, None] * (kp[ws:we + 1, ki] - p_win).pow(2)).sum())
            if T > 2:
                loss = loss + 4.0 * ((dq[2:] - 2.0 * dq[1:-1] + dq[:-2]).pow(2).sum() + 15.0 * (dy[2:] - 2.0 * dy[1:-1] + dy[:-2]).pow(2).sum())
            if T > 1:
                loss = loss + 0.1 * ((dq[1:] - dq[:-1]).pow(2).sum() + 8.0 * (dy[1:] - dy[:-1]).pow(2).sum())
            loss = loss + 0.01 * (dq.pow(2).sum() + 4.0 * dy.pow(2).sum())
            if not torch.isfinite(loss):
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dq_raw.copy_((q0 + dq_raw).clamp(kin.rom_lo, kin.rom_hi) - q0)

        with torch.no_grad():
            dq_f, dy_f = _smooth_3tap_torch(dq_raw, passes=1), _smooth_3tap_torch(dy_raw, passes=2)
            q_out = (q0 + dq_f).clamp(kin.rom_lo, kin.rom_hi).cpu().numpy().astype(np.float64)
            rp_out = rp_a.copy()
            rp_out[:, 1] += dy_f.cpu().numpy().astype(np.float64)
    else:
        q_out, rp_out = q0.detach().cpu().numpy().astype(np.float64), rp_a

    return replace(
        clip, frames=frames.copy(), q=q_out, root_pos=rp_out, root_rot=rr_a, height=float(clip.height),
        contact_pts=None if clip.contact_pts is None else np.asarray(clip.contact_pts).copy(),
        contact_feet=None if clip.contact_feet is None else np.asarray(clip.contact_feet).copy(), meta=dict(clip.meta),
    )


def evaluate_constraint_following(
    clip: MotionClip, constraints: KinematicConstraintSet, *, kin: Kin | None = None,
) -> dict[str, float]:
    """Evaluate Kimodo-style constraint-following and physical plausibility metrics on `clip`."""
    T = int(clip.T)
    if T == 0:
        return {"waypoint_err_cm": 0.0, "yaw_err_deg": 0.0, "foot_skate_cm_s": 0.0, "effector_err_cm": 0.0, "joint_limit_violation_rad": 0.0}

    kin = kin or Kin(device="cpu")
    kix = {n: i for i, n in enumerate(kin.kp_names)}
    frames = np.asarray(clip.frames, dtype=np.int64)
    rp, rr, q = np.asarray(clip.root_pos, float), np.asarray(clip.root_rot, float), np.asarray(clip.q, float)

    wp_errs, yaw_errs = [], []
    active_wps = [wp for wp in constraints.waypoints if float(wp.weight) > 0.0]
    if active_wps:
        _, yaw_seq = _extract_root_yaw(rr)
        for wp in active_wps:
            idx = _resolve_idx(frames, wp.frame)
            wp_errs.append(math.hypot(rp[idx, 0] - float(wp.x), rp[idx, 2] - float(wp.z)))
            if wp.yaw_rad is not None:
                yaw_errs.append(abs(float(_wrap_pi(yaw_seq[idx] - float(wp.yaw_rad)))))

    kp_np = _fk_keypoints_batch(kin, rr, rp, q, float(clip.height))[4].cpu().numpy().astype(np.float64)
    foot_pairs = ((kix["heel_l"], kix["toe_l"]), (kix["heel_r"], kix["toe_r"]))
    spans = _resolve_foot_spans(clip, constraints, kp_np, kix)
    if not spans and T >= 2:
        spans = [(s, a, b, None, 0.0, False) for s, a, b in _extract_contact_runs(_detect_auto_contacts(clip, kp_np, kix))]

    skate_vals: list[float] = []
    if T >= 2:
        dt_arr = np.maximum(np.diff(frames).astype(np.float64), 1.0) / max(float(clip.fps), 1.0)
        for side, s, e, *_ in spans:
            if e > s:
                hi, ti = foot_pairs[side]
                vh = np.linalg.norm(np.diff(kp_np[s:e + 1, hi][:, [0, 2]], axis=0), axis=-1) / dt_arr[s:e]
                vt = np.linalg.norm(np.diff(kp_np[s:e + 1, ti][:, [0, 2]], axis=0), axis=-1) / dt_arr[s:e]
                skate_vals.extend((0.5 * (vh + vt) * 100.0).tolist())

    eff_errs = [
        float(np.linalg.norm(kp_np[_resolve_idx(frames, eff.frame), kix[eff.keypoint]] - np.asarray(eff.target_xyz, float)))
        for eff in _validate_effectors(constraints.effectors, kix)
    ]

    lo, hi = kin.rom_lo.detach().cpu().numpy().astype(np.float64), kin.rom_hi.detach().cpu().numpy().astype(np.float64)
    viol = np.maximum(lo[None, :] - q, 0.0) + np.maximum(q - hi[None, :], 0.0)
    return {
        "waypoint_err_cm": float(np.mean(wp_errs) * 100.0) if wp_errs else 0.0,
        "yaw_err_deg": float(np.degrees(np.mean(yaw_errs))) if yaw_errs else 0.0,
        "foot_skate_cm_s": float(np.mean(skate_vals)) if skate_vals else 0.0,
        "effector_err_cm": float(np.mean(eff_errs) * 100.0) if eff_errs else 0.0,
        "joint_limit_violation_rad": float(np.max(viol)) if viol.size else 0.0,
    }


__all__ = ["EndEffectorTarget", "FootPinSpan", "KinematicConstraintSet", "Waypoint2D", "evaluate_constraint_following", "project_kinematic_constraints"]
