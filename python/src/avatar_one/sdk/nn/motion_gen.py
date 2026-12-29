"""Neurální generátor 3D pohybu řízený ovládacími parametry (`MotionControlNet`).

Generuje přirozenou, fyzikálně bezkolizní 3D animaci (40 DOF + kontakty chodidel + trajektorie kořene)
ze spojitých ovládacích parametrů `controls = (walk_speed, turn_rate, arm_l, arm_r, phase)`:
  - `walk_speed`: rychlost chůze (m/s, 0 = stání, ~0.8–1.4 = chůze)
  - `turn_rate`: rychlost otáčení kolem osy Y (rad/s)
  - `arm_l`, `arm_r`: zvednutí levé / pravé paže (`-1` podél těla .. `+1` nad hlavou)
  - `phase`: periodická fáze kroku (rad, kódovaná jako `sin(phase), cos(phase)` bez švu na `2π`)

Trénink i generování využívají sdílené fyzikální ztráty ze `sdk.physics.losses`:
  - `capsule_self_collision_torch` (nulové protínání končetin a trupu)
  - `footprint_map_loss_torch` (čistá mapa chůze bez prokluzu a chaotického křížení)
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.motion_constraints import (
    KinematicConstraintSet,
    evaluate_constraint_following,
    project_kinematic_constraints,
)
from avatar_one.sdk.physics.losses import (
    capsule_self_collision_np,
    capsule_self_collision_torch,
    extract_footprints_and_loss_np,
    footprint_map_loss_torch,
    head_feet_pelvis_shoulder_coupling_loss_torch,
    standing_knee_ankle_loss_torch,
)

_LOG = logging.getLogger(__name__)


def _baseline_pelvis_height(kin: Kin | None = None, height: float | None = None) -> float:
    """Dynamicky odvodí klidovou výšku pánve nad podlahou z `kin` a `template.default_height`."""
    k = kin if kin is not None else Kin(device="cpu")
    h_val = float(height) if (height is not None and height > 0.0) else float(getattr(k.t, "default_height", 1.70))
    dev = k.rom_lo.device
    with torch.no_grad():
        eye1 = torch.eye(3, dtype=torch.float32, device=dev)[None]
        z1 = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        q0 = torch.zeros((1, k.ndof), dtype=torch.float32, device=dev)
        h1 = torch.tensor([h_val], dtype=torch.float32, device=dev)
        rw, pw, sf = k.fk(eye1, z1, q0, h1)
        kp = k.keypoints(rw, pw, sf, h1)
        return float((pw[0, 0, 1] - kp[0, :, 1].min()).item())


def _encode_controls(controls: torch.Tensor) -> torch.Tensor:
    """`(..., 5)` [walk_speed, turn_rate, arm_l, arm_r, phase] -> `(..., 6)` s periodickým sin/cos fáze."""
    ws = controls[..., 0:1]
    tr = controls[..., 1:2]
    al = controls[..., 2:3]
    ar = controls[..., 3:4]
    ph = controls[..., 4:5]
    return torch.cat([ws, tr, al, ar, torch.sin(ph), torch.cos(ph)], dim=-1)


class MotionControlNet(nn.Module):
    """Lehký periodicko-fázový generátor 40-DOF póz, výšky pánve a kontaktů chodidel."""

    def __init__(self, n_dof: int = FN.N_DOF, hidden: int = 128, base_y: float | None = None):
        super().__init__()
        self.n_dof = int(n_dof)
        self.hidden = int(hidden)
        self.base_y = float(_baseline_pelvis_height()) if base_y is None else float(base_y)
        self.enc = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head_q = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.n_dof),
        )
        self.head_y = nn.Linear(hidden, 1)
        self.head_contact = nn.Linear(hidden, 2)

    def forward(
        self,
        controls: torch.Tensor,
        rom_lo: torch.Tensor | None = None,
        rom_hi: torch.Tensor | None = None,
        base_y: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """`controls`: `(B, T, 5)` -> dict `q (B,T,40)`, `root_y (B,T)`, `contact_logits (B,T,2)`."""
        x = _encode_controls(controls)
        h0 = self.enc(x)
        h, _ = self.gru(h0)
        h = h + h0
        q_raw = self.head_q(h)
        if rom_lo is not None and rom_hi is not None:
            mid = 0.5 * (rom_lo + rom_hi)
            half = 0.5 * (rom_hi - rom_lo)
            q = mid + half * torch.tanh(q_raw)
        else:
            q = q_raw
        y0 = self.base_y if base_y is None else float(base_y)
        root_y = y0 + 0.15 * torch.tanh(self.head_y(h).squeeze(-1))
        c_logits = self.head_contact(h)
        return {"q": q, "root_y": root_y, "contact_logits": c_logits}


def _smooth_1d(arr: np.ndarray, win: int = 5) -> np.ndarray:
    if len(arr) < 3 or win <= 1:
        return arr.astype(np.float32)
    w = min(win, len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
    if w <= 1:
        return arr.astype(np.float32)
    pad = np.pad(arr, (w // 2, w // 2), mode="edge")
    ker = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(pad, ker, mode="valid").astype(np.float32)


def extract_controls_from_clip(clip: MotionClip, kin: Kin) -> np.ndarray:
    """Z reálného `MotionClip` extrahuje řídicí vektory `(T, 5)`: `[walk_speed, turn_rate, arm_l, arm_r, phase]`."""
    T = int(clip.T)
    fps = max(float(clip.fps), 1.0)
    dt = 1.0 / fps
    rp = np.asarray(clip.root_pos, dtype=np.float32)
    rr = np.asarray(clip.root_rot, dtype=np.float32)
    q = np.asarray(clip.q, dtype=np.float32)

    # Horizontální rychlost pánve (m/s)
    v_xz = np.zeros(T, dtype=np.float32)
    if T > 1:
        d = np.linalg.norm(np.diff(rp[:, [0, 2]], axis=0), axis=-1) / dt
        v_xz[:-1] = d
        v_xz[-1] = d[-1]
    walk_speed = np.clip(_smooth_1d(v_xz, 5), 0.0, 2.5)

    # Rychlost otáčení (yaw kolem Y, rad/s)
    R_mat = Rotation.from_rotvec(rr.astype(np.float64)).as_matrix()
    fwd_xz = R_mat[:, [0, 2], 2]  # směr +Z kořene v rovině XZ
    yaw = np.unwrap(np.arctan2(fwd_xz[:, 0], fwd_xz[:, 1]))
    turn = np.zeros(T, dtype=np.float32)
    if T > 1:
        dy = np.diff(yaw) / dt
        turn[:-1] = dy
        turn[-1] = dy[-1]
    turn_rate = np.clip(_smooth_1d(turn, 5), -3.5, 3.5)

    # Zvednutí levé / pravé paže z FK 3D kloubů (výška zápěstí vs rameno)
    with torch.no_grad():
        dev = kin.rom_lo.device
        Rt = torch.as_tensor(R_mat.astype(np.float32), device=dev)
        pt = torch.as_tensor(rp, device=dev)
        qt = torch.as_tensor(q, device=dev)
        Ht = torch.full((T,), float(clip.height), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(Rt, pt, qt, Ht)
        kp3 = kin.keypoints(Rw, Pw, sf, Ht).cpu().numpy()

    kix = {n: i for i, n in enumerate(kin.kp_names)}
    arm_len = max(0.35 * float(clip.height), 0.45)
    if "wrist_l" in kix and "shoulder_l" in kix:
        arm_l = np.clip((kp3[:, kix["wrist_l"], 1] - kp3[:, kix["shoulder_l"], 1]) / arm_len, -1.0, 1.0)
    else:
        arm_l = np.zeros(T, dtype=np.float32)
    if "wrist_r" in kix and "shoulder_r" in kix:
        arm_r = np.clip((kp3[:, kix["wrist_r"], 1] - kp3[:, kix["shoulder_r"], 1]) / arm_len, -1.0, 1.0)
    else:
        arm_r = np.zeros(T, dtype=np.float32)

    # Periodická fáze chůze z relativní polohy kotníků podél osy chůze
    if "ankle_l" in kix and "ankle_r" in kix and T > 1:
        diff_lr = kp3[:, kix["ankle_l"], :] - kp3[:, kix["ankle_r"], :]
        fwd_3d = R_mat[:, :, 2]
        stride_sig = np.sum(diff_lr * fwd_3d, axis=-1)
        stride_vel = np.gradient(stride_sig, dt)
        phase = np.arctan2(stride_vel / max(float(np.std(stride_vel)), 0.1),
                           stride_sig / max(float(np.std(stride_sig)), 0.05)).astype(np.float32)
    else:
        phase = (2.0 * math.pi * np.arange(T, dtype=np.float32) * dt).astype(np.float32)

    return np.stack([walk_speed, turn_rate, arm_l.astype(np.float32), arm_r.astype(np.float32), phase], axis=-1)


def _load_clip_for_gen(item, default_height: float = 1.70) -> MotionClip | None:
    if isinstance(item, MotionClip):
        return item
    p = pathlib.Path(item)
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        q_key = "q_fit" if "q_fit" in files else ("q" if "q" in files else None)
        if q_key is None:
            return None
        q = np.asarray(z[q_key], dtype=np.float32)
        if q.ndim != 2 or len(q) < 6 or not np.isfinite(q).all():
            return None
        T = len(q)
        rp = np.asarray(
            z["root_pos_fit"] if "root_pos_fit" in files else (z["root_pos"] if "root_pos" in files else np.zeros((T, 3))),
            np.float32,
        )
        rr = np.asarray(
            z["root_rot_fit"] if "root_rot_fit" in files else (z["root_rot"] if "root_rot" in files else np.zeros((T, 3))),
            np.float32,
        )
        fr = np.asarray(z["frame"], int) if "frame" in files else np.arange(T, dtype=int)
        fps = float(z["fps"]) if "fps" in files else 30.0
        h_clip = float(np.asarray(z["height"]).reshape(-1)[0]) if "height" in files else float(default_height)
        cf = np.asarray(z["contact_feet"], np.uint8) if "contact_feet" in files else None
    return MotionClip(frames=fr, fps=fps, q=q, root_pos=rp, root_rot=rr, height=h_clip, contact_feet=cf, solver="spacetime/1")


def train_motion_control_net(
    clips: Sequence[MotionClip | str | os.PathLike],
    kin: Kin | None = None,
    steps: int = 120,
    lr: float = 3e-3,
    hidden: int = 128,
    w_collision: float = 12.0,
    w_footprint: float = 4.0,
    w_smooth: float = 0.4,
    ckpt_in: str | os.PathLike | None = None,
    ckpt_out: str | os.PathLike | None = None,
    clip_weights: Sequence[float] | None = None,
    clip_ids: Sequence[str] | None = None,
    threads: int = 2,
    device: str = "cpu",
    seed: int = 42,
    mirror_augment: bool = True,
    reverse_augment: bool = True,
    reverse_weight: float = 0.5,
) -> tuple[MotionControlNet, dict]:
    """Kumulativně natrénuje/doučí `MotionControlNet` na jednom či více `spacetime/1` klipech s physics losses."""
    torch.set_num_threads(max(1, min(int(threads), 4)))
    torch.manual_seed(seed)
    kin = kin or Kin(device=device)
    dev = torch.device(device)

    dataset = []
    valid_w: list[float] = []
    valid_ids: list[str] = []
    from avatar_one.sdk.nn.train import mirror_motion_clip, reverse_motion_clip
    rw = max(0.05, float(reverse_weight))
    def_h = float(getattr(kin.t, "default_height", 1.70))
    for idx_i, item in enumerate(clips):
        mc_orig = _load_clip_for_gen(item, default_height=def_h)
        if mc_orig is None:
            continue
        mc_variants: list[tuple[MotionClip, float]] = [(mc_orig, 1.0)]
        mc_mir = mirror_motion_clip(mc_orig, kin) if mirror_augment else None
        if mc_mir is not None:
            mc_variants.append((mc_mir, 1.0))
        if reverse_augment:
            mc_variants.append((reverse_motion_clip(mc_orig), rw))
            if mc_mir is not None:
                mc_variants.append((reverse_motion_clip(mc_mir), rw))
        w_i = float(clip_weights[idx_i]) if (clip_weights is not None and idx_i < len(clip_weights)) else 1.0
        for mc, lw_m in mc_variants:
            ctrl = extract_controls_from_clip(mc, kin)
            T = mc.T
            q_t = torch.as_tensor(np.asarray(mc.q, np.float32), device=dev)
            rp_t = torch.as_tensor(np.asarray(mc.root_pos, np.float32), device=dev)
            rr_t = torch.as_tensor(Rotation.from_rotvec(np.asarray(mc.root_rot, float)).as_matrix().astype(np.float32), device=dev)
            if mc.contact_feet is not None and len(mc.contact_feet) == T:
                cf_t = torch.as_tensor(np.asarray(mc.contact_feet, np.float32), device=dev)
            else:
                cf_t = torch.full((T, 2), 0.5, dtype=torch.float32, device=dev)
            dataset.append({
                "ctrl": torch.as_tensor(ctrl, dtype=torch.float32, device=dev),
                "q": q_t,
                "rp": rp_t,
                "rr": rr_t,
                "cf": cf_t,
                "H": float(mc.height),
                "fps": float(mc.fps),
                "loss_w": float(lw_m),
            })
            valid_w.append(max(w_i * lw_m, 1e-3))
        if clip_ids is not None and idx_i < len(clip_ids):
            valid_ids.append(str(clip_ids[idx_i]))
        elif isinstance(item, (str, os.PathLike)):
            valid_ids.append(str(item))

    if not dataset:
        raise ValueError("train_motion_control_net: žádný platný klip k trénování.")

    probs = np.asarray(valid_w, dtype=np.float64)
    probs /= probs.sum()

    n_dof = int(kin.rom_lo.shape[0])
    net = MotionControlNet(n_dof=n_dof, hidden=hidden, base_y=_baseline_pelvis_height(kin)).to(dev)
    prev_cum: dict = {}
    resumed_from = ""
    if ckpt_in is not None and pathlib.Path(ckpt_in).is_file():
        try:
            ck = torch.load(ckpt_in, map_location=dev, weights_only=False)
            if int(ck.get("n_dof", n_dof)) == n_dof and int(ck.get("hidden", hidden)) == hidden:
                net.load_state_dict(ck["state"])
                if "base_y" in ck:
                    net.base_y = float(ck["base_y"])
                prev_cum = ck.get("cumulative") if isinstance(ck.get("cumulative"), dict) else {
                    "total_steps": int(ck.get("steps", 0)),
                    "runs": 1,
                    "trained_clip_ids": [],
                }
                resumed_from = str(pathlib.Path(ckpt_in).resolve())
            else:
                _LOG.warning(
                    "MotionControlNet checkpoint %s shape mismatch (got n_dof=%s, hidden=%s; expected %s, %s); training from scratch.",
                    ckpt_in, ck.get("n_dof"), ck.get("hidden"), n_dof, hidden,
                )
        except Exception as exc:
            _LOG.warning("Failed to load MotionControlNet checkpoint %s: %s", ckpt_in, exc)

    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)

    loss_start, loss_end, last_coll, last_foot = 0.0, 0.0, 0.0, 0.0
    for st in range(1, int(steps) + 1):
        sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / max(1, int(steps) - 1)))
        opt.param_groups[0]["lr"] = float(lr) * sc
        sample = dataset[int(rng.choice(len(dataset), p=probs))]
        T = sample["q"].shape[0]
        # Krátký náhodný výřez (max 64 snímků) pro rychlé kroky
        if T > 64:
            i0 = int(rng.integers(0, T - 64 + 1))
            sl = slice(i0, i0 + 64)
        else:
            sl = slice(0, T)

        ctrl_b = sample["ctrl"][sl][None]  # (1, t, 5)
        q_gt = sample["q"][sl]
        rp_gt = sample["rp"][sl]
        rr_gt = sample["rr"][sl]
        cf_gt = sample["cf"][sl]
        t_len = q_gt.shape[0]

        out = net(ctrl_b, kin.rom_lo, kin.rom_hi, base_y=_baseline_pelvis_height(kin, sample["H"]))
        q_pred = out["q"][0]
        y_pred = out["root_y"][0]
        c_log = out["contact_logits"][0]

        l_pose = (q_pred - q_gt).pow(2).mean() + 0.5 * (y_pred - rp_gt[:, 1]).pow(2).mean()
        l_con = 0.2 * bce(c_log, cf_gt)
        l_vel = ((q_pred[1:] - q_pred[:-1]) - (q_gt[1:] - q_gt[:-1])).pow(2).mean() if t_len > 1 else q_pred.new_zeros(())
        l_sm = (
            (q_pred[2:] - 2.0 * q_pred[1:-1] + q_pred[:-2]).pow(2).mean()
            + 0.5 * (y_pred[2:] - 2.0 * y_pred[1:-1] + y_pred[:-2]).pow(2).mean()
            + 0.8 * l_vel
        ) if t_len > 2 else l_vel

        # Diferencovatelná FK -> Self-Collision + Mapa chůze (Footprint Loss)
        rp_use = torch.stack([rp_gt[:, 0], y_pred, rp_gt[:, 2]], dim=-1)
        Ht = torch.full((t_len,), sample["H"], dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(rr_gt, rp_use, q_pred, Ht)
        kp3 = kin.keypoints(Rw, Pw, sf, Ht)

        l_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=sample["H"]) if w_collision > 0 else q_pred.new_zeros(())
        l_foot = footprint_map_loss_torch(kp3, kin.kp_names, contact_feet=torch.sigmoid(c_log).detach()) if w_footprint > 0 else q_pred.new_zeros(())
        l_ka = standing_knee_ankle_loss_torch(kp3, kin.kp_names, fps=sample.get("fps", 30.0)) if w_footprint > 0 else q_pred.new_zeros(())
        l_couple = head_feet_pelvis_shoulder_coupling_loss_torch(kp3, kin.kp_names, height=sample["H"]) if w_footprint > 0 else q_pred.new_zeros(())

        tot = (l_pose + l_con + float(w_smooth) * l_sm + float(w_collision) * l_coll + float(w_footprint) * (l_foot + 0.35 * l_ka + 0.45 * l_couple)) * float(sample.get("loss_w", 1.0))
        if torch.isfinite(tot):
            opt.zero_grad()
            tot.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        v_tot = float(tot.detach().cpu())
        if st == 1:
            loss_start = v_tot
        loss_end = v_tot
        last_coll = float(l_coll.detach().cpu())
        last_foot = float(l_foot.detach().cpu())

    prev_ids = set(prev_cum.get("trained_clip_ids", []))
    all_ids = sorted(prev_ids | set(valid_ids))
    total_steps = int(prev_cum.get("total_steps", 0)) + int(steps)
    runs = int(prev_cum.get("runs", 0)) + 1

    if ckpt_out is not None:
        cp = pathlib.Path(ckpt_out)
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(cp.suffix + ".tmp")
        torch.save({
            "format": "ithaca-motion-gen/1",
            "n_dof": net.n_dof,
            "hidden": net.hidden,
            "base_y": round(float(net.base_y), 5),
            "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "n_clips": len(dataset),
            "steps": int(steps),
            "loss_start": round(loss_start, 5),
            "loss_end": round(loss_end, 5),
            "cumulative": {
                "total_steps": total_steps,
                "runs": runs,
                "n_unique_clips": len(all_ids),
                "trained_clip_ids": all_ids,
            },
        }, tmp)
        os.replace(tmp, cp)

    return net.eval(), {
        "n_clips": len(dataset),
        "n_unique_clips": len(all_ids),
        "steps": int(steps),
        "total_steps": total_steps,
        "runs": runs,
        "resumed_from": resumed_from,
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "collision_loss": round(last_coll, 6),
        "footprint_loss": round(last_foot, 6),
    }


def load_motion_control_net(ckpt_path: str | os.PathLike, device: str = "cpu") -> MotionControlNet:
    """Načte uložený checkpoint `ithaca-motion-gen/1`."""
    ck = torch.load(ckpt_path, weights_only=False, map_location=device)
    net = MotionControlNet(
        n_dof=int(ck.get("n_dof", FN.N_DOF)),
        hidden=int(ck.get("hidden", 128)),
        base_y=float(ck["base_y"]) if "base_y" in ck else None,
    ).to(device)
    net.load_state_dict(ck["state"])
    return net.eval()


def find_default_motion_gen_checkpoint(ckpt_path: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Najde výchozí checkpoint `motion_gen.pt` přes `avatar_one.sdk.core.paths`."""
    from avatar_one.sdk.core.paths import find_motion_gen_checkpoint

    return find_motion_gen_checkpoint(ckpt_path)


def _biomechanical_gait_prior(
    kin: Kin,
    phase: np.ndarray,
    walk_speed: float,
    arm_l: float,
    arm_r: float,
    height: float,
    step_freq: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Biomechanical gait cycle `(q_gait (T, D), dy_bob (T,), c_gait (T, 2))` stride-matched to `walk_speed`."""
    T = len(phase)
    D = len(kin.t.dofs)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    q_g = np.zeros((T, D), dtype=np.float32)

    spd = float(np.clip(abs(walk_speed), 0.0, 2.2))
    w_walk = float(np.clip((spd - 0.05) / 0.25, 0.0, 1.0))
    leg_len = 0.53 * float(height)
    step_len = spd / max(2.0 * max(step_freq, 0.4), 1e-3)
    # Stride-matched hip swing amplitude (clamped to anatomical walking range)
    a_hip = float(np.arcsin(np.clip(step_len / max(2.0 * leg_len, 0.5), 0.0, 0.52))) * w_walk
    a_hip = max(a_hip, 0.26 * w_walk)  # ensure clear visible stride at moderate speeds

    ph_l = phase
    ph_r = phase + math.pi

    def _leg_cycle(ph: np.ndarray, side: str) -> None:
        # Hip: forward peak at ph = pi/2 (heel strike), backward peak at ph = 3*pi/2 (toe off)
        hip = a_hip * np.sin(ph) + 0.06 * w_walk
        # Knee: smooth low-clearance walk cycle without bouncy high stepping
        swing = np.clip(np.cos(ph), 0.0, 1.0)
        stance_cushion = np.clip(np.sin(ph - 0.4), 0.0, 1.0)
        knee = w_walk * (0.06 + 0.62 * (swing ** 1.5) + 0.10 * (stance_cushion ** 2))
        # Ankle: slight dorsiflexion at heel strike, plantarflexion push-off at toe-off
        ankle = w_walk * (0.14 * np.sin(ph - 0.35) - 0.16 * np.clip(-np.sin(ph), 0.0, 1.0) ** 1.5)
        if f"hip_flexion_{side}" in dix:
            q_g[:, dix[f"hip_flexion_{side}"]] = hip
        if f"knee_flexion_{side}" in dix:
            q_g[:, dix[f"knee_flexion_{side}"]] = knee
        if f"ankle_dorsiflexion_{side}" in dix:
            q_g[:, dix[f"ankle_dorsiflexion_{side}"]] = ankle

    _leg_cycle(ph_l, "l")
    _leg_cycle(ph_r, "r")

    # Natural counter-phase arm swing + gentle elbow bend + user arm_l / arm_r lift override
    a_arm = 0.65 * a_hip
    if "shoulder_flexion_l" in dix:
        q_g[:, dix["shoulder_flexion_l"]] = -a_arm * np.sin(ph_l) + float(np.clip(arm_l, -1.0, 1.0)) * 1.15
    if "shoulder_flexion_r" in dix:
        q_g[:, dix["shoulder_flexion_r"]] = -a_arm * np.sin(ph_r) + float(np.clip(arm_r, -1.0, 1.0)) * 1.15
    if "shoulder_abduction_l" in dix:
        q_g[:, dix["shoulder_abduction_l"]] = 0.08 + 0.12 * max(0.0, float(arm_l))
    if "shoulder_abduction_r" in dix:
        q_g[:, dix["shoulder_abduction_r"]] = 0.08 + 0.12 * max(0.0, float(arm_r))
    if "elbow_flexion_l" in dix:
        q_g[:, dix["elbow_flexion_l"]] = 0.16 * w_walk + 0.14 * w_walk * np.clip(-np.sin(ph_l), 0.0, 1.0) + 0.25 * max(0.0, float(arm_l))
    if "elbow_flexion_r" in dix:
        q_g[:, dix["elbow_flexion_r"]] = 0.16 * w_walk + 0.14 * w_walk * np.clip(-np.sin(ph_r), 0.0, 1.0) + 0.25 * max(0.0, float(arm_r))

    # Subtle counter-rotation of upper torso + natural vertical pelvis bob (2x step frequency)
    if "thoracic_twist" in dix:
        q_g[:, dix["thoracic_twist"]] = -0.14 * w_walk * np.sin(ph_l)
    if "lumbar_bend" in dix:
        q_g[:, dix["lumbar_bend"]] = 0.04 * w_walk * np.cos(ph_l)
    dy_bob = (0.012 * w_walk * (-np.cos(2.0 * phase))).astype(np.float32)

    # Stance phase: foot is on ground while hip sweeps backward (cos(ph) < 0 -> d/dt sin(ph) < 0)
    if w_walk > 0.05:
        c_l = (np.cos(ph_l) <= 0.15).astype(np.float32)
        c_r = (np.cos(ph_r) <= 0.15).astype(np.float32)
    else:
        c_l = np.ones(T, dtype=np.float32)
        c_r = np.ones(T, dtype=np.float32)
    c_g = np.stack([c_l, c_r], axis=-1)
    return q_g, dy_bob, c_g


def generate_controlled_clip(
    model: MotionControlNet,
    kin: Kin | None = None,
    n_frames: int = 90,
    fps: float = 30.0,
    walk_speed: float = 0.9,
    turn_rate: float = 0.0,
    arm_l: float = 0.0,
    arm_r: float = 0.0,
    height: float | None = None,
    polish_steps: int = 15,
    device: str = "cpu",
    constraints: KinematicConstraintSet | None = None,
    constraint_ik_steps: int = 20,
    constraint_lr: float = 0.04,
) -> MotionClip:
    """Vygeneruje bezkolizní 3D `MotionClip/1` z ovládacích parametrů `(walk_speed, turn_rate, arm_l, arm_r)`.

    Kombinuje naučený neurální styl z `MotionControlNet` s biomechanicky svázaným krokem
    (fázově zamčeným na `walk_speed`), aby avatar při chůzi vždy reálně vykračoval a neklouzal.
    """
    kin = kin or Kin(device=device)
    height = float(height) if (height is not None and float(height) > 0.0) else float(getattr(kin.t, "default_height", 1.70))
    dev = torch.device(device)
    T = max(6, int(n_frames))
    dt = 1.0 / max(float(fps), 1.0)
    t_arr = np.arange(T, dtype=np.float32) * dt

    # Periodická fáze úměrná rychlosti chůze (typicky ~0.95 cyklu/s při 1.0 m/s)
    step_freq = 0.95 * max(abs(float(walk_speed)), 0.15) if abs(float(walk_speed)) > 0.05 else 0.0
    phase = 2.0 * math.pi * step_freq * t_arr

    ctrl = np.zeros((T, 5), dtype=np.float32)
    ctrl[:, 0] = float(walk_speed)
    ctrl[:, 1] = float(turn_rate)
    ctrl[:, 2] = float(np.clip(arm_l, -1.0, 1.0))
    ctrl[:, 3] = float(np.clip(arm_r, -1.0, 1.0))
    ctrl[:, 4] = phase

    # Integrace horizontální trajektorie kořene z (walk_speed, turn_rate)
    yaw = float(turn_rate) * t_arr
    x = np.zeros(T, dtype=np.float32)
    z = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        x[t] = x[t - 1] + float(walk_speed) * math.sin(float(yaw[t - 1])) * dt
        z[t] = z[t - 1] + float(walk_speed) * math.cos(float(yaw[t - 1])) * dt

    model.eval()
    with torch.no_grad():
        out = model(
            torch.as_tensor(ctrl[None], device=dev),
            kin.rom_lo,
            kin.rom_hi,
            base_y=_baseline_pelvis_height(kin, height),
        )
        q_nn = out["q"][0].clone()
        y_nn = out["root_y"][0].clone()
        c_nn = torch.sigmoid(out["contact_logits"][0]).clone()

    # Pokud neurální síť nedrží dostatečný rozsah kroku (např. po učení na převážně stojících klipech),
    # doplníme biomechanicky svázaný krok + neurální stylové reziduum tak, aby nohy věrně odpovídaly `walk_speed`.
    q_gait_np, dy_bob_np, c_gait_np = _biomechanical_gait_prior(
        kin, phase, float(walk_speed), float(arm_l), float(arm_r), float(height), float(step_freq),
    )
    q_gait = torch.as_tensor(q_gait_np, dtype=torch.float32, device=dev)
    c_gait = torch.as_tensor(c_gait_np, dtype=torch.float32, device=dev)
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    hip_ptp = 0.0
    if "hip_flexion_l" in dix and "hip_flexion_r" in dix:
        hl = q_nn[:, dix["hip_flexion_l"]]
        hr = q_nn[:, dix["hip_flexion_r"]]
        hip_ptp = float(0.5 * ((hl.max() - hl.min()) + (hr.max() - hr.min())).cpu())

    w_walk = float(np.clip((abs(float(walk_speed)) - 0.05) / 0.25, 0.0, 1.0))
    if w_walk > 0.05 and hip_ptp < 0.35:
        # Plynulý přechod: čím méně síť hýbe nohama, tím větší váhu má biomechanický krok + stylové reziduum sítě
        alpha_gait = float(np.clip(1.0 - hip_ptp / 0.35, 0.35, 1.0)) * w_walk
        q_nn_res = (q_nn - q_nn.mean(dim=0, keepdim=True)) * 0.35
        q0 = ((1.0 - alpha_gait) * q_nn + alpha_gait * (q_gait + q_nn_res)).clamp(kin.rom_lo, kin.rom_hi)
        y0 = y_nn.mean() + torch.as_tensor(dy_bob_np, dtype=torch.float32, device=dev) + 0.25 * (y_nn - y_nn.mean())
        c_prob = (1.0 - alpha_gait) * c_nn + alpha_gait * c_gait
    else:
        q0 = q_nn
        y0 = y_nn
        c_prob = c_nn

    rv_np = np.stack([np.zeros(T), yaw, np.zeros(T)], axis=-1).astype(np.float32)
    rr_t = rotvec_to_R(torch.as_tensor(rv_np, device=dev))
    rp_base = torch.as_tensor(np.stack([x, y0.cpu().numpy(), z], axis=-1), dtype=torch.float32, device=dev)
    Ht = torch.full((T,), float(height), dtype=torch.float32, device=dev)

    # Krátký fyzikální polish (Self-Collision + Mapa chůze + hladkost)
    if polish_steps > 0:
        q_opt = q0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([q_opt], lr=0.02)
        for _ in range(int(polish_steps)):
            q_c = q_opt.clamp(kin.rom_lo, kin.rom_hi)
            Rw, Pw, sf = kin.fk(rr_t, rp_base, q_c, Ht)
            kp3 = kin.keypoints(Rw, Pw, sf, Ht)
            l_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(height))
            l_foot = footprint_map_loss_torch(kp3, kin.kp_names, contact_feet=c_prob)
            l_anc = (q_c - q0).pow(2).mean()
            l_vel = (q_c[1:] - q_c[:-1]).pow(2).mean() if T > 1 else q_c.new_zeros(())
            l_sm = (q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]).pow(2).mean() if T > 2 else q_c.new_zeros(())
            loss = 25.0 * l_coll + 8.0 * l_foot + 0.4 * l_anc + 6.0 * l_sm + 0.8 * l_vel
            if not torch.isfinite(loss):
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        q_final = q_opt.detach().clamp(kin.rom_lo, kin.rom_hi)
    else:
        q_final = q0.clamp(kin.rom_lo, kin.rom_hi)

    # Jemné zero-phase vyhlazení trajektorie (potlačí vysokofrekvenční chvění a trhaný skluz)
    if T >= 5:
        q_np = q_final.cpu().numpy()
        for di in range(q_np.shape[1]):
            q_np[:, di] = _smooth_1d(q_np[:, di], win=5)
        q_final = torch.as_tensor(q_np, dtype=torch.float32, device=dev).clamp(kin.rom_lo, kin.rom_hi)
        rp_np = rp_base.cpu().numpy()
        rp_np[:, 1] = _smooth_1d(rp_np[:, 1], win=5)
        rp_base = torch.as_tensor(rp_np, dtype=torch.float32, device=dev)

    # Posazení nejnižšího bodu chodidel na podlahu Y = 0 + výpočet finálních metrik
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(rr_t, rp_base, q_final, Ht)
        kp3_np = kin.keypoints(Rw, Pw, sf, Ht).cpu().numpy()

    min_y = float(np.nanmin(kp3_np[:, :, 1]))
    rp_final = rp_base.cpu().numpy().copy()
    rp_final[:, 1] -= min_y
    kp3_np[:, :, 1] -= min_y

    cf_np = (c_prob.cpu().numpy() > 0.5).astype(np.uint8)
    _, coll_stats = capsule_self_collision_np(kp3_np, kin.kp_names, height=float(height))
    _, footprints, foot_stats = extract_footprints_and_loss_np(
        kp3_np, kin.kp_names, contact_feet=cf_np if int(cf_np.sum()) >= 4 else None, fps=fps,
    )

    mc = MotionClip(
        frames=np.arange(T, dtype=int),
        fps=float(fps),
        q=q_final.cpu().numpy().astype(np.float64),
        root_pos=rp_final.astype(np.float64),
        root_rot=rv_np.astype(np.float64),
        height=float(height),
        contact_feet=cf_np,
        solver="motion_gen/1",
        meta={
            "controls": {
                "walk_speed": round(float(walk_speed), 3),
                "turn_rate": round(float(turn_rate), 3),
                "arm_l": round(float(arm_l), 3),
                "arm_r": round(float(arm_r), 3),
            },
            "collision_mm": coll_stats["max_pen_mm"],
            "footprint_err_mm": foot_stats["slip_mm"],
            "walk_map_score": foot_stats["walk_map_score"],
            "n_footprints": len(footprints),
        },
    )
    if constraints is not None:
        mc = project_kinematic_constraints(
            mc,
            constraints,
            kin=kin,
            ik_steps=constraint_ik_steps,
            lr=constraint_lr,
        )
        c_metrics = evaluate_constraint_following(mc, constraints, kin=kin)
        with torch.no_grad():
            rr_c = rotvec_to_R(torch.as_tensor(np.asarray(mc.root_rot, np.float32), device=dev))
            rp_c = torch.as_tensor(np.asarray(mc.root_pos, np.float32), device=dev)
            q_c = torch.as_tensor(np.asarray(mc.q, np.float32), device=dev)
            Rw, Pw, sf = kin.fk(rr_c, rp_c, q_c, Ht)
            kp3_c = kin.keypoints(Rw, Pw, sf, Ht).cpu().numpy()
        _, coll_c = capsule_self_collision_np(kp3_c, kin.kp_names, height=float(height))
        _, fps_c, foot_c = extract_footprints_and_loss_np(
            kp3_c,
            kin.kp_names,
            contact_feet=mc.contact_feet if (mc.contact_feet is not None and int(mc.contact_feet.sum()) >= 4) else None,
            fps=fps,
        )
        mc.meta = {
            **mc.meta,
            "collision_mm": coll_c["max_pen_mm"],
            "footprint_err_mm": foot_c["slip_mm"],
            "walk_map_score": foot_c["walk_map_score"],
            "n_footprints": len(fps_c),
            "constraints": c_metrics,
        }
    return mc
