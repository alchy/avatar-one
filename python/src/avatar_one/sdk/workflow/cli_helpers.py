"""Shared CLI helpers for loading MotionClip/1 segments, cameras, and demo clips."""

from __future__ import annotations

import json
import pathlib

from avatar_one.sdk.core.paths import REPO_ROOT

REPO = REPO_ROOT


def _default_template():
    from avatar_one.sdk.core import load_template
    from avatar_one.sdk.core.paths import default_species_template

    cand = default_species_template(REPO if REPO != REPO_ROOT else None)
    return load_template(cand if cand.is_file() else default_species_template())


def _make_demo_clip(tpl, n_frames: int = 16, fps: float = 30.0):
    """Vytvoří krátký syntetický klip s gestem ruky a přikývnutím pro demo běh z editoru."""
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    dof_names = [d.name for d in tpl.dofs]
    t = np.linspace(0.0, 1.0, n_frames)
    q = np.zeros((n_frames, len(dof_names)), dtype=float)
    for name, amp, freq in [
        ("shoulder_flexion_r", 0.75, 1.0),
        ("elbow_flexion_r", 0.55, 1.0),
        ("cervical_flexion", 0.22, 2.0),
        ("hip_flexion_l", 0.15, 1.0),
        ("hip_flexion_r", -0.15, 1.0),
    ]:
        if name in dof_names:
            q[:, tpl.dof_index(name)] = amp * np.sin(np.pi * freq * t)
    rp = np.zeros((n_frames, 3), dtype=float)
    rp[:, 1] = 0.0
    rp[:, 2] = 3.2 + 0.12 * t
    rr = np.zeros((n_frames, 3), dtype=float)
    rr[:, 1] = np.pi  # postava stojí před kamerou (+Z) čelem ke kameře
    return MotionClip(
        frames=np.arange(n_frames, dtype=int),
        fps=fps,
        q=q,
        root_pos=rp,
        root_rot=rr,
        solver="demo/1",
    )


def _load_clip_from_arrays_npz(path: pathlib.Path):
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    d = np.load(path, allow_pickle=False)
    files = set(d.files)
    if "q_fit" in files:
        q = np.asarray(d["q_fit"], float)
    elif "q_track" in files:
        q = np.asarray(d["q_track"], float)
    elif "q" in files:
        q = np.asarray(d["q"], float)
    else:
        if "frame" in files:
            n_t = int(len(d["frame"]))
        elif "frames" in files:
            n_t = int(len(d["frames"]))
        elif "kp2d_det" in files:
            n_t = int(len(d["kp2d_det"]))
        else:
            raise KeyError(f"Missing 'q'/'q_fit'/'q_track' and frame length keys in {path}")
        q = np.zeros((n_t, 40), dtype=float)
    rp = np.asarray(d["root_pos_fit" if "root_pos_fit" in files else "root_pos"], float) if (
        "root_pos_fit" in files or "root_pos" in files) else np.tile(np.array([0.0, 0.95, 2.8]), (len(q), 1))
    rr = np.asarray(d["root_rot_fit" if "root_rot_fit" in files else "root_rot"], float) if (
        "root_rot_fit" in files or "root_rot" in files) else np.zeros((len(q), 3))
    fr = np.asarray(d["frame" if "frame" in files else "frames"], int) if (
        "frame" in files or "frames" in files) else np.arange(len(q), dtype=int)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 30.0
    ground_R = np.asarray(d["ground_R"], float) if "ground_R" in files else np.eye(3)
    ground_d = float(np.asarray(d["ground_d"]).reshape(-1)[0]) if "ground_d" in files else 0.0
    c_pts = np.asarray(d["contact_pts"], bool) if "contact_pts" in files else None
    c_feet = np.asarray(d["contact_feet"], bool) if "contact_feet" in files else None
    return MotionClip(
        frames=fr, fps=fps, q=q, root_pos=rp, root_rot=rr,
        ground_R=ground_R, ground_d=ground_d,
        contact_pts=c_pts, contact_feet=c_feet, solver="spacetime/1",
    )


def _build_cameras_and_kp2d(tpl, clip, npz_path: pathlib.Path | None):
    """Načte 2D klíčové body a přesně kalibrované kamery (vč. extrinziky R_cw, t_cw) z .arrays.npz."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.camera import Camera
    from avatar_one.sdk.core.kinematics import Pose, keypoint_positions

    T = clip.T
    if npz_path is not None and npz_path.is_file():
        d = np.load(npz_path, allow_pickle=False)
        files = set(d.files)
        if "kp2d_det" in files and "kp2d_det_score" in files:
            kp2d = np.asarray(d["kp2d_det"], float)
            sc = np.asarray(d["kp2d_det_score"], float)
            fx = np.asarray(d["cam_fx"], float) if "cam_fx" in files else np.full(T, 1600.0)
            cx = np.asarray(d["cam_cx"], float) if "cam_cx" in files else np.full(T, 960.0)
            cy = np.asarray(d["cam_cy"], float) if "cam_cy" in files else np.full(T, 540.0)
            R_cw_seq, t_cw_seq = None, None
            if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                R_hw = Rotation.from_rotvec(np.asarray(d["head_rot_world"], float)).as_matrix()
                R_hc = Rotation.from_rotvec(np.asarray(d["head_rot_cam"], float)).as_matrix()
                R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)
                t_hw = np.asarray(d["head_pos_world"], float)
                t_hc = np.asarray(d["head_pos_cam"], float)
                t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
            elif {"R_cw", "t_cw"} <= files:
                R_cw_seq = np.asarray(d["R_cw"], float)
                t_cw_seq = np.asarray(d["t_cw"], float)
            cams = [
                Camera(
                    width=int(max(round(2 * cx[t]), 640)),
                    height=int(max(round(2 * cy[t]), 480)),
                    f=float(fx[t]), cx=float(cx[t]), cy=float(cy[t]),
                    **({"R": R_cw_seq[t], "t": t_cw_seq[t]} if R_cw_seq is not None else {}),
                )
                for t in range(T)
            ]
            kp_names = [k.name for k in tpl.keypoints]
            kp_list = []
            for t in range(T):
                row = {}
                for ki, kname in enumerate(kp_names):
                    if ki < kp2d.shape[1] and sc[t, ki] > 0.25 and np.isfinite(kp2d[t, ki]).all():
                        row[kname] = (float(kp2d[t, ki, 0]), float(kp2d[t, ki, 1]), float(sc[t, ki]))
                kp_list.append(row)
            return cams, kp_list, kp2d, sc

    # Syntetická kamera + přesné 2D projekce pro demo režim
    kp_names = [k.name for k in tpl.keypoints]
    cam = Camera(width=1280, height=720, f=1400.0, cx=640.0, cy=360.0)
    cams = [cam] * T
    kp2d = np.zeros((T, len(kp_names), 2), dtype=float)
    sc = np.full((T, len(kp_names)), 0.95, dtype=float)
    kp_list = []
    for t in range(T):
        K3 = keypoint_positions(tpl, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))
        uv, _ = cam.project(K3)
        kp2d[t] = uv
        row = {kname: (float(uv[ki, 0]), float(uv[ki, 1]), 0.95) for ki, kname in enumerate(kp_names)}
        kp_list.append(row)
    return cams, kp_list, kp2d, sc


# --------------------------------------------------------------------------- 1) list-actions

