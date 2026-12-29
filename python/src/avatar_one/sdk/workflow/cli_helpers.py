"""Shared CLI helpers for loading MotionClip/1 segments, cameras, and demo clips."""

from __future__ import annotations

import json
import pathlib
import sys

from avatar_one.sdk.core.paths import REPO_ROOT

REPO = REPO_ROOT


def get_workflow_repo(default_repo: pathlib.Path = REPO_ROOT) -> pathlib.Path:
    """Resolve active workflow repo root (honoring test monkeypatches on CLI modules and `__main__`)."""
    if default_repo != REPO_ROOT:
        return pathlib.Path(default_repo)
    if REPO != REPO_ROOT:
        return pathlib.Path(REPO)
    main_mod = sys.modules.get("avatar_one.sdk.workflow.__main__")
    if main_mod is not None:
        main_repo = getattr(main_mod, "REPO", None)
        if main_repo is not None and main_repo != REPO_ROOT:
            return pathlib.Path(main_repo)
    return pathlib.Path(default_repo)


def _default_template(repo: pathlib.Path | None = None):
    from avatar_one.sdk.core import load_template
    from avatar_one.sdk.core.paths import default_species_template

    eff_repo = pathlib.Path(repo) if repo is not None else get_workflow_repo(REPO)
    cand = default_species_template(eff_repo if eff_repo != REPO_ROOT else None)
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
    rr[:, 1] = np.pi
    return MotionClip(
        frames=np.arange(n_frames, dtype=int),
        fps=fps,
        q=q,
        root_pos=rp,
        root_rot=rr,
        height=float(tpl.default_height),
        solver="demo/1",
    )


def _load_clip_from_arrays_npz(path: pathlib.Path):
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    with np.load(path, allow_pickle=False) as d:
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
            elif "kp2d" in files:
                n_t = int(len(d["kp2d"]))
            else:
                raise KeyError(f"Missing 'q'/'q_fit'/'q_track' and frame length keys in {path}")
            q = np.zeros((n_t, 40), dtype=float)
        rp = (
            np.asarray(d["root_pos_fit" if "root_pos_fit" in files else "root_pos"], float)
            if ("root_pos_fit" in files or "root_pos" in files)
            else np.tile(np.array([0.0, 0.95, 2.8]), (len(q), 1))
        )
        rr = (
            np.asarray(d["root_rot_fit" if "root_rot_fit" in files else "root_rot"], float)
            if ("root_rot_fit" in files or "root_rot" in files)
            else np.zeros((len(q), 3))
        )
        fr = (
            np.asarray(d["frame" if "frame" in files else "frames"], int)
            if ("frame" in files or "frames" in files)
            else np.arange(len(q), dtype=int)
        )
        fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in files else 30.0
        height = 1.70
        if "height" in files:
            h_val = float(np.asarray(d["height"]).reshape(-1)[0])
            if np.isfinite(h_val) and h_val > 0.3:
                height = h_val
        ground_R = np.asarray(d["ground_R"], float) if "ground_R" in files else np.eye(3)
        ground_shift = np.asarray(d["ground_shift"], float).reshape(3) if "ground_shift" in files else np.zeros(3)
        ground_d = float(np.asarray(d["ground_d"]).reshape(-1)[0]) if "ground_d" in files else 0.0
        c_pts = np.asarray(d["contact_pts"], bool) if "contact_pts" in files else None
        c_feet = np.asarray(d["contact_feet"], bool) if "contact_feet" in files else None
    return MotionClip(
        frames=fr,
        fps=fps,
        q=q,
        root_pos=rp,
        root_rot=rr,
        height=height,
        ground_R=ground_R,
        ground_shift=ground_shift,
        ground_d=ground_d,
        contact_pts=c_pts,
        contact_feet=c_feet,
        solver="spacetime/1",
    )


def _infer_source_dimensions(npz_path: pathlib.Path, kp2d, sc) -> tuple[float, float]:
    """Infer source video `(width, height)` from `video.json`, `masks.npz`, or 2D detections."""
    import numpy as np
    from avatar_one.sdk.core.camera import extract_video_meta_dimensions, reconcile_source_dimensions

    meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
    w_cand, h_cand = 0.0, 0.0
    vid_json = meta_dir / "video.json"
    if vid_json.is_file():
        try:
            w_cand, h_cand = extract_video_meta_dimensions(json.loads(vid_json.read_text(encoding="utf-8")))
        except Exception:
            pass
    if w_cand <= 0.0 or h_cand <= 0.0:
        try:
            from avatar_one.sdk.perception.masks import find_mask_cache

            mp = find_mask_cache(meta_dir.name)
            if mp is not None and mp.is_file():
                with np.load(mp, allow_pickle=False) as mz:
                    if "W" in mz.files and "H" in mz.files:
                        w_m, h_m = float(mz["W"]), float(mz["H"])
                        if w_m > 0.0 and h_m > 0.0:
                            w_cand, h_cand = w_m, h_m
                    if (w_cand <= 0.0 or h_cand <= 0.0) and "mask" in mz.files and len(mz["mask"]) > 0:
                        sc_m = float(mz["scale"]) if "scale" in mz.files else 1.0
                        w_cand = float(mz["mask"].shape[2]) / max(sc_m, 1e-3)
                        h_cand = float(mz["mask"].shape[1]) / max(sc_m, 1e-3)
        except Exception:
            pass
    w_rec, h_rec = reconcile_source_dimensions(w_cand, h_cand, kp2d=kp2d, score=sc)
    if w_rec > 0.0 and h_rec > 0.0:
        return w_rec, h_rec
    return 1920.0, 1080.0


def _broadcast_1d(raw, T: int) -> "object":
    import numpy as np

    arr = np.asarray(raw, dtype=float).reshape(-1)
    if len(arr) == 1:
        return np.full(T, float(arr[0]), dtype=float)
    if len(arr) >= T:
        return arr[:T].astype(float)
    return np.pad(arr, (0, T - len(arr)), mode="edge").astype(float)


def _build_cameras_and_kp2d(tpl, clip, npz_path: pathlib.Path | None):
    """Načte 2D klíčové body a kalibrované kamery (vč. `R_cw`, `t_cw` a `cam_fy`) z `.arrays.npz`."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.camera import Camera
    from avatar_one.sdk.core.kinematics import Pose, keypoint_positions

    T = clip.T
    kp_names = [k.name for k in tpl.keypoints]
    cam_keys = {"cam_f", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "R_cw", "t_cw", "head_pos_cam"}
    if npz_path is not None and npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as d:
            files = set(d.files)
            has_kp = ("kp2d_det" in files) or ("kp2d" in files)
            has_cam = bool(files & cam_keys)
            if has_kp or has_cam:
                kp_raw = np.asarray(d["kp2d_det" if "kp2d_det" in files else "kp2d"], float) if has_kp else None
                kp2d = kp_raw[..., :2].copy() if kp_raw is not None else None
                if "kp2d_det_score" in files:
                    sc = np.asarray(d["kp2d_det_score"], float)
                elif kp_raw is not None and kp_raw.shape[-1] >= 3:
                    sc = kp_raw[..., 2].copy()
                elif kp2d is not None:
                    sc = np.isfinite(kp2d).all(axis=-1).astype(float) * 0.95
                else:
                    sc = None

                w_src, h_src = (
                    _infer_source_dimensions(npz_path, kp2d, sc)
                    if not ({"cam_cx", "cam_cy"} <= files and bool(files & {"cam_f", "cam_fx", "cam_fy"}))
                    else (0.0, 0.0)
                )
                cx = _broadcast_1d(d["cam_cx"], T) if "cam_cx" in files else np.full(T, 0.5 * w_src, dtype=float)
                cy = _broadcast_1d(d["cam_cy"], T) if "cam_cy" in files else np.full(T, 0.5 * h_src, dtype=float)
                w_arr = np.full(T, max(round(w_src), 64.0), dtype=float) if w_src > 0.0 else np.maximum(np.round(2.0 * cx), 64.0)
                h_arr = np.full(T, max(round(h_src), 64.0), dtype=float) if h_src > 0.0 else np.maximum(np.round(2.0 * cy), 64.0)

                if "cam_f" in files:
                    fx = _broadcast_1d(d["cam_f"], T)
                elif "cam_fx" in files:
                    fx = _broadcast_1d(d["cam_fx"], T)
                elif "cam_fy" in files:
                    fx = _broadcast_1d(d["cam_fy"], T)
                else:
                    from avatar_one.sdk.core.camera import extract_video_meta_focal_px

                    f_m = 0.0
                    meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
                    vj = meta_dir / "video.json"
                    if vj.is_file():
                        try:
                            f_m = extract_video_meta_focal_px(
                                json.loads(vj.read_text(encoding="utf-8")),
                                target_size=(float(np.median(w_arr)), float(np.median(h_arr))),
                            )
                        except Exception:
                            f_m = 0.0
                    fx = np.full(T, f_m, dtype=float) if f_m > 10.0 else (0.85 * np.maximum(w_arr, h_arr))
                fy = _broadcast_1d(d["cam_fy"], T) if "cam_fy" in files else fx.copy()

                if {"cam_cx", "cam_cy"} <= files and kp2d is not None:
                    from avatar_one.sdk.core.camera import reconcile_source_dimensions

                    w0, h0 = float(np.median(w_arr)), float(np.median(h_arr))
                    rw, rh = reconcile_source_dimensions(w0, h0, kp2d=kp2d, score=sc)
                    if rw > 1.15 * w0 and rh > 1.15 * h0:
                        wi, hi = _infer_source_dimensions(npz_path, kp2d, sc)
                        wt, ht = (wi, hi) if (wi > 1.15 * w0 and hi > 1.15 * h0) else (rw, rh)
                        sx, sy = wt / max(w0, 1.0), ht / max(h0, 1.0)
                        if abs(sx - sy) / max(sx, sy) < 0.05:
                            s_up = 0.5 * (sx + sy)
                            cx, cy, fx, fy = cx * s_up, cy * s_up, fx * s_up, fy * s_up
                            w_arr = np.full(T, max(round(wt), 64.0), dtype=float)
                            h_arr = np.full(T, max(round(ht), 64.0), dtype=float)

                R_cw_seq, t_cw_seq = None, None
                if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                    hrw = np.broadcast_to(np.asarray(d["head_rot_world"], float), (T, 3))
                    hrc = np.broadcast_to(np.asarray(d["head_rot_cam"], float), (T, 3))
                    R_hw = Rotation.from_rotvec(hrw).as_matrix()
                    R_hc = Rotation.from_rotvec(hrc).as_matrix()
                    R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)
                    t_hw = np.broadcast_to(np.asarray(d["head_pos_world"], float), (T, 3))
                    t_hc = np.broadcast_to(np.asarray(d["head_pos_cam"], float), (T, 3))
                    t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
                elif "R_cw" in files:
                    r_raw = np.asarray(d["R_cw"], float)
                    R_cw_seq = np.broadcast_to(r_raw[None], (T, 3, 3)).copy() if r_raw.ndim == 2 else r_raw[:T].copy()
                    if "t_cw" in files:
                        t_raw = np.asarray(d["t_cw"], float)
                        t_cw_seq = np.broadcast_to(t_raw[None], (T, 3)).copy() if t_raw.ndim == 1 else t_raw[:T].copy()
                    else:
                        t_cw_seq = np.zeros((T, 3), dtype=float)

                cams = []
                for t in range(T):
                    cam = Camera(
                        width=int(w_arr[t]),
                        height=int(h_arr[t]),
                        f=float(fx[t]),
                        cx=float(cx[t]),
                        cy=float(cy[t]),
                        **({"R": R_cw_seq[t], "t": t_cw_seq[t]} if R_cw_seq is not None and t_cw_seq is not None else {}),
                    )
                    cam.fx = float(fx[t])  # type: ignore[attr-defined]
                    cam.fy = float(fy[t])  # type: ignore[attr-defined]
                    cams.append(cam)

                if kp2d is None or sc is None:
                    kp2d = np.zeros((T, len(kp_names), 2), dtype=float)
                    sc = np.full((T, len(kp_names)), 0.95, dtype=float)
                    for t in range(T):
                        K3 = keypoint_positions(tpl, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))
                        uv, _ = cams[t].project(K3)
                        kp2d[t] = uv

                kp_list = []
                for t in range(min(T, len(kp2d))):
                    row = {}
                    for ki, kname in enumerate(kp_names):
                        if ki < kp2d.shape[1] and sc[t, ki] > 0.25 and np.isfinite(kp2d[t, ki]).all():
                            row[kname] = (float(kp2d[t, ki, 0]), float(kp2d[t, ki, 1]), float(sc[t, ki]))
                    kp_list.append(row)
                return cams, kp_list, kp2d, sc

    # Syntetická kamera + přesné 2D projekce pro demo režim
    cam = Camera(width=1280, height=720, f=1400.0, cx=640.0, cy=360.0)
    cam.fx = 1400.0  # type: ignore[attr-defined]
    cam.fy = 1400.0  # type: ignore[attr-defined]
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
