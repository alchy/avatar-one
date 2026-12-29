"""Standalone raw video extraction into canonical MotionClip/1 segments (.arrays.npz).

Allows avatar-one to ingest any raw .mp4/.mov video directly without depending on
ithaca-avatar3:
  1. Reads video geometry/fps and estimates pinhole camera intrinsics (fx, fy, cx, cy).
  2. Extracts 25 canonical ragdoll 2D keypoints (`kp2d_det`, `kp2d_det_score`) via
     rtmlib Wholebody (HALPE/COCO-WholeBody 133 -> 25 ragdoll mapping) or optional
     custom detector callback.
  3. Cleans single-frame detection teleports via confidence-aware median filtering.
  4. Writes `meta/<video>/video.json`, `focal.json`, and `segments/<start>-<end>.arrays.npz`
     directly compatible with `fit-motion`, `infer-nn`, `fit-body`, `fit-head`, and `export-glb`.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import warnings
from typing import Callable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_LOG = logging.getLogger(__name__)
N_DOF_DEFAULT = 40
_PELVIS_HEIGHT_M = 0.92
_HEAD_HEIGHT_M = 1.52


# Canonical 25 keypoint order matching templates/species/human-rig.json 1:1
RAGDOLL_25_NAMES: tuple[str, ...] = (
    "nose", "eye_l", "eye_r", "ear_l", "ear_r", "head_top", "neck",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hand_tip_l", "hand_tip_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
    "heel_l", "heel_r", "toe_l", "toe_r",
)

# Direct index map (ragdoll_idx -> coco133_idx) from COCO-WholeBody (133 keypoints) to RAGDOLL_25
_COCO133_TO_RAGDOLL: dict[int, int] = {
    0: 0,    # nose
    1: 1,    # eye_l
    2: 2,    # eye_r
    3: 3,    # ear_l
    4: 4,    # ear_r
    7: 5,    # shoulder_l (COCO 5 = left_shoulder)
    8: 6,    # shoulder_r (COCO 6 = right_shoulder)
    9: 7,    # elbow_l    (COCO 7 = left_elbow)
    10: 8,   # elbow_r    (COCO 8 = right_elbow)
    11: 9,   # wrist_l    (COCO 9 = left_wrist)
    12: 10,  # wrist_r    (COCO 10 = right_wrist)
    15: 11,  # hip_l      (COCO 11 = left_hip)
    16: 12,  # hip_r      (COCO 12 = right_hip)
    17: 13,  # knee_l     (COCO 13 = left_knee)
    18: 14,  # knee_r     (COCO 14 = right_knee)
    19: 15,  # ankle_l    (COCO 15 = left_ankle)
    20: 16,  # ankle_r    (COCO 16 = right_ankle)
    21: 19,  # heel_l     (COCO-WholeBody 19 = left_heel)
    22: 22,  # heel_r     (COCO-WholeBody 22 = right_heel)
    23: 17,  # toe_l      (COCO-WholeBody 17 = left_big_toe)
    24: 20,  # toe_r      (COCO-WholeBody 20 = right_big_toe)
}


def estimate_camera_intrinsics(
    width: int,
    height: int,
    fov_deg: float | None = None,
) -> tuple[float, float, float, float]:
    """Estimate pinhole camera intrinsics (fx, fy, cx, cy) in pixels."""
    w, h = float(max(width, 1)), float(max(height, 1))
    if fov_deg is not None and 5.0 < float(fov_deg) < 160.0:
        f = 0.5 * max(w, h) / math.tan(math.radians(float(fov_deg)) * 0.5)
    else:
        f = 0.90 * max(w, h)
    return float(f), float(f), 0.5 * w, 0.5 * h


def map_wholebody133_to_ragdoll25(
    kpts: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a single person's COCO-WholeBody (133, 2) or COCO-17 (17, 2) into canonical (25, 2) + (25,)."""
    out_xy = np.zeros((25, 2), dtype=np.float32)
    out_sc = np.zeros((25,), dtype=np.float32)
    n_in = len(kpts)

    for r_idx, c_idx in _COCO133_TO_RAGDOLL.items():
        if c_idx < n_in:
            out_xy[r_idx] = kpts[c_idx, :2]
            out_sc[r_idx] = float(scores[c_idx])

    # Derived neck = midpoint of shoulders
    if out_sc[7] > 0.1 and out_sc[8] > 0.1:
        out_xy[6] = 0.5 * (out_xy[7] + out_xy[8])
        out_sc[6] = min(out_sc[7], out_sc[8])

    # Derived head_top = above eyes/ears midpoint by ~1.35 * inter-ocular distance
    if out_sc[1] > 0.1 and out_sc[2] > 0.1:
        eye_mid = 0.5 * (out_xy[1] + out_xy[2])
        iod = max(float(np.linalg.norm(out_xy[1] - out_xy[2])), 10.0)
        up = np.array([0.0, -1.0], dtype=np.float32)
        if out_sc[6] > 0.1:
            v = eye_mid - out_xy[6]
            vn = float(np.linalg.norm(v))
            if vn > 1e-3:
                up = v / vn
        out_xy[5] = eye_mid + up * (1.35 * iod)
        out_sc[5] = 0.75 * min(out_sc[1], out_sc[2])

    # Hand tips (13=hand_tip_l, 14=hand_tip_r) from WholeBody fingertips / hand landmarks or wrist+forearm fallback
    for r_idx, tip_ids, sl, w_idx, e_idx in (
        (13, (99, 103, 107), slice(91, 112), 11, 9),
        (14, (120, 124, 128), slice(112, 133), 12, 10),
    ):
        if n_in >= 133:
            tip_idx = np.asarray(tip_ids, dtype=int)
            tip_sc = scores[tip_idx]
            tip_ok = tip_sc > 0.2
            hs = scores[sl]
            hand_ok = hs > 0.2
            if np.any(tip_ok):
                out_xy[r_idx] = np.mean(kpts[tip_idx][tip_ok, :2], axis=0)
                out_sc[r_idx] = float(np.mean(tip_sc[tip_ok]))
                continue
            if np.any(hand_ok):
                out_xy[r_idx] = np.mean(kpts[sl][hand_ok, :2], axis=0)
                out_sc[r_idx] = float(np.mean(hs[hand_ok]))
                continue
        if out_sc[w_idx] > 0.2 and out_sc[e_idx] > 0.2:
            out_xy[r_idx] = out_xy[w_idx] + 0.55 * (out_xy[w_idx] - out_xy[e_idx])
            out_sc[r_idx] = 0.5 * min(out_sc[w_idx], out_sc[e_idx])
        else:
            out_xy[r_idx] = out_xy[w_idx]
            out_sc[r_idx] = out_sc[w_idx] * 0.5

    return out_xy, out_sc


def clean_kp2d_teleports(
    kp2d: np.ndarray,
    score: np.ndarray,
    jump_px: float = 85.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress single-frame 2D keypoint teleports by replacing isolated jumps with temporal median."""
    kp = np.asarray(kp2d, dtype=np.float32).copy()
    sc = np.asarray(score, dtype=np.float32).copy()
    T = len(kp)
    if T < 3:
        return kp, sc

    for t in range(1, T - 1):
        mid = 0.5 * (kp[t - 1] + kp[t + 1])
        d_prev = np.linalg.norm(kp[t] - kp[t - 1], axis=-1)
        d_next = np.linalg.norm(kp[t] - kp[t + 1], axis=-1)
        d_span = np.linalg.norm(kp[t + 1] - kp[t - 1], axis=-1)
        is_jump = (d_prev > jump_px) & (d_next > jump_px) & (d_span < jump_px * 1.2)
        if np.any(is_jump):
            kp[t, is_jump] = mid[is_jump]
            sc[t, is_jump] = np.minimum(sc[t, is_jump], 0.35)
    return kp, sc


def _build_default_detector() -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None:
    """Create a lazy rtmlib Wholebody detector if installed in the environment."""
    try:
        from rtmlib import Wholebody  # type: ignore

        wb = Wholebody(to_openpose=False, mode="balanced", backend="onnxruntime", device="cpu")

        def _detect(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            kpts, scores = wb(bgr)
            if kpts is None or len(kpts) == 0:
                return np.zeros((25, 2), dtype=np.float32), np.zeros((25,), dtype=np.float32)
            # Pick person with largest confident keypoint sum
            best_i = int(np.argmax(np.sum(np.clip(scores, 0.0, 1.0), axis=1)))
            return map_wholebody133_to_ragdoll25(np.asarray(kpts[best_i]), np.asarray(scores[best_i]))

        return _detect
    except Exception as exc:
        msg = f"rtmlib Wholebody detector unavailable ({type(exc).__name__}: {exc}); 2D keypoints will be zeros."
        _LOG.warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return None


def extract_video_segment(
    video_path: pathlib.Path | str,
    out_meta_root: pathlib.Path | str,
    start_frame: int = 0,
    max_frames: int = 90,
    stride: int = 1,
    fov_deg: float | None = None,
    detector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Extract a raw video segment into canonical meta/<video>/segments/<start>-<end>.arrays.npz."""
    vp = pathlib.Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Video not found: {vp}")

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    det_fn = detector if detector is not None else _build_default_detector()
    if det_fn is None:
        warnings.warn(
            "No 2D keypoint detector available (rtmlib failed or not installed); "
            "extracted kp2d_det will be zeros.",
            RuntimeWarning,
            stacklevel=2,
        )
    f_start = max(0, int(start_frame))
    step = max(1, int(stride))
    frames_idx: list[int] = []
    kp_list: list[np.ndarray] = []
    sc_list: list[np.ndarray] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    cur_f = f_start
    try:
        while len(frames_idx) < int(max_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if (cur_f - f_start) % step == 0:
                if det_fn is not None:
                    xy, sc = det_fn(bgr)
                else:
                    xy = np.zeros((25, 2), dtype=np.float32)
                    sc = np.zeros((25,), dtype=np.float32)
                frames_idx.append(cur_f)
                kp_list.append(np.asarray(xy, dtype=np.float32))
                sc_list.append(np.asarray(sc, dtype=np.float32))
            cur_f += 1
    finally:
        cap.release()

    if not frames_idx:
        raise RuntimeError(f"No frames decoded from {vp}")

    T = len(frames_idx)
    frames_arr = np.asarray(frames_idx, dtype=np.int32)
    kp_raw = np.stack(kp_list, axis=0)
    sc_raw = np.stack(sc_list, axis=0)
    kp_clean, sc_clean = clean_kp2d_teleports(kp_raw, sc_raw)

    fx, fy, cx, cy = estimate_camera_intrinsics(w, h, fov_deg=fov_deg)
    cam_fx = np.full((T,), fx, dtype=np.float32)
    cam_fy = np.full((T,), fy, dtype=np.float32)
    cam_cx = np.full((T,), cx, dtype=np.float32)
    cam_cy = np.full((T,), cy, dtype=np.float32)

    # Neutral/2D-initialized 3D motion & camera-extrinsics defaults so freshly extracted
    # segments work seamlessly with downstream fit-motion / fit-head / preview / scan-clips.
    # In Y-up SDK world frame (`R_cw = diag(-1, -1, 1)`), pelvis sits ~0.92 m above root and
    # `root_rot = [0, pi, 0]` faces the camera.
    q_init = np.zeros((T, N_DOF_DEFAULT), dtype=np.float32)
    root_rot = np.tile(np.array([0.0, math.pi, 0.0], dtype=np.float32), (T, 1))
    R_cw_0 = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    ground_R = np.eye(3, dtype=np.float32)
    ground_d = np.zeros((1,), dtype=np.float32)

    z_frames = np.full((T,), 2.8, dtype=np.float64)
    pel_cam = np.zeros((T, 3), dtype=np.float64)
    has_pel = np.zeros((T,), dtype=bool)
    for t in range(T):
        z_est = 2.8
        has_hips = sc_clean[t, 15] > 0.2 and sc_clean[t, 16] > 0.2
        has_sh = sc_clean[t, 7] > 0.2 and sc_clean[t, 8] > 0.2
        has_ank = sc_clean[t, 19] > 0.2 and sc_clean[t, 20] > 0.2
        if has_hips:
            hip_uv = 0.5 * (kp_clean[t, 15] + kp_clean[t, 16])
            if has_sh:
                sh_uv = 0.5 * (kp_clean[t, 7] + kp_clean[t, 8])
                torso_px = float(np.linalg.norm(sh_uv - hip_uv))
                if torso_px > 20.0:
                    z_est = float(np.clip(0.50 * fy / torso_px, 1.2, 8.0))
            elif has_ank:
                ank_uv = 0.5 * (kp_clean[t, 19] + kp_clean[t, 20])
                leg_px = float(np.linalg.norm(ank_uv - hip_uv))
                if leg_px > 30.0:
                    z_est = float(np.clip(0.85 * fy / leg_px, 1.2, 8.0))
            x_c = (float(hip_uv[0]) - cx) * z_est / max(fx, 1.0)
            y_c = (float(hip_uv[1]) - cy) * z_est / max(fy, 1.0)
            pel_cam[t] = (x_c, y_c, z_est)
            has_pel[t] = True
        elif has_sh:
            sh_uv = 0.5 * (kp_clean[t, 7] + kp_clean[t, 8])
            sh_w_px = float(np.linalg.norm(kp_clean[t, 7] - kp_clean[t, 8]))
            if sh_w_px > 18.0:
                z_est = float(np.clip(0.36 * fx / sh_w_px, 0.8, 8.0))
            x_c = (float(sh_uv[0]) - cx) * z_est / max(fx, 1.0)
            y_c = (float(sh_uv[1]) - cy) * z_est / max(fy, 1.0) + 0.50
            pel_cam[t] = (x_c, y_c, z_est)
            has_pel[t] = True
        z_frames[t] = z_est

    cam_h = float(_PELVIS_HEIGHT_M + float(np.median(pel_cam[has_pel, 1]))) if np.any(has_pel) else _PELVIS_HEIGHT_M
    t_cw_0 = np.array([0.0, cam_h, 0.0], dtype=np.float32)
    R_cw = np.broadcast_to(R_cw_0[None, :, :], (T, 3, 3)).copy()
    t_cw = np.broadcast_to(t_cw_0[None, :], (T, 3)).copy()

    root_pos = np.tile(np.array([0.0, 0.0, 2.8], dtype=np.float32), (T, 1))
    for t in range(T):
        if has_pel[t]:
            x_c, y_c, z_est = pel_cam[t]
            # Pelvis world Y = cam_h - y_c; root sits _PELVIS_HEIGHT_M (~0.92 m) below pelvis -> floor Y ~ 0
            root_pos[t] = np.array([-x_c, cam_h - _PELVIS_HEIGHT_M - y_c, z_est], dtype=np.float32)

    # Approximate per-frame 6-DOF head pose in OpenCV camera coordinates for `fit-head` / `scale_fit`
    head_pos_cam = np.zeros((T, 3), dtype=np.float32)
    head_rot_cam = np.zeros((T, 3), dtype=np.float32)
    r_head_base = np.diag([1.0, -1.0, -1.0])  # local (+X left, +Y up, +Z nose) -> OpenCV (+x right, -y up, -z toward cam)
    for t in range(T):
        z_h = float(z_frames[t])
        has_eyes = sc_clean[t, 1] > 0.2 and sc_clean[t, 2] > 0.2
        has_ears = sc_clean[t, 3] > 0.25 and sc_clean[t, 4] > 0.25
        has_nose = sc_clean[t, 0] > 0.2
        if has_eyes and not has_pel[t]:
            iod_px = float(np.linalg.norm(kp_clean[t, 1] - kp_clean[t, 2]))
            if iod_px > 8.0:
                z_h = float(np.clip(0.063 * fx / iod_px, 0.35, 8.0))

        head_uv: np.ndarray | None = None
        if has_ears:
            head_uv = 0.5 * (kp_clean[t, 3] + kp_clean[t, 4])
        elif has_eyes:
            eye_mid = 0.5 * (kp_clean[t, 1] + kp_clean[t, 2])
            if has_nose:
                head_uv = 0.5 * (eye_mid + kp_clean[t, 0])
            else:
                iod_px = max(float(np.linalg.norm(kp_clean[t, 1] - kp_clean[t, 2])), 10.0)
                head_uv = eye_mid + np.array([0.0, 0.45 * iod_px], dtype=np.float32)
        elif has_nose:
            head_uv = kp_clean[t, 0]

        if head_uv is not None:
            hx_c = (float(head_uv[0]) - cx) * z_h / max(fx, 1.0)
            hy_c = (float(head_uv[1]) - cy) * z_h / max(fy, 1.0)
            head_pos_cam[t] = np.array([hx_c, hy_c, z_h], dtype=np.float32)
        else:
            p_head_w = root_pos[t].astype(np.float64) + np.array([0.0, _HEAD_HEIGHT_M, 0.0])
            head_pos_cam[t] = (R_cw_0 @ p_head_w + t_cw_0).astype(np.float32)

        dyaw = 0.0
        droll = 0.0
        if has_nose and has_ears:
            mid_u = 0.5 * float(kp_clean[t, 3, 0] + kp_clean[t, 4, 0])
            span_u = max(0.5 * abs(float(kp_clean[t, 3, 0] - kp_clean[t, 4, 0])), 8.0)
            dyaw = float(math.asin(np.clip((float(kp_clean[t, 0, 0]) - mid_u) / (1.15 * span_u), -0.90, 0.90)))
        elif has_nose and has_eyes:
            mid_u = 0.5 * float(kp_clean[t, 1, 0] + kp_clean[t, 2, 0])
            span_u = max(abs(float(kp_clean[t, 1, 0] - kp_clean[t, 2, 0])), 8.0)
            dyaw = float(math.asin(np.clip((float(kp_clean[t, 0, 0]) - mid_u) / (0.95 * span_u), -0.75, 0.75)))
        if has_eyes:
            du = float(kp_clean[t, 1, 0] - kp_clean[t, 2, 0])
            dv = float(kp_clean[t, 1, 1] - kp_clean[t, 2, 1])
            if du > 6.0:
                droll = float(np.clip(math.atan2(-dv, du), -0.5, 0.5))
        r_hc = r_head_base @ Rotation.from_euler("yz", [dyaw, droll]).as_matrix()
        head_rot_cam[t] = Rotation.from_matrix(r_hc).as_rotvec().astype(np.float32)

    seg_name = f"{int(frames_arr[0])}-{int(frames_arr[-1])}"
    meta_dir = pathlib.Path(out_meta_root) / vp.stem
    seg_dir = meta_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    arrays_path = seg_dir / f"{seg_name}.arrays.npz"
    np.savez_compressed(
        str(arrays_path),
        frame=frames_arr,
        fps=np.float32(fps / step),
        q=q_init,
        root_pos=root_pos,
        root_rot=root_rot,
        head_pos_cam=head_pos_cam,
        head_rot_cam=head_rot_cam,
        R_cw=R_cw,
        t_cw=t_cw,
        ground_R=ground_R,
        ground_d=ground_d,
        kp2d_det=kp_clean.astype(np.float32),
        kp2d_det_raw=kp_raw.astype(np.float32),
        kp2d_det_score=sc_clean.astype(np.float32),
        cam_fx=cam_fx,
        cam_fy=cam_fy,
        cam_cx=cam_cx,
        cam_cy=cam_cy,
    )

    video_meta = {
        "schema": "ithaca.meta.video/1",
        "video": vp.stem,
        "source": {
            "path": str(vp.resolve()),
            "width": w,
            "height": h,
            "fps": fps,
            "frames": total_frames,
        },
    }
    (meta_dir / "video.json").write_text(json.dumps(video_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    focal_meta = {
        "schema": "ithaca.meta.focal/1",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": w,
        "height": h,
        "source": "fov_deg" if fov_deg is not None else "default_0.9max",
    }
    (meta_dir / "focal.json").write_text(json.dumps(focal_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    seg_meta = {
        "schema": "ithaca.meta.segment/1",
        "video": vp.stem,
        "segment": seg_name,
        "frames": [int(frames_arr[0]), int(frames_arr[-1])],
        "n_frames": T,
        "fps": fps / step,
        "solver": None,
        "detector": "rtmlib_wholebody" if (det_fn is not None and detector is None) else ("custom" if detector is not None else "none"),
    }
    (seg_dir / f"{seg_name}.json").write_text(json.dumps(seg_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "video": vp.stem,
        "segment": seg_name,
        "n_frames": T,
        "width": w,
        "height": h,
        "fps": fps,
        "fx": round(fx, 2),
        "meta_dir": str(meta_dir.resolve()),
        "arrays_path": str(arrays_path.resolve()),
        "mean_kp_score": round(float(sc_clean.mean()), 3),
    }


__all__ = [
    "N_DOF_DEFAULT",
    "RAGDOLL_25_NAMES",
    "clean_kp2d_teleports",
    "estimate_camera_intrinsics",
    "extract_video_segment",
    "map_wholebody133_to_ragdoll25",
]
