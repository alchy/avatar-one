"""Multi-view turnaround head fit and direct 4K texture baking over avatar3 MotionClip/1 exports.

Loads calibrated per-frame cameras and 6-DOF head poses (`HeadPoseTrack`) plus 2D head
keypoints (`kp2d_det`) from `.arrays.npz` segments, builds a template-agnostic C2 basis,
extracts clean head silhouette masks from the video, runs `fit_head_multiview`, and
optionally bakes a direct 4K UV texture via `bake_head_texture_direct`.
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.fit.head.face_landmarks import (
    detect_face_landmarks_68,
    map_face68_to_template_vertices,
    yaw_gate_face68_weights,
)
from avatar_one.sdk.fit.head.multiview_lm import (
    HeadFitResult,
    HeadViewObservation,
    _project_head_points,
    fit_head_multiview,
)
from avatar_one.sdk.core.head_bank import HeadPoseTrack
from avatar_one.sdk.head.basis import AnchorSpec, HeadDeformBasis
from avatar_one.sdk.head.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    bake_head_texture_direct,
)
from avatar_one.sdk.head.expression import estimate_eye_centers as _estimate_eye_centers

# Canonical keypoint indices in human-rig.json / human-ragdoll.json (25 keypoints)
RAGDOLL_HEAD_KP_INDICES: dict[str, int] = {
    "nose": 0,
    "eye_l": 1,
    "eye_r": 2,
    "ear_l": 3,
    "ear_r": 4,
    "head_top": 5,
}


@dataclass
class TurnaroundClipData:
    """Merged multi-segment HeadPoseTrack + 2D head detections for one video."""

    track: HeadPoseTrack
    kp2d_det: np.ndarray        # (T, 25, 2) float64
    kp2d_score: np.ndarray      # (T, 25) float64
    yaw_deg: np.ndarray         # (T,) float64 approximate head yaw in degrees


def _derive_head_poses_from_kinematics(z, files: set[str], n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Derive `(head_pos_cam, head_rot_cam, head_pos_world, head_rot_world)` via `Kin` FK when missing in `.arrays.npz`."""
    import torch
    from avatar_one.sdk.body.kin import Kin

    q_key = "q_fit" if "q_fit" in files else ("q_track" if "q_track" in files else ("q" if "q" in files else None))
    if q_key is None:
        return None
    rp_key = (
        "root_pos_fit" if (q_key == "q_fit" and "root_pos_fit" in files)
        else ("root_pos_track" if "root_pos_track" in files else ("root_pos" if "root_pos" in files else None))
    )
    rr_key = (
        "root_rot_fit" if (q_key == "q_fit" and "root_rot_fit" in files)
        else ("root_rot_track" if "root_rot_track" in files else ("root_rot" if "root_rot" in files else None))
    )
    q_arr = np.asarray(z[q_key], dtype=np.float32)[:n_frames]
    t_len = len(q_arr)
    if t_len == 0:
        return None
    rp_arr = np.asarray(z[rp_key], dtype=np.float32)[:t_len] if rp_key else np.zeros((t_len, 3), dtype=np.float32)
    rr_arr = np.asarray(z[rr_key], dtype=np.float32)[:t_len] if rr_key else np.zeros((t_len, 3), dtype=np.float32)

    kin = Kin(device="cpu")
    if "head" not in kin.seg_names:
        return None
    h_seg = kin.seg_names.index("head")
    h_val = float(np.asarray(z["height"]).reshape(-1)[0]) if "height" in files else float(kin.t.default_height)

    with torch.no_grad():
        rt_mat = torch.as_tensor(Rotation.from_rotvec(rr_arr.astype(np.float64)).as_matrix(), dtype=torch.float32)
        pt = torch.as_tensor(rp_arr, dtype=torch.float32)
        qt = torch.as_tensor(q_arr, dtype=torch.float32)
        ht = torch.full((t_len,), h_val, dtype=torch.float32)
        rw, pw, _ = kin.fk(rt_mat, pt, qt, ht)

    r_hw = rw[:, h_seg].cpu().numpy().astype(np.float64)
    hpw = pw[:, h_seg].cpu().numpy().astype(np.float64)
    hrw = Rotation.from_matrix(r_hw).as_rotvec()

    if {"R_cw", "t_cw"} <= files:
        r_cw = np.broadcast_to(np.asarray(z["R_cw"], dtype=np.float64), (t_len, 3, 3))
        t_cw = np.broadcast_to(np.asarray(z["t_cw"], dtype=np.float64), (t_len, 3))
        r_hc = np.einsum("tij,tjk->tik", r_cw, r_hw)
        hpc = np.einsum("tij,tj->ti", r_cw, hpw) + t_cw
    else:
        g_r = np.asarray(z["ground_R"], dtype=np.float64) if "ground_R" in files else np.eye(3, dtype=np.float64)
        g_sh = np.asarray(z["ground_shift"], dtype=np.float64) if "ground_shift" in files else np.zeros(3, dtype=np.float64)
        g_d = float(np.asarray(z["ground_d"]).reshape(-1)[0]) if "ground_d" in files else 0.0
        p_cw = (hpw + g_sh[None, :] - np.array([[0.0, g_d, 0.0]], dtype=np.float64)) @ g_r
        r_cw_world = np.einsum("ji,tjk->tik", g_r, r_hw)
        f_sdk = np.diag([-1.0, -1.0, 1.0])
        hpc = p_cw @ f_sdk
        r_hc = np.einsum("ij,tjk->tik", f_sdk, r_cw_world)

    hrc = Rotation.from_matrix(r_hc).as_rotvec()
    return hpc, hrc, hpw, hrw


def load_turnaround_clip(meta_dir: str | pathlib.Path) -> TurnaroundClipData:
    """Load and merge all segments with 6-DOF head poses from avatar3/meta/<video>/segments/."""
    seg_dir = pathlib.Path(meta_dir) / "segments"
    if not seg_dir.is_dir():
        raise FileNotFoundError(f"Missing segments directory: {seg_dir}")

    by_frame: dict[int, tuple] = {}
    for npz_p in sorted(seg_dir.glob("*.arrays.npz")):
        with np.load(str(npz_p), allow_pickle=False) as z:
            files = set(z.files)
            kp_key = "kp2d_det" if "kp2d_det" in files else ("kp2d" if "kp2d" in files else None)
            if kp_key is None or "cam_fx" not in files:
                continue
            kp2 = np.asarray(z[kp_key], dtype=np.float64)[..., :2]
            t_len = len(kp2)
            frames = (
                np.asarray(z["frame"], dtype=np.int32).reshape(-1)
                if "frame" in files else np.arange(t_len, dtype=np.int32)
            )
            kps = (
                np.asarray(z["kp2d_det_score"], dtype=np.float64)
                if "kp2d_det_score" in files else np.isfinite(kp2).all(axis=-1).astype(np.float64)
            )
            cfx = np.broadcast_to(np.asarray(z["cam_fx"], dtype=np.float64).reshape(-1), (len(frames),))
            cfy = (
                np.broadcast_to(np.asarray(z["cam_fy"], dtype=np.float64).reshape(-1), (len(frames),))
                if "cam_fy" in files else cfx
            )
            ccx = (
                np.broadcast_to(np.asarray(z["cam_cx"], dtype=np.float64).reshape(-1), (len(frames),))
                if "cam_cx" in files else np.full(len(frames), 960.0, dtype=np.float64)
            )
            ccy = (
                np.broadcast_to(np.asarray(z["cam_cy"], dtype=np.float64).reshape(-1), (len(frames),))
                if "cam_cy" in files else np.full(len(frames), 540.0, dtype=np.float64)
            )

            if "head_pos_cam" in files and "head_rot_cam" in files:
                hpc = np.asarray(z["head_pos_cam"], dtype=np.float64)
                hrc = np.asarray(z["head_rot_cam"], dtype=np.float64)
                hpw = np.asarray(z["head_pos_world"], dtype=np.float64) if "head_pos_world" in files else np.zeros_like(hpc)
                hrw = np.asarray(z["head_rot_world"], dtype=np.float64) if "head_rot_world" in files else np.zeros_like(hrc)
            else:
                derived = _derive_head_poses_from_kinematics(z, files, len(frames))
                if derived is None:
                    continue
                hpc, hrc, hpw, hrw = derived

            for i, fn in enumerate(frames[: len(hpc)]):
                if np.isfinite(hpc[i]).all() and np.isfinite(hrc[i]).all() and cfx[i] > 10.0:
                    by_frame[int(fn)] = (hpc[i], hrc[i], hpw[i], hrw[i], cfx[i], cfy[i], ccx[i], ccy[i], kp2[i], kps[i])

    if not by_frame:
        raise ValueError(f"No segments with head_pos_cam found in {seg_dir}")

    f_sorted = sorted(by_frame.keys())
    hpc_a = np.stack([by_frame[f][0] for f in f_sorted], axis=0)
    hrc_a = np.stack([by_frame[f][1] for f in f_sorted], axis=0)
    hpw_a = np.stack([by_frame[f][2] for f in f_sorted], axis=0)
    hrw_a = np.stack([by_frame[f][3] for f in f_sorted], axis=0)
    cfx_a = np.array([by_frame[f][4] for f in f_sorted], dtype=np.float64)
    cfy_a = np.array([by_frame[f][5] for f in f_sorted], dtype=np.float64)
    ccx_a = np.array([by_frame[f][6] for f in f_sorted], dtype=np.float64)
    ccy_a = np.array([by_frame[f][7] for f in f_sorted], dtype=np.float64)
    kp2_a = np.stack([by_frame[f][8] for f in f_sorted], axis=0)
    kps_a = np.stack([by_frame[f][9] for f in f_sorted], axis=0)

    # Approximate yaw angle: 0 deg = facing camera (-Z in OpenCV camera frame)
    fwd = Rotation.from_rotvec(hrc_a).apply(np.array([0.0, 0.0, 1.0]))
    yaw_deg = np.rad2deg(np.arctan2(fwd[:, 0], -fwd[:, 2]))

    track = HeadPoseTrack(
        frames=np.array(f_sorted, dtype=np.int32),
        head_pos_cam=hpc_a,
        head_rot_cam=hrc_a,
        head_pos_world=hpw_a,
        head_rot_world=hrw_a,
        cam_fx=cfx_a,
        cam_fy=cfy_a,
        cam_cx=ccx_a,
        cam_cy=ccy_a,
    )
    return TurnaroundClipData(track=track, kp2d_det=kp2_a, kp2d_score=kps_a, yaw_deg=yaw_deg)


def build_default_head_basis(
    positions: np.ndarray,
    triangles: np.ndarray,
    landmarks: dict[str, int] | None = None,
) -> HeadDeformBasis:
    """Derive a template-agnostic 3D C2 head anchor basis purely from mesh geometry and landmarks."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    lms = landmarks or {}

    def _nearest_v(target_xyz: list[float] | np.ndarray) -> np.ndarray:
        t = np.asarray(target_xyz, dtype=np.float64)
        idx = int(np.argmin(np.sum((pos - t[None, :]) ** 2, axis=1)))
        return pos[idx].copy()

    def _lm_pos(name: str, fallback_xyz: np.ndarray) -> np.ndarray:
        if name in lms and 0 <= int(lms[name]) < len(pos):
            return pos[int(lms[name])].copy()
        return _nearest_v(fallback_xyz)

    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    p_nose = (
        pos[int(lms["pronasale"])].copy()
        if "pronasale" in lms and 0 <= int(lms["pronasale"]) < len(pos)
        else pos[int(np.argmax(z - 1.2 * np.abs(x)))].copy()
    )
    p_top = (
        pos[int(lms["vertex"])].copy()
        if "vertex" in lms and 0 <= int(lms["vertex"]) < len(pos)
        else pos[int(np.argmax(y))].copy()
    )
    p_occ = pos[int(np.argmin(z))].copy()

    # Derive cranial scale from crown-to-nose height so bust shoulders never bias face anchors
    head_h = max(float(p_top[1] - p_nose[1]), 0.06)
    face_band = pos[np.abs(y - p_nose[1]) < 0.5 * head_h]
    if len(face_band) < 12:
        face_band = pos
    face_half_w = max(0.5 * float(face_band[:, 0].max() - face_band[:, 0].min()), 0.04)
    face_z_front = float(p_nose[2])
    face_z_mid = 0.5 * float(face_band[:, 2].min() + face_band[:, 2].max())

    p_chin = _lm_pos("menton", np.array([p_nose[0], p_nose[1] - 0.55 * head_h, face_z_front - 0.15 * head_h]))
    p_zyg_l = _lm_pos(
        "zygion_l",
        np.array([p_nose[0] + 0.85 * face_half_w, p_nose[1] + 0.08 * head_h, face_z_mid + 0.35 * (face_z_front - face_z_mid)]),
    )
    p_zyg_r = _lm_pos(
        "zygion_r",
        np.array([p_nose[0] - 0.85 * face_half_w, p_nose[1] + 0.08 * head_h, face_z_mid + 0.35 * (face_z_front - face_z_mid)]),
    )
    p_gon_l = _lm_pos(
        "gonion_l",
        np.array([p_nose[0] + 0.72 * face_half_w, p_nose[1] - 0.36 * head_h, face_z_mid + 0.15 * (face_z_front - face_z_mid)]),
    )
    p_gon_r = _lm_pos(
        "gonion_r",
        np.array([p_nose[0] - 0.72 * face_half_w, p_nose[1] - 0.36 * head_h, face_z_mid + 0.15 * (face_z_front - face_z_mid)]),
    )
    p_brow_l = _lm_pos(
        "brow_l",
        np.array([p_nose[0] + 0.42 * face_half_w, p_nose[1] + 0.34 * head_h, face_z_front - 0.12 * head_h]),
    )
    p_brow_r = _lm_pos(
        "brow_r",
        np.array([p_nose[0] - 0.42 * face_half_w, p_nose[1] + 0.34 * head_h, face_z_front - 0.12 * head_h]),
    )

    anchors = [
        AnchorSpec("zygion_l", p_zyg_l, radius_m=0.048, dof="xz", bounds_m=(0.014, 0.010, 0.012), mirror_pair="zygion_r"),
        AnchorSpec("zygion_r", p_zyg_r, radius_m=0.048, dof="xz", bounds_m=(0.014, 0.010, 0.012), mirror_pair="zygion_l"),
        AnchorSpec("gonion_l", p_gon_l, radius_m=0.048, dof="xyz", bounds_m=(0.014, 0.010, 0.012), mirror_pair="gonion_r"),
        AnchorSpec("gonion_r", p_gon_r, radius_m=0.048, dof="xyz", bounds_m=(0.014, 0.010, 0.012), mirror_pair="gonion_l"),
        AnchorSpec("brow_l", p_brow_l, radius_m=0.038, dof="yz", bounds_m=(0.006, 0.007, 0.006), mirror_pair="brow_r"),
        AnchorSpec("brow_r", p_brow_r, radius_m=0.038, dof="yz", bounds_m=(0.006, 0.007, 0.006), mirror_pair="brow_l"),
        AnchorSpec("chin_c", p_chin, radius_m=0.044, dof="yz", bounds_m=(0.0, 0.012, 0.012)),
        AnchorSpec("nose_c", p_nose, radius_m=0.034, dof="yz", bounds_m=(0.0, 0.008, 0.010)),
        AnchorSpec("crown_c", p_top, radius_m=0.060, dof="yz", bounds_m=(0.0, 0.014, 0.012)),
        AnchorSpec("occiput_c", p_occ, radius_m=0.060, dof="yz", bounds_m=(0.0, 0.010, 0.014)),
    ]
    triplets = [("zygion_l", "gonion_l", "chin_c", 2.0)]
    return HeadDeformBasis(rest_positions=pos, triangles=tris, anchors=anchors, smooth_triplets=triplets)


def select_multiview_indices(clip: TurnaroundClipData, max_views: int = 12, yaw_limit_deg: float = 105.0) -> list[int]:
    """Select evenly distributed yaw views across front/oblique/profile with good head keypoint confidence."""
    kp_head_sc = clip.kp2d_score[:, :6].mean(axis=1)
    valid = (np.abs(clip.yaw_deg) <= float(yaw_limit_deg)) & (kp_head_sc >= 0.35)
    idx_all = np.flatnonzero(valid)
    if len(idx_all) == 0:
        idx_all = np.flatnonzero(kp_head_sc >= 0.20)
    if len(idx_all) == 0:
        idx_all = np.arange(len(clip.track.frames))
    if len(idx_all) <= max_views:
        return [int(i) for i in idx_all]

    # Bin across yaw range and pick highest-confidence frame per bin
    yaws = clip.yaw_deg[idx_all]
    edges = np.linspace(float(yaws.min()), float(yaws.max()) + 1e-4, int(max_views) + 1)
    chosen: list[int] = []
    for b in range(int(max_views)):
        in_b = idx_all[(yaws >= edges[b]) & (yaws < edges[b + 1])]
        if len(in_b) > 0:
            best = int(in_b[int(np.argmax(kp_head_sc[in_b]))])
            chosen.append(best)
    if len(chosen) < min(4, len(idx_all)):
        step = np.linspace(0, len(idx_all) - 1, min(max_views, len(idx_all)), dtype=np.int32)
        chosen = sorted(set(int(idx_all[s]) for s in step))
    return sorted(set(chosen))


def extract_head_silhouette_mask(bgr: np.ndarray, head_uv: np.ndarray) -> np.ndarray | None:
    """Extract a clean foreground head silhouette mask in a padded ROI around projected head_uv."""
    h, w = bgr.shape[:2]
    finite = head_uv[np.isfinite(head_uv).all(axis=1)]
    if len(finite) < 3:
        return None
    u_min, u_max = float(finite[:, 0].min()), float(finite[:, 0].max())
    v_min, v_max = float(finite[:, 1].min()), float(finite[:, 1].max())
    bw = max(u_max - u_min, 24.0)
    bh = max(v_max - v_min, 24.0)
    x0 = max(0, int(np.floor(u_min - 0.55 * bw)))
    x1 = min(w, int(np.ceil(u_max + 0.55 * bw)))
    y0 = max(0, int(np.floor(v_min - 0.45 * bh)))
    y1 = min(h, int(np.ceil(v_max + 0.30 * bh)))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return None

    crop = bgr[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    # Estimate clean background Lab color from top + left + right borders of the head ROI
    border = np.vstack([lab[0, :, :], lab[: max(4, lab.shape[0] // 2), 0, :], lab[: max(4, lab.shape[0] // 2), -1, :]])
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
    thr = max(14.0, float(np.percentile(np.linalg.norm(border - bg_med[None, :], axis=1), 92.0)) * 1.45)
    fg = (dist > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)

    # Keep the connected component closest to projected head center
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_l <= 1:
        return None
    cx_loc = 0.5 * (u_min + u_max) - x0
    cy_loc = 0.5 * (v_min + v_max) - y0
    best_lbl, best_d = -1, 1e18
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] < 120:
            continue
        d = float(np.hypot(centroids[lbl, 0] - cx_loc, centroids[lbl, 1] - cy_loc))
        if d < best_d:
            best_d = d
            best_lbl = lbl
    if best_lbl < 0:
        return None

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y0:y1, x0:x1] = labels == best_lbl
    return full_mask


def run_turnaround_head_fit_and_bake(
    meta_dir: str | pathlib.Path,
    video_path: str | pathlib.Path,
    template_positions: np.ndarray,
    template_triangles: np.ndarray,
    template_landmarks: dict[str, int],
    template_uv: np.ndarray | None = None,
    max_views: int = 12,
    bake_resolution: int = 0,
    use_face_landmarks: bool = True,
) -> tuple[HeadFitResult, DirectBakeResult | None, dict]:
    """Run end-to-end multi-view head fit (and optional direct 4K UV bake) on a turnaround video."""
    clip = load_turnaround_clip(meta_dir)
    basis = build_default_head_basis(template_positions, template_triangles, template_landmarks)
    sel_indices = select_multiview_indices(clip, max_views=max_views)

    # Map ragdoll 2D head keypoints to canonical 3D points on template head mesh
    pos = np.asarray(template_positions, dtype=np.float64)
    eye_l_3d, eye_r_3d, _ = _estimate_eye_centers(pos)
    v_nose = int(template_landmarks.get("pronasale", int(np.argmax(pos[:, 2] - 1.2 * np.abs(pos[:, 0])))))
    v_top = int(template_landmarks.get("vertex", int(np.argmax(pos[:, 1]))))
    # Mid-ear at vertical midpoint between nose and eye center (matches RTMPose ear keypoint)
    ear_y_ref = 0.5 * (float(pos[v_nose, 1]) + float(eye_l_3d[1]))
    v_ear_l = int(np.argmax(pos[:, 0] - 0.8 * np.abs(pos[:, 1] - ear_y_ref)))
    v_ear_r = int(np.argmin(pos[:, 0] + 0.8 * np.abs(pos[:, 1] - ear_y_ref)))
    v_eye_l = int(np.argmin(np.sum((pos - eye_l_3d[None, :]) ** 2, axis=1)))
    v_eye_r = int(np.argmin(np.sum((pos - eye_r_3d[None, :]) ** 2, axis=1)))

    lm_spec: list[tuple[str, int, int, np.ndarray]] = [
        ("nose", RAGDOLL_HEAD_KP_INDICES["nose"], v_nose, pos[v_nose]),
        ("eye_l", RAGDOLL_HEAD_KP_INDICES["eye_l"], v_eye_l, eye_l_3d),
        ("eye_r", RAGDOLL_HEAD_KP_INDICES["eye_r"], v_eye_r, eye_r_3d),
        ("ear_l", RAGDOLL_HEAD_KP_INDICES["ear_l"], v_ear_l, pos[v_ear_l]),
        ("ear_r", RAGDOLL_HEAD_KP_INDICES["ear_r"], v_ear_r, pos[v_ear_r]),
        ("head_top", RAGDOLL_HEAD_KP_INDICES["head_top"], v_top, pos[v_top]),
    ]
    v_ids = np.array([v_id for _, _, v_id, _ in lm_spec], dtype=np.int32)
    pts_local_6 = np.stack([p3 for _, _, _, p3 in lm_spec], axis=0).astype(np.float64)

    face68_lm_ids: list[int] = []
    face68_vids = np.empty(0, dtype=np.int32)
    face68_pts_local = np.empty((0, 3), dtype=np.float64)
    if use_face_landmarks:
        face68_map = map_face68_to_template_vertices(pos, template_landmarks)
        face68_lm_ids = sorted(face68_map.keys())
        face68_vids = np.array([face68_map[k] for k in face68_lm_ids], dtype=np.int32)
        face68_pts_local = pos[face68_vids].astype(np.float64)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    observations: list[HeadViewObservation] = []
    tex_views: list[TextureViewFrame] = []
    n_face_views = 0
    z0 = np.zeros(3, dtype=np.float64)
    try:
        for k_i, t_idx in enumerate(sel_indices):
            f_num = int(clip.track.frames[t_idx])
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            kp_px = np.array([clip.kp2d_det[t_idx, kp_i] for _, kp_i, _, _ in lm_spec], dtype=np.float64)
            kp_w = np.array([clip.kp2d_score[t_idx, kp_i] for _, kp_i, _, _ in lm_spec], dtype=np.float64)
            # Extract head silhouette ROI centered on detected 2D head keypoints (not unrefined track)
            valid_kp = kp_px[kp_w > 0.2]
            if len(valid_kp) >= 3:
                sil_mask = extract_head_silhouette_mask(bgr, valid_kp)
            else:
                uv_init, _ = _project_head_points(pos, clip.track, t_idx, z0, z0)
                sil_mask = extract_head_silhouette_mask(bgr, uv_init)
            # Gate self-occluded far-side landmarks on oblique/profile views
            yaw_v = float(clip.yaw_deg[t_idx])
            for j, (name, _, _, _) in enumerate(lm_spec):
                if yaw_v > 32.0 and name in ("eye_l", "ear_l"):
                    kp_w[j] = 0.0
                elif yaw_v < -32.0 and name in ("eye_r", "ear_r"):
                    kp_w[j] = 0.0
                elif abs(yaw_v) > 65.0 and name in ("eye_l", "eye_r"):
                    kp_w[j] *= 0.35

            obs_vids = v_ids
            obs_px = kp_px
            obs_w = kp_w
            obs_pts_local = pts_local_6

            if use_face_landmarks and len(face68_lm_ids) > 0 and abs(yaw_v) <= 75.0:
                head_bbox: tuple[float, float, float, float] | None = None
                if len(valid_kp) >= 2:
                    head_bbox = (
                        float(valid_kp[:, 0].min()),
                        float(valid_kp[:, 1].min()),
                        float(valid_kp[:, 0].max()),
                        float(valid_kp[:, 1].max()),
                    )
                det_face = detect_face_landmarks_68(bgr, head_bbox_xyxy=head_bbox)
                if det_face is not None:
                    lm68_px, lm68_sc = det_face
                    sub_px = lm68_px[face68_lm_ids]
                    sub_sc = lm68_sc[face68_lm_ids]
                    sub_w = yaw_gate_face68_weights(face68_lm_ids, sub_sc, yaw_v)
                    keep = sub_w > 0.05
                    if np.any(keep):
                        n_face_views += 1
                        obs_vids = np.concatenate([obs_vids, face68_vids[keep]])
                        obs_px = np.concatenate([obs_px, sub_px[keep]], axis=0)
                        obs_w = np.concatenate([obs_w, sub_w[keep]])
                        obs_pts_local = np.concatenate([obs_pts_local, face68_pts_local[keep]], axis=0)

            # Hold out every 4th view (when >= 6 views) for deterministic holdout verification
            role = "holdout" if (len(sel_indices) >= 6 and (k_i % 4 == 2)) else "fit"
            observations.append(
                HeadViewObservation(
                    track_index=t_idx,
                    landmark_vidx=obs_vids,
                    landmark_px=obs_px,
                    landmark_weight=obs_w,
                    silhouette_mask=sil_mask,
                    role=role,
                    landmark_pts_local=obs_pts_local,
                )
            )
            if bake_resolution > 0 and template_uv is not None and abs(yaw_v) <= 95.0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                bake_mask: np.ndarray | None = None
                if sil_mask is not None:
                    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    bake_mask = cv2.dilate(sil_mask.astype(np.uint8), k_dil, iterations=1) > 0
                tex_views.append(TextureViewFrame(track_index=t_idx, rgb=rgb, valid_mask=bake_mask))
    finally:
        cap.release()

    fit_res = fit_head_multiview(
        basis, clip.track, observations, solve_rigid_offset=True, reg_scale=10.0, max_nfev=60, refine_per_view=True
    )
    bake_track = fit_res.refined_track if fit_res.refined_track is not None else clip.track
    if fit_res.view_errors_px and tex_views:
        for tv in tex_views:
            err_px = fit_res.view_errors_px.get(int(tv.track_index), 15.0)
            tv.weight = float(np.exp(-((err_px / 12.0) ** 2)))
    bake_res = None
    if bake_resolution > 0 and template_uv is not None and tex_views:
        bake_res = bake_head_texture_direct(
            fit_res.positions,
            template_triangles,
            template_uv,
            bake_track,
            tex_views,
            resolution=int(bake_resolution),
            offset_pos=fit_res.head_to_neck_pos,
            offset_rot=fit_res.head_to_neck_rot,
        )

    summary = {
        "views_selected": len(observations),
        "views_fit": sum(1 for o in observations if o.role == "fit"),
        "views_holdout": sum(1 for o in observations if o.role == "holdout"),
        "yaw_range_deg": [round(float(clip.yaw_deg[sel_indices].min()), 1), round(float(clip.yaw_deg[sel_indices].max()), 1)],
        "cam_fx_median": round(float(np.median(clip.track.cam_fx)), 2),
        "accepted": fit_res.accepted,
        "flipped_triangles": fit_res.flipped_triangles,
        "scale_xyz": [round(1.0 + float(v), 4) for v in fit_res.theta[:3]],
        "head_to_neck_pos_m": [round(float(v), 4) for v in fit_res.head_to_neck_pos],
        "fit_before": {k: round(float(v), 3) for k, v in fit_res.metrics["fit_before"].items()},
        "fit_after": {k: round(float(v), 3) for k, v in fit_res.metrics["fit_after"].items()},
        "holdout_before": {k: round(float(v), 3) for k, v in fit_res.metrics["holdout_before"].items()},
        "holdout_after": {k: round(float(v), 3) for k, v in fit_res.metrics["holdout_after"].items()},
        "bake_coverage_pct": round(100.0 * float(bake_res.coverage.mean()), 2) if bake_res is not None else None,
        "bake_frames_used": int(bake_res.frames_used) if bake_res is not None else 0,
        "face_landmarks_used": int(n_face_views),
    }
    return fit_res, bake_res, summary


def load_head_template_obj(obj_path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray, dict[str, int], np.ndarray | None]:
    """Load a template head OBJ mesh and derive canonical landmarks dynamically from geometry."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    tris: list[list[int]] = []
    tri_uvs: list[list[int]] = []
    has_uv = True

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            if raw.startswith("v "):
                parts = raw.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif raw.startswith("vt "):
                parts = raw.split()
                if len(parts) >= 3:
                    uvs.append([float(parts[1]), float(parts[2])])
            elif raw.startswith("f "):
                parts = raw.split()[1:]
                v_idx: list[int] = []
                t_idx: list[int] = []
                for tok in parts:
                    comps = tok.split("/")
                    vi = int(comps[0])
                    v_idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                    if len(comps) >= 2 and comps[1]:
                        ti = int(comps[1])
                        t_idx.append(ti - 1 if ti > 0 else len(uvs) + ti)
                    else:
                        has_uv = False
                for k in range(1, len(v_idx) - 1):
                    tris.append([v_idx[0], v_idx[k], v_idx[k + 1]])
                    if has_uv and len(t_idx) == len(v_idx):
                        tri_uvs.append([t_idx[0], t_idx[k], t_idx[k + 1]])

    pos = np.asarray(verts, dtype=np.float64)
    if pos.size == 0 or not tris:
        raise ValueError(f"Empty OBJ mesh: {obj_path}")

    # Normalize units to meters (human head height ~0.22-0.35 m):
    # > 80 -> millimeters (* 0.001), > 1.5 -> centimeters (* 0.01)
    span_y = float(pos[:, 1].max() - pos[:, 1].min())
    if span_y > 80.0:
        pos = pos * 0.001
    elif span_y > 1.5:
        pos = pos * 0.01
    # Center mesh around its bounding-box midpoint
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos = pos - center[None, :]

    tri_arr = np.asarray(tris, dtype=np.int32)
    uv_arr: np.ndarray | None = None
    if has_uv and uvs and len(tri_uvs) == len(tris):
        uv_table = np.asarray(uvs, dtype=np.float64)
        uv_arr = uv_table[np.asarray(tri_uvs, dtype=np.int32)]  # (M, 3, 2) per-corner UV
    return pos, tri_arr, _derive_head_landmarks(pos), uv_arr

def _derive_head_landmarks(pos: np.ndarray) -> dict[str, int]:
    """Dynamically derive canonical facial landmarks from 3D head mesh geometry (template-agnostic)."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    rx = max(float(x.max() - x.min()), 1e-4)
    ry = max(float(y.max() - y.min()), 1e-4)
    rz = max(float(z.max() - z.min()), 1e-4)

    v_nose = int(np.argmax(z - 1.2 * np.abs(x)))
    v_top = int(np.argmax(y))
    v_ear_l = int(np.argmax(x - 0.5 * np.abs(y)))
    v_ear_r = int(np.argmin(x + 0.5 * np.abs(y)))
    eye_y_target = float(y[v_nose]) + 0.14 * ry
    eye_z_target = float(z[v_nose]) - 0.08 * rz
    eye_x_off = 0.12 * rx
    v_eye_l = int(np.argmin((x - eye_x_off) ** 2 + (y - eye_y_target) ** 2 + (z - eye_z_target) ** 2))
    v_eye_r = int(np.argmin((x + eye_x_off) ** 2 + (y - eye_y_target) ** 2 + (z - eye_z_target) ** 2))
    return {
        "pronasale": v_nose,
        "vertex": v_top,
        "ear_l": v_ear_l,
        "ear_r": v_ear_r,
        "endocanthion_l": v_eye_l,
        "endocanthion_r": v_eye_r,
    }


def resolve_default_head_template(repo_root: pathlib.Path) -> pathlib.Path | None:
    """Locate an existing head_template.npz or auto-build and cache it from OBJ or bundled `assets/default_head`."""
    import json
    from avatar_one.sdk.core.paths import derived_dir, env_file, head_template_obj_candidates, models_dir
    from avatar_one.sdk.head.loader import default_head_bank_dir, load_head_pack

    ep = env_file("AVATAR_ONE_HEAD_TEMPLATE")
    if ep is not None and ep.suffix.lower() == ".npz":
        return ep

    cache_npz = derived_dir(repo_root) / "editor" / "head_template.npz"
    if cache_npz.is_file():
        return cache_npz

    model_npz = models_dir(repo_root) / "head_template.npz"
    if model_npz.is_file():
        return model_npz

    def _write_cache(pos: np.ndarray, tris: np.ndarray, lm: dict[str, int], uv: np.ndarray | None) -> pathlib.Path:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        save_kw: dict = {
            "positions": pos.astype(np.float32),
            "triangles": tris.astype(np.int32),
            "landmarks": np.array(json.dumps(lm)),
        }
        if uv is not None:
            save_kw["uv"] = uv.astype(np.float32)
        np.savez_compressed(str(cache_npz), **save_kw)
        return cache_npz

    for obj_p in head_template_obj_candidates(repo_root):
        if obj_p.is_file():
            pos, tris, lm, uv = load_head_template_obj(obj_p)
            return _write_cache(pos, tris, lm, uv)

    bank_cands = [default_head_bank_dir(repo_root)]
    bundled_def = default_head_bank_dir()
    if bundled_def not in bank_cands:
        bank_cands.append(bundled_def)
    for bdir in bank_cands:
        if bdir.is_dir():
            try:
                pack = load_head_pack(bdir)
            except FileNotFoundError:
                continue
            pos = np.asarray(pack.positions, dtype=np.float64)
            lm = dict(pack.landmarks) if pack.landmarks else _derive_head_landmarks(pos)
            return _write_cache(pos, np.asarray(pack.triangles, dtype=np.int32), lm, pack.uv_per_corner)
    return None


def render_head_preview_sheet(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray | None,
    texture_rgb: np.ndarray | None,
    out_path: str | pathlib.Path,
    size: int = 512,
    gaze_yaw_rad: float = 0.0,
    gaze_pitch_rad: float = 0.0,
    title_prefix: str = "3D Head",
) -> pathlib.Path:
    """Delegate to the pixel-level barycentric 3D head renderer with smooth shading and 3D eyes."""
    from avatar_one.sdk.fit.head.head_render import render_head_preview_sheet as _render

    return _render(
        positions, triangles, uv, texture_rgb, out_path,
        size=size, gaze_yaw_rad=gaze_yaw_rad, gaze_pitch_rad=gaze_pitch_rad,
        title_prefix=title_prefix,
    )
