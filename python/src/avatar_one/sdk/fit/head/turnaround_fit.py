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

from avatar_one.sdk.core.head_bank import HeadPoseTrack
from avatar_one.sdk.fit.head.basis import AnchorSpec, HeadDeformBasis
from avatar_one.sdk.fit.head.multiview_lm import (
    HeadFitResult,
    HeadViewObservation,
    _project_head_points,
    fit_head_multiview,
)
from avatar_one.sdk.fit.texture.direct_bake import (
    DirectBakeResult,
    TextureViewFrame,
    bake_head_texture_direct,
)

# Canonical keypoint indices in human-ragdoll.json (25 keypoints)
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


def load_turnaround_clip(meta_dir: str | pathlib.Path) -> TurnaroundClipData:
    """Load and merge all segments with 6-DOF head poses from avatar3/meta/<video>/segments/."""
    seg_dir = pathlib.Path(meta_dir) / "segments"
    if not seg_dir.is_dir():
        raise FileNotFoundError(f"Missing segments directory: {seg_dir}")

    by_frame: dict[int, tuple] = {}
    for npz_p in sorted(seg_dir.glob("*.arrays.npz")):
        with np.load(str(npz_p), allow_pickle=False) as z:
            req = ("frame", "head_pos_cam", "head_rot_cam", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "kp2d_det", "kp2d_det_score")
            if not all(k in z for k in req):
                continue
            frames = np.asarray(z["frame"], dtype=np.int32).reshape(-1)
            hpc = np.asarray(z["head_pos_cam"], dtype=np.float64)
            hrc = np.asarray(z["head_rot_cam"], dtype=np.float64)
            hpw = np.asarray(z["head_pos_world"], dtype=np.float64) if "head_pos_world" in z else np.zeros_like(hpc)
            hrw = np.asarray(z["head_rot_world"], dtype=np.float64) if "head_rot_world" in z else np.zeros_like(hrc)
            cfx = np.asarray(z["cam_fx"], dtype=np.float64).reshape(-1)
            cfy = np.asarray(z["cam_fy"], dtype=np.float64).reshape(-1)
            ccx = np.asarray(z["cam_cx"], dtype=np.float64).reshape(-1)
            ccy = np.asarray(z["cam_cy"], dtype=np.float64).reshape(-1)
            kp2 = np.asarray(z["kp2d_det"], dtype=np.float64)
            kps = np.asarray(z["kp2d_det_score"], dtype=np.float64)
            for i, fn in enumerate(frames):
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

    def _lm_pos(name: str, fallback: list[float]) -> np.ndarray:
        if name in lms and 0 <= int(lms[name]) < len(pos):
            return pos[int(lms[name])].copy()
        return np.array(fallback, dtype=np.float64)

    p_nose = _lm_pos("pronasale", [0.0, 0.002, 0.125])
    p_chin = _lm_pos("menton", [0.0, -0.075, 0.085])
    p_top = _lm_pos("vertex", [0.0, 0.140, 0.000])
    p_zyg_l = _lm_pos("zygion_l", [0.068, 0.015, 0.045])
    p_zyg_r = _lm_pos("zygion_r", [-0.068, 0.015, 0.045])
    p_gon_l = _lm_pos("gonion_l", [0.055, -0.048, 0.025])
    p_gon_r = _lm_pos("gonion_r", [-0.055, -0.048, 0.025])
    p_brow_l = _lm_pos("brow_l", [0.035, 0.052, 0.095])
    p_brow_r = _lm_pos("brow_r", [-0.035, 0.052, 0.095])
    p_occ = pos[int(np.argmin(pos[:, 2]))].copy()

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
    if len(finite) < 8:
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
) -> tuple[HeadFitResult, DirectBakeResult | None, dict]:
    """Run end-to-end multi-view head fit (and optional direct 4K UV bake) on a turnaround video."""
    clip = load_turnaround_clip(meta_dir)
    basis = build_default_head_basis(template_positions, template_triangles, template_landmarks)
    sel_indices = select_multiview_indices(clip, max_views=max_views)

    # Map ragdoll 2D head keypoints to template head mesh vertices
    pos = np.asarray(template_positions, dtype=np.float64)
    lm_map: list[tuple[int, int]] = []
    v_nose = template_landmarks.get("pronasale")
    v_ear_l = template_landmarks.get("ear_l") or template_landmarks.get("preauricular_l")
    v_ear_r = template_landmarks.get("ear_r") or template_landmarks.get("preauricular_r")
    v_top = template_landmarks.get("vertex", int(np.argmax(pos[:, 1])))
    v_eye_l = template_landmarks.get("endocanthion_l")
    v_eye_r = template_landmarks.get("endocanthion_r")
    if v_nose is not None:
        lm_map.append((RAGDOLL_HEAD_KP_INDICES["nose"], int(v_nose)))
    if v_eye_l is not None:
        lm_map.append((RAGDOLL_HEAD_KP_INDICES["eye_l"], int(v_eye_l)))
    if v_eye_r is not None:
        lm_map.append((RAGDOLL_HEAD_KP_INDICES["eye_r"], int(v_eye_r)))
    if v_ear_l is not None:
        lm_map.append((RAGDOLL_HEAD_KP_INDICES["ear_l"], int(v_ear_l)))
    if v_ear_r is not None:
        lm_map.append((RAGDOLL_HEAD_KP_INDICES["ear_r"], int(v_ear_r)))
    lm_map.append((RAGDOLL_HEAD_KP_INDICES["head_top"], int(v_top)))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    observations: list[HeadViewObservation] = []
    tex_views: list[TextureViewFrame] = []
    z0 = np.zeros(3, dtype=np.float64)
    try:
        for k_i, t_idx in enumerate(sel_indices):
            f_num = int(clip.track.frames[t_idx])
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            uv_init, _ = _project_head_points(pos, clip.track, t_idx, z0, z0)
            sil_mask = extract_head_silhouette_mask(bgr, uv_init)

            v_ids = np.array([v_id for _, v_id in lm_map], dtype=np.int32)
            kp_px = np.array([clip.kp2d_det[t_idx, kp_i] for kp_i, _ in lm_map], dtype=np.float64)
            kp_w = np.array([clip.kp2d_score[t_idx, kp_i] for kp_i, _ in lm_map], dtype=np.float64)
            # Hold out every 4th view (when >= 6 views) for deterministic holdout verification
            role = "holdout" if (len(sel_indices) >= 6 and (k_i % 4 == 2)) else "fit"
            observations.append(
                HeadViewObservation(
                    track_index=t_idx,
                    landmark_vidx=v_ids,
                    landmark_px=kp_px,
                    landmark_weight=kp_w,
                    silhouette_mask=sil_mask,
                    role=role,
                )
            )
            if bake_resolution > 0 and template_uv is not None and abs(float(clip.yaw_deg[t_idx])) <= 95.0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tex_views.append(TextureViewFrame(track_index=t_idx, rgb=rgb, valid_mask=sil_mask))
    finally:
        cap.release()

    fit_res = fit_head_multiview(basis, clip.track, observations, solve_rigid_offset=True, max_nfev=60)
    bake_res = None
    if bake_resolution > 0 and template_uv is not None and tex_views:
        bake_res = bake_head_texture_direct(
            fit_res.positions,
            template_triangles,
            template_uv,
            clip.track,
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

    # Dynamically derive canonical facial landmarks from geometry (template-agnostic)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    rx = max(float(x.max() - x.min()), 1e-4)
    ry = max(float(y.max() - y.min()), 1e-4)
    rz = max(float(z.max() - z.min()), 1e-4)

    v_nose = int(np.argmax(z - 1.2 * np.abs(x)))
    v_top = int(np.argmax(y))
    v_ear_l = int(np.argmax(x - 0.5 * np.abs(y)))
    v_ear_r = int(np.argmin(x + 0.5 * np.abs(y)))
    # Approximate inner eye corners above nose tip and slightly lateral
    eye_y_target = float(y[v_nose]) + 0.14 * ry
    eye_z_target = float(z[v_nose]) - 0.08 * rz
    eye_x_off = 0.12 * rx
    v_eye_l = int(np.argmin((x - eye_x_off) ** 2 + (y - eye_y_target) ** 2 + (z - eye_z_target) ** 2))
    v_eye_r = int(np.argmin((x + eye_x_off) ** 2 + (y - eye_y_target) ** 2 + (z - eye_z_target) ** 2))

    landmarks = {
        "pronasale": v_nose,
        "vertex": v_top,
        "ear_l": v_ear_l,
        "ear_r": v_ear_r,
        "endocanthion_l": v_eye_l,
        "endocanthion_r": v_eye_r,
    }
    return pos, tri_arr, landmarks, uv_arr


def resolve_default_head_template(repo_root: pathlib.Path) -> pathlib.Path | None:
    """Locate an existing head_template.npz or auto-build and cache it from a real OBJ head mesh."""
    import json

    cache_npz = repo_root / "data" / "derived" / "editor" / "head_template.npz"
    if cache_npz.is_file():
        return cache_npz

    candidates_npz = [
        repo_root / "data" / "models" / "head_template.npz",
    ]
    for p in candidates_npz:
        if p.is_file():
            return p

    candidates_obj = [
        pathlib.Path("/Users/j/AvatarBanks/011-model-intro_hlava/head.obj"),
        pathlib.Path("/Users/j/AvatarBanks/112-video-test_hlava/head.obj"),
        pathlib.Path("/Users/j/AvatarBanks/199-china/head.obj"),
    ]
    for obj_p in candidates_obj:
        if obj_p.is_file():
            pos, tris, lm, uv = load_head_template_obj(obj_p)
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
    return None


def render_head_preview_sheet(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray | None,
    texture_rgb: np.ndarray | None,
    out_path: str | pathlib.Path,
    size: int = 512,
) -> pathlib.Path:
    """Render a 2-view (front 0 deg + 3/4 32 deg) shaded & textured 3D head preview PNG."""
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    p0 = pos - center[None, :]
    rad = max(float(np.linalg.norm(p0, axis=1).max()), 1e-4)
    p0 = p0 / rad  # normalized unit sphere [-1, 1]

    # Per-triangle average UV color from baked texture (fast, clean, smooth shaded)
    M = len(tris)
    tri_rgb = np.full((M, 3), 0.78, dtype=np.float32)
    if uv is not None and texture_rgb is not None:
        tex = np.asarray(texture_rgb, dtype=np.float32)
        if tex.max() > 1.5:
            tex = tex / 255.0
        th, tw = tex.shape[:2]
        uv_arr = np.asarray(uv, dtype=np.float64)
        if uv_arr.ndim == 3 and uv_arr.shape == (M, 3, 2):
            tri_uv = uv_arr.mean(axis=1)
        elif uv_arr.ndim == 2 and uv_arr.shape[0] == len(pos):
            tri_uv = uv_arr[tris].mean(axis=1)
        else:
            tri_uv = None
        if tri_uv is not None:
            u_px = np.clip(np.round(tri_uv[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
            v_px = np.clip(np.round((1.0 - tri_uv[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
            sampled = tex[v_px, u_px]
            valid = sampled.sum(axis=1) > 0.03
            tri_rgb[valid] = sampled[valid]

    light_dir = np.array([0.32, 0.45, 0.84], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    panels: list[np.ndarray] = []
    for yaw_deg, label in ((0.0, "3D Head (Front)"), (32.0, "3D Head (3/4 Profile)")):
        ang = np.radians(yaw_deg)
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        rot = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
        pr = p0 @ rot.T

        v0 = pr[tris[:, 0]]
        v1 = pr[tris[:, 1]]
        v2 = pr[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(fn_len, 1e-9)
        # Ensure outward normal orientation relative to mesh center
        tri_c = (v0 + v1 + v2) / 3.0
        flip = np.sum(fn * tri_c, axis=1) < 0.0
        fn[flip] = -fn[flip]

        vis = fn[:, 2] > -0.05
        z_mid = tri_c[:, 2]
        order = np.argsort(z_mid[vis])
        vis_idx = np.flatnonzero(vis)[order]

        canvas = np.full((size, size, 3), (24, 27, 34), dtype=np.uint8)
        scale = size * 0.44
        cx, cy = size * 0.5, size * 0.52

        px_pts = np.stack([cx + pr[:, 0] * scale, cy - pr[:, 1] * scale], axis=-1)
        px_i = np.round(px_pts).astype(np.int32)

        for ti in vis_idx:
            ndotl = max(0.0, float(np.dot(fn[ti], light_dir)))
            shade = 0.28 + 0.72 * ndotl
            col_rgb = np.clip(tri_rgb[ti] * shade * 255.0, 0.0, 255.0)
            col_bgr = (int(col_rgb[2]), int(col_rgb[1]), int(col_rgb[0]))
            poly = px_i[tris[ti]].reshape(3, 1, 2)
            cv2.fillConvexPoly(canvas, poly, col_bgr, lineType=cv2.LINE_AA)

        cv2.putText(canvas, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 228, 240), 1, cv2.LINE_AA)
        panels.append(canvas)

    sheet = np.hstack(panels)
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p
