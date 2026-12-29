"""Softwarový 2D/3D render kostry, DQS meshe, obrysových řezů a video overlay snímků."""

from __future__ import annotations

import logging
import os
import pathlib

import numpy as np

_LOG = logging.getLogger(__name__)

from avatar_one.sdk.body.mesh import extract_mesh_face_vids
from avatar_one.sdk.core.dqs_raster import _clip_poly_to_viewport, _rasterize_dqs_mesh
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.runtime.preview_stages.assets_hash import _find_body_rig
from avatar_one.sdk.runtime.preview_stages.render_panels import (
    _render_contour_slice_panel,
    _render_photoreal_dqs_frame,
)

# Kanonické páry jmen klíčových bodů pro vykreslení 3D kostry v C++ náhledu
SKELETON_EDGE_NAMES: list[tuple[str, str]] = [
    ("head_top", "nose"), ("nose", "neck"),
    ("neck", "shoulder_l"), ("neck", "shoulder_r"), ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r"),
    ("neck", "hip_l"), ("neck", "hip_r"), ("hip_l", "hip_r"),
    ("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("ankle_l", "heel_l"), ("ankle_l", "toe_l"), ("heel_l", "toe_l"),
    ("hip_r", "knee_r"), ("knee_r", "ankle_r"), ("ankle_r", "heel_r"), ("ankle_r", "toe_r"), ("heel_r", "toe_r"),
]


def skeleton_edges(tpl: Template) -> list[list[int]]:
    """Vrátí seznam hran `[i, j]` mezi klíčovými body šablony `tpl`."""
    idx = {k.name: i for i, k in enumerate(tpl.keypoints)}
    return [[idx[a], idx[b]] for a, b in SKELETON_EDGE_NAMES if a in idx and b in idx]


def _yaw_only_view_matrix(R_cw: np.ndarray | None) -> np.ndarray:
    """Sestaví čistou Y-rotační (yaw-only) pohledovou matici ze svět-do-OpenCV-kamery `R_cw`.

    Promítá dopřednou osu kamery (`R_cw[2, :]`) do vodorovné roviny XZ (`y = 0`), takže
    světové `+Y` zůstává svislé, vodorovný směr vpravo mapuje na `+X` a směr k pozorovateli
    na `+Z`. Sklopená kamera nikdy nenakloní 3D podlahu ani avatara.
    """
    if R_cw is None:
        return np.diag([-1.0, 1.0, -1.0])
    R = np.asarray(R_cw, dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        return np.diag([-1.0, 1.0, -1.0])
    fwd = R[2, :]
    fwd_xz = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
    n = float(np.linalg.norm(fwd_xz))
    if n < 1e-6:
        fwd_xz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd_xz /= n
    z_axis = -fwd_xz
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    return np.vstack([x_axis, y_axis, z_axis])


def _compute_dqs_mesh(
    clip: MotionClip,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    return_eyes: bool = False,
):
    """Vypočte 3D vrcholy `(T, N_v, 3)` a trojúhelníky `(N_f, 3)` lidského DQS meshe (volitelně i 3D středy očí)."""
    rig_p = _find_body_rig()
    if rig_p is None:
        return (None, None, None) if return_eyes else (None, None)
    try:
        import torch
        from scipy.spatial.transform import Rotation

        from avatar_one.sdk.body.mesh import Mesh

        try:
            n_thr = max(1, min(int(os.environ.get("ITHACA_THREADS", "4") or 4), 16))
        except ValueError:
            n_thr = 4
        torch.set_num_threads(n_thr)
        mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
        T = clip.T
        q_t = torch.tensor(clip.q, dtype=torch.float32)
        rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
        rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
        H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
        b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
        g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None
        with torch.no_grad():
            V = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()
        F = mesh.T.cpu().numpy()
        if not return_eyes:
            return V, F
        fv = extract_mesh_face_vids(mesh)
        eyes_w = (
            np.stack([V[:, fv["eye_l"]].mean(axis=1), V[:, fv["eye_r"]].mean(axis=1)], axis=1)
            if ("eye_l" in fv and "eye_r" in fv) else None
        )
        return V, F, eyes_w
    except Exception as exc:
        _LOG.warning("Failed to compute DQS mesh for preview: %s", exc)
        return (None, None, None) if return_eyes else (None, None)


def _render_video_overlays(
    video_path: pathlib.Path, clip: MotionClip,
    Aw_world: np.ndarray, Bw_world: np.ndarray, R_cap: np.ndarray,
    pts_world: np.ndarray, edges: list[list[int]],
    cam_fx: np.ndarray, cam_fy: np.ndarray, cam_cx: np.ndarray, cam_cy: np.ndarray,
    R_cw_seq: np.ndarray | None, t_cw_seq: np.ndarray | None,
    kp2d_det: np.ndarray | None, kp2d_score: np.ndarray | None,
    overlay_dir: pathlib.Path,
    textured_dir: pathlib.Path | None = None, aligned_dir: pathlib.Path | None = None,
    dqs_V: np.ndarray | None = None, dqs_F: np.ndarray | None = None, max_width: int = 640,
    kp_names: list[str] | None = None, eyes_3d_world: np.ndarray | None = None,
) -> tuple[list[str], list[str], list[str], list[list[list[float]]], dict]:
    """Vyrenderuje srovnávací snímky videa (outline + kostra), 32-řezový obrys a fotorealistický DQS náhled."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [], [], [[] for _ in range(clip.T)], {"iou": 0.0, "kp_err_px": 0.0, "frame_iou": [], "frame_kp_err": []}

    overlay_dir.mkdir(parents=True, exist_ok=True)
    for old in overlay_dir.glob("f_*.jpg"):
        old.unlink(missing_ok=True)
    if textured_dir is not None:
        textured_dir.mkdir(parents=True, exist_ok=True)
        for old in textured_dir.glob("t_*.jpg"):
            old.unlink(missing_ok=True)
    if aligned_dir is not None:
        aligned_dir.mkdir(parents=True, exist_ok=True)
        for old in aligned_dir.glob("a_*.jpg"):
            old.unlink(missing_ok=True)

    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    aligned_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = []
    iou_vals: list[float] = []
    kp_err_vals: list[float] = []
    frame_iou_list: list[float] = []
    frame_kp_list: list[float] = []
    gt_masks_list: list[np.ndarray] = []
    uv_kp_scaled_list: list[np.ndarray] = []
    grays_list: list[np.ndarray] = []

    gt_mask_map: dict[int, np.ndarray] = {}
    gt_src_map: dict[int, str] = {}
    try:
        n_thr = max(1, min(int(os.environ.get("ITHACA_THREADS", "4") or 4), 16))
    except ValueError:
        n_thr = 4
    try:
        from avatar_one.sdk.perception.masks import extract_foreground_masks, extract_mask_contours

        v_stem = pathlib.Path(video_path).stem
        want_fr = sorted({int(f) for f in clip.frames})
        kp2d_map: dict[int, np.ndarray] | None = None
        if kp2d_det is not None:
            kp2d_map = {int(clip.frames[ti]): kp2d_det[ti] for ti in range(min(clip.T, len(kp2d_det)))}
        fg = extract_foreground_masks(
            video_path, want_fr, max_width=max_width, prefer_outline=True,
            kp2d_by_frame=kp2d_map, threads=n_thr, video_stem=v_stem,
        )
        src_lbl = "masks.npz" if fg.source == "cache" else ("ONNX-GT" if fg.source == "onnx" else "GrabCut-GT")
        for fi_k, mf_k in fg.masks.items():
            gt_mask_map[int(fi_k)] = mf_k
            gt_src_map[int(fi_k)] = src_lbl
    except Exception as exc:
        _LOG.warning("Foreground mask extraction skipped for %s: %s", video_path, exc)
        extract_mask_contours = None  # type: ignore[assignment]
        gt_mask_map = {}
        gt_src_map = {}

    try:
        from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
    except ImportError:
        extract_clean_silhouette = None

    ix_kp = {nm: ii for ii, nm in enumerate(kp_names)} if kp_names else {}
    eye_indices = {ix_kp[k] for k in ("eye_l", "eye_r") if k in ix_kp}
    mir_kp_perm: dict[int, int] = {}
    if kp_names:
        for ii, nm in enumerate(kp_names):
            if nm.endswith("_l") and (nm[:-2] + "_r") in ix_kp:
                mir_kp_perm[ii] = ix_kp[nm[:-2] + "_r"]
            elif nm.endswith("_r") and (nm[:-2] + "_l") in ix_kp:
                mir_kp_perm[ii] = ix_kp[nm[:-2] + "_l"]
            else:
                mir_kp_perm[ii] = ii

    try:
        for t in range(clip.T):
            f_num = int(clip.frames[t])
            is_mir = bool(clip.meta.get("orig_and_mirror", False)) and (t >= int(clip.meta.get("orig_frames", clip.T)))
            t_src = (t - int(clip.meta.get("orig_frames", 0))) if is_mir else t
            t_cam = min(t_src, len(cam_fx) - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                overlay_paths.append("")
                textured_paths.append("")
                aligned_paths.append("")
                outlines_2d.append([])
                frame_iou_list.append(0.0)
                frame_kp_list.append(0.0)
                continue

            if is_mir:
                bgr = cv2.flip(bgr, 1)
            H0, W0 = bgr.shape[:2]
            scale = min(1.0, float(max_width) / max(W0, 1))
            W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
            src_img = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
            grays_list.append(cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY))
            img = src_img.copy()

            if R_cw_seq is not None and t_cw_seq is not None:
                R_cw = R_cw_seq[t_cam]
                t_cw = t_cw_seq[t_cam]
                if is_mir:
                    Mx = np.diag([-1.0, 1.0, 1.0])
                    R_cw = Mx @ R_cw @ Mx
                    t_cw = Mx @ t_cw
                    dx_m = float(clip.meta.get("mirror_shift_x", 0.0))
                    dz_m = float(clip.meta.get("mirror_shift_z", 0.0))
                    t_cw = t_cw - R_cw @ np.array([dx_m, 0.0, dz_m], dtype=float)
            else:
                R_cw = np.diag([-1.0, -1.0, 1.0])
                t_cw = np.zeros(3)
            fx, fy = float(cam_fx[t_cam]), float(cam_fy[t_cam])
            cx = (float(W0) - 1.0 - float(cam_cx[t_cam])) if is_mir else float(cam_cx[t_cam])
            cy = float(cam_cy[t_cam])

            def _proj(pw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pc = np.asarray(pw, float) @ R_cw.T + t_cw
                z = np.maximum(pc[:, 2], 1e-4)
                uv = np.stack([fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], axis=-1)
                return uv, pc[:, 2]

            clay_img = None
            smooth_shade = None
            if dqs_V is not None and dqs_F is not None:
                mask, clay_img, smooth_shade = _rasterize_dqs_mesh(
                    dqs_V[t], dqs_F, R_cw, t_cw, fx, fy, cx, cy, scale, W, H,
                )
            else:
                mask = np.zeros((H, W), dtype=np.uint8)
                uv_a, z_a = _proj(Aw_world[t])
                uv_b, z_b = _proj(Bw_world[t])
                for c_i in range(len(R_cap)):
                    z_m = 0.5 * (float(z_a[c_i]) + float(z_b[c_i]))
                    if min(float(z_a[c_i]), float(z_b[c_i])) <= 0.15 or z_m <= 0.2 or not (np.isfinite(uv_a[c_i]).all() and np.isfinite(uv_b[c_i]).all()):
                        continue
                    rad_px = max(2, min(max(W, H), int(round(float(R_cap[c_i]) * fx / z_m * scale))))
                    pa = (int(round(uv_a[c_i, 0] * scale)), int(round(uv_a[c_i, 1] * scale)))
                    pb = (int(round(uv_b[c_i, 0] * scale)), int(round(uv_b[c_i, 1] * scale)))
                    ok_l, pa_c, pb_c = cv2.clipLine((-rad_px, -rad_px, W + 2 * rad_px, H + 2 * rad_px), pa, pb)
                    if not ok_l:
                        continue
                    cv2.line(mask, pa_c, pb_c, 255, thickness=max(2, 2 * rad_px), lineType=cv2.LINE_AA)
                    if -rad_px <= pa[0] <= W + rad_px and -rad_px <= pa[1] <= H + rad_px:
                        cv2.circle(mask, pa, rad_px, 255, -1, lineType=cv2.LINE_AA)
                    if -rad_px <= pb[0] <= W + rad_px and -rad_px <= pb[1] <= H + rad_px:
                        cv2.circle(mask, pb, rad_px, 255, -1, lineType=cv2.LINE_AA)

            gt_contours_list: list[np.ndarray] = []
            src_tag = gt_src_map.get(f_num, "GrabCut-GT")
            if f_num in gt_mask_map:
                gm_raw = gt_mask_map[f_num]
                gt_mask = (cv2.resize(gm_raw.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
                if is_mir:
                    gt_mask = cv2.flip(gt_mask, 1)
                if extract_mask_contours is not None:
                    gt_contours_list = extract_mask_contours(gt_mask, min_hole_area=20.0, smooth_win=2)
                else:
                    cs_gt, _ = cv2.findContours(gt_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    gt_contours_list = [c.reshape(-1, 2).astype(np.float32) for c in cs_gt if cv2.contourArea(c) >= 20.0]
                inter = float(np.logical_and(mask > 0, gt_mask > 0).sum())
                union = float(np.logical_or(mask > 0, gt_mask > 0).sum())
                iou_pct = (100.0 * inter / union) if union > 50.0 else 0.0
            elif extract_clean_silhouette is not None:
                gt_mask, gt_spline = extract_clean_silhouette(src_img, hint_mask=None)
                if len(gt_spline) >= 8:
                    gt_contours_list = [gt_spline.astype(np.float32)]
                inter = float(np.logical_and(mask > 0, gt_mask > 0).sum())
                union = float(np.logical_or(mask > 0, gt_mask > 0).sum())
                iou_pct = (100.0 * inter / union) if union > 50.0 else 0.0
            else:
                gt_mask = mask
                iou_pct = 0.0
            gt_masks_list.append((gt_mask > 0).astype(np.uint8))

            tint = img.copy()
            if clay_img is not None:
                m_on = mask > 0
                tint[m_on] = (tint[m_on].astype(np.float32) * 0.64 + clay_img[m_on].astype(np.float32) * 0.36).astype(np.uint8)
            else:
                tint[mask > 0] = (tint[mask > 0].astype(np.float32) * 0.76 + np.array([220, 180, 30], np.float32) * 0.24).astype(np.uint8)
            img = tint

            if gt_contours_list:
                polys_gt = [np.round(c).astype(np.int32).reshape(-1, 1, 2) for c in gt_contours_list if len(c) >= 3]
                if polys_gt:
                    cv2.polylines(img, polys_gt, True, (255, 145, 40), 2, lineType=cv2.LINE_AA)

            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (60, 235, 130), 2, lineType=cv2.LINE_AA)

            best_poly: list[list[float]] = []
            if contours:
                big = max(contours, key=cv2.contourArea)
                eps = 0.006 * cv2.arcLength(big, True)
                approx = cv2.approxPolyDP(big, eps, True).reshape(-1, 2)
                best_poly = [[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in approx]
            outlines_2d.append(best_poly)

            uv_kp, z_kp = _proj(pts_world[t])
            uv_kp_scaled_list.append((uv_kp * scale).astype(np.float32))
            for i, j in edges:
                if z_kp[i] > 0.2 and z_kp[j] > 0.2 and np.isfinite(uv_kp[i]).all() and np.isfinite(uv_kp[j]).all():
                    p1 = (int(round(uv_kp[i, 0] * scale)), int(round(uv_kp[i, 1] * scale)))
                    p2 = (int(round(uv_kp[j, 0] * scale)), int(round(uv_kp[j, 1] * scale)))
                    cv2.line(img, p1, p2, (40, 210, 70), 2, lineType=cv2.LINE_AA)

            det_eyes_sc: list[tuple[int, int]] = []
            fit_eyes_sc: list[tuple[int, int]] = []
            if eyes_3d_world is not None and t < len(eyes_3d_world):
                uv_em, z_em = _proj(eyes_3d_world[t])
                for ei_m in range(min(2, len(uv_em))):
                    if z_em[ei_m] > 0.2 and np.isfinite(uv_em[ei_m]).all():
                        pe = (int(round(uv_em[ei_m, 0] * scale)), int(round(uv_em[ei_m, 1] * scale)))
                        fit_eyes_sc.append(pe)
            elif "eye_l" in ix_kp and "eye_r" in ix_kp:
                for ek in (ix_kp["eye_l"], ix_kp["eye_r"]):
                    if z_kp[ek] > 0.2 and np.isfinite(uv_kp[ek]).all():
                        fit_eyes_sc.append((int(round(uv_kp[ek, 0] * scale)), int(round(uv_kp[ek, 1] * scale))))
            if len(fit_eyes_sc) == 2:
                cv2.line(img, fit_eyes_sc[0], fit_eyes_sc[1], (235, 240, 60), 1, lineType=cv2.LINE_AA)
            for pe in fit_eyes_sc:
                cv2.circle(img, pe, 4, (235, 240, 60), 1, lineType=cv2.LINE_AA)

            err_px_list = []
            if kp2d_det is not None and kp2d_score is not None and t_src < len(kp2d_det) and t_src < len(kp2d_score):
                for ki in range(min(kp2d_det.shape[1], len(uv_kp))):
                    ki_src = mir_kp_perm.get(ki, ki) if is_mir else ki
                    if ki_src >= kp2d_det.shape[1]:
                        continue
                    if kp2d_score[t_src, ki_src] > 0.35 and np.isfinite(kp2d_det[t_src, ki_src]).all():
                        raw_u, dv = float(kp2d_det[t_src, ki_src, 0]), float(kp2d_det[t_src, ki_src, 1])
                        du = (float(W0) - 1.0 - raw_u) if is_mir else raw_u
                        if not (0.0 <= du <= float(W0) and 0.0 <= dv <= float(H0)):
                            continue
                        pt_d = (int(round(du * scale)), int(round(dv * scale)))
                        if ki in eye_indices:
                            det_eyes_sc.append(pt_d)
                            cv2.circle(img, pt_d, 4, (40, 230, 255), -1, lineType=cv2.LINE_AA)
                            cv2.circle(img, pt_d, 4, (20, 40, 220), 1, lineType=cv2.LINE_AA)
                        else:
                            cv2.circle(img, pt_d, 3, (50, 60, 255), -1, lineType=cv2.LINE_AA)
                        if np.isfinite(uv_kp[ki]).all():
                            err_px_list.append(float(np.hypot(du - uv_kp[ki, 0], dv - uv_kp[ki, 1])))

            med_err = float(np.median(err_px_list)) if err_px_list else 0.0
            err_txt = f" | kp {med_err:.1f}px" if err_px_list else ""
            if err_px_list:
                kp_err_vals.append(med_err)
            if iou_pct > 0:
                iou_vals.append(float(iou_pct) / 100.0)
            frame_iou_list.append(round(float(iou_pct), 1))
            frame_kp_list.append(round(med_err, 2))
            iou_txt = f" | IoU {iou_pct:.1f}%" if iou_pct > 0 else ""
            cv2.rectangle(img, (0, 0), (W, 28), (22, 26, 34), -1)
            cv2.putText(img, f"VIDEO fr {f_num} ({clip.solver}, {src_tag}){iou_txt}{err_txt}", (10, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 246, 255), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, H - 22), (W, H), (22, 26, 34), -1)
            cv2.putText(img, "blue=GT spline  green=3D avatar  cyan=3D eyes  yellow/red=2D det", (10, H - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1, cv2.LINE_AA)

            out_jpg = overlay_dir / f"f_{t:04d}.jpg"
            cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            overlay_paths.append(str(out_jpg.resolve()))

            if aligned_dir is not None:
                al_out = _render_contour_slice_panel(
                    mask, gt_mask, H, W, f_num, clip.solver, src_tag, iou_txt, err_txt,
                    det_eyes=det_eyes_sc, fit_eyes=fit_eyes_sc,
                )
                al_jpg = aligned_dir / f"a_{t:04d}.jpg"
                cv2.imwrite(str(al_jpg), al_out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                aligned_paths.append(str(al_jpg.resolve()))

            if textured_dir is not None:
                studio = _render_photoreal_dqs_frame(src_img, mask, gt_mask, smooth_shade, H, W, f_num, iou_txt)
                out_tex = textured_dir / f"t_{t:04d}.jpg"
                cv2.imwrite(str(out_tex), studio, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                textured_paths.append(str(out_tex.resolve()))
            else:
                textured_paths.append("")
    finally:
        cap.release()
    stats = {
        "iou": round(float(np.mean(iou_vals)), 4) if iou_vals else 0.0,
        "kp_err_px": round(float(np.median(kp_err_vals)), 2) if kp_err_vals else 0.0,
        "frame_iou": frame_iou_list,
        "frame_kp_err": frame_kp_list,
        "gt_masks": gt_masks_list,
        "uv_kp_scaled": uv_kp_scaled_list,
        "grays": grays_list,
    }
    return overlay_paths, textured_paths, aligned_paths, outlines_2d, stats
