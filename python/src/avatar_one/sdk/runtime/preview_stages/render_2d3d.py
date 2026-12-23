"""Softwarový 2D/3D render kostry, DQS meshe, obrysových řezů a video overlay snímků."""

from __future__ import annotations

import pathlib

import numpy as np

from avatar_one.sdk.core.dqs_raster import _clip_poly_to_viewport, _rasterize_dqs_mesh
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.runtime.preview_stages.assets_hash import _find_body_rig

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
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Vypočte 3D vrcholy `(T, N_v, 3)` a trojúhelníky `(N_f, 3)` lidského DQS meshe pro celý klip."""
    rig_p = _find_body_rig()
    if rig_p is None:
        return None, None
    try:
        import torch
        from scipy.spatial.transform import Rotation

        from avatar_one.sdk.body.mesh import Mesh

        torch.set_num_threads(4)
        mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
        T = clip.T
        q_t = torch.tensor(clip.q, dtype=torch.float32)
        rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
        rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
        H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
        b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
        g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None
        with torch.no_grad():
            V = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=girth_t if (girth_t := g_t) is not None else None).cpu().numpy()
        F = mesh.T.cpu().numpy()
        return V, F
    except Exception:
        return None, None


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
        from avatar_one.sdk.perception.masks import extract_foreground_masks, extract_mask_contours

        v_stem = pathlib.Path(video_path).stem
        want_fr = sorted({int(f) for f in clip.frames})
        kp2d_map: dict[int, np.ndarray] | None = None
        if kp2d_det is not None:
            kp2d_map = {int(clip.frames[ti]): kp2d_det[ti] for ti in range(min(clip.T, len(kp2d_det)))}
        fg = extract_foreground_masks(
            video_path, want_fr, max_width=max_width, prefer_outline=True,
            kp2d_by_frame=kp2d_map, threads=4, video_stem=v_stem,
        )
        src_lbl = "masks.npz" if fg.source == "cache" else ("ONNX-GT" if fg.source == "onnx" else "GrabCut-GT")
        for fi_k, mf_k in fg.masks.items():
            gt_mask_map[int(fi_k)] = mf_k
            gt_src_map[int(fi_k)] = src_lbl
    except Exception:
        extract_mask_contours = None  # type: ignore[assignment]
        gt_mask_map = {}
        gt_src_map = {}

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
            cx = (float(W0) - float(cam_cx[t_cam])) if is_mir else float(cam_cx[t_cam])
            cy = float(cam_cy[t_cam])

            def _proj(pw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pc = np.asarray(pw, float) @ R_cw.T + t_cw
                z = np.maximum(pc[:, 2], 1e-4)
                uv = np.stack([fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], axis=-1)
                return uv, pc[:, 2]

            try:
                from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
            except ImportError:
                extract_clean_silhouette = None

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

            err_px_list = []
            if kp2d_det is not None and kp2d_score is not None and t < len(kp2d_det):
                for ki in range(min(kp2d_det.shape[1], len(uv_kp))):
                    if kp2d_score[t, ki] > 0.35 and np.isfinite(kp2d_det[t, ki]).all():
                        du, dv = float(kp2d_det[t, ki, 0]), float(kp2d_det[t, ki, 1])
                        if not (0.0 <= du <= float(W0) and 0.0 <= dv <= float(H0)):
                            continue
                        cv2.circle(img, (int(round(du * scale)), int(round(dv * scale))), 3, (50, 60, 255), -1, lineType=cv2.LINE_AA)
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
            cv2.putText(img, "blue=GT spline  green=3D avatar  red=2D det", (10, H - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

            out_jpg = overlay_dir / f"f_{t:04d}.jpg"
            cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            overlay_paths.append(str(out_jpg.resolve()))

            if aligned_dir is not None:
                al_out = _render_contour_slice_panel(
                    mask, gt_mask, H, W, f_num, clip.solver, src_tag, iou_txt, err_txt,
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


def _render_contour_slice_panel(
    mask: np.ndarray, gt_mask: np.ndarray, H: int, W: int,
    f_num: int, solver: str, src_tag: str, iou_txt: str, err_txt: str,
) -> np.ndarray:
    """Vykreslí tříbarevný obrys (shoda / GT bez modelu / model mimo) + 32 vodorovných řezů."""
    import cv2

    al_full = np.zeros((H, W, 3), dtype=np.uint8)
    m_fit = mask > 0
    m_gt = gt_mask > 0
    al_full[m_gt & (~m_fit)] = (230, 120, 40)
    al_full[m_fit & (~m_gt)] = (40, 40, 230)
    al_full[m_fit & m_gt] = (110, 110, 110)

    union_m = m_fit | m_gt
    ys_u, xs_u = np.where(union_m)
    if len(ys_u) >= 20:
        y0 = max(0, int(ys_u.min()) - int(0.08 * H))
        y1 = min(H, int(ys_u.max()) + int(0.08 * H))
        bh = max(32, y1 - y0)
        cx_u = 0.5 * (float(xs_u.min()) + float(xs_u.max()))
        bw = max(int(xs_u.max() - xs_u.min() + 0.16 * W), int(bh * 0.72))
        x0 = max(0, int(round(cx_u - 0.5 * bw)))
        x1 = min(W, x0 + bw)
        x0 = max(0, x1 - bw)
        al_img = al_full[y0:y1, x0:x1].copy()
        if al_img.shape[1] < 320:
            pad_l = (320 - al_img.shape[1]) // 2
            pad_r = 320 - al_img.shape[1] - pad_l
            al_img = cv2.copyMakeBorder(al_img, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        y0, y1 = 0, H
        al_img = al_full

    aH, _ = al_img.shape[:2]
    sl_w = 116
    sl_panel = np.full((aH, sl_w, 3), 14, dtype=np.uint8)
    span_sl = max(1, y1 - y0)
    cx_bar = sl_w // 2
    cv2.line(sl_panel, (cx_bar, 0), (cx_bar, aH - 1), (65, 70, 80), 1)
    hp_ref = max(float(span_sl), 24.0)
    for k_s in range(32):
        ry0 = int(y0 + k_s * span_sl / 32)
        ry1 = max(ry0 + 1, int(y0 + (k_s + 1) * span_sl / 32))
        mf_s = m_fit[ry0:ry1]
        mg_s = m_gt[ry0:ry1]
        if not (mf_s.any() or mg_s.any()):
            continue
        sh_s = max(1.0, float(ry1 - ry0))
        fn_pct = 100.0 * float((mg_s & (~mf_s)).sum()) / (sh_s * hp_ref)
        fp_pct = 100.0 * float((mf_s & (~mg_s)).sum()) / (sh_s * hp_ref)
        by0 = int(k_s * aH / 32)
        by1 = max(by0 + 1, int((k_s + 1) * aH / 32) - 1)
        if fn_pct <= 1.2 and fp_pct <= 1.2:
            cv2.rectangle(sl_panel, (cx_bar - 3, by0), (cx_bar + 3, by1), (110, 110, 110), -1)
        else:
            if fn_pct > 1.2:
                bw_fn = int(round(np.clip(fn_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                if bw_fn >= 1:
                    cv2.rectangle(sl_panel, (cx_bar - bw_fn, by0), (cx_bar, by1), (230, 120, 40), -1)
            if fp_pct > 1.2:
                bw_fp = int(round(np.clip(fp_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                if bw_fp >= 1:
                    cv2.rectangle(sl_panel, (cx_bar, by0), (cx_bar + bw_fp, by1), (40, 40, 230), -1)
    cv2.putText(sl_panel, "32 rezu", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 195, 210), 1, cv2.LINE_AA)
    body_comb = np.hstack([al_img, sl_panel])
    cW = body_comb.shape[1]
    hdr_bar = np.full((24, cW, 3), 18, dtype=np.uint8)
    cv2.putText(hdr_bar, f"OBRYS fr {f_num} ({solver}, {src_tag}){iou_txt}{err_txt}", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
    leg_bar = np.full((24, cW, 3), 25, dtype=np.uint8)
    lx = 6
    for col_b, txt_b in (((110, 110, 110), "shoda=GT"), ((230, 120, 40), "GT bez modelu"), ((40, 40, 230), "error: mimo")):
        cv2.rectangle(leg_bar, (lx, 7), (lx + 10, 17), col_b, -1)
        cv2.putText(leg_bar, txt_b, (lx + 14, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
        lx += 14 + int(len(txt_b) * 6.8) + 10
    return np.vstack([hdr_bar, body_comb, leg_bar])


def _render_photoreal_dqs_frame(
    src_img: np.ndarray, mask: np.ndarray, gt_mask: np.ndarray,
    smooth_shade: np.ndarray | None, H: int, W: int, f_num: int, iou_txt: str,
) -> np.ndarray:
    """Fotorealistický 3D DQS pohled s hladkým pixelovým texturováním a Lambertovým stínováním."""
    import cv2

    studio = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
    gy0 = int(H * 0.80)
    for gy in range(gy0, H, 18):
        cv2.line(studio, (0, gy), (W, gy), (40, 48, 62), 1, lineType=cv2.LINE_AA)
    for gx in range(0, W, 36):
        cv2.line(studio, (gx, gy0), (gx, H), (40, 48, 62), 1, lineType=cv2.LINE_AA)

    fg_clean = (gt_mask > 0).astype(np.uint8) if (gt_mask > 0).sum() > 200 else (mask > 0).astype(np.uint8)
    if smooth_shade is not None:
        sh = np.where(mask > 0, 0.72 + 0.36 * smooth_shade, 0.92)[..., None]
    else:
        sh = np.ones((H, W, 1), dtype=np.float32)
    fg_lit = np.clip(src_img.astype(np.float32) * sh, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(fg_clean.astype(np.float32), (3, 3), 0)[..., None]
    studio = np.clip(studio.astype(np.float32) * (1.0 - alpha) + fg_lit.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    cv2.rectangle(studio, (0, 0), (W, 28), (18, 22, 30), -1)
    cv2.putText(studio, f"Photoreal DQS 3D | frame {f_num}{iou_txt}", (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
    return studio
