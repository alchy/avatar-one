"""Export reálných 3D trajektorií kostry, objemových kapslí těla, kontury (outline) a video overlay (`ithaca-preview/1`)."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.fit.spacetime import KinematicModel

PREVIEW_FORMAT = "ithaca-preview/1"
CLIP_INDEX_FORMAT = "ithaca-clips/1"

# Kanonické páry jmen klíčových bodů pro vykreslení 3D kostry v C++ náhledu
SKELETON_EDGE_NAMES: list[tuple[str, str]] = [
    ("head_top", "nose"),
    ("nose", "neck"),
    ("neck", "shoulder_l"),
    ("neck", "shoulder_r"),
    ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("neck", "hip_l"),
    ("neck", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "heel_l"),
    ("ankle_l", "toe_l"),
    ("heel_l", "toe_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "heel_r"),
    ("ankle_r", "toe_r"),
    ("heel_r", "toe_r"),
]


def skeleton_edges(tpl: Template) -> list[list[int]]:
    """Vrátí seznam hran `[i, j]` mezi klíčovými body šablony `tpl`."""
    idx = {k.name: i for i, k in enumerate(tpl.keypoints)}
    return [[idx[a], idx[b]] for a, b in SKELETON_EDGE_NAMES if a in idx and b in idx]


def _find_video_for_meta(meta_dir: pathlib.Path, video_name: str, extra_root: pathlib.Path | None = None) -> str:
    """Najde odpovídající video (.mp4/.mov) pro dané `video_name` v okolních složkách `raw`, `raw/video`, `input`."""
    cands: list[pathlib.Path] = []
    for p in list(meta_dir.parents)[:5]:
        cands.extend([p / "raw", p / "raw" / "video", p / "input"])
    if extra_root is not None:
        cands.extend([extra_root / "raw", extra_root / "raw" / "video", extra_root / "input"])
    for cand_dir in cands:
        if not cand_dir.is_dir():
            continue
        for ext in (".mp4", ".mov", ".MP4", ".MOV", ".mkv"):
            vp = cand_dir / f"{video_name}{ext}"
            if vp.is_file():
                return str(vp.resolve())
    return ""


def _find_base_rig() -> pathlib.Path | None:
    """Najde sdílený 5061-vrcholový DQS rig (`base_rig.npz`) pro skutečný 3D mesh render."""
    repo = pathlib.Path(__file__).resolve().parents[5]
    cands = [
        repo / "data" / "models" / "base_rig.npz",
        repo.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "_base" / "base_rig.npz",
        repo.parent / "ithaca-avatar4" / "data" / "ext" / "avatar" / "_base" / "base_rig.npz",
    ]
    for p in cands:
        if p.is_file():
            return p
    return None


def _compute_dqs_mesh(
    clip: MotionClip,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Vypočte 3D vrcholy `(T, N_v, 3)` a trojúhelníky `(N_f, 3)` lidského DQS meshe pro celý klip."""
    rig_p = _find_base_rig()
    if rig_p is None:
        return None, None
    try:
        import torch
        from scipy.spatial.transform import Rotation
        from avatar_one.sdk.nn.mesh import Mesh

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
            V = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()
        F = mesh.T.cpu().numpy()
        return V, F
    except Exception:
        return None, None


def _rasterize_dqs_mesh(
    V_t: np.ndarray,
    faces: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    scale: float,
    W: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rychlý 3D z-sorted rasterizér DQS meshe: vrací `(mesh_mask, shaded_clay, smooth_shade_map)`."""
    import cv2

    pc = V_t @ R_cw.T + t_cw
    z = np.maximum(pc[:, 2], 1e-4)
    u = (fx * pc[:, 0] / z + cx) * scale
    v = (fy * pc[:, 1] / z + cy) * scale

    v0 = pc[faces[:, 0]]
    v1 = pc[faces[:, 1]]
    v2 = pc[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    n_u = n / np.maximum(n_len, 1e-8)

    z_tri = (pc[faces[:, 0], 2] + pc[faces[:, 1], 2] + pc[faces[:, 2], 2]) / 3.0
    front = (n_u[:, 2] < 0.0) & (z_tri > 0.25)
    f_idx = np.where(front)[0]
    order = f_idx[np.argsort(-z_tri[f_idx])]

    light = np.array([-0.22, -0.42, -0.88], dtype=np.float32)
    light /= np.linalg.norm(light)
    ndotl = np.clip(np.einsum("fi,i->f", n_u[order], light), 0.0, 1.0)
    shade = (0.30 + 0.70 * ndotl).astype(np.float32)

    pts2d = np.stack([u, v], axis=-1)
    tri_pts = np.round(pts2d[faces[order]]).astype(np.int32)

    clay_base = np.array([150.0, 185.0, 225.0], dtype=np.float32)
    clay_shaded = np.clip(clay_base[None, :] * shade[:, None], 0, 255).astype(np.uint8)
    shade_u8 = np.clip(shade * 255.0, 0, 255).astype(np.uint8)

    mesh_mask = np.zeros((H, W), dtype=np.uint8)
    clay_img = np.zeros((H, W, 3), dtype=np.uint8)
    shade_img = np.zeros((H, W), dtype=np.uint8)

    for k in range(len(order)):
        pts = tri_pts[k]
        cv2.fillConvexPoly(mesh_mask, pts, 255)
        c_cl = clay_shaded[k]
        cv2.fillConvexPoly(clay_img, pts, (int(c_cl[0]), int(c_cl[1]), int(c_cl[2])))
        cv2.fillConvexPoly(shade_img, pts, int(shade_u8[k]))

    # Vyhlazení 3D Lambertovy mapy uvnitř meshe -> nulové flat fazetky!
    smooth_shade = cv2.GaussianBlur(shade_img.astype(np.float32) / 255.0, (9, 9), 0)
    return mesh_mask, clay_img, smooth_shade


def _render_video_overlays(
    video_path: pathlib.Path,
    clip: MotionClip,
    Aw_world: np.ndarray,
    Bw_world: np.ndarray,
    R_cap: np.ndarray,
    pts_world: np.ndarray,
    edges: list[list[int]],
    cam_fx: np.ndarray,
    cam_fy: np.ndarray,
    cam_cx: np.ndarray,
    cam_cy: np.ndarray,
    R_cw_seq: np.ndarray | None,
    t_cw_seq: np.ndarray | None,
    kp2d_det: np.ndarray | None,
    kp2d_score: np.ndarray | None,
    overlay_dir: pathlib.Path,
    textured_dir: pathlib.Path | None = None,
    aligned_dir: pathlib.Path | None = None,
    dqs_V: np.ndarray | None = None,
    dqs_F: np.ndarray | None = None,
    max_width: int = 640,
) -> tuple[list[str], list[str], list[str], list[list[list[float]]], dict]:
    """Vyrenderuje srovnávací snímky videa (outline + kostra) a 1:1 zarovnaný náhled avatara ve stejné pozici/velikosti."""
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
    try:
        for t in range(clip.T):
            f_num = int(clip.frames[t])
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

            H0, W0 = bgr.shape[:2]
            scale = min(1.0, float(max_width) / max(W0, 1))
            W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
            src_img = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
            img = src_img.copy()

            if R_cw_seq is not None and t_cw_seq is not None:
                R_cw = R_cw_seq[t]
                t_cw = t_cw_seq[t]
            else:
                R_cw = np.diag([-1.0, -1.0, 1.0])
                t_cw = np.zeros(3)
            fx, fy, cx, cy = float(cam_fx[t]), float(cam_fy[t]), float(cam_cx[t]), float(cam_cy[t])

            def _proj(pw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pc = np.asarray(pw, float) @ R_cw.T + t_cw
                z = np.maximum(pc[:, 2], 1e-4)
                uv = np.stack([fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], axis=-1)
                return uv, pc[:, 2]

            # 1) Skutecny 3D DQS lidsky mesh (5061 vrcholu) pokud je dostupny, jinak fallback na kapsle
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
                    if z_m <= 0.2 or not (np.isfinite(uv_a[c_i]).all() and np.isfinite(uv_b[c_i]).all()):
                        continue
                    rad_px = max(2, int(round(float(R_cap[c_i]) * fx / z_m * scale)))
                    pa = (int(round(uv_a[c_i, 0] * scale)), int(round(uv_a[c_i, 1] * scale)))
                    pb = (int(round(uv_b[c_i, 0] * scale)), int(round(uv_b[c_i, 1] * scale)))
                    cv2.line(mask, pa, pb, 255, thickness=max(2, 2 * rad_px), lineType=cv2.LINE_AA)
                    cv2.circle(mask, pa, rad_px, 255, -1, lineType=cv2.LINE_AA)
                    cv2.circle(mask, pb, rad_px, 255, -1, lineType=cv2.LINE_AA)

            # Presny obrys postavy z videa (ground truth) + vypocet IoU
            if extract_clean_silhouette is not None:
                gt_mask, gt_spline = extract_clean_silhouette(src_img, hint_mask=mask)
                inter = float(np.logical_and(mask > 0, gt_mask > 0).sum())
                union = float(np.logical_or(mask > 0, gt_mask > 0).sum())
                iou_pct = (100.0 * inter / union) if union > 50.0 else 0.0
            else:
                gt_mask = mask
                gt_spline = np.zeros((0, 2), dtype=np.int32)
                iou_pct = 0.0

            # Průhledný stínovaný 3D mesh přes video + MODRÝ přesný obrys videa + ZELENÝ obrys DQS meshe
            tint = img.copy()
            if clay_img is not None:
                m_on = mask > 0
                tint[m_on] = (tint[m_on].astype(np.float32) * 0.64 + clay_img[m_on].astype(np.float32) * 0.36).astype(np.uint8)
            else:
                tint[mask > 0] = (tint[mask > 0].astype(np.float32) * 0.76 + np.array([220, 180, 30], np.float32) * 0.24).astype(np.uint8)
            img = tint

            if len(gt_spline) >= 8:
                cv2.polylines(img, [gt_spline.reshape(-1, 1, 2)], True, (255, 145, 40), 2, lineType=cv2.LINE_AA)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (60, 235, 130), 2, lineType=cv2.LINE_AA)

            # Zjednodušená normalizovaná kontura pro vektorový 2D/3D náhled
            best_poly: list[list[float]] = []
            if contours:
                big = max(contours, key=cv2.contourArea)
                eps = 0.006 * cv2.arcLength(big, True)
                approx = cv2.approxPolyDP(big, eps, True).reshape(-1, 2)
                best_poly = [[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in approx]
            outlines_2d.append(best_poly)

            # 2) Projekce 3D kostry
            uv_kp, z_kp = _proj(pts_world[t])
            for i, j in edges:
                if z_kp[i] > 0.2 and z_kp[j] > 0.2 and np.isfinite(uv_kp[i]).all() and np.isfinite(uv_kp[j]).all():
                    p1 = (int(round(uv_kp[i, 0] * scale)), int(round(uv_kp[i, 1] * scale)))
                    p2 = (int(round(uv_kp[j, 0] * scale)), int(round(uv_kp[j, 1] * scale)))
                    cv2.line(img, p1, p2, (40, 210, 70), 2, lineType=cv2.LINE_AA)

            # 3) 2D detekce z videa (červené tečky) pro přímé srovnání
            err_px_list = []
            if kp2d_det is not None and kp2d_score is not None and t < len(kp2d_det):
                for ki in range(min(kp2d_det.shape[1], len(uv_kp))):
                    if kp2d_score[t, ki] > 0.35 and np.isfinite(kp2d_det[t, ki]).all():
                        du, dv = float(kp2d_det[t, ki, 0]), float(kp2d_det[t, ki, 1])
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
            cv2.putText(img, f"VIDEO fr {f_num} ({clip.solver}){iou_txt}{err_txt}", (10, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 255), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, H - 22), (W, H), (22, 26, 34), -1)
            cv2.putText(img, "blue=GT spline  green=3D avatar  red=2D det", (10, H - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

            out_jpg = overlay_dir / f"f_{t:04d}.jpg"
            cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            overlay_paths.append(str(out_jpg.resolve()))

            # 3b) 1:1 pixelově zarovnaný náhled AVATARA ve STEJNÉ pozici, kameře a velikosti jako video níže!
            if aligned_dir is not None:
                al_img = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
                # Jemná svislá mřížka pro snadnou 1:1 vizuální kontrolu zarovnání s videem pod ním
                for gx in range(W // 8, W, max(1, W // 8)):
                    cv2.line(al_img, (gx, 28), (gx, H - 22), (34, 40, 52), 1, cv2.LINE_AA)
                for gy in range(H // 4, H, max(1, H // 4)):
                    cv2.line(al_img, (0, gy), (W, gy), (34, 40, 52), 1, cv2.LINE_AA)
                if clay_img is not None:
                    m_on = mask > 0
                    al_img[m_on] = clay_img[m_on]
                else:
                    al_img[mask > 0] = (175, 195, 225)
                if len(gt_spline) >= 8:
                    cv2.polylines(al_img, [gt_spline.reshape(-1, 1, 2)], True, (255, 165, 60), 1, lineType=cv2.LINE_AA)
                cv2.drawContours(al_img, contours, -1, (80, 235, 150), 1, lineType=cv2.LINE_AA)
                # Vektory chyby fitu (červená čára od 3D bodu avatara k 2D detekci videa)
                if kp2d_det is not None and kp2d_score is not None and t < len(kp2d_det):
                    for ki in range(min(kp2d_det.shape[1], len(uv_kp))):
                        if kp2d_score[t, ki] > 0.35 and np.isfinite(kp2d_det[t, ki]).all() and np.isfinite(uv_kp[ki]).all():
                            p_det = (int(round(float(kp2d_det[t, ki, 0]) * scale)), int(round(float(kp2d_det[t, ki, 1]) * scale)))
                            p_fit = (int(round(float(uv_kp[ki, 0]) * scale)), int(round(float(uv_kp[ki, 1]) * scale)))
                            cv2.line(al_img, p_fit, p_det, (60, 75, 255), 2, lineType=cv2.LINE_AA)
                            cv2.circle(al_img, p_fit, 2, (80, 240, 140), -1, cv2.LINE_AA)
                cv2.rectangle(al_img, (0, 0), (W, 28), (18, 22, 30), -1)
                cv2.putText(al_img, f"AVATAR 1:1 ({clip.solver}){iou_txt}{err_txt}", (10, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 248, 255), 1, cv2.LINE_AA)
                cv2.rectangle(al_img, (0, H - 22), (W, H), (18, 22, 30), -1)
                cv2.putText(al_img, "same camera/size as video | red=fit diff vector", (10, H - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 220, 238), 1, cv2.LINE_AA)
                al_jpg = aligned_dir / f"a_{t:04d}.jpg"
                cv2.imwrite(str(al_jpg), al_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                aligned_paths.append(str(al_jpg.resolve()))

            # 4) Fotorealistický 3D DQS pohled s HLADKÝM pixelovým texturováním a 3D stínováním (0 fazetek, 0 bílých okrajů!)
            if textured_dir is not None:
                studio = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
                gy0 = int(H * 0.80)
                for gy in range(gy0, H, 18):
                    cv2.line(studio, (0, gy), (W, gy), (40, 48, 62), 1, cv2.LINE_AA)
                for gx in range(0, W, 36):
                    cv2.line(studio, (gx, gy0), (gx, H), (40, 48, 62), 1, cv2.LINE_AA)

                # Průnik přesné masky postavy z videa a DQS meshe -> ostrý fotorealistický okraj bez bílého pozadí
                fg_clean = (gt_mask > 0).astype(np.uint8) if (gt_mask > 0).sum() > 200 else (mask > 0).astype(np.uint8)
                if smooth_shade is not None:
                    # Kde je DQS mesh, aplikuj hladké 3D Lambertovo stínování; jinde neutrální 0.92
                    sh = np.where(mask > 0, 0.72 + 0.36 * smooth_shade, 0.92)[..., None]
                else:
                    sh = np.ones((H, W, 1), dtype=np.float32)
                fg_lit = np.clip(src_img.astype(np.float32) * sh, 0, 255).astype(np.uint8)
                alpha = cv2.GaussianBlur(fg_clean.astype(np.float32), (3, 3), 0)[..., None]
                studio = np.clip(studio.astype(np.float32) * (1.0 - alpha) + fg_lit.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

                cv2.rectangle(studio, (0, 0), (W, 28), (18, 22, 30), -1)
                cv2.putText(studio, f"Photoreal DQS 3D | frame {f_num}{iou_txt}", (10, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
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
    }
    return overlay_paths, textured_paths, aligned_paths, outlines_2d, stats


def export_clip_preview(
    tpl: Template,
    clip: MotionClip,
    out_path: pathlib.Path | str,
    face_seq: list[dict] | None = None,
    gestures: list[dict] | None = None,
    label: str = "",
    arrays_npz: pathlib.Path | None = None,
    video_path: pathlib.Path | str | None = None,
    bone_shape: np.ndarray | None = None,
    girth_shape: np.ndarray | None = None,
) -> dict:
    """Vyexportuje 3D klouby, objemové kapsle těla, 2D konturu a volitelně video overlay do `ithaca-preview/1`."""
    T = clip.T
    kp_names = [k.name for k in tpl.keypoints]
    edges = skeleton_edges(tpl)

    # 1) Přesné 3D klouby + 3D kapsle těla (trup, hrudník, hlava, končetiny) ve světovém rámu
    km = KinematicModel(tpl)
    fk = km.fk_batch(clip.root_pos, clip.root_rot, clip.q, clip.height)
    pts_world = fk["K"]  # (T, N_kp, 3)

    R_c = fk["R"][:, km.cap_seg]
    O_c = fk["O"][:, km.cap_seg]
    Aw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_a * clip.height)
    Bw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_b * clip.height)
    R_cap = km.cap_r * clip.height  # (n_cap,)

    # 2) Volitelný render srovnání s reálným videem + 1:1 zarovnaný avatar + kontura (outline)
    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    aligned_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = [[] for _ in range(T)]
    render_stats: dict = {"iou": 0.0, "kp_err_px": 0.0, "frame_iou": [], "frame_kp_err": []}
    R_cw_seq: np.ndarray | None = None
    t_cw_seq: np.ndarray | None = None
    vp_resolved = pathlib.Path(video_path) if video_path else None
    if vp_resolved is None and arrays_npz is not None and arrays_npz.is_file():
        meta_dir = arrays_npz.parent.parent if arrays_npz.parent.name == "segments" else arrays_npz.parent
        v_found = _find_video_for_meta(meta_dir, meta_dir.name)
        if v_found:
            vp_resolved = pathlib.Path(v_found)

    if vp_resolved is not None and vp_resolved.is_file() and arrays_npz is not None and arrays_npz.is_file():
        from scipy.spatial.transform import Rotation

        with np.load(arrays_npz, allow_pickle=False) as d:
            files = set(d.files)
            if "cam_fx" in files and "cam_cx" in files and "cam_cy" in files:
                if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                    R_hw = Rotation.from_rotvec(np.asarray(d["head_rot_world"], float)).as_matrix()
                    R_hc = Rotation.from_rotvec(np.asarray(d["head_rot_cam"], float)).as_matrix()
                    R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)  # R_hc @ R_hw.T
                    t_hw = np.asarray(d["head_pos_world"], float)
                    t_hc = np.asarray(d["head_pos_cam"], float)
                    t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
                # Načtení uloženého tvaru těla (per-video `body/shapes/<video>.json` nebo `body/body_shape.json`)
                if bone_shape is None and girth_shape is None:
                    v_stem = vp_resolved.stem
                    for bs_p in [
                        pathlib.Path(out_path).parent / "body" / "shapes" / f"{v_stem}.json",
                        pathlib.Path(out_path).parent / "body" / "body_shape.json",
                    ]:
                        if bs_p.is_file():
                            try:
                                bs = json.loads(bs_p.read_text(encoding="utf-8"))
                                if bs.get("video") == v_stem or bs_p.parent.name == "shapes":
                                    bone_shape = np.asarray(bs["bone_vec"], dtype=np.float32)
                                    girth_shape = np.asarray(bs["girth_vec"], dtype=np.float32)
                                    break
                            except Exception:
                                pass
                from avatar_one.sdk.fit.body_shape import sanitize_body_shape
                bone_shape, girth_shape = sanitize_body_shape(bone_shape, girth_shape)
                dqs_V, dqs_F = _compute_dqs_mesh(clip, bone=bone_shape, girth=girth_shape)
                overlay_dir = pathlib.Path(out_path).parent / "overlay_frames"
                textured_dir = pathlib.Path(out_path).parent / "textured_frames"
                aligned_dir = pathlib.Path(out_path).parent / "aligned_frames"
                overlay_paths, textured_paths, aligned_paths, outlines_2d, render_stats = _render_video_overlays(
                    video_path=vp_resolved,
                    clip=clip,
                    Aw_world=Aw_world,
                    Bw_world=Bw_world,
                    R_cap=R_cap,
                    pts_world=pts_world,
                    edges=edges,
                    cam_fx=np.asarray(d["cam_fx"], float),
                    cam_fy=np.asarray(d["cam_fy"], float) if "cam_fy" in files else np.asarray(d["cam_fx"], float),
                    cam_cx=np.asarray(d["cam_cx"], float),
                    cam_cy=np.asarray(d["cam_cy"], float),
                    R_cw_seq=R_cw_seq,
                    t_cw_seq=t_cw_seq,
                    kp2d_det=np.asarray(d["kp2d_det"], float) if "kp2d_det" in files else None,
                    kp2d_score=np.asarray(d["kp2d_det_score"], float) if "kp2d_det_score" in files else None,
                    overlay_dir=overlay_dir,
                    textured_dir=textured_dir,
                    aligned_dir=aligned_dir,
                    dqs_V=dqs_V,
                    dqs_F=dqs_F,
                )

    # 3) Zarovnání 3D pohledu 1:1 se směrem a orientací kamery videa (doprava ve videu = doprava ve 3D!)
    # V OpenCV kameře je +X doprava, +Y dolů, +Z od kamery -> v 3D náhledu je +X doprava, +Y nahoru, +Z ke kameře.
    S_cv_to_gl = np.diag([1.0, -1.0, -1.0])
    if R_cw_seq is not None and len(R_cw_seq) > 0:
        M_view = S_cv_to_gl @ R_cw_seq[0]
    else:
        M_view = S_cv_to_gl @ np.diag([-1.0, -1.0, 1.0])  # diag(-1, +1, -1)

    # 3b) Pokud existuje zapečená UV textura celého 3D těla (`body_texture_uv.png`),
    # přepíšeme `textured_paths` 100 % NÁMI GENEROVANÝM 3D UV renderem tohoto pohybu
    # a vyexportujeme binární `preview_mesh.bin` (`ITHM` v1) pro real-time OpenGL render!
    body_uv_path = pathlib.Path(out_path).parent / "body_texture_uv.png"
    rig_p_uv = _find_base_rig()
    mesh_meta_file = ""
    if body_uv_path.is_file() and rig_p_uv is not None:
        try:
            import cv2
            from avatar_one.sdk.fit.texture.body_bake import (
                export_preview_mesh_bin,
                render_textured_dqs_sequence,
            )
            tex_bgr = cv2.imread(str(body_uv_path), cv2.IMREAD_COLOR)
            if tex_bgr is not None:
                # Načteme uložený tvar těla z `body_shape.json` (pokud není předán)
                b_sh, g_sh = bone_shape, girth_shape
                if b_sh is None and g_sh is None:
                    bs_p = pathlib.Path(out_path).parent / "body" / "body_shape.json"
                    if bs_p.is_file():
                        bs_d = json.loads(bs_p.read_text(encoding="utf-8"))
                        b_sh = np.asarray(bs_d["bone_vec"], dtype=np.float32)
                        g_sh = np.asarray(bs_d["girth_vec"], dtype=np.float32)
                from avatar_one.sdk.fit.body_shape import sanitize_body_shape
                b_sh, g_sh = sanitize_body_shape(b_sh, g_sh)
                textured_paths = render_textured_dqs_sequence(
                    rig_p_uv, tex_bgr, clip,
                    out_dir=pathlib.Path(out_path).parent / "textured_frames",
                    bone=b_sh, girth=g_sh, M_view=M_view,
                    label=label or clip.solver,
                )
                mesh_bin_p = pathlib.Path(out_path).parent / "preview_mesh.bin"
                export_preview_mesh_bin(
                    rig_p_uv, clip, mesh_bin_p,
                    texture_path=body_uv_path,
                    bone=b_sh, girth=g_sh, M_view=M_view,
                )
                mesh_meta_file = str(mesh_bin_p.with_suffix(".json").resolve())
        except Exception:
            pass

    pts_v = np.einsum("ij,tkj->tki", M_view, pts_world)
    Aw_v = np.einsum("ij,tcj->tci", M_view, Aw_world)
    Bw_v = np.einsum("ij,tcj->tci", M_view, Bw_world)

    # Vycentrování na střed klipu v (X, Z) a podlahu Y = 0 (zachová přesný směr a rozsah pohybu!)
    center_xz = pts_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(pts_v[:, :, 1]))
    offset = np.array([center_xz[0], min_y, center_xz[1]], dtype=float)
    pts = pts_v - offset[None, None, :]
    Aw = Aw_v - offset[None, None, :]
    Bw = Bw_v - offset[None, None, :]

    # 4) Kontakty chodidel (ukotvení na pásu) + horizontální rychlost kořene v pohledovém rámu (pro nekonečný pás!)
    dt = 1.0 / max(float(clip.fps), 1.0)
    root_v = np.einsum("ij,tj->ti", M_view, clip.root_pos)
    root_xz = root_v[:, [0, 2]]
    root_vel_xz = np.zeros((T, 2), dtype=float)
    if T > 1:
        root_vel_xz[:-1] = np.diff(root_xz, axis=0) / dt
        root_vel_xz[-1] = root_vel_xz[-2]

    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        c_feet = np.asarray(clip.contact_feet, dtype=bool)
    else:
        # Automatická detekce ukotvení levé/pravé nohy z výšky a rychlosti kotníků
        c_feet = np.zeros((T, 2), dtype=bool)
        for side_i, kname in enumerate(("ankle_l", "ankle_r")):
            if kname in kp_names:
                ki = kp_names.index(kname)
                foot_y = pts[:, ki, 1]
                y_low = foot_y < (float(np.percentile(foot_y, 20)) + 0.06)
                v_f = np.zeros(T, dtype=float)
                if T > 1:
                    v_f[:-1] = np.linalg.norm(np.diff(pts[:, ki, :], axis=0), axis=-1) / dt
                    v_f[-1] = v_f[-2]
                c_feet[:, side_i] = y_low & (v_f < 0.35)

    # 4b) Fyzikální diagnostika kvality fitu: Self-Collision Loss (kapsle) + Mapa chůze (stopy L/R na podlaze)
    from avatar_one.sdk.fit.physics_losses import (
        capsule_self_collision_np,
        extract_footprints_and_loss_np,
    )
    _, coll_stats = capsule_self_collision_np(pts, kp_names, height=float(clip.height))
    _, fp_list, foot_stats = extract_footprints_and_loss_np(
        pts, kp_names, contact_feet=c_feet, fps=float(clip.fps), horiz_axes=(0, 2), up_axis=1,
    )
    footprints_out = [
        {
            "frame": int(round(fp["t_mid"])),
            "foot": fp["side"],
            "side": fp["side"],
            "x": fp["x"],
            "z": fp["z"],
            "xz": [fp["x"], fp["z"]],
            "t_start": fp["t_start"],
            "t_end": fp["t_end"],
            "slip_mm": fp["slip_mm"],
        }
        for fp in fp_list
    ]
    footprint_err_mm = round(float(foot_stats["slip_mm"]) + float(foot_stats["linearity_mm"]), 1)

    frames_out = []
    for t in range(T):
        f_face = face_seq[t] if (face_seq is not None and t < len(face_seq)) else {
            "jaw_open": 0.0, "smile": 0.1, "brow_raise": 0.0, "blink": 0.0,
            "gaze_yaw": 0.0, "gaze_pitch": 0.0,
        }
        caps_t = [
            [
                round(float(Aw[t, c, 0]), 4), round(float(Aw[t, c, 1]), 4), round(float(Aw[t, c, 2]), 4),
                round(float(Bw[t, c, 0]), 4), round(float(Bw[t, c, 1]), 4), round(float(Bw[t, c, 2]), 4),
                round(float(R_cap[c]), 4),
            ]
            for c in range(len(R_cap))
        ]
        frame_obj: dict = {
            "frame": int(clip.frames[t]),
            "kp": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pts[t]],
            "capsules": caps_t,
            "contact_feet": [int(bool(c_feet[t, 0])), int(bool(c_feet[t, 1]))],
            "root_vel_xz": [round(float(root_vel_xz[t, 0]), 4), round(float(root_vel_xz[t, 1]), 4)],
            "face": {k: round(float(v), 4) for k, v in f_face.items()},
        }
        if t < len(overlay_paths) and overlay_paths[t]:
            frame_obj["overlay_image"] = overlay_paths[t]
        if t < len(aligned_paths) and aligned_paths[t]:
            frame_obj["aligned_avatar_image"] = aligned_paths[t]
        if t < len(textured_paths) and textured_paths[t]:
            frame_obj["textured_image"] = textured_paths[t]
        if t < len(render_stats.get("frame_iou", [])):
            frame_obj["iou_pct"] = render_stats["frame_iou"][t]
        if t < len(render_stats.get("frame_kp_err", [])):
            frame_obj["kp_err_px"] = render_stats["frame_kp_err"][t]
        if t < len(outlines_2d) and outlines_2d[t]:
            frame_obj["outline_2d"] = outlines_2d[t]
        frames_out.append(frame_obj)

    payload = {
        "format": PREVIEW_FORMAT,
        "label": label or clip.solver,
        "solver": clip.solver,
        "fps": float(clip.fps),
        "n_frames": int(T),
        "iou": render_stats.get("iou", 0.0),
        "iou_pct": round(100.0 * float(render_stats.get("iou", 0.0)), 1),
        "kp_err_px": render_stats.get("kp_err_px", 0.0),
        "collision_mm": round(float(coll_stats["max_pen_mm"]), 1),
        "collision_mean_mm": round(float(coll_stats["mean_pen_mm"]), 1),
        "worst_collision_pair": coll_stats["worst_pair"],
        "footprint_err_mm": footprint_err_mm,
        "foot_slip_mm": foot_stats["slip_mm"],
        "foot_linearity_mm": foot_stats["linearity_mm"],
        "walk_map_score": foot_stats["walk_map_score"],
        "footprints": footprints_out,
        "has_video_overlay": bool(any(overlay_paths)),
        "has_textured_preview": bool(any(textured_paths)),
        "mesh_meta_file": mesh_meta_file,
        "video_path": str(vp_resolved.resolve()) if (vp_resolved and vp_resolved.is_file()) else "",
        "keypoint_names": kp_names,
        "edges": edges,
        "frames": frames_out,
        "gestures": list(gestures or []),
    }
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def scan_available_clips(search_roots: list[pathlib.Path]) -> dict:
    """Najde dostupné reálné `.arrays.npz` klipy a odpovídající videa pro výběr v editoru."""
    seen: set[str] = set()
    clips: list[dict] = []

    for root in search_roots:
        if not root.exists():
            continue
        for npz_p in sorted(root.rglob("*.arrays.npz")):
            rp = str(npz_p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            seg_name = npz_p.name.replace(".arrays.npz", "")
            video_name = npz_p.parent.parent.name if npz_p.parent.name == "segments" else npz_p.parent.name
            meta_dir = npz_p.parent.parent if npz_p.parent.name == "segments" else npz_p.parent
            video_path = _find_video_for_meta(meta_dir, video_name, extra_root=root)

            n_frames = 0
            has_head = False
            locomotion_m = 0.0
            head_yaw_span_deg = 0.0
            has_q_fit = False
            try:
                with np.load(npz_p, allow_pickle=False) as d:
                    files = set(d.files)
                    has_q_fit = "q_fit" in files
                    key = "q_fit" if has_q_fit else ("q_track" if "q_track" in files else None)
                    if key:
                        n_frames = int(d[key].shape[0])
                    has_head = "head_pos_cam" in files
                    rp_k = "root_pos_fit" if "root_pos_fit" in files else ("root_pos" if "root_pos" in files else None)
                    if rp_k and len(d[rp_k]) > 1:
                        rp_arr = np.asarray(d[rp_k], float)
                        locomotion_m = float(np.linalg.norm(rp_arr[-1, [0, 2]] - rp_arr[0, [0, 2]]))
                    if "head_rot_cam" in files and len(d["head_rot_cam"]) > 1:
                        hrc = np.asarray(d["head_rot_cam"], float)
                        head_yaw_span_deg = float(np.degrees(np.ptp(hrc[:, 1])))
            except Exception:
                continue

            # Automatická klasifikace segmentu podle povahy pro 5-krokový editor
            if has_head and head_yaw_span_deg >= 35.0 and locomotion_m < 0.75:
                category = "face_head"
                rec = ["fit-head", "face-mimic"]
            elif locomotion_m >= 0.35 or n_frames >= 70:
                category = "body_motion"
                rec = ["fit-motion", "train-nn", "treadmill"]
            else:
                category = "gesture"
                rec = ["fit-body", "gestures"]

            score = 35
            if n_frames >= 30:
                score += 20
            if has_q_fit:
                score += 20
            if has_head:
                score += 15
            if video_path:
                score += 10

            clips.append({
                "id": f"{video_name}/{seg_name}",
                "video": video_name,
                "segment": seg_name,
                "frames": n_frames,
                "category": category,
                "quality_score": min(100, score),
                "locomotion_m": round(locomotion_m, 3),
                "head_yaw_span_deg": round(head_yaw_span_deg, 1),
                "recommended_for": rec,
                "has_head_pose": has_head,
                "arrays_path": rp,
                "meta_dir": str(meta_dir.resolve()),
                "video_path": video_path,
            })

    return {
        "format": CLIP_INDEX_FORMAT,
        "count": len(clips),
        "clips": clips,
    }
