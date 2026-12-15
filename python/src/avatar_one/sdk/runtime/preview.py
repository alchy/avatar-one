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
    max_width: int = 640,
) -> tuple[list[str], list[str], list[list[list[float]]]]:
    """Vyrenderuje srovnávací snímky videa (outline + kostra) a 3D model s texturou z videa."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [], [[] for _ in range(clip.T)]

    overlay_dir.mkdir(parents=True, exist_ok=True)
    for old in overlay_dir.glob("f_*.jpg"):
        old.unlink(missing_ok=True)
    if textured_dir is not None:
        textured_dir.mkdir(parents=True, exist_ok=True)
        for old in textured_dir.glob("t_*.jpg"):
            old.unlink(missing_ok=True)

    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = []
    try:
        for t in range(clip.T):
            f_num = int(clip.frames[t])
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                overlay_paths.append("")
                textured_paths.append("")
                outlines_2d.append([])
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

            # 1) Maska 3D kapslí těla -> čistá kontura (outline) pohybu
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

            # Průhledná výplň siluety 3D těla + ostrá tyrkysová kontura (outline)
            tint = img.copy()
            tint[mask > 0] = (tint[mask > 0].astype(np.float32) * 0.76 + np.array([220, 180, 30], np.float32) * 0.24).astype(np.uint8)
            img = tint

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (220, 175, 0), 2, lineType=cv2.LINE_AA)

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

            err_txt = f" | kp err {np.median(err_px_list):.1f} px" if err_px_list else ""
            cv2.rectangle(img, (0, 0), (W, 28), (22, 26, 34), -1)
            cv2.putText(img, f"frame {f_num} ({clip.solver}){err_txt}", (10, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 246, 255), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, H - 22), (W, H), (22, 26, 34), -1)
            cv2.putText(img, "cyan=3D outline  green=3D skeleton  red=2D det", (10, H - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

            out_jpg = overlay_dir / f"f_{t:04d}.jpg"
            cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            overlay_paths.append(str(out_jpg.resolve()))

            # 4) Fotorealistický 3D model s texturou na čistém studiovém pozadí (bez bílého hala!)
            if textured_dir is not None:
                studio = np.full((H, W, 3), (24, 28, 36), dtype=np.uint8)
                # Studiová podlahová mřížka s perspektivou v dolní části
                gy0 = int(H * 0.80)
                for gy in range(gy0, H, 18):
                    cv2.line(studio, (0, gy), (W, gy), (42, 50, 64), 1, cv2.LINE_AA)
                for gx in range(0, W, 36):
                    cv2.line(studio, (gx, gy0), (gx, H), (42, 50, 64), 1, cv2.LINE_AA)

                # Čistá maska popředí (odstranění bílého/jednolitého pozadí uvnitř 3D kapslí -> žádné bílé halo!)
                bg_corners = np.concatenate([
                    src_img[:12, :12].reshape(-1, 3),
                    src_img[:12, -12:].reshape(-1, 3),
                    src_img[-12:, :12].reshape(-1, 3),
                    src_img[-12:, -12:].reshape(-1, 3),
                ], axis=0).astype(np.float32)
                bg_med = np.median(bg_corners, axis=0)
                bg_std = float(np.std(bg_corners))
                fg_mask = (mask > 0).astype(np.uint8)
                if bg_std < 18.0:
                    # Jednolité studiové pozadí (např. bílé v 101/100/102) -> přesný ořez na pixel
                    diff_bg = np.linalg.norm(src_img.astype(np.float32) - bg_med[None, None, :], axis=-1)
                    fg_clean = ((diff_bg > 22.0) & (mask > 0)).astype(np.uint8) * 255
                    # Uzavření drobných děr uvnitř oblečení/odlesků
                    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, k_cl)
                    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                    if int((fg_clean > 0).sum()) > int((mask > 0).sum() * 0.25):
                        fg_mask = (fg_clean > 0).astype(np.uint8)

                # Jemný stín pod chodidly + měkký okraj bez halo
                dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
                dmax = max(float(dist.max()), 1.0)
                shade = np.clip(0.78 + 0.28 * np.sqrt(dist / dmax), 0.72, 1.06)[..., None]
                tex_fg = np.clip(src_img.astype(np.float32) * shade, 0, 255).astype(np.uint8)
                alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (3, 3), 0)[..., None]
                studio = np.clip(studio.astype(np.float32) * (1.0 - alpha) + tex_fg.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

                cv2.rectangle(studio, (0, 0), (W, 28), (18, 22, 30), -1)
                cv2.putText(studio, f"Photoreal 3D View | frame {f_num} ({clip.solver})", (10, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
                out_tex = textured_dir / f"t_{t:04d}.jpg"
                cv2.imwrite(str(out_tex), studio, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                textured_paths.append(str(out_tex.resolve()))
            else:
                textured_paths.append("")
    finally:
        cap.release()
    return overlay_paths, textured_paths, outlines_2d


def export_clip_preview(
    tpl: Template,
    clip: MotionClip,
    out_path: pathlib.Path | str,
    face_seq: list[dict] | None = None,
    gestures: list[dict] | None = None,
    label: str = "",
    arrays_npz: pathlib.Path | None = None,
    video_path: pathlib.Path | str | None = None,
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

    # 2) Volitelný render srovnání s reálným videem + kontura (outline) + 3D model s texturou
    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = [[] for _ in range(T)]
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
                R_cw_seq, t_cw_seq = None, None
                if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                    R_hw = Rotation.from_rotvec(np.asarray(d["head_rot_world"], float)).as_matrix()
                    R_hc = Rotation.from_rotvec(np.asarray(d["head_rot_cam"], float)).as_matrix()
                    R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)  # R_hc @ R_hw.T
                    t_hw = np.asarray(d["head_pos_world"], float)
                    t_hc = np.asarray(d["head_pos_cam"], float)
                    t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
                overlay_dir = pathlib.Path(out_path).parent / "overlay_frames"
                textured_dir = pathlib.Path(out_path).parent / "textured_frames"
                overlay_paths, textured_paths, outlines_2d = _render_video_overlays(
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
                )

    # 3) Vycentrování pro 3D náhled (počáteční XZ -> 0, podlaha Y -> 0)
    center_xz = pts_world[0, :, [0, 2]].mean(axis=0)
    min_y = float(np.nanmin(pts_world[:, :, 1]))
    offset = np.array([center_xz[0], min_y, center_xz[1]], dtype=float)
    pts = pts_world - offset[None, None, :]
    Aw = Aw_world - offset[None, None, :]
    Bw = Bw_world - offset[None, None, :]

    # 4) Kontakty chodidel (ukotvení na pásu) + horizontální rychlost kořene (pro nekonečný pás s mřížkou)
    dt = 1.0 / max(float(clip.fps), 1.0)
    root_xz = clip.root_pos[:, [0, 2]]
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
        if t < len(textured_paths) and textured_paths[t]:
            frame_obj["textured_image"] = textured_paths[t]
        if t < len(outlines_2d) and outlines_2d[t]:
            frame_obj["outline_2d"] = outlines_2d[t]
        frames_out.append(frame_obj)

    payload = {
        "format": PREVIEW_FORMAT,
        "label": label or clip.solver,
        "solver": clip.solver,
        "fps": float(clip.fps),
        "n_frames": int(T),
        "has_video_overlay": bool(any(overlay_paths)),
        "has_textured_preview": bool(any(textured_paths)),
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
