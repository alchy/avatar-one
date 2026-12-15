"""Export reálných 3D trajektorií kostry + mimiky (`ithaca-preview/1`) a skenování klipů pro C++ editor `avatar-one-gui`."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template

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


def export_clip_preview(
    tpl: Template,
    clip: MotionClip,
    out_path: pathlib.Path | str,
    face_seq: list[dict] | None = None,
    gestures: list[dict] | None = None,
    label: str = "",
) -> dict:
    """Vyexportuje 3D pozice kloubů `(T, N_kp, 3)` + mimiku do `ithaca-preview/1` JSON pro 3D přehrávač v C++ GUI."""
    T = clip.T
    kp_names = [k.name for k in tpl.keypoints]
    pts = np.stack([
        keypoint_positions(tpl, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))
        for t in range(T)
    ], axis=0)  # (T, N_kp, 3)

    # Vycentrujeme počáteční (X, Z) na 0 a minimální Y na 0 (postava stojí na podlaze uprostřed 3D náhledu)
    center_xz = pts[0, :, [0, 2]].mean(axis=0)
    min_y = float(np.nanmin(pts[:, :, 1]))
    pts[:, :, 0] -= center_xz[0]
    pts[:, :, 2] -= center_xz[1]
    pts[:, :, 1] -= min_y

    frames_out = []
    for t in range(T):
        f_face = face_seq[t] if (face_seq is not None and t < len(face_seq)) else {
            "jaw_open": 0.0, "smile": 0.1, "brow_raise": 0.0, "blink": 0.0,
            "gaze_yaw": 0.0, "gaze_pitch": 0.0,
        }
        frames_out.append({
            "frame": int(clip.frames[t]),
            "kp": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pts[t]],
            "face": {k: round(float(v), 4) for k, v in f_face.items()},
        })

    payload = {
        "format": PREVIEW_FORMAT,
        "label": label or clip.solver,
        "solver": clip.solver,
        "fps": float(clip.fps),
        "n_frames": int(T),
        "keypoint_names": kp_names,
        "edges": skeleton_edges(tpl),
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
            # Odhad jména videa ze struktury meta/<video>/segments/<seg>.arrays.npz
            seg_name = npz_p.name.replace(".arrays.npz", "")
            video_name = npz_p.parent.parent.name if npz_p.parent.name == "segments" else npz_p.parent.name
            meta_dir = npz_p.parent.parent if npz_p.parent.name == "segments" else npz_p.parent

            # Zkusíme najít video v okolí (data/input/<video>.* nebo meta_dir/../../../input/<video>.*)
            video_path = ""
            for cand_dir in [meta_dir.parent.parent.parent / "input", meta_dir.parent.parent / "input", root / "input"]:
                if cand_dir.is_dir():
                    for ext in (".mp4", ".mov", ".MP4", ".MOV", ".mkv"):
                        vp = cand_dir / f"{video_name}{ext}"
                        if vp.is_file():
                            video_path = str(vp.resolve())
                            break
                if video_path:
                    break

            n_frames = 0
            has_head = False
            try:
                with np.load(npz_p, allow_pickle=False) as d:
                    files = set(d.files)
                    key = "q_fit" if "q_fit" in files else ("q_track" if "q_track" in files else None)
                    if key:
                        n_frames = int(d[key].shape[0])
                    has_head = "head_pos_cam" in files
            except Exception:
                continue

            clips.append({
                "id": f"{video_name}/{seg_name}",
                "video": video_name,
                "segment": seg_name,
                "frames": n_frames,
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
