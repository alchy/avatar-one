"""Orchestrace exportu `ithaca-preview/1` JSON, binárního `ITHM` v1 meshe a registrace fitu."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.contracts import PREVIEW_FORMAT
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.runtime.preview_stages.assets_hash import (
    _find_body_rig,
    _find_video_for_meta,
    compute_pipeline_fingerprint,
    prune_preview_cache,
    resolve_body_shape,
)
from avatar_one.sdk.runtime.preview_stages.diagnostics import (
    _compute_adaptive_joint_splines,
    _compute_posture_and_fit_id,
    _register_fit_in_index,
    _resolve_contacts_and_footprints,
)
from avatar_one.sdk.runtime.preview_stages.render_2d3d import (
    _compute_dqs_mesh,
    _render_video_overlays,
    _yaw_only_view_matrix,
    skeleton_edges,
)


def _build_frames_payload(
    clip: MotionClip,
    pts: np.ndarray,
    Aw: np.ndarray,
    Bw: np.ndarray,
    R_cap: np.ndarray,
    c_feet: np.ndarray,
    root_vel_xz: np.ndarray,
    face_seq: list[dict] | None,
    overlay_paths: list[str],
    aligned_paths: list[str],
    textured_paths: list[str],
    outlines_2d: list[list[list[float]]],
    render_stats: dict,
) -> list[dict]:
    """Sestaví pole snímků `frames` pro `ithaca-preview/1`."""
    frames_out: list[dict] = []
    for t in range(clip.T):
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
    return frames_out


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
    head_bank_dir: pathlib.Path | str | None = None,
) -> dict:
    """Vyexportuje 3D klouby, objemové kapsle těla, 2D konturu a volitelně video overlay do `ithaca-preview/1`."""
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T = clip.T
    kp_names = [k.name for k in tpl.keypoints]
    edges = skeleton_edges(tpl)

    vp_resolved = pathlib.Path(video_path) if video_path else None
    if vp_resolved is None and arrays_npz is not None and arrays_npz.is_file():
        meta_dir = arrays_npz.parent.parent if arrays_npz.parent.name == "segments" else arrays_npz.parent
        v_found = _find_video_for_meta(meta_dir, meta_dir.name)
        if v_found:
            vp_resolved = pathlib.Path(v_found)

    from avatar_one.sdk.body.constants import sanitize_body_shape

    if bone_shape is None and girth_shape is None and isinstance(clip.meta, dict) and "fitnet_shape" in clip.meta:
        fs = clip.meta["fitnet_shape"]
        if isinstance(fs, dict) and "bone_vec" in fs and "girth_vec" in fs:
            bone_shape = np.asarray(fs["bone_vec"], dtype=np.float32)
            girth_shape = np.asarray(fs["girth_vec"], dtype=np.float32)
    if bone_shape is None and girth_shape is None:
        v_stem_init = vp_resolved.stem if vp_resolved is not None else (
            (arrays_npz.parent.parent.name if arrays_npz.parent.name == "segments" else arrays_npz.parent.name)
            if arrays_npz is not None else None
        )
        bone_shape, girth_shape, _ = resolve_body_shape(
            base_dir=out_path.parent,
            video_stem=v_stem_init,
            strict_video=bool(v_stem_init),
        )
    bone_shape, girth_shape = sanitize_body_shape(bone_shape, girth_shape)

    km = KinematicModel(tpl)
    fk = km.fk_batch(clip.root_pos, clip.root_rot, clip.q, clip.height, bone=bone_shape)
    pts_world = fk["K"]

    R_c = fk["R"][:, km.cap_seg]
    O_c = fk["O"][:, km.cap_seg]
    Aw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_a * clip.height)
    Bw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_b * clip.height)
    R_cap = km.cap_r * clip.height

    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    aligned_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = [[] for _ in range(T)]
    render_stats: dict = {"iou": 0.0, "kp_err_px": 0.0, "frame_iou": [], "frame_kp_err": []}
    R_cw_seq: np.ndarray | None = None
    t_cw_seq: np.ndarray | None = None

    if vp_resolved is not None and vp_resolved.is_file() and arrays_npz is not None and arrays_npz.is_file():
        from scipy.spatial.transform import Rotation

        with np.load(arrays_npz, allow_pickle=False) as d:
            files = set(d.files)
            if "cam_fx" in files and "cam_cx" in files and "cam_cy" in files:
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
                dqs_res = _compute_dqs_mesh(clip, bone=bone_shape, girth=girth_shape, return_eyes=True)
                if len(dqs_res) == 3:
                    dqs_V, dqs_F, eyes_3d_world = dqs_res
                else:
                    dqs_V, dqs_F = dqs_res
                    eyes_3d_world = None
                parent_dir = pathlib.Path(out_path).parent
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
                    overlay_dir=parent_dir / "overlay_frames",
                    textured_dir=parent_dir / "textured_frames",
                    aligned_dir=parent_dir / "aligned_frames",
                    dqs_V=dqs_V,
                    dqs_F=dqs_F,
                    kp_names=kp_names,
                    eyes_3d_world=eyes_3d_world,
                )

    M_view = _yaw_only_view_matrix(R_cw_seq[0] if (R_cw_seq is not None and len(R_cw_seq) > 0) else None)

    out_dir_p = pathlib.Path(out_path).parent
    body_uv_path = out_dir_p / "body_texture_uv.png"
    if not body_uv_path.is_file():
        editor_root = out_dir_p.parent.parent if out_dir_p.parent.name == "cache" else out_dir_p
        for cand_uv in (
            editor_root / "body_texture_uv.png",
            editor_root / "avatars" / "avatar_101.png",
            editor_root / "avatars" / "avatar_100.png",
        ):
            if cand_uv.is_file():
                body_uv_path = cand_uv
                break

    rig_p_uv = _find_body_rig()
    mesh_meta_file = ""
    if rig_p_uv is not None:
        try:
            import cv2

            from avatar_one.sdk.fit.body_shape import sanitize_body_shape
            from avatar_one.sdk.fit.texture.body_bake import (
                export_preview_mesh_bin,
                render_textured_dqs_sequence,
            )

            b_sh, g_sh = bone_shape, girth_shape
            if b_sh is None and g_sh is None:
                v_stem_uv = vp_resolved.stem if vp_resolved is not None else (
                    (arrays_npz.parent.parent.name if arrays_npz.parent.name == "segments" else arrays_npz.parent.name)
                    if arrays_npz is not None else None
                )
                b_sh, g_sh, _ = resolve_body_shape(
                    base_dir=out_dir_p,
                    video_stem=v_stem_uv,
                    strict_video=bool(v_stem_uv),
                )
            b_sh, g_sh = sanitize_body_shape(b_sh, g_sh)
            if body_uv_path.is_file():
                tex_bgr = cv2.imread(str(body_uv_path), cv2.IMREAD_COLOR)
                if tex_bgr is not None:
                    textured_paths = render_textured_dqs_sequence(
                        rig_p_uv, tex_bgr, clip,
                        out_dir=out_dir_p / "textured_frames",
                        bone=b_sh, girth=g_sh, M_view=M_view,
                        label=label or clip.solver,
                    )
            target_head_ratio = None
            try:
                from avatar_one.sdk.head import estimate_head_ratio_from_masks

                target_head_ratio = estimate_head_ratio_from_masks(render_stats.get("gt_masks"))
            except Exception:
                target_head_ratio = None

            mesh_bin_p = out_dir_p / "preview_mesh.bin"
            export_preview_mesh_bin(
                rig_p_uv, clip, mesh_bin_p,
                texture_path=body_uv_path if body_uv_path.is_file() else None,
                bone=b_sh, girth=g_sh, M_view=M_view,
                head_bank_dir=head_bank_dir,
                target_head_to_stature=target_head_ratio,
                arrays_path=arrays_npz,
            )
            mesh_meta_file = str(mesh_bin_p.with_suffix(".json").resolve())
        except Exception:
            pass

    pts_v = np.einsum("ij,tkj->tki", M_view, pts_world)
    Aw_v = np.einsum("ij,tcj->tci", M_view, Aw_world)
    Bw_v = np.einsum("ij,tcj->tci", M_view, Bw_world)

    center_xz = pts_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(pts_v[:, :, 1]))
    offset = np.array([center_xz[0], min_y, center_xz[1]], dtype=float)
    pts = pts_v - offset[None, None, :]
    Aw = Aw_v - offset[None, None, :]
    Bw = Bw_v - offset[None, None, :]

    root_vel_xz, c_feet, coll_stats, footprints_out, foot_stats, footprint_err_mm = (
        _resolve_contacts_and_footprints(clip, pts, kp_names, M_view)
    )
    frames_out = _build_frames_payload(
        clip, pts, Aw, Bw, R_cap, c_feet, root_vel_xz, face_seq,
        overlay_paths, aligned_paths, textured_paths, outlines_2d, render_stats,
    )
    joint_splines_out, w_still_fl_diag = _compute_adaptive_joint_splines(
        clip, pts, kp_names, render_stats, M_view, offset,
    )
    diagnostics_3d, fit_id = _compute_posture_and_fit_id(
        tpl, clip, pts, kp_names, w_still_fl_diag, vp_resolved, arrays_npz, label,
    )

    payload = {
        "format": PREVIEW_FORMAT,
        "fit_id": fit_id,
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
        "diagnostics_3d": diagnostics_3d,
        "footprints": footprints_out,
        "joint_splines": joint_splines_out,
        "has_video_overlay": bool(any(overlay_paths)),
        "has_textured_preview": bool(any(textured_paths)),
        "mesh_meta_file": mesh_meta_file,
        "pipeline_hash": compute_pipeline_fingerprint(),
        "video_path": str(vp_resolved.resolve()) if (vp_resolved and vp_resolved.is_file()) else "",
        "keypoint_names": kp_names,
        "edges": edges,
        "frames": frames_out,
        "gestures": list(gestures or []),
    }
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_suffix(p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(p)

    _register_fit_in_index(p, fit_id, label, clip.solver, T, payload, mesh_meta_file)
    if p.parent.parent.name == "cache":
        prune_preview_cache(p.parent.parent, keep_dir=p.parent)
    return payload
