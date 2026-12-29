"""Fyzikální diagnostika, stopy chůze, adaptivní 3D spline kloubů a registrace fitů."""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib

import numpy as np

_LOG = logging.getLogger(__name__)

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template


def _resolve_contacts_and_footprints(
    clip: MotionClip,
    pts: np.ndarray,
    kp_names: list[str],
    M_view: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict, list[dict], dict, float]:
    """Vypočte rychlost kořene v XZ, kontakty chodidel, kolize kapslí a mapu stop chůze."""
    from avatar_one.sdk.physics.losses import (
        capsule_self_collision_np,
        extract_footprints_and_loss_np,
    )

    T = clip.T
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
    return root_vel_xz, c_feet, coll_stats, footprints_out, foot_stats, footprint_err_mm


def _compute_adaptive_joint_splines(
    clip: MotionClip,
    pts: np.ndarray,
    kp_names: list[str],
    render_stats: dict,
    M_view: np.ndarray,
    offset: np.ndarray,
) -> tuple[list[dict], np.ndarray | None]:
    """Sestaví 3D adaptivní vyhlazovací spline křivky kloubů a těžiště na podlaze."""
    T = clip.T
    if T < 4:
        return [], None

    joint_splines_out: list[dict] = []
    w_still_fl_diag: np.ndarray | None = None
    try:
        from avatar_one.sdk.fit.physics_refine import fit_adaptive_3d_joint_splines
        from avatar_one.sdk.physics.losses import (
            compute_grid_pixel_flow_stillness,
            compute_joint_silhouette_dynamics,
        )

        gt_masks = render_stats.get("gt_masks") or []
        uv_kp_s = render_stats.get("uv_kp_scaled") or []
        vid_grays = render_stats.get("grays") or []
        w_still_fl = np.zeros((T, len(kp_names)), dtype=np.float32)
        if len(gt_masks) == T and len(uv_kp_s) == T:
            uv_arr = np.stack(uv_kp_s, axis=0)
            sil_change, smooth_strength, lam_tk, a_max_tk = compute_joint_silhouette_dynamics(
                gt_masks,
                uv_arr,
                grays=vid_grays if len(vid_grays) == T else None,
                ref_change=0.12,
                lam_min=0.04,
                lam_max=22.0,
            )
            if len(vid_grays) == T:
                _, w_still_fl = compute_grid_pixel_flow_stillness(
                    vid_grays, uv_arr, silhouette_masks=gt_masks,
                )
                w_still_fl_diag = w_still_fl
                smooth_strength = np.maximum(smooth_strength, w_still_fl)
                lam_tk = np.maximum(lam_tk, 0.5 + 65.0 * (w_still_fl ** 2)).astype(np.float32)
                a_max_tk = np.minimum(a_max_tk, 0.15 + 14.0 * (1.0 - w_still_fl)).astype(np.float32)
        else:
            vel = np.zeros((T, len(kp_names)), dtype=np.float32)
            dv = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * float(clip.fps)
            vel[0], vel[-1] = dv[0], dv[-1]
            vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
            sil_change = np.clip(vel / 1.5, 0.0, 1.0).astype(np.float32)
            smooth_strength = (1.0 / (1.0 + (vel / 0.45) ** 2)).astype(np.float32)
            lam_tk = (0.04 * np.power(22.0 / 0.04, smooth_strength)).astype(np.float32)
            a_max_tk = (0.65 + 18.0 * sil_change).astype(np.float32)

        spline_joint_names = (
            "head_top", "wrist_l", "wrist_r", "elbow_l", "elbow_r",
            "ankle_l", "ankle_r", "knee_l", "knee_r", "hip_l", "hip_r",
        )
        t_split = int(clip.meta.get("orig_frames", T)) if clip.meta.get("orig_and_mirror") else T
        segs = [(0, t_split, ""), (t_split, T, "_mirror")] if (0 < t_split < T) else [(0, T, "")]
        for s0, s1, suf in segs:
            if (s1 - s0) < 2:
                continue
            P_seg_sm = fit_adaptive_3d_joint_splines(
                pts[s0:s1], lam_tk[s0:s1], a_max_tk=a_max_tk[s0:s1], fps=float(clip.fps), irls_iters=3,
            )
            for jn in spline_joint_names:
                if jn not in kp_names:
                    continue
                ji = kp_names.index(jn)
                P_sm = P_seg_sm[:, ji, :]
                n_seg = len(P_sm)
                vc = np.zeros(n_seg, dtype=np.float32)
                if n_seg >= 3:
                    acc_mps2 = np.linalg.norm(P_sm[2:] - 2.0 * P_sm[1:-1] + P_sm[:-2], axis=-1) * (float(clip.fps) ** 2)
                    ws_seg = w_still_fl[s0:s1, ji][1:-1]
                    thr_seg = 4.5 - 3.3 * ws_seg
                    vc[1:-1] = np.clip((acc_mps2 - thr_seg) / (6.5 - 3.5 * ws_seg), 0.0, 1.0)
                    vc[0] = vc[1] * 0.5
                    vc[-1] = vc[-2] * 0.5
                joint_splines_out.append({
                    "name": jn + suf,
                    "mean_smooth": round(float(smooth_strength[s0:s1, ji].mean()), 3),
                    "mean_sil_change": round(float(sil_change[s0:s1, ji].mean()), 3),
                    "smooth_strength": [round(float(s), 3) for s in smooth_strength[s0:s1, ji]],
                    "vel_change": [round(float(v), 3) for v in vc],
                    "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in P_sm],
                })

        com_sp_raw = clip.meta.get("com_floor_spline_xz") if isinstance(clip.meta, dict) else None
        if com_sp_raw is not None and len(com_sp_raw) >= 2:
            com_xz_arr = np.asarray(com_sp_raw, dtype=np.float64)
            com_w = np.stack([com_xz_arr[:, 0], np.zeros(len(com_xz_arr)), com_xz_arr[:, 1]], axis=-1)
            com_v = np.einsum("ij,tj->ti", M_view, com_w)
            com_v[:, 0] -= offset[0]
            com_v[:, 1] = 0.015
            com_v[:, 2] -= offset[2]
            joint_splines_out.append({
                "name": "com_floor_spline",
                "mean_smooth": 1.0,
                "mean_sil_change": 0.0,
                "smooth_strength": [1.0] * len(com_v),
                "vel_change": [0.0] * len(com_v),
                "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in com_v],
            })
    except Exception as exc:
        _LOG.warning("Adaptive joint spline computation failed: %s", exc)
        return [], None
    return joint_splines_out, w_still_fl_diag


def _compute_posture_and_fit_id(
    tpl: Template,
    clip: MotionClip,
    pts: np.ndarray,
    kp_names: list[str],
    w_still_fl_diag: np.ndarray | None,
    vp_resolved: pathlib.Path | None,
    arrays_npz: pathlib.Path | None,
    label: str,
) -> tuple[dict, str]:
    """Vypočte 3D diagnostické metriky postoje a deterministické `fit_id`."""
    from avatar_one.sdk.physics.losses import compute_3d_posture_diagnostics

    T = clip.T
    diagnostics_3d = compute_3d_posture_diagnostics(
        pts, clip.q, kp_names, [d.name for d in tpl.dofs],
        w_still_fl=w_still_fl_diag, fps=float(clip.fps),
    )
    h_obj = hashlib.sha1()
    h_obj.update(np.asarray(clip.q, dtype=np.float32).tobytes())
    h_obj.update(np.asarray(clip.root_pos, dtype=np.float32).tobytes())
    h_obj.update(f"{T}:{clip.solver}".encode("utf-8"))
    fit_hash = h_obj.hexdigest()[:6]
    vid_tag = vp_resolved.stem if vp_resolved is not None else (
        (arrays_npz.parent.parent.name if arrays_npz.parent.name == "segments" else arrays_npz.parent.name)
        if arrays_npz is not None else "clip"
    )
    seg_tag = arrays_npz.name.replace(".arrays.npz", "") if arrays_npz is not None else (label or "demo")
    solver_tag = str(clip.solver).replace("/", "")
    fit_id = f"{vid_tag}/{seg_tag}@{solver_tag}#{fit_hash}"
    return diagnostics_3d, fit_id


def _register_fit_in_index(
    out_p: pathlib.Path,
    fit_id: str,
    label: str,
    solver: str,
    n_frames: int,
    payload: dict,
    mesh_meta_file: str,
) -> None:
    """Atomicky zaregistruje vyexportovaný náhled do `fits_index.json`."""
    try:
        editor_root = out_p.parent.parent.parent if out_p.parent.parent.name == "cache" else out_p.parent
        idx_p = editor_root / "fits_index.json"
        if idx_p.is_file():
            reg = json.loads(idx_p.read_text(encoding="utf-8"))
        else:
            reg = {"format": "ithaca-fits-index/1", "fits": []}
        fits_list = [
            f for f in reg.get("fits", [])
            if isinstance(f, dict) and f.get("preview_path") != str(out_p.resolve())
        ]
        fits_list.insert(0, {
            "fit_id": fit_id,
            "label": str(label or solver),
            "solver": str(solver),
            "frames": int(n_frames),
            "iou_pct": payload["iou_pct"],
            "kp_err_px": payload["kp_err_px"],
            "has_video_overlay": payload["has_video_overlay"],
            "preview_path": str(out_p.resolve()),
            "mesh_meta_file": mesh_meta_file,
        })
        reg["fits"] = fits_list[:64]
        tmp_idx = idx_p.with_suffix(".json.tmp")
        tmp_idx.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_idx.replace(idx_p)
    except Exception as exc:
        _LOG.warning("Failed to register fit in fits_index.json: %s", exc)
