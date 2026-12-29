"""Typovaná služba L5 `motion-metrics` pro objektivní vyhodnocení kvality pohybu a siluety."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT, find_video_for_meta
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MotionMetricsConfig:
    """Konfigurace objektivního vyhodnocení kvality pohybu a 2D siluet (`ithaca-motion-metrics/1`)."""

    arrays: pathlib.Path | str | None = None
    ckpt: pathlib.Path | str | None = None
    refine_steps: int = 35
    silhouette_steps: int = 0
    existing: bool = False
    mode: str = "infer"
    video: pathlib.Path | str | None = None
    no_masks: bool = False
    out: pathlib.Path | str | None = None
    threads: int = 2
    repo: pathlib.Path = REPO_ROOT


def _load_cached_gt_masks_for_clip(
    video_stem: str,
    frames,
    kp2d_det,
    kp2d_score,
) -> tuple[dict[int, Any] | None, float]:
    """Načte předpočítané masky ze stávající keše pouze pro čtení (bez zápisu do `data/`)."""
    import numpy as np
    from avatar_one.sdk.perception.masks import filter_disconnected_by_pose, find_mask_cache

    mp = find_mask_cache(video_stem)
    if mp is None or not mp.is_file():
        return None, 1.0
    try:
        with np.load(mp, allow_pickle=False) as mz:
            fr_m = mz["frame"].astype(int) if "frame" in mz.files else np.arange(len(mz["mask"]), dtype=int)
            m_arr = mz["mask"]
            sc = float(mz["scale"]) if "scale" in mz.files else 1.0
            op = mp.with_name("outline.npz")
            if op.is_file():
                with np.load(op, allow_pickle=True) as oz:
                    om = oz["mask"]
                    if len(om) >= len(m_arr):
                        om_sub = om[: len(m_arr)]
                        rm_cov = float(m_arr.mean())
                        om_cov = float(om_sub.mean())
                        mode = str(oz["mode"].item()) if "mode" in oz.files else ""
                        lo_r = 0.20 if mode in ("temporal", "stabilized", "repair") else 0.50
                        hi_r = 1.65 if mode == "repair" else 1.50
                        if 0.008 <= om_cov < 0.45 and (rm_cov <= 1e-6 or lo_r * rm_cov <= om_cov <= hi_r * rm_cov):
                            m_arr = om_sub
            ix_m = {int(f): i for i, f in enumerate(fr_m)}
            out: dict[int, np.ndarray] = {}
            for ti, fi in enumerate(frames):
                fi_i = int(fi)
                if fi_i not in ix_m:
                    continue
                mf = np.asarray(m_arr[ix_m[fi_i]]) > 0
                if kp2d_det is not None and ti < len(kp2d_det):
                    sc_t = kp2d_score[ti] if (kp2d_score is not None and ti < len(kp2d_score)) else None
                    mf = filter_disconnected_by_pose(mf, kp2d_det[ti], scale=sc, score=sc_t)
                out[fi_i] = mf
            return (out, sc) if out else (None, 1.0)
    except Exception as exc:
        _LOG.warning("Failed to load cached GT masks for %s: %s", video_stem, exc)
        return None, 1.0


def _compute_dqs_vertices_for_clip(clip, template=None) -> tuple[Any | None, Any | None, str]:
    """Spočítá 3D vrcholy `(T, V, 3)` a trojúhelníky `(F, 3)` DQS meshe (se zarovnáním kostry `template`)."""
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
    from avatar_one.sdk.body.mesh import Mesh

    try:
        n_thr = max(1, min(int(os.environ.get("ITHACA_THREADS", "4") or 4), 16))
    except ValueError:
        n_thr = 4
    torch.set_num_threads(n_thr)

    mesh = Mesh.default(coarse=True, device="cpu")
    if mesh is None:
        return None, None, ""
    dev = mesh.V0.device
    T = clip.T
    qt = torch.as_tensor(np.asarray(clip.q, dtype=np.float32), device=dev)
    rpt = torch.as_tensor(np.asarray(clip.root_pos, dtype=np.float32), device=dev)
    rr_mat = Rotation.from_rotvec(np.asarray(clip.root_rot, dtype=np.float64)).as_matrix().astype(np.float32)
    rrt = torch.as_tensor(rr_mat, device=dev)
    Ht = torch.full((T,), float(clip.height), dtype=torch.float32, device=dev)

    if template is not None and getattr(mesh.k.t, "id", "") != getattr(template, "id", ""):
        from avatar_one.sdk.body.kin import Kin

        kin_src = Kin(template=template, device=dev)
        pel_w = kin_src.root_to_pelvis(rrt, rpt, Ht)
        rpt = mesh.k.pelvis_to_root(rrt, pel_w, Ht)

    bone_t = None
    girth_t = None
    fs = (clip.meta or {}).get("fitnet_shape") if (allow_nonuniform_body_shape() and isinstance(clip.meta, dict)) else None
    if isinstance(fs, dict) and "bone_vec" in fs and "girth_vec" in fs:
        bone_t = torch.as_tensor(np.asarray(fs["bone_vec"], dtype=np.float32), device=dev)[None].expand(T, -1)
        girth_t = torch.as_tensor(np.asarray(fs["girth_vec"], dtype=np.float32), device=dev)[None].expand(T, -1)

    with torch.no_grad():
        verts = mesh.vertices(rrt, rpt, qt, Ht, bone=bone_t, girth=girth_t).cpu().numpy()
        faces = mesh.T.cpu().numpy()
    rig_name = mesh.rig_path.name if getattr(mesh, "rig_path", None) is not None else ""
    return verts, faces, rig_name


def _resolve_clip_floor_normal(clip, npz_path: pathlib.Path | None) -> Any:
    """Určí jednotkový normálový vektor podlahy `u_up` v souřadném rámci `MotionClip`."""
    import numpy as np

    g_up = np.asarray(clip.ground_R, dtype=np.float64).T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    nrm = float(np.linalg.norm(g_up))
    g_up = (g_up / nrm) if (np.isfinite(nrm) and nrm > 1e-8) else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if npz_path is None or not npz_path.is_file():
        return g_up
    try:
        with np.load(npz_path, allow_pickle=False) as d:
            files = set(d.files)
            if "ground_n" in files:
                gn = np.asarray(d["ground_n"], dtype=np.float64).reshape(3)
                gn_n = float(np.linalg.norm(gn))
                if np.isfinite(gn_n) and gn_n > 1e-8:
                    return gn / gn_n
            if "R_cw" in files and "t_cw" not in files and not ({"head_pos_world", "head_rot_world"} <= files):
                R_cw = np.asarray(d["R_cw"], dtype=np.float64)
                fn_cv = np.median(np.einsum("tij,j->ti", R_cw, g_up), axis=0) if R_cw.ndim == 3 else (R_cw @ g_up)
                fn_sdk = np.diag([-1.0, -1.0, 1.0]) @ fn_cv
                fn_clip = np.asarray(clip.ground_R, dtype=np.float64) @ fn_sdk
                fn_n = float(np.linalg.norm(fn_clip))
                if np.isfinite(fn_n) and fn_n > 1e-8:
                    u = fn_clip / fn_n
                    return u if float(u[1]) >= 0.0 else -u
    except Exception as exc:
        _LOG.warning("Floor normal resolution fallback for %s: %s", npz_path, exc)
    return g_up


def _align_clip_for_camera_projection(clip, tpl, cams, kp2d_det=None, kp2d_score=None):
    """Převede `clip` z rámu podlahy do rámu kamery, pokud kamery nemají světovou extrinziku `t_cw`."""
    import numpy as np
    from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
    from avatar_one.sdk.core.motion import MotionClip

    has_ground_tf = (
        not np.allclose(clip.ground_R, np.eye(3), atol=1e-5)
        or not np.allclose(clip.ground_shift, 0.0, atol=1e-5)
        or abs(float(clip.ground_d)) > 1e-5
    )
    if not has_ground_tf:
        return clip

    has_world_ext = any(not np.allclose(c.t, 0.0, atol=1e-6) for c in cams)
    rp_cam, rr_cam = clip.to_camera_frame()
    clip_cam = MotionClip(
        frames=clip.frames,
        fps=clip.fps,
        q=clip.q,
        root_pos=rp_cam,
        root_rot=rr_cam,
        height=clip.height,
        ground_R=np.eye(3),
        ground_shift=np.zeros(3),
        ground_d=0.0,
        contact_pts=clip.contact_pts,
        contact_feet=clip.contact_feet,
        solver=clip.solver,
        meta=dict(clip.meta or {}),
    )
    if not has_world_ext:
        return clip_cam

    if kp2d_det is not None and kp2d_score is not None and clip.T > 0:
        t0 = min(clip.T // 2, len(kp2d_det) - 1)
        valid = (kp2d_score[t0] > 0.35) & np.isfinite(kp2d_det[t0]).all(axis=-1)
        if np.any(valid):
            cam0 = cams[min(t0, len(cams) - 1)]
            uv_dir, _ = cam0.project(keypoint_positions(tpl, Pose(clip.root_pos[t0], clip.root_rot[t0], clip.q[t0], clip.height)))
            uv_cam, _ = cam0.project(keypoint_positions(tpl, Pose(rp_cam[t0], rr_cam[t0], clip.q[t0], clip.height)))
            n_v = min(len(valid), len(uv_dir))
            vd = valid[:n_v]
            if np.any(vd):
                err_dir = float(np.median(np.linalg.norm(uv_dir[:n_v][vd] - kp2d_det[t0, :n_v][vd], axis=-1)))
                err_cam = float(np.median(np.linalg.norm(uv_cam[:n_v][vd] - kp2d_det[t0, :n_v][vd], axis=-1)))
                if err_cam < 0.5 * err_dir:
                    return clip_cam
    return clip


def run_motion_metrics(cfg: MotionMetricsConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vyhodnotí pohybové i siluetové metriky nad `.arrays.npz` (FitNet infer nebo uložený klip)."""
    from avatar_one.sdk.fit.metrics import evaluate_motion_clip, motion_metrics_provenance
    from avatar_one.sdk.nn import find_default_checkpoint, infer_on_arrays

    c = dataclasses.replace(cfg or MotionMetricsConfig(), **overrides) if overrides else (cfg or MotionMetricsConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_path = _opt_path(c.arrays)
    if npz_path is not None and not npz_path.is_file():
        msg = f"Soubor .arrays.npz neexistuje: {npz_path}"
        emit_event("metrics.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="metrics.error", detail=msg)

    use_existing = bool(c.existing) or str(c.mode or "infer") == "existing"
    refine_steps = int(c.refine_steps)
    silhouette_steps = int(c.silhouette_steps)

    video_stem = ""
    explicit_video = _opt_path(c.video)
    video_path = str(explicit_video) if explicit_video is not None else ""
    if npz_path is not None:
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        video_stem = meta_dir.name
        if not video_path:
            video_path = find_video_for_meta(meta_dir, video_stem, repo_root=repo)

    clip_label = f"{video_stem}/{npz_path.stem}" if (video_stem and npz_path) else (npz_path.stem if npz_path else "demo")
    mode_tag = "existing" if use_existing else f"infer(refine={refine_steps},sil={silhouette_steps})"
    emit_event("metrics.init", "running", 0.15, f"Vyhodnocuji metriky pohybu ({clip_label}, {mode_tag})")

    if npz_path is None:
        clip = _make_demo_clip(tpl, n_frames=30)
    elif use_existing:
        clip = _load_clip_from_arrays_npz(npz_path)
    else:
        explicit_ckpt = _opt_path(c.ckpt)
        ckpt_p = find_default_checkpoint(str(explicit_ckpt) if explicit_ckpt is not None else None)
        clip = infer_on_arrays(
            npz_path,
            ckpt_path=ckpt_p,
            refine_steps=refine_steps,
            silhouette_steps=silhouette_steps,
            threads=max(1, int(c.threads)),
            template=tpl,
            video_path=video_path or None,
        )

    cams, _, kp2d_det, kp2d_score = _build_cameras_and_kp2d(tpl, clip, npz_path)
    floor_n = _resolve_clip_floor_normal(clip, npz_path)
    clip_eval = _align_clip_for_camera_projection(clip, tpl, cams, kp2d_det=kp2d_det, kp2d_score=kp2d_score)

    gt_masks = None
    mask_scale = 1.0
    verts, faces = None, None
    rig_used = ""
    if video_stem and not bool(c.no_masks):
        gt_masks, mask_scale = _load_cached_gt_masks_for_clip(video_stem, clip_eval.frames, kp2d_det, kp2d_score)
        if gt_masks:
            verts, faces, rig_used = _compute_dqs_vertices_for_clip(clip_eval, template=tpl)

    metrics = evaluate_motion_clip(
        clip_eval,
        template=tpl,
        floor_n=floor_n,
        masks=gt_masks,
        cameras=cams,
        mask_scale=mask_scale,
        vertices=verts,
        faces=faces,
        kp2d_det=kp2d_det if npz_path is not None else None,
        kp2d_score=kp2d_score if npz_path is not None else None,
    )

    prov = motion_metrics_provenance(tpl, body_rig_path=rig_used or None)
    payload: dict[str, Any] = {
        "format": "ithaca-motion-metrics/1",
        "clip": clip_label,
        "arrays": str(npz_path) if npz_path is not None else "",
        "solver": clip.solver,
        "skeleton_id": prov["skeleton_id"],
        "skeleton_sha8": prov["skeleton_sha8"],
        "body_rig": prov["body_rig"],
        "metrics": metrics,
    }
    out_p = _opt_path(c.out)
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
    sil_part = f", IoU={metrics['iou']:.3f}, precniva={metrics['precniva_pct']:.1f}%" if "iou" in metrics else ""
    detail = (
        f"{clip_label} ({clip.solver}): kroky={metrics['kroky_n']}, "
        f"spin_stoj={metrics['spin_stoj_100']:.1f} ({metrics['spin_stoj_frames']}fr), "
        f"otoc_bez_kroku={metrics['otoc_bez_kroku_100']:.1f}, "
        f"skluz={metrics['skluz_ms']:.3f}m/s, ryv={metrics['ryv_ms3']:.1f}m/s³{sil_part}"
    )
    emit_event("metrics.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="metrics.done", detail=detail, out_path=out_p, metrics=payload)


__all__ = [
    "MotionMetricsConfig",
    "_compute_dqs_vertices_for_clip",
    "_load_cached_gt_masks_for_clip",
    "_resolve_clip_floor_normal",
    "run_motion_metrics",
]
