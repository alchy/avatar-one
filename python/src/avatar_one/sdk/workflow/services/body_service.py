"""Typované služby L5 pro fit 3D tvaru těla (`run_fit_body`) a UV pečení těla (`run_bake_body`)."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT, find_clip_arrays, find_video_for_meta
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path


@dataclass(frozen=True)
class FitBodyConfig:
    """Konfigurace pro optimalizaci proporcí, extrakci gest a fit 3D tvaru DQS těla."""

    arrays: pathlib.Path | str | None = None
    avatar_id: str = ""
    out_dir: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class BakeBodyConfig:
    """Konfigurace pro 360° UV pečení textury celého 3D těla."""

    arrays: pathlib.Path | str | None = None
    video: pathlib.Path | str | None = None
    resolution: int = 1024
    views: int = 14
    avatar_id: str = ""
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


def run_fit_body(cfg: FitBodyConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Optimalizuje celkovou uniformní škálu (resp. tvar při `AVATAR_ONE_NONUNIFORM_SHAPE=1`) a extrahuje gesta."""
    import numpy as np
    from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
    from avatar_one.sdk.fit.spacetime import PROP_GROUPS, optimize_clip_proportions
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import _find_body_rig, export_clip_preview

    c = dataclasses.replace(cfg or FitBodyConfig(), **overrides) if overrides else (cfg or FitBodyConfig())
    nonuniform = allow_nonuniform_body_shape()
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_path = _opt_path(c.arrays)
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)

    emit_event("body.init", "running", 0.15, f"analyzuji postavu a gesta (T={clip.T})")

    cams, _, kp2d, sc = _build_cameras_and_kp2d(tpl, clip, npz_path)
    valid_y = kp2d[..., 1][sc > 0.25]
    person_h = np.full(clip.T, max(float(np.ptp(valid_y)) if valid_y.size > 2 else 400.0, 120.0), dtype=float)
    kp_w = np.where(sc > 0.25, sc, 0.0)

    proportions = {g[0]: 1.0 for g in PROP_GROUPS}
    if nonuniform and clip.T >= 4 and np.any(kp_w > 0):
        _, proportions = optimize_clip_proportions(
            tpl, clip.root_pos, clip.root_rot, clip.q, kp2d, kp_w, person_h, cams, clip.height,
        )
    emit_event("body.proportions", "running", 0.6, "proporce postavy optimalizovány",
               {"proportions": {k: round(float(v), 4) for k, v in proportions.items()}})

    gestures = extract_gestures_from_clip(tpl, clip)
    avatar_id = (c.avatar_id or "").strip()
    project = None
    explicit_out_dir = _opt_path(c.out_dir)
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        out_dir = explicit_out_dir if explicit_out_dir is not None else project.body_dir
    else:
        out_dir = explicit_out_dir if explicit_out_dir is not None else (repo / "data" / "derived" / "editor" / "body")
    out_dir.mkdir(parents=True, exist_ok=True)
    prop_file = out_dir / "proportions.json"
    gest_file = out_dir / "gestures.json"
    prop_file.write_text(json.dumps({"format": "ithaca-proportions/1", "proportions": proportions},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    gest_file.write_text(json.dumps(gestures, ensure_ascii=False, indent=2), encoding="utf-8")

    bone_opt, girth_opt, shape_metrics = None, None, {}
    rig_p = _find_body_rig()
    v_found = ""
    if npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        v_found = find_video_for_meta(meta_dir, meta_dir.name, repo_root=repo)
    if rig_p is not None and v_found and pathlib.Path(v_found).is_file():
        import cv2
        from avatar_one.sdk.body.mesh import Mesh
        from avatar_one.sdk.fit.body_shape import fit_dqs_body_shape

        emit_event("body.shape", "running", 0.72, "fituji 3D tvar DQS meshe proti přesnému obrysu videa...")
        cap = cv2.VideoCapture(v_found)
        frames_bgr = []
        if cap.isOpened():
            for fn in clip.frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    H0, W0 = bgr.shape[:2]
                    sc_im = min(1.0, 480.0 / max(W0, 1))
                    frames_bgr.append(cv2.resize(bgr, (int(round(W0 * sc_im)), int(round(H0 * sc_im))),
                                                 interpolation=cv2.INTER_AREA) if sc_im < 1.0 else bgr)
                else:
                    frames_bgr.append(np.zeros((480, 270, 3), dtype=np.uint8))
            cap.release()
        if len(frames_bgr) == clip.T:
            fg_masks = None
            try:
                from avatar_one.sdk.perception.masks import extract_foreground_masks
                fg_res = extract_foreground_masks(v_found, [int(f) for f in clip.frames], max_width=480, threads=2)
                if fg_res.source != "opencv_fallback":
                    fg_masks = [fg_res.masks.get(int(f)) for f in clip.frames]
            except Exception:
                pass
            mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
            bs_res = fit_dqs_body_shape(
                mesh, clip, cams, frames_bgr, n_views=6, steps=35, masks=fg_masks, lock_shape=not nonuniform,
            )
            if nonuniform:
                bone_opt, girth_opt = bs_res.bone, bs_res.girth
            else:
                clip.height = float(clip.height) * float(bs_res.scale)
            v_stem = pathlib.Path(v_found).stem
            bs_json = json.dumps({"video": v_stem, **bs_res.to_dict()}, ensure_ascii=False, indent=2)
            if project is not None:
                project.body_shape_path.parent.mkdir(parents=True, exist_ok=True)
                project.body_shape_path.write_text(bs_json, encoding="utf-8")
            else:
                (out_dir / "body_shape.json").write_text(bs_json, encoding="utf-8")
                shapes_dir = out_dir / "shapes"
                shapes_dir.mkdir(parents=True, exist_ok=True)
                (shapes_dir / f"{v_stem}.json").write_text(bs_json, encoding="utf-8")
            shape_metrics = {
                "iou_before": round(bs_res.iou_before, 4),
                "iou_after": round(bs_res.iou_after, 4),
                "outline_err_before_px": round(bs_res.outline_err_before_px, 2),
                "outline_err_after_px": round(bs_res.outline_err_after_px, 2),
            }

    if project is not None:
        project.update_stage(
            "fit_body",
            "ok",
            metrics={
                "gesture_count": len(gestures["gestures"]),
                "proportions": {k: round(float(v), 4) for k, v in proportions.items()},
                **shape_metrics,
            },
            source_video=v_found or None,
        )

    prev_path = repo / "data" / "derived" / "editor" / "preview_frames.json"
    export_clip_preview(tpl, clip, prev_path, gestures=gestures["gestures"],
                        label=npz_path.stem if npz_path else "body_demo",
                        arrays_npz=npz_path, bone_shape=bone_opt, girth_shape=girth_opt)

    shape_txt = (f" | DQS IoU {shape_metrics['iou_before']*100:.1f}% -> {shape_metrics['iou_after']*100:.1f}% "
                 f"(outline {shape_metrics['outline_err_before_px']:.1f} -> {shape_metrics['outline_err_after_px']:.1f} px)"
                 if shape_metrics else "")
    ev_payload: dict[str, Any] = {
        "proportions_file": str(prop_file),
        "gestures_file": str(gest_file),
        "preview_file": str(prev_path),
        "gesture_count": len(gestures["gestures"]),
        "proportions": {k: round(float(v), 4) for k, v in proportions.items()},
        **shape_metrics,
    }
    if project is not None:
        ev_payload["avatar_id"] = project.avatar_id
        if project.body_shape_path.is_file():
            ev_payload["body_shape_file"] = str(project.body_shape_path)
    detail = f"nalezeno {len(gestures['gestures'])} gest{shape_txt}"
    emit_event("body.done", "ok", 1.0, detail, ev_payload)
    return ServiceResult(exit_code=0, stage="body.done", detail=detail, out_path=out_dir, metrics=ev_payload)


def run_bake_body(cfg: BakeBodyConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Zapeče 360° UV texturu (a bump mapu) celého 3D těla ze segmentů videa."""
    import cv2
    import numpy as np
    from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.fit.texture.body_bake import bake_body_texture, generate_body_bump_map
    from avatar_one.sdk.runtime.preview import _find_body_rig, resolve_body_shape

    c = dataclasses.replace(cfg or BakeBodyConfig(), **overrides) if overrides else (cfg or BakeBodyConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    rig = _find_body_rig()
    if rig is None:
        msg = "nenalezen rig těla (default_body_rig.npz / base_rig.npz)"
        emit_event("bake.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="bake.error", detail=msg)

    explicit_arrays = _opt_path(c.arrays)
    npz_path = (
        explicit_arrays
        if explicit_arrays is not None
        else find_clip_arrays("101-shortclip-pose-mode/segments/0-105.arrays.npz", repo_root=repo)
    )
    if not npz_path.is_file():
        msg = f"chybí arrays.npz: {npz_path}"
        emit_event("bake.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="bake.error", detail=msg)

    meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
    explicit_video = _opt_path(c.video)
    v_found = str(explicit_video) if explicit_video is not None else find_video_for_meta(meta_dir, meta_dir.name, repo_root=repo)
    if not v_found or not pathlib.Path(v_found).is_file():
        msg = "nenalezeno zdrojové video pro UV bake"
        emit_event("bake.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="bake.error", detail=msg)

    emit_event("bake.init", "running", 0.15, f"zapékám 360° UV texturu celého 3D těla z {pathlib.Path(v_found).name}")
    seg_files = sorted(npz_path.parent.glob("*.arrays.npz")) if npz_path.parent.name == "segments" else [npz_path]
    all_clips = [_load_clip_from_arrays_npz(sf) for sf in seg_files]
    cams: list = []
    for sf, cl in zip(seg_files, all_clips):
        c_s, _, _, _ = _build_cameras_and_kp2d(tpl, cl, sf)
        cams.extend(c_s)
    clip = MotionClip(
        frames=np.concatenate([cl.frames for cl in all_clips]),
        fps=all_clips[0].fps,
        q=np.concatenate([cl.q for cl in all_clips], axis=0),
        root_pos=np.concatenate([cl.root_pos for cl in all_clips], axis=0),
        root_rot=np.concatenate([cl.root_rot for cl in all_clips], axis=0),
        height=all_clips[0].height,
        solver=all_clips[0].solver,
    )

    avatar_id = (c.avatar_id or "").strip()
    project = None
    bone, girth = None, None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        if allow_nonuniform_body_shape():
            bone, girth = project.load_body_shape()
    elif allow_nonuniform_body_shape():
        bone, girth, _ = resolve_body_shape(
            base_dir=repo / "data" / "derived" / "editor",
            video_stem=pathlib.Path(v_found).stem,
            strict_video=True,
        )

    cap = cv2.VideoCapture(str(v_found))
    frames = []
    for fn in clip.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
        ok, bgr = cap.read()
        frames.append(bgr if (ok and bgr is not None) else np.zeros((720, 1280, 3), dtype=np.uint8))
    cap.release()

    res = bake_body_texture(rig, clip, cams, frames, bone=bone, girth=girth,
                            resolution=int(c.resolution), n_views=int(c.views))
    explicit_out = _opt_path(c.out)
    if explicit_out is not None:
        out_p = explicit_out
    elif project is not None:
        out_p = project.body_texture_path
    else:
        out_p = repo / "data" / "derived" / "editor" / "body_texture_uv.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), res.texture_bgr)
    bump_p = out_p.with_name(out_p.stem + "_bump.png")
    cv2.imwrite(str(bump_p), generate_body_bump_map(res.texture_bgr))
    ev_payload: dict[str, Any] = {"texture_file": str(out_p), "coverage_pct": res.coverage_pct, "views_used": res.views_used}
    if project is not None:
        project.update_stage(
            "bake_body",
            "ok",
            metrics={
                "coverage_pct": float(res.coverage_pct),
                "views_used": int(res.views_used),
                "resolution": int(c.resolution),
            },
            source_video=str(v_found),
        )
        ev_payload["avatar_id"] = project.avatar_id
    detail = f"UV textura těla zapečena ({res.coverage_pct:.1f}% pokrytí, {res.views_used} pohledů) -> {out_p.name}"
    emit_event("bake.done", "ok", 1.0, detail, ev_payload)
    return ServiceResult(exit_code=0, stage="bake.done", detail=detail, out_path=out_p, metrics=ev_payload)
