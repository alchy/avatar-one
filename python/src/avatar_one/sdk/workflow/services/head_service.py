"""Typované služby L5 pro multi-view fit 3D hlavy, expresní render a přišití krku (`head_service`)."""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.contracts import HEAD_SUMMARY_FORMAT
from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path
from avatar_one.sdk.workflow.services.head_stitch_service import (
    FitHeadStitchConfig,
    run_fit_head_stitch,
)

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitHeadConfig:
    """Konfigurace multi-view C2 fitu 3D hlavy a přímého UV pečení."""

    meta_dir: pathlib.Path | str | None = None
    video: pathlib.Path | str | None = None
    template_mesh: pathlib.Path | str | None = None
    max_views: int = 8
    bake_res: int = 1024
    avatar_id: str = ""
    out_dir: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class RenderHeadConfig:
    """Konfigurace renderu C2 mimiky a pohledu na 3D hlavě."""

    mesh: pathlib.Path | str | None = None
    texture: pathlib.Path | str | None = None
    jaw_open: float = 0.0
    smile: float = 0.15
    brow_raise: float = 0.0
    blink: float = 0.0
    gaze_yaw: float = 0.0
    gaze_pitch: float = 0.0
    size: int = 512
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


def _run_synthetic_head_demo(deformed_path: pathlib.Path, save_deformed: bool) -> dict[str, Any]:
    """Syntetická multi-view C2 demonstrace (fallback bez kalibrovaného `HeadPoseTrack`)."""
    import numpy as np
    from avatar_one.sdk.core.head_bank import HeadPoseTrack
    from avatar_one.sdk.fit.head import HeadViewObservation, build_default_head_basis, fit_head_multiview
    from avatar_one.sdk.fit.head.multiview_lm import _project_head_points

    u = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    v = np.linspace(0.25, np.pi - 0.25, 9)
    uu, vv = np.meshgrid(u, v)
    pos = np.stack([
        0.075 * np.sin(vv) * np.cos(uu),
        0.105 * np.cos(vv),
        0.095 * np.sin(vv) * np.sin(uu),
    ], axis=-1).reshape(-1, 3)
    nv_v, nv_u = vv.shape
    tris = []
    for i in range(nv_v - 1):
        for j in range(nv_u):
            jn = (j + 1) % nv_u
            a, b, c, d = i * nv_u + j, i * nv_u + jn, (i + 1) * nv_u + j, (i + 1) * nv_u + jn
            tris.extend([[a, c, b], [b, c, d]])
    tris_arr = np.array(tris, dtype=np.int32)
    lm = {
        "pronasale": int(np.argmax(pos[:, 2])),
        "vertex": int(np.argmax(pos[:, 1])),
        "ear_l": int(np.argmax(pos[:, 0])),
        "ear_r": int(np.argmin(pos[:, 0])),
    }
    basis = build_default_head_basis(pos, tris_arr, lm)
    theta_gt = np.zeros(len(basis.param_names), dtype=np.float64)
    theta_gt[0], theta_gt[1] = 0.06, -0.04
    pos_gt = basis.evaluate(theta_gt)

    T = 4
    yaws = np.radians([-35.0, -10.0, 15.0, 35.0])
    hrc = np.stack([np.zeros(T), yaws, np.zeros(T)], axis=-1)
    hpc = np.tile(np.array([0.0, 0.0, 1.5]), (T, 1))
    track = HeadPoseTrack(
        frames=np.arange(T, dtype=np.int32),
        head_pos_world=hpc, head_rot_world=hrc,
        head_pos_cam=hpc, head_rot_cam=hrc,
        cam_fx=np.full(T, 1200.0), cam_fy=np.full(T, 1200.0),
        cam_cx=np.full(T, 640.0), cam_cy=np.full(T, 360.0),
    )
    v_ids = np.array(list(lm.values()), dtype=np.int32)
    z0 = np.zeros(3)
    obs = [
        HeadViewObservation(
            track_index=t,
            landmark_vidx=v_ids,
            landmark_px=_project_head_points(pos_gt[v_ids], track, t, z0, z0)[0],
            landmark_weight=np.ones(len(v_ids)),
            silhouette_mask=None,
            role="holdout" if t == 3 else "fit",
        )
        for t in range(T)
    ]
    fit_res = fit_head_multiview(basis, track, obs, solve_rigid_offset=False, max_nfev=30)
    if save_deformed:
        np.savez_compressed(
            deformed_path,
            positions=fit_res.positions.astype(np.float32),
            triangles=tris_arr.astype(np.int32),
            theta=fit_res.theta.astype(np.float32),
        )
    holdout_after = fit_res.metrics.get("holdout_after") or fit_res.metrics.get("fit_after") or {}
    step = max(1, len(fit_res.positions) // 220)
    return {
        "format": HEAD_SUMMARY_FORMAT,
        "mode": "synthetic_demo",
        "subject": "synthetic_demo",
        "views_selected": T,
        "n_views": int(T),
        "accepted": bool(fit_res.accepted),
        "flipped_triangles": int(fit_res.flipped_triangles),
        "flips": int(fit_res.flipped_triangles),
        "holdout_lm_px": float(holdout_after.get("landmark_mean_px", 0.0)),
        "sdf_px": float(holdout_after.get("silhouette_sdf_px", 0.0)),
        "bake_coverage": 0.0,
        "scale_xyz": [round(1.0 + float(x), 4) for x in fit_res.theta[:3]],
        "fit_after": {k: round(float(val), 4) for k, val in fit_res.metrics["fit_after"].items()},
        "preview_points": np.round(fit_res.positions[::step], 4).tolist(),
    }


def run_fit_head(cfg: FitHeadConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Spustí multi-view fit 3D hlavy (+ volitelný UV bake) nebo syntetický demo fallback."""
    import numpy as np
    from avatar_one.sdk.fit.head import (
        render_head_preview_sheet,
        resolve_default_head_template,
        run_turnaround_head_fit_and_bake,
    )

    c = dataclasses.replace(cfg or FitHeadConfig(), **overrides) if overrides else (cfg or FitHeadConfig())
    repo = pathlib.Path(c.repo)
    avatar_id = (c.avatar_id or "").strip()
    explicit_out = _opt_path(c.out_dir)
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        out_dir = explicit_out if explicit_out is not None else project.head_dir
        deformed_path = out_dir / "deformed.npz"
        texture_path = out_dir / "texture_uv.png"
        bump_path = out_dir / "texture_uv_bump.png"
        render_out_path = out_dir / "render.png"
        sum_file = out_dir / "fit_summary.json"
    else:
        out_dir = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor")
        deformed_path = out_dir / "head_deformed.npz"
        texture_path = out_dir / "head_texture.png"
        bump_path = out_dir / "head_texture_bump.png"
        render_out_path = out_dir / "head_render.png"
        sum_file = out_dir / "head_fit_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = _opt_path(c.meta_dir)
    video_path = _opt_path(c.video)
    explicit_tpl = _opt_path(c.template_mesh)
    tpl_mesh_path = explicit_tpl if explicit_tpl is not None else resolve_default_head_template(repo)

    if project is None and (meta_dir is None or video_path is None):
        idx_file = repo / "data" / "derived" / "editor" / "clips_index.json"
        if idx_file.is_file():
            try:
                idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
                valid_clips = []
                for cl in idx_data.get("clips", []):
                    md = pathlib.Path(cl.get("meta_dir", "")) if cl.get("meta_dir") else None
                    vp = pathlib.Path(cl.get("video_path", "")) if cl.get("video_path") else None
                    if md and md.is_dir() and vp and vp.is_file():
                        valid_clips.append((cl.get("category") == "face_head", float(cl.get("head_yaw_span_deg", 0.0)), md, vp))
                if valid_clips:
                    valid_clips.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    _, _, md_best, vp_best = valid_clips[0]
                    meta_dir = meta_dir or md_best
                    video_path = video_path or vp_best
            except Exception as exc:
                _LOG.warning("Failed to auto-pick head clip from clips_index.json: %s", exc)

    summary: dict[str, Any] | None = None
    if meta_dir and meta_dir.is_dir() and video_path and video_path.is_file() and tpl_mesh_path and tpl_mesh_path.is_file():
        emit_event("head.init", "running", 0.15, f"multi-view turnaround fit ({meta_dir.name})")
        with np.load(tpl_mesh_path, allow_pickle=True) as m:
            positions = np.asarray(m["positions"], dtype=np.float64)
            triangles = np.asarray(m["triangles"], dtype=np.int32)
            landmarks = json.loads(str(m["landmarks"])) if "landmarks" in m else {}
            uv = np.asarray(m["uv"], dtype=np.float64) if "uv" in m else None
        bake_res_px = int(c.bake_res) if int(c.bake_res) > 0 else 1024
        try:
            fit_res, bake_res, summary = run_turnaround_head_fit_and_bake(
                meta_dir=meta_dir, video_path=video_path,
                template_positions=positions, template_triangles=triangles,
                template_landmarks=landmarks, template_uv=uv,
                max_views=int(c.max_views), bake_resolution=bake_res_px,
            )
            save_kw: dict[str, Any] = {
                "positions": fit_res.positions.astype(np.float32),
                "triangles": triangles.astype(np.int32),
                "theta": fit_res.theta.astype(np.float32),
                "head_to_neck_pos": fit_res.head_to_neck_pos.astype(np.float32),
            }
            if uv is not None:
                save_kw["uv"] = uv.astype(np.float32)
            np.savez_compressed(deformed_path, **save_kw)
            if bake_res is not None:
                import cv2
                from avatar_one.sdk.fit.texture.body_bake import generate_body_bump_map

                rgb_u8 = np.clip(bake_res.color_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
                bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(texture_path), bgr_u8)
                cv2.imwrite(str(bump_path), generate_body_bump_map(bgr_u8))
            render_path = render_head_preview_sheet(
                fit_res.positions, triangles, uv,
                bake_res.color_rgb if bake_res is not None else None,
                render_out_path, size=512,
            )
            holdout_after = summary.get("holdout_after") or summary.get("fit_after") or {}
            step = max(1, len(fit_res.positions) // 220)
            summary.update({
                "format": HEAD_SUMMARY_FORMAT,
                "subject": meta_dir.name,
                "holdout_lm_px": float(holdout_after.get("landmark_mean_px", 0.0)),
                "sdf_px": float(holdout_after.get("silhouette_sdf_px", 0.0)),
                "flips": int(summary.get("flipped_triangles", 0)),
                "bake_coverage": float(summary.get("bake_coverage_pct") or 0.0) / 100.0,
                "n_views": int(summary.get("views_selected", 0)),
                "render_image": str(render_path),
                "preview_points": np.round(fit_res.positions[::step], 4).tolist(),
            })
        except ValueError as exc:
            _LOG.warning("Turnaround head track unavailable (%s); falling back to template/synthetic fit", exc)
            summary = None

    if summary is None:
        emit_event("head.init", "running", 0.2, "spouštím syntetický multi-view C2 fit hlavy (demo)")
        summary = _run_synthetic_head_demo(deformed_path, save_deformed=project is not None)

    sum_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if project is not None:
        head_metrics = {
            "accepted": bool(summary.get("accepted", False)),
            "flipped_triangles": int(summary.get("flipped_triangles", 0)),
            "views_selected": int(summary.get("views_selected", 0)),
            "scale_xyz": summary.get("scale_xyz"),
        }
        for k_opt in ("holdout_lm_px", "sdf_px", "bake_coverage"):
            if k_opt in summary:
                head_metrics[k_opt] = summary[k_opt]
        project.update_stage(
            "fit_head", "ok", metrics=head_metrics,
            source_video=str(video_path) if (video_path and video_path.is_file()) else None,
        )
    ev_payload = {"summary_file": str(sum_file), **summary}
    if project is not None:
        ev_payload["avatar_id"] = project.avatar_id
    detail = f"head fit hotov: accepted={summary.get('accepted')} flips={summary.get('flipped_triangles')} scale={summary.get('scale_xyz')}"
    emit_event("head.done", "ok", 1.0, detail, ev_payload)
    return ServiceResult(exit_code=0, stage="head.done", detail=detail, out_path=sum_file, metrics=ev_payload)


def run_render_head(cfg: RenderHeadConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Aplikuje C2 mimiku a pohled na 3D hlavu a vyrenderuje přehledový arch."""
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.head import (
        HeadExpressionParams,
        apply_head_expression,
        count_flipped_triangles,
        render_head_preview_sheet,
        resolve_default_head_template,
    )

    c = dataclasses.replace(cfg or RenderHeadConfig(), **overrides) if overrides else (cfg or RenderHeadConfig())
    repo = pathlib.Path(c.repo)
    ed_dir = repo / "data" / "derived" / "editor"
    def_npz = _opt_path(c.mesh) or (ed_dir / "head_deformed.npz")
    tpl_npz = resolve_default_head_template(repo)
    tex_path = _opt_path(c.texture) or (ed_dir / "head_texture.png")
    out_path = _opt_path(c.out) or (ed_dir / "head_render.png")

    src_npz = def_npz if def_npz.is_file() else (tpl_npz if (tpl_npz and tpl_npz.is_file()) else None)
    if src_npz is None:
        msg = "chybi head_deformed.npz i head_template.npz"
        emit_event("head.render.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="head.render.error", detail=msg)

    with np.load(str(src_npz), allow_pickle=True) as m:
        pos = np.asarray(m["positions"], dtype=np.float64)
        tris = np.asarray(m["triangles"], dtype=np.int32)
        uv = np.asarray(m["uv"], dtype=np.float64) if "uv" in m else None
    if uv is None and tpl_npz and tpl_npz.is_file():
        with np.load(str(tpl_npz), allow_pickle=True) as mt:
            if "uv" in mt:
                uv = np.asarray(mt["uv"], dtype=np.float64)

    tex_rgb = None
    if tex_path.is_file():
        bgr = cv2.imread(str(tex_path))
        if bgr is not None:
            tex_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    expr = HeadExpressionParams(
        jaw_open=float(c.jaw_open), smile=float(c.smile), brow_raise=float(c.brow_raise),
        blink=float(c.blink), gaze_yaw_rad=float(c.gaze_yaw), gaze_pitch_rad=float(c.gaze_pitch),
    )
    deformed = apply_head_expression(pos, expr)
    flips = count_flipped_triangles(pos, deformed, tris)
    render_head_preview_sheet(
        deformed, tris, uv, tex_rgb, out_path,
        size=int(c.size), gaze_yaw_rad=expr.gaze_yaw_rad, gaze_pitch_rad=expr.gaze_pitch_rad,
    )
    detail = f"3D hlava vyrenderovana (flips={flips}, jaw={expr.jaw_open:.2f}, smile={expr.smile:.2f})"
    metrics = {"render_image": str(out_path), "flips": int(flips)}
    emit_event("head.render.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="head.render.done", detail=detail, out_path=out_path, metrics=metrics)


__all__ = ["FitHeadConfig", "FitHeadStitchConfig", "RenderHeadConfig", "run_fit_head", "run_fit_head_stitch", "run_render_head"]
