"""Typované služby L5 pro časoprostorový fit pohybu (`run_fit_motion`) a fit/bake těla."""

from __future__ import annotations

import dataclasses
import pathlib
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT, find_video_for_meta, find_warm_start_npz
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path
from avatar_one.sdk.workflow.services.body_service import (
    BakeBodyConfig,
    FitBodyConfig,
    run_bake_body,
    run_fit_body,
)


@dataclass(frozen=True)
class FitMotionConfig:
    """Konfigurace časoprostorového fitu pohybu (`spacetime/1` + fyzikální post-refiner)."""

    arrays: pathlib.Path | str | None = None
    warm_start: pathlib.Path | str | None = None
    fit_proportions: bool = False
    max_iters: int = 15
    max_tilt_rate: float = 20.0
    auto_tilt_rate: bool = True
    in_place: bool = False
    enable_physics: bool = True
    enable_preview: bool = True
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


def run_fit_motion(cfg: FitMotionConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Spustí časoprostorový fit pohybu `spacetime/1` a uloží `.npz` + volitelný `ithaca-preview/1`."""
    import numpy as np
    from scipy.spatial.transform import Rotation as _Rot
    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.core.motion import load_a4_warm_start
    from avatar_one.sdk.fit.physics_refine import refine_clip_physics
    from avatar_one.sdk.fit.spacetime import KinematicModel, SpaceTimeConfig, solve_spacetime
    from avatar_one.sdk.runtime.preview import export_clip_preview

    c = dataclasses.replace(cfg or FitMotionConfig(), **overrides) if overrides else (cfg or FitMotionConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_path = _opt_path(c.arrays)
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=16)

    emit_event("fit.init", "running", 0.1, f"načten klip T={clip.T} ({npz_path.stem if npz_path else 'demo'})")

    cams, kp_list, kp2d_arr, sc_arr = _build_cameras_and_kp2d(tpl, clip, npz_path)
    q_init = clip.q.copy()

    ws_path = _opt_path(c.warm_start)
    if (ws_path is None or not ws_path.is_file()) and npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        seg_id = npz_path.name.replace(".arrays.npz", "")
        ws_path = find_warm_start_npz(meta_dir.name, seg_id, repo_root=repo)
    if ws_path is not None and ws_path.is_file():
        ws = load_a4_warm_start(ws_path, clip.frames, np.eye(3), np.zeros(3), 0.0)
        if ws is not None and ws["q"].shape == q_init.shape:
            q_init = ws["q"]
            emit_event("fit.warm_start", "running", 0.25, f"aplikován FitNet warm-start ({ws['source']}: {ws_path.name})")
    elif not (npz_path and npz_path.is_file()):
        rng = np.random.default_rng(42)
        q_init = q_init + rng.normal(0.0, 0.08, size=q_init.shape)

    grays = None
    sil_masks = None
    if npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        v_found = find_video_for_meta(meta_dir, meta_dir.name, repo_root=repo)
        if v_found:
            import cv2
            cap = cv2.VideoCapture(v_found)
            if cap.isOpened():
                g_list = []
                for fn in clip.frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
                    ok, bgr = cap.read()
                    g_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if (ok and bgr is not None) else None)
                cap.release()
                if all(g is not None for g in g_list):
                    grays = g_list
                    emit_event("fit.video", "running", 0.35, f"načteno {len(grays)} snímků videa pro DIS optický tok")
            try:
                from avatar_one.sdk.perception.masks import extract_foreground_masks
                fg = extract_foreground_masks(v_found, [int(fn) for fn in clip.frames])
                m_list = [fg.masks.get(int(fn)) for fn in clip.frames]
                if all(m is not None for m in m_list):
                    sil_masks = m_list
                    emit_event("fit.masks", "running", 0.40,
                               f"konturové masky ({fg.source}, {len(sil_masks)} snímků) pro per-joint 3D spline")
            except Exception:
                sil_masks = None

    km = KinematicModel(tpl)

    def _median_kp_err(rp_, rr_, q_):
        K_w = km.fk_batch(rp_, rr_, q_, clip.height)["K"]
        errs = []
        for t in range(clip.T):
            uv, _ = cams[t].project(K_w[t])
            valid = (sc_arr[t] > 0.35) & np.isfinite(kp2d_arr[t]).all(axis=-1)
            if valid.any():
                errs.append(np.linalg.norm(uv[valid] - kp2d_arr[t][valid], axis=-1))
        return float(np.median(np.concatenate(errs))) if errs else 0.0

    kp_orig = _median_kp_err(clip.root_pos, clip.root_rot, clip.q)
    dix_t = {d.name: i for i, d in enumerate(tpl.dofs)}
    rr_init = clip.root_rot.copy()
    R_init_m = _Rot.from_rotvec(clip.root_rot).as_matrix()

    def _upright_q(q_base: np.ndarray, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
        qn = q_base.copy()
        for nm in ("lumbar_bend", "lumbar_twist", "thoracic_bend", "thoracic_twist"):
            if nm in dix_t:
                qn[:, dix_t[nm]] = 0.0
        for nm in ("lumbar_flexion", "thoracic_flexion"):
            if nm in dix_t:
                qn[:, dix_t[nm]] = np.radians(pitch_deg * 0.5)
        if "lumbar_bend" in dix_t and roll_deg != 0.0:
            qn[:, dix_t["lumbar_bend"]] = np.radians(roll_deg)
        for nm in ("hip_flexion_l", "hip_flexion_r"):
            if nm in dix_t:
                qn[:, dix_t[nm]] = np.maximum(qn[:, dix_t[nm]], np.radians(-2.0))
        return qn

    def _rot_tilt(pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
        dR = _Rot.from_euler("xz", [pitch_deg, roll_deg], degrees=True).as_matrix()
        return _Rot.from_matrix(np.einsum("tij,jk->tik", R_init_m, dR)).as_rotvec()

    init_cands = [
        ("warm_start", rr_init, q_init),
        ("orig_clip", clip.root_rot, clip.q),
        ("upright_neutral", rr_init, _upright_q(q_init, 0.0, 0.0)),
        ("upright_tilt_l", _rot_tilt(0.0, -5.0), _upright_q(q_init, 0.0, -3.0)),
        ("upright_tilt_r", _rot_tilt(0.0, 5.0), _upright_q(q_init, 0.0, 3.0)),
        ("upright_pitch_fwd", _rot_tilt(4.0, 0.0), _upright_q(q_init, 4.0, 0.0)),
    ]
    best_name, best_score = "warm_start", float("inf")
    for cname, rr_c, q_c in init_cands:
        ekp = _median_kp_err(clip.root_pos, rr_c, q_c)
        tw_c = 0.0
        if "lumbar_twist" in dix_t and "thoracic_twist" in dix_t:
            tw_c = float(np.degrees(np.abs(q_c[:, dix_t["lumbar_twist"]] + q_c[:, dix_t["thoracic_twist"]]).mean()))
        sc_c = ekp + 0.08 * tw_c
        if sc_c < best_score:
            best_score = sc_c
            best_name = cname
            rr_init = rr_c
            q_init = q_c
    kp_before = _median_kp_err(clip.root_pos, rr_init, q_init)

    st_cfg = SpaceTimeConfig(
        max_iters=int(c.max_iters),
        fit_proportions=bool(c.fit_proportions),
        use_viterbi=bool(npz_path and npz_path.is_file()),
        max_tilt_rate_deg_s=float(c.max_tilt_rate),
        auto_tilt_rate=bool(c.auto_tilt_rate),
    )

    fk_init = km.fk_batch(clip.root_pos, rr_init, q_init, clip.height)["K"]
    foot_ki = [km.kp_idx[n] for n in ("heel_l", "toe_l", "heel_r", "toe_r") if n in km.kp_idx]
    g_n = clip.ground_R.T @ np.array([0.0, 1.0, 0.0], dtype=float)
    g_n /= max(float(np.linalg.norm(g_n)), 1e-9)
    y_floor = float(np.percentile(fk_init[:, foot_ki] @ g_n, 5)) if foot_ki else 0.0
    ground = (g_n, -y_floor)
    if clip.contact_pts is not None and clip.contact_pts.shape == (clip.T, 4):
        contacts_init = np.asarray(clip.contact_pts, dtype=bool)
    else:
        c_pts0, _ = clip.compute_contacts(tpl)
        contacts_init = np.asarray(c_pts0, dtype=bool)

    emit_event("fit.solve", "running", 0.48,
               f"spacetime/1 (init={best_name}, iters={st_cfg.max_iters}, flow={'ano' if grays else 'ne'}, kp_orig={kp_orig:.1f}px, kp_init={kp_before:.1f}px)")

    res = solve_spacetime(
        tpl, clip.root_pos, rr_init, q_init, kp_list, cams,
        height=clip.height, fps=clip.fps, grays=grays,
        ground=ground, contacts=contacts_init, cfg=st_cfg,
    )

    fitted_clip = MotionClip(
        frames=clip.frames, fps=clip.fps, q=res["q"],
        root_pos=res["root_pos"], root_rot=res["root_rot"],
        height=clip.height, ground_R=clip.ground_R, ground_d=clip.ground_d,
        solver="spacetime/1",
    )
    _, c_feet_init = fitted_clip.compute_contacts(tpl)
    fitted_clip.contact_feet = c_feet_init
    phys_stats: dict[str, Any] = {}
    if c.enable_physics:
        try:
            fitted_clip, phys_stats = refine_clip_physics(
                fitted_clip,
                steps=40,
                w_coll=60.0,
                w_foot=12.0,
                w_smooth=1.5,
                w_anchor=0.25,
                uv_obs=kp2d_arr,
                w_obs=sc_arr,
                cams=cams,
                w_reproj=14.0,
                silhouette_masks=sil_masks,
                grays=grays,
            )
            res["q"] = fitted_clip.q
            res["root_pos"] = fitted_clip.root_pos
            res["root_rot"] = fitted_clip.root_rot
        except Exception:
            pass

    kp_after = _median_kp_err(res["root_pos"], res["root_rot"], res["q"])

    explicit_out = _opt_path(c.out)
    out_path = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "motion_fit.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        frame=clip.frames,
        fps=np.array(clip.fps, dtype=np.float32),
        q_fit=res["q"].astype(np.float32),
        root_pos_fit=res["root_pos"].astype(np.float32),
        root_rot_fit=res["root_rot"].astype(np.float32),
        solver=np.array("spacetime/1"),
    )

    updated_in_place = False
    if c.in_place and npz_path is not None and npz_path.is_file():
        if kp_after <= kp_orig * 1.05 or kp_after <= 4.0:
            c_pts, c_feet = fitted_clip.compute_contacts(tpl)
            kp3d_new = km.fk_batch(res["root_pos"], res["root_rot"], res["q"], clip.height)["K"].astype(np.float32)
            with np.load(npz_path, allow_pickle=False) as d_old:
                merged = {k: d_old[k] for k in d_old.files}
            merged["q_fit"] = res["q"].astype(np.float32)
            merged["root_pos_fit"] = res["root_pos"].astype(np.float32)
            merged["root_rot_fit"] = res["root_rot"].astype(np.float32)
            merged["kp3d_fit"] = kp3d_new
            merged["contact_pts"] = c_pts
            merged["contact_feet"] = c_feet
            merged["solver"] = np.array("spacetime/1")
            tmp_p = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_p, **merged)
            tmp_p.replace(npz_path)
            updated_in_place = True

    prev_path = repo / "data" / "derived" / "editor" / "preview_frames.json"
    if c.enable_preview:
        export_clip_preview(tpl, fitted_clip, prev_path,
                            label=npz_path.stem if npz_path else "spacetime_demo",
                            arrays_npz=npz_path)

    phys_txt = (f", coll={phys_stats['coll_after_mm']:.1f}mm, slip={phys_stats['foot_slip_after_mm']:.1f}mm"
                if phys_stats else "")
    detail = f"spacetime/1 hotov: kp {kp_orig:.1f} -> {kp_after:.1f} px{phys_txt} (iters={res['iters']}, in_place={updated_in_place})"
    metrics: dict[str, Any] = {
        "out": str(out_path),
        "preview_file": str(prev_path),
        "frames": int(clip.T),
        "iters": int(res["iters"]),
        "kp_err_before_px": round(kp_orig, 2),
        "kp_err_after_px": round(kp_after, 2),
        "updated_in_place": updated_in_place,
        "cost_init": round(float(res["cost_init"]), 4),
        "cost_final": round(float(res["cost_final"]), 4),
        "proportions": {k: round(float(v), 4) for k, v in res.get("proportions", {}).items()},
        **phys_stats,
    }
    emit_event("fit.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="fit.done", detail=detail, out_path=out_path, metrics=metrics)


__all__ = [
    "BakeBodyConfig",
    "FitBodyConfig",
    "FitMotionConfig",
    "run_bake_body",
    "run_fit_body",
    "run_fit_motion",
]
