"""CLI motion fit, body fit, and body UV bake handlers for avatar_one.sdk.workflow."""

from __future__ import annotations

import json
import pathlib
import sys

from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)

_DEFAULT_REPO = pathlib.Path(__file__).resolve().parents[5]
REPO = _DEFAULT_REPO


def _get_repo() -> pathlib.Path:
    if REPO != _DEFAULT_REPO:
        return REPO
    main_mod = sys.modules.get("avatar_one.sdk.workflow.__main__")
    if main_mod is not None:
        main_repo = getattr(main_mod, "REPO", None)
        if main_repo is not None and main_repo != _DEFAULT_REPO:
            return main_repo
    return REPO


def _cmd_fit_motion(args) -> int:
    import numpy as np
    from avatar_one.sdk.core.motion import load_a4_warm_start
    from avatar_one.sdk.fit.spacetime import KinematicModel, SpaceTimeConfig, solve_spacetime
    from avatar_one.sdk.runtime.preview import _find_video_for_meta

    repo = _get_repo()
    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=16)

    emit_event("fit.init", "running", 0.1, f"načten klip T={clip.T} ({npz_path.stem if npz_path else 'demo'})")

    cams, kp_list, kp2d_arr, sc_arr = _build_cameras_and_kp2d(tpl, clip, npz_path)
    q_init = clip.q.copy()

    # Automatické dohledání FitNet m2s warm-startu, pokud uživatel nezadal vlastní --warm-start
    ws_path = pathlib.Path(args.warm_start) if args.warm_start else None
    if (ws_path is None or not ws_path.is_file()) and npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        seg_id = npz_path.name.replace(".arrays.npz", "")
        cand_ws = repo.parent / "ithaca-avatar4" / "data" / "export" / "a3" / "nn" / meta_dir.name / f"{seg_id}.nn.npz"
        if cand_ws.is_file():
            ws_path = cand_ws
    if ws_path is not None and ws_path.is_file():
        ws = load_a4_warm_start(ws_path, clip.frames, np.eye(3), np.zeros(3), 0.0)
        if ws is not None and ws["q"].shape == q_init.shape:
            q_init = ws["q"]
            emit_event("fit.warm_start", "running", 0.25, f"aplikován FitNet warm-start ({ws['source']}: {ws_path.name})")
    elif not (npz_path and npz_path.is_file()):
        rng = np.random.default_rng(42)
        q_init = q_init + rng.normal(0.0, 0.08, size=q_init.shape)

    # Načtení šedotónových snímků + konturových masek z reálného videa (pro DIS tok a per-joint 3D spline vyhlazení)
    grays = None
    sil_masks = None
    v_found = None
    if npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        v_found = _find_video_for_meta(meta_dir, meta_dir.name)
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
                from avatar_one.sdk.nn.masks import extract_foreground_masks
                fg = extract_foreground_masks(v_found, [int(fn) for fn in clip.frames])
                m_list = [fg.masks.get(int(fn)) for fn in clip.frames]
                if all(m is not None for m in m_list):
                    sil_masks = m_list
                    emit_event("fit.masks", "running", 0.40,
                               f"konturové masky ({fg.source}, {len(sil_masks)} snímků) pro per-joint 3D spline")
            except Exception:
                sil_masks = None

    # Změříme 2D chybu klíčových bodů před fitem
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
    kp_before = _median_kp_err(clip.root_pos, clip.root_rot, q_init)

    # Multi-start výběr základního postavení a náklonu před fitem (vzpřímený postoj + varianty náklonu pánve/trupu)
    from scipy.spatial.transform import Rotation as _Rot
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
        # Lehká preference vzpřímeného základního postavení bez zkroucení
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

    cfg = SpaceTimeConfig(
        max_iters=int(args.max_iters),
        fit_proportions=bool(args.fit_proportions),
        use_viterbi=False if not (npz_path and npz_path.is_file()) else True,
        max_tilt_rate_deg_s=float(getattr(args, "max_tilt_rate", 20.0)),
        auto_tilt_rate=not bool(getattr(args, "no_auto_tilt_rate", False)),
    )

    # Odhad roviny podlahy (ground) a kontaktů chodidel pro fyzikální omezení podlahy v spacetime/1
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
               f"spacetime/1 (init={best_name}, iters={cfg.max_iters}, flow={'ano' if grays else 'ne'}, kp_orig={kp_orig:.1f}px, kp_init={kp_before:.1f}px)")

    res = solve_spacetime(
        tpl, clip.root_pos, rr_init, q_init, kp_list, cams,
        height=clip.height, fps=clip.fps, grays=grays,
        ground=ground, contacts=contacts_init, cfg=cfg,
    )

    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.fit.physics_losses import refine_clip_physics
    from avatar_one.sdk.runtime.preview import export_clip_preview
    fitted_clip = MotionClip(
        frames=clip.frames, fps=clip.fps, q=res["q"],
        root_pos=res["root_pos"], root_rot=res["root_rot"],
        height=clip.height, ground_R=clip.ground_R, ground_d=clip.ground_d,
        solver="spacetime/1",
    )
    c_pts_init, c_feet_init = fitted_clip.compute_contacts(tpl)
    fitted_clip.contact_feet = c_feet_init
    phys_stats: dict = {}
    if not getattr(args, "no_physics", False):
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

    # Přepočet 2D chyby a uložení motion_fit.npz AŽ PO fyzikální rafinaci!
    kp_after = _median_kp_err(res["root_pos"], res["root_rot"], res["q"])

    out_path = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "motion_fit.npz")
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

    # Atomický zápis zpět do zdrojového .arrays.npz při --in-place (jen pokud zlepšil nebo udržel přesnost!)
    updated_in_place = False
    if getattr(args, "in_place", False) and npz_path is not None and npz_path.is_file():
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
    if not getattr(args, "no_preview", False):
        export_clip_preview(tpl, fitted_clip, prev_path,
                            label=npz_path.stem if npz_path else "spacetime_demo",
                            arrays_npz=npz_path)

    phys_txt = (f", coll={phys_stats['coll_after_mm']:.1f}mm, slip={phys_stats['foot_slip_after_mm']:.1f}mm"
                if phys_stats else "")
    emit_event(
        "fit.done", "ok", 1.0,
        f"spacetime/1 hotov: kp {kp_orig:.1f} -> {kp_after:.1f} px{phys_txt} (iters={res['iters']}, in_place={updated_in_place})",
        {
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
        },
    )
    return 0


def _cmd_fit_body(args) -> int:
    import numpy as np
    from avatar_one.sdk.fit.spacetime import PROP_GROUPS, optimize_clip_proportions
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip

    repo = _get_repo()
    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)

    emit_event("body.init", "running", 0.15, f"analyzuji postavu a gesta (T={clip.T})")

    cams, _, kp2d, sc = _build_cameras_and_kp2d(tpl, clip, npz_path)
    # Odhad výšky postavy v obraze (px) pro vážení proporcí
    valid_y = kp2d[..., 1][sc > 0.25]
    person_h = np.full(clip.T, max(float(np.ptp(valid_y)) if valid_y.size > 2 else 400.0, 120.0), dtype=float)
    kp_w = np.where(sc > 0.25, sc, 0.0)

    proportions = {g[0]: 1.0 for g in PROP_GROUPS}
    if clip.T >= 4 and np.any(kp_w > 0):
        _, proportions = optimize_clip_proportions(
            tpl, clip.root_pos, clip.root_rot, clip.q, kp2d, kp_w, person_h, cams, clip.height,
        )
    emit_event("body.proportions", "running", 0.6, "proporce postavy optimalizovány",
               {"proportions": {k: round(float(v), 4) for k, v in proportions.items()}})

    gestures = extract_gestures_from_clip(tpl, clip)
    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else project.body_dir
    else:
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else (repo / "data" / "derived" / "editor" / "body")
    out_dir.mkdir(parents=True, exist_ok=True)
    prop_file = out_dir / "proportions.json"
    gest_file = out_dir / "gestures.json"
    prop_file.write_text(json.dumps({"format": "ithaca-proportions/1", "proportions": proportions},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    gest_file.write_text(json.dumps(gestures, ensure_ascii=False, indent=2), encoding="utf-8")

    # Fit 3D tvaru DQS meshe (`bone` + `girth`) proti Přesnému obrysu z reálného videa
    bone_opt, girth_opt, shape_metrics = None, None, {}
    from avatar_one.sdk.runtime.preview import _find_base_rig, _find_video_for_meta, export_clip_preview
    rig_p = _find_base_rig()
    v_found = ""
    if npz_path is not None and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        v_found = _find_video_for_meta(meta_dir, meta_dir.name)
    if rig_p is not None and v_found and pathlib.Path(v_found).is_file():
        import cv2
        from avatar_one.sdk.fit.body_shape import fit_dqs_body_shape
        from avatar_one.sdk.nn.mesh import Mesh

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
                from avatar_one.sdk.nn.masks import extract_foreground_masks
                fg_res = extract_foreground_masks(v_found, [int(f) for f in clip.frames], max_width=480, threads=2)
                if fg_res.source != "opencv_fallback":
                    fg_masks = [fg_res.masks.get(int(f)) for f in clip.frames]
            except Exception:
                pass
            mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
            bs_res = fit_dqs_body_shape(mesh, clip, cams, frames_bgr, n_views=6, steps=35, masks=fg_masks)
            bone_opt, girth_opt = bs_res.bone, bs_res.girth
            v_stem = pathlib.Path(v_found).stem
            bs_dict = {"video": v_stem, **bs_res.to_dict()}
            bs_json = json.dumps(bs_dict, ensure_ascii=False, indent=2)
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
    ev_payload = {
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
    emit_event(
        "body.done", "ok", 1.0,
        f"nalezeno {len(gestures['gestures'])} gest{shape_txt}",
        ev_payload,
    )
    return 0


def _cmd_bake_body(args) -> int:
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.texture.body_bake import bake_body_texture, generate_body_bump_map
    from avatar_one.sdk.runtime.preview import _find_base_rig, _find_video_for_meta, resolve_body_shape

    repo = _get_repo()
    tpl = _default_template()
    rig = _find_base_rig()
    if rig is None:
        emit_event("bake.error", "error", 1.0, "nenalezen base_rig.npz")
        return 1
    npz_path = pathlib.Path(args.arrays) if args.arrays else (
        repo.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "meta" / "101-shortclip-pose-mode" / "segments" / "0-105.arrays.npz"
    )
    if not npz_path.is_file():
        emit_event("bake.error", "error", 1.0, f"chybí arrays.npz: {npz_path}")
        return 1
    meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
    v_found = args.video or _find_video_for_meta(meta_dir, meta_dir.name)
    if not v_found or not pathlib.Path(v_found).is_file():
        emit_event("bake.error", "error", 1.0, "nenalezeno zdrojové video pro UV bake")
        return 1

    emit_event("bake.init", "running", 0.15, f"zapékám 360° UV texturu celého 3D těla z {pathlib.Path(v_found).name}")
    # Sloučíme všechny segmenty téhož videa (např. 0-105 + 105-210) pro plné 360° pokrytí předku, boků i zad!
    seg_files = sorted(npz_path.parent.glob("*.arrays.npz")) if npz_path.parent.name == "segments" else [npz_path]
    all_clips = [_load_clip_from_arrays_npz(sf) for sf in seg_files]
    all_cams: list = []
    for sf, cl in zip(seg_files, all_clips):
        c_s, _, _, _ = _build_cameras_and_kp2d(tpl, cl, sf)
        all_cams.extend(c_s)
    from avatar_one.sdk.core import MotionClip
    clip = MotionClip(
        frames=np.concatenate([c.frames for c in all_clips]),
        fps=all_clips[0].fps,
        q=np.concatenate([c.q for c in all_clips], axis=0),
        root_pos=np.concatenate([c.root_pos for c in all_clips], axis=0),
        root_rot=np.concatenate([c.root_rot for c in all_clips], axis=0),
        height=all_clips[0].height,
        solver=all_clips[0].solver,
    )
    cams = all_cams

    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        bone, girth = project.load_body_shape()
    else:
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
                            resolution=int(args.resolution), n_views=int(args.views))
    if args.out:
        out_p = pathlib.Path(args.out)
    elif project is not None:
        out_p = project.body_texture_path
    else:
        out_p = repo / "data" / "derived" / "editor" / "body_texture_uv.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), res.texture_bgr)
    bump_p = out_p.with_name(out_p.stem + "_bump.png")
    cv2.imwrite(str(bump_p), generate_body_bump_map(res.texture_bgr))
    ev_payload = {"texture_file": str(out_p), "coverage_pct": res.coverage_pct, "views_used": res.views_used}
    if project is not None:
        project.update_stage(
            "bake_body",
            "ok",
            metrics={
                "coverage_pct": float(res.coverage_pct),
                "views_used": int(res.views_used),
                "resolution": int(args.resolution),
            },
            source_video=str(v_found),
        )
        ev_payload["avatar_id"] = project.avatar_id
    emit_event("bake.done", "ok", 1.0,
               f"UV textura těla zapečena ({res.coverage_pct:.1f}% pokrytí, {res.views_used} pohledů) -> {out_p.name}",
               ev_payload)
    return 0
