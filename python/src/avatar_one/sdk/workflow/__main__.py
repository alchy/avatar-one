"""CLI vstupní bod `python -m avatar_one.sdk.workflow` (volá i C++ editor `avatar-one-gui`).

Všechny těžké importy (numpy, torch, cv2) jsou líné uvnitř příkazů, aby `--version` a `list-actions`
fungovaly okamžitě i pod holým systémovým Pythonem.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from avatar_one.sdk import VERSION
from avatar_one.sdk.workflow import emit_event

REPO = pathlib.Path(__file__).resolve().parents[5]

EDITOR_ACTIONS: list[dict] = [
    {
        "id": "scan-clips",
        "label": "Najít reálné klipy a videa",
        "tab": "workflow",
        "description": "Prohledá pracovní složky a vypíše seznam dostupných reálných .arrays.npz klipů a videí.",
        "args": ["--root", "--out"],
    },
    {
        "id": "export-preview",
        "label": "Export 3D náhledu",
        "tab": "motion",
        "description": "Vyexportuje reálnou 3D trajektorii 25 kloubů a mimiky (ithaca-preview/1) pro 3D přehrávač v editoru.",
        "args": ["--arrays", "--program", "--out"],
    },
    {
        "id": "fit-motion",
        "label": "Fit pohybu (spacetime/1)",
        "tab": "motion",
        "description": "Časoprostorový fit pohybu nad .arrays.npz (nebo demo klipem) s volitelným warm-startem a proporcemi.",
        "args": ["--arrays", "--warm-start", "--fit-proportions", "--max-iters", "--out"],
    },
    {
        "id": "fit-body",
        "label": "Fit proporcí a extrakce gest",
        "tab": "motion",
        "description": "Optimalizuje proporce postavy z klipu a extrahuje knihovnu gest (rukou, hlavy, lokomoce).",
        "args": ["--arrays", "--out-dir"],
    },
    {
        "id": "train-nn",
        "label": "Učení FitNet (teacher)",
        "tab": "nn",
        "description": "Destilace neuronové sítě FitNet z kanonických spacetime/1 klipů (živý průběh loss).",
        "args": ["--arrays", "--steps", "--lr", "--ckpt-in", "--out"],
    },
    {
        "id": "infer-nn",
        "label": "Predikce FitNet + 3D náhled",
        "tab": "nn",
        "description": "Rychlá predikce FitNet + refine.py nad .arrays.npz a export preview_frames.json pro srovnání se spacetime/1.",
        "args": ["--arrays", "--ckpt", "--refine", "--out"],
    },
    {
        "id": "fit-head",
        "label": "Fit 3D hlavy a 4K textury",
        "tab": "head",
        "description": "Multi-view C2 fit 3D tvaru hlavy nad sdíleným HeadPoseTrack + volitelný 4K direct UV bake.",
        "args": ["--meta-dir", "--video", "--template-mesh", "--max-views", "--bake-res", "--out-dir"],
    },
    {
        "id": "run-behavior",
        "label": "Spustit chování a výrazy",
        "tab": "behavior",
        "description": "Provede programovatelný scénář chování (ithaca-behavior/1) nad AvatarRuntime a streamuje výrazy/gesta.",
        "args": ["--program", "--clip", "--fps", "--out"],
    },
    {
        "id": "runtime-demo",
        "label": "RT náhled (AvatarIntent/1)",
        "tab": "brain",
        "description": "Vertikální průřez: MotionClip + AvatarIntent/1 -> RT tělo, Look-At, visemy a AvatarPerception/1.",
        "args": ["--clip", "--intent", "--frames", "--fps"],
    },
]


from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)


def _cmd_list_actions(_args) -> int:
    payload = {
        "format": "ithaca-actions/1",
        "version": VERSION,
        "actions": EDITOR_ACTIONS,
    }
    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


def _cmd_list_avatars(args) -> int:
    from avatar_one.sdk.workflow.project import list_projects

    root = pathlib.Path(args.root) if getattr(args, "root", "") else REPO
    projects = list_projects(root)
    payload = {
        "format": "ithaca-avatars/1",
        "count": len(projects),
        "avatars": projects,
    }
    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


# --------------------------------------------------------------------------- 2) fit-motion

def _cmd_fit_motion(args) -> int:
    import numpy as np
    from avatar_one.sdk.core.motion import load_a4_warm_start
    from avatar_one.sdk.fit.spacetime import KinematicModel, SpaceTimeConfig, solve_spacetime
    from avatar_one.sdk.runtime.preview import _find_video_for_meta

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
        cand_ws = REPO.parent / "ithaca-avatar4" / "data" / "export" / "a3" / "nn" / meta_dir.name / f"{seg_id}.nn.npz"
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

    out_path = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "motion_fit.npz")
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

    prev_path = REPO / "data" / "derived" / "editor" / "preview_frames.json"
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


# --------------------------------------------------------------------------- 3) fit-body

def _cmd_fit_body(args) -> int:
    import numpy as np
    from avatar_one.sdk.fit.spacetime import PROP_GROUPS, optimize_clip_proportions
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip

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

        project = get_project(REPO, avatar_id)
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else project.body_dir
    else:
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else (REPO / "data" / "derived" / "editor" / "body")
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

    prev_path = REPO / "data" / "derived" / "editor" / "preview_frames.json"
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


# --------------------------------------------------------------------------- 4) train-nn

def _cmd_train_nn(args) -> int:
    import numpy as np
    from avatar_one.sdk.nn import Kin, discover_corpus_clips, find_default_checkpoint, train_on_clips

    tpl = _default_template()
    kin = Kin(tpl)
    explicit_paths = [pathlib.Path(p) for p in (args.arrays or []) if p and pathlib.Path(p).is_file()]
    use_all = bool(getattr(args, "all", False))
    idx_file = REPO / "data" / "derived" / "editor" / "clips_index.json"

    clip_weights: list[float] | None = None
    clip_ids: list[str] | None = None
    if use_all:
        paths, weights, ids = discover_corpus_clips(idx_file, extra_clips=explicit_paths)
        if paths:
            clip_inputs: list = paths
            clip_weights = weights
            clip_ids = ids
        else:
            clip_inputs = explicit_paths
    elif explicit_paths:
        # Při doučování vybraných klipů přimícháme i replay korpusu (pokud není --no-replay)
        if not bool(getattr(args, "no_replay", False)) and idx_file.is_file():
            paths, weights, ids = discover_corpus_clips(idx_file, extra_clips=explicit_paths, extra_boost=3.0)
            clip_inputs = paths if paths else explicit_paths
            clip_weights = weights if paths else None
            clip_ids = ids if paths else None
        else:
            clip_inputs = explicit_paths
    else:
        clip = _make_demo_clip(tpl, n_frames=16)
        cams, _, kp2d, sc = _build_cameras_and_kp2d(tpl, clip, None)
        cam_tuple = (
            np.array([c.f for c in cams], dtype=np.float32),
            np.array([c.cx for c in cams], dtype=np.float32),
            np.array([c.cy for c in cams], dtype=np.float32),
        )
        clip_inputs = [(clip, kp2d.astype(np.float32), sc.astype(np.float32), cam_tuple)]

    steps = max(1, int(args.steps))
    out_path = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "fitnet_teacher.pt")

    # Kumulativní navázání: výchozí ckpt_in = předchozí out_path (nebo výchozí m2s.pt), pokud není --scratch
    ckpt_in = None
    if not bool(getattr(args, "scratch", False)):
        if getattr(args, "ckpt_in", ""):
            ckpt_in = pathlib.Path(args.ckpt_in)
        elif out_path.is_file():
            ckpt_in = out_path
        else:
            ckpt_in = find_default_checkpoint()

    resume_tag = f"resume={ckpt_in.name}" if (ckpt_in and pathlib.Path(ckpt_in).is_file()) else "scratch"
    emit_event("nn.init", "running", 0.1, f"kumulativní FitNet trénink ({len(clip_inputs)} klipů, steps={steps}, {resume_tag})")

    def _on_step(step: int, total: int, metrics: dict[str, float]) -> None:
        if step == 1 or step == total or step % max(1, total // 4) == 0:
            tot = float(metrics.get("total", 0.0))
            emit_event(
                "nn.train", "running" if step < total else "ok",
                0.15 + 0.8 * (step / max(total, 1)),
                f"step {step}/{total} loss={tot:.4f}",
                {"step": step, "steps": total, "loss": round(tot, 5)},
            )

    summary = train_on_clips(
        clip_inputs,
        steps=steps,
        lr=float(args.lr),
        ckpt_in=ckpt_in,
        ckpt_out=out_path,
        on_step=_on_step,
        kin=kin,
        clip_weights=clip_weights,
        clip_ids=clip_ids,
        threads=4,
    )

    emit_event(
        "nn.done", "ok", 1.0,
        f"FitNet uložen ({out_path.name}): {summary['n_clips']} klipů, celkem {summary['total_steps']} kroků ({summary['runs']} běhů), loss {summary['loss_start']:.4f} -> {summary['loss_end']:.4f}",
        {"checkpoint": str(out_path), "loss_first": round(float(summary["loss_start"]), 5),
         "loss_last": round(float(summary["loss_end"]), 5), "n_clips": int(summary["n_clips"]),
         "n_unique_clips": int(summary["n_unique_clips"]), "total_steps": int(summary["total_steps"]),
         "runs": int(summary["runs"])},
    )
    return 0


# --------------------------------------------------------------------------- 5) fit-head

def _cmd_run_behavior(args) -> int:
    import numpy as np
    from avatar_one.sdk.runtime import AvatarRuntime
    from avatar_one.sdk.runtime.behavior import BehaviorProgram

    tpl = _default_template()
    prog_path = pathlib.Path(args.program) if args.program else (REPO / "examples" / "behaviors" / "studio_welcome.json")
    prog = BehaviorProgram.load(prog_path)
    clip = _load_clip_from_arrays_npz(pathlib.Path(args.clip)) if args.clip else None
    rt = AvatarRuntime(tpl, clip=clip)

    emit_event("behavior.init", "running", 0.05,
               f"scénář '{prog.name}' ({len(prog.cues)} kroků, {len(prog.rules)} pravidel)")

    fps = max(float(args.fps), 1.0)
    dt = 1.0 / fps
    n_frames = max(1, int(np.ceil(prog.duration_s() * fps)))
    cue_idx = 0
    qs, rps, rrs, jaws, blinks, face_seq = [], [], [], [], [], []
    report_every = max(1, n_frames // 6)

    for i in range(n_frames):
        while cue_idx < len(prog.cues) and prog.cues[cue_idx].t_s <= rt.t_s + 1e-6:
            intent = prog.cues[cue_idx].to_intent(turn_id=cue_idx + 1)
            print(intent.to_ndjson(), file=sys.stdout, flush=True)
            rt.apply_intent(intent)
            cue_idx += 1
        rf = rt.step(dt)
        qs.append(rf.pose.q)
        rps.append(rf.pose.root_pos)
        rrs.append(rf.pose.root_rot)
        jaws.append(rf.face.jaw_open)
        blinks.append(rf.face.blink)
        smile = 0.5 * (rf.face.smile_l + rf.face.smile_r)
        face_seq.append({
            "jaw_open": rf.face.jaw_open,
            "smile": smile,
            "brow_raise": 0.5 * (rf.face.brow_raise_l + rf.face.brow_raise_r),
            "blink": rf.face.blink,
            "gaze_yaw": rf.face.gaze_yaw_rad,
            "gaze_pitch": rf.face.gaze_pitch_rad,
        })
        for ev in rf.events:
            print(json.dumps(ev.to_dict(), ensure_ascii=False), file=sys.stdout, flush=True)
        if i == 0 or i == n_frames - 1 or (i % report_every == 0):
            smile = 0.5 * (rf.face.smile_l + rf.face.smile_r)
            emit_event(
                "behavior.step", "running" if i < n_frames - 1 else "ok",
                0.1 + 0.85 * ((i + 1) / n_frames),
                f"t={rf.t_s:.2f}s viseme={rf.face.active_viseme} jaw={rf.face.jaw_open:.2f} smile={smile:.2f}",
                {
                    "t_s": round(rf.t_s, 3),
                    "jaw_open": round(rf.face.jaw_open, 3),
                    "smile": round(smile, 3),
                    "brow_raise_l": round(rf.face.brow_raise_l, 3),
                    "brow_raise_r": round(rf.face.brow_raise_r, 3),
                    "blink": round(rf.face.blink, 3),
                    "gaze_yaw": round(rf.face.gaze_yaw_rad, 3),
                    "gaze_pitch": round(rf.face.gaze_pitch_rad, 3),
                },
            )

    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.runtime.preview import export_clip_preview
    beh_clip = MotionClip(
        frames=np.arange(n_frames, dtype=int), fps=fps,
        q=np.asarray(qs, dtype=float),
        root_pos=np.asarray(rps, dtype=float),
        root_rot=np.asarray(rrs, dtype=float),
        solver="behavior/1",
    )

    out_is_json = bool(args.out and str(args.out).lower().endswith(".json"))
    if args.out and not out_is_json:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            q=np.asarray(qs, dtype=np.float32),
            jaw_open=np.asarray(jaws, dtype=np.float32),
            blink=np.asarray(blinks, dtype=np.float32),
            fps=np.array(fps, dtype=np.float32),
        )

    prev_path = pathlib.Path(args.out) if out_is_json else (REPO / "data" / "derived" / "editor" / "preview_frames.json")
    export_clip_preview(tpl, beh_clip, prev_path, face_seq=face_seq, label=f"behavior:{prog.name}")

    emit_event("behavior.done", "ok", 1.0,
               f"scénář '{prog.name}' dokončen ({n_frames} snímků, max_jaw={max(jaws):.2f})",
               {"program": prog.name, "frames": n_frames, "max_jaw": round(float(max(jaws)), 3),
                "preview_file": str(prev_path)})
    return 0


# --------------------------------------------------------------------------- 7) scan-clips & export-preview

def _cmd_scan_clips(args) -> int:
    from avatar_one.sdk.runtime.preview import scan_available_clips

    roots = []
    if args.root:
        roots.append(pathlib.Path(args.root))
    else:
        roots.extend([
            REPO / "data" / "derived",
            REPO.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "meta",
        ])
    index = scan_available_clips(roots)
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        default_out = REPO / "data" / "derived" / "editor" / "clips_index.json"
        default_out.parent.mkdir(parents=True, exist_ok=True)
        default_out.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(index, ensure_ascii=False), file=sys.stdout, flush=True)
    emit_event("clips.done", "ok", 1.0, f"nalezeno {index['count']} reálných klipů",
               {"count": index["count"], "index_file": str(args.out or (REPO / "data" / "derived" / "editor" / "clips_index.json"))})
    return 0


def _cmd_export_preview(args) -> int:
    import shutil
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)
    if getattr(args, "with_mirror", False):
        from avatar_one.sdk.nn.kin import Kin
        from avatar_one.sdk.nn.train import concat_orig_and_mirror_clip
        clip = concat_orig_and_mirror_clip(clip, Kin(tpl))
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_frames.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    bone_shape, girth_shape = None, None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(REPO, avatar_id)
        bone_shape, girth_shape = project.load_body_shape()

    av = getattr(args, "avatar", "")
    if av:
        av_p = pathlib.Path(av)
        if not av_p.is_file():
            cand = REPO / "data" / "derived" / "editor" / "avatars" / (av if av.endswith(".png") else f"{av}.png")
            if cand.is_file():
                av_p = cand
        if av_p.is_file():
            dst_tex = out_p.parent / "body_texture_uv.png"
            if av_p.resolve() != dst_tex.resolve():
                shutil.copy2(av_p, dst_tex)

    emit_event("preview.export", "running", 0.5, f"Export 3D mesh & video overlay ({npz_path.stem if npz_path else 'demo'})...")
    payload = export_clip_preview(
        tpl, clip, out_p, gestures=gestures,
        label=npz_path.stem if npz_path else "demo",
        arrays_npz=npz_path,
        video_path=args.video or None,
        bone_shape=bone_shape,
        girth_shape=girth_shape,
        head_bank_dir=getattr(args, "head_bank", "") or None,
    )
    ev_payload = {
        "preview_file": str(out_p),
        "frames": int(clip.T),
        "gesture_count": len(gestures),
        "has_video_overlay": bool(payload["has_video_overlay"]),
    }
    if project is not None:
        ev_payload["avatar_id"] = project.avatar_id
    emit_event("preview.done", "ok", 1.0,
               f"vyexportován 3D náhled ({clip.T} snímků, {len(gestures)} gest, overlay={'ano' if payload['has_video_overlay'] else 'ne'}) -> {out_p.name}",
               ev_payload)
    return 0


def _cmd_infer_nn(args) -> int:
    import numpy as np
    from avatar_one.sdk.nn import find_default_checkpoint, infer_on_arrays, load_body_shape
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    ckpt_path = find_default_checkpoint(args.ckpt if args.ckpt else None)
    ckpt_label = ckpt_path.name if ckpt_path else "untrained"
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_frames.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    video_stem = None
    if getattr(args, "video", ""):
        video_stem = pathlib.Path(args.video).stem
    elif npz_path and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        video_stem = meta_dir.name
    live_label = f"{video_stem}/{npz_path.stem}" if (video_stem and npz_path) else (npz_path.stem if npz_path else "demo")

    emit_event("infer.init", "running", 0.08,
               f"FitNet inference ({live_label}, ckpt={ckpt_label}, refine={args.refine})")
    if npz_path and npz_path.is_file():
        use_live = not bool(getattr(args, "no_live_preview", False))

        def _on_infer_progress(meta: dict) -> None:
            if meta.get("skipped"):
                return
            phase = str(meta.get("phase", "Infer"))
            st = int(meta.get("step", 1))
            tot = int(meta.get("total_steps", 1))
            prog = float(meta.get("progress", 0.5))
            iou = float(meta.get("iou_pct", 0.0))
            kpe = float(meta.get("kp_err_px", 0.0))
            emit_event(
                "nn.infer",
                "running",
                prog,
                f"{phase} [{st}/{tot}] · IoU {iou:.1f}% · kp {kpe:.1f}px",
                {"iou_pct": iou, "kp_err_px": kpe, "step": st, "total_steps": tot},
            )

        clip = infer_on_arrays(
            npz_path, ckpt_path=ckpt_path, refine_steps=args.refine, threads=2, template=tpl,
            video_path=getattr(args, "video", "") or None,
            on_progress=_on_infer_progress,
            progress_every=int(getattr(args, "progress_every", 2) or 2),
            live_dir=out_p.parent if use_live else None,
            live_label=live_label,
        )
        label = f"{npz_path.stem} (FitNet {ckpt_path.stem if ckpt_path else 'init'})"
    else:
        clip = _make_demo_clip(tpl, n_frames=24)
        clip.solver = "fitnet/1+demo"
        label = "demo (FitNet)"
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]

    from avatar_one.sdk.runtime.preview import export_clip_preview, resolve_body_shape

    # Tvar těla pro přesný DQS mesh: 1) explicitní --body-shape, 2) sjednocené body_shape.json pro dané video, 3) FitNet odhad

    extra_dirs: list[pathlib.Path] = []
    if npz_path and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        extra_dirs.extend([meta_dir, npz_path.parent])

    bone_shape, girth_shape, bs_p = resolve_body_shape(
        base_dir=out_p.parent,
        video_stem=video_stem,
        explicit_path=getattr(args, "body_shape", "") or None,
        extra_dirs=extra_dirs,
        strict_video=True,
    )
    bs_src = bs_p.name if bs_p is not None else "default"
    explicit_bs = bool(getattr(args, "body_shape", ""))
    # Odmítnout rozbitý cached body_shape.json (např. starý 001-walk.json s iou_after=0.385!)
    if bone_shape is not None and not explicit_bs and bs_p is not None and bs_p.is_file():
        try:
            bs_meta = json.loads(bs_p.read_text(encoding="utf-8"))
            if float(bs_meta.get("iou_after", 1.0)) < 0.65:
                bone_shape, girth_shape, bs_src = None, None, "fitnet"
        except Exception:
            pass
    if (bone_shape is None or (not explicit_bs and clip.meta.get("silhouette_refined"))) and isinstance(clip.meta, dict) and "fitnet_shape" in clip.meta:
        fs = clip.meta["fitnet_shape"]
        bone_shape = np.asarray(fs["bone_vec"], dtype=np.float32)
        girth_shape = np.asarray(fs["girth_vec"], dtype=np.float32)
        bs_src = "fitnet+sil" if clip.meta.get("silhouette_refined") else "fitnet"

    emit_event("nn.infer", "running", 0.96, f"Export 3D mesh & video overlay ({live_label})...")
    payload = export_clip_preview(
        tpl, clip, out_p, gestures=gestures, label=label,
        arrays_npz=npz_path,
        video_path=getattr(args, "video", "") or None,
        bone_shape=bone_shape,
        girth_shape=girth_shape,
    )
    emit_event("infer.done", "ok", 1.0,
               f"FitNet 3D náhled ({clip.T} snímků, {len(gestures)} gest, {clip.solver}, shape={bs_src}) -> {out_p.name}",
               {"preview_file": str(out_p), "frames": int(clip.T), "solver": clip.solver,
                "ckpt": str(ckpt_path) if ckpt_path else "", "shape_source": bs_src,
                "has_video_overlay": bool(payload.get("has_video_overlay", False)),
                "gesture_count": len(gestures)})
    return 0


# --------------------------------------------------------------------------- 7) runtime-demo

def _cmd_runtime_demo(args) -> int:
    from avatar_one.sdk.events import AvatarIntent
    from avatar_one.sdk.runtime import AvatarRuntime

    tpl = _default_template()
    clip = _load_clip_from_arrays_npz(pathlib.Path(args.clip)) if args.clip else None
    rt = AvatarRuntime(tpl, clip=clip)

    emit_event("runtime.init", "ok", 0.1, f"template={tpl.id}, clip={'ano' if clip else 'neutral'}")

    intent = AvatarIntent(
        turn_id=1, phase="speaking", lang="cs",
        spoken_text="Ahoj, vítám tě ve virtuálním studiu.",
        stance="confident", polarity="yes", gesture_hint="nod", gaze_hint="user",
        confidence=0.95,
        visemes=[
            {"t": 0.0, "viseme": "AA", "weight": 0.85},
            {"t": 0.2, "viseme": "OH", "weight": 0.75},
            {"t": 0.4, "viseme": "EE", "weight": 0.70},
            {"t": 0.65, "viseme": "AA", "weight": 0.80},
            {"t": 0.9, "viseme": "REST", "weight": 0.0},
        ],
        mood={"valence": 0.6, "brow_raise_l": 0.25, "brow_raise_r": 0.25, "phrase_end_t_s": 0.95},
    )
    if args.intent:
        intent = AvatarIntent.from_dict(json.loads(pathlib.Path(args.intent).read_text(encoding="utf-8")))

    print(intent.to_ndjson(), file=sys.stdout, flush=True)
    rt.apply_intent(intent)

    dt = 1.0 / max(args.fps, 1.0)
    max_jaw = 0.0
    for i in range(args.frames):
        rf = rt.step(dt)
        max_jaw = max(max_jaw, rf.face.jaw_open)
        for ev in rf.events:
            print(json.dumps(ev.to_dict(), ensure_ascii=False), file=sys.stdout, flush=True)
        if i in (args.frames // 2, args.frames - 1):
            emit_event(
                "runtime.step", "running" if i < args.frames - 1 else "ok",
                (i + 1) / max(args.frames, 1),
                f"t={rf.t_s:.2f}s viseme={rf.face.active_viseme} jaw={rf.face.jaw_open:.2f}",
                {"jaw_open": rf.face.jaw_open, "blink": rf.face.blink, "max_jaw": round(max_jaw, 3)},
            )
    return 0


from avatar_one.sdk.workflow.cli_head import _cmd_fit_head, _cmd_render_head
from avatar_one.sdk.workflow.cli_export import (
    _cmd_bake_body,
    _cmd_demo_tour,
    _cmd_export_glb,
    _cmd_export_video,
    _cmd_gen_motion,
    _cmd_import_video,
)


def _cmd_train_muscle_rl(args) -> int:
    from avatar_one.sdk.nn.kin import Kin
    from avatar_one.sdk.nn.muscle_rl import train_muscle_walk_rl
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    tpl = _default_template()
    npz_p = pathlib.Path(args.arrays)
    ref_clip = _load_clip_from_arrays_npz(npz_p)
    emit_event("muscle_rl.init", "running", 0.1,
               f"RL fyzikální chůze s 20 pseudo-svaly ({npz_p.stem}, ep={args.episodes}, steps={args.steps})")
    rollout, stats = train_muscle_walk_rl(
        ref_clip,
        episodes=int(args.episodes),
        max_steps=int(args.steps),
        lr=float(args.lr),
        kin=Kin(tpl),
    )
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_muscle_rl.json")
    gestures = extract_gestures_from_clip(tpl, rollout)["gestures"]
    export_clip_preview(
        tpl, rollout, out_p, gestures=gestures,
        label=f"{npz_p.stem}_muscle_rl",
        arrays_npz=None,
    )
    verdict = "JDE DÁL BEZ PÁDU" if not stats["fallen_after"] else f"SPADL v kroku {stats['steps_after']}"
    emit_event("muscle_rl.done", "ok", 1.0,
               f"RL hotovo ({verdict}): před={stats['steps_before']}/{stats['max_steps']} ({'pád' if stats['fallen_before'] else 'ok'}, {stats['dist_before_m']:.2f}m) -> po={stats['steps_after']}/{stats['max_steps']} ({stats['dist_after_m']:.2f}m, F={stats['mean_force_N']:.0f}N)",
               stats)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=f"avatar-one SDK workflow CLI (v{VERSION})")
    ap.add_argument("--version", action="store_true", help="Vypíše verzi SDK")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list-actions", help="Vypíše JSON seznam všech podporovaných akcí editoru")

    p_la = sub.add_parser("list-avatars", help="Vypíše JSON seznam všech per-subject projektů v data/avatars/")
    p_la.add_argument("--root", type=str, default="", help="Volitelná kořenová složka repozitáře")

    p_sc = sub.add_parser("scan-clips", help="Najde dostupné reálné .arrays.npz klipy a videa")
    p_sc.add_argument("--root", type=str, default="", help="Volitelná kořenová složka k prohledání")
    p_sc.add_argument("--out", type=str, default="", help="Volitelná cesta k uložení clips_index.json")

    p_ep = sub.add_parser("export-preview", help="Vyexportuje 3D trajektorii 25 kloubů, kapslí těla a video overlay do preview_frames.json")
    p_ep.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ep.add_argument("--video", type=str, default="", help="Volitelná cesta k reálnému videu pro overlay s konturou")
    p_ep.add_argument("--avatar", type=str, default="", help="Volitelný název (avatar_100/101/102) nebo cesta k zapečené UV textuře těla")
    p_ep.add_argument("--program", type=str, default="", help="Volitelný scénář chování JSON")
    p_ep.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_ep.add_argument("--head-bank", type=str, default="", help="Volitelná cesta k bance hlavy (HEAD-IMPORTER.md, výchozí assets/default_head)")
    p_ep.add_argument("--with-mirror", action="store_true", help="Spojí originální klip a jeho zrcadlovou kopii (orig + mirror) do jedné smyčky")
    p_ep.add_argument("--out", type=str, default="", help="Výstupní JSON (výchozí preview_frames.json)")

    p_fm = sub.add_parser("fit-motion", help="Časoprostorový fit pohybu (spacetime/1)")
    p_fm.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fm.add_argument("--warm-start", type=str, default="", help="Volitelný FitNet .nn.npz warm-start")
    p_fm.add_argument("--fit-proportions", action="store_true", help="Optimalizovat sdílené proporce postavy")
    p_fm.add_argument("--max-iters", type=int, default=15)
    p_fm.add_argument("--max-tilt-rate", type=float, default=20.0, help="Max rychlost náklonu trupu (°/s, výchozí 20)")
    p_fm.add_argument("--no-auto-tilt-rate", action="store_true", help="Vypnout adaptivní úpravu limitu náklonu podle dynamiky videa")
    p_fm.add_argument("--in-place", action="store_true", help="Atomicky aktualizuje zdrojový .arrays.npz")
    p_fm.add_argument("--no-physics", action="store_true", help="Přeskočí fyzikální post-refiner (self-collision + footprint)")
    p_fm.add_argument("--no-preview", action="store_true", help="Přeskočí generování preview_frames.json")
    p_fm.add_argument("--out", type=str, default="")

    p_fb = sub.add_parser("fit-body", help="Fit proporcí postavy + extrakce knihovny gest")
    p_fb.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_fb.add_argument("--out-dir", type=str, default="")

    p_nn = sub.add_parser("train-nn", help="Kumulativní učení FitNet z spacetime/1 klipů (teacher + replay)")
    p_nn.add_argument("--arrays", nargs="*", default=[], help="Jeden nebo více .arrays.npz klipů")
    p_nn.add_argument("--all", action="store_true", help="Trénuj kumulativně na všech dostupných klipech z clips_index.json")
    p_nn.add_argument("--no-replay", action="store_true", help="Bez replay starších klipů při tréninku na --arrays")
    p_nn.add_argument("--scratch", action="store_true", help="Začít od nuly místo navázání na poslední checkpoint")
    p_nn.add_argument("--steps", type=int, default=20)
    p_nn.add_argument("--lr", type=float, default=3e-4)
    p_nn.add_argument("--ckpt-in", type=str, default="", help="Volitelný vstupní checkpoint pro doučení")
    p_nn.add_argument("--out", type=str, default="")

    p_in = sub.add_parser("infer-nn", help="Rychlá predikce FitNet + refine.py -> preview_frames.json")
    p_in.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_in.add_argument("--video", type=str, default="", help="Volitelná cesta k videu pro DQS overlay")
    p_in.add_argument("--body-shape", type=str, default="", help="Volitelná cesta k body_shape.json")
    p_in.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k .pt checkpointu FitNet")
    p_in.add_argument("--refine", type=int, default=35, help="Kroky refine.py (0 = surový FitNet)")
    p_in.add_argument("--out", type=str, default="", help="Výstupní preview_frames.json")
    p_in.add_argument("--progress-every", type=int, default=2, help="Interval živého náhledu iterací (kroky)")
    p_in.add_argument("--no-live-preview", action="store_true", help="Vypnout průběžné ukládání live_iter.png/json")

    p_hd = sub.add_parser("fit-head", help="Multi-view fit 3D hlavy (+ volitelný 4K UV bake)")
    p_hd.add_argument("--meta-dir", type=str, default="")
    p_hd.add_argument("--video", type=str, default="")
    p_hd.add_argument("--template-mesh", type=str, default="")
    p_hd.add_argument("--max-views", type=int, default=8)
    p_hd.add_argument("--bake-res", type=int, default=1024)
    p_hd.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_hd.add_argument("--out-dir", type=str, default="")

    p_rh = sub.add_parser("render-head", help="Aplikuje C2 mimiku + gaze na 3D hlavu a vyrenderuje pixel-level head_render.png")
    p_rh.add_argument("--mesh", type=str, default="")
    p_rh.add_argument("--texture", type=str, default="")
    p_rh.add_argument("--jaw-open", type=float, default=0.0)
    p_rh.add_argument("--smile", type=float, default=0.15)
    p_rh.add_argument("--brow-raise", type=float, default=0.0)
    p_rh.add_argument("--blink", type=float, default=0.0)
    p_rh.add_argument("--gaze-yaw", type=float, default=0.0)
    p_rh.add_argument("--gaze-pitch", type=float, default=0.0)
    p_rh.add_argument("--size", type=int, default=512)
    p_rh.add_argument("--out", type=str, default="")

    p_bh = sub.add_parser("run-behavior", help="Spustí programovatelný scénář chování a výrazů (ithaca-behavior/1)")
    p_bh.add_argument("--program", type=str, default="", help="Cesta k JSON scénáři chování")
    p_bh.add_argument("--clip", type=str, default="", help="Volitelný podkladový MotionClip (.arrays.npz)")
    p_bh.add_argument("--fps", type=float, default=30.0)
    p_bh.add_argument("--out", type=str, default="")

    p_rt = sub.add_parser("runtime-demo", help="Vertikální průřez: MotionClip + AvatarIntent -> RT tělo + mimika")
    p_rt.add_argument("--clip", type=str, default="", help="Volitelná cesta k .arrays.npz")
    p_rt.add_argument("--intent", type=str, default="", help="Volitelná cesta k AvatarIntent JSON")
    p_rt.add_argument("--frames", type=int, default=45)
    p_rt.add_argument("--fps", type=float, default=30.0)

    p_iv = sub.add_parser("import-video", help="Importuje a volitelně samostatně extrahuje nové zdrojové video (.mp4/.mov)")
    p_iv.add_argument("--video", type=str, required=True, help="Cesta k video souboru")
    p_iv.add_argument("--extract", action="store_true", help="Spustí samostatnou extrakci 2D bodů a kamery do .arrays.npz")
    p_iv.add_argument("--start-frame", type=int, default=0)
    p_iv.add_argument("--max-frames", type=int, default=90)
    p_iv.add_argument("--stride", type=int, default=1)
    p_iv.add_argument("--fov", type=float, default=0.0, help="Volitelné FOV kamery ve stupních (0 = automaticky)")
    p_iv.add_argument("--out", type=str, default="", help="Volitelná cesta k výstupnímu clips_index.json")

    p_glb = sub.add_parser("export-glb", help="Exportuje 3D avatara (tělo + volitelně přišitá detailní hlava + UV) do glTF 2.0 .glb")
    p_glb.add_argument("--avatar", type=str, default="", help="Název (avatar_100/101/102) nebo cesta k UV textuře těla")
    p_glb.add_argument("--shape", type=str, default="", help="Volitelná cesta k body_shape.json")
    p_glb.add_argument("--head-npz", type=str, default="", help="Volitelná cesta k head_deformed.npz pro přišití hlavy")
    p_glb.add_argument("--head-texture", type=str, default="", help="Volitelná cesta k UV textuře hlavy")
    p_glb.add_argument("--graft-head", action="store_true", help="Automaticky přišije detailní 3D hlavu z editoru na krk těla")
    p_glb.add_argument("--no-graft", action="store_true", help="Vloží hlavu bez řezu/přišití krku")
    p_glb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_glb.add_argument("--out", type=str, default="", help="Výstupní .glb soubor")

    p_bb = sub.add_parser("bake-body", help="Zapeče 1K/2K UV texturu celého 3D těla (base_rig.npz) z turnaround videa")
    p_bb.add_argument("--arrays", type=str, default="", help="Cesta k turnaround .arrays.npz")
    p_bb.add_argument("--video", type=str, default="", help="Volitelná cesta ke zdrojovému videu")
    p_bb.add_argument("--resolution", type=int, default=1024)
    p_bb.add_argument("--views", type=int, default=14)
    p_bb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_bb.add_argument("--out", type=str, default="")

    p_ev = sub.add_parser("export-video", help="Vyrenderuje a uloží MP4 video 3D UV avatara (studio nebo 1:1 split s předlohou)")
    p_ev.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ev.add_argument("--avatar", type=str, default="", help="Název (avatar_100/101/102) nebo cesta k UV textuře")
    p_ev.add_argument("--mode", type=str, default="studio", choices=["studio", "split"], help="studio | split (vlevo video, vpravo 3D UV avatar)")
    p_ev.add_argument("--yaw", type=float, default=0.0, help="Rotace kamery kolem avatara ve stupních")
    p_ev.add_argument("--out", type=str, default="", help="Výstupní .mp4 soubor")

    p_gm = sub.add_parser("gen-motion", help="Neurální generátor bezkolizního 3D pohybu z controls (MotionControlNet)")
    p_gm.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k motion_gen.pt")
    p_gm.add_argument("--train-arrays", nargs="*", default=[], help="Volitelné .arrays.npz klipy pro kumulativní doučení")
    p_gm.add_argument("--train-all", action="store_true", help="Kumulativně douč MotionControlNet na všech dostupných klipech")
    p_gm.add_argument("--scratch", action="store_true", help="Začít MotionControlNet od nuly místo navázání na checkpoint")
    p_gm.add_argument("--train-steps", type=int, default=120)
    p_gm.add_argument("--walk-speed", type=float, default=0.9, help="Rychlost chůze (m/s)")
    p_gm.add_argument("--turn-rate", type=float, default=0.0, help="Rychlost otáčení (rad/s)")
    p_gm.add_argument("--arm-l", type=float, default=0.0, help="Zvednutí levé paže (-1..1)")
    p_gm.add_argument("--arm-r", type=float, default=0.0, help="Zvednutí pravé paže (-1..1)")
    p_gm.add_argument("--frames", type=int, default=60)
    p_gm.add_argument("--fps", type=float, default=30.0)
    p_gm.add_argument("--polish", type=int, default=15, help="Kroky fyzikálního polish (Self-Collision + Footprint)")
    p_gm.add_argument("--avatar", type=str, default="", help="Volitelný 3D UV avatar (avatar_100/101/102)")
    p_gm.add_argument("--out", type=str, default="")

    p_dt = sub.add_parser("demo-tour", help="Živá automatická demonstrace běžícího avatar-one-gui přes Control API")
    p_dt.add_argument("--pause", type=float, default=1.8, help="Pauza mezi kroky demonstrace (s)")

    p_mr = sub.add_parser("train-muscle-rl", help="Fyzikální simulace chůze s pseudo-svalstvem + Reinforcement Learning")
    p_mr.add_argument("--arrays", type=str, required=True, help="Referenční .arrays.npz klip chůze")
    p_mr.add_argument("--episodes", type=int, default=80, help="Počet RL trénovacích epizod")
    p_mr.add_argument("--steps", type=int, default=120, help="Počet simulačních kroků (např. 120 = 4 s chůze)")
    p_mr.add_argument("--lr", type=float, default=8e-3)
    p_mr.add_argument("--out", type=str, default="", help="Výstupní preview_frames.json")

    args = ap.parse_args()
    if args.version:
        print(f"avatar-one sdk {VERSION}")
        return
    dispatch = {
        "list-actions": _cmd_list_actions,
        "list-avatars": _cmd_list_avatars,
        "scan-clips": _cmd_scan_clips,
        "export-preview": _cmd_export_preview,
        "fit-motion": _cmd_fit_motion,
        "fit-body": _cmd_fit_body,
        "train-nn": _cmd_train_nn,
        "infer-nn": _cmd_infer_nn,
        "fit-head": _cmd_fit_head,
        "render-head": _cmd_render_head,
        "run-behavior": _cmd_run_behavior,
        "runtime-demo": _cmd_runtime_demo,
        "import-video": _cmd_import_video,
        "export-glb": _cmd_export_glb,
        "bake-body": _cmd_bake_body,
        "export-video": _cmd_export_video,
        "gen-motion": _cmd_gen_motion,
        "train-muscle-rl": _cmd_train_muscle_rl,
        "demo-tour": _cmd_demo_tour,
    }
    if args.cmd in dispatch:
        raise SystemExit(dispatch[args.cmd](args))
    ap.print_help()


if __name__ == "__main__":
    main()
