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


def _default_template():
    from avatar_one.sdk.core import load_template
    return load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def _make_demo_clip(tpl, n_frames: int = 16, fps: float = 30.0):
    """Vytvoří krátký syntetický klip s gestem ruky a přikývnutím pro demo běh z editoru."""
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    dof_names = [d.name for d in tpl.dofs]
    t = np.linspace(0.0, 1.0, n_frames)
    q = np.zeros((n_frames, len(dof_names)), dtype=float)
    for name, amp, freq in [
        ("shoulder_flexion_r", 0.75, 1.0),
        ("elbow_flexion_r", 0.55, 1.0),
        ("cervical_flexion", 0.22, 2.0),
        ("hip_flexion_l", 0.15, 1.0),
        ("hip_flexion_r", -0.15, 1.0),
    ]:
        if name in dof_names:
            q[:, tpl.dof_index(name)] = amp * np.sin(np.pi * freq * t)
    rp = np.zeros((n_frames, 3), dtype=float)
    rp[:, 1] = 0.0
    rp[:, 2] = 3.2 + 0.12 * t
    rr = np.zeros((n_frames, 3), dtype=float)
    rr[:, 1] = np.pi  # postava stojí před kamerou (+Z) čelem ke kameře
    return MotionClip(
        frames=np.arange(n_frames, dtype=int),
        fps=fps,
        q=q,
        root_pos=rp,
        root_rot=rr,
        solver="demo/1",
    )


def _load_clip_from_arrays_npz(path: pathlib.Path):
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    d = np.load(path, allow_pickle=False)
    files = set(d.files)
    q = np.asarray(d["q_fit" if "q_fit" in files else ("q_track" if "q_track" in files else "q")], float)
    rp = np.asarray(d["root_pos_fit" if "root_pos_fit" in files else "root_pos"], float) if (
        "root_pos_fit" in files or "root_pos" in files) else np.zeros((len(q), 3))
    rr = np.asarray(d["root_rot_fit" if "root_rot_fit" in files else "root_rot"], float) if (
        "root_rot_fit" in files or "root_rot" in files) else np.zeros((len(q), 3))
    fr = np.asarray(d["frame" if "frame" in files else "frames"], int) if (
        "frame" in files or "frames" in files) else np.arange(len(q), dtype=int)
    fps = float(d["fps"]) if "fps" in files else 30.0
    c_pts = np.asarray(d["contact_pts"], bool) if "contact_pts" in files else None
    c_feet = np.asarray(d["contact_feet"], bool) if "contact_feet" in files else None
    return MotionClip(
        frames=fr, fps=fps, q=q, root_pos=rp, root_rot=rr,
        contact_pts=c_pts, contact_feet=c_feet, solver="spacetime/1",
    )


def _build_cameras_and_kp2d(tpl, clip, npz_path: pathlib.Path | None):
    """Načte 2D klíčové body a přesně kalibrované kamery (vč. extrinziky R_cw, t_cw) z .arrays.npz."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.camera import Camera
    from avatar_one.sdk.core.kinematics import Pose, keypoint_positions

    T = clip.T
    if npz_path is not None and npz_path.is_file():
        d = np.load(npz_path, allow_pickle=False)
        files = set(d.files)
        if "kp2d_det" in files and "kp2d_det_score" in files:
            kp2d = np.asarray(d["kp2d_det"], float)
            sc = np.asarray(d["kp2d_det_score"], float)
            fx = np.asarray(d["cam_fx"], float) if "cam_fx" in files else np.full(T, 1600.0)
            cx = np.asarray(d["cam_cx"], float) if "cam_cx" in files else np.full(T, 960.0)
            cy = np.asarray(d["cam_cy"], float) if "cam_cy" in files else np.full(T, 540.0)
            R_cw_seq, t_cw_seq = None, None
            if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                R_hw = Rotation.from_rotvec(np.asarray(d["head_rot_world"], float)).as_matrix()
                R_hc = Rotation.from_rotvec(np.asarray(d["head_rot_cam"], float)).as_matrix()
                R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)
                t_hw = np.asarray(d["head_pos_world"], float)
                t_hc = np.asarray(d["head_pos_cam"], float)
                t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
            cams = [
                Camera(
                    width=int(max(round(2 * cx[t]), 640)),
                    height=int(max(round(2 * cy[t]), 480)),
                    f=float(fx[t]), cx=float(cx[t]), cy=float(cy[t]),
                    **({"R": R_cw_seq[t], "t": t_cw_seq[t]} if R_cw_seq is not None else {}),
                )
                for t in range(T)
            ]
            kp_names = [k.name for k in tpl.keypoints]
            kp_list = []
            for t in range(T):
                row = {}
                for ki, kname in enumerate(kp_names):
                    if ki < kp2d.shape[1] and sc[t, ki] > 0.25 and np.isfinite(kp2d[t, ki]).all():
                        row[kname] = (float(kp2d[t, ki, 0]), float(kp2d[t, ki, 1]), float(sc[t, ki]))
                kp_list.append(row)
            return cams, kp_list, kp2d, sc

    # Syntetická kamera + přesné 2D projekce pro demo režim
    kp_names = [k.name for k in tpl.keypoints]
    cam = Camera(width=1280, height=720, f=1400.0, cx=640.0, cy=360.0)
    cams = [cam] * T
    kp2d = np.zeros((T, len(kp_names), 2), dtype=float)
    sc = np.full((T, len(kp_names)), 0.95, dtype=float)
    kp_list = []
    for t in range(T):
        K3 = keypoint_positions(tpl, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))
        uv, _ = cam.project(K3)
        kp2d[t] = uv
        row = {kname: (float(uv[ki, 0]), float(uv[ki, 1]), 0.95) for ki, kname in enumerate(kp_names)}
        kp_list.append(row)
    return cams, kp_list, kp2d, sc


# --------------------------------------------------------------------------- 1) list-actions

def _cmd_list_actions(_args) -> int:
    payload = {
        "format": "ithaca-actions/1",
        "version": VERSION,
        "actions": EDITOR_ACTIONS,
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

    # Načtení šedotónových snímků z reálného videa pro DIS optický tok (rychlejší a plynulejší fit!)
    grays = None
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

    cfg = SpaceTimeConfig(
        max_iters=int(args.max_iters),
        fit_proportions=bool(args.fit_proportions),
        use_viterbi=False if not (npz_path and npz_path.is_file()) else True,
    )
    emit_event("fit.solve", "running", 0.48,
               f"spacetime/1 (iters={cfg.max_iters}, flow={'ano' if grays else 'ne'}, kp_orig={kp_orig:.1f}px, kp_ws={kp_before:.1f}px)")

    res = solve_spacetime(
        tpl, clip.root_pos, clip.root_rot, q_init, kp_list, cams,
        height=clip.height, fps=clip.fps, grays=grays, cfg=cfg,
    )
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

    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.fit.physics_losses import refine_clip_physics
    from avatar_one.sdk.runtime.preview import export_clip_preview
    fitted_clip = MotionClip(
        frames=clip.frames, fps=clip.fps, q=res["q"],
        root_pos=res["root_pos"], root_rot=res["root_rot"],
        height=clip.height, solver="spacetime/1",
    )
    c_pts_init, c_feet_init = fitted_clip.compute_contacts(tpl)
    fitted_clip.contact_feet = c_feet_init
    phys_stats: dict = {}
    if not getattr(args, "no_physics", False):
        try:
            fitted_clip, phys_stats = refine_clip_physics(fitted_clip, steps=35, w_coll=80.0, w_foot=12.0, w_smooth=1.2, w_anchor=0.25)
            res["q"] = fitted_clip.q
        except Exception:
            pass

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
            bs_dict = {"video": pathlib.Path(v_found).stem, **bs_res.to_dict()}
            (out_dir / "body_shape.json").write_text(json.dumps(bs_dict, ensure_ascii=False, indent=2), encoding="utf-8")
            shape_metrics = {
                "iou_before": round(bs_res.iou_before, 4),
                "iou_after": round(bs_res.iou_after, 4),
                "outline_err_before_px": round(bs_res.outline_err_before_px, 2),
                "outline_err_after_px": round(bs_res.outline_err_after_px, 2),
            }

    prev_path = REPO / "data" / "derived" / "editor" / "preview_frames.json"
    export_clip_preview(tpl, clip, prev_path, gestures=gestures["gestures"],
                        label=npz_path.stem if npz_path else "body_demo",
                        arrays_npz=npz_path, bone_shape=bone_opt, girth_shape=girth_opt)

    shape_txt = (f" | DQS IoU {shape_metrics['iou_before']*100:.1f}% -> {shape_metrics['iou_after']*100:.1f}% "
                 f"(outline {shape_metrics['outline_err_before_px']:.1f} -> {shape_metrics['outline_err_after_px']:.1f} px)"
                 if shape_metrics else "")
    emit_event(
        "body.done", "ok", 1.0,
        f"nalezeno {len(gestures['gestures'])} gest{shape_txt}",
        {
            "proportions_file": str(prop_file),
            "gestures_file": str(gest_file),
            "preview_file": str(prev_path),
            "gesture_count": len(gestures["gestures"]),
            "proportions": {k: round(float(v), 4) for k, v in proportions.items()},
            **shape_metrics,
        },
    )
    return 0


# --------------------------------------------------------------------------- 4) train-nn

def _cmd_train_nn(args) -> int:
    import numpy as np
    from avatar_one.sdk.nn import Kin, train_on_clips

    tpl = _default_template()
    kin = Kin(tpl)
    paths = [pathlib.Path(p) for p in (args.arrays or []) if p and pathlib.Path(p).is_file()]
    if paths:
        clip_inputs: list = paths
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
    emit_event("nn.init", "running", 0.1, f"připravuji FitNet teacher trénink ({len(clip_inputs)} klipů, steps={steps})")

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
        ckpt_in=args.ckpt_in or None,
        ckpt_out=out_path,
        on_step=_on_step,
        kin=kin,
        threads=4,
    )

    emit_event(
        "nn.done", "ok", 1.0,
        f"FitNet uložen ({out_path.name}): loss {summary['loss_start']:.4f} -> {summary['loss_end']:.4f}",
        {"checkpoint": str(out_path), "loss_first": round(float(summary["loss_start"]), 5),
         "loss_last": round(float(summary["loss_end"]), 5), "n_clips": int(summary["n_clips"])},
    )
    return 0


# --------------------------------------------------------------------------- 5) fit-head

def _cmd_fit_head(args) -> int:
    import numpy as np
    from avatar_one.sdk.core.head_bank import HeadPoseTrack
    from avatar_one.sdk.fit.head import (
        HeadViewObservation,
        build_default_head_basis,
        fit_head_multiview,
        render_head_preview_sheet,
        resolve_default_head_template,
        run_turnaround_head_fit_and_bake,
    )

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (REPO / "data" / "derived" / "editor")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = pathlib.Path(args.meta_dir) if args.meta_dir else None
    video_path = pathlib.Path(args.video) if args.video else None
    tpl_mesh_path = pathlib.Path(args.template_mesh) if args.template_mesh else resolve_default_head_template(REPO)

    # Auto-pick best real head clip (prefer face_head or largest head_yaw_span_deg) if not explicitly passed
    if (meta_dir is None or video_path is None):
        idx_file = REPO / "data" / "derived" / "editor" / "clips_index.json"
        if idx_file.is_file():
            try:
                idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
                valid_clips = []
                for c in idx_data.get("clips", []):
                    md = pathlib.Path(c.get("meta_dir", "")) if c.get("meta_dir") else None
                    vp = pathlib.Path(c.get("video_path", "")) if c.get("video_path") else None
                    if md and md.is_dir() and vp and vp.is_file():
                        valid_clips.append((c.get("category") == "face_head", float(c.get("head_yaw_span_deg", 0.0)), md, vp))
                if valid_clips:
                    valid_clips.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    _, _, md, vp = valid_clips[0]
                    if meta_dir is None:
                        meta_dir = md
                    if video_path is None:
                        video_path = vp
            except Exception:
                pass

    if meta_dir and meta_dir.is_dir() and video_path and video_path.is_file() and tpl_mesh_path and tpl_mesh_path.is_file():
        emit_event("head.init", "running", 0.15, f"multi-view turnaround fit ({meta_dir.name})")
        m = np.load(tpl_mesh_path, allow_pickle=True)
        positions = np.asarray(m["positions"], dtype=np.float64)
        triangles = np.asarray(m["triangles"], dtype=np.int32)
        landmarks = json.loads(str(m["landmarks"])) if "landmarks" in m else {}
        uv = np.asarray(m["uv"], dtype=np.float64) if "uv" in m else None
        bake_res_px = int(args.bake_res) if int(args.bake_res) > 0 else 1024

        fit_res, bake_res, summary = run_turnaround_head_fit_and_bake(
            meta_dir=meta_dir, video_path=video_path,
            template_positions=positions, template_triangles=triangles,
            template_landmarks=landmarks, template_uv=uv,
            max_views=int(args.max_views), bake_resolution=bake_res_px,
        )
        np.savez_compressed(
            out_dir / "head_deformed.npz",
            positions=fit_res.positions.astype(np.float32),
            triangles=triangles.astype(np.int32),
            theta=fit_res.theta.astype(np.float32),
            head_to_neck_pos=fit_res.head_to_neck_pos.astype(np.float32),
        )
        if bake_res is not None:
            import cv2
            rgb_u8 = np.clip(bake_res.color_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
            cv2.imwrite(str(out_dir / "head_texture.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
        render_path = render_head_preview_sheet(
            fit_res.positions,
            triangles,
            uv,
            bake_res.color_rgb if bake_res is not None else None,
            out_dir / "head_render.png",
            size=512,
        )
        # Normalize top-level metrics for avatar-one-gui HeadFitSummary
        holdout_after = summary.get("holdout_after") or summary.get("fit_after") or {}
        step = max(1, len(fit_res.positions) // 220)
        summary["subject"] = meta_dir.name
        summary["holdout_lm_px"] = float(holdout_after.get("landmark_mean_px", 0.0))
        summary["sdf_px"] = float(holdout_after.get("silhouette_sdf_px", 0.0))
        summary["flips"] = int(summary.get("flipped_triangles", 0))
        summary["bake_coverage"] = float(summary.get("bake_coverage_pct") or 0.0) / 100.0
        summary["n_views"] = int(summary.get("views_selected", 0))
        summary["render_image"] = str(render_path)
        summary["preview_points"] = np.round(fit_res.positions[::step], 4).tolist()
    else:
        # Syntetická multi-view demonstrace pro rychlé ověření v editoru bez nutnosti 4K videa
        emit_event("head.init", "running", 0.2, "spouštím syntetický multi-view C2 fit hlavy (demo)")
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
                tris.append([a, c, b])
                tris.append([b, c, d])
        tris_arr = np.array(tris, dtype=np.int32)
        lm = {
            "pronasale": int(np.argmax(pos[:, 2])),
            "vertex": int(np.argmax(pos[:, 1])),
            "ear_l": int(np.argmax(pos[:, 0])),
            "ear_r": int(np.argmin(pos[:, 0])),
        }
        basis = build_default_head_basis(pos, tris_arr, lm)
        # Cílový tvar s lehkým škálováním X/Y
        theta_gt = np.zeros(len(basis.param_names), dtype=np.float64)
        theta_gt[0] = 0.06
        theta_gt[1] = -0.04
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
        from avatar_one.sdk.fit.head.multiview_lm import _project_head_points
        v_ids = np.array(list(lm.values()), dtype=np.int32)
        z0 = np.zeros(3)
        obs = []
        for t in range(T):
            uv_gt, _ = _project_head_points(pos_gt[v_ids], track, t, z0, z0)
            obs.append(HeadViewObservation(
                track_index=t, landmark_vidx=v_ids, landmark_px=uv_gt,
                landmark_weight=np.ones(len(v_ids)), silhouette_mask=None,
                role="holdout" if t == 3 else "fit",
            ))
        fit_res = fit_head_multiview(basis, track, obs, solve_rigid_offset=False, max_nfev=30)
        summary = {
            "mode": "synthetic_demo",
            "views_selected": T,
            "accepted": bool(fit_res.accepted),
            "flipped_triangles": int(fit_res.flipped_triangles),
            "scale_xyz": [round(1.0 + float(x), 4) for x in fit_res.theta[:3]],
            "fit_after": {k: round(float(val), 4) for k, val in fit_res.metrics["fit_after"].items()},
        }

    sum_file = out_dir / "head_fit_summary.json"
    sum_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    emit_event(
        "head.done", "ok", 1.0,
        f"head fit hotov: accepted={summary.get('accepted')} flips={summary.get('flipped_triangles')} scale={summary.get('scale_xyz')}",
        {"summary_file": str(sum_file), **summary},
    )
    return 0


# --------------------------------------------------------------------------- 6) run-behavior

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

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            q=np.asarray(qs, dtype=np.float32),
            jaw_open=np.asarray(jaws, dtype=np.float32),
            blink=np.asarray(blinks, dtype=np.float32),
            fps=np.array(fps, dtype=np.float32),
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
    prev_path = REPO / "data" / "derived" / "editor" / "preview_frames.json"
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
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_frames.json")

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

    payload = export_clip_preview(
        tpl, clip, out_p, gestures=gestures,
        label=npz_path.stem if npz_path else "demo",
        arrays_npz=npz_path,
        video_path=args.video or None,
    )
    emit_event("preview.done", "ok", 1.0,
               f"vyexportován 3D náhled ({clip.T} snímků, {len(gestures)} gest, overlay={'ano' if payload['has_video_overlay'] else 'ne'}) -> {out_p.name}",
               {"preview_file": str(out_p), "frames": int(clip.T), "gesture_count": len(gestures),
                "has_video_overlay": bool(payload["has_video_overlay"])})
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
    emit_event("infer.init", "running", 0.1,
               f"FitNet inference ({npz_path.stem if npz_path else 'demo'}, ckpt={ckpt_label}, refine={args.refine})")
    if npz_path and npz_path.is_file():
        clip = infer_on_arrays(npz_path, ckpt_path=ckpt_path, refine_steps=args.refine, threads=2, template=tpl)
        label = f"{npz_path.stem} (FitNet {ckpt_path.stem if ckpt_path else 'init'})"
    else:
        clip = _make_demo_clip(tpl, n_frames=24)
        clip.solver = "fitnet/1+demo"
        label = "demo (FitNet)"
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_frames.json")

    # Tvar těla pro přesný DQS mesh: 1) explicitní --body-shape, 2) body_shape.json pro dané video, 3) FitNet odhad
    video_stem = None
    if getattr(args, "video", ""):
        video_stem = pathlib.Path(args.video).stem
    elif npz_path and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        video_stem = meta_dir.name

    bone_shape, girth_shape, bs_src = None, None, "default"
    if getattr(args, "body_shape", ""):
        bone_shape, girth_shape, bs_p = load_body_shape(args.body_shape, video_stem=video_stem, strict_video=False)
        if bs_p is not None:
            bs_src = bs_p.name
    if bone_shape is None:
        search_dirs = [out_p.parent, REPO / "data" / "derived" / "editor"]
        if npz_path and npz_path.is_file():
            meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
            search_dirs.extend([meta_dir, npz_path.parent])
        for sd in search_dirs:
            bone_shape, girth_shape, bs_p = load_body_shape(sd, video_stem=video_stem, strict_video=True)
            if bs_p is not None:
                bs_src = bs_p.name
                break
    if bone_shape is None and isinstance(clip.meta, dict) and "fitnet_shape" in clip.meta:
        fs = clip.meta["fitnet_shape"]
        bone_shape = np.asarray(fs["bone_vec"], dtype=np.float32)
        girth_shape = np.asarray(fs["girth_vec"], dtype=np.float32)
        bs_src = "fitnet"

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


def _cmd_render_head(args) -> int:
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.head import (
        HeadExpressionParams,
        apply_head_expression,
        count_flipped_triangles,
        render_head_preview_sheet,
        resolve_default_head_template,
    )

    ed_dir = REPO / "data" / "derived" / "editor"
    def_npz = pathlib.Path(args.mesh) if args.mesh else (ed_dir / "head_deformed.npz")
    tpl_npz = resolve_default_head_template(REPO)
    tex_path = pathlib.Path(args.texture) if args.texture else (ed_dir / "head_texture.png")
    out_path = pathlib.Path(args.out) if args.out else (ed_dir / "head_render.png")

    if def_npz.is_file():
        m = np.load(str(def_npz), allow_pickle=True)
        pos = np.asarray(m["positions"], dtype=np.float64)
        tris = np.asarray(m["triangles"], dtype=np.int32)
    elif tpl_npz and tpl_npz.is_file():
        m = np.load(str(tpl_npz), allow_pickle=True)
        pos = np.asarray(m["positions"], dtype=np.float64)
        tris = np.asarray(m["triangles"], dtype=np.int32)
    else:
        emit_event("head.render.error", "error", 1.0, "chybi head_deformed.npz i head_template.npz")
        return 1

    uv = None
    if tpl_npz and tpl_npz.is_file():
        mt = np.load(str(tpl_npz), allow_pickle=True)
        if "uv" in mt:
            uv = np.asarray(mt["uv"], dtype=np.float64)
    tex_rgb = None
    if tex_path.is_file():
        bgr = cv2.imread(str(tex_path))
        if bgr is not None:
            tex_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    expr = HeadExpressionParams(
        jaw_open=float(args.jaw_open),
        smile=float(args.smile),
        brow_raise=float(args.brow_raise),
        blink=float(args.blink),
        gaze_yaw_rad=float(args.gaze_yaw),
        gaze_pitch_rad=float(args.gaze_pitch),
    )
    deformed = apply_head_expression(pos, expr)
    flips = count_flipped_triangles(pos, deformed, tris)
    render_head_preview_sheet(
        deformed, tris, uv, tex_rgb, out_path,
        size=int(args.size),
        gaze_yaw_rad=expr.gaze_yaw_rad,
        gaze_pitch_rad=expr.gaze_pitch_rad,
    )
    emit_event(
        "head.render.done", "ok", 1.0,
        f"3D hlava vyrenderovana (flips={flips}, jaw={expr.jaw_open:.2f}, smile={expr.smile:.2f})",
        {"render_image": str(out_path), "flips": int(flips)},
    )
    return 0


def _cmd_import_video(args) -> int:
    import cv2
    from avatar_one.sdk.runtime.preview import scan_available_clips

    vp = pathlib.Path(args.video)
    if not vp.is_file():
        emit_event("import.error", "error", 1.0, f"video neexistuje: {vp}")
        return 1
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        emit_event("import.error", "error", 1.0, f"nelze otevřít video: {vp}")
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    # Registrujeme video do clips_index.json (pokud už není, přidáme jako 'imported')
    idx_path = pathlib.Path(args.out) if getattr(args, "out", "") else (REPO / "data" / "derived" / "editor" / "clips_index.json")
    idx = scan_available_clips([
        REPO / "data" / "derived",
        REPO.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "meta",
    ])
    v_abs = str(vp.resolve())
    extracted: dict | None = None
    if getattr(args, "extract", False):
        from avatar_one.sdk.extract.video import extract_video_segment

        emit_event("import.extract", "running", 0.3, f"extrakce 2D bodů a kamery z {vp.name}…")
        extracted = extract_video_segment(
            vp,
            REPO / "data" / "derived" / "meta",
            start_frame=int(getattr(args, "start_frame", 0)),
            max_frames=int(getattr(args, "max_frames", 90)),
            stride=int(getattr(args, "stride", 1)),
            fov_deg=(float(args.fov) if getattr(args, "fov", 0.0) > 0.0 else None),
        )

    if not any(c.get("video_path") == v_abs for c in idx["clips"]):
        idx["clips"].insert(0, {
            "id": f"{vp.stem}/{extracted['segment']}" if extracted else f"{vp.stem}/full",
            "video": vp.stem,
            "segment": extracted["segment"] if extracted else f"0-{n_frames}",
            "frames": extracted["n_frames"] if extracted else n_frames,
            "category": "body_motion",
            "quality_score": 80,
            "locomotion_m": 0.0,
            "head_yaw_span_deg": 0.0,
            "recommended_for": ["fit-motion", "fit-body"],
            "has_head_pose": False,
            "arrays_path": extracted["arrays_path"] if extracted else "",
            "meta_dir": extracted["meta_dir"] if extracted else "",
            "video_path": v_abs,
        })
        idx["count"] = len(idx["clips"])
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
    emit_event("import.done", "ok", 1.0,
               f"importováno {vp.name} ({w}x{h}, {fps:.1f} fps, {n_frames} snímků)",
               {"video": v_abs, "width": w, "height": h, "fps": round(fps, 2), "frames": n_frames,
                "extracted": extracted})
    return 0


def _cmd_export_glb(args) -> int:
    from avatar_one.sdk.export.glb import export_avatar_glb
    from avatar_one.sdk.runtime.preview import _find_base_rig

    rig = _find_base_rig()
    if rig is None:
        emit_event("export.glb.error", "error", 1.0, "nenalezen base_rig.npz")
        return 1

    ed_dir = REPO / "data" / "derived" / "editor"
    tex = None
    av = getattr(args, "avatar", "") or ""
    if av:
        cand = pathlib.Path(av)
        if cand.is_file():
            tex = cand
        elif (ed_dir / "avatars" / f"{av}.png").is_file():
            tex = ed_dir / "avatars" / f"{av}.png"
        elif (ed_dir / "avatars" / f"avatar_{av}.png").is_file():
            tex = ed_dir / "avatars" / f"avatar_{av}.png"
    if tex is None and (ed_dir / "body_texture_uv.png").is_file():
        tex = ed_dir / "body_texture_uv.png"

    bone, girth = None, None
    shape_p = pathlib.Path(args.shape) if getattr(args, "shape", "") else (ed_dir / "body_shape.json")
    if shape_p.is_file():
        sd = json.loads(shape_p.read_text(encoding="utf-8"))
        if "bone_vec" in sd:
            bone = sd["bone_vec"]
        if "girth_vec" in sd:
            girth = sd["girth_vec"]

    head_npz = pathlib.Path(args.head_npz) if getattr(args, "head_npz", "") else None
    head_tex = pathlib.Path(args.head_texture) if getattr(args, "head_texture", "") else None
    if head_npz is None and getattr(args, "graft_head", False) and (ed_dir / "head_deformed.npz").is_file():
        head_npz = ed_dir / "head_deformed.npz"
        if head_tex is None and (ed_dir / "head_texture.png").is_file():
            head_tex = ed_dir / "head_texture.png"

    out_p = pathlib.Path(args.out) if getattr(args, "out", "") else (ed_dir / "exports" / "avatar_one.glb")
    emit_event("export.glb.start", "running", 0.2, f"exportuji .glb -> {out_p.name}")
    info = export_avatar_glb(
        rig,
        out_p,
        texture_path=tex,
        bone=bone,
        girth=girth,
        head_npz=head_npz,
        head_texture_path=head_tex,
        graft_head=not bool(getattr(args, "no_graft", False)),
    )
    emit_event("export.glb.done", "ok", 1.0,
               f"GLB hotov: {out_p.name} ({info['n_verts']}v, {info['n_tris']}t, {info['bytes'] // 1024} KB)",
               info)
    return 0


def _cmd_bake_body(args) -> int:
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.texture.body_bake import bake_body_texture
    from avatar_one.sdk.runtime.preview import _find_base_rig, _find_video_for_meta

    tpl = _default_template()
    rig = _find_base_rig()
    if rig is None:
        emit_event("bake.error", "error", 1.0, "nenalezen base_rig.npz")
        return 1
    npz_path = pathlib.Path(args.arrays) if args.arrays else (
        REPO.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "meta" / "101-shortclip-pose-mode" / "segments" / "0-105.arrays.npz"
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

    bone, girth = None, None
    bs_p = REPO / "data" / "derived" / "editor" / "body" / "body_shape.json"
    if bs_p.is_file():
        bs = json.loads(bs_p.read_text(encoding="utf-8"))
        if bs.get("video") == pathlib.Path(v_found).stem:
            bone = np.asarray(bs["bone_vec"], dtype=np.float32)
            girth = np.asarray(bs["girth_vec"], dtype=np.float32)

    cap = cv2.VideoCapture(str(v_found))
    frames = []
    for fn in clip.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
        ok, bgr = cap.read()
        frames.append(bgr if (ok and bgr is not None) else np.zeros((720, 1280, 3), dtype=np.uint8))
    cap.release()

    res = bake_body_texture(rig, clip, cams, frames, bone=bone, girth=girth,
                            resolution=int(args.resolution), n_views=int(args.views))
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "body_texture_uv.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), res.texture_bgr)
    emit_event("bake.done", "ok", 1.0,
               f"UV textura těla zapečena ({res.coverage_pct:.1f}% pokrytí, {res.views_used} pohledů) -> {out_p.name}",
               {"texture_file": str(out_p), "coverage_pct": res.coverage_pct, "views_used": res.views_used})
    return 0


def _cmd_export_video(args) -> int:
    import cv2
    import numpy as np
    import shutil
    from avatar_one.sdk.fit.texture.body_bake import render_textured_dqs_sequence
    from avatar_one.sdk.runtime.preview import _find_base_rig, export_clip_preview

    tpl = _default_template()
    ed_dir = REPO / "data" / "derived" / "editor"
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    mode = str(getattr(args, "mode", "studio") or "studio")
    yaw = float(getattr(args, "yaw", 0.0) or 0.0)
    av = str(getattr(args, "avatar", "") or "")

    # Výběr textury avatara (pokud je zadána)
    tex_path = ed_dir / "body_texture_uv.png"
    if av:
        av_p = pathlib.Path(av)
        if not av_p.is_file():
            cand = ed_dir / "avatars" / (av if av.endswith(".png") else f"{av}.png")
            if cand.is_file():
                av_p = cand
        if av_p.is_file():
            tex_path = av_p

    emit_event("video.init", "running", 0.1, f"exportuji MP4 ({mode}, avatar={tex_path.stem}, yaw={yaw:.0f}°)")

    # Pokud je zadán arrays nebo yaw != 0, vyrenderujeme čerstvou sekvenci
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)
    rig_p = _find_base_rig()
    tmp_dir = ed_dir / "_export_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tex_bgr = cv2.imread(str(tex_path), cv2.IMREAD_COLOR) if tex_path.is_file() else None
    if tex_bgr is None:
        tex_bgr = np.full((256, 256, 3), (125, 160, 205), dtype=np.uint8)

    studio_paths: list[str] = []
    if rig_p is not None:
        from scipy.spatial.transform import Rotation as _Rot
        M_view = np.diag([-1.0, 1.0, -1.0])
        if npz_path and npz_path.is_file():
            with np.load(npz_path, allow_pickle=True) as d:
                if {"head_rot_world", "head_rot_cam"} <= set(d.files):
                    R_hw = _Rot.from_rotvec(np.asarray(d["head_rot_world"], float)[0]).as_matrix()
                    R_hc = _Rot.from_rotvec(np.asarray(d["head_rot_cam"], float)[0]).as_matrix()
                    M_view = np.diag([1.0, -1.0, -1.0]) @ (R_hc @ R_hw.T)
        studio_paths = render_textured_dqs_sequence(
            rig_p, tex_bgr, clip, out_dir=tmp_dir / "studio",
            cam_yaw_deg=yaw, M_view=M_view,
            label=f"{npz_path.stem if npz_path else 'demo'} | {tex_path.stem}",
        )

    overlay_paths: list[str] = []
    if mode == "split" and npz_path and npz_path.is_file():
        prev_tmp = tmp_dir / "prev.json"
        pl = export_clip_preview(tpl, clip, prev_tmp, label=npz_path.stem, arrays_npz=npz_path)
        overlay_paths = [f.get("overlay_image", "") for f in pl.get("frames", [])]

    if not studio_paths:
        emit_event("video.error", "error", 1.0, "nelze vyrenderovat 3D UV snímky (chybí base_rig.npz)")
        return 1

    # Sestavení výstupního MP4
    first_st = cv2.imread(studio_paths[0])
    H_s, W_s = first_st.shape[:2]
    use_split = mode == "split" and len(overlay_paths) == len(studio_paths) and bool(overlay_paths[0]) and pathlib.Path(overlay_paths[0]).is_file()
    out_W = W_s * 2 if use_split else W_s
    out_H = H_s

    stem = (npz_path.parent.parent.name + "_" + npz_path.stem) if (npz_path and npz_path.parent.name == "segments") else (npz_path.stem if npz_path else "demo")
    out_p = pathlib.Path(args.out) if args.out else (ed_dir / "exports" / f"{stem}_{tex_path.stem}_{mode}.mp4")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fps = float(clip.fps) if clip.fps > 1.0 else 30.0
    vw = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_W, out_H))
    written = 0
    for i, sp in enumerate(studio_paths):
        im_s = cv2.imread(sp)
        if im_s is None:
            continue
        if im_s.shape[:2] != (H_s, W_s):
            im_s = cv2.resize(im_s, (W_s, H_s), interpolation=cv2.INTER_AREA)
        if use_split:
            im_o = cv2.imread(overlay_paths[i])
            if im_o is not None:
                # Letterbox originálního videa do levé poloviny (W_s x H_s)
                ho, wo = im_o.shape[:2]
                sc = min(W_s / max(wo, 1), H_s / max(ho, 1))
                nw, nh = max(1, int(round(wo * sc))), max(1, int(round(ho * sc)))
                left = np.full((H_s, W_s, 3), (26, 20, 16), dtype=np.uint8)
                ox, oy = (W_s - nw) // 2, (H_s - nh) // 2
                left[oy:oy + nh, ox:ox + nw] = cv2.resize(im_o, (nw, nh), interpolation=cv2.INTER_AREA)
                frame = np.hstack([left, im_s])
            else:
                frame = np.hstack([im_s, im_s])
        else:
            frame = im_s
        vw.write(frame)
        written += 1
    vw.release()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    size_kb = round(out_p.stat().st_size / 1024.0, 1) if out_p.is_file() else 0.0
    emit_event("video.done", "ok", 1.0,
               f"uloženo MP4 ({written} snímků, {out_W}x{out_H}, {size_kb:.0f} KB) -> {out_p.name}",
               {"video_file": str(out_p.resolve()), "frames": written, "fps": fps,
                "width": out_W, "height": out_H, "size_kb": size_kb, "mode": mode})
    return 0


def _cmd_gen_motion(args) -> int:
    from avatar_one.sdk.nn import (
        Kin,
        MotionControlNet,
        find_default_motion_gen_checkpoint,
        generate_controlled_clip,
        load_motion_control_net,
        train_motion_control_net,
    )
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    tpl = _default_template()
    kin = Kin(template=tpl, device="cpu")
    ckpt_p = find_default_motion_gen_checkpoint(args.ckpt if args.ckpt else None)

    if args.train_arrays:
        emit_event("motion_gen.train", "running", 0.15, f"trénink MotionControlNet na {len(args.train_arrays)} klipech ({args.train_steps} kroků)")
        out_ckpt = pathlib.Path(args.ckpt) if args.ckpt else (REPO / "data" / "models" / "motion_gen.pt")
        net, tr_stats = train_motion_control_net(
            args.train_arrays, kin=kin, steps=int(args.train_steps), ckpt_out=out_ckpt, threads=2,
        )
        emit_event("motion_gen.train", "ok", 0.6,
                   f"MotionControlNet natrénován (loss {tr_stats['loss_start']:.4f} -> {tr_stats['loss_end']:.4f})", tr_stats)
    elif ckpt_p is not None:
        net = load_motion_control_net(ckpt_p, device="cpu")
    else:
        net = MotionControlNet(n_dof=kin.rom_lo.shape[0]).eval()

    emit_event("motion_gen.gen", "running", 0.7,
               f"generování {args.frames} snímků (walk={args.walk_speed:.2f} m/s, turn={args.turn_rate:.2f} rad/s, arm={args.arm_l:.2f}/{args.arm_r:.2f})")
    clip = generate_controlled_clip(
        net, kin=kin, n_frames=int(args.frames), fps=float(args.fps),
        walk_speed=float(args.walk_speed), turn_rate=float(args.turn_rate),
        arm_l=float(args.arm_l), arm_r=float(args.arm_r),
        polish_steps=int(args.polish),
    )
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    out_p = pathlib.Path(args.out) if args.out else (REPO / "data" / "derived" / "editor" / "preview_frames.json")
    export_clip_preview(
        tpl, clip, out_p, gestures=gestures,
        label=f"MotionControlNet (v={args.walk_speed:.1f}m/s, turn={args.turn_rate:.1f})",
    )
    meta = clip.meta or {}
    emit_event("motion_gen.done", "ok", 1.0,
               f"vygenerováno {clip.T} snímků (coll={meta.get('collision_mm', 0):.1f}mm, foot={meta.get('footprint_err_mm', 0):.1f}mm) -> {out_p.name}",
               {"preview_file": str(out_p), "frames": int(clip.T),
                "collision_mm": meta.get("collision_mm", 0.0),
                "footprint_err_mm": meta.get("footprint_err_mm", 0.0),
                "walk_map_score": meta.get("walk_map_score", 100.0)})
    return 0


def _cmd_demo_tour(args) -> int:
    from avatar_one.sdk.workflow.editor_api import EditorController

    ctl = EditorController()
    emit_event("demo.init", "running", 0.05, f"spouštím živou demonstraci editoru (pause={args.pause}s)")
    steps = ctl.run_demo_tour(pause_s=float(args.pause))
    emit_event("demo.done", "ok", 1.0, f"demonstrace dokončena ({len(steps)} kroků)", {"steps": len(steps)})
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=f"avatar-one SDK workflow CLI (v{VERSION})")
    ap.add_argument("--version", action="store_true", help="Vypíše verzi SDK")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list-actions", help="Vypíše JSON seznam všech podporovaných akcí editoru")

    p_sc = sub.add_parser("scan-clips", help="Najde dostupné reálné .arrays.npz klipy a videa")
    p_sc.add_argument("--root", type=str, default="", help="Volitelná kořenová složka k prohledání")
    p_sc.add_argument("--out", type=str, default="", help="Volitelná cesta k uložení clips_index.json")

    p_ep = sub.add_parser("export-preview", help="Vyexportuje 3D trajektorii 25 kloubů, kapslí těla a video overlay do preview_frames.json")
    p_ep.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ep.add_argument("--video", type=str, default="", help="Volitelná cesta k reálnému videu pro overlay s konturou")
    p_ep.add_argument("--avatar", type=str, default="", help="Volitelný název (avatar_100/101/102) nebo cesta k zapečené UV textuře těla")
    p_ep.add_argument("--program", type=str, default="", help="Volitelný scénář chování JSON")
    p_ep.add_argument("--out", type=str, default="", help="Výstupní JSON (výchozí preview_frames.json)")

    p_fm = sub.add_parser("fit-motion", help="Časoprostorový fit pohybu (spacetime/1)")
    p_fm.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fm.add_argument("--warm-start", type=str, default="", help="Volitelný FitNet .nn.npz warm-start")
    p_fm.add_argument("--fit-proportions", action="store_true", help="Optimalizovat sdílené proporce postavy")
    p_fm.add_argument("--max-iters", type=int, default=15)
    p_fm.add_argument("--in-place", action="store_true", help="Atomicky aktualizuje zdrojový .arrays.npz")
    p_fm.add_argument("--no-physics", action="store_true", help="Přeskočí fyzikální post-refiner (self-collision + footprint)")
    p_fm.add_argument("--no-preview", action="store_true", help="Přeskočí generování preview_frames.json")
    p_fm.add_argument("--out", type=str, default="")

    p_fb = sub.add_parser("fit-body", help="Fit proporcí postavy + extrakce knihovny gest")
    p_fb.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fb.add_argument("--out-dir", type=str, default="")

    p_nn = sub.add_parser("train-nn", help="Učení FitNet z spacetime/1 klipů (teacher)")
    p_nn.add_argument("--arrays", nargs="*", default=[], help="Jeden nebo více .arrays.npz klipů")
    p_nn.add_argument("--steps", type=int, default=8)
    p_nn.add_argument("--lr", type=float, default=1e-3)
    p_nn.add_argument("--ckpt-in", type=str, default="", help="Volitelný vstupní checkpoint pro doučení")
    p_nn.add_argument("--out", type=str, default="")

    p_in = sub.add_parser("infer-nn", help="Rychlá predikce FitNet + refine.py -> preview_frames.json")
    p_in.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_in.add_argument("--video", type=str, default="", help="Volitelná cesta k videu pro DQS overlay")
    p_in.add_argument("--body-shape", type=str, default="", help="Volitelná cesta k body_shape.json")
    p_in.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k .pt checkpointu FitNet")
    p_in.add_argument("--refine", type=int, default=35, help="Kroky refine.py (0 = surový FitNet)")
    p_in.add_argument("--out", type=str, default="", help="Výstupní preview_frames.json")

    p_hd = sub.add_parser("fit-head", help="Multi-view fit 3D hlavy (+ volitelný 4K UV bake)")
    p_hd.add_argument("--meta-dir", type=str, default="")
    p_hd.add_argument("--video", type=str, default="")
    p_hd.add_argument("--template-mesh", type=str, default="")
    p_hd.add_argument("--max-views", type=int, default=8)
    p_hd.add_argument("--bake-res", type=int, default=1024)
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
    p_glb.add_argument("--out", type=str, default="", help="Výstupní .glb soubor")

    p_bb = sub.add_parser("bake-body", help="Zapeče 1K/2K UV texturu celého 3D těla (base_rig.npz) z turnaround videa")
    p_bb.add_argument("--arrays", type=str, default="", help="Cesta k turnaround .arrays.npz")
    p_bb.add_argument("--video", type=str, default="", help="Volitelná cesta ke zdrojovému videu")
    p_bb.add_argument("--resolution", type=int, default=1024)
    p_bb.add_argument("--views", type=int, default=14)
    p_bb.add_argument("--out", type=str, default="")

    p_ev = sub.add_parser("export-video", help="Vyrenderuje a uloží MP4 video 3D UV avatara (studio nebo 1:1 split s předlohou)")
    p_ev.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ev.add_argument("--avatar", type=str, default="", help="Název (avatar_100/101/102) nebo cesta k UV textuře")
    p_ev.add_argument("--mode", type=str, default="studio", choices=["studio", "split"], help="studio | split (vlevo video, vpravo 3D UV avatar)")
    p_ev.add_argument("--yaw", type=float, default=0.0, help="Rotace kamery kolem avatara ve stupních")
    p_ev.add_argument("--out", type=str, default="", help="Výstupní .mp4 soubor")

    p_gm = sub.add_parser("gen-motion", help="Neurální generátor bezkolizního 3D pohybu z controls (MotionControlNet)")
    p_gm.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k motion_gen.pt")
    p_gm.add_argument("--train-arrays", nargs="*", default=[], help="Volitelné .arrays.npz klipy pro rychlé natrénování")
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

    args = ap.parse_args()
    if args.version:
        print(f"avatar-one sdk {VERSION}")
        return
    dispatch = {
        "list-actions": _cmd_list_actions,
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
        "demo-tour": _cmd_demo_tour,
    }
    if args.cmd in dispatch:
        raise SystemExit(dispatch[args.cmd](args))
    ap.print_help()


if __name__ == "__main__":
    main()
