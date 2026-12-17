"""CLI export, import, bake, and neural motion handlers for avatar_one.sdk.workflow."""

from __future__ import annotations

import json
import pathlib

from avatar_one.sdk.workflow import emit_event

REPO = pathlib.Path(__file__).resolve().parents[5]
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)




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

    new_entry = {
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
    }
    existing_idx = next((i for i, c in enumerate(idx["clips"]) if c.get("video_path") == v_abs), None)
    if existing_idx is not None:
        idx["clips"][existing_idx].update(new_entry)
    else:
        idx["clips"].insert(0, new_entry)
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
    from avatar_one.sdk.runtime.preview import _find_base_rig, resolve_body_shape

    rig = _find_base_rig()
    if rig is None:
        emit_event("export.glb.error", "error", 1.0, "nenalezen base_rig.npz")
        return 1

    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(REPO, avatar_id)
        tex = None
        av = getattr(args, "avatar", "") or ""
        if av and pathlib.Path(av).is_file():
            tex = pathlib.Path(av)
        elif project.body_texture_path.is_file():
            tex = project.body_texture_path

        explicit_shape = getattr(args, "shape", "") or ""
        if explicit_shape and pathlib.Path(explicit_shape).is_file():
            import numpy as np

            bs = json.loads(pathlib.Path(explicit_shape).read_text(encoding="utf-8"))
            bv, gv = bs.get("bone_vec"), bs.get("girth_vec")
            bone = np.asarray(bv, dtype=np.float32) if bv is not None else None
            girth = np.asarray(gv, dtype=np.float32) if gv is not None else None
        else:
            bone, girth = project.load_body_shape()

        head_npz = pathlib.Path(args.head_npz) if getattr(args, "head_npz", "") else None
        if head_npz is None and project.head_deformed_path.is_file():
            head_npz = project.head_deformed_path
        head_tex = pathlib.Path(args.head_texture) if getattr(args, "head_texture", "") else None
        if head_tex is None and head_npz is not None and project.head_texture_path.is_file():
            head_tex = project.head_texture_path

        out_p = pathlib.Path(args.out) if getattr(args, "out", "") else project.glb_path
    else:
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

        bone, girth, _ = resolve_body_shape(
            base_dir=ed_dir,
            explicit_path=getattr(args, "shape", "") or None,
            strict_video=False,
        )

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
    ev_info = dict(info)
    if project is not None:
        project.update_stage(
            "export_glb",
            "ok",
            metrics={
                "glb_path": str(out_p),
                "n_verts": int(info["n_verts"]),
                "n_tris": int(info["n_tris"]),
                "bytes": int(info["bytes"]),
                "has_head": head_npz is not None,
                "has_body_texture": tex is not None,
                "has_head_texture": head_tex is not None,
            },
        )
        ev_info["avatar_id"] = project.avatar_id
    emit_event("export.glb.done", "ok", 1.0,
               f"GLB hotov: {out_p.name} ({info['n_verts']}v, {info['n_tris']}t, {info['bytes'] // 1024} KB)",
               ev_info)
    return 0


def _cmd_bake_body(args) -> int:
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.texture.body_bake import bake_body_texture, generate_body_bump_map
    from avatar_one.sdk.runtime.preview import _find_base_rig, _find_video_for_meta, resolve_body_shape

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

    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(REPO, avatar_id)
        bone, girth = project.load_body_shape()
    else:
        bone, girth, _ = resolve_body_shape(
            base_dir=REPO / "data" / "derived" / "editor",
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
        out_p = REPO / "data" / "derived" / "editor" / "body_texture_uv.png"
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


def _cmd_export_video(args) -> int:
    import cv2
    import numpy as np
    import shutil
    from avatar_one.sdk.fit.texture.body_bake import render_textured_dqs_sequence
    from avatar_one.sdk.runtime.preview import _find_base_rig, _yaw_only_view_matrix, export_clip_preview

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
        M_view = _yaw_only_view_matrix(None)
        if npz_path and npz_path.is_file():
            with np.load(npz_path, allow_pickle=True) as d:
                files = set(d.files)
                if {"head_rot_world", "head_rot_cam"} <= files:
                    R_hw = _Rot.from_rotvec(np.asarray(d["head_rot_world"], float)[0]).as_matrix()
                    R_hc = _Rot.from_rotvec(np.asarray(d["head_rot_cam"], float)[0]).as_matrix()
                    M_view = _yaw_only_view_matrix(R_hc @ R_hw.T)
                elif "R_cw" in files:
                    M_view = _yaw_only_view_matrix(np.asarray(d["R_cw"], float)[0])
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
        discover_corpus_clips,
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

    train_all = bool(getattr(args, "train_all", False))
    if args.train_arrays or train_all:
        idx_file = REPO / "data" / "derived" / "editor" / "clips_index.json"
        if train_all:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=args.train_arrays)
        else:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=args.train_arrays, extra_boost=3.0)
        if not t_paths:
            t_paths = [pathlib.Path(p) for p in (args.train_arrays or []) if p and pathlib.Path(p).is_file()]
            t_weights = None
            t_ids = None
        out_ckpt = pathlib.Path(args.ckpt) if args.ckpt else (REPO / "data" / "models" / "motion_gen.pt")
        ckpt_in = None if bool(getattr(args, "scratch", False)) else (out_ckpt if out_ckpt.is_file() else ckpt_p)
        resume_tag = f"resume={ckpt_in.name}" if (ckpt_in and pathlib.Path(ckpt_in).is_file()) else "scratch"
        emit_event("motion_gen.train", "running", 0.15,
                   f"kumulativní MotionControlNet na {len(t_paths)} klipech ({args.train_steps} kroků, {resume_tag})")
        net, tr_stats = train_motion_control_net(
            t_paths, kin=kin, steps=int(args.train_steps),
            ckpt_in=ckpt_in, ckpt_out=out_ckpt,
            clip_weights=t_weights, clip_ids=t_ids, threads=2,
        )
        emit_event("motion_gen.train", "ok", 0.6,
                   f"MotionControlNet uložen ({tr_stats['n_clips']} klipů, celkem {tr_stats['total_steps']} kroků, loss {tr_stats['loss_start']:.4f} -> {tr_stats['loss_end']:.4f})",
                   tr_stats)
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


