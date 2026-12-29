"""CLI runtime, preview, behavior, clip scanning, and demo handlers for avatar_one.sdk.workflow."""

from __future__ import annotations

import json
import pathlib
import sys

from avatar_one.sdk import VERSION
from avatar_one.sdk.core.paths import REPO_ROOT, clip_meta_search_roots
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)

_DEFAULT_REPO = REPO_ROOT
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
        "id": "motion-metrics",
        "label": "Metriky kvality pohybu a siluety",
        "tab": "motion",
        "description": "Spočítá objektivní metriky pohybu (spin, kroky, skluz, ryv, zdvih) a siluety (IoU, přečnívání, nedoplnění).",
        "args": ["--arrays", "--refine-steps", "--silhouette-steps", "--existing", "--out"],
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

    repo = _get_repo()
    root = pathlib.Path(args.root) if getattr(args, "root", "") else repo
    projects = list_projects(root)
    payload = {
        "format": "ithaca-avatars/1",
        "count": len(projects),
        "avatars": projects,
    }
    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


def _cmd_scan_clips(args) -> int:
    from avatar_one.sdk.runtime.preview import scan_available_clips

    repo = _get_repo()
    roots = [pathlib.Path(args.root)] if args.root else clip_meta_search_roots(repo)
    index = scan_available_clips(roots)
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        default_out = repo / "data" / "derived" / "editor" / "clips_index.json"
        default_out.parent.mkdir(parents=True, exist_ok=True)
        default_out.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(index, ensure_ascii=False), file=sys.stdout, flush=True)
    emit_event("clips.done", "ok", 1.0, f"nalezeno {index['count']} reálných klipů",
               {"count": index["count"], "index_file": str(args.out or (repo / "data" / "derived" / "editor" / "clips_index.json"))})
    return 0


def _cmd_export_preview(args) -> int:
    import shutil
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    repo = _get_repo()
    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)
    if getattr(args, "with_mirror", False):
        from avatar_one.sdk.body.kin import Kin
        from avatar_one.sdk.nn.train import concat_orig_and_mirror_clip
        clip = concat_orig_and_mirror_clip(clip, Kin(tpl))
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    out_p = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    avatar_id = getattr(args, "avatar_id", "") or ""
    project = None
    bone_shape, girth_shape = None, None
    if avatar_id:
        from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        if allow_nonuniform_body_shape():
            bone_shape, girth_shape = project.load_body_shape()

    av = getattr(args, "avatar", "")
    if av:
        av_p = pathlib.Path(av)
        if not av_p.is_file():
            cand = repo / "data" / "derived" / "editor" / "avatars" / (av if av.endswith(".png") else f"{av}.png")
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


def _cmd_run_behavior(args) -> int:
    import numpy as np
    from avatar_one.sdk.runtime import AvatarRuntime
    from avatar_one.sdk.runtime.behavior import BehaviorProgram

    repo = _get_repo()
    tpl = _default_template()
    prog_path = pathlib.Path(args.program) if args.program else (repo / "examples" / "behaviors" / "studio_welcome.json")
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

    prev_path = pathlib.Path(args.out) if out_is_json else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    export_clip_preview(tpl, beh_clip, prev_path, face_seq=face_seq, label=f"behavior:{prog.name}")

    emit_event("behavior.done", "ok", 1.0,
               f"scénář '{prog.name}' dokončen ({n_frames} snímků, max_jaw={max(jaws):.2f})",
               {"program": prog.name, "frames": n_frames, "max_jaw": round(float(max(jaws)), 3),
                "preview_file": str(prev_path)})
    return 0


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


def _cmd_demo_tour(args) -> int:
    from avatar_one.sdk.workflow.editor_api import EditorController

    ctl = EditorController()
    emit_event("demo.init", "running", 0.05, f"spouštím živou demonstraci editoru (pause={args.pause}s)")
    steps = ctl.run_demo_tour(pause_s=float(args.pause))
    emit_event("demo.done", "ok", 1.0, f"demonstrace dokončena ({len(steps)} kroků)", {"steps": len(steps)})
    return 0
