"""CLI neural training, inference, motion generation, and muscle RL handlers for avatar_one.sdk.workflow."""

from __future__ import annotations

import json
import pathlib
import sys

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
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


def _cmd_train_nn(args) -> int:
    import numpy as np
    from avatar_one.sdk.nn import Kin, discover_corpus_clips, find_default_checkpoint, train_on_clips

    repo = _get_repo()
    tpl = _default_template()
    kin = Kin(tpl)
    explicit_paths = [pathlib.Path(p) for p in (args.arrays or []) if p and pathlib.Path(p).is_file()]
    use_all = bool(getattr(args, "all", False))
    idx_file = repo / "data" / "derived" / "editor" / "clips_index.json"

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
    out_path = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "fitnet_teacher.pt")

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


def _cmd_infer_nn(args) -> int:
    import numpy as np
    from avatar_one.sdk.nn import find_default_checkpoint, infer_on_arrays, load_body_shape  # noqa: F401
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview, resolve_body_shape

    repo = _get_repo()
    tpl = _default_template()
    npz_path = pathlib.Path(args.arrays) if args.arrays else None
    ckpt_path = find_default_checkpoint(args.ckpt if args.ckpt else None)
    ckpt_label = ckpt_path.name if ckpt_path else "untrained"
    out_p = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "preview_frames.json")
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

    repo = _get_repo()
    tpl = _default_template()
    kin = Kin(template=tpl, device="cpu")
    ckpt_p = find_default_motion_gen_checkpoint(args.ckpt if args.ckpt else None)

    train_all = bool(getattr(args, "train_all", False))
    if args.train_arrays or train_all:
        idx_file = repo / "data" / "derived" / "editor" / "clips_index.json"
        if train_all:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=args.train_arrays)
        else:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=args.train_arrays, extra_boost=3.0)
        if not t_paths:
            t_paths = [pathlib.Path(p) for p in (args.train_arrays or []) if p and pathlib.Path(p).is_file()]
            t_weights = None
            t_ids = None
        out_ckpt = pathlib.Path(args.ckpt) if args.ckpt else (repo / "data" / "models" / "motion_gen.pt")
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
    out_p = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "preview_frames.json")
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


def _cmd_train_muscle_rl(args) -> int:
    from avatar_one.sdk.nn.kin import Kin
    from avatar_one.sdk.nn.muscle_rl import train_muscle_walk_rl
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    repo = _get_repo()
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
    out_p = pathlib.Path(args.out) if args.out else (repo / "data" / "derived" / "editor" / "preview_muscle_rl.json")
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
