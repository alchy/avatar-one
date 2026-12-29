"""Typované služby L5 pro FitNet trénink, inferenci a re-export MotionControlNet / svalového RL."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _build_cameras_and_kp2d,
    _default_template,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path
from avatar_one.sdk.workflow.services.motion_gen_service import (
    GenMotionConfig,
    TrainMuscleRlConfig,
    run_gen_motion,
    run_train_muscle_rl,
)


@dataclass(frozen=True)
class TrainNnConfig:
    """Konfigurace kumulativního tréninku `FitNet` na klipech korpusu nebo demo klipu."""

    arrays: Sequence[pathlib.Path | str] = ()
    use_all: bool = False
    no_replay: bool = False
    scratch: bool = False
    steps: int = 20
    lr: float = 3e-4
    ckpt_in: pathlib.Path | str | None = None
    out: pathlib.Path | str | None = None
    threads: int = 4
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class InferNnConfig:
    """Konfigurace FitNet inference + fyzikálně-siluetového doladění do `ithaca-preview/1`."""

    arrays: pathlib.Path | str | None = None
    video: pathlib.Path | str | None = None
    body_shape: pathlib.Path | str | None = None
    ckpt: pathlib.Path | str | None = None
    refine: int = 35
    avatar: str = ""
    head_bank: pathlib.Path | str | None = None
    out: pathlib.Path | str | None = None
    progress_every: int = 2
    live_preview: bool = True
    threads: int = 2
    repo: pathlib.Path = REPO_ROOT


def run_train_nn(cfg: TrainNnConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Natrénuje nebo kumulativně doučí `FitNet` a uloží checkpoint."""
    import numpy as np
    from avatar_one.sdk.nn import Kin, discover_corpus_clips, find_default_checkpoint, train_on_clips

    c = dataclasses.replace(cfg or TrainNnConfig(), **overrides) if overrides else (cfg or TrainNnConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    kin = Kin(tpl)
    explicit_paths = [pathlib.Path(p) for p in (c.arrays or ()) if p and pathlib.Path(p).is_file()]
    idx_file = repo / "data" / "derived" / "editor" / "clips_index.json"

    clip_weights: list[float] | None = None
    clip_ids: list[str] | None = None
    if c.use_all:
        paths, weights, ids = discover_corpus_clips(idx_file, extra_clips=explicit_paths)
        if paths:
            clip_inputs: list = paths
            clip_weights, clip_ids = weights, ids
        else:
            clip_inputs = explicit_paths
    elif explicit_paths:
        if not c.no_replay and idx_file.is_file():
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
            np.array([cm.f for cm in cams], dtype=np.float32),
            np.array([cm.cx for cm in cams], dtype=np.float32),
            np.array([cm.cy for cm in cams], dtype=np.float32),
        )
        clip_inputs = [(clip, kp2d.astype(np.float32), sc.astype(np.float32), cam_tuple)]

    steps = max(1, int(c.steps))
    explicit_out = _opt_path(c.out)
    out_path = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "fitnet_teacher.pt")

    ckpt_in = None
    explicit_ckpt_in = _opt_path(c.ckpt_in)
    if not c.scratch:
        if explicit_ckpt_in is not None:
            ckpt_in = explicit_ckpt_in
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
        clip_inputs, steps=steps, lr=float(c.lr), ckpt_in=ckpt_in, ckpt_out=out_path,
        on_step=_on_step, kin=kin, clip_weights=clip_weights, clip_ids=clip_ids,
        threads=max(1, int(c.threads)),
    )

    detail = (
        f"FitNet uložen ({out_path.name}): {summary['n_clips']} klipů, celkem {summary['total_steps']} kroků "
        f"({summary['runs']} běhů), loss {summary['loss_start']:.4f} -> {summary['loss_end']:.4f}"
    )
    metrics = {
        "checkpoint": str(out_path),
        "loss_first": round(float(summary["loss_start"]), 5),
        "loss_last": round(float(summary["loss_end"]), 5),
        "n_clips": int(summary["n_clips"]),
        "n_unique_clips": int(summary["n_unique_clips"]),
        "total_steps": int(summary["total_steps"]),
        "runs": int(summary["runs"]),
    }
    emit_event("nn.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="nn.done", detail=detail, out_path=out_path, metrics=metrics)


def run_infer_nn(cfg: InferNnConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Spustí `FitNet` inferenci (+ volitelný refine) a vyexportuje `ithaca-preview/1` JSON."""
    import shutil
    import numpy as np
    from avatar_one.sdk.nn import find_default_checkpoint, infer_on_arrays
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview, resolve_body_shape

    c = dataclasses.replace(cfg or InferNnConfig(), **overrides) if overrides else (cfg or InferNnConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_path = _opt_path(c.arrays)
    explicit_ckpt = _opt_path(c.ckpt)
    ckpt_path = find_default_checkpoint(str(explicit_ckpt) if explicit_ckpt is not None else None)
    ckpt_label = ckpt_path.name if ckpt_path else "untrained"
    explicit_out = _opt_path(c.out)
    out_p = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    explicit_video = _opt_path(c.video)
    video_stem = None
    if explicit_video is not None:
        video_stem = explicit_video.stem
    elif npz_path and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        video_stem = meta_dir.name
    live_label = f"{video_stem}/{npz_path.stem}" if (video_stem and npz_path) else (npz_path.stem if npz_path else "demo")

    emit_event("infer.init", "running", 0.08,
               f"FitNet inference ({live_label}, ckpt={ckpt_label}, refine={c.refine})")
    if npz_path and npz_path.is_file():
        def _on_infer_progress(meta: dict) -> None:
            if meta.get("skipped"):
                return
            phase, st, tot = str(meta.get("phase", "Infer")), int(meta.get("step", 1)), int(meta.get("total_steps", 1))
            prog, iou, kpe = float(meta.get("progress", 0.5)), float(meta.get("iou_pct", 0.0)), float(meta.get("kp_err_px", 0.0))
            emit_event(
                "nn.infer", "running", prog,
                f"{phase} [{st}/{tot}] · IoU {iou:.1f}% · kp {kpe:.1f}px",
                {"iou_pct": iou, "kp_err_px": kpe, "step": st, "total_steps": tot},
            )

        clip = infer_on_arrays(
            npz_path, ckpt_path=ckpt_path, refine_steps=int(c.refine),
            threads=max(1, int(c.threads)), template=tpl,
            video_path=str(explicit_video) if explicit_video is not None else None,
            on_progress=_on_infer_progress,
            progress_every=max(1, int(c.progress_every or 2)),
            live_dir=out_p.parent if c.live_preview else None,
            live_label=live_label,
        )
        label = f"{npz_path.stem} (FitNet {ckpt_path.stem if ckpt_path else 'init'})"
    else:
        clip = _make_demo_clip(tpl, n_frames=24)
        clip.solver = "fitnet/1+demo"
        label = "demo (FitNet)"
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]

    extra_dirs: list[pathlib.Path] = []
    if npz_path and npz_path.is_file():
        meta_dir = npz_path.parent.parent if npz_path.parent.name == "segments" else npz_path.parent
        extra_dirs.extend([meta_dir, npz_path.parent])

    explicit_bs_path = _opt_path(c.body_shape)
    explicit_bs = explicit_bs_path is not None
    if explicit_bs:
        bone_shape, girth_shape, bs_p = resolve_body_shape(
            base_dir=out_p.parent, video_stem=video_stem,
            explicit_path=str(explicit_bs_path),
            extra_dirs=extra_dirs, strict_video=True,
        )
        bs_src = bs_p.name if bs_p is not None else "explicit"
    elif isinstance(clip.meta, dict) and "fitnet_shape" in clip.meta:
        fs = clip.meta["fitnet_shape"]
        bone_shape = np.asarray(fs["bone_vec"], dtype=np.float32)
        girth_shape = np.asarray(fs["girth_vec"], dtype=np.float32)
        bs_src = "uniform_1" if (np.allclose(bone_shape, 1.0) and np.allclose(girth_shape, 1.0)) else "fitnet"
    else:
        bone_shape, girth_shape, bs_src = None, None, "uniform_1"

    av = (c.avatar or "").strip()
    if av:
        av_p = pathlib.Path(av)
        if not av_p.is_file():
            for nm in (av if av.endswith(".png") else f"{av}.png", f"avatar_{av}.png"):
                cand = repo / "data" / "derived" / "editor" / "avatars" / nm
                if cand.is_file():
                    av_p = cand
                    break
        if av_p.is_file():
            dst_tex = out_p.parent / "body_texture_uv.png"
            if av_p.resolve() != dst_tex.resolve():
                shutil.copy2(av_p, dst_tex)

    explicit_hb = _opt_path(c.head_bank)
    emit_event("nn.infer", "running", 0.96, f"Export 3D mesh & video overlay ({live_label})...")
    payload = export_clip_preview(
        tpl, clip, out_p, gestures=gestures, label=label, arrays_npz=npz_path,
        video_path=str(explicit_video) if explicit_video is not None else None,
        bone_shape=bone_shape, girth_shape=girth_shape,
        head_bank_dir=str(explicit_hb) if explicit_hb is not None else None,
    )
    detail = f"FitNet 3D náhled ({clip.T} snímků, {len(gestures)} gest, {clip.solver}, shape={bs_src}) -> {out_p.name}"
    metrics = {
        "preview_file": str(out_p), "frames": int(clip.T), "solver": clip.solver,
        "ckpt": str(ckpt_path) if ckpt_path else "", "shape_source": bs_src,
        "has_video_overlay": bool(payload.get("has_video_overlay", False)),
        "gesture_count": len(gestures),
    }
    emit_event("infer.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="infer.done", detail=detail, out_path=out_p, metrics=metrics)


__all__ = [
    "GenMotionConfig",
    "InferNnConfig",
    "TrainMuscleRlConfig",
    "TrainNnConfig",
    "run_gen_motion",
    "run_infer_nn",
    "run_train_muscle_rl",
    "run_train_nn",
]
