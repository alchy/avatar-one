"""Typované služby L5 pro skenování klipů, export 3D náhledu, scénáře chování a RT demo."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import sys
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT, clip_meta_search_roots
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path


@dataclass(frozen=True)
class ScanClipsConfig:
    """Konfigurace vyhledání dostupných `.arrays.npz` klipů a videí."""

    root: pathlib.Path | str | None = None
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class ExportPreviewConfig:
    """Konfigurace exportu `ithaca-preview/1` JSON + ITHM meshe a video overlay."""

    arrays: pathlib.Path | str | None = None
    video: pathlib.Path | str | None = None
    avatar: str = ""
    program: pathlib.Path | str | None = None
    avatar_id: str = ""
    head_bank: pathlib.Path | str | None = None
    with_mirror: bool = False
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class RunBehaviorConfig:
    """Konfigurace běhu programovatelného scénáře chování (`ithaca-behavior/1`)."""

    program: pathlib.Path | str | None = None
    clip: pathlib.Path | str | None = None
    fps: float = 30.0
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class RuntimeDemoConfig:
    """Konfigurace vertikálního RT dema (`MotionClip` + `AvatarIntent/1` -> `AvatarRuntime`)."""

    clip: pathlib.Path | str | None = None
    intent: pathlib.Path | str | None = None
    frames: int = 45
    fps: float = 30.0
    repo: pathlib.Path = REPO_ROOT


def run_scan_clips(cfg: ScanClipsConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vyhledá dostupné `.arrays.npz` klipy a zapíše `clips_index.json`."""
    from avatar_one.sdk.runtime.preview import scan_available_clips

    c = dataclasses.replace(cfg or ScanClipsConfig(), **overrides) if overrides else (cfg or ScanClipsConfig())
    repo = pathlib.Path(c.repo)
    explicit_root = _opt_path(c.root)
    roots = [explicit_root] if explicit_root is not None else clip_meta_search_roots(repo)
    index = scan_available_clips(roots)
    explicit_out = _opt_path(c.out)
    out_p = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "clips_index.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(index, ensure_ascii=False), file=sys.stdout, flush=True)
    detail = f"nalezeno {index['count']} reálných klipů"
    metrics = {"count": index["count"], "index_file": str(out_p)}
    emit_event("clips.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="clips.done", detail=detail, out_path=out_p, metrics=metrics)


def run_export_preview(cfg: ExportPreviewConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vyexportuje 3D klouby, kapsle, ITHM mesh a video overlay do `ithaca-preview/1`."""
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    c = dataclasses.replace(cfg or ExportPreviewConfig(), **overrides) if overrides else (cfg or ExportPreviewConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_path = _opt_path(c.arrays)
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)
    if c.with_mirror:
        from avatar_one.sdk.body.kin import Kin
        from avatar_one.sdk.nn.train import concat_orig_and_mirror_clip

        clip = concat_orig_and_mirror_clip(clip, Kin(tpl))
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    explicit_out = _opt_path(c.out)
    out_p = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    avatar_id = (c.avatar_id or "").strip()
    project = None
    bone_shape, girth_shape = None, None
    if avatar_id:
        from avatar_one.sdk.body.constants import allow_nonuniform_body_shape
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        if allow_nonuniform_body_shape():
            bone_shape, girth_shape = project.load_body_shape()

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

    emit_event("preview.export", "running", 0.5, f"Export 3D mesh & video overlay ({npz_path.stem if npz_path else 'demo'})...")
    explicit_video = _opt_path(c.video)
    explicit_hb = _opt_path(c.head_bank)
    payload = export_clip_preview(
        tpl, clip, out_p, gestures=gestures,
        label=npz_path.stem if npz_path else "demo",
        arrays_npz=npz_path,
        video_path=str(explicit_video) if explicit_video is not None else None,
        bone_shape=bone_shape,
        girth_shape=girth_shape,
        head_bank_dir=str(explicit_hb) if explicit_hb is not None else None,
    )
    ev_payload: dict[str, Any] = {
        "preview_file": str(out_p),
        "frames": int(clip.T),
        "gesture_count": len(gestures),
        "has_video_overlay": bool(payload["has_video_overlay"]),
    }
    if project is not None:
        ev_payload["avatar_id"] = project.avatar_id
    detail = (
        f"vyexportován 3D náhled ({clip.T} snímků, {len(gestures)} gest, "
        f"overlay={'ano' if payload['has_video_overlay'] else 'ne'}) -> {out_p.name}"
    )
    emit_event("preview.done", "ok", 1.0, detail, ev_payload)
    return ServiceResult(exit_code=0, stage="preview.done", detail=detail, out_path=out_p, metrics=ev_payload)


def run_behavior_program(cfg: RunBehaviorConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Provede scénář chování `ithaca-behavior/1` nad `AvatarRuntime` a vyexportuje 3D náhled."""
    import numpy as np
    from avatar_one.sdk.core import MotionClip
    from avatar_one.sdk.runtime import AvatarRuntime
    from avatar_one.sdk.runtime.behavior import BehaviorProgram
    from avatar_one.sdk.runtime.preview import export_clip_preview

    c = dataclasses.replace(cfg or RunBehaviorConfig(), **overrides) if overrides else (cfg or RunBehaviorConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    prog_path = _opt_path(c.program) or (repo / "examples" / "behaviors" / "studio_welcome.json")
    prog = BehaviorProgram.load(prog_path)
    clip_path = _opt_path(c.clip)
    clip = _load_clip_from_arrays_npz(clip_path) if (clip_path and clip_path.is_file()) else None
    rt = AvatarRuntime(tpl, clip=clip)

    emit_event("behavior.init", "running", 0.05, f"scénář '{prog.name}' ({len(prog.cues)} kroků, {len(prog.rules)} pravidel)")
    fps = max(float(c.fps), 1.0)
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
            emit_event(
                "behavior.step", "running" if i < n_frames - 1 else "ok",
                0.1 + 0.85 * ((i + 1) / n_frames),
                f"t={rf.t_s:.2f}s viseme={rf.face.active_viseme} jaw={rf.face.jaw_open:.2f} smile={smile:.2f}",
                {
                    "t_s": round(rf.t_s, 3), "jaw_open": round(rf.face.jaw_open, 3), "smile": round(smile, 3),
                    "brow_raise_l": round(rf.face.brow_raise_l, 3), "brow_raise_r": round(rf.face.brow_raise_r, 3),
                    "blink": round(rf.face.blink, 3), "gaze_yaw": round(rf.face.gaze_yaw_rad, 3),
                    "gaze_pitch": round(rf.face.gaze_pitch_rad, 3),
                },
            )

    beh_clip = MotionClip(
        frames=np.arange(n_frames, dtype=int), fps=fps,
        q=np.asarray(qs, dtype=float), root_pos=np.asarray(rps, dtype=float),
        root_rot=np.asarray(rrs, dtype=float), height=float(tpl.default_height), solver="behavior/1",
    )
    explicit_out = _opt_path(c.out)
    out_is_json = bool(explicit_out is not None and explicit_out.suffix.lower() == ".json")
    if explicit_out is not None and not out_is_json:
        explicit_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            explicit_out,
            q=np.asarray(qs, dtype=np.float32),
            jaw_open=np.asarray(jaws, dtype=np.float32),
            blink=np.asarray(blinks, dtype=np.float32),
            fps=np.array(fps, dtype=np.float32),
        )
    prev_path = explicit_out if (explicit_out is not None and out_is_json) else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    export_clip_preview(tpl, beh_clip, prev_path, face_seq=face_seq, label=f"behavior:{prog.name}")

    max_jaw = round(float(max(jaws)), 3)
    detail = f"scénář '{prog.name}' dokončen ({n_frames} snímků, max_jaw={max_jaw:.2f})"
    metrics = {"program": prog.name, "frames": n_frames, "max_jaw": max_jaw, "preview_file": str(prev_path)}
    emit_event("behavior.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="behavior.done", detail=detail, out_path=explicit_out or prev_path, metrics=metrics)


def run_runtime_demo(cfg: RuntimeDemoConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Spustí vertikální průřez `AvatarRuntime` s `AvatarIntent/1` a vypíše NDJSON události."""
    from avatar_one.sdk.events import AvatarIntent
    from avatar_one.sdk.runtime import AvatarRuntime

    c = dataclasses.replace(cfg or RuntimeDemoConfig(), **overrides) if overrides else (cfg or RuntimeDemoConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    clip_p = _opt_path(c.clip)
    clip = _load_clip_from_arrays_npz(clip_p) if (clip_p and clip_p.is_file()) else None
    rt = AvatarRuntime(tpl, clip=clip)
    emit_event("runtime.init", "ok", 0.1, f"template={tpl.id}, clip={'ano' if clip else 'neutral'}")

    intent_p = _opt_path(c.intent)
    if intent_p is not None and intent_p.is_file():
        intent = AvatarIntent.from_dict(json.loads(intent_p.read_text(encoding="utf-8")))
    else:
        intent = AvatarIntent(
            turn_id=1, phase="speaking", lang="cs",
            spoken_text="Ahoj, vítám tě ve virtuálním studiu.",
            stance="confident", polarity="yes", gesture_hint="nod", gaze_hint="user", confidence=0.95,
            visemes=[
                {"t": 0.0, "viseme": "AA", "weight": 0.85}, {"t": 0.2, "viseme": "OH", "weight": 0.75},
                {"t": 0.4, "viseme": "EE", "weight": 0.70}, {"t": 0.65, "viseme": "AA", "weight": 0.80},
                {"t": 0.9, "viseme": "REST", "weight": 0.0},
            ],
            mood={"valence": 0.6, "brow_raise_l": 0.25, "brow_raise_r": 0.25, "phrase_end_t_s": 0.95},
        )

    print(intent.to_ndjson(), file=sys.stdout, flush=True)
    rt.apply_intent(intent)
    n_fr = max(1, int(c.frames))
    dt = 1.0 / max(float(c.fps), 1.0)
    max_jaw = 0.0
    for i in range(n_fr):
        rf = rt.step(dt)
        max_jaw = max(max_jaw, rf.face.jaw_open)
        for ev in rf.events:
            print(json.dumps(ev.to_dict(), ensure_ascii=False), file=sys.stdout, flush=True)
        if i in (n_fr // 2, n_fr - 1):
            emit_event(
                "runtime.step", "running" if i < n_fr - 1 else "ok",
                (i + 1) / n_fr,
                f"t={rf.t_s:.2f}s viseme={rf.face.active_viseme} jaw={rf.face.jaw_open:.2f}",
                {"jaw_open": rf.face.jaw_open, "blink": rf.face.blink, "max_jaw": round(max_jaw, 3)},
            )
    return ServiceResult(exit_code=0, stage="runtime.step", detail=f"frames={n_fr}", metrics={"frames": n_fr, "max_jaw": round(max_jaw, 3)})


__all__ = [
    "ExportPreviewConfig",
    "RunBehaviorConfig",
    "RuntimeDemoConfig",
    "ScanClipsConfig",
    "run_behavior_program",
    "run_export_preview",
    "run_runtime_demo",
    "run_scan_clips",
]
