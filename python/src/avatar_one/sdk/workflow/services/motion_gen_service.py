"""Typované služby L5 pro generování řízeného pohybu (`MotionControlNet`) a svalové RL."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _default_template,
    _load_clip_from_arrays_npz,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path


@dataclass(frozen=True)
class GenMotionConfig:
    """Konfigurace generování řízeného pohybu (`MotionControlNet`)."""

    ckpt: pathlib.Path | str | None = None
    train_arrays: Sequence[pathlib.Path | str] = ()
    train_all: bool = False
    scratch: bool = False
    train_steps: int = 120
    walk_speed: float = 0.9
    turn_rate: float = 0.0
    arm_l: float = 0.0
    arm_r: float = 0.0
    frames: int = 60
    fps: float = 30.0
    polish: int = 15
    avatar: str = ""
    out: pathlib.Path | str | None = None
    threads: int = 2
    repo: pathlib.Path = REPO_ROOT
    waypoints: tuple[tuple[int, float, float], ...] | list[tuple[int, float, float]] = ()
    auto_pin_contacts: bool = False
    hand_gesture: str = ""
    gesture_side: str = "both"
    gesture_weight: float = 1.0


def _build_kinematic_constraints(waypoints: Sequence[Any], auto_pin_contacts: bool) -> Any | None:
    """Sestaví `KinematicConstraintSet` z `(frame, x_m, z_m)` waypointů a `auto_pin_contacts`."""
    from avatar_one.sdk.nn.motion_constraints import KinematicConstraintSet, Waypoint2D

    wps = tuple(
        wp
        if isinstance(wp, Waypoint2D)
        else Waypoint2D(
            frame=int(wp[0]),
            x=float(wp[1]),
            z=float(wp[2]),
            yaw_rad=(float(wp[3]) if len(wp) >= 4 and wp[3] is not None else None),
        )
        for wp in (waypoints or ())
    )
    if not wps and not auto_pin_contacts:
        return None
    return KinematicConstraintSet(waypoints=wps, auto_pin_contacts=bool(auto_pin_contacts))


@dataclass(frozen=True)
class TrainMuscleRlConfig:
    """Konfigurace RL tréninku fyzikální chůze s 20 pseudo-svaly."""

    arrays: pathlib.Path | str = ""
    episodes: int = 80
    steps: int = 120
    lr: float = 8e-3
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


def run_gen_motion(cfg: GenMotionConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vygeneruje řízený 3D pohyb přes `MotionControlNet` (s volitelným doučením) a uloží náhled."""
    from avatar_one.sdk.nn import (
        Kin,
        MotionControlNet,
        discover_corpus_clips,
        find_default_motion_gen_checkpoint,
        generate_controlled_clip,
        load_motion_control_net,
        train_motion_control_net,
    )
    from avatar_one.sdk.physics.joint_effort import REGIONS, compute_clip_joint_effort
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.hand_gestures import apply_hand_gesture
    from avatar_one.sdk.runtime.preview import export_clip_preview

    c = dataclasses.replace(cfg or GenMotionConfig(), **overrides) if overrides else (cfg or GenMotionConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    kin = Kin(template=tpl, device="cpu")
    explicit_ckpt = _opt_path(c.ckpt)
    ckpt_p = find_default_motion_gen_checkpoint(str(explicit_ckpt) if explicit_ckpt is not None else None)

    train_arrs = [str(p) for p in (c.train_arrays or ()) if p]
    if train_arrs or c.train_all:
        idx_file = repo / "data" / "derived" / "editor" / "clips_index.json"
        if c.train_all:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=train_arrs)
        else:
            t_paths, t_weights, t_ids = discover_corpus_clips(idx_file, extra_clips=train_arrs, extra_boost=3.0)
        if not t_paths:
            t_paths = [pathlib.Path(p) for p in train_arrs if pathlib.Path(p).is_file()]
            t_weights, t_ids = None, None
        out_ckpt = explicit_ckpt if explicit_ckpt is not None else (repo / "data" / "models" / "motion_gen.pt")
        ckpt_in = None if c.scratch else (out_ckpt if out_ckpt.is_file() else ckpt_p)
        resume_tag = f"resume={ckpt_in.name}" if (ckpt_in and pathlib.Path(ckpt_in).is_file()) else "scratch"
        emit_event("motion_gen.train", "running", 0.15,
                   f"kumulativní MotionControlNet na {len(t_paths)} klipech ({c.train_steps} kroků, {resume_tag})")
        net, tr_stats = train_motion_control_net(
            t_paths, kin=kin, steps=int(c.train_steps),
            ckpt_in=ckpt_in, ckpt_out=out_ckpt,
            clip_weights=t_weights, clip_ids=t_ids, threads=max(1, int(c.threads)),
        )
        emit_event("motion_gen.train", "ok", 0.6,
                   f"MotionControlNet uložen ({tr_stats['n_clips']} klipů, celkem {tr_stats['total_steps']} kroků, loss {tr_stats['loss_start']:.4f} -> {tr_stats['loss_end']:.4f})",
                   tr_stats)
    elif ckpt_p is not None:
        net = load_motion_control_net(ckpt_p, device="cpu")
    else:
        net = MotionControlNet(n_dof=kin.rom_lo.shape[0]).eval()

    constraints = _build_kinematic_constraints(c.waypoints, bool(c.auto_pin_contacts))
    emit_event("motion_gen.gen", "running", 0.7,
               f"generování {c.frames} snímků (walk={c.walk_speed:.2f} m/s, turn={c.turn_rate:.2f} rad/s, arm={c.arm_l:.2f}/{c.arm_r:.2f})")
    clip = generate_controlled_clip(
        net, kin=kin, n_frames=int(c.frames), fps=float(c.fps),
        walk_speed=float(c.walk_speed), turn_rate=float(c.turn_rate),
        arm_l=float(c.arm_l), arm_r=float(c.arm_r),
        polish_steps=int(c.polish),
        constraints=constraints,
    )
    gesture_name = str(c.hand_gesture or "").strip()
    if gesture_name:
        clip = apply_hand_gesture(
            tpl,
            clip,
            gesture_name,
            side=str(c.gesture_side or "both"),
            weight=float(c.gesture_weight),
        )
    try:
        effort_summary = compute_clip_joint_effort(tpl, clip)["summary"]
    except Exception:
        effort_summary = {
            "mean_power_w": 0.0,
            "peak_torque_nm": 0.0,
            "peak_joint": "none",
            "region_mean_effort": {r: 0.0 for r in REGIONS},
        }
    gestures = extract_gestures_from_clip(tpl, clip)["gestures"]
    explicit_out = _opt_path(c.out)
    out_p = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "preview_frames.json")
    export_clip_preview(
        tpl, clip, out_p, gestures=gestures,
        label=f"MotionControlNet (v={c.walk_speed:.1f}m/s, turn={c.turn_rate:.1f})",
    )
    meta = clip.meta or {}
    detail = f"vygenerováno {clip.T} snímků (coll={meta.get('collision_mm', 0):.1f}mm, foot={meta.get('footprint_err_mm', 0):.1f}mm) -> {out_p.name}"
    metrics: dict[str, Any] = {
        "preview_file": str(out_p), "frames": int(clip.T),
        "collision_mm": meta.get("collision_mm", 0.0),
        "footprint_err_mm": meta.get("footprint_err_mm", 0.0),
        "walk_map_score": meta.get("walk_map_score", 100.0),
        "biomechanics": effort_summary,
        "mean_power_w": float(effort_summary.get("mean_power_w", 0.0)),
        "peak_torque_nm": float(effort_summary.get("peak_torque_nm", 0.0)),
    }
    if isinstance(meta.get("constraints"), dict):
        metrics["constraints"] = dict(meta["constraints"])
    if gesture_name:
        metrics["hand_gesture"] = gesture_name
        metrics["gesture_side"] = str(c.gesture_side or "both")
        metrics["gesture_weight"] = float(c.gesture_weight)
    emit_event("motion_gen.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="motion_gen.done", detail=detail, out_path=out_p, metrics=metrics)


def run_train_muscle_rl(cfg: TrainMuscleRlConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Spustí RL optimalizaci fyzikální chůze s 20 pseudo-svaly a uloží náhled."""
    from avatar_one.sdk.body.kin import Kin
    from avatar_one.sdk.nn.muscle_rl import train_muscle_walk_rl
    from avatar_one.sdk.runtime.behavior import extract_gestures_from_clip
    from avatar_one.sdk.runtime.preview import export_clip_preview

    c = dataclasses.replace(cfg or TrainMuscleRlConfig(), **overrides) if overrides else (cfg or TrainMuscleRlConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    npz_p = pathlib.Path(c.arrays)
    ref_clip = _load_clip_from_arrays_npz(npz_p)
    emit_event("muscle_rl.init", "running", 0.1,
               f"RL fyzikální chůze s 20 pseudo-svaly ({npz_p.stem}, ep={c.episodes}, steps={c.steps})")
    rollout, stats = train_muscle_walk_rl(
        ref_clip, episodes=int(c.episodes), max_steps=int(c.steps), lr=float(c.lr), kin=Kin(tpl),
    )
    explicit_out = _opt_path(c.out)
    out_p = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "preview_muscle_rl.json")
    gestures = extract_gestures_from_clip(tpl, rollout)["gestures"]
    export_clip_preview(tpl, rollout, out_p, gestures=gestures, label=f"{npz_p.stem}_muscle_rl", arrays_npz=None)
    verdict = "JDE DÁL BEZ PÁDU" if not stats["fallen_after"] else f"SPADL v kroku {stats['steps_after']}"
    detail = (
        f"RL hotovo ({verdict}): před={stats['steps_before']}/{stats['max_steps']} "
        f"({'pád' if stats['fallen_before'] else 'ok'}, {stats['dist_before_m']:.2f}m) -> "
        f"po={stats['steps_after']}/{stats['max_steps']} ({stats['dist_after_m']:.2f}m, F={stats['mean_force_N']:.0f}N)"
    )
    emit_event("muscle_rl.done", "ok", 1.0, detail, stats)
    return ServiceResult(exit_code=0, stage="muscle_rl.done", detail=detail, out_path=out_p, metrics=dict(stats))
