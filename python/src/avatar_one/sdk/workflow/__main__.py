"""CLI vstupní bod `python -m avatar_one.sdk.workflow` (volá i C++ GUI `avatar-one-gui`)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from avatar_one.sdk import VERSION
from avatar_one.sdk.workflow import emit_event

REPO = pathlib.Path(__file__).resolve().parents[5]


def _load_clip_from_arrays_npz(path: pathlib.Path):
    import numpy as np
    from avatar_one.sdk.core import MotionClip

    d = np.load(path, allow_pickle=False)
    files = set(d.files)
    q = np.asarray(d["q_fit" if "q_fit" in files else "q_track"], float)
    rp = np.asarray(d["root_pos_fit" if "root_pos_fit" in files else "root_pos"], float) if (
        "root_pos_fit" in files or "root_pos" in files) else np.zeros((len(q), 3))
    rr = np.asarray(d["root_rot_fit" if "root_rot_fit" in files else "root_rot"], float) if (
        "root_rot_fit" in files or "root_rot" in files) else np.zeros((len(q), 3))
    fr = np.asarray(d["frame" if "frame" in files else "frames"], int)
    fps = float(d["fps"]) if "fps" in files else 30.0
    return MotionClip(frames=fr, fps=fps, q=q, root_pos=rp, root_rot=rr, solver="spacetime/1")


def _cmd_runtime_demo(args) -> int:
    from avatar_one.sdk.core import load_template
    from avatar_one.sdk.events import AvatarIntent
    from avatar_one.sdk.runtime import AvatarRuntime

    tpl = load_template(REPO / "templates" / "species" / "human-ragdoll.json")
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

    # Vypustit intent i jako NDJSON událost pro C++ GUI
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


def main() -> None:
    ap = argparse.ArgumentParser(description=f"avatar-one SDK workflow CLI (v{VERSION})")
    ap.add_argument("--version", action="store_true", help="Vypíše verzi SDK")
    sub = ap.add_subparsers(dest="cmd")

    p_rt = sub.add_parser("runtime-demo", help="Vertikální průřez: MotionClip + AvatarIntent -> RT tělo + mimika")
    p_rt.add_argument("--clip", type=str, default="", help="Volitelná cesta k .arrays.npz")
    p_rt.add_argument("--intent", type=str, default="", help="Volitelná cesta k AvatarIntent JSON")
    p_rt.add_argument("--frames", type=int, default=45)
    p_rt.add_argument("--fps", type=float, default=30.0)

    args = ap.parse_args()
    if args.version:
        print(f"avatar-one sdk {VERSION}")
        return
    if args.cmd == "runtime-demo":
        raise SystemExit(_cmd_runtime_demo(args))
    ap.print_help()


if __name__ == "__main__":
    main()
