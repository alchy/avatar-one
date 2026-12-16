"""Testy vertikálního průřezu `avatar_one.sdk.runtime` + CLI `runtime-demo` (tělo + hlava/mimika + mozek)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from avatar_one.sdk.core import MotionClip, load_template
from avatar_one.sdk.events import AvatarIntent
from avatar_one.sdk.runtime import AvatarRuntime, apply_foot_locking

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def test_runtime_steps_body_head_and_visemes():
    T = 20
    q = np.zeros((T, 40))
    rp = np.stack([np.zeros(T), np.zeros(T), np.linspace(0, 0.5, T)], axis=1)
    rr = np.zeros((T, 3))
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr)
    rt = AvatarRuntime(TPL, clip=clip)

    intent = AvatarIntent(
        turn_id=7, phase="speaking", spoken_text="Ahoj",
        polarity="yes", gesture_hint="nod", gaze_hint="up_think",
        visemes=[{"t": 0.0, "viseme": "AA", "weight": 0.9}, {"t": 0.35, "viseme": "REST", "weight": 0.0}],
        mood={"qud_question": 0.8, "phrase_end_t_s": 0.35, "blink_trigger": 1.0},
    )
    rt.apply_intent(intent)

    ev_names = []
    max_jaw, max_blink, max_nod = 0.0, 0.0, 0.0
    ix_nod = TPL.dof_index("atlanto_nod")
    for _ in range(25):
        rf = rt.step(1.0 / 30.0)
        max_jaw = max(max_jaw, rf.face.jaw_open)
        max_blink = max(max_blink, rf.face.blink)
        max_nod = max(max_nod, abs(float(rf.pose.q[ix_nod])))
        for e in rf.events:
            ev_names.append(e.playback_event)

    assert "speaking_started" in ev_names
    assert "speaking_done" in ev_names
    assert max_jaw > 0.5
    assert max_blink > 0.7
    assert max_nod > 0.08


def test_workflow_runtime_demo_cli_streams_ndjson():
    env = dict(os.environ, PYTHONPATH=str(REPO / "python" / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "runtime-demo", "--frames", "35", "--fps", "30"],
        env=env, capture_output=True, text=True, check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    schemas = {ln.get("schema") or ln.get("format") for ln in lines}
    assert "ithaca-job-events/1" in schemas
    assert "ithaca-avatar-intent/1" in schemas
    assert "ithaca-avatar-perception/1" in schemas


def test_ik_foot_locking_and_state_machine():
    T = 12
    q = np.zeros((T, len(TPL.dofs)), dtype=float)
    q[:, TPL.dof_index("knee_flexion_l")] = 0.25
    q[:, TPL.dof_index("hip_flexion_l")] = np.linspace(0.0, 0.22, T)  # umělý prokluz levé nohy
    rp = np.zeros((T, 3), dtype=float)
    rr = np.zeros((T, 3), dtype=float)
    cf = np.zeros((T, 2), dtype=bool)
    cf[:, 0] = True  # levá noha je ukotvena na zemi
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, contact_feet=cf)

    locked, stats = apply_foot_locking(TPL, clip, strength=0.95, iters=3)
    assert stats["slip_before_mm"] > 30.0
    assert stats["slip_after_mm"] < stats["slip_before_mm"] * 0.35

    # Ověření plynulého stavového automatu walk -> idle -> walk
    rt = AvatarRuntime(TPL, clip=locked, foot_lock=True)
    f_walk = rt.step(0.05)
    assert f_walk.perception.active_action == "walk"
    rt.set_state("idle", blend_s=0.2)
    f_mid = rt.step(0.1)
    f_idle = rt.step(0.15)
    assert abs(float(f_idle.pose.q[TPL.dof_index("knee_flexion_l")])) < 0.05
