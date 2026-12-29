"""Programování chování a výrazů (`ithaca-behavior/1`) + extrakce a knihovna gest z `MotionClip/1`.

Umožňuje uživateli v editoru `avatar-one-gui` psát / klikat scénáře chování:
  - časová osa událostí (`cues`: `speak`, `gesture`, `expression`, `gaze`, `pause`),
  - reaktivní pravidla (`rules`: `when` -> `do`, např. při otázce zvedni obočí a podívej se na uživatele),
  - automatická extrakce znovupoužitelných gest (paže, hlava, krok) z napasovaných videí (`MotionClip/1`).
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.events import AvatarIntent
from avatar_one.sdk.runtime import AvatarRuntime, RuntimeFrame
from avatar_one.sdk.runtime.hand_gestures import (
    GESTURE_CATALOG,
    apply_hand_gesture,
    eval_hand_gesture_delta,
    upper_body_dof_indices,
)

BEHAVIOR_FORMAT = "ithaca-behavior/1"
GESTURE_LIB_FORMAT = "ithaca-gesture-lib/1"


@dataclass
class BehaviorCue:
    """Jeden časovaný krok scénáře chování/výrazu."""

    t_s: float
    duration_s: float = 1.0
    kind: str = "gesture"  # speak | gesture | hand_gesture | expression | gaze | pause
    spoken_text: str = ""
    gesture: str = "none"  # nod | shake | shrug | tilt | open_hands | <hand_gesture>
    gaze_hint: str = "user"
    polarity: str | None = None
    mood: dict[str, float] = field(default_factory=dict)
    visemes: list[dict] = field(default_factory=list)
    hand_gesture: str | None = None
    side: str = "both"
    weight: float = 1.0

    def resolved_hand_gesture(self) -> str | None:
        if self.hand_gesture and self.hand_gesture in GESTURE_CATALOG:
            return self.hand_gesture
        if self.gesture in GESTURE_CATALOG:
            return self.gesture
        return None

    def to_intent(self, turn_id: int) -> AvatarIntent:
        mood = dict(self.mood)
        if self.duration_s > 0 and "phrase_end_t_s" not in mood:
            mood["phrase_end_t_s"] = self.duration_s
        hg = self.resolved_hand_gesture()
        if hg is not None:
            mood.setdefault("hand_gesture", hg)
        return AvatarIntent(
            turn_id=turn_id,
            ts_s=self.t_s,
            phase="speaking" if self.kind == "speak" else "idle",
            spoken_text=self.spoken_text,
            polarity=self.polarity,
            gesture_hint=hg if (self.kind == "hand_gesture" and hg is not None) else self.gesture,
            gaze_hint=self.gaze_hint,
            visemes=list(self.visemes),
            mood=mood,
        )


@dataclass
class BehaviorRule:
    """Reaktivní pravidlo chování (`when` spouštěč -> `do` akce/výraz)."""

    when: str  # "question" | "greeting" | "affirmation" | "negation" | "idle_timeout"
    gesture: str = "none"
    gaze_hint: str = "user"
    mood: dict[str, float] = field(default_factory=dict)


@dataclass
class BehaviorProgram:
    """Programovatelný scénář chování a výrazů avatara (`ithaca-behavior/1`)."""

    name: str
    description: str = ""
    cues: list[BehaviorCue] = field(default_factory=list)
    rules: list[BehaviorRule] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "BehaviorProgram":
        cues = [BehaviorCue(**c) for c in d.get("cues", [])]
        rules = [BehaviorRule(**r) for r in d.get("rules", [])]
        cues.sort(key=lambda c: c.t_s)
        return cls(name=str(d.get("name", "unnamed")), description=str(d.get("description", "")),
                   cues=cues, rules=rules)

    @classmethod
    def load(cls, path: pathlib.Path | str) -> "BehaviorProgram":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return {
            "format": BEHAVIOR_FORMAT,
            "name": self.name,
            "description": self.description,
            "cues": [c.__dict__ for c in self.cues],
            "rules": [r.__dict__ for r in self.rules],
        }

    def save(self, path: pathlib.Path | str) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def duration_s(self) -> float:
        if not self.cues:
            return 1.0
        return max(c.t_s + max(c.duration_s, 0.2) for c in self.cues)

    def apply_to_clip(self, template: Template, clip: MotionClip) -> MotionClip:
        """Aplikuje všechny `hand_gesture` akce scénáře plynule na `MotionClip` bez změny opory nohou."""
        out = clip
        for cue in self.cues:
            hg = cue.resolved_hand_gesture()
            if hg is not None:
                dur = cue.duration_s if cue.duration_s > 0 else GESTURE_CATALOG[hg].default_duration_s
                out = apply_hand_gesture(
                    template, out, hg, side=cue.side, start_s=cue.t_s, duration_s=dur, weight=cue.weight
                )
        return out

    def execute(self, runtime: AvatarRuntime, fps: float = 30.0) -> list[RuntimeFrame]:
        """Provede celý scénář krok po kroku nad `AvatarRuntime` a vrátí seznam `RuntimeFrame`."""
        dt = 1.0 / max(fps, 1.0)
        n_frames = max(1, int(np.ceil(self.duration_s() * fps)))
        upper_idx = upper_body_dof_indices(runtime.t)
        hg_cues = [(c, c.resolved_hand_gesture()) for c in self.cues if c.resolved_hand_gesture() is not None]
        cue_idx = 0
        out: list[RuntimeFrame] = []
        for _ in range(n_frames):
            while cue_idx < len(self.cues) and self.cues[cue_idx].t_s <= runtime.t_s + 1e-6:
                runtime.apply_intent(self.cues[cue_idx].to_intent(turn_id=cue_idx + 1))
                cue_idx += 1
            frame = runtime.step(dt)
            if hg_cues:
                t_now = runtime.t_s
                q_mod = frame.pose.q.copy()
                active_hg: str | None = None
                for cue, hg in hg_cues:
                    dur = cue.duration_s if cue.duration_s > 0 else GESTURE_CATALOG[hg].default_duration_s
                    el = t_now - cue.t_s
                    if 0.0 < el < dur:
                        q_mod += eval_hand_gesture_delta(
                            runtime.t, hg, el, dur, side=cue.side, weight=cue.weight
                        )
                        if cue.kind == "hand_gesture":
                            active_hg = hg
                if upper_idx:
                    q_mod[upper_idx] = np.clip(q_mod[upper_idx], runtime.lo[upper_idx], runtime.hi[upper_idx])
                frame.pose = Pose(frame.pose.root_pos, frame.pose.root_rot, q_mod, frame.pose.height)
                if active_hg is not None:
                    frame.perception.active_action = f"hand_gesture:{active_hg}"
            out.append(frame)
        return out


# --------------------------------------------------------------------------- Extrakce a knihovna gest z MotionClip/1

@dataclass
class GestureEntry:
    """Jedno extrahované gesto z videa (`MotionClip/1`)."""

    id: str
    kind: str           # arm_gesture_l | arm_gesture_r | head_gesture | locomotion
    start_frame: int
    end_frame: int
    duration_s: float
    peak_speed_m_s: float
    dof_names: list[str]
    q_delta_mean: list[float]  # průměrná odchylka klíčových DOF od začátku gesta (rad)


def extract_gestures_from_clip(template: Template, clip: MotionClip, min_frames: int = 4) -> dict:
    """Automaticky detekuje a katalogizuje aktivní gesta (ruce, hlava, chůze) z `MotionClip/1`.

    Vrací JSON-serializovatelný slovník `ithaca-gesture-lib/1`.
    """
    T = clip.T
    if T < min_frames:
        return {"format": GESTURE_LIB_FORMAT, "gestures": []}

    K = np.stack([keypoint_positions(template, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))
                  for t in range(T)], axis=0)
    dt = 1.0 / max(clip.fps, 1.0)
    vel = np.linalg.norm(np.diff(K, axis=0), axis=2) / dt  # (T-1, n_kp)

    channels = [
        ("arm_gesture_l", template.keypoint_index("wrist_l"), 0.45,
         ["shoulder_flexion_l", "shoulder_abduction_l", "elbow_flexion_l"]),
        ("arm_gesture_r", template.keypoint_index("wrist_r"), 0.45,
         ["shoulder_flexion_r", "shoulder_abduction_r", "elbow_flexion_r"]),
        ("head_gesture", template.keypoint_index("head_top"), 0.18,
         ["cervical_flexion", "cervical_bend", "cervical_twist", "atlanto_nod"]),
    ]

    gestures: list[dict] = []
    for kind, ki, thr, dnames in channels:
        v = vel[:, ki]
        active = v > thr
        # Najít souvislé úseky aktivity
        i = 0
        seg_no = 0
        while i < len(active):
            if not active[i]:
                i += 1
                continue
            j = i
            while j < len(active) and active[j]:
                j += 1
            if j - i >= min_frames - 1:
                seg_no += 1
                didx = [template.dof_index(n) for n in dnames]
                q_seg = clip.q[i:j + 1, didx]
                q_delta = (q_seg - q_seg[0:1]).mean(axis=0)
                g = GestureEntry(
                    id=f"{kind}_{seg_no}",
                    kind=kind,
                    start_frame=int(clip.frames[i]),
                    end_frame=int(clip.frames[min(j, T - 1)]),
                    duration_s=round(float((j - i) * dt), 3),
                    peak_speed_m_s=round(float(v[i:j].max()), 3),
                    dof_names=dnames,
                    q_delta_mean=[round(float(x), 4) for x in q_delta],
                )
                gestures.append(g.__dict__)
            i = j + 1

    # Detekce lokomoce (posun kořene)
    root_disp = float(np.linalg.norm(clip.root_pos[-1, [0, 2]] - clip.root_pos[0, [0, 2]]))
    if root_disp > 0.35:
        gestures.append({
            "id": "locomotion_1", "kind": "locomotion",
            "start_frame": int(clip.frames[0]), "end_frame": int(clip.frames[-1]),
            "duration_s": round(float((T - 1) * dt), 3),
            "peak_speed_m_s": round(root_disp / max((T - 1) * dt, 1e-3), 3),
            "dof_names": ["hip_flexion_l", "hip_flexion_r", "knee_flexion_l", "knee_flexion_r"],
            "q_delta_mean": [0.0, 0.0, 0.0, 0.0],
        })

    return {"format": GESTURE_LIB_FORMAT, "clip_frames": int(T), "fps": float(clip.fps), "gestures": gestures}
