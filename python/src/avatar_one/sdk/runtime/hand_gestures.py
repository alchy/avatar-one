"""Contact-anticipation and expressive upper-body/wrist gesture layering (L4 `sdk/runtime`).

Inspired by `kevintngo/handcraft` (MIT) multi-phase micro-choreography (anticipation, load yield,
distal settle, and breathing presence) adapted to the canonical 19-segment 40-DOF `human-rig.json`
skeleton. Blends with C2 quintic envelopes strictly onto upper-body DOFs, clamps to template ROM,
and preserves `root_pos`, `contact_feet`, lower-limb stance DOFs, and `clip.height`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template

UPPER_BODY_SEGMENTS: frozenset[str] = frozenset({
    "spine_lower", "abdomen", "spine_upper", "thorax", "neck", "head",
    "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r",
    "forearm_l", "forearm_r", "hand_l", "hand_r",
})

_ARM_DOF_KEYS: dict[str, str] = {
    "sc_el": "sternoclavicular_elevation", "sc_pr": "sternoclavicular_protraction",
    "sh_fl": "shoulder_flexion", "sh_ab": "shoulder_abduction", "sh_ir": "shoulder_int_rotation",
    "el_fl": "elbow_flexion", "el_pr": "elbow_pronation",
    "wr_fl": "wrist_flexion", "wr_rd": "wrist_radial_dev",
}


@dataclass(frozen=True)
class GestureSpec:
    """Descriptor for an expressive upper-body & wrist-anticipation gesture track."""

    name: str
    description: str
    default_duration_s: float
    bilateral: bool
    phases: tuple[str, ...]
    fade_in: float
    fade_out: float
    evaluator: Callable[[np.ndarray, str], dict[str, np.ndarray]]


def _smootherstep(u: np.ndarray) -> np.ndarray:
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def _c2_envelope(u: np.ndarray, fade_in: float = 0.20, fade_out: float = 0.22) -> np.ndarray:
    """C2-continuous quintic fade-in / hold / fade-out envelope on normalized phase u in [0, 1]."""
    rise = _smootherstep(u / max(float(fade_in), 1e-4))
    fall = _smootherstep((1.0 - u) / max(float(fade_out), 1e-4))
    return np.where((u > 0.0) & (u < 1.0), np.minimum(rise, fall), 0.0)


def _bell(u: np.ndarray, center: float, width: float) -> np.ndarray:
    """C2-smooth raised-cosine-squared bell centered at `center` with half-width `width`."""
    c = 0.5 * (1.0 + np.cos(np.pi * np.clip((u - center) / max(width, 1e-4), -1.0, 1.0)))
    return c * c


def _plateau(u: np.ndarray, t0: float, t1: float, ramp: float = 0.14) -> np.ndarray:
    """C2-smooth plateau rising on [t0, t0+ramp] and falling on [t1-ramp, t1]."""
    r = max(min(ramp, 0.45 * max(t1 - t0, 1e-4)), 1e-4)
    return _smootherstep((u - t0) / r) * _smootherstep((t1 - u) / r)


def _normalize_side(side: str) -> str:
    s = str(side).lower().strip()
    if s in ("l", "left"):
        return "l"
    if s in ("r", "right"):
        return "r"
    if s in ("both", "bilateral"):
        return "both"
    raise ValueError(f"Unsupported side {side!r}; expected 'l', 'r', or 'both'.")


def _add_deg(out: dict[str, np.ndarray], items: dict[str, np.ndarray]) -> None:
    for name, deg_val in items.items():
        rad = np.deg2rad(deg_val)
        out[name] = out[name] + rad if name in out else rad


def _add_arm(out: dict[str, np.ndarray], sd: str, **deg_curves: np.ndarray) -> None:
    _add_deg(out, {f"{_ARM_DOF_KEYS[k]}_{sd}": v for k, v in deg_curves.items()})


def _eval_idle_breathing(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Subtle thoracic/clavicle respiration + phase-delayed distal micro-wrist sway."""
    breath = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
    lag = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(u - 0.10, 0.0, 1.0)))
    sway = np.sin(2.0 * np.pi * u)
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {"lumbar_flexion": -1.2 * breath, "thoracic_flexion": -3.6 * breath, "cervical_flexion": 1.4 * breath})
    for sd in (("l", "r") if side == "both" else (side,)):
        sgn = 1.0 if sd == "l" else -1.0
        _add_arm(out, sd, sc_el=3.2 * breath, sh_ab=2.8 * breath, sh_fl=2.0 * lag,
                 el_fl=4.0 * lag, wr_fl=4.5 * sway, wr_rd=3.0 * sgn * np.sin(2.0 * np.pi * (u + 0.15)))
    if side != "both":
        _add_arm(out, "r" if side == "l" else "l", sh_ab=2.0 * breath)
    return out


def _eval_conversational_open(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Asymmetric open-hand explanation with wrist supination and thoracic turn."""
    primary, other = ("l", "r") if side == "l" else ("r", "l")
    sgn = 1.0 if primary == "l" else -1.0
    main = _plateau(u, 0.06, 0.94, ramp=0.22)
    accent = _bell(u, 0.52, 0.24)
    support = _plateau(np.clip(u - 0.06, 0.0, 1.0), 0.06, 0.90, ramp=0.22)
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {
        "lumbar_twist": 3.5 * sgn * main, "thoracic_twist": 11.0 * sgn * main,
        "thoracic_flexion": -3.5 * main, "cervical_twist": -9.0 * sgn * main, "cervical_bend": 4.0 * sgn * accent,
    })
    _add_arm(out, primary, sc_el=5.5 * main + 2.0 * accent, sh_fl=34.0 * main + 7.0 * accent,
             sh_ab=24.0 * main + 5.0 * accent, sh_ir=-24.0 * main - 4.0 * accent,
             el_fl=76.0 * main - 8.0 * accent, el_pr=18.0 * main,
             wr_fl=-18.0 * main - 5.0 * accent, wr_rd=-9.0 * main - 3.0 * accent)
    if side == "both":
        _add_arm(out, other, sc_el=3.0 * support, sh_fl=20.0 * support, sh_ab=14.0 * support,
                 sh_ir=-12.0 * support, el_fl=54.0 * support, el_pr=34.0 * support,
                 wr_fl=-11.0 * support, wr_rd=-5.0 * support)
    else:
        _add_arm(out, other, sh_ab=8.0 * main, el_fl=10.0 * main)
    return out


def _eval_point_emphasis(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Sided reach with pre-extension anticipation gather and crisp wrist aim settle."""
    primary, other = ("l", "r") if side == "l" else ("r", "l")
    sgn = 1.0 if primary == "l" else -1.0
    antic = _bell(u, 0.17, 0.15)
    extend = _plateau(u, 0.20, 0.88, ramp=0.16)
    settle = _bell(u, 0.44, 0.14) - 0.35 * _bell(u, 0.60, 0.12)
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {
        "thoracic_twist": 9.0 * sgn * extend - 3.0 * sgn * antic,
        "cervical_twist": -7.5 * sgn * extend, "atlanto_nod": 3.5 * settle,
    })
    _add_arm(out, primary, sc_pr=-4.5 * antic + 10.0 * extend, sc_el=5.5 * extend + 2.0 * antic,
             sh_fl=16.0 * antic + 78.0 * extend, sh_ab=12.0 * antic + 16.0 * extend,
             sh_ir=8.0 * antic - 6.0 * extend, el_fl=58.0 * antic + 16.0 * extend,
             el_pr=72.0 * antic + 94.0 * extend, wr_fl=16.0 * antic - 7.0 * extend - 5.0 * settle,
             wr_rd=-6.0 * antic + 8.5 * extend + 3.0 * settle)
    poise = _plateau(u, 0.14, 0.86, ramp=0.20)
    if side == "both":
        _add_arm(out, other, sh_fl=12.0 * poise, sh_ab=10.0 * poise, el_fl=28.0 * poise, el_pr=68.0 * poise)
    else:
        _add_arm(out, other, sh_ab=6.0 * poise)
    return out


def _eval_carry_load_yield(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Handcraft-inspired pre-lift grip tightening + wrist ulnar/extension yield + shoulder brace."""
    prep, load, yield_dip = _bell(u, 0.18, 0.16), _plateau(u, 0.22, 0.84, ramp=0.16), _bell(u, 0.36, 0.16)
    active = prep + load - prep * load
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {"lumbar_flexion": 3.0 * prep - 4.0 * load, "thoracic_flexion": 2.5 * prep + 3.5 * load,
                   "cervical_flexion": 5.0 * prep - 2.0 * load})
    for sd in (("l", "r") if side == "both" else (side,)):
        _add_arm(out, sd, sc_el=3.5 * prep - 6.5 * load - 2.0 * yield_dip, sc_pr=8.0 * prep + 5.5 * load,
                 sh_fl=30.0 * prep + 24.0 * load - 3.5 * yield_dip, sh_ab=18.0 * prep + 18.0 * load + 2.5 * yield_dip,
                 sh_ir=6.0 * load, el_fl=48.0 * prep + 72.0 * load - 6.0 * yield_dip, el_pr=86.0 * active,
                 wr_fl=14.0 * prep - 20.0 * load - 8.0 * yield_dip, wr_rd=6.0 * prep - 18.0 * load - 6.0 * yield_dip)
    if side != "both":
        _add_arm(out, "r" if side == "l" else "l", sh_ab=6.0 * active)
    return out


def _eval_two_hand_present(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Bilateral symmetric open-palm presentation gesture."""
    gather, present = _bell(u, 0.16, 0.14), _plateau(u, 0.14, 0.90, ramp=0.22)
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {"thoracic_flexion": -5.5 * present, "atlanto_nod": 5.0 * _bell(u, 0.45, 0.25)})
    for sd in (("l", "r") if side == "both" else (side,)):
        _add_arm(out, sd, sc_el=4.5 * present, sc_pr=5.0 * present,
                 sh_fl=18.0 * gather + 42.0 * present, sh_ab=14.0 * gather + 24.0 * present,
                 sh_ir=-22.0 * present, el_fl=76.0 * gather + 66.0 * present,
                 el_pr=20.0 * present, wr_fl=-18.0 * present, wr_rd=-8.0 * present)
    if side != "both":
        _add_arm(out, "r" if side == "l" else "l", sh_ab=7.0 * present, el_fl=8.0 * present)
    return out


def _eval_thoughtful_chin(u: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Smooth unilateral hand-to-chin contemplation pose without head/chest capsule collision."""
    primary, other = ("l", "r") if side == "l" else ("r", "l")
    sgn = 1.0 if primary == "l" else -1.0
    hold = _plateau(u, 0.08, 0.92, ramp=0.24)
    clear_arc = _bell(u, 0.20, 0.16) + _bell(u, 0.80, 0.16)
    out: dict[str, np.ndarray] = {}
    _add_deg(out, {
        "thoracic_flexion": 2.5 * hold, "cervical_flexion": 9.0 * hold,
        "cervical_bend": 7.0 * sgn * hold, "cervical_twist": 5.0 * sgn * hold, "atlanto_nod": 6.0 * hold,
    })
    _add_arm(out, primary, sc_el=7.0 * hold, sc_pr=9.0 * hold, sh_fl=50.0 * hold,
             sh_ab=23.0 * hold + 7.0 * clear_arc, sh_ir=30.0 * hold,
             el_fl=122.0 * hold, el_pr=44.0 * hold, wr_fl=-10.0 * hold, wr_rd=7.0 * hold)
    if side == "both":
        _add_arm(out, other, sh_fl=12.0 * hold, sh_ab=11.0 * hold, el_fl=26.0 * hold, el_pr=62.0 * hold, wr_fl=-5.0 * hold)
    else:
        _add_arm(out, other, sh_ab=4.0 * hold)
    return out


GESTURE_CATALOG: dict[str, GestureSpec] = {
    "idle_breathing": GestureSpec(
        "idle_breathing", "Subtle thoracic/clavicle respiration with natural phase-delayed micro-wrist sway.",
        3.6, True, ("inhale", "peak", "exhale", "settle"), 0.22, 0.22, _eval_idle_breathing,
    ),
    "conversational_open": GestureSpec(
        "conversational_open", "Asymmetric open-hand explanation with wrist supination and thoracic turn.",
        2.4, True, ("lift", "open_supinate", "accent", "settle"), 0.20, 0.24, _eval_conversational_open,
    ),
    "point_emphasis": GestureSpec(
        "point_emphasis", "Sided reach with pre-extension anticipation and crisp wrist settle.",
        2.2, False, ("anticipation_gather", "extend", "wrist_settle", "relax"), 0.16, 0.22, _eval_point_emphasis,
    ),
    "carry_load_yield": GestureSpec(
        "carry_load_yield", "Pre-lift grip tightening with wrist ulnar/extension yield under load and shoulder brace.",
        3.2, True, ("pre_lift_grip", "load_yield", "steady_carry", "release"), 0.16, 0.20, _eval_carry_load_yield,
    ),
    "two_hand_present": GestureSpec(
        "two_hand_present", "Bilateral symmetric open-palm presentation gesture.",
        2.5, True, ("gather", "present_open", "hold", "relax"), 0.20, 0.24, _eval_two_hand_present,
    ),
    "thoughtful_chin": GestureSpec(
        "thoughtful_chin", "Smooth unilateral hand-to-chin contemplation pose without head/chest capsule collision.",
        2.8, False, ("clear_raise", "chin_hold", "clear_lower"), 0.20, 0.22, _eval_thoughtful_chin,
    ),
}


def upper_body_dof_indices(template: Template) -> list[int]:
    """Return DOF indices belonging strictly to canonical upper-body segments."""
    return [di for seg in template.segments if seg.name in UPPER_BODY_SEGMENTS for di in seg.dofs]


def eval_hand_gesture_delta(
    template: Template, gesture: str, elapsed_s: float, duration_s: float, *, side: str = "both", weight: float = 1.0
) -> np.ndarray:
    """Evaluate a single-frame upper-body DOF delta vector (rad) for real-time runtime layering."""
    if gesture not in GESTURE_CATALOG:
        raise ValueError(f"Unknown hand gesture {gesture!r}; expected one of {sorted(GESTURE_CATALOG)}")
    sd = _normalize_side(side)
    delta = np.zeros(len(template.dofs), dtype=np.float64)
    w = float(weight)
    if duration_s <= 1e-6 or elapsed_s <= 0.0 or elapsed_s >= duration_s or abs(w) <= 1e-9:
        return delta
    spec = GESTURE_CATALOG[gesture]
    u = np.array([elapsed_s / duration_s], dtype=np.float64)
    env = float(_c2_envelope(u, spec.fade_in, spec.fade_out)[0]) * w
    if abs(env) <= 1e-12:
        return delta
    allowed = set(upper_body_dof_indices(template))
    dix = {d.name: i for i, d in enumerate(template.dofs)}
    for dname, val in spec.evaluator(u, sd).items():
        idx = dix.get(dname)
        if idx is not None and idx in allowed:
            delta[idx] += env * float(val[0])
    return delta


def apply_hand_gesture(
    template: Template, clip: MotionClip, gesture: str, *,
    side: str = "both", start_s: float = 0.0, duration_s: float | None = None, weight: float = 1.0,
) -> MotionClip:
    """Blend an expressive upper-body/wrist gesture smoothly onto `clip` with strict stance preservation."""
    if gesture not in GESTURE_CATALOG:
        raise ValueError(f"Unknown hand gesture {gesture!r}; expected one of {sorted(GESTURE_CATALOG)}")
    sd, spec, T = _normalize_side(side), GESTURE_CATALOG[gesture], clip.T
    q_out = np.asarray(clip.q, dtype=np.float64).copy()
    meta_out = dict(clip.meta)

    if T > 0 and abs(float(weight)) > 1e-9:
        fps = max(float(clip.fps), 1.0)
        if T > 1 and np.all(np.diff(clip.frames) > 0):
            t_s = (np.asarray(clip.frames, dtype=np.float64) - float(clip.frames[0])) / fps
        else:
            t_s = np.arange(T, dtype=np.float64) / fps
        dur = max((float(t_s[-1]) if T > 1 else 1.0 / fps) - float(start_s), 1.0 / fps) if duration_s is None else float(duration_s)
        if dur > 1e-6:
            u = (t_s - float(start_s)) / dur
            env = _c2_envelope(u, spec.fade_in, spec.fade_out) * float(weight)
            if np.any(np.abs(env) > 1e-12):
                allowed = set(upper_body_dof_indices(template))
                dix = {d.name: i for i, d in enumerate(template.dofs)}
                lo, hi = template.rom
                touched: set[int] = set()
                for dname, curve in spec.evaluator(np.clip(u, 0.0, 1.0), sd).items():
                    idx = dix.get(dname)
                    if idx is not None and idx in allowed:
                        q_out[:, idx] += env * curve
                        touched.add(idx)
                for idx in touched:
                    q_out[:, idx] = np.clip(q_out[:, idx], lo[idx], hi[idx])
        hist = list(meta_out.get("hand_gestures", []))
        hist.append({"gesture": gesture, "side": sd, "start_s": float(start_s), "duration_s": float(dur), "weight": float(weight)})
        meta_out["hand_gestures"] = hist

    return replace(
        clip,
        frames=clip.frames.copy(), q=q_out, root_pos=clip.root_pos.copy(), root_rot=clip.root_rot.copy(),
        ground_R=clip.ground_R.copy(), ground_shift=clip.ground_shift.copy(),
        contact_pts=None if clip.contact_pts is None else clip.contact_pts.copy(),
        contact_feet=None if clip.contact_feet is None else clip.contact_feet.copy(),
        meta=meta_out,
    )


__all__ = [
    "GESTURE_CATALOG", "UPPER_BODY_SEGMENTS", "GestureSpec",
    "apply_hand_gesture", "eval_hand_gesture_delta", "upper_body_dof_indices",
]
