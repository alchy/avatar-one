"""Standard OpenXR 68 (`FB_face_tracking2` / `XR_ANDROID_face_tracking`) & ARKit 52 facial expression mappers.

Converts bidirectionally between `avatar-one`'s `FaceExpressionState` / `HeadExpressionParams` / `dict`
and canonical OpenXR 68 (63 facial + 5 tongue, Google GNM v4.0 OpenXR schema) and Apple ARKit 52 weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_GAZE_YAW_RAD: float = 0.6
MAX_GAZE_PITCH_RAD: float = 0.4

# Canonical 68 OpenXR blendshape names (0..62 facial, 63..67 tongue).
OPENXR_FB_FACE2_NAMES: tuple[str, ...] = (
    "brow_lowerer_l", "brow_lowerer_r", "cheek_puff_l", "cheek_puff_r",
    "cheek_raiser_l", "cheek_raiser_r", "cheek_suck_l", "cheek_suck_r",
    "chin_raiser_b", "chin_raiser_t", "dimpler_l", "dimpler_r",
    "eyes_closed_l", "eyes_closed_r", "eyes_look_down_l", "eyes_look_down_r",
    "eyes_look_left_l", "eyes_look_left_r", "eyes_look_right_l", "eyes_look_right_r",
    "eyes_look_up_l", "eyes_look_up_r", "inner_brow_raiser_l", "inner_brow_raiser_r",
    "jaw_drop", "jaw_sideways_left", "jaw_sideways_right", "jaw_thrust",
    "lid_tightener_l", "lid_tightener_r", "lip_corner_depressor_l", "lip_corner_depressor_r",
    "lip_corner_puller_l", "lip_corner_puller_r", "lip_funneler_lb", "lip_funneler_lt",
    "lip_funneler_rb", "lip_funneler_rt", "lip_pressor_l", "lip_pressor_r",
    "lip_pucker_l", "lip_pucker_r", "lip_stretcher_l", "lip_stretcher_r",
    "lip_suck_lb", "lip_suck_lt", "lip_suck_rb", "lip_suck_rt",
    "lip_tightener_l", "lip_tightener_r", "lips_toward", "lower_lip_depressor_l",
    "lower_lip_depressor_r", "mouth_left", "mouth_right", "nose_wrinkler_l",
    "nose_wrinkler_r", "outer_brow_raiser_l", "outer_brow_raiser_r", "upper_lid_raiser_l",
    "upper_lid_raiser_r", "upper_lip_raiser_l", "upper_lip_raiser_r",
    "tongue_out", "tongue_left", "tongue_right", "tongue_up", "tongue_down",
)

# Canonical 52 Apple ARKit `ARFaceAnchor.BlendShapeLocation` names.
ARKIT_52_NAMES: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
)

_OXR_IDX: dict[str, int] = {name: i for i, name in enumerate(OPENXR_FB_FACE2_NAMES)}
_ARK_IDX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_52_NAMES)}


@dataclass
class FaceExpressionState:
    """Normalized facial expression & gaze state (`+yaw` left/+X, `+pitch` up/+Y)."""

    jaw_open: float = 0.0
    smile: float = 0.0
    brow_raise: float = 0.0
    blink: float = 0.0
    gaze_yaw: float = 0.0
    gaze_pitch: float = 0.0
    blink_l: float | None = None
    blink_r: float | None = None
    smile_l: float | None = None
    smile_r: float | None = None
    pucker: float = 0.0
    cheek_puff: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Serialize to a flat float dictionary with resolved L/R split keys."""
        bl = self.blink if self.blink_l is None else self.blink_l
        br = self.blink if self.blink_r is None else self.blink_r
        sl = self.smile if self.smile_l is None else self.smile_l
        sr = self.smile if self.smile_r is None else self.smile_r
        return {
            "jaw_open": float(self.jaw_open), "smile": float(self.smile),
            "brow_raise": float(self.brow_raise), "blink": float(self.blink),
            "gaze_yaw": float(self.gaze_yaw), "gaze_pitch": float(self.gaze_pitch),
            "blink_l": float(bl), "blink_r": float(br), "smile_l": float(sl), "smile_r": float(sr),
            "pucker": float(self.pucker), "cheek_puff": float(self.cheek_puff),
        }


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, float(x))))


def _get(state: Any, *names: str, default: float | None = 0.0) -> float | None:
    is_map = isinstance(state, Mapping)
    for nm in names:
        val = state.get(nm) if is_map else getattr(state, nm, None)
        if val is not None:
            return float(val)
    return default


def _unpack_face_state(state: FaceExpressionState | Mapping[str, float] | Any) -> dict[str, float]:
    """Normalize `FaceExpressionState`, `HeadExpressionParams`, `FaceState`, or dict into canonical scalars."""
    sl_r, sr_r = _get(state, "smile_l", default=None), _get(state, "smile_r", default=None)
    s_base = _get(state, "smile", default=None)
    if s_base is None:
        s_base = 0.5 * ((sl_r or 0.0) + (sr_r or 0.0)) if (sl_r is not None or sr_r is not None) else 0.0
    bl_base = _get(state, "blink") or 0.0
    bl_r, br_r = _get(state, "blink_l", default=None), _get(state, "blink_r", default=None)

    brow_raw = _get(state, "brow_raise", default=None)
    brow_l_r, brow_r_r = _get(state, "brow_raise_l", default=None), _get(state, "brow_raise_r", default=None)
    furrow_raw = _get(state, "brow_furrow") or 0.0
    if brow_raw is not None:
        bv = _clip(brow_raw, -1.0, 1.0)
        b_ul = _clip(max(0.0, bv) if brow_l_r is None else brow_l_r)
        b_ur = _clip(max(0.0, bv) if brow_r_r is None else brow_r_r)
        b_dn = _clip(max(0.0, -bv, furrow_raw))
    else:
        b_ul, b_ur, b_dn = _clip(brow_l_r or 0.0), _clip(brow_r_r or 0.0), _clip(furrow_raw)

    return {
        "jaw_open": _clip(_get(state, "jaw_open") or 0.0),
        "smile_l": _clip(s_base if sl_r is None else sl_r),
        "smile_r": _clip(s_base if sr_r is None else sr_r),
        "blink_l": _clip(bl_base if bl_r is None else bl_r),
        "blink_r": _clip(bl_base if br_r is None else br_r),
        "brow_up_l": b_ul, "brow_up_r": b_ur, "brow_down": b_dn,
        "gaze_yaw": _clip(_get(state, "gaze_yaw", "gaze_yaw_rad") or 0.0, -MAX_GAZE_YAW_RAD, MAX_GAZE_YAW_RAD),
        "gaze_pitch": _clip(_get(state, "gaze_pitch", "gaze_pitch_rad") or 0.0, -MAX_GAZE_PITCH_RAD, MAX_GAZE_PITCH_RAD),
        "pucker": _clip(_get(state, "pucker", "lip_pucker") or 0.0),
        "cheek_puff": _clip(_get(state, "cheek_puff") or 0.0),
    }


def _weights_to_array(
    weights: np.ndarray | Sequence[float] | Mapping[str, float],
    names: tuple[str, ...],
    index_map: dict[str, int],
    label: str,
) -> np.ndarray:
    if isinstance(weights, Mapping):
        arr = np.zeros(len(names), dtype=np.float32)
        for k, v in weights.items():
            if k in index_map:
                arr[index_map[k]] = float(v)
        return np.clip(arr, 0.0, 1.0)
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    if arr.shape != (len(names),):
        raise ValueError(f"{label} weights must have length {len(names)}, got shape {np.shape(weights)}")
    return np.clip(arr, 0.0, 1.0)


def _build_state(
    jaw: float, sl: float, sr: float, b_up: float, b_dn: float, bl: float, br: float,
    yaw_n: float, pitch_n: float, pucker: float, puff: float,
) -> FaceExpressionState:
    return FaceExpressionState(
        jaw_open=jaw, smile=0.5 * (sl + sr), brow_raise=_clip(b_up - b_dn, -1.0, 1.0),
        blink=0.5 * (bl + br), gaze_yaw=_clip(yaw_n, -1.0, 1.0) * MAX_GAZE_YAW_RAD,
        gaze_pitch=_clip(pitch_n, -1.0, 1.0) * MAX_GAZE_PITCH_RAD,
        blink_l=bl, blink_r=br, smile_l=sl, smile_r=sr, pucker=pucker, cheek_puff=puff,
    )


def face_state_to_openxr68(
    state: FaceExpressionState | Mapping[str, float] | Any,
    *,
    as_dict: bool = False,
) -> np.ndarray | dict[str, float]:
    """Map `FaceExpressionState` / `HeadExpressionParams` / dict to 68 OpenXR blendshape weights in `[0, 1]`."""
    s, ix = _unpack_face_state(state), _OXR_IDX
    w = np.zeros(len(OPENXR_FB_FACE2_NAMES), dtype=np.float32)
    w[ix["jaw_drop"]] = s["jaw_open"]
    w[ix["lip_corner_puller_l"]], w[ix["lip_corner_puller_r"]] = s["smile_l"], s["smile_r"]
    w[ix["cheek_raiser_l"]], w[ix["cheek_raiser_r"]] = 0.35 * s["smile_l"], 0.35 * s["smile_r"]
    w[ix["inner_brow_raiser_l"]], w[ix["inner_brow_raiser_r"]] = s["brow_up_l"], s["brow_up_r"]
    w[ix["outer_brow_raiser_l"]], w[ix["outer_brow_raiser_r"]] = s["brow_up_l"], s["brow_up_r"]
    w[ix["brow_lowerer_l"]] = w[ix["brow_lowerer_r"]] = s["brow_down"]
    w[ix["eyes_closed_l"]], w[ix["eyes_closed_r"]] = s["blink_l"], s["blink_r"]
    yn, pn = s["gaze_yaw"] / MAX_GAZE_YAW_RAD, s["gaze_pitch"] / MAX_GAZE_PITCH_RAD
    w[ix["eyes_look_left_l"]] = w[ix["eyes_look_left_r"]] = max(0.0, yn)
    w[ix["eyes_look_right_l"]] = w[ix["eyes_look_right_r"]] = max(0.0, -yn)
    w[ix["eyes_look_up_l"]] = w[ix["eyes_look_up_r"]] = max(0.0, pn)
    w[ix["eyes_look_down_l"]] = w[ix["eyes_look_down_r"]] = max(0.0, -pn)
    w[ix["lip_pucker_l"]] = w[ix["lip_pucker_r"]] = s["pucker"]
    w[ix["cheek_puff_l"]] = w[ix["cheek_puff_r"]] = s["cheek_puff"]
    w = np.clip(w, 0.0, 1.0)
    return {nm: float(w[i]) for i, nm in enumerate(OPENXR_FB_FACE2_NAMES)} if as_dict else w


def openxr68_to_face_state(weights: np.ndarray | Sequence[float] | Mapping[str, float]) -> FaceExpressionState:
    """Invert 68 OpenXR blendshape weights (array or named dict) into `FaceExpressionState`."""
    w, ix = _weights_to_array(weights, OPENXR_FB_FACE2_NAMES, _OXR_IDX, "OpenXR 68"), _OXR_IDX
    b_up = 0.25 * float(w[ix["inner_brow_raiser_l"]] + w[ix["inner_brow_raiser_r"]] + w[ix["outer_brow_raiser_l"]] + w[ix["outer_brow_raiser_r"]])
    b_dn = 0.5 * float(w[ix["brow_lowerer_l"]] + w[ix["brow_lowerer_r"]])
    yaw = 0.5 * float(w[ix["eyes_look_left_l"]] + w[ix["eyes_look_left_r"]] - w[ix["eyes_look_right_l"]] - w[ix["eyes_look_right_r"]])
    pitch = 0.5 * float(w[ix["eyes_look_up_l"]] + w[ix["eyes_look_up_r"]] - w[ix["eyes_look_down_l"]] - w[ix["eyes_look_down_r"]])
    return _build_state(
        float(w[ix["jaw_drop"]]), float(w[ix["lip_corner_puller_l"]]), float(w[ix["lip_corner_puller_r"]]),
        b_up, b_dn, float(w[ix["eyes_closed_l"]]), float(w[ix["eyes_closed_r"]]), yaw, pitch,
        0.5 * float(w[ix["lip_pucker_l"]] + w[ix["lip_pucker_r"]]),
        0.5 * float(w[ix["cheek_puff_l"]] + w[ix["cheek_puff_r"]]),
    )


def face_state_to_arkit52(
    state: FaceExpressionState | Mapping[str, float] | Any,
    *,
    as_dict: bool = False,
) -> np.ndarray | dict[str, float]:
    """Map `FaceExpressionState` / `HeadExpressionParams` / dict to 52 ARKit blendshape weights in `[0, 1]`."""
    s, ix = _unpack_face_state(state), _ARK_IDX
    w = np.zeros(len(ARKIT_52_NAMES), dtype=np.float32)
    w[ix["jawOpen"]] = s["jaw_open"]
    w[ix["mouthSmileLeft"]], w[ix["mouthSmileRight"]] = s["smile_l"], s["smile_r"]
    w[ix["cheekSquintLeft"]], w[ix["cheekSquintRight"]] = 0.35 * s["smile_l"], 0.35 * s["smile_r"]
    w[ix["browInnerUp"]] = 0.5 * (s["brow_up_l"] + s["brow_up_r"])
    w[ix["browOuterUpLeft"]], w[ix["browOuterUpRight"]] = s["brow_up_l"], s["brow_up_r"]
    w[ix["browDownLeft"]] = w[ix["browDownRight"]] = s["brow_down"]
    w[ix["eyeBlinkLeft"]], w[ix["eyeBlinkRight"]] = s["blink_l"], s["blink_r"]
    yn, pn = s["gaze_yaw"] / MAX_GAZE_YAW_RAD, s["gaze_pitch"] / MAX_GAZE_PITCH_RAD
    w[ix["eyeLookOutLeft"]] = w[ix["eyeLookInRight"]] = max(0.0, yn)
    w[ix["eyeLookInLeft"]] = w[ix["eyeLookOutRight"]] = max(0.0, -yn)
    w[ix["eyeLookUpLeft"]] = w[ix["eyeLookUpRight"]] = max(0.0, pn)
    w[ix["eyeLookDownLeft"]] = w[ix["eyeLookDownRight"]] = max(0.0, -pn)
    w[ix["mouthPucker"]], w[ix["cheekPuff"]] = s["pucker"], s["cheek_puff"]
    w = np.clip(w, 0.0, 1.0)
    return {nm: float(w[i]) for i, nm in enumerate(ARKIT_52_NAMES)} if as_dict else w


def arkit52_to_face_state(weights: np.ndarray | Sequence[float] | Mapping[str, float]) -> FaceExpressionState:
    """Invert 52 ARKit blendshape weights (array or named dict) into `FaceExpressionState`."""
    w, ix = _weights_to_array(weights, ARKIT_52_NAMES, _ARK_IDX, "ARKit 52"), _ARK_IDX
    b_up = 0.5 * float(w[ix["browInnerUp"]]) + 0.25 * float(w[ix["browOuterUpLeft"]] + w[ix["browOuterUpRight"]])
    b_dn = 0.5 * float(w[ix["browDownLeft"]] + w[ix["browDownRight"]])
    yaw = 0.5 * float(w[ix["eyeLookOutLeft"]] + w[ix["eyeLookInRight"]] - w[ix["eyeLookInLeft"]] - w[ix["eyeLookOutRight"]])
    pitch = 0.5 * float(w[ix["eyeLookUpLeft"]] + w[ix["eyeLookUpRight"]] - w[ix["eyeLookDownLeft"]] - w[ix["eyeLookDownRight"]])
    return _build_state(
        float(w[ix["jawOpen"]]), float(w[ix["mouthSmileLeft"]]), float(w[ix["mouthSmileRight"]]),
        b_up, b_dn, float(w[ix["eyeBlinkLeft"]]), float(w[ix["eyeBlinkRight"]]), yaw, pitch,
        float(w[ix["mouthPucker"]]), float(w[ix["cheekPuff"]]),
    )


__all__ = [
    "ARKIT_52_NAMES", "FaceExpressionState", "MAX_GAZE_PITCH_RAD", "MAX_GAZE_YAW_RAD",
    "OPENXR_FB_FACE2_NAMES", "arkit52_to_face_state", "face_state_to_arkit52",
    "face_state_to_openxr68", "openxr68_to_face_state",
]
