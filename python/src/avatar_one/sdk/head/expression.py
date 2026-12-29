"""Template-agnostic smooth C2 facial expression rig and canonical eye-center geometry over 3D head meshes.

@component avatar-one-sdk-head
@purpose   Apply smooth C2 Wendland facial deformations (jaw_open, smile, brow_raise, blink) and estimate 3D eye centers.
@depends   numpy, avatar_one.sdk.head.basis
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.head.basis import wendland_c2
from avatar_one.sdk.head.openxr_expr import (
    ARKIT_52_NAMES,
    FaceExpressionState,
    MAX_GAZE_PITCH_RAD,
    MAX_GAZE_YAW_RAD,
    OPENXR_FB_FACE2_NAMES,
    arkit52_to_face_state,
    face_state_to_arkit52,
    face_state_to_openxr68,
    openxr68_to_face_state,
)


@dataclass
class HeadExpressionParams:
    """Normalized facial expression & gaze parameters matching avatar-one-gui sliders."""

    jaw_open: float = 0.0        # [0, 1]
    smile: float = 0.0           # [0, 1]
    brow_raise: float = 0.0      # [-1, 1]
    blink: float = 0.0           # [0, 1]
    gaze_yaw_rad: float = 0.0    # [-0.6, 0.6]
    gaze_pitch_rad: float = 0.0  # [-0.4, 0.4]


def estimate_eye_centers(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Dynamically estimate left/right eyeball centers and radius from normalized head geometry."""
    p = positions
    rx = float(p[:, 0].max() - p[:, 0].min())
    ry = float(p[:, 1].max() - p[:, 1].min())
    nose_idx = int(np.argmax(p[:, 2] - 1.5 * np.abs(p[:, 0])))
    nose = p[nose_idx]
    eye_dx = 0.140 * rx
    eye_y = float(nose[1]) + 0.105 * ry
    r_eye = 0.056 * rx
    centers = []
    for sign in (1.0, -1.0):
        tx = sign * eye_dx
        d2 = (p[:, 0] - tx) ** 2 + (p[:, 1] - eye_y) ** 2
        near = p[d2 < (0.045 * rx) ** 2]
        socket_z = float(np.percentile(near[:, 2], 45)) if len(near) > 0 else float(nose[2]) - 0.12 * rx
        centers.append(np.array([tx, eye_y, socket_z - 0.84 * r_eye], dtype=np.float64))
    return centers[0], centers[1], r_eye


_estimate_eye_centers = estimate_eye_centers


def apply_head_expression(positions: np.ndarray, params: HeadExpressionParams) -> np.ndarray:
    """Deform a 3D head mesh smoothly (C2 Wendland weights) according to expression sliders."""
    pos = np.asarray(positions, dtype=np.float64)
    out = pos.copy()

    # Estimate canonical head frame & facial anchor regions dynamically from geometry
    p_min = pos.min(axis=0)
    p_max = pos.max(axis=0)
    span = np.maximum(p_max - p_min, 1e-4)
    rx, ry, rz = float(span[0]), float(span[1]), float(span[2])

    nose_idx = int(np.argmax(pos[:, 2] - 1.5 * np.abs(pos[:, 0])))
    nose = pos[nose_idx]
    mouth_y = float(nose[1]) - 0.145 * ry
    mouth_z = float(nose[2]) - 0.06 * rz
    eye_y = float(nose[1]) + 0.125 * ry
    eye_z = float(nose[2]) - 0.09 * rz
    eye_dx = 0.140 * rx

    jaw = float(np.clip(params.jaw_open, 0.0, 1.0))
    smile = float(np.clip(params.smile, 0.0, 1.0))
    brow = float(np.clip(params.brow_raise, -1.0, 1.0))
    blink = float(np.clip(params.blink, 0.0, 1.0))

    # 1) Jaw open: smooth rotational hinge around jaw joint (behind ears, slightly below mouth)
    if jaw > 1e-4:
        hinge = np.array([0.0, mouth_y + 0.04 * ry, mouth_z - 0.34 * rz], dtype=np.float64)
        # C2 weight concentrated on lower lip / chin / mandible (below mouth line, front of face)
        jaw_center = np.array([0.0, mouth_y - 0.14 * ry, mouth_z], dtype=np.float64)
        d_jaw = np.linalg.norm((pos - jaw_center[None, :]) / np.array([0.40 * rx, 0.34 * ry, 0.48 * rz]), axis=1)
        w_jaw = wendland_c2(d_jaw, 1.0)
        # Smoothly attenuate above upper lip so nose and upper lip remain stable
        above = np.clip((pos[:, 1] - (mouth_y - 0.005 * ry)) / (0.04 * ry), 0.0, 1.0)
        w_jaw = w_jaw * (1.0 - above * above * (3.0 - 2.0 * above))

        angle = jaw * np.radians(17.0)  # natural max speech/open angle
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        rel = out - hinge[None, :]
        # Rotate around +X (positive angle lowers front chin & shifts slightly back)
        new_y = rel[:, 1] * ca - rel[:, 2] * sa
        new_z = rel[:, 1] * sa + rel[:, 2] * ca
        rot_pos = hinge[None, :] + np.stack([rel[:, 0], new_y, new_z], axis=-1)
        out = out + w_jaw[:, None] * (rot_pos - out)

    # 2) Smile: symmetric C2 lift + lateral pull of mouth corners and subtle cheek raise
    if smile > 1e-4:
        for sign in (1.0, -1.0):
            corner = np.array([sign * 0.125 * rx, mouth_y, mouth_z - 0.03 * rz], dtype=np.float64)
            d_c = np.linalg.norm((pos - corner[None, :]) / np.array([0.14 * rx, 0.10 * ry, 0.18 * rz]), axis=1)
            w_c = wendland_c2(d_c, 1.0)
            delta = np.array([sign * 0.022 * rx, 0.026 * ry, -0.014 * rz], dtype=np.float64) * smile
            out = out + w_c[:, None] * delta[None, :]

            cheek = np.array([sign * 0.18 * rx, mouth_y + 0.11 * ry, mouth_z - 0.04 * rz], dtype=np.float64)
            d_ch = np.linalg.norm((pos - cheek[None, :]) / np.array([0.16 * rx, 0.11 * ry, 0.16 * rz]), axis=1)
            w_ch = wendland_c2(d_ch, 1.0)
            out = out + w_ch[:, None] * (np.array([0.0, 0.012 * ry, 0.010 * rz]) * smile)[None, :]

    # 3) Brow raise / furrow: symmetric C2 displacement above both eyes
    if abs(brow) > 1e-4:
        for sign in (1.0, -1.0):
            bc = np.array([sign * eye_dx, eye_y + 0.085 * ry, eye_z + 0.02 * rz], dtype=np.float64)
            d_b = np.linalg.norm((pos - bc[None, :]) / np.array([0.15 * rx, 0.075 * ry, 0.16 * rz]), axis=1)
            w_b = wendland_c2(d_b, 1.0)
            # Positive raises brow, negative furrows slightly inward and down
            dx_in = (-sign * 0.012 * rx * (-brow)) if brow < 0.0 else 0.0
            dy_b = 0.024 * ry * brow
            out = out + w_b[:, None] * np.array([dx_in, dy_b, 0.0])[None, :]

    # 4) Blink: lower upper eyelid smoothly over eye socket
    if blink > 1e-4:
        for sign in (1.0, -1.0):
            ul = np.array([sign * eye_dx, eye_y + 0.024 * ry, eye_z + 0.02 * rz], dtype=np.float64)
            d_u = np.linalg.norm((pos - ul[None, :]) / np.array([0.10 * rx, 0.038 * ry, 0.12 * rz]), axis=1)
            w_u = wendland_c2(d_u, 1.0)
            out = out + w_u[:, None] * (np.array([0.0, -0.026 * ry, 0.008 * rz]) * blink)[None, :]

    return out


__all__ = [
    "ARKIT_52_NAMES",
    "FaceExpressionState",
    "HeadExpressionParams",
    "MAX_GAZE_PITCH_RAD",
    "MAX_GAZE_YAW_RAD",
    "OPENXR_FB_FACE2_NAMES",
    "_estimate_eye_centers",
    "apply_head_expression",
    "arkit52_to_face_state",
    "estimate_eye_centers",
    "face_state_to_arkit52",
    "face_state_to_openxr68",
    "openxr68_to_face_state",
]
