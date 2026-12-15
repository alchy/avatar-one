"""Rotace: osa-úhel, rotační vektor, matice. Jen numpy, vektorizovaně."""

from __future__ import annotations

import numpy as np


def axis_angle(axis, angle) -> np.ndarray:
    """Matice 3×3 rotace o `angle` (rad) kolem jednotkové `axis` (Rodriguesův vzorec).

    Pole: axis (…,3), angle (…) → (…,3,3).
    """
    a = np.asarray(axis, dtype=float)
    t = np.asarray(angle, dtype=float)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    c, s = np.cos(t), np.sin(t)
    C = 1.0 - c
    R = np.empty(np.broadcast(x, t).shape + (3, 3))
    R[..., 0, 0] = c + x * x * C
    R[..., 0, 1] = x * y * C - z * s
    R[..., 0, 2] = x * z * C + y * s
    R[..., 1, 0] = y * x * C + z * s
    R[..., 1, 1] = c + y * y * C
    R[..., 1, 2] = y * z * C - x * s
    R[..., 2, 0] = z * x * C - y * s
    R[..., 2, 1] = z * y * C + x * s
    R[..., 2, 2] = c + z * z * C
    return R


def from_rotvec(v) -> np.ndarray:
    """Rotační vektor (osa × úhel) → matice 3×3."""
    v = np.asarray(v, dtype=float)
    ang = np.linalg.norm(v, axis=-1)
    safe = np.where(ang > 1e-12, ang, 1.0)
    axis = np.where((ang > 1e-12)[..., None], v / safe[..., None], np.array([1.0, 0.0, 0.0]))
    return axis_angle(axis, ang)


def to_rotvec(R) -> np.ndarray:
    """Matice 3×3 → rotační vektor (úhel v [0, π])."""
    R = np.asarray(R, dtype=float)
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-9:
        return w / 2.0
    if np.pi - ang < 1e-6:  # blízko π: osa z diagonály
        M = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(M)))
        axis = M[:, i] / np.sqrt(M[i, i])
        return axis * ang
    return w / (2.0 * np.sin(ang)) * ang
