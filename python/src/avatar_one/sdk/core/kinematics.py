"""Dopředná kinematika rag-dollu: póza -> rámy segmentů, klouby, klíčové body.

Póza = kořen (poloha + rotační vektor) + úhly všech DOF (rad) + výška postavy H (měřítko).
Rám segmentu i = rám rodiče · posun kloubu · rotace DOF kloubu (v pořadí ze šablony).
V anatomické poloze (všechny DOF = 0, kořen bez rotace) jsou všechny rámy rovnoběžné s osami světa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rotation import axis_angle, from_rotvec
from .species import Template


@dataclass
class Pose:
    root_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))  # m, svět
    root_rot: np.ndarray = field(default_factory=lambda: np.zeros(3))  # rotační vektor, svět
    q: np.ndarray | None = None  # úhly DOF (rad), délka = len(template.dofs)
    height: float = 1.70  # m

    @classmethod
    def neutral(cls, t: Template, height: float | None = None) -> "Pose":
        """Anatomická poloha, chodidla na podlaze (y = 0) u šablon člověka díky offsetu kořene."""
        return cls(q=np.zeros(len(t.dofs)), height=height or t.default_height)

    def copy(self) -> "Pose":
        return Pose(self.root_pos.copy(), self.root_rot.copy(), None if self.q is None else self.q.copy(), self.height)


def segment_frames(t: Template, pose: Pose) -> np.ndarray:
    """Světové rámy segmentů (N, 4, 4): rotace + poloha kloubu (počátek segmentu)."""
    H = pose.height
    q = np.zeros(len(t.dofs)) if pose.q is None else np.asarray(pose.q, float)
    n = len(t.segments)
    M = np.zeros((n, 4, 4))
    for i, s in enumerate(t.segments):
        L = np.eye(4)
        R = np.eye(3)
        for di in s.dofs:
            R = R @ axis_angle(t.dofs[di].axis, q[di])
        L[:3, :3] = R
        if s.parent < 0:
            L[:3, :3] = from_rotvec(pose.root_rot) @ R
            L[:3, 3] = pose.root_pos + from_rotvec(pose.root_rot) @ (s.offset * H)
            M[i] = L
        else:
            L[:3, 3] = s.offset * H
            M[i] = M[s.parent] @ L
    return M


def joint_positions(t: Template, pose: Pose) -> np.ndarray:
    """Polohy kloubů (počátků segmentů) ve světě (N, 3)."""
    return segment_frames(t, pose)[:, :3, 3]


def keypoint_positions(t: Template, pose: Pose, frames: np.ndarray | None = None) -> np.ndarray:
    """Polohy klíčových bodů šablony ve světě (K, 3)."""
    F = segment_frames(t, pose) if frames is None else frames
    H = pose.height
    out = np.empty((len(t.keypoints), 3))
    for i, k in enumerate(t.keypoints):
        f = F[k.segment]
        out[i] = f[:3, :3] @ (k.offset * H) + f[:3, 3]
    return out


def capsules_world(t: Template, pose: Pose, frames: np.ndarray | None = None, bodies: bool = False):
    """Kapsle ve světě: seznam (index segmentu, a, b, poloměr) v metrech.
    bodies=False: hlavní kapsle segmentů (osa, profil); bodies=True: anatomická tělesa pro kolize a kreslení
    (hlavní kapsle, pokud koliduje, + další tělesa – hrudní koš, pas, lopatky)."""
    F = segment_frames(t, pose) if frames is None else frames
    H = pose.height
    out = []
    for i, s in enumerate(t.segments):
        if s.capsule is None:
            continue
        f = F[i]
        caps = (s.capsule,)
        if bodies:
            caps = ((s.capsule,) if getattr(s, "capsule_collides", True) else ()) + tuple(getattr(s, "extra", ()))
        for a, b, r in caps:
            out.append((i, f[:3, :3] @ (a * H) + f[:3, 3], f[:3, :3] @ (b * H) + f[:3, 3], r * H))
    return out


def segment_coms(t: Template, pose: Pose, frames: np.ndarray | None = None) -> np.ndarray:
    """Těžiště segmentů ve světě (N, 3); segment bez kapsle má těžiště v kloubu."""
    F = segment_frames(t, pose) if frames is None else frames
    H = pose.height
    out = F[:, :3, 3].copy()
    for i, s in enumerate(t.segments):
        if s.capsule is not None:
            a, b, _ = s.capsule
            c = (a + (b - a) * s.com_frac) * H
            out[i] = F[i, :3, :3] @ c + F[i, :3, 3]
    return out


def center_of_mass(t: Template, pose: Pose, frames: np.ndarray | None = None) -> np.ndarray:
    """Těžiště celého těla ve světě (3,), váženo podíly hmotnosti segmentů."""
    m = np.array([s.mass_frac for s in t.segments])
    if m.sum() <= 0:
        raise ValueError(f"šablona '{t.id}' nemá hmotnosti segmentů")
    return (segment_coms(t, pose, frames) * m[:, None]).sum(0) / m.sum()


def rom_violation(t: Template, q: np.ndarray) -> np.ndarray:
    """Překročení ROM pro každý DOF (rad, 0 = uvnitř rozsahu)."""
    lo, hi = t.rom
    return np.maximum(lo - q, 0.0) + np.maximum(q - hi, 0.0)


def clamp_to_rom(t: Template, q: np.ndarray) -> np.ndarray:
    lo, hi = t.rom
    return np.clip(q, lo, hi)


# ----------------------------------------------------------------------------- dávková kinematika


def _rot_batch(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotace kolem pevné jednotkové osy pro dávku úhlů (B,) -> (B, 3, 3)."""
    x, y, z = axis
    c, s = np.cos(ang), np.sin(ang)
    C = 1.0 - c
    R = np.empty(ang.shape + (3, 3))
    R[:, 0, 0] = c + x * x * C
    R[:, 0, 1] = x * y * C - z * s
    R[:, 0, 2] = x * z * C + y * s
    R[:, 1, 0] = y * x * C + z * s
    R[:, 1, 1] = c + y * y * C
    R[:, 1, 2] = y * z * C - x * s
    R[:, 2, 0] = z * x * C - y * s
    R[:, 2, 1] = z * y * C + x * s
    R[:, 2, 2] = c + z * z * C
    return R


def keypoints_batch(t: Template, X: np.ndarray, height: float) -> np.ndarray:
    """Klíčové body pro dávku póz najednou.

    X: (B, 6 + n_dof) = [poloha kořene (3), rotační vektor kořene (3), úhly DOF] -> (B, K, 3).
    Stejný výsledek jako keypoint_positions pro každý řádek, ale v jednom průchodu stromem
    (Jacobián konečnými diferencemi pak stojí jen jedno volání).
    """
    X = np.atleast_2d(np.asarray(X, float))
    B = X.shape[0]
    H = height
    rv = X[:, 3:6]
    ang = np.linalg.norm(rv, axis=1)
    axis = np.where((ang > 1e-12)[:, None], rv / np.where(ang > 1e-12, ang, 1.0)[:, None], np.array([1.0, 0, 0]))
    # Rodrigues pro proměnnou osu (dávka)
    K = np.zeros((B, 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    Rroot = np.eye(3)[None] + s * K + (1 - c) * (K @ K)
    n = len(t.segments)
    Rw = [None] * n
    Pw = [None] * n
    for i, sgm in enumerate(t.segments):
        R = None
        for di in sgm.dofs:
            Rd = _rot_batch(t.dofs[di].axis, X[:, 6 + di])
            R = Rd if R is None else R @ Rd
        if sgm.parent < 0:
            Rw[i] = Rroot if R is None else Rroot @ R
            Pw[i] = X[:, :3] + Rroot @ (sgm.offset * H)
        else:
            Rp = Rw[sgm.parent]
            Pw[i] = Pw[sgm.parent] + Rp @ (sgm.offset * H)
            Rw[i] = Rp if R is None else Rp @ R
    out = np.empty((B, len(t.keypoints), 3))
    for k, kp in enumerate(t.keypoints):
        out[:, k] = Pw[kp.segment] + Rw[kp.segment] @ (kp.offset * H)
    return out
