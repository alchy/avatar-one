"""Kolize částí těla: kapsle segmentů jako pevná tělesa, průnik nesousedících párů = loss.

Kapsle se v kloubech překrývají i v klidové póze, proto se počítá jen průnik NAD hodnotu v klidu
(`baseline`). Páry: noha × noha, paže × trup/pánev, paže × stehna, ruka/předloktí × hlava.
"""

from __future__ import annotations

import numpy as np

from avatar_one.sdk.core.kinematics import Pose, capsules_world
from avatar_one.sdk.core.species import Template

LEG = ("thigh", "shank", "foot")
ARM = ("upperarm", "forearm", "hand")
TORSO = ("pelvis", "spine_lower", "spine_upper")


def pairs(t: Template) -> list[tuple[int, int]]:
    names = [s.name for s in t.segments]
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for a in LEG:
        for b in LEG:
            if f"{a}_l" in idx and f"{b}_r" in idx:
                out.append((idx[f"{a}_l"], idx[f"{b}_r"]))
    for s in ("l", "r"):
        for a in ARM:
            for b in TORSO + ("head",):
                if f"{a}_{s}" in idx and b in idx and not (a == "upperarm" and b == "spine_upper"):
                    out.append((idx[f"{a}_{s}"], idx[b]))
            for b in ("thigh",):
                for s2 in ("l", "r"):
                    pa, pb = f"{a}_{s}", f"{b}_{s2}"
                    if a != "upperarm" and pa in idx and pb in idx:
                        out.append((idx[pa], idx[pb]))
    for a in ("forearm", "hand"):
        pa, pb = f"{a}_l", f"{a}_r"
        if pa in idx and pb in idx:
            out.append((idx[pa], idx[pb]))
    return out


def _seg_dist(p1, q1, p2, q2):
    """Nejmenší vzdálenost úseček (vektorizovaně, (n,3))."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-12)
    t = np.clip(t, 0, 1)
    s = np.where(t <= 0, np.clip(-c / np.maximum(a, 1e-12), 0, 1), np.where(t >= 1, np.clip((b - c) / np.maximum(a, 1e-12), 0, 1), s))
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)


class Collider:
    def __init__(self, t: Template, rest: Pose, radius_scale: float = 0.9, tolerance: float = 0.01):
        self.t = t
        self.P = pairs(t)
        self.k = radius_scale  # kapsle trochu menší (měkké tkáně se smí dotýkat)
        self.tol = tolerance  # dotyk měkkých tkání do 1 cm se nepenalizuje
        self.base = np.zeros(len(self.P))
        # klidová hodnota: maximum z klidové pózy a pózy se spuštěnými pažemi (paže u těla jsou přirozené)
        down = rest.q.copy() if rest.q is not None else np.zeros(len(t.dofs))
        for s_ in ("l", "r"):
            for n, v in (("shoulder_abduction", 0.0), ("shoulder_flexion", 0.0), ("elbow_flexion", 0.15)):
                try:
                    down[t.dof_index(f"{n}_{s_}")] = v
                except KeyError:
                    pass
        self.base = np.maximum(self.penetrations(rest, raw=True),
                               self.penetrations(Pose(rest.root_pos, rest.root_rot, down, rest.height), raw=True))
        # ruka/předloktí × trup a předloktí × předloktí: přirozený dotyk (zkřížené ruce, ruce na těle, v bok),
        # kapsle trupu je hrubá -> tolerance 5 cm; nohy proti sobě přísně (tolerance)
        names = [s.name for s in t.segments]
        soft = ("forearm", "hand")
        tor = ("pelvis", "spine_lower", "spine_upper")
        self.tol_pairs = np.array([0.05 if ((names[i].startswith(soft) and names[j].startswith(tor + soft)) or
                                            (names[j].startswith(soft) and names[i].startswith(tor + soft)))
                                   else tolerance for i, j in self.P])

    def _caps(self, pose: Pose):
        return capsules_world(self.t, pose, bodies=True)

    def penetrations(self, pose: Pose, raw: bool = False) -> np.ndarray:
        """Průnik po dvojicích segmentů (m): maximum přes všechny kapsle obou segmentů (segment může mít víc
        těles – hrudní koš, lopatka)."""
        caps = self._caps(pose)
        by = {}
        for i, a, b, r in caps:
            by.setdefault(i, []).append((a, b, r))
        out = np.zeros(len(self.P))
        rows = []
        for n, (i, j) in enumerate(self.P):
            for (a1, b1, r1) in by.get(i, ()):
                for (a2, b2, r2) in by.get(j, ()):
                    rows.append((n, a1, b1, a2, b2, r1 + r2))
        if not rows:
            return out
        A1 = np.array([r[1] for r in rows])
        B1 = np.array([r[2] for r in rows])
        A2 = np.array([r[3] for r in rows])
        B2 = np.array([r[4] for r in rows])
        R = np.array([r[5] for r in rows]) * self.k
        d = _seg_dist(A1, B1, A2, B2)
        pen = np.maximum(R - d, 0.0)
        np.maximum.at(out, np.array([r[0] for r in rows]), pen)
        if raw:
            return out
        return np.maximum(out - self.base - self.tol_pairs, 0.0)

    def loss(self, pose: Pose) -> float:
        """Součet průniků (m) nad klidovou hodnotu."""
        return float(self.penetrations(pose).sum())

    def worst(self, pose: Pose) -> tuple[str, float]:
        if not self.P:
            return "", 0.0
        p = self.penetrations(pose)
        k = int(np.argmax(p))
        i, j = self.P[k]
        return f"{self.t.segments[i].name}×{self.t.segments[j].name}", float(p[k])


def resolve(t: Template, col: Collider, pose: Pose, dofs: list[str] | None = None, iters: int = 6) -> Pose:
    """Odsune končetiny z průniku: gradientní kroky na DOF kyčlí a ramen (konečné diference)."""
    if col.loss(pose) <= 1e-4:
        return pose
    names = dofs or ["hip_abduction_l", "hip_abduction_r", "hip_int_rotation_l", "hip_int_rotation_r",
                     "shoulder_abduction_l", "shoulder_abduction_r", "shoulder_flexion_l", "shoulder_flexion_r",
                     "elbow_flexion_l", "elbow_flexion_r"]
    idx = [t.dof_index(n) for n in names]
    q = pose.q.copy()
    lo, hi = t.rom
    for _ in range(iters):
        L0 = col.loss(Pose(pose.root_pos, pose.root_rot, q, pose.height))
        if L0 <= 1e-4:
            break
        g = np.zeros(len(idx))
        for k, di in enumerate(idx):
            q2 = q.copy()
            q2[di] += 0.01
            g[k] = (col.loss(Pose(pose.root_pos, pose.root_rot, q2, pose.height)) - L0) / 0.01
        n = np.linalg.norm(g)
        if n < 1e-9:
            break
        step = min(0.08, L0 / n * 1.2)
        for k, di in enumerate(idx):
            q[di] = np.clip(q[di] - step * g[k] / n, lo[di], hi[di])
    return Pose(pose.root_pos, pose.root_rot, q, pose.height)
