"""Diferencovatelná dopředná kinematika šablony v PyTorch napojená na `avatar_one.sdk.core.Template`."""

from __future__ import annotations

import numpy as np
import torch

from avatar_one.sdk.body.constants import BODY_SEG, BONE_SEG
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE
from avatar_one.sdk.core.species import load_template

DEFAULT_TEMPLATE = DEFAULT_SPECIES_TEMPLATE


def _base(name: str) -> str:
    return name[:-2] if name[-2:] in ("_l", "_r") else name


class Kin:
    """Dávková derivovatelná FK v torch shodná s `avatar_one.sdk.core.kinematics` (odchylka < 1e-6 m)."""

    def __init__(self, template=None, device="cpu"):
        t = load_template(str(template or DEFAULT_TEMPLATE)) if not hasattr(template, "segments") else template
        self.t = t
        self.device = device
        self.nseg, self.ndof, self.nkp = len(t.segments), len(t.dofs), len(t.keypoints)
        self.parent = [s.parent for s in t.segments]
        f = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        self.offset = f([s.offset for s in t.segments])
        self.seg_dofs = [list(s.dofs) for s in t.segments]
        self.axis = f([d.axis for d in t.dofs])
        self.kp_seg = [k.segment for k in t.keypoints]
        self.kp_off = f([k.offset for k in t.keypoints])
        lo, hi = t.rom
        self.rom_lo, self.rom_hi = f(lo), f(hi)
        names = [_base(s.name) for s in t.segments]
        self.seg_bone = torch.tensor([BONE_SEG.index(n) for n in names], device=device)
        self.seg_body = torch.tensor([next((i for i, g in enumerate(BODY_SEG) if n in g), -1) for n in names], device=device)
        self.seg_names = [s.name for s in t.segments]
        self.kp_names = [k.name for k in t.keypoints]

    def to(self, device):
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
        self.device = device
        return self

    @staticmethod
    def _rot_axis(axis, ang):
        x, y, z = axis
        c, s = torch.cos(ang), torch.sin(ang)
        C = 1.0 - c
        return torch.stack([
            torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
            torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
            torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
        ], -2)

    def fk(self, root_R, root_p, q, H, bone=None):
        """root_R (N,3,3), root_p (N,3), q (N,D), H (N,), bone (N,12) → (Rw (N,S,3,3), Pw (N,S,3), sf (N,S))."""
        N = q.shape[0]
        sf = torch.ones(N, self.nseg, device=q.device) if bone is None else bone[:, self.seg_bone]
        Rw, Pw = [None] * self.nseg, [None] * self.nseg
        Hs = H[:, None]
        for i in range(self.nseg):
            R = None
            for di in self.seg_dofs[i]:
                Rd = self._rot_axis(self.axis[di], q[:, di])
                R = Rd if R is None else R @ Rd
            p = self.parent[i]
            if p < 0:
                Rw[i] = root_R if R is None else root_R @ R
                Pw[i] = root_p + (root_R @ (self.offset[i] * Hs)[..., None])[..., 0]
            else:
                off = self.offset[i] * Hs * sf[:, p:p + 1]
                Pw[i] = Pw[p] + (Rw[p] @ off[..., None])[..., 0]
                Rw[i] = Rw[p] if R is None else Rw[p] @ R
        return torch.stack(Rw, 1), torch.stack(Pw, 1), sf

    def keypoints(self, Rw, Pw, sf, H):
        """→ (N,K,3)."""
        seg = self.kp_seg
        off = self.kp_off[None] * H[:, None, None] * sf[:, seg, None]
        return Pw[:, seg] + (Rw[:, seg] @ off[..., None])[..., 0]


def rotvec_to_R(rv):
    """Rotační vektor (...,3) → (...,3,3)."""
    ang = rv.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    k = rv / ang
    K = torch.zeros(rv.shape[:-1] + (3, 3), device=rv.device, dtype=rv.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(ang)[..., None], torch.cos(ang)[..., None]
    return torch.eye(3, device=rv.device, dtype=rv.dtype) + s * K + (1.0 - c) * (K @ K)


def rot6d_to_R(x):
    """6D (dva sloupce) → rotační matice (Gram–Schmidt), (...,6) → (...,3,3)."""
    a, b = x[..., :3], x[..., 3:]
    e1 = torch.nn.functional.normalize(a, dim=-1)
    e2 = torch.nn.functional.normalize(b - (e1 * b).sum(-1, keepdim=True) * e1, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], -1)


__all__ = ["DEFAULT_TEMPLATE", "Kin", "rot6d_to_R", "rotvec_to_R"]
