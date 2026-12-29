"""Diferencovatelná dopředná kinematika šablony v PyTorch napojená na `avatar_one.sdk.core.Template`."""

from __future__ import annotations

import numpy as np
import torch

from avatar_one.sdk.body.constants import BODY_SEG, BONE_SEG
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE, default_species_template
from avatar_one.sdk.core.species import load_template

DEFAULT_TEMPLATE = DEFAULT_SPECIES_TEMPLATE


def _base(name: str) -> str:
    return name[:-2] if name[-2:] in ("_l", "_r") else name


class Kin:
    """Dávková derivovatelná FK v torch shodná s `avatar_one.sdk.core.kinematics` (odchylka < 1e-6 m)."""

    def __init__(self, template=None, device="cpu"):
        src = default_species_template() if template is None else template
        t = load_template(src) if not hasattr(src, "segments") else src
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

    def pelvis_offset(self, H):
        """Posun pánve `offset[0] * H`: skalár `H` -> `(3,)`, pole `(T,)` -> `(T, 3)` (torch i numpy)."""
        if isinstance(H, np.ndarray):
            dt = H.dtype if np.issubdtype(H.dtype, np.floating) else np.float64
            off = self.offset[0].detach().cpu().numpy().astype(dt, copy=False)
            return off * H if H.ndim == 0 else H[..., None].astype(dt, copy=False) * off
        if torch.is_tensor(H):
            off = self.offset[0].to(device=H.device, dtype=H.dtype)
            return off * H if H.ndim == 0 else H[..., None] * off
        return self.offset[0] * float(H)

    def _rot_pelvis_offset(self, R, pt, H):
        if torch.is_tensor(R) or torch.is_tensor(pt) or torch.is_tensor(H):
            ref = R if torch.is_tensor(R) else (pt if torch.is_tensor(pt) else H)
            dev = ref.device
            dt = ref.dtype if torch.is_floating_point(ref) else self.offset.dtype
            R_t = R.to(device=dev, dtype=dt) if torch.is_tensor(R) else torch.as_tensor(R, dtype=dt, device=dev)
            pt_t = pt.to(device=dev, dtype=dt) if torch.is_tensor(pt) else torch.as_tensor(pt, dtype=dt, device=dev)
            off_h = self.pelvis_offset(
                H.to(device=dev, dtype=dt)
                if torch.is_tensor(H)
                else (
                    torch.as_tensor(H, dtype=dt, device=dev)
                    if isinstance(H, np.ndarray) and H.ndim > 0
                    else float(H)
                )
            ).to(device=dev, dtype=dt)
            shift = torch.matmul(R_t, off_h) if off_h.ndim == 1 else torch.matmul(R_t, off_h[..., None])[..., 0]
            return pt_t, shift
        r_arr, p_arr = np.asarray(R), np.asarray(pt)
        dt = np.result_type(
            r_arr.dtype if np.issubdtype(r_arr.dtype, np.floating) else np.float32,
            p_arr.dtype if np.issubdtype(p_arr.dtype, np.floating) else np.float32,
        )
        R_np = r_arr.astype(dt, copy=False)
        pt_np = p_arr.astype(dt, copy=False)
        H_np = np.asarray(H, dtype=dt)
        off_h = self.pelvis_offset(H_np)
        shift = (
            np.einsum("...ij,j->...i", R_np, off_h)
            if off_h.ndim == 1
            else np.einsum("...ij,...j->...i", R_np, off_h)
        )
        return pt_np, shift

    def pelvis_to_root(self, R, pel, H):
        """Převede počátek pánve `pel` na kořen `root = pel - R @ (offset[0] * H)` (torch i numpy)."""
        pel_v, shift = self._rot_pelvis_offset(R, pel, H)
        return pel_v - shift

    def root_to_pelvis(self, R, root, H):
        """Převede kořen `root` na počátek pánve `pel = root + R @ (offset[0] * H)` (torch i numpy)."""
        root_v, shift = self._rot_pelvis_offset(R, root, H)
        return root_v + shift

    def keypoints(self, Rw, Pw, sf, H):
        """→ (N,K,3)."""
        seg = self.kp_seg
        off = self.kp_off[None] * H[:, None, None] * sf[:, seg, None]
        return Pw[:, seg] + (Rw[:, seg] @ off[..., None])[..., 0]


def rotvec_to_R(rv):
    """Rotační vektor (...,3) → (...,3,3) s konečným exaktním gradientem i pro rv == 0."""
    th2 = (rv * rv).sum(dim=-1, keepdim=True)
    small = th2 < 1e-6
    th_safe = torch.sqrt(torch.where(small, torch.ones_like(th2), th2))
    c1 = torch.where(
        small,
        1.0 - th2 / 6.0 + (th2 * th2) / 120.0,
        torch.sin(th_safe) / th_safe,
    )[..., None]
    c2 = torch.where(
        small,
        0.5 - th2 / 24.0 + (th2 * th2) / 720.0,
        (1.0 - torch.cos(th_safe)) / (th_safe * th_safe),
    )[..., None]
    K = torch.zeros(rv.shape[:-1] + (3, 3), device=rv.device, dtype=rv.dtype)
    K[..., 0, 1], K[..., 0, 2] = -rv[..., 2], rv[..., 1]
    K[..., 1, 0], K[..., 1, 2] = rv[..., 2], -rv[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -rv[..., 1], rv[..., 0]
    return torch.eye(3, device=rv.device, dtype=rv.dtype) + c1 * K + c2 * (K @ K)


def rot6d_to_R(x):
    """6D (dva sloupce) → rotační matice (Gram–Schmidt), (...,6) → (...,3,3)."""
    a, b = x[..., :3], x[..., 3:]
    e1 = torch.nn.functional.normalize(a, dim=-1)
    e2 = torch.nn.functional.normalize(b - (e1 * b).sum(-1, keepdim=True) * e1, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], -1)


__all__ = ["DEFAULT_TEMPLATE", "Kin", "rot6d_to_R", "rotvec_to_R"]
