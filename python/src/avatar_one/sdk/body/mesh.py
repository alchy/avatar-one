"""Diferencovatelný DQS skinning a změna proporcí meshe avatara v PyTorch (bez pevných cest).

  - `dqs(V, W, R, t, dom)`: skinning duálními kvaterniony (dávkově, derivovatelně).
  - `Mesh.from_rig(rig_path, coarse=True, device='cpu')`: načtení z `base_rig.npz` nebo `default_body_rig.npz`.
  - `Mesh.from_arrays(V, W, F, q_rest, height, kin)`: sestavení přímo z polí (pro testy i libovolný rig).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from avatar_one.sdk.body.constants import BODY_SEG
from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.swing_twist import (
    SwingTwistRig,
    build_swing_twist_rig,
    swing_twist_dqs,
)
from avatar_one.sdk.body.mesh_silhouette import (
    BodyShapeFit,
    N_SIL_SLICES,
    _lookup_frame_item,
    _rasterize_spline,
    _resample_polyline,
    _sample_sdt,
    fit_body_shape_to_silhouette,
    prepare_silhouette,
    rim_weight,
    silhouette_frame_loss,
)

N_COARSE = 5061
SECTIONS = {
    "hlava": ("head", "neck"),
    "trup": ("pelvis", "spine_lower", "spine_upper", "clavicle_l", "clavicle_r"),
    "nadlokti_l": ("upperarm_l",),
    "nadlokti_r": ("upperarm_r",),
    "predlokti_l": ("forearm_l", "hand_l"),
    "predlokti_r": ("forearm_r", "hand_r"),
    "stehno_l": ("thigh_l",),
    "stehno_r": ("thigh_r",),
    "lytko_l": ("shank_l", "foot_l"),
    "lytko_r": ("shank_r", "foot_r"),
}


def _mat_to_quat(R):
    """(…,3,3) → (…,4) w,x,y,z."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    w = torch.sqrt((1.0 + tr).clamp(min=1e-12)) * 0.5
    x = torch.sqrt((1.0 + m00 - m11 - m22).clamp(min=1e-12)) * 0.5
    y = torch.sqrt((1.0 - m00 + m11 - m22).clamp(min=1e-12)) * 0.5
    z = torch.sqrt((1.0 - m00 - m11 + m22).clamp(min=1e-12)) * 0.5
    x = torch.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q = torch.stack([w, x, y, z], -1)
    return q / q.norm(dim=-1, keepdim=True)


def _qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def dqs(V, W, R, t, dom):
    """Duální kvaterniony: V (N,n,3), W (n,S), R (N,S,3,3), t (N,S,3), dom (n,) dominantní segment."""
    q0 = _mat_to_quat(R)
    qe = 0.5 * _qmul(torch.cat([torch.zeros_like(t[..., :1]), t], -1), q0)
    sign = torch.sign((q0[:, dom][:, :, None] * q0[:, None]).sum(-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    Ws = W[None] * sign
    b0 = Ws @ q0
    be = Ws @ qe
    n = b0.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    b0, be = b0 / n, be / n
    w, v = b0[..., :1], b0[..., 1:]
    we, ve = be[..., :1], be[..., 1:]
    rot = V + 2.0 * torch.cross(v, torch.cross(v, V, dim=-1) + w * V, dim=-1)
    return rot + 2.0 * (w * ve - we * v + torch.cross(v, ve, dim=-1))


class Mesh:
    """Diferencovatelný mesh avatara s DQS skinningem a změnou délek kostí i obvodů."""

    def __init__(self, V0, W, F, q_rest, height: float, kin: Kin, device=None):
        dev = device or kin.rom_lo.device
        self.k = kin
        self.dev = dev
        self.UV: np.ndarray | None = None
        self.n_body: int | None = None
        self.rig_path: pathlib.Path | None = None
        f = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
        self.V0 = f(V0)
        W_arr = np.asarray(W, np.float32)
        W_arr = W_arr / np.maximum(W_arr.sum(1, keepdims=True), 1e-8)
        self.W = f(W_arr)
        self.dom = torch.tensor(W_arr.argmax(1), dtype=torch.long, device=dev)
        self.q_rest = f(q_rest)
        self.h0 = float(height)
        F_arr = np.asarray(F, np.int64)
        if F_arr.ndim == 2 and F_arr.shape[1] == 4:
            T = np.concatenate([F_arr[:, [0, 1, 2]], F_arr[:, [0, 2, 3]]])
            T = T[T[:, 1] != T[:, 2]]
        else:
            T = F_arr
        self.T = torch.tensor(T, dtype=torch.long, device=dev)
        names = kin.seg_names
        self.seg_names = names
        self.girth_ix = torch.full((len(names),), -1, dtype=torch.long)
        for gi, segs in enumerate(BODY_SEG):
            for s in segs:
                for nm in (s, f"{s}_l", f"{s}_r"):
                    if nm in names:
                        self.girth_ix[names.index(nm)] = gi
        # Primární osa délky kosti pro každý segment: X (0) pro pánev a klíční kost, Z (2) pro chodidlo, Y (1) ostatní
        axes = []
        for nm in names:
            base = nm[:-2] if nm.endswith(("_l", "_r")) else nm
            if base in ("pelvis", "clavicle"):
                axes.append(0)
            elif base == "foot":
                axes.append(2)
            else:
                axes.append(1)
        self.bone_axis = torch.tensor(axes, dtype=torch.long, device=dev)
        sec_of_seg = {}
        for si, (_, segs) in enumerate(SECTIONS.items()):
            for s in segs:
                if s in names:
                    sec_of_seg[names.index(s)] = si
        self.vsec = torch.tensor([sec_of_seg.get(int(s), 1) for s in W_arr.argmax(1)], device=dev)

    @classmethod
    def from_rig(cls, rig_path: str | pathlib.Path, coarse: bool = True, device="cpu") -> "Mesh":
        """Načte rig ve dvou formátech:

        - `base_rig.npz` (quad `F` + per-corner `uv`; `coarse=True` bere `base_mesh.npz` vedle),
        - `default_body_rig.npz` finálního těla (trojúhelníky `T`, `V/W/T_coarse`, `n_body`).

        Kinematika se vždy staví ze šablony zapečené v rigu (kanonická kostra).
        """
        rp = pathlib.Path(rig_path)
        with np.load(rp, allow_pickle=False) as d:
            kin = cls._kin_from_rig(d, device)
            if "T" in d.files and "F" not in d.files:
                sfx = "_coarse" if (coarse and "V_coarse" in d.files) else ""
                m = cls(d["V" + sfx], d["W" + sfx], d["T" + sfx], d["q_rest"], float(d["height"]), kin, device=device)
                m.UV = np.asarray(d["UV" + sfx], np.float32) if ("UV" + sfx) in d.files else None
                m.n_body = int(d["n_body"]) if (not sfx and "n_body" in d.files) else None
                m.rig_path = rp
                return m
            n = min(N_COARSE, len(d["V"])) if coarse else len(d["V"])
            bm = rp.with_name("base_mesh.npz")
            if coarse and bm.exists():
                with np.load(bm, allow_pickle=False) as bmd:
                    F = np.asarray(bmd["F"])
            else:
                F = np.asarray(d["F"])
            m = cls(d["V"][:n], d["W"][:n], F, d["q_rest"], float(d["height"]), kin, device=device)
            m.rig_path = rp
            return m

    @staticmethod
    def _kin_from_rig(d, device) -> Kin:
        if "template" not in d.files:
            return Kin(device=device)
        from avatar_one.sdk.core.species import load_template

        return Kin(template=load_template(json.loads(str(d["template"]))), device=device)

    @classmethod
    def default(cls, coarse: bool = True, device="cpu") -> "Mesh | None":
        """Výchozí tělo: finální anatomické (`default_body_rig.npz`), jinak `base_rig.npz` (viz `core.body_assets`)."""
        from avatar_one.sdk.core.body_assets import find_body_rig

        rp = find_body_rig()
        return cls.from_rig(rp, coarse=coarse, device=device) if rp is not None else None

    @classmethod
    def from_arrays(cls, V0, W, F, q_rest, height: float, kin: Kin, device=None) -> "Mesh":
        return cls(V0, W, F, q_rest, height, kin, device=device)

    def swing_twist_rig(self, falloff: str = "linear") -> SwingTwistRig:
        """Lazy-cached procedural limb swing-twist rig precomputed on rest pose `(V0, W, P0)`."""
        cache = getattr(self, "_swing_twist_cache", None)
        if cache is None:
            cache = {}
            self._swing_twist_cache = cache
        rig = cache.get(falloff)
        if rig is None:
            eye = torch.eye(3, device=self.dev, dtype=self.V0.dtype).unsqueeze(0)
            zero = torch.zeros(1, 3, device=self.dev, dtype=self.V0.dtype)
            h0 = torch.tensor([self.h0], device=self.dev, dtype=self.V0.dtype)
            _, P0_rest, _ = self.k.fk(eye, zero, self.q_rest.unsqueeze(0), h0)
            rig = build_swing_twist_rig(
                self.V0, self.W, P0_rest[0], self.seg_names, self.k.parent, falloff=falloff,
            )
            cache[falloff] = rig
        return rig

    def vertices(self, root_R, root_p, q, H, bone=None, girth=None, swing_twist: bool = False):
        """Póza a tvar → vrcholy (N,n,3). `bone` (N,12) a `girth` (N,9) jsou lineární násobky."""
        N = q.shape[0]
        eye = torch.eye(3, device=q.device).expand(N, 3, 3)
        zero = torch.zeros(N, 3, device=q.device)
        qr = self.q_rest.expand(N, -1)
        R0, P0, _ = self.k.fk(eye, zero, qr, H)
        V = self.V0[None] * (H / self.h0)[:, None, None]
        if bone is not None or girth is not None:
            R1, P1, sf = self.k.fk(eye, zero, qr, H, bone)
            g = torch.ones(N, len(self.seg_names), device=q.device)
            if girth is not None:
                gi = self.girth_ix.to(q.device)
                g = torch.where(gi[None] >= 0, girth[:, gi.clamp(min=0)], g)
            ax = self.bone_axis.to(q.device)
            sx = torch.where(ax[None] == 0, sf, g)
            sy = torch.where(ax[None] == 1, sf, g)
            sz = torch.where(ax[None] == 2, sf, g)
            S = torch.diag_embed(torch.stack([sx, sy, sz], -1))
            A = R1 @ S @ R0.transpose(-1, -2)
            tA = P1 - (A @ P0[..., None])[..., 0]
            M = torch.einsum("ns,bsij->bnij", self.W, A)
            V = (M @ V[..., None])[..., 0] + torch.einsum("ns,bsi->bni", self.W, tA)
            R0, P0 = R1, P1
        Rp, Pp, _ = self.k.fk(root_R, root_p, q, H, bone)
        Rg = Rp @ R0.transpose(-1, -2)
        tg = Pp - (Rg @ P0[..., None])[..., 0]
        if swing_twist:
            return swing_twist_dqs(V, self.swing_twist_rig(), Rg, tg, P0)
        return dqs(V, self.W, Rg, tg, self.dom)

    def normals(self, V):
        T = self.T
        n = torch.cross(V[:, T[:, 1]] - V[:, T[:, 0]], V[:, T[:, 2]] - V[:, T[:, 0]], dim=-1)
        N = torch.zeros_like(V)
        for k in range(3):
            N = N.index_add(1, T[:, k], n)
        return N / N.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def extract_mesh_face_vids(
    mesh: "Mesh",
    eye_dx_frac: float = 0.200,
    eye_dy_frac: float = 0.108,
) -> dict[str, np.ndarray]:
    """Najde indexy předních vrcholů DQS meshe pro středy zornic (`eye_l`, `eye_r`, IPD ~6.14 cm) a špičku nosu (`nose`)."""
    seg_names = list(getattr(mesh, "seg_names", ()))
    if "head" not in seg_names or not hasattr(mesh, "V0") or not hasattr(mesh, "dom"):
        return {}
    V0 = mesh.V0.detach().cpu().numpy()
    dom = mesh.dom.detach().cpu().numpy()
    hv = np.flatnonzero(dom == seg_names.index("head"))
    if len(hv) < 24:
        return {}
    vh = V0[hv]
    fhv = hv[vh[:, 2] > float(np.median(vh[:, 2]))]
    if len(fhv) < 12:
        fhv = hv
    fvh = V0[fhv]
    rx = max(float(vh[:, 0].max() - vh[:, 0].min()), 1e-3)
    ry = max(float(vh[:, 1].max() - vh[:, 1].min()), 1e-3)
    nose_pt = fvh[int(np.argmax(fvh[:, 2] - 1.5 * np.abs(fvh[:, 0])))]
    eye_y = float(nose_pt[1]) + float(eye_dy_frac) * ry
    eye_dx = float(eye_dx_frac) * rx

    def _top_k(tx: float, ty: float, k: int = 4) -> np.ndarray:
        d2 = (fvh[:, 0] - tx) ** 2 + (fvh[:, 1] - ty) ** 2
        return fhv[np.argsort(d2)[: min(k, len(fhv))]].astype(np.int64)

    return {
        "eye_l": _top_k(+eye_dx, eye_y, k=4),
        "eye_r": _top_k(-eye_dx, eye_y, k=4),
        "nose": _top_k(float(nose_pt[0]), float(nose_pt[1]), k=3),
    }


__all__ = [
    "BodyShapeFit",
    "Mesh",
    "N_COARSE",
    "N_SIL_SLICES",
    "SECTIONS",
    "_lookup_frame_item",
    "_mat_to_quat",
    "_qmul",
    "_rasterize_spline",
    "_resample_polyline",
    "_sample_sdt",
    "dqs",
    "extract_mesh_face_vids",
    "fit_body_shape_to_silhouette",
    "prepare_silhouette",
    "rim_weight",
    "silhouette_frame_loss",
]
