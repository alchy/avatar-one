"""Diferencovatelný DQS skinning a změna proporcí meshe avatara v PyTorch (bez pevných cest).

  - `dqs(V, W, R, t, dom)`: skinning duálními kvaterniony (dávkově, derivovatelně).
  - `Mesh.from_rig(rig_path, coarse=True, device='cpu')`: načtení z `base_rig.npz` (+ volitelně `base_mesh.npz`).
  - `Mesh.from_arrays(V, W, F, q_rest, height, kin)`: sestavení přímo z polí (pro testy i libovolný rig).
"""

from __future__ import annotations

import math
import pathlib
import tempfile
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation

from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.kin import Kin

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
        for gi, segs in enumerate(FN.BODY_SEG):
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
        d = np.load(rp, allow_pickle=False)
        if "T" in d.files and "F" not in d.files:
            kin = cls._kin_from_rig(d, device)
            sfx = "_coarse" if (coarse and "V_coarse" in d.files) else ""
            m = cls(d["V" + sfx], d["W" + sfx], d["T" + sfx], d["q_rest"], float(d["height"]), kin, device=device)
            m.UV = np.asarray(d["UV" + sfx], np.float32) if ("UV" + sfx) in d.files else None
            m.n_body = int(d["n_body"]) if (not sfx and "n_body" in d.files) else None
            m.rig_path = rp
            return m
        n = min(N_COARSE, len(d["V"])) if coarse else len(d["V"])
        if "template" in d.files:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                tf.write(str(d["template"]))
                tp = pathlib.Path(tf.name)
            try:
                kin = Kin(template=tp, device=device)
            finally:
                tp.unlink(missing_ok=True)
        else:
            kin = Kin(device=device)
        bm = rp.with_name("base_mesh.npz")
        F = np.load(bm)["F"] if (coarse and bm.exists()) else d["F"]
        m = cls(d["V"][:n], d["W"][:n], F, d["q_rest"], float(d["height"]), kin, device=device)
        m.rig_path = rp
        return m

    @staticmethod
    def _kin_from_rig(d, device) -> Kin:
        if "template" not in d.files:
            return Kin(device=device)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(str(d["template"]))
            tp = pathlib.Path(tf.name)
        try:
            return Kin(template=tp, device=device)
        finally:
            tp.unlink(missing_ok=True)

    @classmethod
    def default(cls, coarse: bool = True, device="cpu") -> "Mesh | None":
        """Výchozí tělo: finální anatomické (`default_body_rig.npz`), jinak `base_rig.npz` (viz `core.body_assets`)."""
        from avatar_one.sdk.core.body_assets import find_body_rig

        rp = find_body_rig()
        return cls.from_rig(rp, coarse=coarse, device=device) if rp is not None else None

    @classmethod
    def from_arrays(cls, V0, W, F, q_rest, height: float, kin: Kin, device=None) -> "Mesh":
        return cls(V0, W, F, q_rest, height, kin, device=device)

    def vertices(self, root_R, root_p, q, H, bone=None, girth=None):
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
        return dqs(V, self.W, Rg, tg, self.dom)

    def normals(self, V):
        T = self.T
        n = torch.cross(V[:, T[:, 1]] - V[:, T[:, 0]], V[:, T[:, 2]] - V[:, T[:, 0]], dim=-1)
        N = torch.zeros_like(V)
        for k in range(3):
            N = N.index_add(1, T[:, k], n)
        return N / N.norm(dim=-1, keepdim=True).clamp(min=1e-9)


N_SIL_SLICES = 32


@dataclass
class BodyShapeFit:
    """Výsledek fitu tvaru těla (`bone` + `girth`) DQS meshe proti přesnému obrysu / masce."""

    bone: np.ndarray                 # (12,) float32 – lineární násobky délek kostí (FN.BONES)
    girth: np.ndarray                # (9,) float32 – lineární násobky obvodů sekcí (FN.BODY)
    loss_before: float
    loss_after: float
    edge_err_px_before: float
    edge_err_px_after: float
    overhang_px_before: float
    overhang_px_after: float
    n_frames_used: int


def _rasterize_spline(spline: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterizuje 2D polygon/spline `(K, 2)` (u, v v px) do binární masky `(H, W)`."""
    H, W = int(shape[0]), int(shape[1])
    pts = np.asarray(spline, dtype=np.float32).reshape(-1, 2)
    mask = np.zeros((H, W), dtype=np.uint8)
    if len(pts) < 3:
        return mask.astype(bool)
    try:
        import cv2
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        return mask.astype(bool)
    except Exception:
        # Pure-numpy scanline fallback bez OpenCV
        yy, xx = np.mgrid[0:H, 0:W]
        inside = np.zeros((H, W), dtype=bool)
        x0, y0 = pts[:, 0], pts[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for i in range(len(pts)):
            cond = (y0[i] > yy) != (y1[i] > yy)
            x_int = x0[i] + (yy - y0[i]) * (x1[i] - x0[i]) / ((y1[i] - y0[i]) + 1e-12)
            inside ^= cond & (xx < x_int)
        return inside


def _resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    """Rovnoměrně převzorkuje uzavřenou konturu `(K, 2)` na `n_pts` bodů."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 1e-6:
        return pts[:1]
    u = np.linspace(0.0, total, max(2, int(n_pts)), endpoint=False)
    xs = np.interp(u, s, closed[:, 0])
    ys = np.interp(u, s, closed[:, 1])
    return np.stack([xs, ys], axis=-1).astype(np.float32)


def prepare_silhouette(
    mask: np.ndarray | None = None,
    spline: np.ndarray | None = None,
    image_size: tuple[int, int] | None = None,
    n_edge: int = 400,
    n_in: int = 800,
    seed: int = 0,
) -> dict:
    """Připraví znaménkovou vzdálenost (SDT), body přesného obrysu, vnitřku a vodorovné řezy.

    Podporuje:
      - pouze `mask` (H, W) bool/uint8 (např. rembg),
      - pouze `spline` (K, 2) v px + `image_size=(H, W)` (obrys z pozadí jako spline),
      - kombinaci obou: průnik `mask & spline_mask` zachová vnitřní díry (mezi nohama/pažemi)
        a zároveň přesný vnější obrys ze spline.
    """
    m_bool: np.ndarray | None = None
    if mask is not None:
        m_bool = np.asarray(mask) > 0
        image_size = m_bool.shape[:2]

    sp_pts: np.ndarray | None = None
    if spline is not None:
        arr = np.asarray(spline, dtype=np.float32).reshape(-1, 2)
        if len(arr) >= 3:
            sp_pts = arr
            if image_size is None:
                H_est = max(16, int(np.ceil(arr[:, 1].max())) + 16)
                W_est = max(16, int(np.ceil(arr[:, 0].max())) + 16)
                image_size = (H_est, W_est)
            sp_mask = _rasterize_spline(arr, image_size)
            if m_bool is None:
                m_bool = sp_mask
            elif (m_bool & sp_mask).sum() > 0.25 * sp_mask.sum():
                m_bool = m_bool & sp_mask

    if m_bool is None or not m_bool.any():
        raise ValueError("prepare_silhouette: vyžaduje neprázdnou `mask` nebo `spline`.")

    din = ndimage.distance_transform_edt(m_bool).astype(np.float32)
    dout = ndimage.distance_transform_edt(~m_bool).astype(np.float32)
    sdt = np.where(m_bool, -din, dout).astype(np.float32)

    rng = np.random.default_rng(seed)
    if sp_pts is not None and len(sp_pts) >= 8:
        edge_pts = _resample_polyline(sp_pts, n_edge)
    else:
        eroded = ndimage.binary_erosion(m_bool, structure=np.ones((3, 3), dtype=bool))
        edge_mask = m_bool ^ eroded
        ey, ex = np.nonzero(edge_mask)
        pe = rng.choice(len(ey), min(n_edge, len(ey)), replace=False) if len(ey) else np.zeros(0, int)
        edge_pts = np.stack([ex[pe], ey[pe]], axis=-1).astype(np.float32)

    iy, ix = np.nonzero(m_bool & (din > 2.0))
    if len(iy) == 0:
        iy, ix = np.nonzero(m_bool)
    pi = rng.choice(len(iy), min(n_in, len(iy)), replace=False) if len(iy) else np.zeros(0, int)
    inner_pts = np.stack([ix[pi], iy[pi]], axis=-1).astype(np.float32)

    ys = np.nonzero(m_bool.any(axis=1))[0]
    y0, y1 = (int(ys[0]), int(ys[-1])) if len(ys) else (0, 1)
    hp = max(1, y1 - y0)
    lr = np.full((N_SIL_SLICES, 2), np.nan, dtype=np.float32)
    for k in range(N_SIL_SLICES):
        r0 = int(y0 + k * hp / N_SIL_SLICES)
        r1 = int(y0 + (k + 1) * hp / N_SIL_SLICES) + 1
        row = m_bool[r0:r1].any(axis=0)
        if row.any():
            xs = np.nonzero(row)[0]
            lr[k] = (float(xs[0]), float(xs[-1]))

    return {
        "sdt": sdt,
        "edge": edge_pts,
        "inner": inner_pts,
        "y0": float(y0),
        "hp": float(hp),
        "lr": lr,
    }


def _sample_sdt(sdt: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilineární vzorkování SDT `(H, W)` v bodech `uv (N, 2)` (px)."""
    h, w = sdt.shape
    g = torch.stack([uv[:, 0] / max(w - 1, 1) * 2.0 - 1.0, uv[:, 1] / max(h - 1, 1) * 2.0 - 1.0], dim=-1)
    v = torch.nn.functional.grid_sample(sdt[None, None], g[None, None], align_corners=True, padding_mode="border")
    return v[0, 0, 0]


def rim_weight(V_cam: torch.Tensor, N_cam: torch.Tensor, k: float = 8.0) -> torch.Tensor:
    """Měkká váha okrajových vrcholů v rámu kamery (normála kolmá k paprsku pohledu)."""
    d = V_cam / V_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.exp(-k * (N_cam * d).sum(dim=-1).abs())


def silhouette_frame_loss(
    uv: torch.Tensor,
    rw: torch.Tensor,
    sil: dict,
    overhang_weight: float = 1.5,
) -> tuple[torch.Tensor, float, float]:
    """Symetrický diferencovatelný loss siluety pro 1 snímek.

    Vrací `(total_loss, mean_edge_err_px, mean_overhang_px)`:
      - `kontura_am`: okrajové vrcholy meshe na hranici obrysu (`|SDT|`)
      - `kontura_ma`: body obrysu k nejbližšímu okrajovému vrcholu
      - `precniva`: přesah vrcholů mimo masku (`relu(SDT)`, vážený `overhang_weight`)
      - `nedoplni`: nedoplněné vnitřní body masky
      - `rezy`: 32 vodorovných řezů levého a pravého okraje
    """
    dev = uv.device
    sdt = torch.as_tensor(sil["sdt"], dtype=torch.float32, device=dev)
    hp = float(sil["hp"])
    s_px = _sample_sdt(sdt, uv)
    s = s_px / hp

    w = rw / rw.sum().clamp(min=1e-6)
    kontura_am = (w * s.abs()).sum()

    E = torch.as_tensor(sil["edge"], dtype=torch.float32, device=dev)
    if len(E) > 0:
        d = torch.cdist(E, uv) / hp
        kontura_ma = (d - 2.0 * torch.log(rw[None] + 1e-6) * 0.01).amin(dim=1).mean()
    else:
        kontura_ma = torch.tensor(0.0, device=dev)

    precniva = torch.relu(s).mean()

    I_ = torch.as_tensor(sil["inner"], dtype=torch.float32, device=dev)
    if len(I_) > 0:
        nedoplni = torch.relu(torch.cdist(I_, uv).amin(dim=1) / hp - 0.01).mean()
    else:
        nedoplni = torch.tensor(0.0, device=dev)

    lr = torch.as_tensor(sil["lr"], dtype=torch.float32, device=dev)
    yk = (uv[:, 1] - float(sil["y0"])) / hp * N_SIL_SLICES
    rezy_list = []
    for k in range(N_SIL_SLICES):
        if torch.isnan(lr[k, 0]):
            continue
        mb = torch.sigmoid((yk - k) * 8.0) * torch.sigmoid((k + 1.0 - yk) * 8.0)
        if mb.sum() < 1.0:
            rezy_list.append(torch.tensor(0.25, device=dev))
            continue
        x = uv[:, 0]
        lo = -torch.logsumexp(-x / 2.0 + torch.log(mb + 1e-9), dim=0) * 2.0
        hi = torch.logsumexp(x / 2.0 + torch.log(mb + 1e-9), dim=0) * 2.0
        rezy_list.append(((lo - lr[k, 0]).abs() + (hi - lr[k, 1]).abs()) / (2.0 * hp))
    rezy = torch.stack(rezy_list).mean() if rezy_list else torch.tensor(0.0, device=dev)

    loss = kontura_am + kontura_ma + float(overhang_weight) * precniva + nedoplni + rezy
    edge_err_px = float((w * s_px.abs()).sum().detach().cpu())
    overhang_px = float(torch.relu(s_px).mean().detach().cpu())
    return loss, edge_err_px, overhang_px


def _lookup_frame_item(container, t_idx: int, frame_num: int):
    if container is None:
        return None
    if isinstance(container, dict):
        if frame_num in container:
            return container[frame_num]
        if t_idx in container:
            return container[t_idx]
        return None
    if 0 <= t_idx < len(container):
        return container[t_idx]
    return None


def fit_body_shape_to_silhouette(
    mesh: Mesh,
    clip,
    cam_fx: np.ndarray | float,
    cam_fy: np.ndarray | float,
    cam_cx: np.ndarray | float,
    cam_cy: np.ndarray | float,
    masks=None,
    splines=None,
    R_cw: np.ndarray | None = None,
    t_cw: np.ndarray | None = None,
    mask_scale: float = 1.0,
    image_size: tuple[int, int] | None = None,
    bone_init: np.ndarray | None = None,
    girth_init: np.ndarray | None = None,
    fit_bone: bool = True,
    fit_girth: bool = True,
    steps: int = 35,
    n_frames: int = 8,
    lr_girth: float = 0.04,
    lr_bone: float = 0.015,
    overhang_weight: float = 1.5,
    update_clip_meta: bool = True,
) -> BodyShapeFit:
    """Doladí tvar těla (`bone` (12,) + `girth` (9,)) na DQS meshi proti přesnému obrysu (maska / spline).

    Parametry:
      - `mesh`: instance `Mesh` (např. `Mesh.from_rig("base_rig.npz", coarse=True)`).
      - `clip`: `MotionClip` s `q`, `root_pos`, `root_rot`, `height`, `frames`.
      - `cam_fx, cam_fy, cam_cx, cam_cy`: kamerové parametry (skalár nebo pole délky `clip.T`).
      - `masks`: `dict[frame_or_t, (H,W)]` nebo sekvence masek (např. modrý `rembg`).
      - `splines`: volitelně `dict[frame_or_t, (K,2)]` nebo sekvence obrysových splinů (zelený obrys z pozadí).
      - `R_cw, t_cw`: volitelně `(T, 3, 3)` a `(T, 3)` transformace svět -> kamera (výchozí `diag([-1,-1,1]), 0`).
      - `mask_scale`: měřítko souřadnic masky/spline vůči `cam_fx/cx/cy`.

    Vrací `BodyShapeFit` s optimalizovanými `bone`, `girth` a metrikami před/po.
    """
    T = int(clip.T)
    b0 = np.ones(len(FN.BONES), dtype=np.float32) if bone_init is None else np.asarray(bone_init, np.float32).reshape(-1)
    g0 = np.ones(len(FN.BODY), dtype=np.float32) if girth_init is None else np.asarray(girth_init, np.float32).reshape(-1)

    valid: list[tuple[int, np.ndarray | None, np.ndarray | None]] = []
    for t in range(T):
        fnum = int(clip.frames[t])
        m = _lookup_frame_item(masks, t, fnum)
        sp = _lookup_frame_item(splines, t, fnum)
        has_m = m is not None and np.asarray(m).any()
        has_sp = sp is not None and len(np.asarray(sp).reshape(-1, 2)) >= 3
        if has_m or has_sp:
            valid.append((t, m if has_m else None, sp if has_sp else None))

    if not valid or steps <= 0 or (not fit_bone and not fit_girth):
        return BodyShapeFit(b0.copy(), g0.copy(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    pick_idx = sorted({int(x) for x in np.linspace(0, len(valid) - 1, min(int(n_frames), len(valid)))})
    chosen = [valid[i] for i in pick_idx]
    t_sel = [c[0] for c in chosen]
    n = len(t_sel)
    sils = [prepare_silhouette(mask=c[1], spline=c[2], image_size=image_size) for c in chosen]

    dev = mesh.V0.device
    qt = torch.as_tensor(np.asarray(clip.q[t_sel], np.float32), device=dev)
    rpt = torch.as_tensor(np.asarray(clip.root_pos[t_sel], np.float32), device=dev)
    rr_mat = Rotation.from_rotvec(np.asarray(clip.root_rot[t_sel], float)).as_matrix().astype(np.float32)
    rrt = torch.as_tensor(rr_mat, device=dev)
    Ht = torch.full((n,), float(clip.height), dtype=torch.float32, device=dev)

    def _cam_arr(val) -> torch.Tensor:
        a = np.asarray(val, np.float32)
        if a.ndim == 0:
            a = np.full((n,), float(a), dtype=np.float32)
        else:
            a = a[t_sel]
        return torch.as_tensor(a * float(mask_scale), dtype=torch.float32, device=dev)[:, None]

    fx_t, fy_t = _cam_arr(cam_fx), _cam_arr(cam_fy)
    cx_t, cy_t = _cam_arr(cam_cx), _cam_arr(cam_cy)

    if R_cw is not None and t_cw is not None:
        R_cw_arr = np.asarray(R_cw, np.float32)
        t_cw_arr = np.asarray(t_cw, np.float32)
        R_cw_t = torch.as_tensor(R_cw_arr[t_sel] if R_cw_arr.ndim == 3 else np.broadcast_to(R_cw_arr, (n, 3, 3)).copy(), device=dev)
        t_cw_t = torch.as_tensor(t_cw_arr[t_sel] if t_cw_arr.ndim == 2 else np.broadcast_to(t_cw_arr, (n, 3)).copy(), device=dev)
    else:
        R_cw_t = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=dev))[None].expand(n, 3, 3)
        t_cw_t = torch.zeros((n, 3), dtype=torch.float32, device=dev)

    # Anatomické meze: krk/hlava/paže ±15 %, trup/nohy 0.72–1.32, délky kostí ±12 %
    tight = {"krk", "hlava", "nadloktí", "předloktí"}
    lo_g = torch.tensor([math.log(0.85 if nm in tight else 0.72) for nm in FN.BODY], dtype=torch.float32, device=dev)
    hi_g = torch.tensor([math.log(1.15 if nm in tight else 1.32) for nm in FN.BODY], dtype=torch.float32, device=dev)
    lo_b = torch.full((len(FN.BONES),), math.log(0.88), dtype=torch.float32, device=dev)
    hi_b = torch.full((len(FN.BONES),), math.log(1.12), dtype=torch.float32, device=dev)

    log_g0 = torch.log(torch.as_tensor(g0, dtype=torch.float32, device=dev).clamp(0.72, 1.32)).clamp(lo_g, hi_g)
    log_b0 = torch.log(torch.as_tensor(b0, dtype=torch.float32, device=dev).clamp(0.88, 1.12)).clamp(lo_b, hi_b)
    log_g = log_g0.clone().detach().requires_grad_(bool(fit_girth))
    log_b = log_b0.clone().detach().requires_grad_(bool(fit_bone))

    params = []
    if fit_girth:
        params.append({"params": [log_g], "lr": float(lr_girth)})
    if fit_bone:
        params.append({"params": [log_b], "lr": float(lr_bone)})
    opt = torch.optim.Adam(params)

    def _eval_once():
        gir = torch.exp(log_g.clamp(lo_g, hi_g))
        bon = torch.exp(log_b.clamp(lo_b, hi_b))
        V = mesh.vertices(rrt, rpt, qt, Ht, bon[None].expand(n, -1), gir[None].expand(n, -1))
        Nrm = mesh.normals(V)
        V_cam = torch.einsum("nij,nvj->nvi", R_cw_t, V) + t_cw_t[:, None, :]
        N_cam = torch.einsum("nij,nvj->nvi", R_cw_t, Nrm)
        z = V_cam[..., 2].clamp(min=0.05)
        uv = torch.stack([fx_t * V_cam[..., 0] / z + cx_t, fy_t * V_cam[..., 1] / z + cy_t], dim=-1)
        ls, e_px, o_px = [], [], []
        for j in range(n):
            rw = rim_weight(V_cam[j], N_cam[j])
            l_j, ej, oj = silhouette_frame_loss(uv[j], rw, sils[j], overhang_weight=overhang_weight)
            ls.append(l_j)
            e_px.append(ej)
            o_px.append(oj)
        reg = 0.12 * (log_g - log_g0).pow(2).mean() + 0.35 * (log_b - log_b0).pow(2).mean()
        return torch.stack(ls).mean() + reg, float(np.mean(e_px)), float(np.mean(o_px))

    with torch.no_grad():
        l0, e0, o0 = _eval_once()
        loss_before = float(l0.cpu())

    for st in range(int(steps)):
        sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, int(steps) - 1)))
        for pg in opt.param_groups:
            base = float(lr_girth) if pg["params"][0] is log_g else float(lr_bone)
            pg["lr"] = base * sc
        loss, _, _ = _eval_once()
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        l1, e1, o1 = _eval_once()
        loss_after = float(l1.cpu())
        bone_out = torch.exp(log_b.clamp(lo_b, hi_b)).cpu().numpy().astype(np.float32)
        girth_out = torch.exp(log_g.clamp(lo_g, hi_g)).cpu().numpy().astype(np.float32)

    if update_clip_meta and hasattr(clip, "meta") and isinstance(clip.meta, dict):
        clip.meta["body_shape"] = {
            "bone": [round(float(x), 4) for x in bone_out],
            "girth": [round(float(x), 4) for x in girth_out],
            "edge_err_px_before": round(e0, 2),
            "edge_err_px_after": round(e1, 2),
            "overhang_px_before": round(o0, 2),
            "overhang_px_after": round(o1, 2),
        }

    return BodyShapeFit(
        bone=bone_out,
        girth=girth_out,
        loss_before=loss_before,
        loss_after=loss_after,
        edge_err_px_before=e0,
        edge_err_px_after=e1,
        overhang_px_before=o0,
        overhang_px_after=o1,
        n_frames_used=n,
    )
