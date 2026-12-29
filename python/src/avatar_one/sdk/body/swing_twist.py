"""Procedural differentiable limb swing-twist skinning refinement for `Mesh` (inspired by Google GNM).

Splits canonical limb segments into axial twist stations along each rest bone axis (`P0_parent -> P0_child`)
so proximal self-twist (shoulder/hip internal rotation, elbow pronation) and distal child twist (wrist/ankle)
distribute smoothly along the limb shaft instead of collapsing volume at joints ("candy-wrapper"), while
staying exact at rest pose (`q = q_rest`) and under pure bending.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

DEFAULT_LIMB_TWIST_PAIRS: tuple[tuple[str, str], ...] = (
    ("upperarm_l", "forearm_l"),
    ("forearm_l", "hand_l"),
    ("upperarm_r", "forearm_r"),
    ("forearm_r", "hand_r"),
    ("thigh_l", "shank_l"),
    ("shank_l", "foot_l"),
    ("thigh_r", "shank_r"),
    ("shank_r", "foot_r"),
)

_SEG_ALIASES: dict[str, tuple[str, ...]] = {
    "upperarm_l": ("upperarm_l", "upper_arm_l"),
    "upperarm_r": ("upperarm_r", "upper_arm_r"),
    "forearm_l": ("forearm_l", "lower_arm_l"),
    "forearm_r": ("forearm_r", "lower_arm_r"),
    "shank_l": ("shank_l", "lower_leg_l", "shin_l"),
    "shank_r": ("shank_r", "lower_leg_r", "shin_r"),
}

DEFAULT_TWIST_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 3, 3)` rotation matrices to unit quaternions `(..., 4)` `(w, x, y, z)`."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    w = torch.sqrt((1.0 + m00 + m11 + m22).clamp(min=1e-12)) * 0.5
    x = torch.copysign(torch.sqrt((1.0 + m00 - m11 - m22).clamp(min=1e-12)) * 0.5, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(torch.sqrt((1.0 - m00 + m11 - m22).clamp(min=1e-12)) * 0.5, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(torch.sqrt((1.0 - m00 - m11 + m22).clamp(min=1e-12)) * 0.5, R[..., 1, 0] - R[..., 0, 1])
    q = torch.stack([w, x, y, z], -1)
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of `(..., 4)` quaternions `(w, x, y, z)`."""
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def _dqs_from_quats(V: torch.Tensor, W: torch.Tensor, q0: torch.Tensor, t: torch.Tensor, dom: torch.Tensor) -> torch.Tensor:
    """Differentiable dual-quaternion skinning directly from `(q0, t)` avoiding matrix re-extraction."""
    qe = 0.5 * _qmul(torch.cat([torch.zeros_like(t[..., :1]), t], -1), q0)
    sign = torch.sign((q0[:, dom][:, :, None] * q0[:, None]).sum(-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    Ws = W[None] * sign
    b0, be = Ws @ q0, Ws @ qe
    n = b0.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    b0, be = b0 / n, be / n
    w, v, we, ve = b0[..., :1], b0[..., 1:], be[..., :1], be[..., 1:]
    rot = V + 2.0 * torch.cross(v, torch.cross(v, V, dim=-1) + w * V, dim=-1)
    return rot + 2.0 * (w * ve - we * v + torch.cross(v, ve, dim=-1))


def extract_axial_twist(M: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Extract signed swing-twist angle `tau in [-pi, pi]` around `axis` from rotation matrix `M`.

    Decomposes `M = R_swing @ R_twist(axis, tau)` via closed-form minimal-swing transport of an
    orthonormal tangent frame `(e1, e2) perp axis` (smooth and gradient-safe at `M = I` and `+-pi`).
    """
    a = (axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-8)).expand(M.shape[:-1])
    ex, ey = torch.zeros_like(a), torch.zeros_like(a)
    ex[..., 0], ey[..., 1] = 1.0, 1.0
    ref = torch.where((a[..., 0].abs() < 0.9)[..., None], ex, ey)
    e1 = torch.cross(ref, a, dim=-1)
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    e2 = torch.cross(a, e1, dim=-1)

    b = (M @ a[..., None])[..., 0]
    c, b1, b2 = (a * b).sum(dim=-1), (b * e1).sum(dim=-1), (b * e2).sum(dim=-1)
    inv = 1.0 / (1.0 + c).clamp(min=1e-6)
    s1 = (1.0 - b1 * b1 * inv)[..., None] * e1 - (b1 * b2 * inv)[..., None] * e2 - b1[..., None] * a
    s2 = -(b1 * b2 * inv)[..., None] * e1 + (1.0 - b2 * b2 * inv)[..., None] * e2 - b2[..., None] * a

    m1, m2 = (M @ e1[..., None])[..., 0], (M @ e2[..., None])[..., 0]
    cos_t = 0.5 * ((s1 * m1).sum(dim=-1) + (s2 * m2).sum(dim=-1))
    sin_t = 0.5 * ((s2 * m1).sum(dim=-1) - (s1 * m2).sum(dim=-1))
    safe_cos = torch.where((sin_t.abs() + cos_t.abs()) < 1e-12, torch.ones_like(cos_t), cos_t)
    return torch.atan2(sin_t, safe_cos)


@dataclass
class SwingTwistRig:
    """Precomputed axial coordinates `u in [0, 1]` and partition-of-unity twist station weights."""

    limb_names: tuple[str, ...]
    limb_seg_idx: torch.Tensor      # (L,) int64
    limb_parent_idx: torch.Tensor   # (L,) int64
    limb_child_idx: torch.Tensor    # (L,) int64
    has_parent: torch.Tensor        # (L,) bool
    use_child_twist: torch.Tensor   # (L,) bool
    non_limb_idx: torch.Tensor      # (S_other,) int64
    limb_axes: torch.Tensor         # (L, 3) float unit rest bone axes
    fractions: torch.Tensor         # (K,) float twist station fractions in [0, 1]
    axial_u: torch.Tensor           # (n, L) float per-vertex u in [0, 1]
    W_ext: torch.Tensor             # (n, S_other + L*K) float expanded skin weights
    dom_ext: torch.Tensor           # (n,) int64 dominant expanded joint
    falloff: str = "linear"

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "SwingTwistRig":
        dt = dtype or self.W_ext.dtype
        if self.W_ext.device == torch.device(device) and self.W_ext.dtype == dt:
            return self
        return SwingTwistRig(
            self.limb_names,
            self.limb_seg_idx.to(device=device),
            self.limb_parent_idx.to(device=device),
            self.limb_child_idx.to(device=device),
            self.has_parent.to(device=device),
            self.use_child_twist.to(device=device),
            self.non_limb_idx.to(device=device),
            self.limb_axes.to(device=device, dtype=dt),
            self.fractions.to(device=device, dtype=dt),
            self.axial_u.to(device=device, dtype=dt),
            self.W_ext.to(device=device, dtype=dt),
            self.dom_ext.to(device=device),
            self.falloff,
        )


def _resolve_seg_idx(name: str, name_to_idx: dict[str, int]) -> int | None:
    for cand in (name, *_SEG_ALIASES.get(name, ())):
        if cand in name_to_idx:
            return name_to_idx[cand]
    return None


def build_swing_twist_rig(
    V0: torch.Tensor,
    W: torch.Tensor,
    P0_rest: torch.Tensor,
    seg_names: Sequence[str],
    parent: Sequence[int],
    *,
    limb_pairs: Sequence[tuple[str, str]] = DEFAULT_LIMB_TWIST_PAIRS,
    fractions: Sequence[float] = DEFAULT_TWIST_FRACTIONS,
    falloff: str = "linear",
) -> SwingTwistRig:
    """Precompute axial coordinates `u in [0, 1]` and partition-of-unity twist weights on rest geometry."""
    if falloff not in ("linear", "smoothstep"):
        raise ValueError(f"falloff must be 'linear' or 'smoothstep', got {falloff!r}")
    if len(fractions) < 2:
        raise ValueError("fractions must have at least 2 stations spanning [0, 1]")

    dev, dt = V0.device, V0.dtype
    n_verts, n_segs = int(V0.shape[0]), len(seg_names)
    name_to_idx = {nm: i for i, nm in enumerate(seg_names)}
    frac_t = torch.tensor(list(fractions), device=dev, dtype=dt)
    K = int(frac_t.shape[0])

    resolved: list[tuple[str, int, int, int]] = []
    seen: set[int] = set()
    for seg_nm, child_nm in limb_pairs:
        si, ci = _resolve_seg_idx(seg_nm, name_to_idx), _resolve_seg_idx(child_nm, name_to_idx)
        if si is None or ci is None or si in seen or float((P0_rest[ci] - P0_rest[si]).norm()) < 1e-6:
            continue
        seen.add(si)
        resolved.append((seg_names[si], si, int(parent[si]), ci))

    non_limb = [i for i in range(n_segs) if i not in seen]
    non_limb_t = torch.tensor(non_limb, device=dev, dtype=torch.long)

    limb_axes_list: list[torch.Tensor] = []
    axial_u_list: list[torch.Tensor] = []
    station_cols: list[torch.Tensor] = []
    for _, si, _, ci in resolved:
        d = P0_rest[ci] - P0_rest[si]
        L = d.norm().clamp(min=1e-6)
        axis = d / L
        u = (((V0 - P0_rest[si]) * axis).sum(dim=-1) / L).clamp(0.0, 1.0)
        f = (u * u * (3.0 - 2.0 * u)) if falloff == "smoothstep" else u
        idx_hi = torch.searchsorted(frac_t, f, right=True).clamp(1, K - 1)
        idx_lo = idx_hi - 1
        alpha = ((f - frac_t[idx_lo]) / (frac_t[idx_hi] - frac_t[idx_lo]).clamp(min=1e-8)).clamp(0.0, 1.0)
        phi = torch.zeros((n_verts, K), device=dev, dtype=dt)
        phi.scatter_add_(1, idx_lo[:, None], (1.0 - alpha)[:, None])
        phi.scatter_add_(1, idx_hi[:, None], alpha[:, None])
        limb_axes_list.append(axis)
        axial_u_list.append(u)
        station_cols.append(W[:, si : si + 1] * phi)

    base_cols = W[:, non_limb_t] if non_limb else torch.empty((n_verts, 0), device=dev, dtype=dt)
    W_ext = torch.cat([base_cols, *station_cols], dim=1) if resolved else W.clone()
    return SwingTwistRig(
        limb_names=tuple(r[0] for r in resolved),
        limb_seg_idx=torch.tensor([r[1] for r in resolved], device=dev, dtype=torch.long),
        limb_parent_idx=torch.tensor([max(r[2], 0) for r in resolved], device=dev, dtype=torch.long),
        limb_child_idx=torch.tensor([r[3] for r in resolved], device=dev, dtype=torch.long),
        has_parent=torch.tensor([r[2] >= 0 for r in resolved], device=dev, dtype=torch.bool),
        use_child_twist=torch.tensor([r[3] not in seen for r in resolved], device=dev, dtype=torch.bool),
        non_limb_idx=non_limb_t,
        limb_axes=torch.stack(limb_axes_list, dim=0) if resolved else torch.empty((0, 3), device=dev, dtype=dt),
        fractions=frac_t,
        axial_u=torch.stack(axial_u_list, dim=1) if resolved else torch.empty((n_verts, 0), device=dev, dtype=dt),
        W_ext=W_ext,
        dom_ext=W_ext.argmax(dim=1),
        falloff=falloff,
    )


def compute_limb_twists(rig: SwingTwistRig, Rg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(tau_self, tau_child)` axial twist angles `(N, L)` in radians for each limb segment."""
    r = rig.to(device=Rg.device, dtype=Rg.dtype)
    if not r.limb_names:
        empty = torch.empty((Rg.shape[0], 0), device=Rg.device, dtype=Rg.dtype)
        return empty, empty
    Rg_p, Rg_s, Rg_c = Rg[:, r.limb_parent_idx], Rg[:, r.limb_seg_idx], Rg[:, r.limb_child_idx]
    axes = r.limb_axes[None]
    tau_self = extract_axial_twist(Rg_p.transpose(-1, -2) @ Rg_s, axes) * r.has_parent[None].to(Rg.dtype)
    tau_child = extract_axial_twist(Rg_s.transpose(-1, -2) @ Rg_c, axes) * r.use_child_twist[None].to(Rg.dtype)
    return tau_self, tau_child


def swing_twist_dqs(
    V: torch.Tensor,
    rig: SwingTwistRig,
    Rg: torch.Tensor,
    tg: torch.Tensor,
    P0: torch.Tensor,
) -> torch.Tensor:
    """Apply differentiable procedural limb swing-twist DQS skinning to rest vertices `V (N, n, 3)`."""
    r = rig.to(device=V.device, dtype=V.dtype)
    q0_base = _mat_to_quat(Rg)
    if not r.limb_names:
        return _dqs_from_quats(V, r.W_ext, q0_base, tg, r.dom_ext)

    N = int(Rg.shape[0])
    tau_self, tau_child = compute_limb_twists(r, Rg)
    fr = r.fractions[None, None, :]
    half = 0.5 * ((fr - 1.0) * tau_self[..., None] + fr * tau_child[..., None])
    qw, qv = torch.cos(half)[..., None], torch.sin(half)[..., None] * r.limb_axes[None, :, None, :]
    q_tw = torch.cat([qw, qv], dim=-1)

    q_limb = _qmul(q0_base[:, r.limb_seg_idx][:, :, None, :].expand_as(q_tw), q_tw)
    p0_s = P0[:, r.limb_seg_idx][:, :, None, :]
    dp0 = 2.0 * torch.cross(qv, torch.cross(qv, p0_s, dim=-1) + qw * p0_s, dim=-1)
    t_limb = tg[:, r.limb_seg_idx][:, :, None, :] - (Rg[:, r.limb_seg_idx][:, :, None, :, :] @ dp0[..., None])[..., 0]

    q0_ext = torch.cat([q0_base[:, r.non_limb_idx], q_limb.reshape(N, -1, 4)], dim=1)
    tg_ext = torch.cat([tg[:, r.non_limb_idx], t_limb.reshape(N, -1, 3)], dim=1)
    return _dqs_from_quats(V, r.W_ext, q0_ext, tg_ext, r.dom_ext)


__all__ = [
    "DEFAULT_LIMB_TWIST_PAIRS",
    "DEFAULT_TWIST_FRACTIONS",
    "SwingTwistRig",
    "build_swing_twist_rig",
    "compute_limb_twists",
    "extract_axial_twist",
    "swing_twist_dqs",
]
