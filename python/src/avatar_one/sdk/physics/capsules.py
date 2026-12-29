"""Geometrie anatomických kapslí těla a self-collision ztráty (NumPy i diferencovatelný PyTorch)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# Anatomické kapsle těla: (název, bod_A (str nebo dvojice pro střed), bod_B, poloměr jako zlomek výšky postavy)
CAPSULE_SPECS: tuple[tuple[str, str | tuple[str, str], str | tuple[str, str], float], ...] = (
    ("torso", ("hip_l", "hip_r"), ("shoulder_l", "shoulder_r"), 0.074),
    ("head", "neck", "head_top", 0.056),
    ("upper_arm_l", "shoulder_l", "elbow_l", 0.029),
    ("forearm_l", "elbow_l", "wrist_l", 0.024),
    ("hand_l", "wrist_l", "hand_tip_l", 0.018),
    ("upper_arm_r", "shoulder_r", "elbow_r", 0.029),
    ("forearm_r", "elbow_r", "wrist_r", 0.024),
    ("hand_r", "wrist_r", "hand_tip_r", 0.018),
    ("thigh_l", "hip_l", "knee_l", 0.044),
    ("shin_l", "knee_l", "ankle_l", 0.032),
    ("thigh_r", "hip_r", "knee_r", 0.044),
    ("shin_r", "knee_r", "ankle_r", 0.032),
)

# Nesousedící páry kapslí, u kterých je průnik fyzikálně zakázán
COLLISION_PAIRS: tuple[tuple[str, str], ...] = (
    # Předloktí vs trup, hlava, stehna, bérce a druhá paže
    ("forearm_l", "torso"),
    ("forearm_l", "head"),
    ("forearm_l", "thigh_l"),
    ("forearm_l", "thigh_r"),
    ("forearm_l", "shin_l"),
    ("forearm_l", "shin_r"),
    ("forearm_l", "forearm_r"),
    ("forearm_l", "upper_arm_r"),
    ("forearm_r", "torso"),
    ("forearm_r", "head"),
    ("forearm_r", "thigh_l"),
    ("forearm_r", "thigh_r"),
    ("forearm_r", "shin_l"),
    ("forearm_r", "shin_r"),
    ("forearm_r", "upper_arm_l"),
    # Nadloktí vs trup a stehna
    ("upper_arm_l", "torso"),
    ("upper_arm_l", "thigh_l"),
    ("upper_arm_l", "thigh_r"),
    ("upper_arm_r", "torso"),
    ("upper_arm_r", "thigh_l"),
    ("upper_arm_r", "thigh_r"),
    # Ruce vs trup/pánev, stehna a druhá ruka
    ("hand_l", "torso"),
    ("hand_r", "torso"),
    ("hand_l", "thigh_l"),
    ("hand_l", "thigh_r"),
    ("hand_r", "thigh_l"),
    ("hand_r", "thigh_r"),
    ("hand_l", "hand_r"),
    # Nohy mezi sebou (protínání stehen a bérců při chůzi z profilu!)
    ("thigh_l", "thigh_r"),
    ("thigh_l", "shin_r"),
    ("thigh_r", "shin_l"),
    ("shin_l", "shin_r"),
)

# Měkká tolerance (m) pro páry těsně u sebe v přirozeném svěšeném postoji (brání efektu "zombie arms")
_PAIR_TOLERANCE_M: dict[tuple[str, str], float] = {
    ("upper_arm_l", "torso"): 0.035,
    ("upper_arm_r", "torso"): 0.035,
    ("forearm_l", "torso"): 0.015,
    ("forearm_r", "torso"): 0.015,
    ("forearm_l", "thigh_l"): 0.023,
    ("forearm_r", "thigh_r"): 0.023,
    ("hand_l", "torso"): 0.015,
    ("hand_r", "torso"): 0.015,
    ("hand_l", "thigh_l"): 0.024,
    ("hand_r", "thigh_r"): 0.024,
    ("thigh_l", "thigh_r"): 0.018,
}


def _pair_tol_m(pair_name: str) -> float:
    parts = pair_name.split("<->")
    if len(parts) != 2:
        return 0.0
    a, b = parts[0], parts[1]
    return float(_PAIR_TOLERANCE_M.get((a, b), _PAIR_TOLERANCE_M.get((b, a), 0.0)))


def _resolve_endpoint(spec: str | tuple[str, str], kix: dict[str, int]) -> tuple[int, int] | None:
    if isinstance(spec, tuple):
        if spec[0] in kix and spec[1] in kix:
            return (kix[spec[0]], kix[spec[1]])
        return None
    if spec in kix:
        i = kix[spec]
        return (i, i)
    return None


def _resolve_capsule_indices(
    kp_names: Sequence[str], height: float
) -> tuple[list[tuple[tuple[int, int], tuple[int, int], float]], list[tuple[int, int, str]]]:
    kix = {name: i for i, name in enumerate(kp_names)}
    cap_map: dict[str, int] = {}
    caps: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    for cname, ka, kb, r_frac in CAPSULE_SPECS:
        ea = _resolve_endpoint(ka, kix)
        eb = _resolve_endpoint(kb, kix)
        if ea is not None and eb is not None:
            cap_map[cname] = len(caps)
            caps.append((ea, eb, float(r_frac) * float(height)))
    pairs: list[tuple[int, int, str]] = []
    for c1, c2 in COLLISION_PAIRS:
        if c1 in cap_map and c2 in cap_map:
            pairs.append((cap_map[c1], cap_map[c2], f"{c1}<->{c2}"))
    return caps, pairs


def _ep_np(kp: np.ndarray, ep: tuple[int, int]) -> np.ndarray:
    return kp[:, ep[0], :] if ep[0] == ep[1] else 0.5 * (kp[:, ep[0], :] + kp[:, ep[1], :])


def _ep_torch(kp: "torch.Tensor", ep: tuple[int, int]) -> "torch.Tensor":
    return kp[..., ep[0], :] if ep[0] == ep[1] else 0.5 * (kp[..., ep[0], :] + kp[..., ep[1], :])


def segment_distance_np(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Přesná Eukleidovská vzdálenost mezi 3D úsečkami (a0, a1) a (b0, b1) vektorizovaně přes libovolný tvar (..., 3)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = np.sum(u * u, axis=-1)
    b = np.sum(u * v, axis=-1)
    c = np.sum(v * v, axis=-1)
    d = np.sum(u * w, axis=-1)
    e = np.sum(v * w, axis=-1)
    D = a * c - b * b

    eps = 1e-8
    sN = np.where(D < eps, 0.0, b * e - c * d)
    sD = np.where(D < eps, 1.0, D)
    tN = np.where(D < eps, e, a * e - b * d)
    tD = np.where(D < eps, c, D)

    # Ořez s do [0, 1]
    neg_s = sN < 0.0
    sN = np.where(neg_s, 0.0, sN)
    tN = np.where(neg_s, e, tN)
    tD = np.where(neg_s, c, tD)

    big_s = sN > sD
    sN = np.where(big_s, sD, sN)
    tN = np.where(big_s, e + b, tN)
    tD = np.where(big_s, c, tD)

    # Ořez t do [0, 1] s přepočtem s
    neg_t = tN < 0.0
    tN = np.where(neg_t, 0.0, tN)
    sN = np.where(neg_t, np.where(-d < 0.0, 0.0, np.where(-d > a, sD, -d)), sN)
    sD = np.where(neg_t, np.where((-d >= 0.0) & (-d <= a), np.maximum(a, eps), sD), sD)

    big_t = tN > tD
    tN = np.where(big_t, tD, tN)
    s_alt = -d + b
    sN = np.where(big_t, np.where(s_alt < 0.0, 0.0, np.where(s_alt > a, sD, s_alt)), sN)
    sD = np.where(big_t, np.where((s_alt >= 0.0) & (s_alt <= a), np.maximum(a, eps), sD), sD)

    sc = np.clip(sN / np.maximum(sD, eps), 0.0, 1.0)
    tc = np.clip(tN / np.maximum(tD, eps), 0.0, 1.0)
    diff = w + sc[..., None] * u - tc[..., None] * v
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 1e-12))


def capsule_self_collision_np(
    kp3d: np.ndarray,
    kp_names: Sequence[str],
    height: float = 1.70,
    margin_m: float = 0.0,
    rest_kp3d: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Vyhodnotí self-collision loss (průniky kapslí končetin a trupu) nad sekvencí `kp3d (T, K, 3)`.

    Vrací `(loss_m2, stats)` se statistikami `max_pen_mm`, `mean_pen_mm`, `collision_frames_pct`, `worst_pair`.
    """
    kp = np.asarray(kp3d, dtype=np.float64)
    if kp.ndim == 2:
        kp = kp[None, :, :]
    T = kp.shape[0]
    caps, pairs = _resolve_capsule_indices(kp_names, height)
    if not pairs or T == 0:
        return 0.0, {"max_pen_mm": 0.0, "mean_pen_mm": 0.0, "collision_frames_pct": 0.0, "worst_pair": "none"}

    # Sestavení párů (T, P, 3)
    a0 = np.stack([_ep_np(kp, caps[i][0]) for i, _, _ in pairs], axis=1)
    a1 = np.stack([_ep_np(kp, caps[i][1]) for i, _, _ in pairs], axis=1)
    b0 = np.stack([_ep_np(kp, caps[j][0]) for _, j, _ in pairs], axis=1)
    b1 = np.stack([_ep_np(kp, caps[j][1]) for _, j, _ in pairs], axis=1)
    r_sum = np.array(
        [max(0.0, caps[i][2] + caps[j][2] + margin_m - _pair_tol_m(name)) for i, j, name in pairs],
        dtype=np.float64,
    )[None, :]

    if rest_kp3d is not None:
        rkp = np.asarray(rest_kp3d, dtype=np.float64)
        if rkp.ndim == 2:
            rkp = rkp[None, :, :]
        ra0 = np.stack([_ep_np(rkp[:1], caps[i][0]) for i, _, _ in pairs], axis=1)
        ra1 = np.stack([_ep_np(rkp[:1], caps[i][1]) for i, _, _ in pairs], axis=1)
        rb0 = np.stack([_ep_np(rkp[:1], caps[j][0]) for _, j, _ in pairs], axis=1)
        rb1 = np.stack([_ep_np(rkp[:1], caps[j][1]) for _, j, _ in pairs], axis=1)
        rest_pen = np.maximum(0.0, r_sum - segment_distance_np(ra0, ra1, rb0, rb1))
        r_sum = np.maximum(0.0, r_sum - rest_pen)

    dist = segment_distance_np(a0, a1, b0, b1)  # (T, P)
    pen = np.maximum(0.0, r_sum - dist)  # metry průniku

    loss = float(np.mean(np.sum(pen * pen, axis=-1)))
    max_pen = float(np.max(pen))
    worst_p = int(np.argmax(np.max(pen, axis=0)))
    coll_frames = float(np.mean(np.max(pen, axis=-1) > 0.002)) * 100.0
    stats = {
        "max_pen_mm": round(max_pen * 1000.0, 2),
        "mean_pen_mm": round(float(np.mean(np.max(pen, axis=-1))) * 1000.0, 2),
        "collision_frames_pct": round(coll_frames, 1),
        "worst_pair": pairs[worst_p][2] if max_pen > 1e-4 else "none",
    }
    return loss, stats


def capsule_self_collision_residuals_np(
    kp3d: np.ndarray,
    kp_names: Sequence[str],
    height: float = 1.70,
    rest_kp3d: np.ndarray | None = None,
) -> np.ndarray:
    """Vektor reziduí průniků `pen (T * P,)` v metrech pro přímé zařazení do `scipy.optimize.least_squares` (`spacetime/1`)."""
    kp = np.asarray(kp3d, dtype=np.float64)
    if kp.ndim == 2:
        kp = kp[None, :, :]
    caps, pairs = _resolve_capsule_indices(kp_names, height)
    if not pairs or kp.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    a0 = np.stack([_ep_np(kp, caps[i][0]) for i, _, _ in pairs], axis=1)
    a1 = np.stack([_ep_np(kp, caps[i][1]) for i, _, _ in pairs], axis=1)
    b0 = np.stack([_ep_np(kp, caps[j][0]) for _, j, _ in pairs], axis=1)
    b1 = np.stack([_ep_np(kp, caps[j][1]) for _, j, _ in pairs], axis=1)
    r_sum = np.array(
        [max(0.0, caps[i][2] + caps[j][2] - _pair_tol_m(name)) for i, j, name in pairs],
        dtype=np.float64,
    )[None, :]
    if rest_kp3d is not None:
        rkp = np.asarray(rest_kp3d, dtype=np.float64)
        if rkp.ndim == 2:
            rkp = rkp[None, :, :]
        ra0 = np.stack([_ep_np(rkp[:1], caps[i][0]) for i, _, _ in pairs], axis=1)
        ra1 = np.stack([_ep_np(rkp[:1], caps[i][1]) for i, _, _ in pairs], axis=1)
        rb0 = np.stack([_ep_np(rkp[:1], caps[j][0]) for _, j, _ in pairs], axis=1)
        rb1 = np.stack([_ep_np(rkp[:1], caps[j][1]) for _, j, _ in pairs], axis=1)
        rest_pen = np.maximum(0.0, r_sum - segment_distance_np(ra0, ra1, rb0, rb1))
        r_sum = np.maximum(0.0, r_sum - rest_pen)
    dist = segment_distance_np(a0, a1, b0, b1)
    return np.maximum(0.0, r_sum - dist).reshape(-1)


def segment_distance_torch(a0: "torch.Tensor", a1: "torch.Tensor", b0: "torch.Tensor", b1: "torch.Tensor") -> "torch.Tensor":
    """Diferencovatelná Eukleidovská vzdálenost mezi 3D úsečkami v PyTorch (tvar `(..., 3)`)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)
    D = a * c - b * b
    eps = 1e-7

    par = D < eps
    sN = torch.where(par, torch.zeros_like(D), b * e - c * d)
    sD = torch.where(par, torch.ones_like(D), D)
    tN = torch.where(par, e, a * e - b * d)
    tD = torch.where(par, c, D)

    neg_s = sN < 0.0
    sN = torch.where(neg_s, torch.zeros_like(sN), sN)
    tN = torch.where(neg_s, e, tN)
    tD = torch.where(neg_s, c, tD)

    big_s = sN > sD
    sN = torch.where(big_s, sD, sN)
    tN = torch.where(big_s, e + b, tN)
    tD = torch.where(big_s, c, tD)

    neg_t = tN < 0.0
    tN = torch.where(neg_t, torch.zeros_like(tN), tN)
    sN = torch.where(neg_t, torch.where(-d < 0.0, torch.zeros_like(sN), torch.where(-d > a, sD, -d)), sN)
    sD = torch.where(neg_t, torch.where((-d >= 0.0) & (-d <= a), a.clamp(min=eps), sD), sD)

    big_t = tN > tD
    tN = torch.where(big_t, tD, tN)
    s_alt = -d + b
    sN = torch.where(big_t, torch.where(s_alt < 0.0, torch.zeros_like(sN), torch.where(s_alt > a, sD, s_alt)), sN)
    sD = torch.where(big_t, torch.where((s_alt >= 0.0) & (s_alt <= a), a.clamp(min=eps), sD), sD)

    sc = (sN / sD.clamp(min=eps)).clamp(0.0, 1.0)
    tc = (tN / tD.clamp(min=eps)).clamp(0.0, 1.0)
    diff = w + sc.unsqueeze(-1) * u - tc.unsqueeze(-1) * v
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)


def capsule_self_collision_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    height: float = 1.70,
    margin_m: float = 0.0,
    rest_kp3d: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Diferencovatelný self-collision loss v PyTorch pro trénování `FitNet` / `MotionControlNet`.

    `kp3d`: tvar `(B, T, K, 3)` nebo `(T, K, 3)`. Vrací skalární loss `mean(sum_p max(0, r_sum - d)^2)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    caps, pairs = _resolve_capsule_indices(kp_names, height)
    if not pairs:
        return kp3d.new_zeros(())
    a0 = torch.stack([_ep_torch(kp3d, caps[i][0]) for i, _, _ in pairs], dim=-2)
    a1 = torch.stack([_ep_torch(kp3d, caps[i][1]) for i, _, _ in pairs], dim=-2)
    b0 = torch.stack([_ep_torch(kp3d, caps[j][0]) for _, j, _ in pairs], dim=-2)
    b1 = torch.stack([_ep_torch(kp3d, caps[j][1]) for _, j, _ in pairs], dim=-2)
    r_sum = kp3d.new_tensor(
        [max(0.0, caps[i][2] + caps[j][2] + margin_m - _pair_tol_m(name)) for i, j, name in pairs]
    )
    if rest_kp3d is not None:
        with torch.no_grad():
            rkp = rest_kp3d if rest_kp3d.ndim >= 3 else rest_kp3d.unsqueeze(0)
            rkp0 = rkp[..., :1, :, :] if rkp.ndim == 4 else rkp[:1]
            ra0 = torch.stack([_ep_torch(rkp0, caps[i][0]) for i, _, _ in pairs], dim=-2)
            ra1 = torch.stack([_ep_torch(rkp0, caps[i][1]) for i, _, _ in pairs], dim=-2)
            rb0 = torch.stack([_ep_torch(rkp0, caps[j][0]) for _, j, _ in pairs], dim=-2)
            rb1 = torch.stack([_ep_torch(rkp0, caps[j][1]) for _, j, _ in pairs], dim=-2)
            rest_pen = torch.relu(r_sum - segment_distance_torch(ra0, ra1, rb0, rb1)).squeeze(0)
            r_sum = torch.clamp(r_sum - rest_pen, min=0.0)
    dist = segment_distance_torch(a0, a1, b0, b1)
    pen = torch.relu(r_sum - dist)
    return (pen * pen).sum(dim=-1).mean()


def arm_torso_lateral_repulsion_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    height: float = 1.70,
    margin_m: float = 0.0,
) -> "torch.Tensor":
    """Směrová (boční) preference pro kolize paže <-> trup.

    Při průniku nadloktí/předloktí do trupu preferuje odsunutí paže laterálně podél osy ramen (abdukce)
    namísto tlačení paže dopředu do `+Z` (flexe ramene/lokte = "zombie arms").
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("shoulder_l", "shoulder_r", "hip_l", "hip_r")
    if any(r not in kix for r in req):
        return kp3d.new_zeros(())
    caps, pairs = _resolve_capsule_indices(kp_names, height)
    arm_pairs = [
        (i, j, name)
        for i, j, name in pairs
        if name in (
            "upper_arm_l<->torso",
            "forearm_l<->torso",
            "upper_arm_r<->torso",
            "forearm_r<->torso",
            "forearm_l<->thigh_l",
            "forearm_r<->thigh_r",
            "hand_l<->torso",
            "hand_r<->torso",
            "hand_l<->thigh_l",
            "hand_r<->thigh_r",
        )
    ]
    if not arm_pairs:
        return kp3d.new_zeros(())

    sh_l = kp3d[..., kix["shoulder_l"], :]
    sh_r = kp3d[..., kix["shoulder_r"], :]
    sh_mid = 0.5 * (sh_l + sh_r)
    hip_mid = 0.5 * (kp3d[..., kix["hip_l"], :] + kp3d[..., kix["hip_r"], :])

    lat = sh_l - sh_r
    lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # +X (doleva)
    up = sh_mid - hip_mid
    up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-6)     # +Y (nahoru)
    fwd = torch.cross(lat, up, dim=-1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # +Z (dopředu)

    total = kp3d.new_zeros(())
    for i, j, name in arm_pairs:
        a0, a1 = _ep_torch(kp3d, caps[i][0]), _ep_torch(kp3d, caps[i][1])
        b0, b1 = _ep_torch(kp3d, caps[j][0]), _ep_torch(kp3d, caps[j][1])
        r_eff = max(0.0, caps[i][2] + caps[j][2] + margin_m - _pair_tol_m(name))
        dist = segment_distance_torch(a0, a1, b0, b1)
        pen = torch.relu(r_eff - dist)
        gate = (pen.detach() / 0.02).clamp(0.0, 1.0)

        is_left = "_l<->" in name
        side_sign = 1.0 if is_left else -1.0
        sh_side = sh_l if is_left else sh_r
        arm_mid = 0.5 * (a0 + a1)
        torso_mid = 0.5 * (b0 + b1)

        lat_dist = ((arm_mid - torso_mid) * (side_sign * lat)).sum(dim=-1)
        target_lat = r_eff + 0.015
        lat_def = torch.relu(target_lat - lat_dist)

        arm_fwd = ((arm_mid - sh_side) * fwd).sum(dim=-1)
        fwd_pen = torch.relu(arm_fwd - 0.03)

        total = total + (gate * (lat_def * lat_def + 0.5 * fwd_pen * fwd_pen)).mean()
    return total


__all__ = [
    "CAPSULE_SPECS",
    "COLLISION_PAIRS",
    "_PAIR_TOLERANCE_M",
    "_ep_np",
    "_ep_torch",
    "_pair_tol_m",
    "_resolve_capsule_indices",
    "_resolve_endpoint",
    "arm_torso_lateral_repulsion_torch",
    "capsule_self_collision_np",
    "capsule_self_collision_residuals_np",
    "capsule_self_collision_torch",
    "segment_distance_np",
    "segment_distance_torch",
]
