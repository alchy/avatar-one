"""Fyzikální ztrátové funkce pro fitování pohybu i učení neurálního generátoru pohybu.

Obsahuje dvě klíčové komponenty (v NumPy pro `spacetime/1` i diferencovatelně v PyTorch pro `sdk.nn`):
1. **Self-Collision Loss (`capsule_self_collision_*`)**:
   Všechny nesousedící páry kapslí těla (trup, hrudník, hlava, paže, předloktí, stehna, bérce) se nesmí
   protínat — jakýkoli průnik `pen = max(0, r_i + r_j - d(seg_i, seg_j))` vstupuje do lossu.
2. **Mapa chůze / Footprint Loss (`footprint_map_loss_*`)**:
   Sleduje místa došlapu levého a pravého chodidla v čase na podlaze `(X, Z)`:
   - prokluz opěrného chodidla během stoje (`slip_mm`),
   - nelinearitu / chaotičnost mapy kroků (2. diference středů kroků `linearity_mm`),
   - křížení levé a pravé nohy přes osu chůze (`crossing_mm`),
   - pravidelnost délky kroků (`stride_var_mm`).
"""

from __future__ import annotations

from dataclasses import dataclass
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
    ("upper_arm_r", "shoulder_r", "elbow_r", 0.029),
    ("forearm_r", "elbow_r", "wrist_r", 0.024),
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
    ("forearm_l", "torso"): 0.030,
    ("forearm_r", "torso"): 0.030,
    ("forearm_l", "thigh_l"): 0.020,
    ("forearm_r", "thigh_r"): 0.020,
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


def extract_footprints_and_loss_np(
    kp3d: np.ndarray,
    kp_names: Sequence[str],
    contact_feet: np.ndarray | None = None,
    fps: float = 30.0,
    horiz_axes: tuple[int, int] = (0, 2),
    up_axis: int = 1,
) -> tuple[float, list[dict], dict]:
    """Vypočte **Mapu chůze (stopy došlapu L/R chodidel)** a kvantitativní `footprint_map_loss`.

    Chaotičnost a nelinearita mapy stop je přímý indikátor špatného fitu:
      - `slip_mm`: průměrný prokluz chodidla během kontaktu se zemí,
      - `linearity_mm`: 2. diference po sobě jdoucích středů kroků (cik-cak / nelinearita),
      - `crossing_mm`: křížení levé nohy doprava / pravé nohy doleva přes osu postupu,
      - `stride_var_mm`: nepravidelnost délek kroků,
      - `walk_map_score`: souhrnné skóre 0..100 (100 = čistá stabilní chůze bez prokluzu a chaosu).
    """
    kp = np.asarray(kp3d, dtype=np.float64)
    T = kp.shape[0]
    kix = {n: i for i, n in enumerate(kp_names)}
    if T < 3 or "ankle_l" not in kix or "ankle_r" not in kix:
        return 0.0, [], {"slip_mm": 0.0, "linearity_mm": 0.0, "crossing_mm": 0.0, "stride_var_mm": 0.0, "walk_map_score": 100.0, "n_steps": 0}

    dt = 1.0 / max(float(fps), 1.0)
    hx, hz = horiz_axes
    fl = kp[:, kix["ankle_l"], :]
    fr = kp[:, kix["ankle_r"], :]

    if contact_feet is not None and len(contact_feet) == T:
        cf = np.asarray(contact_feet, dtype=bool)
    else:
        cf = np.zeros((T, 2), dtype=bool)
        for s_i, fpos in enumerate((fl, fr)):
            fy = fpos[:, up_axis]
            y_low = fy < (float(np.percentile(fy, 25)) + 0.065)
            vel = np.zeros(T, dtype=np.float64)
            vel[:-1] = np.linalg.norm(np.diff(fpos[:, [hx, hz]], axis=0), axis=-1) / dt
            vel[-1] = vel[-2]
            cf[:, s_i] = y_low & (vel < 0.45)

    # 1) Extrakce jednotlivých stop (souvislé intervaly kontaktu >= 2 snímky)
    footprints: list[dict] = []
    slips: list[float] = []
    for s_i, (side_name, fpos) in enumerate((("L", fl), ("R", fr))):
        c_col = cf[:, s_i]
        t = 0
        while t < T:
            if not c_col[t]:
                t += 1
                continue
            t0 = t
            while t < T and c_col[t]:
                t += 1
            t1 = t - 1
            if t1 - t0 >= 1:
                pts_xz = fpos[t0:t1 + 1, [hx, hz]]
                mean_xz = pts_xz.mean(axis=0)
                slip_m = float(np.mean(np.linalg.norm(pts_xz - mean_xz[None, :], axis=-1)))
                slips.append(slip_m)
                footprints.append({
                    "side": side_name,
                    "t_start": int(t0),
                    "t_end": int(t1),
                    "t_mid": round(0.5 * (t0 + t1), 1),
                    "x": round(float(mean_xz[0]), 4),
                    "z": round(float(mean_xz[1]), 4),
                    "slip_mm": round(slip_m * 1000.0, 2),
                })

    footprints.sort(key=lambda fp: fp["t_mid"])

    # 2) Nelinearita mapy kroků (2. diference středů po sobě jdoucích dvojic kroků)
    lin_errs: list[float] = []
    stride_lens: list[float] = []
    cross_errs: list[float] = []

    if len(footprints) >= 3:
        mids = np.array([
            [0.5 * (footprints[i]["x"] + footprints[i + 1]["x"]),
             0.5 * (footprints[i]["z"] + footprints[i + 1]["z"])]
            for i in range(len(footprints) - 1)
        ], dtype=np.float64)
        if len(mids) >= 3:
            acc = mids[2:] - 2.0 * mids[1:-1] + mids[:-2]
            lin_errs = np.linalg.norm(acc, axis=-1).tolist()

        for i in range(len(footprints) - 1):
            p0 = np.array([footprints[i]["x"], footprints[i]["z"]])
            p1 = np.array([footprints[i + 1]["x"], footprints[i + 1]["z"]])
            stride_lens.append(float(np.linalg.norm(p1 - p0)))

        # Směr postupu z prvního na poslední krok -> kontrola bočního křížení L/R
        p_start = np.array([footprints[0]["x"], footprints[0]["z"]])
        p_end = np.array([footprints[-1]["x"], footprints[-1]["z"]])
        d_walk = p_end - p_start
        dist_walk = float(np.linalg.norm(d_walk))
        if dist_walk > 0.25:
            fwd = d_walk / dist_walk
            # Normála doleva v 2D (x, z)
            left_n = np.array([-fwd[1], fwd[0]])
            l_lats = [float(np.dot(np.array([f["x"], f["z"]]) - p_start, left_n)) for f in footprints if f["side"] == "L"]
            r_lats = [float(np.dot(np.array([f["x"], f["z"]]) - p_start, left_n)) for f in footprints if f["side"] == "R"]
            if l_lats and r_lats:
                # Znaménko boční osy může být + nebo - podle orientace kamery, ale L a R se nesmí chaoticky střídat
                sign = 1.0 if (np.mean(l_lats) >= np.mean(r_lats)) else -1.0
                mid_lat = 0.5 * (float(np.mean(l_lats)) + float(np.mean(r_lats)))
                for v in l_lats:
                    pen_c = max(0.0, mid_lat - sign * v)
                    if pen_c > 0.0:
                        cross_errs.append(pen_c)
                for v in r_lats:
                    pen_c = max(0.0, sign * v - mid_lat)
                    if pen_c > 0.0:
                        cross_errs.append(pen_c)

    slip_m = float(np.mean(slips)) if slips else 0.0
    lin_m = float(np.mean(lin_errs)) if lin_errs else 0.0
    cross_m = float(np.mean(cross_errs)) if cross_errs else 0.0
    stride_var_m = float(np.std(stride_lens)) if len(stride_lens) >= 2 else 0.0

    # Celkový loss v m^2
    loss = (
        1.0 * (slip_m ** 2)
        + 0.8 * (lin_m ** 2)
        + 0.6 * (cross_m ** 2)
        + 0.3 * (stride_var_m ** 2)
    )
    # Přehledné skóre kvality mapy chůze 0..100
    penalty_score = (slip_m * 1000.0) * 0.45 + (lin_m * 1000.0) * 0.25 + (cross_m * 1000.0) * 0.25 + (stride_var_m * 1000.0) * 0.10
    score = float(np.clip(100.0 - penalty_score, 0.0, 100.0))

    stats = {
        "slip_mm": round(slip_m * 1000.0, 2),
        "linearity_mm": round(lin_m * 1000.0, 2),
        "crossing_mm": round(cross_m * 1000.0, 2),
        "stride_var_mm": round(stride_var_m * 1000.0, 2),
        "walk_map_score": round(score, 1),
        "n_steps": len(footprints),
    }
    return loss, footprints, stats


# --------------------------------------------------------------------------- PyTorch diferencovatelné verze pro sdk.nn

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


def weighted_wrist_instability_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    floor_n: "torch.Tensor | None" = None,
    height: float = 1.70,
    wrist_mass_frac: float = 0.12,
    fps: float = 30.0,
    lateral_accel_gain: float = 4.0,
) -> "torch.Tensor":
    """Fyzikální závaží na zápěstích + super-lineární akcelerace boční nestability (obrácené kyvadlo).

    Přidává virtuální těžká závaží (`wrist_mass_frac` hmotnosti těla na každé zápěstí):
      1. Posouvá efektivní těžiště `c_eff` těla směrem k rukám — jakékoli vychýlení rukou či trupu
         do stran / dopředu vytváří moment a posouvá `c_eff` mimo opornou základnu chodidel.
      2. Horizontální vychýlení `d_perp = (c_eff - p_sup)_perp` je fyzikálně akcelerováno
         super-lineárně: `ex^2 * (1 + lateral_accel_gain * (ex / 0.08)^2)` (nestabilita obráceného kyvadla),
         plus penalizace bočního zrychlení `||d''_perp||^2`.
      3. Moment závaží na zápěstí kolem ramene `(p_wrist - p_shoulder)_perp` s gravitací stahuje
         nepozorované ruce svisle dolů pod ramena (učí vzpřímený postoj a potlačuje kývání i „zombie ruce“).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "wrist_l", "wrist_r")
    if any(r not in kix for r in req):
        return kp3d.new_zeros(())

    dev = kp3d.device
    dtype = kp3d.dtype
    if floor_n is None:
        up = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=dev)
    else:
        up = floor_n.to(device=dev, dtype=dtype)
        up = up / up.norm().clamp(min=1e-6)

    def _horiz(v: "torch.Tensor") -> "torch.Tensor":
        return v - (v * up).sum(dim=-1, keepdim=True) * up

    # 1) Základní těžiště těla (bez zápěstí) -> měříme počáteční vychýlení z rovnováhy
    body_specs = (
        ("hip_l", 0.22), ("hip_r", 0.22),
        ("shoulder_l", 0.16), ("shoulder_r", 0.16),
        ("head_top", 0.10),
        ("knee_l", 0.07), ("knee_r", 0.07),
    )
    com_num = kp3d.new_zeros(kp3d[..., 0, :].shape)
    com_den = 0.0
    for nm, w in body_specs:
        if nm in kix:
            com_num = com_num + float(w) * kp3d[..., kix[nm], :]
            com_den += float(w)
    com_body = com_num / max(com_den, 1e-6)

    # Oporná základna chodidel
    foot_keys = [kix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r") if n in kix]
    if not foot_keys:
        foot_keys = [kix[n] for n in ("ankle_l", "ankle_r") if n in kix]
    if foot_keys:
        p_sup = kp3d[..., foot_keys, :].mean(dim=-2)
    else:
        p_sup = 0.5 * (kp3d[..., kix["hip_l"], :] + kp3d[..., kix["hip_r"], :])

    scale_h = max(float(height) / 1.70, 0.5)
    dz = 0.045 * scale_h
    ref_len = 0.08 * scale_h

    # Dynamické zesilování váhy závaží na zápěstích při každém vychýlení z rovnováhy (kladná zpětná vazba)
    sh_l = kp3d[..., kix["shoulder_l"], :]
    sh_r = kp3d[..., kix["shoulder_r"], :]
    sh_mid = 0.5 * (sh_l + sh_r)
    hip_mid = 0.5 * (kp3d[..., kix["hip_l"], :] + kp3d[..., kix["hip_r"], :])
    base_dev = _horiz(com_body - p_sup).norm(dim=-1)
    spine_h = _horiz(sh_mid - hip_mid).norm(dim=-1)
    lean_sig = torch.relu(base_dev - dz) + torch.relu(spine_h - 0.035 * scale_h)
    # Čím víc se avatar naklání, tím těžší jsou závaží na zápěstích (až 8× základní hmotnost; IRLS detach pro stabilní gradient)
    weight_amp = (1.0 + float(lateral_accel_gain) * (lean_sig.detach() / ref_len).pow(2)).clamp(1.0, 8.0)

    mw0 = max(0.0, float(wrist_mass_frac))
    mw_eff = mw0 * weight_amp  # (...,)
    wl = kp3d[..., kix["wrist_l"], :]
    wr = kp3d[..., kix["wrist_r"], :]
    c_eff = (com_num + mw_eff.unsqueeze(-1) * (wl + wr)) / (com_den + 2.0 * mw_eff).unsqueeze(-1).clamp(min=1e-6)

    # 2) Obrácené kyvadlo + kolizní/pádová bariéra při překročení meze stability
    d_perp = _horiz(c_eff - p_sup)
    d_norm = d_perp.norm(dim=-1)
    ex = torch.relu(d_norm - dz)
    l_pendulum = (ex * ex * (1.0 + float(lateral_accel_gain) * (ex / ref_len).pow(2))).mean()

    # Kolizní / pádová bariéra: při silném náklonu zesílená závaží strhnou postavu do kolize s podlahou/trupem
    crit_lean = 0.11 * scale_h
    collapse_ex = torch.relu(d_norm - crit_lean) + 0.5 * torch.relu(spine_h - crit_lean)
    l_collapse = (4.0 * weight_amp * collapse_ex * collapse_ex).mean()

    # Boční akcelerace kývání těžiště v čase (2. derivace d_perp)
    l_sway_acc = kp3d.new_zeros(())
    if d_perp.shape[-2] >= 3:
        acc_perp = (d_perp[..., 2:, :] - 2.0 * d_perp[..., 1:-1, :] + d_perp[..., :-2, :]) * (float(fps) * 0.04)
        l_sway_acc = (acc_perp * acc_perp).sum(dim=-1).mean()

    # 3) Moment zesílených závaží na zápěstích vůči ramenům (svislá olovnice pod ramenem)
    lev_l = _horiz(wl - sh_l).norm(dim=-1)
    lev_r = _horiz(wr - sh_r).norm(dim=-1)
    w_dz = 0.08 * scale_h
    ex_wl = torch.relu(lev_l - w_dz)
    ex_wr = torch.relu(lev_r - w_dz)
    w_ref = 0.14 * scale_h
    l_wrist = 0.5 * (
        (weight_amp * ex_wl * ex_wl * (1.0 + 2.0 * (ex_wl / w_ref).pow(2))).mean()
        + (weight_amp * ex_wr * ex_wr * (1.0 + 2.0 * (ex_wr / w_ref).pow(2))).mean()
    )

    # 4) Vzpřímená osa trupu (shoulder_mid nad hip_mid podél gravitace)
    sp_ex = torch.relu(spine_h - 0.035 * scale_h)
    l_spine = (sp_ex * sp_ex * (1.0 + float(lateral_accel_gain) * (sp_ex / ref_len).pow(2))).mean()

    return l_pendulum + l_collapse + 0.35 * l_sway_acc + (0.65 * (mw0 / 0.12)) * l_wrist + 0.90 * l_spine


def footprint_map_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    contact_feet: "torch.Tensor | None" = None,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Diferencovatelný footprint / walk-map loss v PyTorch pro učení plynulé chůze bez prokluzu a chaosu.

    Kombinuje:
      1. prokluz opěrného chodidla v kontaktu (`contact_feet * ||f(t+1) - f(t)||^2`),
      2. 2. diferenci (hladkost/linearitu) horizontální dráhy středu chodidel (`||m(t+1) - 2 m(t) + m(t-1)||^2`).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    if "ankle_l" not in kix or "ankle_r" not in kix or kp3d.shape[-3] < 3:
        return kp3d.new_zeros(())
    hx, hz = horiz_axes
    fl = torch.stack([kp3d[..., kix["ankle_l"], hx], kp3d[..., kix["ankle_l"], hz]], dim=-1)
    fr = torch.stack([kp3d[..., kix["ankle_r"], hx], kp3d[..., kix["ankle_r"], hz]], dim=-1)

    # 1) Prokluz v kontaktu
    dfl = fl[..., 1:, :] - fl[..., :-1, :]
    dfr = fr[..., 1:, :] - fr[..., :-1, :]
    if contact_feet is not None:
        cf = contact_feet.to(kp3d.dtype)
        w_l = cf[..., :-1, 0] * cf[..., 1:, 0]
        w_r = cf[..., :-1, 1] * cf[..., 1:, 1]
        slip = ((dfl * dfl).sum(dim=-1) * w_l + (dfr * dfr).sum(dim=-1) * w_r).mean()
    else:
        slip = kp3d.new_zeros(())

    # 2) Linearita a hladkost mapy chůze (střed obou chodidel v (X, Z))
    mid = 0.5 * (fl + fr)
    acc = mid[..., 2:, :] - 2.0 * mid[..., 1:-1, :] + mid[..., :-2, :]
    lin = (acc * acc).sum(dim=-1).mean()

    # 3) Boční ujíždění chodidla při kontaktu se zemí během dopředného posunu přesného váženého těžiště (CoM)
    l_lat_foot = kp3d.new_zeros(())
    com_spec = (
        ("hip_l", 0.12), ("hip_r", 0.12),
        ("shoulder_l", 0.13), ("shoulder_r", 0.13),
        ("head_top", 0.08),
        ("elbow_l", 0.03), ("elbow_r", 0.03),
        ("wrist_l", 0.02), ("wrist_r", 0.02),
        ("knee_l", 0.10), ("knee_r", 0.10),
        ("ankle_l", 0.06), ("ankle_r", 0.06),
    )
    com_terms = [(kix[n], w) for n, w in com_spec if n in kix]
    if com_terms and kp3d.shape[-3] >= 2:
        w_sum = sum(w for _, w in com_terms)
        com_x = sum(kp3d[..., ki, hx] * w for ki, w in com_terms) / w_sum
        com_z = sum(kp3d[..., ki, hz] * w for ki, w in com_terms) / w_sum
        com_xz = torch.stack([com_x, com_z], dim=-1)  # (..., T, 2) přesné vážené CoM celého těla
        dcom = com_xz[..., 1:, :] - com_xz[..., :-1, :]  # (..., T-1, 2)
        com_spd = torch.sqrt(dcom.pow(2).sum(dim=-1) + 1e-10)  # [m/frame]
        # Aktivní, když se těžiště/trup posouvá dopředu (> 5 mm/snímek ≈ 0.15 m/s při 30 fps)
        w_fwd = ((com_spd - 0.005) / 0.012).clamp(0.0, 1.0)
        fwd_u = dcom / com_spd.clamp(min=1e-4).unsqueeze(-1)
        # Boční osa kolmá na směr posunu těžiště: (-fz, fx)
        lat_u = torch.stack([-fwd_u[..., 1], fwd_u[..., 0]], dim=-1)

        # Kontakty chodidel (buď explicitní contact_feet, nebo měkký kontakt podle výšky nad podlahou)
        if contact_feet is not None:
            cf = contact_feet.to(kp3d.dtype)
            c_l = cf[..., :-1, 0] * cf[..., 1:, 0]
            c_r = cf[..., :-1, 1] * cf[..., 1:, 1]
        else:
            yl = kp3d[..., kix["ankle_l"], 1]
            yr = kp3d[..., kix["ankle_r"], 1]
            y_min = torch.minimum(yl, yr).amin(dim=-1, keepdim=True)
            c_l = torch.exp(-torch.relu(0.5 * (yl[..., :-1] + yl[..., 1:]) - y_min - 0.03).pow(2) / (0.04 ** 2))
            c_r = torch.exp(-torch.relu(0.5 * (yr[..., :-1] + yr[..., 1:]) - y_min - 0.03).pow(2) / (0.04 ** 2))

        lat_l = (dfl * lat_u).sum(dim=-1).abs()  # boční posun levého chodidla [m/frame]
        lat_r = (dfr * lat_u).sum(dim=-1).abs()  # boční posun pravého chodidla [m/frame]
        l_lat_foot = 0.5 * (
            (w_fwd * c_l * (lat_l.pow(2) * 25.0 + 0.25 * torch.expm1(torch.clamp(60.0 * torch.relu(lat_l - 0.002), 0.0, 4.0)))).mean()
            + (w_fwd * c_r * (lat_r.pow(2) * 25.0 + 0.25 * torch.expm1(torch.clamp(60.0 * torch.relu(lat_r - 0.002), 0.0, 4.0)))).mean()
        )

        # 4) Úhel špičky nohy v půdorysu vůči rovnoběžce pohybu středu těžiště
        #    Pokud se těžiště pohybuje dopředu a špička (heel -> toe) vybočuje z rovnoběžky pohybu (> ~12°), penalizuj!
        l_toe_angle = kp3d.new_zeros(())
        if all(n in kix for n in ("heel_l", "toe_l", "heel_r", "toe_r")):
            toe_terms = []
            for h_name, t_name, c_side in (("heel_l", "toe_l", c_l), ("heel_r", "toe_r", c_r)):
                v_ft = torch.stack([
                    kp3d[..., :-1, kix[t_name], hx] - kp3d[..., :-1, kix[h_name], hx],
                    kp3d[..., :-1, kix[t_name], hz] - kp3d[..., :-1, kix[h_name], hz],
                ], dim=-1)  # (..., T-1, 2)
                ft_len = torch.sqrt(v_ft.pow(2).sum(dim=-1) + 1e-8)
                ft_u = v_ft / ft_len.clamp(min=0.04).unsqueeze(-1)
                cos_a = (ft_u * fwd_u).sum(dim=-1).clamp(-1.0, 1.0)
                sin_a = (ft_u[..., 0] * fwd_u[..., 1] - ft_u[..., 1] * fwd_u[..., 0]).abs()
                # Přirozená tolerance mírného vytočení špičky ~12° (sin(12°) ≈ 0.21, cos(12°) ≈ 0.978)
                ex_sin = torch.relu(sin_a - 0.21)
                ex_cos = torch.relu(0.92 - cos_a)
                toe_terms.append((w_fwd * (0.5 + c_side) * (ex_sin.pow(2) + 1.5 * ex_cos.pow(2))).mean())
            l_toe_angle = 0.5 * (toe_terms[0] + toe_terms[1])
        return slip + 0.5 * lin + 1.5 * l_lat_foot + 1.2 * l_toe_angle
    return slip + 0.5 * lin + 1.5 * l_lat_foot


def standing_knee_ankle_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    fps: float = 30.0,
) -> "torch.Tensor":
    """Loss proti cukání/poskakování kotníků při klidných kolenou a stání:

      1. Měří vzdálenost mezi bodem na hlavě (`head_top`) a koleny (`knee_l`, `knee_r`).
      2. Pokud se tato výška avatara v čase nemění (`|Δh_hk| ≈ 0`), indikuje to stání (`w_stand -> 1`).
      3. V tomto režimu (a obzvlášť pokud jsou kolena v klidu) přímo penalizuje rozdíl mezi pohybem
         kotníků/chodidel a pohybem kolen — kotníky se nemohou samovolně hýbat, když kolena stojí!
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "knee_l", "knee_r", "ankle_l", "ankle_r")
    if not all(n in kix for n in req) or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())

    head = kp3d[..., kix["head_top"], :]
    kl = kp3d[..., kix["knee_l"], :]
    kr = kp3d[..., kix["knee_r"], :]
    al = kp3d[..., kix["ankle_l"], :]
    ar = kp3d[..., kix["ankle_r"], :]

    # 1) Indikátor stání: stálá vzdálenost mezi hlavou a koleny
    d_hl = torch.sqrt((head - kl).pow(2).sum(dim=-1) + 1e-10)
    d_hr = torch.sqrt((head - kr).pow(2).sum(dim=-1) + 1e-10)
    h_hk = 0.5 * (d_hl + d_hr)  # (..., T)
    dh_dt = (h_hk[..., 1:] - h_hk[..., :-1]).abs() * float(fps)  # [m/s]
    w_stand = torch.exp(-(dh_dt / 0.08).pow(2))  # ~1 když se výška hlava-koleno nemění

    # 2) Pro každou nohu: když jsou kolena v klidu a kotníky se hýbou, nebo při stání rozdíl pohybu kolen a nohou
    tot = kp3d.new_zeros(())
    for knee_p, ankle_p in ((kl, al), (kr, ar)):
        dk = (knee_p[..., 1:, :] - knee_p[..., :-1, :]) * float(fps)   # [m/s]
        da = (ankle_p[..., 1:, :] - ankle_p[..., :-1, :]) * float(fps) # [m/s]
        vk = torch.sqrt(dk.pow(2).sum(dim=-1) + 1e-10)
        va = torch.sqrt(da.pow(2).sum(dim=-1) + 1e-10)
        # Brána klidného kolene (~1 když se koleno téměř nehýbe)
        w_knee_still = torch.exp(-(vk / 0.18).pow(2))
        # Přebytečný pohyb kotníku oproti kolenu + vektorový rozdíl pohybu nohy vs kolene při stání
        ex_ankle = torch.relu(va - 1.15 * vk)
        v_diff_sq = (da - dk).pow(2).sum(dim=-1)
        tot = tot + (
            w_stand * ((1.0 + 2.5 * w_knee_still) * ex_ankle.pow(2) + 0.30 * w_knee_still * v_diff_sq)
        ).mean()
    return 0.5 * tot


def head_feet_pelvis_shoulder_coupling_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    height: float = 1.70,
    up_axis: int = 1,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Fyzikálně-geometrická sin/cos vazba mezi:
      1. **Výškou kontrolního bodu na hlavě (`head_top`) a polohou obou bodů chodidel (`ankle_l/r`, `heel_l/r`)**:
         Při rozkroku chodidel `d_stride = ||foot_l - foot_r||_XZ` platí zákon obráceného kyvadla (compass gait):
             sin(theta) = clip(d_stride / (2 * L_leg), 0, 0.85),   cos(theta) = sqrt(1 - sin^2(theta))
             y_head_geom(t) = y_floor(t) + H_ref - L_leg * (1 - cos(theta(t)))
         Penalizuje nesoulad mezi skutečnou změnou výšky `head_top` a geometrickou `cos(theta)` predikcí
         ze vzájemné polohy chodidel, plus horizontální vybočení hlavy mimo střed mezi chodidly.
      2. **Pánví (`hip_l`, `hip_r`) a rameny (`shoulder_l`, `shoulder_r`)**:
         Vektor trupu `t = sh_mid - hip_mid` musí držet stálou délku `L_torso` (`t_y = L_torso * cos(alpha)`,
         `||t_xz|| = L_torso * sin(alpha)`), a sin/cos rozdílu yaw + roll ramen vůči pánvi zůstává
         hladký a vykompenzovaný (žádné nekoordinované kývání ramen vůči pánvi).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "ankle_l", "ankle_r", "hip_l", "hip_r", "shoulder_l", "shoulder_r")
    if not all(n in kix for n in req) or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())

    hx, hz = horiz_axes
    uy = up_axis
    H = max(float(height), 1.0)
    L_leg = 0.53 * H

    head = kp3d[..., kix["head_top"], :]
    fl = kp3d[..., kix["heel_l"], :] if "heel_l" in kix else kp3d[..., kix["ankle_l"], :]
    fr = kp3d[..., kix["heel_r"], :] if "heel_r" in kix else kp3d[..., kix["ankle_r"], :]
    hl = kp3d[..., kix["hip_l"], :]
    hr = kp3d[..., kix["hip_r"], :]
    sl = kp3d[..., kix["shoulder_l"], :]
    sr = kp3d[..., kix["shoulder_r"], :]

    # --- 1) sin/cos vazba: výška bodu na hlavě <-> obě chodidla ---
    d_xz = torch.stack([fl[..., hx] - fr[..., hx], fl[..., hz] - fr[..., hz]], dim=-1)
    stride = torch.sqrt(d_xz.pow(2).sum(dim=-1) + 1e-8)  # (..., T)
    sin_th = (stride / max(2.0 * L_leg, 0.5)).clamp(0.0, 0.85)
    cos_th = torch.sqrt((1.0 - sin_th * sin_th).clamp(min=1e-4))
    y_foot_low = torch.minimum(fl[..., uy], fr[..., uy])
    # Geometrická variace výšky hlavy podle cos(theta) kroku (vycentrovaná přes čas)
    h_actual = head[..., uy] - y_foot_low
    h_geom = L_leg * cos_th
    h_act_c = h_actual - h_actual.mean(dim=-1, keepdim=True)
    h_geo_c = h_geom - h_geom.mean(dim=-1, keepdim=True)
    # Změna výšky hlavy musí sledovat cos(theta) chodidel (tolerance 2.5 cm pro pružení kolen)
    h_err = torch.relu((h_act_c - h_geo_c).abs() - 0.025)
    l_head_cos = (h_err * h_err).mean()

    # Hlava v (X, Z) musí sedět nad opěrnou základnou obou chodidel (neulétávat mimo krok)
    foot_mid_xz = 0.5 * torch.stack([fl[..., hx] + fr[..., hx], fl[..., hz] + fr[..., hz]], dim=-1)
    head_xz = torch.stack([head[..., hx], head[..., hz]], dim=-1)
    head_off = torch.sqrt((head_xz - foot_mid_xz).pow(2).sum(dim=-1) + 1e-8)
    head_lim = 0.55 * stride + 0.14 * H
    l_head_base = torch.relu(head_off - head_lim).pow(2).mean()

    # --- 2) sin/cos vazba: pánev <-> ramena ---
    hip_mid = 0.5 * (hl + hr)
    sh_mid = 0.5 * (sl + sr)
    torso_vec = sh_mid - hip_mid
    torso_len = torch.sqrt(torso_vec.pow(2).sum(dim=-1) + 1e-8)
    torso_xz = torch.sqrt((torso_vec[..., hx].pow(2) + torso_vec[..., hz].pow(2)) + 1e-8)
    sin_alpha = (torso_xz / torso_len.clamp(min=0.1)).clamp(0.0, 0.95)
    cos_alpha = (torso_vec[..., uy] / torso_len.clamp(min=0.1)).clamp(-1.0, 1.0)
    # Konzistence sin^2 + cos^2 a omezení nadměrného náklonu trupu (sin_alpha > sin(18°))
    l_torso_tilt = torch.relu(sin_alpha - 0.31).pow(2).mean() + torch.relu(0.95 - cos_alpha).pow(2).mean()

    # Osa pánve vs osa ramen: yaw úhel (sin, cos) a boční roll náklon
    u_hip = hr - hl
    u_sh = sr - sl
    yaw_hip = torch.atan2(u_hip[..., hz], u_hip[..., hx])
    yaw_sh = torch.atan2(u_sh[..., hz], u_sh[..., hx])
    d_yaw = yaw_sh - yaw_hip
    # Proti-rotace ramen vs pánve musí zůstat v přirozeném sin/cos koridoru (|sin(d_yaw)| <= sin(28°))
    l_yaw_couple = torch.relu(torch.sin(d_yaw).abs() - 0.47).pow(2).mean()

    # Boční roll (výškový rozdíl L vs R ramen a pánve): ramena vyrovnávají pánev (hladký roll)
    roll_hip = u_hip[..., uy] / torch.sqrt(u_hip.pow(2).sum(dim=-1) + 1e-6)
    roll_sh = u_sh[..., uy] / torch.sqrt(u_sh.pow(2).sum(dim=-1) + 1e-6)
    # Souhlasné sčítání náklonu pánve a ramen (kolaps na jednu stranu) dostává postih
    l_roll_couple = torch.relu((roll_sh + 0.5 * roll_hip).abs() - 0.14).pow(2).mean()

    return 4.0 * l_head_cos + 2.0 * l_head_base + 1.5 * l_torso_tilt + 1.2 * l_yaw_couple + 1.5 * l_roll_couple


if torch is not None:
    class SinCosKinCouplingNet(torch.nn.Module):
        """Lehký Fourierův (sin/cos) NN modul mapující vztah:
          - obě chodidla `(foot_l, foot_r)` -> predikovaná výška bodu na hlavě `head_y` a poloha `head_xz`,
          - pánev `(hip_l, hip_r)` -> predikovaná osa ramen `(sh_mid_rel, sin/cos yaw, roll)`.
        """

        def __init__(self, hidden: int = 48):
            super().__init__()
            # Vstupy: [stride, sin(th), cos(th), foot_dy, y_foot_low, hip_yaw_sin, hip_yaw_cos, hip_roll] = 8
            self.net = torch.nn.Sequential(
                torch.nn.Linear(8, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, 5),  # [head_y_rel, sh_dy, sh_yaw_sin, sh_yaw_cos, sh_roll]
            )

        @staticmethod
        def build_features(
            foot_l: "torch.Tensor",
            foot_r: "torch.Tensor",
            hip_l: "torch.Tensor",
            hip_r: "torch.Tensor",
            height: float = 1.70,
        ) -> "torch.Tensor":
            L_leg = max(0.53 * float(height), 0.5)
            d_xz = torch.stack([foot_l[..., 0] - foot_r[..., 0], foot_l[..., 2] - foot_r[..., 2]], dim=-1)
            stride = torch.sqrt(d_xz.pow(2).sum(dim=-1) + 1e-8)
            sin_th = (stride / (2.0 * L_leg)).clamp(0.0, 0.90)
            cos_th = torch.sqrt((1.0 - sin_th * sin_th).clamp(min=1e-4))
            foot_dy = foot_l[..., 1] - foot_r[..., 1]
            y_low = torch.minimum(foot_l[..., 1], foot_r[..., 1])
            u_hip = hip_r - hip_l
            yaw_h = torch.atan2(u_hip[..., 2], u_hip[..., 0])
            roll_h = u_hip[..., 1] / torch.sqrt(u_hip.pow(2).sum(dim=-1) + 1e-6)
            return torch.stack(
                [stride / L_leg, sin_th, cos_th, foot_dy, y_low, torch.sin(yaw_h), torch.cos(yaw_h), roll_h],
                dim=-1,
            )

        def forward(
            self,
            foot_l: "torch.Tensor",
            foot_r: "torch.Tensor",
            hip_l: "torch.Tensor",
            hip_r: "torch.Tensor",
            height: float = 1.70,
        ) -> "torch.Tensor":
            x = self.build_features(foot_l, foot_r, hip_l, hip_r, height=height)
            return self.net(x)


def compute_grid_pixel_flow_stillness(
    grays: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    src_size: tuple[int, int] | None = None,
    grid_cols: int = 8,
    grid_rows: int = 12,
    flow_ref_px: float = 0.45,
    contrast_ref: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Rozdělí video (oblast postavy) na segmentované čtverce (`grid_rows × grid_cols`), spočítá hustý
    optický tok (pixel flow přes `cv2.DISOpticalFlow`) a změnu kontrastu v každém čtverci.

    Pokud v čtverci kolem kloubu `k` pixel flow nic nedetekuje (`flow_mag ≈ 0`) a kontrast videa se
    nemění (`contrast_diff ≈ 0`), vrací `w_still[t, k] -> 1.0` (statická pozice — avatar se nesmí
    hýbat ani naklápět!).

    Vrací `(flow_activity (T, K), w_still (T, K))` float32 v `[0, 1]`.
    """
    import cv2

    T = len(grays)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T < 2 or K == 0:
        return np.zeros((T, K), dtype=np.float32), np.zeros((T, K), dtype=np.float32)

    # Sjednotit rozlišení na max 320px šířky pro bleskový DIS optical flow (~1 ms / snímek)
    g0 = np.asarray(grays[0])
    H0, W0 = g0.shape[:2]
    scale_f = min(1.0, 320.0 / max(float(W0), 1.0))
    Wf = max(32, int(round(W0 * scale_f)))
    Hf = max(32, int(round(H0 * scale_f)))

    sx = float(Wf) / float(src_size[0]) if (src_size is not None and src_size[0] > 0) else scale_f
    sy = float(Hf) / float(src_size[1]) if (src_size is not None and src_size[1] > 0) else scale_f

    g_seq = []
    for t in range(T):
        gt = np.asarray(grays[t])
        if gt.ndim == 3:
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        if gt.shape[:2] != (Hf, Wf):
            gt = cv2.resize(gt, (Wf, Hf), interpolation=cv2.INTER_AREA)
        g_seq.append(gt.astype(np.uint8))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow_mag = np.zeros((T, Hf, Wf), dtype=np.float32)
    c_diff = np.zeros((T, Hf, Wf), dtype=np.float32)
    for t in range(T - 1):
        fl = dis.calc(g_seq[t], g_seq[t + 1], None)  # (Hf, Wf, 2) v px na zmenšeném obraze
        mag = np.hypot(fl[..., 0], fl[..., 1]) / max(scale_f, 1e-3)  # přepočet zpět na px zdrojového videa
        cd = np.abs(g_seq[t + 1].astype(np.float32) - g_seq[t].astype(np.float32)) / 255.0
        if t == 0:
            flow_mag[0] = mag
            c_diff[0] = cd
        else:
            flow_mag[t] = 0.5 * (flow_mag[t] + mag)
            c_diff[t] = 0.5 * (c_diff[t] + cd)
        flow_mag[t + 1] = mag
        c_diff[t + 1] = cd

    # Segmentované čtverce (grid_rows × grid_cols) přes bbox siluety (nebo přes celý snímek)
    nc = max(4, int(grid_cols))
    nr = max(4, int(grid_rows))
    flow_activity = np.zeros((T, K), dtype=np.float32)
    w_still = np.zeros((T, K), dtype=np.float32)

    for t in range(T):
        x0_b, y0_b, x1_b, y1_b = 0, 0, Wf, Hf
        if silhouette_masks is not None and t < len(silhouette_masks):
            m = np.asarray(silhouette_masks[t]) > 0
            if m.shape[:2] != (Hf, Wf):
                m = cv2.resize(m.astype(np.uint8), (Wf, Hf), interpolation=cv2.INTER_NEAREST) > 0
            ys = np.where(m.any(axis=1))[0]
            xs = np.where(m.any(axis=0))[0]
            if len(ys) >= 4 and len(xs) >= 4:
                y0_b, y1_b = int(ys[0]), int(ys[-1]) + 1
                x0_b, x1_b = int(xs[0]), int(xs[-1]) + 1

        xe = np.linspace(x0_b, x1_b, nc + 1)
        ye = np.linspace(y0_b, y1_b, nr + 1)
        cell_act = np.zeros((nr, nc), dtype=np.float32)
        for ri in range(nr):
            r0 = max(0, min(Hf - 1, int(round(ye[ri]))))
            r1 = max(r0 + 1, min(Hf, int(round(ye[ri + 1]))))
            for ci in range(nc):
                c0 = max(0, min(Wf - 1, int(round(xe[ci]))))
                c1 = max(c0 + 1, min(Wf, int(round(xe[ci + 1]))))
                fm_c = float(np.percentile(flow_mag[t, r0:r1, c0:c1], 80))
                cd_c = float(np.percentile(c_diff[t, r0:r1, c0:c1], 85))
                # Kombinovaná aktivita buňky: pokud ani pixel flow, ani kontrast nic nedetekují -> ~0
                a_fl = fm_c / max(float(flow_ref_px), 1e-3)
                a_cd = cd_c / max(float(contrast_ref), 1e-4)
                cell_act[ri, ci] = float(max(a_fl, a_cd))

        bw = max(float(x1_b - x0_b), 1.0)
        bh = max(float(y1_b - y0_b), 1.0)
        for k in range(K):
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk)):
                act = float(np.median(cell_act))
            else:
                ci = int(np.clip(np.floor((uk - x0_b) / bw * nc), 0, nc - 1))
                ri = int(np.clip(np.floor((vk - y0_b) / bh * nr), 0, nr - 1))
                act = float(cell_act[ri, ci])
            flow_activity[t, k] = float(np.clip(act, 0.0, 5.0))
            # Hladká brána klidu: při act=0 -> 1.0 (tuhé stání), při act=1 -> 0.37, při act>=2 -> ~0
            w_still[t, k] = float(np.exp(-(act * act)))

    return flow_activity, w_still


def still_flow_freeze_and_overlay_loss_torch(
    kp3d: "torch.Tensor",
    q: "torch.Tensor",
    uv_proj: "torch.Tensor",
    w_still: "torch.Tensor",
    torso_dof_idx: Sequence[int],
    *,
    fps: float = 30.0,
    img_h: float = 1080.0,
) -> "torch.Tensor":
    """Zastaví bezdůvodné naklápění a kývání avatara ve statické pozici (když pixel flow a kontrast
    v segmentovaných čtvercích videa nic nedetekují):

      1. Penalizuje 3D pohyb kloubů `||P(t+1) - P(t)||` a 2D posun promítnuté zelené kontury
         `||uv(t+1) - uv(t)||` (udržení stabilního overlay zelená vs. modrá) vážený `w_still`.
      2. Přímo trestá naklápění trupu (`lumbar_bend/flexion`, `thoracic_bend/flexion`) v čase i odchylku
         od mediánu statické pózy — model pak umí stát zcela v klidu bez kývání ze strany na stranu!
    """
    if torch is None or kp3d.shape[0] < 2:
        return kp3d.new_zeros(())

    ws_pair = torch.minimum(w_still[1:], w_still[:-1])  # (T-1, K)
    if float(ws_pair.sum()) < 1e-3:
        return kp3d.new_zeros(())

    # 1) 3D rychlost kloubů + červený-spline bez DIS pixel-flow (prudké zrychlení v klidových čtvercích!)
    dp3 = (kp3d[1:] - kp3d[:-1]).pow(2).sum(dim=-1)  # (T-1, K) [m^2]
    v3_mps = torch.sqrt(dp3 + 1e-10) * float(fps)
    l_p3 = (ws_pair * (dp3 * (float(fps) ** 2) + 0.35 * torch.expm1(torch.clamp(3.0 * v3_mps, 0.0, 4.0)))).mean()
    l_red_no_flow = kp3d.new_zeros(())
    if kp3d.shape[0] >= 3:
        acc_mps2 = torch.sqrt((kp3d[2:] - 2.0 * kp3d[1:-1] + kp3d[:-2]).pow(2).sum(dim=-1) + 1e-12) * (float(fps) ** 2)
        ws_mid = torch.minimum(w_still[1:-1], torch.minimum(w_still[:-2], w_still[2:]))
        ex_red = torch.relu(acc_mps2 - 0.55)
        l_red_no_flow = (ws_mid * (0.08 * ex_red.pow(2) + 0.25 * torch.expm1(torch.clamp(0.45 * ex_red, 0.0, 3.5)))).mean()

    # 2) Stabilita 2D projekce zelené kontury v obraze (zelená přes modrou se nesmí hýbat při 0 pixel flow)
    duv = (uv_proj[1:] - uv_proj[:-1]).pow(2).sum(dim=-1) / max(float(img_h) ** 2, 1.0)
    l_uv = (ws_pair * duv * 400.0).mean()

    # 3) Přímé znehybnění náklonů trupu při statickém videu (když průměrný pixel flow na těle ≈ 0)
    l_torso = kp3d.new_zeros(())
    if torso_dof_idx:
        ws_body = ws_pair.mean(dim=-1)  # (T-1,)
        q_t = q[:, list(torso_dof_idx)]  # (T, n_torso)
        dq_t = (q_t[1:] - q_t[:-1]) * float(fps)  # [rad/s]
        # Jakákoli úhlová rychlost náklonu trupu při statickém flow + odchylka od mediánu statického stoje
        l_torso_vel = (ws_body[:, None] * dq_t.pow(2)).mean()
        ws_f = w_still.mean(dim=-1)  # (T,)
        q_med = q_t.detach().median(dim=0, keepdim=True).values
        l_torso_drift = (ws_f[:, None] * (q_t - q_med).pow(2)).mean()
        l_torso = 2.5 * l_torso_vel + 6.0 * l_torso_drift

    return l_p3 + 0.8 * l_red_no_flow + l_uv + l_torso


def gravity_floor_projection_loss_torch(
    kp3d: "torch.Tensor",
    w_still: "torch.Tensor | None" = None,
    *,
    dis_flow_norm_hp: "torch.Tensor | None" = None,
    fps: float = 30.0,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Gravitační stabilita půdorysné projekce všech 25 kloubů na zem:

      - Pro každý snímek `t` spočítá plochu půdorysu projekce všech kloubů na zem:
            area_t = span_x(t) * span_z(t) = (max_x - min_x) * (max_z - min_z)   [m²]
      - Mezisnímkovou změnu plochy půdorysu `|area[t+1] - area[t]|` násobí bránou nízkého DIS optického toku
            w_gate = exp(-mean(|DIS_flow| / hp) / 0.004)
        — čím menší optický tok a čím větší změna plochy půdorysu na zemi (vyjetí rukou/nohou do hloubky Z),
        tím větší loss!
    """
    if torch is None or kp3d.shape[0] < 2:
        return kp3d.new_zeros(())
    hx, hz = horiz_axes
    fps_f = max(float(fps), 1.0)
    px = kp3d[:, :, hx]  # (T, K)
    pz = kp3d[:, :, hz]  # (T, K)

    # Plocha půdorysu projekce všech 25 kloubů na zem: area_t = span_x * span_z [m²]
    span_x = px.amax(dim=-1) - px.amin(dim=-1)  # (T,)
    span_z = pz.amax(dim=-1) - pz.amin(dim=-1)  # (T,)
    area_floor = span_x * span_z                # (T,) [m²]

    # Mezisnímková změna plochy půdorysu |area[t+1] - area[t]|
    d_area_frame = (area_floor[1:] - area_floor[:-1]).abs()  # (T-1,) [m²/frame]
    d_area_s = d_area_frame * fps_f                          # (T-1,) [m²/s]

    if dis_flow_norm_hp is not None:
        # Přesná brána nízkého DIS optického toku: exp(-mean(|DIS_flow| / hp) / 0.004)
        ws_pair = torch.exp(-dis_flow_norm_hp.to(dtype=kp3d.dtype, device=kp3d.device).clamp(min=0.0) / 0.004)
    elif w_still is not None:
        ws_pair = torch.minimum(w_still[1:], w_still[:-1]).mean(dim=-1)  # (T-1,) ∈ [0, 1]
    else:
        mx = px.mean(dim=-1)
        mz = pz.mean(dim=-1)
        v_com = torch.sqrt((mx[1:] - mx[:-1]).pow(2) + (mz[1:] - mz[:-1]).pow(2) + 1e-10) * fps_f
        ws_pair = torch.exp(-(v_com / 0.18).pow(2))

    # Čím menší optický tok (ws_pair -> 1) a čím větší změna plochy půdorysu (d_area), tím větší loss!
    l_area = (ws_pair * ((3.5 * d_area_s).pow(2) + 0.30 * torch.expm1(torch.clamp(6.0 * d_area_s, 0.0, 3.5)))).mean()
    return l_area


def com_lateral_centering_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    *,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Boční vycentrování na střed těžiště při pohybu vpřed:
      - Hlava (`head_top`), trup (`shoulder_mid`), pánev (`hip_mid`), střed loktů (`elbow_mid`)
        i střed zápěstí (`wrist_mid`) musí ležet na ose středu těžiště podél směru pohybu vpřed.
      - Jakákoli boční nestabilita na jednu nebo druhou stranu (odchylka od centra těžiště) je přímý loss!
    """
    if torch is None or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "hip_l", "hip_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r")
    if not all(n in kix for n in req):
        return kp3d.new_zeros(())

    hx, hz = horiz_axes
    def _xz(name: str) -> "torch.Tensor":
        return torch.stack([kp3d[..., kix[name], hx], kp3d[..., kix[name], hz]], dim=-1)

    head = _xz("head_top")
    pel_mid = 0.5 * (_xz("hip_l") + _xz("hip_r"))
    sh_mid = 0.5 * (_xz("shoulder_l") + _xz("shoulder_r"))
    elb_mid = 0.5 * (_xz("elbow_l") + _xz("elbow_r"))
    wri_mid = 0.5 * (_xz("wrist_l") + _xz("wrist_r"))

    # Přesné antropometricky vážené těžiště (CoM) celého těla: hlava + trup + pánev + paže + nohy (Winter/Dempster)
    com_spec = (
        ("hip_l", 0.12), ("hip_r", 0.12),
        ("shoulder_l", 0.13), ("shoulder_r", 0.13),
        ("head_top", 0.08),
        ("elbow_l", 0.03), ("elbow_r", 0.03),
        ("wrist_l", 0.02), ("wrist_r", 0.02),
        ("knee_l", 0.10), ("knee_r", 0.10),
        ("ankle_l", 0.06), ("ankle_r", 0.06),
    )
    com_items = [(n, w) for n, w in com_spec if n in kix]
    w_tot = sum(w for _, w in com_items)
    com = sum(_xz(n) * w for n, w in com_items) / max(w_tot, 1e-6)
    # Dopředná osa pohybu těžiště (t -> t+1) a boční osa kolmá na pohyb
    dcom = com[..., 1:, :] - com[..., :-1, :]
    spd = torch.sqrt(dcom.pow(2).sum(dim=-1) + 1e-10)  # [m/frame]
    w_fwd = ((spd - 0.004) / 0.010).clamp(0.0, 1.0)    # aktivní při pohybu těžiště vpřed
    fwd_u = dcom / spd.clamp(min=1e-4).unsqueeze(-1)
    lat_u = torch.stack([-fwd_u[..., 1], fwd_u[..., 0]], dim=-1)

    c0 = com[..., :-1, :]
    terms = []
    for pt, tol, w_part in (
        (head[..., :-1, :], 0.030, 1.6),
        (sh_mid[..., :-1, :], 0.025, 1.5),
        (pel_mid[..., :-1, :], 0.025, 1.4),
        (elb_mid[..., :-1, :], 0.045, 1.1),
        (wri_mid[..., :-1, :], 0.055, 1.0),
    ):
        lat_off = ((pt - c0) * lat_u).sum(dim=-1).abs()  # boční odchylka od centra těžiště [m]
        ex = torch.relu(lat_off - tol)
        terms.append(w_part * (w_fwd * (ex.pow(2) * 20.0 + 0.20 * torch.expm1(torch.clamp(12.0 * ex, 0.0, 3.5)))).mean())
    return sum(terms) / float(len(terms))


def root_rotation_and_pelvis_smoothness_loss_torch(
    R_root: "torch.Tensor",
    pel: "torch.Tensor",
    *,
    fps: float = 30.0,
    max_ang_vel_deg_s: float = 160.0,
    max_pel_acc_mps2: float = 2.0,
) -> "torch.Tensor":
    """Pravidlo 11 (`otocka`): tvrdý strop úhlové rychlosti pánve/kořene (`160 °/s`, p95 lidského mocapu),
    postih úhlového zrychlení `R_rel` a zrychlení pánve `pel_a > 2 m/s²`."""
    if torch is None or pel.shape[0] < 3:
        return pel.new_zeros(())
    fps_f = max(float(fps), 1.0)
    # Relativní rotace R_rel(t) = R(t)^T @ R(t+1) -> úhel otočení z trace
    R_rel = torch.matmul(R_root[:-1].transpose(-1, -2), R_root[1:])
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_a)  # (T-1,) [rad]
    ang_vel_deg_s = ang * (180.0 / float(np.pi) * fps_f)
    l_vel_cap = torch.relu(ang_vel_deg_s - float(max_ang_vel_deg_s)).pow(2).mean() * 1e-4

    # Úhlové zrychlení (změna rychlosti otočky mezi sousedními snímky)
    d_ang_acc = (ang[1:] - ang[:-1]) * fps_f
    l_ang_acc = d_ang_acc.pow(2).mean()

    # Zrychlení pánve pel_a > max_pel_acc_mps2 [m/s²]
    pel_acc = torch.sqrt((pel[2:] - 2.0 * pel[1:-1] + pel[:-2]).pow(2).sum(dim=-1) + 1e-10) * (fps_f ** 2)
    l_pel_acc = torch.relu(pel_acc - float(max_pel_acc_mps2)).pow(2).mean() * 0.05
    return l_vel_cap + 0.35 * l_ang_acc + l_pel_acc


def compute_dis_flow_at_joints(
    grays: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    src_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Pravidlo 12 (`tok_klouby`): navzorkuje hustý 2D DIS optický tok `(T-1, K, 2)` v px zdrojového videa
    v polohách kloubů `uv_joints`."""
    import cv2

    T = len(grays)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T < 2 or K == 0:
        return np.zeros((max(T - 1, 0), K, 2), dtype=np.float32)

    g0 = np.asarray(grays[0])
    H0, W0 = g0.shape[:2]
    scale_f = min(1.0, 320.0 / max(float(W0), 1.0))
    Wf = max(32, int(round(W0 * scale_f)))
    Hf = max(32, int(round(H0 * scale_f)))
    sx = float(Wf) / float(src_size[0]) if (src_size is not None and src_size[0] > 0) else scale_f
    sy = float(Hf) / float(src_size[1]) if (src_size is not None and src_size[1] > 0) else scale_f

    g_seq = []
    for t in range(T):
        gt = np.asarray(grays[t])
        if gt.ndim == 3:
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        if gt.shape[:2] != (Hf, Wf):
            gt = cv2.resize(gt, (Wf, Hf), interpolation=cv2.INTER_AREA)
        g_seq.append(gt.astype(np.uint8))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow_uv = np.zeros((T - 1, K, 2), dtype=np.float32)
    for t in range(T - 1):
        fl = dis.calc(g_seq[t], g_seq[t + 1], None)  # (Hf, Wf, 2)
        for k in range(K):
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk)):
                continue
            xi = int(np.clip(round(uk), 0, Wf - 1))
            yi = int(np.clip(round(vk), 0, Hf - 1))
            # Malé 3x3 okno pro robustní vzorek toku v poloze kloubu
            patch = fl[max(0, yi - 1):min(Hf, yi + 2), max(0, xi - 1):min(Wf, xi + 2)]
            flow_uv[t, k, 0] = float(np.median(patch[..., 0])) / max(sx, 1e-4)
            flow_uv[t, k, 1] = float(np.median(patch[..., 1])) / max(sy, 1e-4)
    return flow_uv


def dis_flow_joint_consistency_loss_torch(
    uv_proj: "torch.Tensor",
    flow_uv_gt: "torch.Tensor",
    *,
    img_h: float = 1080.0,
) -> "torch.Tensor":
    """Pravidlo 12 (`tok_klouby`): Huberova shoda 2D rychlosti promítnutých kloubů `uv[t+1] - uv[t]`
    s 2D vektorem DIS optického toku videa."""
    if torch is None or uv_proj.shape[0] < 2:
        return uv_proj.new_zeros(())
    duv = (uv_proj[1:] - uv_proj[:-1]) - flow_uv_gt.to(dtype=uv_proj.dtype, device=uv_proj.device)
    err = torch.sqrt(duv.pow(2).sum(dim=-1) + 1e-8) / max(float(img_h), 1.0)
    delta = 0.015
    huber = torch.where(err < delta, 0.5 * err * err / delta, err - 0.5 * delta)
    return huber.mean() * 40.0


def compute_3d_posture_diagnostics(
    pts: np.ndarray,
    q: np.ndarray,
    kp_names: Sequence[str],
    dof_names: Sequence[str],
    *,
    w_still_fl: np.ndarray | None = None,
    fps: float = 30.0,
) -> dict[str, float]:
    """Spočítá 7 klíčových 3D diagnostických metrik pro prohlížeč / editor:
      - `foot_dz_l_cm`, `foot_dz_r_cm`: posun kotníků před (+) / za (-) pánví (dobré: -10 až +10 cm)
      - `foot_y_cm`: výška nejnižšího bodu chodidel nad podlahou y=0 (dobré: -3 až +3 cm)
      - `hand_dz_l_cm`, `hand_dz_r_cm`: posun zápěstí před pánví (dobré: <= +18 cm)
      - `hip_fl_deg`: minimální flexe kyčlí (dobré: >= -5°)
      - `elb_fl_deg`, `protr_deg`: průměrná flexe loktů / protrakce ramen (dobré: < 25° / < 8°)
      - `twist_med_deg`, `twist_max_deg`: zkroucení trupu (ramena vs. pánev v půdorysu, dobré: med <= 12°)
      - `falesny_pohyb_pct`: % kloubů-snímků s 3D zrychlením > 2.5 m/s² při statickém DIS toku (dobré: < 3 %)
    """
    P = np.asarray(pts, dtype=np.float64)
    Q = np.asarray(q, dtype=np.float64)
    T = int(P.shape[0])
    kix = {n: i for i, n in enumerate(kp_names)}
    dix = {n: i for i, n in enumerate(dof_names)}

    # Lokální přední osa postavy z orientace pánve (hip_l -> hip_r kolmo na Y)
    if "hip_l" in kix and "hip_r" in kix:
        pel_mid = 0.5 * (P[:, kix["hip_l"]] + P[:, kix["hip_r"]])
        right_v = P[:, kix["hip_r"]] - P[:, kix["hip_l"]]
        right_xz = np.stack([right_v[:, 0], np.zeros(T), right_v[:, 2]], axis=-1)
        rn = np.linalg.norm(right_xz, axis=-1, keepdims=True)
        right_u = np.where(rn > 1e-4, right_xz / np.maximum(rn, 1e-4), np.array([1.0, 0.0, 0.0]))
        # Dopředný vektor = up(0,1,0) × right_u
        fwd_u = np.stack([right_u[:, 2], np.zeros(T), -right_u[:, 0]], axis=-1)
        # Ověření znaménka dopředné osy pomocí nosu nebo špiček chodidel
        if "nose" in kix and "head_top" in kix:
            dn = P[:, kix["nose"]] - pel_mid
            if float(np.median(np.einsum("ti,ti->t", dn, fwd_u))) < 0.0:
                fwd_u = -fwd_u
    else:
        pel_mid = P.mean(axis=1)
        fwd_u = np.tile(np.array([0.0, 0.0, 1.0]), (T, 1))

    def _dz_cm(kname: str) -> float:
        if kname not in kix:
            return 0.0
        dv = P[:, kix[kname]] - pel_mid
        return round(float(np.median(np.einsum("ti,ti->t", dv, fwd_u)) * 100.0), 1)

    foot_dz_l = _dz_cm("ankle_l")
    foot_dz_r = _dz_cm("ankle_r")
    hand_dz_l = _dz_cm("wrist_l")
    hand_dz_r = _dz_cm("wrist_r")

    foot_k = [kix[n] for n in ("heel_l", "toe_l", "heel_r", "toe_r", "ankle_l", "ankle_r") if n in kix]
    foot_y_cm = round(float(np.median(P[:, foot_k, 1].min(axis=1)) * 100.0), 1) if foot_k else 0.0

    # Kyčle, lokty, protrakce ramen
    hip_vals = [Q[:, dix[n]] for n in ("hip_flexion_l", "hip_flexion_r") if n in dix]
    hip_fl_deg = round(float(np.degrees(np.min(np.concatenate(hip_vals)))), 1) if hip_vals else 0.0

    elb_vals = [Q[:, dix[n]] for n in ("elbow_flexion_l", "elbow_flexion_r") if n in dix]
    elb_fl_deg = round(float(np.degrees(np.mean(np.abs(np.concatenate(elb_vals))))), 1) if elb_vals else 0.0

    protr_vals = [Q[:, dix[n]] for n in ("sternoclavicular_protraction_l", "sternoclavicular_protraction_r") if n in dix]
    protr_deg = round(float(np.degrees(np.mean(np.abs(np.concatenate(protr_vals))))), 1) if protr_vals else 0.0

    # Zkroucení trupu: úhel mezi linií ramen a linií pánve v půdorysu (X, Z)
    if all(n in kix for n in ("hip_l", "hip_r", "shoulder_l", "shoulder_r")):
        uh = P[:, kix["hip_r"]] - P[:, kix["hip_l"]]
        us = P[:, kix["shoulder_r"]] - P[:, kix["shoulder_l"]]
        yaw_h = np.arctan2(uh[:, 2], uh[:, 0])
        yaw_s = np.arctan2(us[:, 2], us[:, 0])
        dy = np.abs(np.degrees(np.arctan2(np.sin(yaw_s - yaw_h), np.cos(yaw_s - yaw_h))))
        twist_med_deg = round(float(np.median(dy)), 1)
        twist_max_deg = round(float(np.max(dy)), 1)
    else:
        twist_med_deg, twist_max_deg = 0.0, 0.0

    # Falešný pohyb (%): klouby-snímky s 3D zrychlením > 2.5 m/s² při statickém DIS toku (w_still > 0.5)
    falesny_pct = 0.0
    if T >= 3:
        acc_mps2 = np.linalg.norm(P[2:] - 2.0 * P[1:-1] + P[:-2], axis=-1) * (float(fps) ** 2)
        if w_still_fl is not None and w_still_fl.shape == (T, P.shape[1]):
            still_m = w_still_fl[1:-1] > 0.5
            if still_m.any():
                falesny_pct = round(float(100.0 * (acc_mps2[still_m] > 2.5).mean()), 1)
        else:
            falesny_pct = round(float(100.0 * (acc_mps2 > 4.0).mean()), 1)

    return {
        "foot_dz_l_cm": foot_dz_l,
        "foot_dz_r_cm": foot_dz_r,
        "foot_y_cm": foot_y_cm,
        "hand_dz_l_cm": hand_dz_l,
        "hand_dz_r_cm": hand_dz_r,
        "hip_fl_deg": hip_fl_deg,
        "elb_fl_deg": elb_fl_deg,
        "protr_deg": protr_deg,
        "twist_med_deg": twist_med_deg,
        "twist_max_deg": twist_max_deg,
        "falesny_pohyb_pct": falesny_pct,
    }


def compute_joint_silhouette_dynamics(
    silhouette_masks: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    grays: Sequence[np.ndarray] | None = None,
    mask_size: tuple[int, int] | None = None,
    src_size: tuple[int, int] | None = None,
    n_vstrips: int = 24,
    radius_frac: float = 0.09,
    ref_change: float = 0.12,
    lam_min: float = 0.04,
    lam_max: float = 22.0,
    a_base_mps2: float = 0.65,
    a_gain_mps2: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rozřeže siluetu **vertikálně** na pásy, změří odečtenou plochu siluety + změnu kontrastu videa
    v vertikálním pásu křivky pro každý kloub a snímek, a z toho odvodí:
      1. `band_change (T, K)`: kombinovaná změna vertikálního pásu siluety a kontrastu videa ∈ [0, 1].
      2. `smooth_strength (T, K)`: **reverzní** síla utažení splinu ∈ [0, 1] (klidný pás → 1.0).
      3. `lam_tk (T, K)`: per-joint, per-frame váha křivosti splinu ∈ [lam_min, lam_max].
      4. `a_max_tk (T, K)`: maximální fyzikálně dovolené zrychlení na křivce [m/s²] v pásu křivky
         — nemůže existovat rapidní zrychlení, pokud se nemění kontrast ani kontura videa v pásu křivky!
    """
    T = len(silhouette_masks)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T == 0 or K == 0:
        z = np.zeros((T, K), dtype=np.float32)
        return (
            z,
            np.full((T, K), 0.5, dtype=np.float32),
            np.full((T, K), float(np.sqrt(lam_min * lam_max)), dtype=np.float32),
            np.full((T, K), float(a_base_mps2 + 0.5 * a_gain_mps2), dtype=np.float32),
        )

    m_bin = np.stack([(np.asarray(m) > 0).astype(np.float32) for m in silhouette_masks], axis=0)  # (T, H, W)
    _, Hm, Wm = m_bin.shape
    sx = 1.0
    sy = 1.0
    if src_size is not None and src_size[0] > 0 and src_size[1] > 0:
        mw, mh = mask_size if mask_size is not None else (Wm, Hm)
        sx = float(mw) / float(src_size[0])
        sy = float(mh) / float(src_size[1])

    # 1) Odečtená plocha siluety mezi sousedními snímky (symmetric difference)
    diff = np.zeros_like(m_bin)
    union = m_bin.copy()
    if T >= 2:
        d_pair = np.abs(m_bin[1:] - m_bin[:-1])
        diff[0] = d_pair[0]
        diff[-1] = d_pair[-1]
        union[0] = np.maximum(m_bin[0], m_bin[1])
        union[-1] = np.maximum(m_bin[-1], m_bin[-2])
        if T >= 3:
            diff[1:-1] = 0.5 * (d_pair[:-1] + d_pair[1:])
            union[1:-1] = np.maximum(m_bin[1:-1], np.maximum(m_bin[:-2], m_bin[2:]))

    # 2) Volitelná změna kontrastu videa mezi sousedními snímky (|ΔI| + |Δ∇I|) v rozlišení masky
    contrast_diff = None
    if grays is not None and len(grays) >= T:
        import cv2
        g_stack = np.empty((T, Hm, Wm), dtype=np.float32)
        for t in range(T):
            g = np.asarray(grays[t], dtype=np.float32)
            if g.ndim == 3:
                g = g.mean(axis=-1)
            if g.shape[0] != Hm or g.shape[1] != Wm:
                g = cv2.resize(g, (Wm, Hm), interpolation=cv2.INTER_AREA)
            if float(g.max()) > 1.5:
                g = g / 255.0
            g_stack[t] = g
        # Lokální prostorový kontrast (hrany): |dI/dx| + |dI/dy|
        grad_x = np.abs(np.diff(g_stack, axis=2, prepend=g_stack[:, :, :1]))
        grad_y = np.abs(np.diff(g_stack, axis=1, prepend=g_stack[:, :1, :]))
        edge_mag = grad_x + grad_y
        contrast_diff = np.zeros((T, Hm, Wm), dtype=np.float32)
        if T >= 2:
            c_pair = 0.55 * np.abs(g_stack[1:] - g_stack[:-1]) + 0.45 * np.abs(edge_mag[1:] - edge_mag[:-1])
            contrast_diff[0] = c_pair[0]
            contrast_diff[-1] = c_pair[-1]
            if T >= 3:
                contrast_diff[1:-1] = 0.5 * (c_pair[:-1] + c_pair[1:])

    # 3) Vertikální rozřezání siluety na pásy (sloupce) + lokální vertikální pás kolem každého kloubu
    nv = max(4, int(n_vstrips))
    band_change = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        ys = np.where(union[t].any(axis=1))[0]
        xs = np.where(union[t].any(axis=0))[0]
        y_top = int(ys[0]) if len(ys) >= 2 else 0
        y_bot = int(ys[-1]) + 1 if len(ys) >= 2 else Hm
        x_lft = int(xs[0]) if len(xs) >= 2 else 0
        x_rgt = int(xs[-1]) + 1 if len(xs) >= 2 else Wm
        bbox_h = max(y_bot - y_top, 16)
        bbox_w = max(x_rgt - x_lft, 16)

        # Vertikální řezy siluety přes šířku postavy: pro každý svislý pás [xs0, xs1]
        vstrip_vals = np.zeros(nv, dtype=np.float32)
        edges_x = np.linspace(x_lft, x_rgt, nv + 1)
        for s_i in range(nv):
            xs0 = max(0, min(Wm - 1, int(round(edges_x[s_i]))))
            xs1 = max(xs0 + 1, min(Wm, int(round(edges_x[s_i + 1]))))
            d_s = float(diff[t, y_top:y_bot, xs0:xs1].sum())
            u_s = float(union[t, y_top:y_bot, xs0:xs1].sum())
            a_s = float((y_bot - y_top) * (xs1 - xs0))
            vstrip_vals[s_i] = float(np.clip(d_s / max(u_s, 0.10 * a_s, 1.0), 0.0, 1.0))

        rad_x = max(4, int(round(max(float(bbox_w) / float(nv) * 1.25, float(radius_frac) * 0.55 * bbox_h))))
        rad_y = max(8, int(round(float(radius_frac) * 1.15 * bbox_h)))

        ii_d = np.pad(diff[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ii_u = np.pad(union[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ii_c = (
            np.pad(contrast_diff[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
            if contrast_diff is not None
            else None
        )
        glob_d = float(ii_d[Hm, Wm]) / max(float(ii_u[Hm, Wm]), 1.0)

        for k in range(K):
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk)):
                band_change[t, k] = float(np.clip(glob_d, 0.0, 1.0))
                continue

            # a) Příslušný vertikální řez siluety pro sloupec x = uk
            s_idx = int(np.clip(np.floor((uk - x_lft) / max(float(bbox_w), 1.0) * nv), 0, nv - 1))
            ch_vstrip = float(vstrip_vals[s_idx])

            # b) Lokální vertikální pás kolem kloubu (úzký v X, delší v Y)
            x0 = max(0, min(Wm - 1, int(round(uk)) - rad_x))
            x1 = max(x0 + 1, min(Wm, int(round(uk)) + rad_x + 1))
            y0 = max(0, min(Hm - 1, int(round(vk)) - rad_y))
            y1 = max(y0 + 1, min(Hm, int(round(vk)) + rad_y + 1))
            area_win = float((x1 - x0) * (y1 - y0))
            d_sum = float(ii_d[y1, x1] - ii_d[y0, x1] - ii_d[y1, x0] + ii_d[y0, x0])
            u_sum = float(ii_u[y1, x1] - ii_u[y0, x1] - ii_u[y1, x0] + ii_u[y0, x0])
            ch_local_sil = float(np.clip(d_sum / max(u_sum, 0.15 * area_win, 1.0), 0.0, 1.0))

            # Kombinace vertikálního řezu siluety a lokálního pásu (55 % lokální pás + 45 % celý vertikální řez)
            ch_sil = 0.55 * ch_local_sil + 0.45 * ch_vstrip

            # c) Změna kontrastu videa v tomto vertikálním pásu křivky
            if ii_c is not None:
                c_sum = float(ii_c[y1, x1] - ii_c[y0, x1] - ii_c[y1, x0] + ii_c[y0, x0])
                # Průměrná změna kontrastu v pásu škálovaná tak, aby ~0.12 ΔI/Δ∇I odpovídalo silnému pohybu
                ch_contrast = float(np.clip((c_sum / max(area_win, 1.0)) * 3.5, 0.0, 1.0))
                # Pokud se nemění ani silueta, ani kontrast videa v pásu -> band_change -> 0!
                band_change[t, k] = float(np.clip(0.65 * ch_sil + 0.35 * ch_contrast, 0.0, 1.0))
            else:
                band_change[t, k] = ch_sil

    # Reverzní mapování: malá odečtená plocha & klidný kontrast v vertikálním pásu -> maximální utažení (1.0)
    ref = max(float(ref_change), 1e-4)
    smooth_strength = (1.0 / (1.0 + (band_change / ref) ** 2)).astype(np.float32)
    lmin = max(float(lam_min), 1e-4)
    lmax = max(float(lam_max), lmin)
    lam_tk = (lmin * np.power(lmax / lmin, smooth_strength)).astype(np.float32)
    # Maximální fyzikálně přípustné zrychlení na křivce [m/s²] řízené změnou kontury/kontrastu v pásu
    a_max_tk = (float(a_base_mps2) + float(a_gain_mps2) * band_change).astype(np.float32)
    return band_change, smooth_strength, lam_tk, a_max_tk


def fit_adaptive_3d_joint_splines(
    P_raw: np.ndarray,
    lam_tk: np.ndarray,
    *,
    a_max_tk: np.ndarray | None = None,
    fps: float = 30.0,
    irls_iters: int = 3,
) -> np.ndarray:
    """Pro každý kloub `k` zvlášť proloží 3D trajektorii váženým kubickým vyhlazovacím splinem
    (Whittaker–Henderson) s iterativním utažením (IRLS) tam, kde zrychlení na křivce překračuje
    fyzikální mez `a_max_tk[t, k]` danou změnou kontury a kontrastu videa v pásu křivky:
        min_P  sum_t ||P_t - P_raw_t||^2 + sum_{t=1}^{T-2} lam_eff[t, k] * ||P_{t+1} - 2 P_t + P_{t-1}||^2

    `P_raw`: `(T, K, 3)`, `lam_tk`: `(T, K)` -> vrací `P_smooth (T, K, 3)` float32.
    """
    P = np.asarray(P_raw, dtype=np.float64)
    lam_base = np.asarray(lam_tk, dtype=np.float64)
    T, K, _ = P.shape
    if T < 3:
        return P.astype(np.float32)

    D2 = np.zeros((T - 2, T), dtype=np.float64)
    idx = np.arange(T - 2)
    D2[idx, idx] = 1.0
    D2[idx, idx + 1] = -2.0
    D2[idx, idx + 2] = 1.0
    I_T = np.eye(T, dtype=np.float64)
    fps2 = float(fps) * float(fps)
    n_it = max(1, int(irls_iters)) if a_max_tk is not None else 1

    P_out = np.empty_like(P)
    for k in range(K):
        w_k = np.maximum(lam_base[1:-1, k], 0.0).copy()
        a_lim_k = np.maximum(np.asarray(a_max_tk[1:-1, k], dtype=np.float64), 0.25) if a_max_tk is not None else None
        for _ in range(n_it):
            A_k = I_T + (D2.T * w_k[None, :]) @ D2
            P_k = np.linalg.solve(A_k, P[:, k, :])
            if a_lim_k is None:
                break
            # Zrychlení na křivce [m/s²]: nemůže existovat rapidní zrychlení bez změny kontrastu/kontury v pásu!
            acc_k = np.linalg.norm(P_k[2:] - 2.0 * P_k[1:-1] + P_k[:-2], axis=-1) * fps2
            excess = np.maximum(acc_k - a_lim_k, 0.0)
            if float(excess.max()) < 1e-3:
                break
            w_k = np.minimum(w_k * (1.0 + 3.5 * (excess / a_lim_k) ** 2), 250.0)
        P_out[:, k, :] = P_k
    return P_out.astype(np.float32)


def smooth_clip_3d_joint_splines(
    clip,
    stride: int = 4,
    lam_spline: float = 0.08,
    ik_steps: int = 35,
    lr: float = 0.03,
    record_samples: bool = True,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    grays: Sequence[np.ndarray] | None = None,
    cams: Sequence | None = None,
    lam_min: float = 0.04,
    lam_max: float = 22.0,
    sil_ref_change: float = 0.12,
):
    """3D Joint-Space Spline Smoothing řízené konturovým videem + IK aplikace zpět na animaci:

      1. Nasampluje 3D pozice všech kloubů avatara v čase přes FK: `P_raw (T, K, 3)`.
      2. Pokud jsou k dispozici konturové masky (`silhouette_masks` + `cams`), spočítá pro každý
         kloub `k` a snímek `t` lokální odečtenou plochu siluety mezi sousedními snímky a z ní
         **reverzní** sílu vyhlazení `smooth_strength[t, k]` a `lam_tk[t, k]` (každý bod se chová
         jinak!). Bez masek odvodí per-joint lokální dynamiku z 3D rychlosti kloubu (reverzně).
      3. Pro každý kloub zvlášť proloží vážený kubický vyhlazovací spline (`fit_adaptive_3d_joint_splines`).
      4. Aplikuje vyhlazené 3D křivky zpět na animaci `(q, root_pos, root_rot)` diferencovatelným IK,
         kde vše mimo křivku (s koridorem a vahou škálovanou per-joint, per-frame dle `smooth_strength`)
         tvoří přímý kvadratický + exponenciální loss.
    Vrací `(smoothed_clip, stats)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn.kin import Kin, rotvec_to_R
    from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl

    T = int(clip.T)
    if T < 5:
        return clip, {"jitter_before_mm": 0.0, "jitter_after_mm": 0.0, "ik_err_mm": 0.0}

    kin = Kin()
    kp_names = list(kin.kp_names)
    K = len(kp_names)
    kix = {n: i for i, n in enumerate(kp_names)}
    q0 = torch.tensor(clip.q, dtype=torch.float32)
    rp0 = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr0_mat = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H = torch.full((T,), float(clip.height), dtype=torch.float32)
    lo = kin.rom_lo.to(torch.float32)
    hi = kin.rom_hi.to(torch.float32)

    # 1) Nasamplování 3D pozic všech kloubů v čase
    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(rr0_mat, rp0, q0, H)
        P_raw = kin.keypoints(Rw0, Pw0, sf0, H)  # (T, K, 3)

    def _jitter_mm(P: torch.Tensor) -> float:
        if P.shape[0] < 3:
            return 0.0
        acc = P[2:] - 2.0 * P[1:-1] + P[:-2]
        return round(float(acc.norm(dim=-1).mean().item() * 1000.0), 2)

    jitter_before = _jitter_mm(P_raw)
    P_raw_np = P_raw.cpu().numpy()

    # 2) Per-joint, per-frame síla vyhlazení (reverzně k odečtené ploše siluety z videa)
    sil_driven = False
    if silhouette_masks is not None and len(silhouette_masks) >= T and cams is not None:
        cam_list = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        gR = np.asarray(clip.ground_R, dtype=np.float64)
        gsh = np.asarray(clip.ground_shift, dtype=np.float64)
        gd_vec = np.array([0.0, float(clip.ground_d), 0.0], dtype=np.float64)
        uv_j = np.zeros((T, K, 2), dtype=np.float32)
        for t in range(T):
            pw = (P_raw_np[t].astype(np.float64) + gsh - gd_vec) @ gR
            uv_t, _ = cam_list[t].project(pw)
            uv_j[t] = uv_t.astype(np.float32)
        src_sz = (int(getattr(cam_list[0], "width", 0)), int(getattr(cam_list[0], "height", 0)))
        sil_change, smooth_strength, lam_tk, a_max_tk = compute_joint_silhouette_dynamics(
            silhouette_masks[:T],
            uv_j,
            grays=grays[:T] if (grays is not None and len(grays) >= T) else None,
            src_size=src_sz if (src_sz[0] > 0 and src_sz[1] > 0) else None,
            ref_change=sil_ref_change,
            lam_min=lam_min,
            lam_max=lam_max,
        )
        # Doplnit grid DIS pixel-flow stillness: kde v čtvercích videa není pixel flow ani kontrast -> tvrdé zamknutí křivky!
        w_still_fl_arr = np.zeros((T, K), dtype=np.float32)
        if grays is not None and len(grays) >= T:
            _, w_still_fl_arr = compute_grid_pixel_flow_stillness(
                grays[:T],
                uv_j,
                silhouette_masks=silhouette_masks[:T],
                src_size=src_sz if (src_sz[0] > 0 and src_sz[1] > 0) else None,
            )
            smooth_strength = np.maximum(smooth_strength, w_still_fl_arr)
            lam_tk = np.maximum(lam_tk, 0.5 + 65.0 * (w_still_fl_arr ** 2)).astype(np.float32)
            a_max_tk = np.minimum(a_max_tk, 0.15 + 14.0 * (1.0 - w_still_fl_arr)).astype(np.float32)
        sil_driven = True
    else:
        w_still_fl_arr = np.zeros((T, K), dtype=np.float32)
        # Fallback bez masek: per-joint reverzní dynamika podle lokální 3D rychlosti každého kloubu
        vel = np.zeros((T, K), dtype=np.float32)
        if T >= 2:
            dv = np.linalg.norm(np.diff(P_raw_np, axis=0), axis=-1) * float(clip.fps)
            vel[0] = dv[0]
            vel[-1] = dv[-1]
            if T >= 3:
                vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        sil_change = np.clip(vel / 1.5, 0.0, 1.0).astype(np.float32)
        smooth_strength = (1.0 / (1.0 + (vel / 0.45) ** 2)).astype(np.float32)
        scale_lam = max(float(lam_spline) / 0.08, 0.25)
        lmin = max(float(lam_min) * scale_lam, 1e-3)
        lmax = max(float(lam_max) * scale_lam, lmin)
        lam_tk = (lmin * np.power(lmax / lmin, smooth_strength)).astype(np.float32)
        a_max_tk = (0.65 + 18.0 * sil_change).astype(np.float32)

    # 3) Utažení dolních končetin proti poskakování při chůzi + proložení váženým kubickým splinem + IRLS
    leg_kp_idx = [
        i for i, n in enumerate(kp_names)
        if n.startswith(("knee_", "ankle_", "heel_", "toe_"))
    ]
    if leg_kp_idx:
        lam_tk[:, leg_kp_idx] = np.minimum(lam_tk[:, leg_kp_idx] * 2.5, 45.0)
        a_max_tk[:, leg_kp_idx] = np.maximum(a_max_tk[:, leg_kp_idx] * 0.65, 0.50)
        smooth_strength[:, leg_kp_idx] = np.clip(smooth_strength[:, leg_kp_idx] * 1.15 + 0.10, 0.0, 1.0)
    P_sm_np = fit_adaptive_3d_joint_splines(P_raw_np, lam_tk, a_max_tk=a_max_tk, fps=float(clip.fps), irls_iters=3)

    # Zachovat ukotvení opěrných chodidel v kontaktu (pata/špička nesmí podklouznout kvůli vyhlazení)
    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        cf = np.asarray(clip.contact_feet, dtype=bool)
        for side_i, f_pair in enumerate((("heel_l", "toe_l"), ("heel_r", "toe_r"))):
            m = cf[:, side_i]
            i = 0
            while i < T:
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j < T and m[j]:
                    j += 1
                if (j - i) >= 2:
                    for fn in f_pair:
                        if fn in kix:
                            ki = kix[fn]
                            med_xyz = np.median(P_raw_np[i:j, ki, :], axis=0)
                            P_sm_np[i:j, ki, :] = med_xyz
                            smooth_strength[i:j, ki] = 1.0
                i = j
    P_smooth = torch.tensor(P_sm_np, dtype=torch.float32)
    s_t = torch.tensor(smooth_strength, dtype=torch.float32)  # (T, K) ∈ [0, 1]
    a_max_t = torch.tensor(a_max_tk, dtype=torch.float32)     # (T, K) [m/s²]
    ws_fl_t = torch.tensor(w_still_fl_arr, dtype=torch.float32)  # (T, K) ∈ [0, 1] DIS pixel-flow stillness
    fps2 = float(clip.fps) * float(clip.fps)

    # Pokud je trajektorie už v rámci 0.3 mm na vyhlazené křivce a bez nadměrného zrychlení, netřeba hýbat rigem
    max_dev_init = float((P_raw - P_smooth).norm(dim=-1).max().item())
    max_acc_ex_init = float(
        torch.relu((P_raw[2:] - 2.0 * P_raw[1:-1] + P_raw[:-2]).norm(dim=-1) * fps2 - a_max_t[1:-1]).max().item()
    )
    if max_dev_init < 3e-4 and max_acc_ex_init < 1e-2:
        new_meta = dict(clip.meta)
        if record_samples:
            new_meta["joint_spline_3d"] = {
                "n_frames": T, "n_joints": K, "silhouette_driven": sil_driven,
                "mean_sil_change": round(float(sil_change.mean()), 4),
                "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
                "jitter_before_mm": jitter_before, "jitter_after_mm": jitter_before, "ik_err_mm": 0.0,
            }
        return MotionClip(
            frames=clip.frames.copy(), fps=clip.fps, q=clip.q.copy(),
            root_pos=clip.root_pos.copy(), root_rot=clip.root_rot.copy(),
            height=clip.height, ground_R=clip.ground_R.copy(),
            ground_shift=clip.ground_shift.copy(), ground_d=float(clip.ground_d),
            contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
            contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
            solver=clip.solver, meta=new_meta,
        ), {
            "jitter_before_mm": jitter_before, "jitter_after_mm": jitter_before,
            "ik_err_mm": 0.0, "silhouette_driven": sil_driven,
            "mean_sil_change": round(float(sil_change.mean()), 4),
            "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
        }

    # 4) Diferencovatelné 3D-joint IK: vycentrovaná báze (nulová bias chyba u okrajů pro nenulové root_pos!)
    ik_stride = max(2, min(int(stride), 2))
    B_ik = _bspline_basis(T, stride=ik_stride)
    q_mean = q0.mean(dim=0, keepdim=True)
    rp_mean = rp0.mean(dim=0, keepdim=True)
    q_ctrl = _fit_ctrl(B_ik, q0 - q_mean, lam=1e-4).detach().requires_grad_(True)
    rp_ctrl = _fit_ctrl(B_ik, rp0 - rp_mean, lam=1e-4).detach().requires_grad_(True)
    drot_ctrl = torch.zeros((B_ik.shape[1], 3), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [q_ctrl], "lr": lr * 0.65},
        {"params": [rp_ctrl], "lr": lr * 0.30},
        {"params": [drot_ctrl], "lr": lr * 0.20},
    ], eps=1e-4)

    # Per-joint, per-frame koridor a váha: vysoká smooth_strength -> přísný úzký koridor (3 mm) a 5.7× vyšší váha
    tol_tk = (0.018 - 0.015 * s_t).clamp(min=0.0025)  # (T, K) v metrech
    w_tk = 0.35 + 1.65 * s_t                           # (T, K)

    for _ in range(int(ik_steps)):
        opt.zero_grad()
        q_c = torch.clamp(q_mean + B_ik @ q_ctrl, lo, hi)
        rp_c = rp_mean + B_ik @ rp_ctrl
        R_c = rr0_mat @ rotvec_to_R(B_ik @ drot_ctrl)
        Rw, Pw, sf = kin.fk(R_c, rp_c, q_c, H)
        P_cur = kin.keypoints(Rw, Pw, sf, H)
        # Vše co je mimo vyhlazenou 3D křivku (dle per-joint/per-frame síly vyhlazení) je přímý loss
        dist_sq = (P_cur - P_smooth).pow(2).sum(dim=-1)
        dist_curve = torch.sqrt(dist_sq + 1e-10)
        l_3d = (w_tk * dist_sq).mean()
        l_out_curve = (w_tk * torch.expm1(torch.clamp(60.0 * torch.relu(dist_curve - tol_tk), 0.0, 4.0))).mean()
        # Zrychlení na křivce [m/s²] s ohledem na změnu kontury/kontrastu videa v pásu křivky:
        # nemůže existovat rapidní zrychlení, pokud se nemění kontrast/kontura v pásu!
        acc_vec = P_cur[2:] - 2.0 * P_cur[1:-1] + P_cur[:-2]
        acc_sq = acc_vec.pow(2).sum(dim=-1)
        acc_mps2 = torch.sqrt(acc_sq + 1e-12) * fps2
        ex_acc = torch.relu(acc_mps2 - a_max_t[1:-1])
        l_acc_contrast = (
            w_tk[1:-1] * (0.04 * ex_acc * ex_acc + 0.15 * torch.expm1(torch.clamp(0.35 * ex_acc, 0.0, 4.0)))
        ).mean()
        # Extra tvrdý červený-spline loss: prudké zrychlení tam, kde DIS pixel-flow nic nedetekuje!
        ex_red_nf = torch.relu(acc_mps2 - 0.55)
        l_red_nf = (
            ws_fl_t[1:-1] * (0.08 * ex_red_nf.pow(2) + 0.25 * torch.expm1(torch.clamp(0.45 * ex_red_nf, 0.0, 3.5)))
        ).mean()
        l_acc_p = (s_t[1:-1] * acc_sq).mean()
        l_acc_q = (q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]).pow(2).mean()
        l_reg = 0.015 * (q_c - q0).pow(2).mean() + 0.05 * (B_ik @ drot_ctrl).pow(2).mean()
        loss = 100.0 * l_3d + 1.5 * l_out_curve + 1.2 * l_acc_contrast + 1.2 * l_red_nf + 40.0 * l_acc_p + 1.0 * l_acc_q + l_reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        q_f = torch.clamp(q_mean + B_ik @ q_ctrl, lo, hi)
        rp_f = rp_mean + B_ik @ rp_ctrl
        R_f = rr0_mat @ rotvec_to_R(B_ik @ drot_ctrl)
        Rw_f, Pw_f, sf_f = kin.fk(R_f, rp_f, q_f, H)
        P_final = kin.keypoints(Rw_f, Pw_f, sf_f, H)

    jitter_after = _jitter_mm(P_final)
    ik_err_mm = round(float((P_final - P_smooth).norm(dim=-1).mean().item() * 1000.0), 2)
    rr_final = Rotation.from_matrix(R_f.cpu().numpy()).as_rotvec().astype(np.float64)

    new_meta = dict(clip.meta)
    if record_samples:
        new_meta["joint_spline_3d"] = {
            "n_frames": T,
            "n_joints": K,
            "silhouette_driven": sil_driven,
            "mean_sil_change": round(float(sil_change.mean()), 4),
            "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
            "jitter_before_mm": jitter_before,
            "jitter_after_mm": jitter_after,
            "ik_err_mm": ik_err_mm,
        }

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_f.cpu().numpy().astype(np.float64),
        root_pos=rp_f.cpu().numpy().astype(np.float64),
        root_rot=rr_final,
        height=clip.height,
        ground_R=clip.ground_R.copy(),
        ground_shift=clip.ground_shift.copy(),
        ground_d=float(clip.ground_d),
        contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
        solver=clip.solver,
        meta=new_meta,
    )
    return out_clip, {
        "jitter_before_mm": jitter_before,
        "jitter_after_mm": jitter_after,
        "ik_err_mm": ik_err_mm,
        "silhouette_driven": sil_driven,
        "mean_sil_change": round(float(sil_change.mean()), 4),
        "mean_smooth_strength": round(float(smooth_strength.mean()), 4),
    }


def refine_clip_physics(
    clip,
    template=None,
    steps: int = 45,
    lr: float = 0.025,
    w_coll: float = 12.0,
    w_foot: float = 12.0,
    w_smooth: float = 1.5,
    w_anchor: float = 0.35,
    w_lat: float = 1.5,
    uv_obs: np.ndarray | None = None,
    w_obs: np.ndarray | None = None,
    cams: Sequence | None = None,
    w_reproj: float = 6.0,
    smooth_3d_spline: bool = True,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    grays: Sequence[np.ndarray] | None = None,
):
    """Diferencovatelný fyzikální post-refiner nad `MotionClip` (PyTorch `Kin` + self-collision + mapa chůze).

    Odstraní průniky končetin/trupu (`coll -> ~0 mm`) se směrovou laterální preferencí pro paže a zklidní
    mapu došlapů chodidel při zachování 2D kotvy (`uv_obs`, `cams`) a `ground_*` / `contact_pts` metadat.
    Vrací `(refined_clip, stats)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn.kin import Kin

    torch.set_num_threads(4)
    kin = Kin()
    kp_names = list(kin.kp_names)
    T = clip.T

    q0 = torch.tensor(clip.q, dtype=torch.float32)
    rp0 = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr0 = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H = torch.full((T,), float(clip.height), dtype=torch.float32)
    lo = kin.rom_lo.to(torch.float32)
    hi = kin.rom_hi.to(torch.float32)

    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        cf_t = torch.tensor(np.asarray(clip.contact_feet, dtype=np.float32))
    else:
        cf_t = None

    # Volitelná 2D reprojekční kotva (brání odtažení končetin od 2D klíčových bodů z videa)
    use_reproj = uv_obs is not None and cams is not None and float(w_reproj) > 0.0
    if use_reproj:
        cam_list = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        uv_t = torch.tensor(np.asarray(uv_obs[:T], dtype=np.float32))
        if w_obs is not None:
            w2_t = torch.tensor(np.asarray(w_obs[:T], dtype=np.float32))
        else:
            w2_t = torch.isfinite(uv_t).all(dim=-1).to(torch.float32)
        uv_t = torch.nan_to_num(uv_t, nan=0.0, posinf=0.0, neginf=0.0)
        gR_t = torch.tensor(np.asarray(clip.ground_R, dtype=np.float32))
        gsh_t = torch.tensor(np.asarray(clip.ground_shift, dtype=np.float32))
        gd_vec = torch.tensor([0.0, float(clip.ground_d), 0.0], dtype=torch.float32)
        R_cw_t = torch.tensor(np.stack([c.R for c in cam_list[:T]]), dtype=torch.float32)
        t_cw_t = torch.tensor(np.stack([c.t for c in cam_list[:T]]), dtype=torch.float32)
        f_t = torch.tensor([float(c.f) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        cx_t = torch.tensor([float(c.cx) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        cy_t = torch.tensor([float(c.cy) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        img_h_t = torch.tensor([max(float(c.height), 1.0) for c in cam_list[:T]], dtype=torch.float32)[:, None]
        if float(w2_t.sum()) < 1.0:
            use_reproj = False

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(rr0, rp0, q0, H)
        kp_init = kin.keypoints(Rw0, Pw0, sf0, H).cpu().numpy()

    # Volitelný segmentově citlivý exponenciální loss za průnik/únik projekce avatara za konturu
    # + grid DIS pixel-flow stillness freeze (zastaví naklápění při statickém stání!)
    use_contour_esc = silhouette_masks is not None and len(silhouette_masks) >= T and cams is not None
    use_flow_still = grays is not None and len(grays) >= T and cams is not None and T >= 2
    d_out_t = None
    kp_part_t = None
    esc_cam_params = None
    w_still_t = None
    torso_dof_idx = [
        i for i, d_ in enumerate(kin.t.dofs)
        if d_.name in ("lumbar_bend", "lumbar_flexion", "lumbar_twist", "thoracic_bend", "thoracic_flexion", "thoracic_twist")
    ]
    if use_contour_esc or use_flow_still:
        cam_list_e = [cams] * T if not isinstance(cams, (list, tuple)) else (list(cams) if len(cams) >= T else [cams[0]] * T)
        gR_e_np = np.asarray(clip.ground_R, dtype=np.float64)
        gsh_e_np = np.asarray(clip.ground_shift, dtype=np.float64)
        gd_e_np = np.array([0.0, float(clip.ground_d), 0.0], dtype=np.float64)
        iw_e = float(max(getattr(cam_list_e[0], "width", 640.0), 1.0))
        ih_e = float(max(getattr(cam_list_e[0], "height", 480.0), 1.0))
        esc_cam_params = (
            torch.tensor(gR_e_np, dtype=torch.float32),
            torch.tensor(gsh_e_np, dtype=torch.float32),
            torch.tensor(gd_e_np, dtype=torch.float32),
            torch.tensor(np.stack([c.R for c in cam_list_e[:T]]), dtype=torch.float32),
            torch.tensor(np.stack([c.t for c in cam_list_e[:T]]), dtype=torch.float32),
            torch.tensor([float(c.f) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            torch.tensor([float(c.cx) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            torch.tensor([float(c.cy) for c in cam_list_e[:T]], dtype=torch.float32)[:, None],
            iw_e,
            ih_e,
        )
        if use_contour_esc:
            from avatar_one.sdk.fit.contour_slices import (
                compute_outer_distance_field,
                compute_signed_distance_field,
                keypoint_part_indices,
            )
            d_out_arr = np.stack([compute_outer_distance_field(m) for m in silhouette_masks[:T]], axis=0)
            sdf_arr = np.stack([compute_signed_distance_field(m) for m in silhouette_masks[:T]], axis=0)
            d_out_t = torch.tensor(d_out_arr, dtype=torch.float32)
            sdf_t = torch.tensor(sdf_arr, dtype=torch.float32)
            kp_part_t = torch.tensor(keypoint_part_indices(kp_names), dtype=torch.long)
        else:
            sdf_t = None
        flow_uv_t = None
        if use_flow_still:
            uv_init = np.zeros((T, len(kp_names), 2), dtype=np.float32)
            for t in range(T):
                pw_t = (kp_init[t].astype(np.float64) + gsh_e_np - gd_e_np) @ gR_e_np
                uv_init[t] = cam_list_e[t].project(pw_t)[0].astype(np.float32)
            _, ws_fl = compute_grid_pixel_flow_stillness(
                grays[:T],
                uv_init,
                silhouette_masks=silhouette_masks[:T] if use_contour_esc else None,
                src_size=(int(iw_e), int(ih_e)),
            )
            w_still_t = torch.tensor(ws_fl, dtype=torch.float32)
            flow_uv_np = compute_dis_flow_at_joints(grays[:T], uv_init, src_size=(int(iw_e), int(ih_e)))
            flow_uv_t = torch.tensor(flow_uv_np, dtype=torch.float32)
    else:
        sdf_t = None
        flow_uv_t = None

    _, coll_before = capsule_self_collision_np(kp_init, kp_names, height=float(clip.height))
    _, _, foot_before = extract_footprints_and_loss_np(kp_init, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    from avatar_one.sdk.core.bspline import _bspline_basis, _fit_ctrl

    # Detekce kontaktních úseků pro tvrdé zamčení (X, Z) opěrného chodidla bez podkluzování
    kix = {n: i for i, n in enumerate(kp_names)}
    f_names = ("heel_l", "toe_l", "heel_r", "toe_r")
    has_feet = all(fn in kix for fn in f_names)
    f_idx_t = torch.tensor([kix[fn] for fn in f_names], dtype=torch.long) if has_feet else None
    f_anchor_xz = None
    f_lock_w = None
    y_floor_ref = 0.0
    if has_feet:
        F_init = kp_init[:, [kix[fn] for fn in f_names], :]  # (T, 4, 3)
        y_floor_ref = float(np.percentile(F_init[:, :, 1].min(axis=1), 10))
        if cf_t is not None:
            c_side = (cf_t.numpy() > 0.5)  # (T, 2)
        else:
            c_side = np.zeros((T, 2), dtype=bool)
            for s_i, (hi_l, ti_l) in enumerate(((0, 1), (2, 3))):
                fy = np.minimum(F_init[:, hi_l, 1], F_init[:, ti_l, 1])
                fv = np.zeros(T, dtype=np.float32)
                if T > 1:
                    df = np.linalg.norm(np.diff(F_init[:, hi_l, [0, 2]], axis=0), axis=-1) * float(clip.fps)
                    fv[1:] = df
                    fv[0] = df[0]
                c_side[:, s_i] = (fy < y_floor_ref + 0.05) & (fv < 0.35)
        anch = F_init[:, :, [0, 2]].copy().astype(np.float32)
        lw = np.zeros((T, 4), dtype=np.float32)
        for s_i, pair_fi in enumerate(((0, 1), (2, 3))):
            m = c_side[:, s_i]
            i = 0
            while i < T:
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j < T and m[j]:
                    j += 1
                if (j - i) >= 2:
                    for fi in pair_fi:
                        med_xz = np.median(F_init[i:j, fi, [0, 2]], axis=0)
                        anch[i:j, fi] = med_xz
                        lw[i:j, fi] = 1.0
                i = j
        f_anchor_xz = torch.tensor(anch, dtype=torch.float32)
        f_lock_w = torch.tensor(lw, dtype=torch.float32)

    # Dvourychlostní kubická C² B-spline na q (utažené nohy stride=4 proti poskakování!) + jemný posun pánve dpel
    leg_idx = [i for i, d_ in enumerate(kin.t.dofs) if d_.name.startswith(("hip_", "knee_", "ankle_"))]
    leg_set = set(leg_idx)
    up_idx = [i for i in range(q0.shape[1]) if i not in leg_set]
    B_lo = _bspline_basis(T, stride=5)
    B_hi = _bspline_basis(T, stride=4)
    q_up_ctrl = _fit_ctrl(B_lo, q0[:, up_idx]).detach().requires_grad_(True)
    q_leg_ctrl = _fit_ctrl(B_hi, q0[:, leg_idx]).detach().requires_grad_(True)
    dpel_ctrl = torch.zeros((B_lo.shape[1], 3), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [q_up_ctrl, q_leg_ctrl], "lr": lr},
        {"params": [dpel_ctrl], "lr": lr * 0.25},
    ])

    for _ in range(int(steps)):
        opt.zero_grad()
        q_raw = torch.empty_like(q0)
        q_raw[:, up_idx] = B_lo @ q_up_ctrl
        q_raw[:, leg_idx] = B_hi @ q_leg_ctrl
        q_c = torch.clamp(q_raw, lo, hi)
        dpel = B_lo @ dpel_ctrl
        rp_cur = rp0 + dpel
        Rw, Pw, sf = kin.fk(rr0, rp_cur, q_c, H)
        kp = kin.keypoints(Rw, Pw, sf, H)  # (T, K, 3)

        l_coll = capsule_self_collision_torch(kp, kp_names, height=float(clip.height), margin_m=0.002)
        l_lat = arm_torso_lateral_repulsion_torch(kp, kp_names, height=float(clip.height), margin_m=0.002) if w_coll > 0.0 and w_lat > 0.0 else q_c.new_zeros(())
        l_foot = footprint_map_loss_torch(kp, kp_names, contact_feet=cf_t, horiz_axes=(0, 2))
        # Tvrdý foot-lock opěrných chodidel (X, Y, Z) + anti-bounce utažení nohou k podlaze
        if has_feet and f_idx_t is not None and f_anchor_xz is not None and f_lock_w is not None:
            F_cur = kp[:, f_idx_t, :]  # (T, 4, 3)
            h_fl = F_cur[:, :, 1] - y_floor_ref
            if float(f_lock_w.sum()) > 0.5:
                exz = (F_cur[:, :, [0, 2]] - f_anchor_xz).pow(2).sum(dim=-1)
                ey = h_fl.pow(2)
                l_foot = l_foot + 3.0 * (f_lock_w * exz).sum() / f_lock_w.sum().clamp(min=1.0)
                l_foot = l_foot + 4.0 * (f_lock_w * ey).sum() / f_lock_w.sum().clamp(min=1.0)
                if T > 1:
                    lw_m = torch.minimum(f_lock_w[1:], f_lock_w[:-1])
                    if float(lw_m.sum()) > 0.5:
                        vxz = (F_cur[1:, :, [0, 2]] - F_cur[:-1, :, [0, 2]]).pow(2).sum(dim=-1)
                        vy = (F_cur[1:, :, 1] - F_cur[:-1, :, 1]).pow(2)
                        l_foot = l_foot + 9.0 * (lw_m * vxz).sum() / lw_m.sum().clamp(min=1.0)
                        l_foot = l_foot + 6.0 * (lw_m * vy).sum() / lw_m.sum().clamp(min=1.0)
            if T >= 3:
                # Anti-bounce: potlačení vertikálního poskakování chodidel v čase
                acc_fy = F_cur[2:, :, 1] - 2.0 * F_cur[1:-1, :, 1] + F_cur[:-2, :, 1]
                l_foot = l_foot + 10.0 * (acc_fy * acc_fy).mean()
            l_foot = l_foot + 5.0 * torch.relu(-h_fl - 0.004).pow(2).mean() + 4.0 * torch.relu(h_fl.amin(dim=-1) - 0.004).pow(2).mean()
        # Standing knee-vs-ankle loss + sin/cos vazba + boční vycentrování hlavy/trupu/pánve/paží/zápěstí na střed těžiště
        l_foot = l_foot + 0.35 * standing_knee_ankle_loss_torch(kp, kp_names, fps=float(clip.fps))
        l_foot = l_foot + 0.50 * head_feet_pelvis_shoulder_coupling_loss_torch(kp, kp_names, height=float(clip.height))
        l_foot = l_foot + 0.60 * com_lateral_centering_loss_torch(kp, kp_names)

        l_anch = ((q_c - q0) ** 2).mean() + 2.5 * (dpel * dpel).mean()
        if T >= 3:
            acc_q = q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]
            l_sm = (acc_q * acc_q).mean() + 1.8 * (acc_q[:, leg_idx] * acc_q[:, leg_idx]).mean()
        else:
            l_sm = q_c.new_zeros(())

        loss = w_coll * (l_coll + w_lat * l_lat) + w_foot * l_foot + w_smooth * l_sm + w_anchor * l_anch
        if use_reproj:
            kp_w = (kp + gsh_t - gd_vec) @ gR_t
            pc = torch.einsum("tij,tkj->tki", R_cw_t, kp_w) + t_cw_t[:, None, :]
            z_c = pc[..., 2].clamp(min=0.15)
            uv = torch.stack([f_t * pc[..., 0] / z_c + cx_t, f_t * pc[..., 1] / z_c + cy_t], dim=-1)
            d2 = (uv - uv_t).norm(dim=-1) / img_h_t
            h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
            l_rep = (w2_t * h2).sum() / w2_t.sum().clamp(min=1.0)
            loss = loss + float(w_reproj) * l_rep
        # Pravidlo 11 (otocka): strop 160°/s pro rotaci kořene + zrychlení pánve pel_a > 2 m/s²
        loss = loss + 0.6 * root_rotation_and_pelvis_smoothness_loss_torch(rr0, rp_cur, fps=float(clip.fps))
        if esc_cam_params is not None and (use_contour_esc or use_flow_still):
            gR_e, gsh_e, gd_e, Rcw_e, tcw_e, f_e, cx_e, cy_e, iw_e, ih_e = esc_cam_params
            kp_we = (kp + gsh_e - gd_e) @ gR_e
            pce = torch.einsum("tij,tkj->tki", Rcw_e, kp_we) + tcw_e[:, None, :]
            ze = pce[..., 2].clamp(min=0.15)
            uve = torch.stack([f_e * pce[..., 0] / ze + cx_e, f_e * pce[..., 1] / ze + cy_e], dim=-1)
            if use_contour_esc and d_out_t is not None and kp_part_t is not None:
                from avatar_one.sdk.fit.contour_slices import (
                    segment_contour_escape_loss_torch,
                    skeleton_inside_margin_loss_torch,
                )
                l_esc, _ = segment_contour_escape_loss_torch(uve, d_out_t, kp_part_t, img_w=iw_e, img_h=ih_e)
                loss = loss + 3.5 * l_esc
                if sdf_t is not None:
                    l_kostra = skeleton_inside_margin_loss_torch(uve, sdf_t, img_w=iw_e, img_h=ih_e, margin_norm=0.012)
                    loss = loss + 2.0 * l_kostra
            if use_flow_still and w_still_t is not None:
                l_still_fl = still_flow_freeze_and_overlay_loss_torch(
                    kp, q_c, uve, w_still_t, torso_dof_idx, fps=float(clip.fps), img_h=ih_e,
                )
                dis_fn_hp = None
                if flow_uv_t is not None:
                    hp_px = (uve[:, :, 1].amax(dim=-1) - uve[:, :, 1].amin(dim=-1)).detach().clamp(min=32.0)
                    hp_pair = 0.5 * (hp_px[1:] + hp_px[:-1])
                    dis_fn_hp = torch.sqrt(flow_uv_t.pow(2).sum(dim=-1) + 1e-8).mean(dim=-1) / hp_pair
                l_grav_fp = gravity_floor_projection_loss_torch(
                    kp, w_still=w_still_t, dis_flow_norm_hp=dis_fn_hp, fps=float(clip.fps),
                )
                loss = loss + 4.0 * l_still_fl + 1.0 * l_grav_fp
                if flow_uv_t is not None:
                    l_tok_k = dis_flow_joint_consistency_loss_torch(uve, flow_uv_t, img_h=ih_e)
                    loss = loss + 1.5 * l_tok_k

        loss.backward()
        opt.step()

    with torch.no_grad():
        q_raw_f = torch.empty_like(q0)
        q_raw_f[:, up_idx] = B_lo @ q_up_ctrl
        q_raw_f[:, leg_idx] = B_hi @ q_leg_ctrl
        q_final = torch.clamp(q_raw_f, lo, hi).cpu().numpy().astype(np.float64)
        rp_final = (rp0 + B_lo @ dpel_ctrl).cpu().numpy().astype(np.float64)
        Rw1, Pw1, sf1 = kin.fk(rr0, torch.tensor(rp_final, dtype=torch.float32), torch.tensor(q_final, dtype=torch.float32), H)
        kp_after = kin.keypoints(Rw1, Pw1, sf1, H).cpu().numpy()
    _, coll_after = capsule_self_collision_np(kp_after, kp_names, height=float(clip.height))
    _, _, foot_after = extract_footprints_and_loss_np(kp_after, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_final,
        root_pos=rp_final,
        root_rot=clip.root_rot.copy(),
        height=clip.height,
        ground_R=clip.ground_R.copy(),
        ground_shift=clip.ground_shift.copy(),
        ground_d=float(clip.ground_d),
        contact_pts=clip.contact_pts.copy() if clip.contact_pts is not None else None,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
        solver=clip.solver,
        meta=dict(clip.meta),
    )
    stats = {
        "coll_before_mm": coll_before["max_pen_mm"],
        "coll_after_mm": coll_after["max_pen_mm"],
        "foot_slip_before_mm": foot_before["slip_mm"],
        "foot_slip_after_mm": foot_after["slip_mm"],
        "walk_score_before": foot_before["walk_map_score"],
        "walk_score_after": foot_after["walk_map_score"],
    }
    if smooth_3d_spline and T >= 5:
        out_clip, sp_stats = smooth_clip_3d_joint_splines(
            out_clip,
            stride=4,
            lam_spline=0.08,
            ik_steps=30,
            silhouette_masks=silhouette_masks,
            grays=grays,
            cams=cams,
        )
        stats["joint_3d_jitter_before_mm"] = sp_stats["jitter_before_mm"]
        stats["joint_3d_jitter_after_mm"] = sp_stats["jitter_after_mm"]
        stats["joint_3d_ik_err_mm"] = sp_stats["ik_err_mm"]
        stats["joint_3d_silhouette_driven"] = sp_stats.get("silhouette_driven", False)
        stats["joint_3d_mean_sil_change"] = sp_stats.get("mean_sil_change", 0.0)
        stats["joint_3d_mean_smooth_strength"] = sp_stats.get("mean_smooth_strength", 0.5)
    return out_clip, stats
