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
    ("forearm_l", "torso"): 0.015,
    ("forearm_r", "torso"): 0.015,
    ("forearm_l", "thigh_l"): 0.020,
    ("forearm_r", "thigh_r"): 0.020,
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

    cf_kin = np.zeros((T, 2), dtype=bool)
    for s_i, fpos in enumerate((fl, fr)):
        fy = fpos[:, up_axis]
        y_low = fy < (float(np.percentile(fy, 25)) + 0.065)
        vel = np.zeros(T, dtype=np.float64)
        vel[:-1] = np.linalg.norm(np.diff(fpos[:, [hx, hz]], axis=0), axis=-1) / dt
        vel[-1] = vel[-2]
        cf_kin[:, s_i] = y_low & (vel < 0.45)
    if contact_feet is not None and len(contact_feet) == T:
        cf_in = np.asarray(contact_feet, dtype=bool)
        cf = cf_in & cf_kin
        if int(cf.sum()) < 2:
            cf = cf_in
    else:
        cf = cf_kin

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
    obs_w: "torch.Tensor | None" = None,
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
    # Pozorované ruce (oranžové 2D detekce) nesmí závaží stahovat zpět k ramenům — platí jen pro nepozorované!
    unobs_l = (1.0 - (obs_w[..., kix["wrist_l"]] / 0.45).clamp(0.0, 1.0)) if obs_w is not None else kp3d.new_ones(wl.shape[:-1])
    unobs_r = (1.0 - (obs_w[..., kix["wrist_r"]] / 0.45).clamp(0.0, 1.0)) if obs_w is not None else kp3d.new_ones(wr.shape[:-1])
    mw_l = mw_eff * unobs_l
    mw_r = mw_eff * unobs_r
    c_eff = (com_num + mw_l.unsqueeze(-1) * wl + mw_r.unsqueeze(-1) * wr) / (com_den + mw_l + mw_r).unsqueeze(-1).clamp(min=1e-6)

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
        (unobs_l * weight_amp * ex_wl * ex_wl * (1.0 + 2.0 * (ex_wl / w_ref).pow(2))).mean()
        + (unobs_r * weight_amp * ex_wr * ex_wr * (1.0 + 2.0 * (ex_wr / w_ref).pow(2))).mean()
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
