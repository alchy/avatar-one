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
    r_sum = np.array([caps[i][2] + caps[j][2] + margin_m for i, j, _ in pairs], dtype=np.float64)[None, :]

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
    r_sum = np.array([caps[i][2] + caps[j][2] for i, j, _ in pairs], dtype=np.float64)[None, :]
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
    r_sum = kp3d.new_tensor([caps[i][2] + caps[j][2] + margin_m for i, j, _ in pairs])
    dist = segment_distance_torch(a0, a1, b0, b1)
    pen = torch.relu(r_sum - dist)
    return (pen * pen).sum(dim=-1).mean()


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
    return slip + 0.5 * lin


def refine_clip_physics(
    clip,
    template=None,
    steps: int = 45,
    lr: float = 0.025,
    w_coll: float = 60.0,
    w_foot: float = 12.0,
    w_smooth: float = 1.5,
    w_anchor: float = 0.35,
):
    """Diferencovatelný fyzikální post-refiner nad `MotionClip` (PyTorch `Kin` + self-collision + mapa chůze).

    Odstraní průniky končetin/trupu (`coll -> ~0 mm`) a zklidní mapu došlapů chodidel při minimální
    odchylce od 2D fitu (`w_anchor`). Vrací `(refined_clip, stats)`.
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

    with torch.no_grad():
        Rw0, Pw0, sf0 = kin.fk(rr0, rp0, q0, H)
        kp_init = kin.keypoints(Rw0, Pw0, sf0, H).cpu().numpy()
    _, coll_before = capsule_self_collision_np(kp_init, kp_names, height=float(clip.height))
    _, _, foot_before = extract_footprints_and_loss_np(kp_init, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    q_var = q0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q_var], lr=lr)

    for _ in range(int(steps)):
        opt.zero_grad()
        q_c = torch.clamp(q_var, lo, hi)
        Rw, Pw, sf = kin.fk(rr0, rp0, q_c, H)
        kp = kin.keypoints(Rw, Pw, sf, H)  # (T, K, 3)

        l_coll = capsule_self_collision_torch(kp, kp_names, height=float(clip.height), margin_m=0.004)
        l_foot = footprint_map_loss_torch(kp, kp_names, contact_feet=cf_t, horiz_axes=(0, 2))
        l_anch = ((q_c - q0) ** 2).mean()
        if T >= 3:
            acc_q = q_c[2:] - 2.0 * q_c[1:-1] + q_c[:-2]
            l_sm = (acc_q * acc_q).mean()
        else:
            l_sm = q_c.new_zeros(())

        loss = w_coll * l_coll + w_foot * l_foot + w_smooth * l_sm + w_anchor * l_anch
        loss.backward()
        opt.step()

    q_final = torch.clamp(q_var.detach(), lo, hi).cpu().numpy().astype(np.float64)
    with torch.no_grad():
        Rw1, Pw1, sf1 = kin.fk(rr0, rp0, torch.tensor(q_final, dtype=torch.float32), H)
        kp_after = kin.keypoints(Rw1, Pw1, sf1, H).cpu().numpy()
    _, coll_after = capsule_self_collision_np(kp_after, kp_names, height=float(clip.height))
    _, _, foot_after = extract_footprints_and_loss_np(kp_after, kp_names, contact_feet=clip.contact_feet, fps=float(clip.fps))

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_final,
        root_pos=clip.root_pos.copy(),
        root_rot=clip.root_rot.copy(),
        height=clip.height,
        solver=clip.solver,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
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
    return out_clip, stats
