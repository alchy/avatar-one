"""Diagnostika a metriky kvality krčního švu (`seam_metrics`, `band_metrics`, `meridian_jumps`, `edge_profile`)."""

from __future__ import annotations

import numpy as np

from avatar_one.sdk.head.neck_stitch import BandSurface, meridians
from avatar_one.sdk.head.spline_cut import (
    Frame,
    boundary_loops,
    edges_of,
    face_normals,
    tri_min_angle,
)


def _onesided(z, r, z0, side, w):
    m = np.isfinite(r) & ((z - z0) * side >= -1e-9) & (np.abs(z - z0) <= w + 1e-9)
    if m.sum() < 4:
        return np.nan, np.nan
    c = np.polyfit(z[m] - z0, r[m], 2)
    return c[1], 2 * c[0]


def profile_curvature(rho_z, rho_zz):
    return rho_zz / (1 + rho_z ** 2) ** 1.5


def meridian_jumps(V: np.ndarray, T: np.ndarray, fr: Frame, seams: list, n: int = 96) -> dict:
    """Skok sklonu poledníku (°) a křivosti (1/m) přes švy."""
    zs = [f(np.zeros(1))[0] for f, _, _ in seams]
    th, zg, R = meridians(V, T, fr, n, zlim=(min(zs) - 0.03, max(zs) + 0.03))
    ds, dk = [], []
    for f, wl, wr in seams:
        zz = f(th)
        for i in range(len(th)):
            a1, k1 = _onesided(zg, R[i], zz[i], -1, wl)
            a2, k2 = _onesided(zg, R[i], zz[i], +1, wr)
            if np.isfinite([a1, a2, k1, k2]).all():
                ds.append(abs(np.degrees(np.arctan(a2) - np.arctan(a1))))
                dk.append(abs(profile_curvature(a2, k2) - profile_curvature(a1, k1)))
    ds, dk = np.array(ds), np.array(dk)
    if not len(ds):
        return {"sklon_skok_mean": np.nan, "sklon_skok_max": np.nan, "krivost_skok_mean": np.nan, "krivost_skok_max": np.nan}
    return {
        "sklon_skok_mean": float(ds.mean()), "sklon_skok_p95": float(np.percentile(ds, 95)), "sklon_skok_max": float(ds.max()),
        "krivost_skok_mean": float(dk.mean()), "krivost_skok_p95": float(np.percentile(dk, 95)), "krivost_skok_max": float(dk.max()),
    }


def seam_metrics(V: np.ndarray, T: np.ndarray, part: np.ndarray, fr: Frame, seams: list, ref=None) -> dict:
    """Metriky švu (`part`: 0 tělo, 1 pás, 2 přišitá část)."""
    out = {}
    N = face_normals(V, T)
    E = np.sort(edges_of(T), 1)
    fid = np.tile(np.arange(len(T)), 3)
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, fid = E[o], fid[o]
    same = (E[1:] == E[:-1]).all(1)
    f1, f2 = fid[:-1][same], fid[1:][same]
    ang = np.degrees(np.arccos(np.clip((N[f1] * N[f2]).sum(1), -1, 1)))
    zc = fr.cyl(V[T].mean(1))[1]
    zs = [float(f(np.zeros(1))[0]) for f, _, _ in seams]
    for a, b, nm in ((0, 1, "telo_pas"), (1, 2, "pas_hlava"), (0, 2, "telo_hlava")):
        m = ((part[f1] == a) & (part[f2] == b)) | ((part[f1] == b) & (part[f2] == a))
        if m.any():
            out[f"dihedral_{nm}"] = [float(ang[m].mean()), float(ang[m].max())]
    seam = part[f1] != part[f2]
    out["dihedral_seam_mean"] = float(ang[seam].mean()) if seam.any() else 0.0
    out["dihedral_seam_max"] = float(ang[seam].max()) if seam.any() else 0.0
    for p, nm in ((0, "telo"), (2, "hlava"), (1, "pas")):
        m = (part[f1] == p) & (part[f2] == p) & (np.abs(zc[f1] - np.mean(zs)) < 0.03)
        if m.any():
            out[f"dihedral_{nm}_okoli"] = [float(ang[m].mean()), float(np.percentile(ang[m], 95))]
    loops = boundary_loops(T)
    gaps = [lp for lp in loops if np.abs(fr.cyl(V[lp])[1] - np.mean(zs)).min() < 0.04]
    out["otevrene_hrany_u_svu"] = int(sum(len(lp) for lp in gaps))
    Ed = edges_of(T)
    _, cnt = np.unique(Ed, axis=0, return_counts=True)
    out["hrany_spatna_orientace"] = int((cnt > 1).sum())
    out.update(meridian_jumps(V, T, fr, seams))
    zm = float(np.mean(zs))
    th, zg, R = meridians(V, T, fr, zlim=(zm - 0.002, zm + 0.002))
    j = len(zg) // 2

    def perim(Rr):
        r = Rr[:, j]
        P = np.c_[r * np.cos(th), r * np.sin(th)]
        return float(np.linalg.norm(P - np.roll(P, -1, 0), axis=1).sum())

    out["obvod_m"] = perim(R)
    if ref is not None:
        _, _, R0 = meridians(ref[0], ref[1], fr, zlim=(zm - 0.002, zm + 0.002))
        out["obvod_puvodni_m"] = perim(R0)
        out["obvod_zmena_pct"] = 100 * (out["obvod_m"] / out["obvod_puvodni_m"] - 1)
    return out


def edge_profile(V: np.ndarray, T: np.ndarray, fr: Frame, zlim, step: float = 0.005, rmax: float = 0.075):
    """Průměrná délka hrany po pásech výšky podél osy → (středy pásů z, L)."""
    E = np.unique(np.sort(edges_of(T), 1), axis=0)
    _, z, r = fr.cyl(V)
    ze, re = (z[E[:, 0]] + z[E[:, 1]]) / 2, (r[E[:, 0]] + r[E[:, 1]]) / 2
    Le = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    zc = np.arange(zlim[0], zlim[1] - 1e-9, step)
    out = []
    for lo in zc:
        m = (ze >= lo) & (ze < lo + step) & (re < rmax) & (re > 0.03)
        out.append(Le[m].mean() if m.sum() >= 4 else np.nan)
    return zc + step / 2, np.array(out)


def band_metrics(V: np.ndarray, T: np.ndarray, fr: Frame, zlo: float, zhi: float, seam_z: list, ref=None,
                 rmax: float = 0.075) -> dict:
    """Viditelnost švu v pásu krku [zlo, zhi]: skok hustoty sítě, lom normál, skok poledníků a objem."""
    out = {}
    zl = (zlo - 0.015, zhi + 0.015)
    zc, Lz = edge_profile(V, T, fr, zl)
    r = Lz[1:] / Lz[:-1]
    ok = np.isfinite(r)
    out["hustota_skok_max"] = float(np.max(np.maximum(r[ok], 1 / r[ok])))
    out["delka_hrany_profil"] = [[round(float(a) * 100, 2), round(float(b) * 1e3, 2)] for a, b in zip(zc, Lz)]
    E = np.unique(np.sort(edges_of(T), 1), axis=0)
    _, z, rr = fr.cyl(V)
    ze, re = (z[E[:, 0]] + z[E[:, 1]]) / 2, (rr[E[:, 0]] + rr[E[:, 1]]) / 2
    Le = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    rat = []
    for z0 in seam_z:
        a = Le[(ze >= z0 - 0.01) & (ze < z0) & (re < rmax) & (re > 0.03)].mean()
        b = Le[(ze >= z0) & (ze < z0 + 0.01) & (re < rmax) & (re > 0.03)].mean()
        rat.append(float(max(a / b, b / a)))
    out["hustota_pomer_pres_svy"] = rat
    N = face_normals(V, T)
    Ek = np.sort(edges_of(T), 1)
    fid = np.tile(np.arange(len(T)), 3)
    o = np.lexsort((Ek[:, 1], Ek[:, 0]))
    Ek, fid = Ek[o], fid[o]
    same = (Ek[1:] == Ek[:-1]).all(1)
    f1, f2 = fid[:-1][same], fid[1:][same]
    ang = np.degrees(np.arccos(np.clip((N[f1] * N[f2]).sum(1), -1, 1)))
    _, zf, rf = fr.cyl(V[T].mean(1))
    m = (zf[f1] > zl[0]) & (zf[f1] < zl[1]) & (rf[f1] < rmax) & (rf[f1] > 0.03)
    out["lom_normal_deg"] = [float(ang[m].mean()), float(np.percentile(ang[m], 95)), float(ang[m].max())]
    mf = (zf > zl[0]) & (zf < zl[1]) & (rf < rmax) & (rf > 0.03)
    out["min_uhel_deg"] = float(tri_min_angle(V, T[mf]).min())
    w = 0.006
    lv = sorted(set([zlo, zhi] + [float(s) for s in seam_z]))
    seams = []
    for i, z0 in enumerate(lv):
        wl = min(w, 0.9 * (z0 - lv[i - 1])) if i else w
        wr = min(w, 0.9 * (lv[i + 1] - z0)) if i + 1 < len(lv) else w
        seams.append((lambda th, z0=z0: np.full(np.shape(th), z0), max(wl, 0.002), max(wr, 0.002)))
    out.update(meridian_jumps(V, T, fr, seams))
    S = BandSurface(V, T, fr, (zlo, zhi), n=96)
    out["objem_cm3"] = S.volume(zlo, zhi) * 1e6
    if ref is not None:
        S0 = BandSurface(ref[0], ref[1], fr, (zlo, zhi), n=96)
        out["objem_zmena_pct"] = 100 * (out["objem_cm3"] / (S0.volume(zlo, zhi) * 1e6) - 1)
        d = np.abs(S.R - S0.R)
        d = d[np.isfinite(d)]
        out["odchylka_plochy_mm"] = [float(d.mean() * 1e3), float(np.percentile(d, 99) * 1e3), float(d.max() * 1e3)]
    return out


__all__ = [
    "_onesided", "band_metrics", "edge_profile", "meridian_jumps", "profile_curvature", "seam_metrics",
]
