"""Hermite C1/C2 přemostění prstenců krku (`attach`, `bridge`), poledníky (`meridians`, `BandSurface`) a přesíťování pásu (`remesh_band`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.head.spline_cut import (
    Basis,
    Cut,
    Frame,
    Rim,
    boundary_loops,
    cut_levelset,
    describe_rim,
    edges_of,
    face_normals,
    zone_model,
)


def zipper(ia: np.ndarray, tha: np.ndarray, ib: np.ndarray, thb: np.ndarray) -> list:
    """Pás trojúhelníků mezi dvěma uzavřenými prstenci seřazenými podle rostoucího úhlu."""
    def prep(idx, th):
        u = np.mod(th, 2 * np.pi)
        k = int(np.argmin(u))
        idx, u = np.roll(idx, -k), np.roll(u, -k)
        u = np.unwrap(u)
        return np.r_[idx, idx[0]], np.r_[u, u[0] + 2 * np.pi]
    A, ua = prep(ia, tha)
    B, ub = prep(ib, thb)
    n, m = len(A) - 1, len(B) - 1
    i = j = 0
    out = []
    while i < n or j < m:
        if j >= m or (i < n and ua[i + 1] <= ub[j + 1]):
            out.append((A[i], A[i + 1], B[j]))
            i += 1
        else:
            out.append((A[i], B[j + 1], B[j]))
            j += 1
    return out


def hermite(s, p0, d0, p1, d1, c0=None, c1=None):
    """Kubický (c0, c1 = None → C1) nebo kvintický Hermite (i druhé derivace → C2) na s ∈ [0, 1]."""
    s = np.asarray(s, float)
    if c0 is None:
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return h00 * p0 + h10 * d0 + h01 * p1 + h11 * d1
    h0 = 1 - 10 * s ** 3 + 15 * s ** 4 - 6 * s ** 5
    h1 = s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5
    h2 = 0.5 * s ** 2 - 1.5 * s ** 3 + 1.5 * s ** 4 - 0.5 * s ** 5
    h5 = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    h4 = -4 * s ** 3 + 7 * s ** 4 - 3 * s ** 5
    h3 = 0.5 * s ** 3 - s ** 4 + 0.5 * s ** 5
    return h0 * p0 + h1 * d0 + h2 * c0 + h3 * c1 + h4 * d1 + h5 * p1


def bridge(Va: np.ndarray, ra: Rim, Vb: np.ndarray, rb: Rim, fr: Frame, order: int = 3,
           edge: float | None = None, min_rings: int = 3):
    """Prstence mezi okrajem strany a (tělo) a b (přišitá část): order 3 = kubický Hermite (C1), 5 = kvintický (C2)."""
    na, nb = len(Va), len(Vb)
    za_l, zb_l = fr.cyl(Va[ra.idx])[1], fr.cyl(Vb[rb.idx])[1]
    L = float(np.median(zb_l) - np.median(za_l))
    if edge is None:
        def mean_edge(V, idx):
            P = V[idx]
            return np.linalg.norm(P - np.roll(P, -1, 0), axis=1).mean()
        edge = min(mean_edge(Va, ra.idx), mean_edge(Vb, rb.idx))
    M = max(min_rings + 1, int(round(abs(L) / edge)))
    Na, Nb = len(ra.idx), len(rb.idx)
    th_a, _, rho_a = fr.cyl(Va[ra.idx])
    th_b, _, rho_b = fr.cyl(Vb[rb.idx])

    def res_fn(th_l, r_l, model, z_fn):
        th_l = np.asarray(th_l)
        res = r_l - model.rho(th_l, z_fn(th_l))
        o = np.argsort(np.mod(th_l, 2 * np.pi))
        u = np.mod(th_l, 2 * np.pi)[o]
        rr, rl = res[o], r_l[o]
        uu = np.r_[u - 2 * np.pi, u, u + 2 * np.pi]
        rr3 = np.r_[rr, rr, rr]
        rl3 = np.r_[rl, rl, rl]

        def f(th):
            q = np.mod(th, 2 * np.pi)
            k = np.clip(np.searchsorted(uu, q) - 1, 0, len(uu) - 2)
            t1, t2, r1, r2 = uu[k], uu[k + 1], rl3[k], rl3[k + 1]
            den = r1 * np.sin(q - t1) + r2 * np.sin(t2 - q)
            chord = r1 * r2 * np.sin(t2 - t1) / np.where(np.abs(den) > 1e-12, den, 1e-12)
            lin = np.interp(q, uu, rr3)
            ok = np.isfinite(chord) & (chord > 0)
            return np.where(ok, lin + chord - np.interp(q, uu, rl3), lin)
        return f

    res_a = res_fn(th_a, rho_a, ra.model, ra.z)
    res_b = res_fn(th_b, rho_b, rb.model, rb.z)
    pts, rings, s_all, th_all = [], [], [], []
    base = na + nb
    for k in range(1, M):
        s = k / M
        n = int(round(Na + (Nb - Na) * s))
        th = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
        z0, z1 = ra.z(th), rb.z(th)
        dz = z1 - z0
        p0, p1 = ra.model.rho(th, z0), rb.model.rho(th, z1)
        d0, d1 = ra.model.rho(th, z0, 1) * dz, rb.model.rho(th, z1, 1) * dz
        if order == 5:
            c0, c1 = ra.model.rho(th, z0, 2) * dz ** 2, rb.model.rho(th, z1, 2) * dz ** 2
            rho = hermite(s, p0, d0, p1, d1, c0, c1)
            w = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        else:
            rho = hermite(s, p0, d0, p1, d1)
            w = 3 * s ** 2 - 2 * s ** 3
        rho = rho + (1 - w) * res_a(th) + w * res_b(th)
        z = z0 + s * dz
        P = fr.from_cyl(th, z, rho)
        rings.append((base + len(np.concatenate(pts)) if pts else base) + np.arange(n))
        pts.append(P)
        s_all.append(np.full(n, s))
        th_all.append(th)
    ring_th = [ra.th] + th_all + [rb.th]
    ring_idx = [ra.idx] + rings + [na + rb.idx]
    T = []
    for k in range(len(ring_idx) - 1):
        T += zipper(ring_idx[k], ring_th[k], ring_idx[k + 1], ring_th[k + 1])
    P = np.vstack(pts) if pts else np.zeros((0, 3))
    return (P, np.array(T, np.int64), ring_idx,
            np.concatenate(s_all) if s_all else np.zeros(0), np.concatenate(th_all) if th_all else np.zeros(0))


def orient_outward(V: np.ndarray, T: np.ndarray, fr: Frame) -> np.ndarray:
    """Otočí trojúhelníky pásu, aby normála mířila od osy."""
    c = V[T].mean(1)
    d = c - fr.o
    d = d - (d @ fr.a)[:, None] * fr.a
    if (np.einsum("ij,ij->i", face_normals(V, T), d) > 0).mean() < 0.5:
        T = T[:, ::-1]
    return T


def laplace_region(V: np.ndarray, T: np.ndarray, mask: np.ndarray, iters: int = 10, lam: float = 0.5,
                   taubin: bool = True) -> np.ndarray:
    """Vyhlazení vrcholů v masce (Taubin λ/μ – nezmenšuje objem)."""
    E = edges_of(T)
    n = len(V)
    out = V.copy()
    for _ in range(iters):
        for k in ((lam, -0.53) if taubin else (lam,)):
            acc = np.zeros_like(out)
            cnt = np.zeros(n)
            np.add.at(acc, E[:, 0], out[E[:, 1]])
            np.add.at(cnt, E[:, 0], 1)
            np.add.at(acc, E[:, 1], out[E[:, 0]])
            np.add.at(cnt, E[:, 1], 1)
            avg = acc / np.maximum(cnt, 1)[:, None]
            out[mask] += k * (avg[mask] - out[mask])
    return out


def meridians(V: np.ndarray, T: np.ndarray, fr: Frame, n: int = 96, zlim=(-0.05, 0.05), step: float = 0.001,
              rmax: float = 0.12):
    """Poledníky ρ(z) pro n úhlů: průsečík sítě s polorovinou obsahující osu (jen vnější povrch ≤ rmax)."""
    zg = np.arange(zlim[0], zlim[1] + 1e-9, step)
    th = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    out = np.full((n, len(zg)), np.nan)
    z_v = fr.cyl(V)[1]
    sel = (z_v > zlim[0] - 0.03) & (z_v < zlim[1] + 0.03)
    Ts = T[sel[T].any(1)]
    d = V - fr.o
    za_all = d @ fr.a
    for i, t in enumerate(th):
        tn = -np.sin(t) * fr.e1 + np.cos(t) * fr.e2
        er = np.cos(t) * fr.e1 + np.sin(t) * fr.e2
        s = d @ tn
        r_all = d @ er
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = Ts[:, a], Ts[:, b]
            sa, sb = s[ia], s[ib]
            cr = (sa < 0) != (sb < 0)
            tt = np.where(cr, sa / np.where(cr, sa - sb, 1), np.nan)
            pz = za_all[ia] + tt * (za_all[ib] - za_all[ia])
            pr = r_all[ia] + tt * (r_all[ib] - r_all[ia])
            pts.append(np.c_[pz, pr])
        P = np.stack(pts, 1)
        ok = np.isfinite(P[..., 0])
        good = ok.sum(1) == 2
        P, ok = P[good], ok[good]
        if not len(P):
            continue
        A = np.where(ok[:, :1, None], P[:, :1], P[:, 1:2])[:, 0]
        B = np.where(ok[:, 2:3, None], P[:, 2:3], P[:, 1:2])[:, 0]
        keep = (A[:, 1] > 0) & (B[:, 1] > 0) & (A[:, 1] < rmax) & (B[:, 1] < rmax)
        A, B = A[keep], B[keep]
        z0, z1 = np.minimum(A[:, 0], B[:, 0]), np.maximum(A[:, 0], B[:, 0])
        for j, zz in enumerate(zg):
            m = (z0 <= zz) & (z1 >= zz)
            if not m.any():
                continue
            u = (zz - A[m, 0]) / np.where(np.abs(B[m, 0] - A[m, 0]) > 1e-12, B[m, 0] - A[m, 0], 1)
            r = A[m, 1] + np.clip(u, 0, 1) * (B[m, 1] - A[m, 1])
            out[i, j] = r.max()
    return th, zg, out


@dataclass
class Attached:
    V: np.ndarray
    T: np.ndarray
    W: np.ndarray
    part: np.ndarray
    vpart: np.ndarray
    rim_body: Rim
    rim_part: Rim
    cut_body: Cut
    cut_part: Cut
    part_before: np.ndarray
    info: dict


def attach(Vb: np.ndarray, Tb: np.ndarray, Wb: np.ndarray, Vp: np.ndarray, Tp: np.ndarray, Wp: np.ndarray,
           fr: Frame, g, seed_body: int, seed_part: int, basis: Basis = Basis(), band: float = 0.01,
           bridge_kind: str = "h3", align: str = "local", falloff: float = 0.03, min_rings: int | None = None,
           snap: float = 0.2, window: float = 0.025) -> Attached:
    """Přišije část (Vp, Tp) na tělo (Vb, Tb) podél řezu g = 0 s Hermite C1/C2 pásem a interpolací vah."""
    info = {}
    L = 0.0 if bridge_kind == "weld" else band
    ca = cut_levelset(Vb, Tb, g(Vb) + L / 2, seed_body, snap)
    ra = describe_rim(ca.V, ca.T, ca.loop, fr, lambda V: g(V) + L / 2, +1, basis, window)
    gp = lambda V: L / 2 - g(V)  # noqa: E731

    def cut_part(Vx):
        c = cut_levelset(Vx, Tp, gp(Vx), seed_part, snap)
        return c, describe_rim(c.V, c.T, c.loop, fr, gp, +1, basis, window)

    Vp2 = Vp
    cp, rp = cut_part(Vp2)
    if align == "affine":
        th = np.linspace(-np.pi, np.pi, 128, endpoint=False)
        zm = 0.5 * (ra.z(th) + rp.z(th))
        pa, pb = ra.model.rho(th, zm), rp.model.rho(th, zm)
        X = np.c_[pb * np.cos(th), pb * np.sin(th), np.ones(len(th))]
        M, *_ = np.linalg.lstsq(X, np.c_[pa * np.cos(th), pa * np.sin(th)], rcond=None)
        d = Vp - fr.o
        xy = np.c_[d @ fr.e1, d @ fr.e2, np.ones(len(Vp))] @ M
        Vp2 = fr.o + (d @ fr.a)[:, None] * fr.a + xy[:, :1] * fr.e1 + xy[:, 1:] * fr.e2
        info["affine_sv"] = np.linalg.svd(M[:2])[1].tolist()
        cp, rp = cut_part(Vp2)
    before = cp.V.copy()
    if align == "local":
        z0 = float(np.median(fr.cyl(cp.V[cp.loop])[1]))
        mb = zone_model(Vb, Tb, fr, z0 - 0.005, z0 + falloff + 0.005, basis)
        mp = zone_model(Vp2, Tp, fr, z0 - 0.005, z0 + falloff + 0.005, basis)
        tv, zv, rv = fr.cyl(cp.V)
        u = np.clip((zv - rp.z(tv)) / falloff, 0, 1)
        w = 1 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        zq = np.clip(zv, z0 - 0.005, z0 + falloff + 0.005)
        dr = np.where(w > 0, mb.rho(tv, zq) - mp.rho(tv, zq), 0.0)
        cp.V = fr.from_cyl(tv, zv, rv + w * dr)
        rp = describe_rim(cp.V, cp.T, cp.loop, fr, gp, +1, basis, window)
        info["local_drho_mm"] = [float(np.abs(dr[w > 0.99]).mean() * 1e3), float(np.abs(dr[w > 0.99]).max() * 1e3)]
    Wc, Wh = ca.interp(Wb), cp.interp(Wp)
    na, nb = len(ca.V), len(cp.V)
    if bridge_kind == "weld":
        Tbr = np.array(zipper(ra.idx, ra.th, rp.idx + na, rp.th), np.int64)
        P, Wbr = np.zeros((0, 3)), np.zeros((0, Wb.shape[1]))
    else:
        mr = min_rings if min_rings is not None else (4 if bridge_kind == "h5" else 3)
        P, Tbr, rings, s, th = bridge(ca.V, ra, cp.V, rp, fr, order=5 if bridge_kind == "h5" else 3, min_rings=mr)
        info["rings"] = len(rings) - 2

        def at(th_l, W_l, th_q):
            o = np.argsort(np.mod(th_l, 2 * np.pi))
            u = np.mod(th_l, 2 * np.pi)[o]
            k = np.searchsorted(u, np.mod(th_q, 2 * np.pi)) % len(u)
            return W_l[o][k]

        Wbr = (1 - s)[:, None] * at(ra.th, Wc[ra.idx], th) + s[:, None] * at(rp.th, Wh[rp.idx], th)
    V = np.vstack([ca.V, cp.V, P])
    Tbr = orient_outward(V, Tbr, fr)
    T = np.vstack([ca.T, cp.T + na, Tbr])
    part = np.r_[np.zeros(len(ca.T), int), np.full(len(cp.T), 2), np.ones(len(Tbr), int)]
    W = np.vstack([Wc, Wh, Wbr])
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    vpart = np.r_[np.zeros(na, int), np.full(nb, 2), np.ones(len(P), int)]
    if bridge_kind == "weld":
        zv = fr.cyl(V)[1]
        zs = float(np.median(fr.cyl(V[ra.idx])[1]))
        V = laplace_region(V, T, (np.abs(zv - zs) < 0.012) & (fr.cyl(V)[2] < 0.1), iters=10)
    info["problems"] = list(ca.problems) + list(cp.problems) + (
        [f"smyčka není hvězdicová ({ra.back_steps}/{rp.back_steps})"] if (ra.back_steps or rp.back_steps) else [])
    return Attached(V, T, W, part, vpart, ra, rp, ca, cp, before, info)


class BandSurface:
    """Povrch trubice jako bikubický graf ρ(θ, z) z poledníků sítě (`meridians`)."""

    def __init__(self, V: np.ndarray, T: np.ndarray, fr: Frame, zlim, n: int = 192, step: float = 0.001,
                 rmax: float = 0.12, sigma: float = 0.0):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import gaussian_filter

        th, zg, R = meridians(V, T, fr, n, zlim=zlim, step=step, rmax=rmax)
        for i in range(n):
            ok = np.isfinite(R[i])
            if ok.any() and not ok.all():
                R[i] = np.interp(zg, zg[ok], R[i][ok])
        if sigma > 0:
            rbar = float(np.nanmean(R))
            R = gaussian_filter(R, (sigma / (rbar * 2 * np.pi / n), sigma / step), mode=("wrap", "nearest"))
        self.th, self.zg, self.R = th, zg, R
        p = 4
        thp = np.r_[th[-p:] - 2 * np.pi, th, th[:p] + 2 * np.pi]
        self._sp = RectBivariateSpline(thp, zg, np.r_[R[-p:], R, R[:p]], kx=3, ky=3, s=0)

    def rho(self, th, z):
        th = np.mod(np.asarray(th, float) + np.pi, 2 * np.pi) - np.pi
        return self._sp(th, np.clip(z, self.zg[0], self.zg[-1]), grid=False)

    def volume(self, zlo: float, zhi: float) -> float:
        m = (self.zg >= zlo) & (self.zg <= zhi)
        return float(0.5 * (self.R[:, m] ** 2).sum() * (2 * np.pi / len(self.th)) * (self.zg[1] - self.zg[0]))


def _loop_theta(V: np.ndarray, loop: np.ndarray, fr: Frame):
    th, z, _ = fr.cyl(V[loop])
    u = np.unwrap(np.r_[th, th[0]])
    wind = (u[-1] - u[0]) / (2 * np.pi)
    if wind < 0:
        loop, th, z = loop[::-1], th[::-1], z[::-1]
        u = np.unwrap(np.r_[th, th[0]])
    back = int((np.diff(u) < 0).sum())
    return loop, th, z, int(round(abs(wind))), back


def _periodic_interp(thq, th, val):
    t = np.mod(th, 2 * np.pi)
    o = np.argsort(t)
    t, v = t[o], val[o]
    return np.interp(np.mod(thq, 2 * np.pi), np.r_[t[-1] - 2 * np.pi, t, t[0] + 2 * np.pi], np.r_[v[-1], v, v[0]])


@dataclass
class BandRemesh:
    V: np.ndarray
    T: np.ndarray
    old2new: np.ndarray
    new_face: np.ndarray
    info: dict


def remesh_band(V: np.ndarray, T: np.ndarray, region: np.ndarray, fr: Frame, L_of_s, rho_of,
                n_theta: int = 720) -> BandRemesh:
    """Přesíťuje prstencovou oblast (`region` se dvěma okrajovými smyčkami) hustou rovnostrannou sítí."""
    info = {"problems": []}
    loops = boundary_loops(T[region])
    if len(loops) != 2:
        info["problems"].append(f"oblast nemá 2 okraje ({len(loops)})")
        return BandRemesh(V, T, np.arange(len(V)), np.zeros(len(T), bool), info)
    Ls = []
    for lp in loops:
        lp, th, z, wind, back = _loop_theta(V, lp, fr)
        if wind != 1 or back:
            info["problems"].append(f"okraj neobíhá osu monotónně (oběhů {wind}, kroků zpět {back})")
        Ls.append((lp, th, z))
    Ls.sort(key=lambda x: x[2].mean())
    (lb, thb, zb), (lt, tht, zt) = Ls
    tq = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    zbq, ztq = _periodic_interp(tq, thb, zb), _periodic_interp(tq, tht, zt)
    H = float((ztq - zbq).mean())
    sg = np.linspace(0, 1, 2001)
    g = H / (0.866 * np.array([L_of_s(s) for s in sg]))
    C = np.r_[0, np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(sg))]
    M = max(2, int(round(C[-1])))
    sk = np.interp(np.arange(1, M) * C[-1] / M, C, sg)
    rings = [(lb, thb)]
    P = [V]
    nV = len(V)
    for k, s in enumerate(sk):
        zq = (1 - s) * zbq + s * ztq
        Q = fr.from_cyl(tq, zq, rho_of(tq, zq, s))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1))]
        N = max(6, int(round(arc[-1] / L_of_s(s))))
        a = (np.arange(N) + 0.5 * (k % 2)) * arc[-1] / N
        thk = np.interp(a, arc, np.r_[tq, tq[0] + 2 * np.pi])
        zk = (1 - s) * _periodic_interp(thk, thb, zb) + s * _periodic_interp(thk, tht, zt)
        P.append(fr.from_cyl(thk, zk, rho_of(thk, zk, s)))
        rings.append((np.arange(nV, nV + N), thk))
        nV += N
    rings.append((lt, tht))
    Vn = np.vstack(P)
    F = []
    for (ia, ta), (ib, tb) in zip(rings[:-1], rings[1:]):
        F += zipper(ia, ta, ib, tb)
    F = orient_outward(Vn, np.array(F, int), fr)
    keep = T[~region]
    Tn = np.vstack([keep, F])
    used = np.zeros(len(Vn), bool)
    used[Tn.ravel()] = True
    o2n = -np.ones(len(Vn), int)
    o2n[used] = np.arange(used.sum())
    Vn, Tn = Vn[used], o2n[Tn]
    nf = np.r_[np.zeros(len(keep), bool), np.ones(len(F), bool)]
    info.update({"prstencu": int(M - 1), "body_prstencu": [int(len(r[0])) for r in rings],
                 "vyska_oblasti_m": H, "trojuhelniku_novych": int(len(F)),
                 "trojuhelniku_odebranych": int(region.sum())})
    return BandRemesh(Vn, Tn, o2n[:len(V)], nf, info)


__all__ = [
    "Attached", "BandRemesh", "BandSurface", "_loop_theta", "_periodic_interp", "attach",
    "bridge", "hermite", "laplace_region", "meridians", "orient_outward", "remesh_band", "zipper",
]
