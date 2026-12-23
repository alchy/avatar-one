"""Geometrické primitivy trubicového řezu krku (`Frame`, `Basis`, `SurfaceModel`, `Cut`, `Rim`, `cut_levelset`).

Slouží k čistému řezu těla a hlavy nulovou hladinou funkce `g(V)` bez tenkých třísek (`snap`),
k popisu uzavřené okrajové smyčky periodickou Fourierovou nebo kubickou B-spline bází v úhlu `θ`
a k lokálnímu modelování povrchu trubice `ρ(θ, z)` v okolí řezu.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline


# ----------------------------------------------------------------------------- základ sítě


def quads_to_tris(F: np.ndarray) -> np.ndarray:
    """Čtyřúhelníky (trojúhelník = poslední index zopakovaný) -> trojúhelníky."""
    if F.shape[1] == 3:
        return F.astype(np.int64)
    t = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    return t[(t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]) & (t[:, 0] != t[:, 1])].astype(np.int64)


def edges_of(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])


def boundary_loops(T: np.ndarray) -> list[np.ndarray]:
    """Uzavřené okrajové smyčky (pořadí podle orientace trojúhelníků)."""
    E = edges_of(T)
    key = np.sort(E, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = E[cnt[inv.ravel()] == 1]
    nxt = {int(a): int(c) for a, c in b}
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        lp, v = [], s
        while v not in seen and v in nxt:
            seen.add(v)
            lp.append(v)
            v = nxt[v]
        loops.append(np.array(lp))
    return loops


def face_normals(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def tri_min_angle(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Nejmenší vnitřní úhel trojúhelníků (°)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    out = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, w = q - p, r - p
        cs = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-15)
        out.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
    return np.min(out, axis=0)


def flood(T: np.ndarray, n: int, allowed: np.ndarray, seed: int) -> np.ndarray:
    """Vrcholy dosažitelné ze `seed` po hranách jen přes `allowed`."""
    E = edges_of(T)
    E = E[allowed[E[:, 0]] & allowed[E[:, 1]]]
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    return allowed & (lab == lab[seed])


# ----------------------------------------------------------------------------- osa a souřadnice


@dataclass
class Frame:
    """Osa trubice: počátek `o`, směr `a` (od těla k přišívané části), `e1` dopředu (θ = 0), `e2` = a × e1."""

    o: np.ndarray
    a: np.ndarray
    e1: np.ndarray
    e2: np.ndarray = field(init=False)

    def __post_init__(self):
        self.a = self.a / np.linalg.norm(self.a)
        e1 = self.e1 - (self.e1 @ self.a) * self.a
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.a, self.e1)

    @classmethod
    def from_joints(cls, j0, j1, forward=(0.0, 0.0, 1.0), at: float = 0.5):
        j0, j1 = np.asarray(j0, float), np.asarray(j1, float)
        return cls(j0 + at * (j1 - j0), j1 - j0, np.asarray(forward, float))

    def cyl(self, P: np.ndarray):
        d = P - self.o
        z = d @ self.a
        x, y = d @ self.e1, d @ self.e2
        return np.arctan2(y, x), z, np.hypot(x, y)

    def from_cyl(self, th, z, rho):
        th, z, rho = np.broadcast_arrays(th, z, rho)
        return (
            self.o
            + z[..., None] * self.a
            + (rho * np.cos(th))[..., None] * self.e1
            + (rho * np.sin(th))[..., None] * self.e2
        )


# ----------------------------------------------------------------------------- báze v úhlu


@dataclass
class Basis:
    """Periodická báze v θ: 'fourier' (K harmonických) nebo 'bspline' (K uzlů, kubická)."""

    kind: str = "fourier"
    K: int = 8

    @property
    def n(self) -> int:
        return 2 * self.K + 1 if self.kind == "fourier" else self.K

    def eval(self, th: np.ndarray, d: int = 0) -> np.ndarray:
        th = np.asarray(th, float)
        if self.kind == "fourier":
            cols = [np.ones_like(th) if d == 0 else np.zeros_like(th)]
            for k in range(1, self.K + 1):
                c, s = np.cos(k * th), np.sin(k * th)
                if d == 0:
                    cols += [c, s]
                elif d == 1:
                    cols += [-k * s, k * c]
                else:
                    cols += [-k * k * c, -k * k * s]
            return np.stack(cols, -1)
        h = 2 * np.pi / self.K
        t = np.arange(-3, self.K + 4) * h
        u = np.mod(th, 2 * np.pi)
        out = np.zeros(th.shape + (self.K,))
        for i in range(self.K + 3):
            c = np.zeros(len(t) - 4)
            c[i] = 1
            b = BSpline(t, c, 3, extrapolate=False)
            v = (b.derivative(d) if d else b)(u)
            out[..., i % self.K] += np.nan_to_num(v)
        return out


def fit_periodic(th, val, basis: Basis, ridge: float = 1e-6):
    B = basis.eval(th)
    c = np.linalg.solve(B.T @ B + ridge * np.eye(basis.n), B.T @ val)
    return c


@dataclass
class SurfaceModel:
    """ρ(θ, z) = Σ_j Σ_k c_jk B_k(θ) (z − z0)^j – povrch trubice u řezu."""

    basis: Basis
    z0: float
    deg: int
    c: np.ndarray  # (deg+1, n)
    rms: float = 0.0

    def _zp(self, z, d):
        dz = np.asarray(z, float) - self.z0
        cols = []
        for j in range(self.deg + 1):
            if j < d:
                cols.append(np.zeros_like(dz))
            else:
                f = np.prod(np.arange(j - d + 1, j + 1)) if d else 1.0
                cols.append(f * dz ** (j - d))
        return np.stack(cols, -1)

    def rho(self, th, z, dz: int = 0):
        B = self.basis.eval(th)
        Z = self._zp(z, dz)
        return np.einsum("...j,jk,...k->...", Z, self.c, B)


def fit_surface(th, z, rho, basis: Basis, z0: float, deg: int = 3, ridge: float = 1e-9) -> SurfaceModel:
    B = basis.eval(th)
    dz = z - z0
    Z = np.stack([dz ** j for j in range(deg + 1)], -1)
    X = (Z[:, :, None] * B[:, None, :]).reshape(len(th), -1)
    c = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ rho)
    r = X @ c - rho
    return SurfaceModel(basis, z0, deg, c.reshape(deg + 1, basis.n), float(np.sqrt((r ** 2).mean())))


# ----------------------------------------------------------------------------- řez


@dataclass
class Cut:
    V: np.ndarray
    T: np.ndarray
    src: np.ndarray  # (n, 2) zdrojové vrcholy nového vrcholu (a, b)
    t: np.ndarray    # (n,) poloha mezi a a b (nový = (1−t)·a + t·b; původní: a=b, t=0)
    loop: np.ndarray  # okrajová smyčka řezu (indexy do V)
    snapped: int = 0
    moved: float = 0.0  # max posun přisunutých vrcholů (m)
    face_src: np.ndarray | None = None  # zdrojový trojúhelník každého výstupního

    def corner_attr(self, T_src: np.ndarray, C: np.ndarray) -> np.ndarray:
        """Atribut po rozích trojúhelníků (UV, (m_src, 3, k)) na trojúhelníky po řezu."""
        out = np.zeros((len(self.T), 3) + C.shape[2:])
        for i, (tri, f) in enumerate(zip(self.T, self.face_src)):
            src = list(T_src[f])
            for k, v in enumerate(tri):
                a, b = self.src[v]
                ca, cb = C[f][src.index(a)], C[f][src.index(b)]
                out[i, k] = (1 - self.t[v]) * ca + self.t[v] * cb
        return out

    def interp(self, A: np.ndarray) -> np.ndarray:
        """Přenese atribut vrcholů (váhy, …) na vrcholy po řezu."""
        t = self.t.reshape((-1,) + (1,) * (A.ndim - 1))
        return (1 - t) * A[self.src[:, 0]] + t * A[self.src[:, 1]]


def cut_levelset(
    V: np.ndarray,
    T: np.ndarray,
    f: np.ndarray,
    seed: int,
    snap: float = 0.2,
    split: bool = False,
) -> Cut:
    """Odstraní souvislou oblast f > 0 obsahující `seed`, přeťaté trojúhelníky rozdělí na hladině f = 0."""
    V = V.astype(float).copy()
    f = f.astype(float).copy()
    n = len(V)
    if not split:
        drop = flood(T, n, f > 0, seed)
        f = np.where((f > 0) & ~drop, -1.0, f)
    E = np.unique(np.sort(edges_of(T), 1), axis=0)
    snapped, moved = 0, 0.0
    if snap > 0:
        fa, fb = f[E[:, 0]], f[E[:, 1]]
        cr = (fa < 0) & (fb > 0) | (fa > 0) & (fb < 0)
        Ec, ta = E[cr], fa[cr] / (fa[cr] - fb[cr])
        best = np.full(n, np.inf)
        tgt = np.zeros((n, 3))
        for (a, b), tt in zip(Ec, ta):
            p = V[a] + tt * (V[b] - V[a])
            for v, d in ((a, tt), (b, 1 - tt)):
                if d < snap and d < best[v]:
                    best[v], tgt[v] = d, p
        sel = np.isfinite(best)
        if sel.any():
            moved = float(np.linalg.norm(tgt[sel] - V[sel], axis=1).max())
            V[sel] = tgt[sel]
            f[sel] = 0.0
            snapped = int(sel.sum())
    newpos, src, tv = [], [], []
    ekey = {}

    def edge_pt(i, j):
        k = (min(i, j), max(i, j))
        if k not in ekey:
            a, b = k
            tt = f[a] / (f[a] - f[b])
            ekey[k] = n + len(newpos)
            newpos.append(V[a] + tt * (V[b] - V[a]))
            src.append((a, b))
            tv.append(tt)
        return ekey[k]

    outT, fsrc = [], []
    for fi, tri in enumerate(T):
        fv = f[tri]
        if (fv <= 0).all():
            outT.append(tri)
            fsrc.append(fi)
            continue
        if (fv >= 0).all():
            if split:
                outT.append(tri)
                fsrc.append(fi)
            continue
        for sgn in ((1, -1) if split else (1,)):
            poly = []
            for k in range(3):
                i, j = tri[k], tri[(k + 1) % 3]
                if sgn * f[i] <= 0:
                    poly.append(i)
                if (f[i] < 0 < f[j]) or (f[j] < 0 < f[i]):
                    poly.append(edge_pt(i, j))
            for k in range(1, len(poly) - 1):
                outT.append((poly[0], poly[k], poly[k + 1]))
                fsrc.append(fi)
    V2 = np.vstack([V, np.array(newpos).reshape(-1, 3)])
    S = np.vstack([np.stack([np.arange(n), np.arange(n)], 1), np.array(src, dtype=np.int64).reshape(-1, 2)])
    tt = np.concatenate([np.zeros(n), np.array(tv)])
    T2 = np.array(outT, dtype=np.int64)
    okT = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    T2, fsrc = T2[okT], np.array(fsrc, np.int64)[okT]
    used = np.unique(T2)
    remap = -np.ones(len(V2), np.int64)
    remap[used] = np.arange(len(used))
    on = np.zeros(len(V2), bool)
    on[n:] = True
    on[:n] |= f == 0
    loops = boundary_loops(remap[T2])
    on2 = on[used]
    new_loops = [lp for lp in loops if on2[lp].mean() > 0.9]
    loop = max(new_loops, key=len) if new_loops else np.zeros(0, np.int64)
    c = Cut(V2[used], remap[T2], S[used], tt[used], loop, snapped, moved, fsrc)
    if split:
        c.problems = []
        return c
    old_b = set()
    for lp in boundary_loops(T):
        old_b.update(lp.tolist())
    orig = c.src[loop] if len(loop) else np.zeros((0, 2), int)
    touch = any(int(a) in old_b or int(b) in old_b for a, b in orig)
    c.problems = []
    if len(new_loops) != 1:
        c.problems.append(f"nových smyček {len(new_loops)}")
    if touch:
        c.problems.append("řez se dotýká původního okraje")
    return c


def section_points(V: np.ndarray, T: np.ndarray, f: np.ndarray, level: float) -> np.ndarray:
    """Průsečíky hran s hladinou f = level (body na povrchu)."""
    E = np.unique(np.sort(edges_of(T), 1), axis=0)
    fa, fb = f[E[:, 0]] - level, f[E[:, 1]] - level
    cr = (fa < 0) & (fb >= 0) | (fa >= 0) & (fb < 0)
    t = (fa[cr] / (fa[cr] - fb[cr]))[:, None]
    return V[E[cr, 0]] + t * (V[E[cr, 1]] - V[E[cr, 0]])


# ----------------------------------------------------------------------------- popis smyčky a povrchu


@dataclass
class Rim:
    """Okraj řezu jedné strany: smyčka (indexy a úhly), popis z(θ), ρ(θ) a model povrchu u řezu."""

    idx: np.ndarray
    th: np.ndarray
    cz: np.ndarray
    crho: np.ndarray
    basis: Basis
    model: SurfaceModel
    loop_res: tuple

    def z(self, th):
        return self.basis.eval(th) @ self.cz

    def rho(self, th):
        return self.basis.eval(th) @ self.crho


def outer_only(P: np.ndarray, fr: Frame, nbin: int = 72, frac: float = 0.85) -> np.ndarray:
    """Jen vnější povrch: v každém úhlovém výseku zahodí body hluboko uvnitř (ústní dutina, víčka …)."""
    if len(P) == 0:
        return P
    th, _, r = fr.cyl(P)
    b = ((th + np.pi) / (2 * np.pi) * nbin).astype(int) % nbin
    mx = np.zeros(nbin)
    np.maximum.at(mx, b, r)
    return P[r >= frac * mx[b]]


def describe_rim(
    V: np.ndarray,
    T: np.ndarray,
    loop: np.ndarray,
    fr: Frame,
    g,
    side: int,
    basis: Basis,
    window: float = 0.025,
    nsec: int = 10,
    deg: int = 3,
    rho_max: float | None = None,
) -> Rim:
    """Smyčku seřadí podle úhlu a popíše; povrch ρ(θ, z) nafituje z řezů g = g_cut − side·k·δ (do sítě)."""
    th, z, rho = fr.cyl(V[loop])
    d = np.angle(np.exp(1j * np.diff(np.r_[th, th[0]])))
    if d.sum() < 0:
        loop, th, z, rho = loop[::-1], th[::-1], z[::-1], rho[::-1]
    k = int(np.argmin(np.mod(th, 2 * np.pi)))
    loop, th, z, rho = (np.roll(x, -k) for x in (loop, th, z, rho))
    back_steps = int((np.angle(np.exp(1j * np.diff(np.r_[th, th[0]]))) <= 0).sum())
    cz = fit_periodic(th, z, basis)
    cr = fit_periodic(th, rho, basis)
    B = basis.eval(th)
    res = np.hypot(B @ cz - z, B @ cr - rho)
    gv = g(V)
    g0 = float(np.median(gv[loop]))
    rmax = rho_max if rho_max is not None else 1.6 * rho.max()
    pts = [V[loop]]
    for i in range(1, nsec + 1):
        P = section_points(V, T, gv, g0 - side * window * i / nsec)
        if len(P):
            _, _, pr = fr.cyl(P)
            pts.append(outer_only(P[pr < rmax], fr))
    P = np.vstack(pts)
    pt, pz, pr = fr.cyl(P)
    model = fit_surface(pt, pz, pr, basis, float(z.mean()), deg)
    rim = Rim(loop, th, cz, cr, basis, model, (float(res.mean()), float(res.max())))
    rim.back_steps = back_steps
    return rim


def zone_model(
    V: np.ndarray,
    T: np.ndarray,
    fr: Frame,
    zlo: float,
    zhi: float,
    basis: Basis,
    n: int = 14,
    deg: int = 3,
    rho_max: float = 0.09,
) -> SurfaceModel:
    """ρ(θ, z) povrchu trubice v pásmu z ∈ [zlo, zhi] (řezy kolmo na osu, jen vnější povrch)."""
    zv = fr.cyl(V)[1]
    P = []
    for zz in np.linspace(zlo, zhi, n):
        Q = section_points(V, T, zv, zz)
        if len(Q):
            P.append(outer_only(Q[fr.cyl(Q)[2] < rho_max], fr))
    P = np.vstack(P)
    th, z, r = fr.cyl(P)
    return fit_surface(th, z, r, basis, 0.5 * (zlo + zhi), deg)


def cut_function(fr: Frame, kind: str = "perp", z: float = 0.0, tilt_deg: float = 0.0, iso=None):
    """Řezná funkce g(V) (řez = g = 0): 'perp' kolmo na osu ve výšce z; 'oblique' skloněná; 'iso' křivka z(θ)."""
    if kind == "perp":
        return lambda V: fr.cyl(V)[1] - z
    if kind == "oblique":
        tg = np.tan(np.radians(tilt_deg))
        return lambda V: (fr.cyl(V)[1] - z) - tg * ((V - fr.o) @ fr.e1)
    if kind == "iso":
        b, cz = iso
        off = z - cz[0]
        return lambda V: fr.cyl(V)[1] - (b.eval(fr.cyl(V)[0]) @ cz + off)
    raise ValueError(kind)


def iso_curve(V: np.ndarray, T: np.ndarray, f: np.ndarray, level: float, fr: Frame, rho_max: float = 0.09, K: int = 4):
    """Izočára vah popsaná z(θ) – pro řez 'iso'."""
    P = section_points(V, T, f, level)
    P = P[fr.cyl(P)[2] < rho_max]
    th, z, _ = fr.cyl(P)
    b = Basis("fourier", K)
    return b, fit_periodic(th, z, b)


def similarity(src: np.ndarray, dst: np.ndarray, rotate: bool = True):
    """Umeyama: dst ≈ s·R·src + t. Vrací (s, R, t)."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    s0 = np.sqrt((B ** 2).sum() / (A ** 2).sum())
    if not rotate:
        return s0, np.eye(3), md - s0 * ms
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum()
    return s, R, md - s * R @ ms


__all__ = [
    "Basis", "Cut", "Frame", "Rim", "SurfaceModel", "boundary_loops", "cut_function", "cut_levelset",
    "describe_rim", "edges_of", "face_normals", "fit_periodic", "fit_surface", "flood", "iso_curve",
    "outer_only", "quads_to_tris", "section_points", "similarity", "tri_min_angle", "zone_model",
]
