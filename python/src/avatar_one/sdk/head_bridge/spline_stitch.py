"""Přišití detailní části (hlava, ruka, noha) na tělo avatara: řez, popis okraje, zarovnání, přemostění.

Obecný postup (trubicová část – krk, zápěstí, holeň – s osou `Frame`):
1. řez sítě nulovou hladinou funkce g(V) (rovina kolmo na osu, šikmá rovina, izočára vah …);
   přeťaté trojúhelníky se rozdělí (nové vrcholy přesně na hladině, vrcholy velmi blízko hladiny se na ni
   přisunou – bez tenkých třísek), odebere se jen souvislá oblast g > 0 obsahující `seed` (zbytek sítě,
   např. ramena nad rovinou, zůstane),
2. okraj = uzavřená smyčka; v cylindrických souřadnicích osy (θ, z, ρ) se popíše periodickou funkcí úhlu
   (`Basis`: Fourierova řada / periodická kubická B-spline) – parametrizace úhlem, ne indexem,
3. povrch u řezu = graf ρ(θ, z) (báze v θ × polynom v z) z hustých řezů sítě rovnoběžných s řezem →
   poloha, tečna ∂ρ/∂z i křivost ∂²ρ/∂z² na okraji,
4. přemostění: prstence mezi smyčkami (počet bodů lineárně od N_a do N_b, sešití „zipem“ podle úhlu),
   tvar podél osy Hermitem – kubický (spojitá tečna, C1) nebo kvintický (i křivost, C2),
5. metriky švu (`seam_metrics`): mezera, skok normály (diedrální úhel přes šev, sklon poledníku), skok
   křivosti poledníků, obvod, kvalita trojúhelníků.
Vše v našich osách (y nahoru, z dopředu), metry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree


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
        return (self.o + z[..., None] * self.a + (rho * np.cos(th))[..., None] * self.e1
                + (rho * np.sin(th))[..., None] * self.e2)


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
        # periodická kubická B-spline: K uzlů na kružnici, báze = zabalené B-spliny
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
    t: np.ndarray  # (n,) poloha mezi a a b (nový = (1−t)·a + t·b; původní: a=b, t=0)
    loop: np.ndarray  # okrajová smyčka řezu (indexy do V)
    snapped: int = 0
    moved: float = 0.0  # max posun přisunutých vrcholů (m)

    face_src: np.ndarray | None = None  # zdrojový trojúhelník každého výstupního

    def corner_attr(self, T_src: np.ndarray, C: np.ndarray) -> np.ndarray:
        """Atribut po rozích trojúhelníků (UV, (m_src, 3, k)) na trojúhelníky po řezu: rohy z původních
        vrcholů převezmou roh zdrojového trojúhelníku, nové vrcholy na hraně interpolují dva rohy."""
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


def cut_levelset(V: np.ndarray, T: np.ndarray, f: np.ndarray, seed: int, snap: float = 0.2,
                 split: bool = False) -> Cut:
    """Odstraní souvislou oblast f > 0 obsahující `seed`, přeťaté trojúhelníky rozdělí na hladině f = 0.
    split=True: nic neodstraní, jen rozdělí přeťaté trojúhelníky (obě strany; seed se ignoruje) –
    síť pak má na hladině f = 0 řadu hran (`loop` prázdná, okraj nevzniká).

    `snap`: vrchol, jehož průsečík na některé hraně je blíž než snap·délka hrany, se na průsečík přisune
    (f = 0) – okraj pak nemá třísky; posun je malý (≤ snap·hrana)."""
    V = V.astype(float).copy()
    f = f.astype(float).copy()
    n = len(V)
    if not split:
        drop = flood(T, n, f > 0, seed)
        f = np.where((f > 0) & ~drop, -1.0, f)  # kladné mimo odstraňovanou oblast = ponechat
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
    # vypustit degenerované a nepoužité
    okT = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    T2, fsrc = T2[okT], np.array(fsrc, np.int64)[okT]
    used = np.unique(T2)
    remap = -np.ones(len(V2), np.int64)
    remap[used] = np.arange(len(used))
    on = np.zeros(len(V2), bool)
    on[n:] = True
    on[:n] |= (f == 0)
    loops = boundary_loops(remap[T2])
    on2 = on[used]
    new_loops = [lp for lp in loops if on2[lp].mean() > 0.9]
    loop = max(new_loops, key=len) if new_loops else np.zeros(0, np.int64)
    c = Cut(V2[used], remap[T2], S[used], tt[used], loop, snapped, moved, fsrc)
    if split:
        c.problems = []
        return c
    # platnost: právě jedna nová smyčka, nedotýká se původního okraje sítě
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
    cz: np.ndarray  # koeficienty z(θ)
    crho: np.ndarray
    basis: Basis
    model: SurfaceModel
    loop_res: tuple  # (průměr, max) odchylka popisu smyčky (m)

    def z(self, th):
        return self.basis.eval(th) @ self.cz

    def rho(self, th):
        return self.basis.eval(th) @ self.crho


def outer_only(P: np.ndarray, fr: Frame, nbin: int = 72, frac: float = 0.85) -> np.ndarray:
    """Jen vnější povrch: v každém úhlovém výseku zahodí body hluboko uvnitř (ústní dutina, víčka …)."""
    if len(P) == 0:
        return P
    th, z, r = fr.cyl(P)
    b = ((th + np.pi) / (2 * np.pi) * nbin).astype(int) % nbin
    mx = np.zeros(nbin)
    np.maximum.at(mx, b, r)
    return P[r >= frac * mx[b]]


def describe_rim(V: np.ndarray, T: np.ndarray, loop: np.ndarray, fr: Frame, g, side: int, basis: Basis,
                 window: float = 0.025, nsec: int = 10, deg: int = 3, rho_max: float | None = None) -> Rim:
    """Smyčku seřadí podle úhlu a popíše; povrch ρ(θ, z) nafituje z řezů g = g_cut − side·k·δ (do sítě)."""
    th, z, rho = fr.cyl(V[loop])
    # směr smyčky: rostoucí úhel; začátek u nejmenšího úhlu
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
    # povrch u řezu: husté řezy rovnoběžné s řezem, do strany sítě
    gv = g(V)
    g0 = float(np.median(gv[loop]))
    rmax = rho_max if rho_max is not None else 1.6 * rho.max()
    pts = [V[loop]]
    for i in range(1, nsec + 1):
        P = section_points(V, T, gv, g0 - side * window * i / nsec)
        if len(P):
            pt, pz, pr = fr.cyl(P)
            pts.append(outer_only(P[pr < rmax], fr))
    P = np.vstack(pts)
    pt, pz, pr = fr.cyl(P)
    model = fit_surface(pt, pz, pr, basis, float(z.mean()), deg)
    rim = Rim(loop, th, cz, cr, basis, model, (float(res.mean()), float(res.max())))
    rim.back_steps = back_steps  # kroky smyčky proti směru úhlu (0 = hvězdicová smyčka kolem osy)
    return rim


# ----------------------------------------------------------------------------- zarovnání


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


# ----------------------------------------------------------------------------- přemostění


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
    """Prstence mezi okrajem strany a (tělo) a b (přišitá část). Vrací (body, trojúhelníky v indexech
    [a | b | nové], prstence, s nových bodů, θ nových bodů). order 3 = kubický Hermite (C1), 5 = kvintický (C2)."""
    na, nb = len(Va), len(Vb)
    za_l, zb_l = fr.cyl(Va[ra.idx])[1], fr.cyl(Vb[rb.idx])[1]
    L = float(np.median(zb_l) - np.median(za_l))
    if edge is None:
        def mean_edge(V, idx):
            P = V[idx]
            return np.linalg.norm(P - np.roll(P, -1, 0), axis=1).mean()
        edge = min(mean_edge(Va, ra.idx), mean_edge(Vb, rb.idx))  # jemnější strana
    M = max(min_rings + 1, int(round(abs(L) / edge)))
    Na, Nb = len(ra.idx), len(rb.idx)
    # zbytky popisu smyčky (skutečné body vs. model) – plynule se rozpustí v pásu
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
            # zbytek k TĚTIVĚ okraje (skutečná hrana sítě mezi body smyčky), ne lineárně mezi body –
            # u hrubé sítě leží tětiva uvnitř hladkého modelu a první prstenec by jinak vystoupil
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
    for it in range(iters):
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


# ----------------------------------------------------------------------------- metriky



def meridians(V: np.ndarray, T: np.ndarray, fr: Frame, n: int = 96, zlim=(-0.05, 0.05), step: float = 0.001,
              rmax: float = 0.12):
    """Poledníky ρ(z) pro n úhlů: průsečík sítě s polorovinou obsahující osu, na každé výšce vnější
    povrch (největší ρ ≤ rmax; vnitřní geometrie – ústa, víčka – se ignoruje). Vrací (θ, z, ρ[n, nz])."""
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
        P = np.stack(pts, 1)  # (m, 3 hrany, 2)
        ok = np.isfinite(P[..., 0])
        good = ok.sum(1) == 2
        P, ok = P[good], ok[good]
        if not len(P):
            continue
        A = np.where(ok[:, :1, None], P[:, :1], P[:, 1:2])[:, 0]  # první platný
        B = np.where(ok[:, 2:3, None], P[:, 2:3], P[:, 1:2])[:, 0]  # druhý platný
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


def _onesided(z, r, z0, side, w):
    m = np.isfinite(r) & ((z - z0) * side >= -1e-9) & (np.abs(z - z0) <= w + 1e-9)
    if m.sum() < 4:
        return np.nan, np.nan
    c = np.polyfit(z[m] - z0, r[m], 2)
    return c[1], 2 * c[0]  # ρ', ρ''


def profile_curvature(rho_z, rho_zz):
    return rho_zz / (1 + rho_z ** 2) ** 1.5


def meridian_jumps(V: np.ndarray, T: np.ndarray, fr: Frame, seams: list, n: int = 96) -> dict:
    """Skok sklonu poledníku (°) a křivosti (1/m) přes švy. seams = [(θ→z, okno pod, okno nad), …]:
    sklon a křivost z jednostranných kvadratických fitů (okna nepřekročí sousední šev)."""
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
        return {"sklon_skok_mean": np.nan, "sklon_skok_max": np.nan, "krivost_skok_mean": np.nan,
                "krivost_skok_max": np.nan}
    return {"sklon_skok_mean": float(ds.mean()), "sklon_skok_p95": float(np.percentile(ds, 95)),
            "sklon_skok_max": float(ds.max()), "krivost_skok_mean": float(dk.mean()),
            "krivost_skok_p95": float(np.percentile(dk, 95)), "krivost_skok_max": float(dk.max())}


def seam_metrics(V: np.ndarray, T: np.ndarray, part: np.ndarray, fr: Frame, seams: list, ref=None) -> dict:
    """Metriky švu. `part` = část trojúhelníku (0 tělo, 1 pás, 2 přišitá část); `seams` jako u
    `meridian_jumps`; `ref` = (V, T) původního těla pro srovnání obvodu."""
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
    # otevřené hrany / nekonzistentní orientace u švu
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


# ----------------------------------------------------------------------------- celé přišití


def zone_model(V: np.ndarray, T: np.ndarray, fr: Frame, zlo: float, zhi: float, basis: Basis, n: int = 14,
               deg: int = 3, rho_max: float = 0.09) -> SurfaceModel:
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
    """Řezná funkce g(V) (řez = g = 0): 'perp' kolmo na osu ve výšce z; 'oblique' rovina skloněná o tilt
    (kladný = vpředu výš); 'iso' = křivka z(θ) (Basis, koeficienty) posunutá na střední výšku z."""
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
    """Izočára vah (např. hlava/(hlava+krk) = 0,5) popsaná z(θ) – pro řez 'iso'."""
    P = section_points(V, T, f, level)
    P = P[fr.cyl(P)[2] < rho_max]
    th, z, _ = fr.cyl(P)
    b = Basis("fourier", K)
    return b, fit_periodic(th, z, b)


@dataclass
class Attached:
    V: np.ndarray
    T: np.ndarray
    W: np.ndarray
    part: np.ndarray  # trojúhelník: 0 tělo, 1 pás, 2 přišitá část
    vpart: np.ndarray  # vrchol
    rim_body: Rim
    rim_part: Rim
    cut_body: Cut
    cut_part: Cut
    part_before: np.ndarray  # vrcholy přišité části před lokálním dorovnáním (po řezu)
    info: dict


def attach(Vb: np.ndarray, Tb: np.ndarray, Wb: np.ndarray, Vp: np.ndarray, Tp: np.ndarray, Wp: np.ndarray,
           fr: Frame, g, seed_body: int, seed_part: int, basis: Basis = Basis(), band: float = 0.01,
           bridge_kind: str = "h3", align: str = "local", falloff: float = 0.03, min_rings: int | None = None,
           snap: float = 0.2, window: float = 0.025) -> Attached:
    """Přišije část (Vp, Tp, už zarovnanou podobností) na tělo (Vb, Tb) podél řezu g = 0.

    Tělo se řízne v g = −band/2 (ponechá se strana g < 0 kromě oblasti dosažitelné ze seed_body),
    část v g = +band/2. align: 'sim' (nic), 'affine' (2D afinní v rovině řezu na celou část),
    'local' (část se v pásmu `falloff` nad řezem plynule přelije na PŮVODNÍ povrch těla – tvar části
    výš beze změny). bridge_kind: 'h3' (C1), 'h5' (C2), 'weld' (bez pásu, zip + Taubin).
    Váhy: tělo interpolací (nové vrcholy řezu), část `Wp`, pás lineárně mezi okraji podle s."""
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

        def at(th_l, W_l, th):
            o = np.argsort(np.mod(th_l, 2 * np.pi))
            u = np.mod(th_l, 2 * np.pi)[o]
            k = np.searchsorted(u, np.mod(th, 2 * np.pi)) % len(u)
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


# ----------------------------------------------------------------------------- přesíťování pásu kolem švu


class BandSurface:
    """Povrch trubice jako graf ρ(θ, z) z poledníků sítě (`meridians`), volitelně vyhlazený Gaussem
    (σ v metrech podél osy i po obvodu) – bikubická interpolace, periodická v θ."""

    def __init__(self, V: np.ndarray, T: np.ndarray, fr: Frame, zlim, n: int = 192, step: float = 0.001,
                 rmax: float = 0.12, sigma: float = 0.0):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import gaussian_filter
        th, zg, R = meridians(V, T, fr, n, zlim=zlim, step=step, rmax=rmax)
        for i in range(n):  # díry (bez průsečíku) doplnit podél osy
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
        """Objem trubice mezi výškami (½ ∫∫ ρ² dθ dz) – m³."""
        m = (self.zg >= zlo) & (self.zg <= zhi)
        return float(0.5 * (self.R[:, m] ** 2).sum() * (2 * np.pi / len(self.th)) * (self.zg[1] - self.zg[0]))


def _loop_theta(V: np.ndarray, loop: np.ndarray, fr: Frame):
    """Smyčka seřazená s rostoucím úhlem; vrací (smyčka, θ, z, počet oběhů, počet kroků zpět)."""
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
    old2new: np.ndarray  # index starého vrcholu → nový (−1 = odstraněn)
    new_face: np.ndarray  # bool: trojúhelník vznikl přesíťováním
    info: dict


def remesh_band(V: np.ndarray, T: np.ndarray, region: np.ndarray, fr: Frame, L_of_s, rho_of,
                n_theta: int = 720) -> BandRemesh:
    """Přesíťuje prstencovou oblast (maska trojúhelníků `region` se dvěma okrajovými smyčkami kolem osy)
    sítí z prstenců. Okrajové smyčky a vše mimo oblast zůstanou beze změny. Prstenec s ∈ (0, 1):
    z(θ) = (1−s)·z_dol(θ) + s·z_hor(θ) (tvar okrajů se plynule přelije), rozestup podél osy = výška
    rovnostranného trojúhelníku cílové délky hrany L_of_s(s), body rovnoměrně po oblouku (každý druhý
    prstenec posunutý o půl kroku), ρ = rho_of(θ, z, s); sousední prstence sešité zipem."""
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
    """Viditelnost švu v pásu krku [zlo, zhi] (± 1,5 cm): skok hustoty sítě (největší poměr průměrné délky
    hrany v sousedních 5mm pásech; poměr 1 cm pod/nad každým švem), lom normál (průměr, p95, max), skok
    sklonu a křivosti poledníků přes švy i okraje oblasti, nejmenší úhel, objem trubice; s `ref` = (V, T)
    původní sítě i změna objemu a odchylka ploch (|Δρ| na polednících: průměr, p99, max)."""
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
