"""Pravidla lidské anatomie pro rag-doll (vazby mezi klouby, nad rámec rozsahů jednotlivých DOF).

Každé pravidlo vrací reziduum v radiánech (0 = v pořádku); `penalty` = součet čtverců, `residuals` pro IK
(nejmenší čtverce). Pravidla:
  1. rytmus lopatky a ramene: klíční kost/lopatka se zvedá a předsouvá až s paží nad ~60° (poměr ~1:2);
     paže dole -> klíční kost u klidu (rameno nevyjíždí nahoru),
  2. rameno: zakloněná paže (extenze) nejde zároveň vysoko do abdukce; rozsah vnitřní/vnější rotace
     se zužuje s nízkou paží (vnější rotace s paží dole max ~60°),
  3. zápěstí: flexe/extenze a úklon tvoří elipsu,
  4. kyčel: velká abdukce snižuje flexi a naopak; extenze kyčle se sníží při abdukci,
  5. páteř: flexe a natočení se dělí mezi bederní a hrudní úsek (hrudník nese víc natočení, bedra víc
     flexe); krk – natočení hlavně v krční páteři, kývnutí v atlasu; páteř je elastická křivka – úklon
     do strany ~3× tužší než ohnutí v profilu, zakřivení plynulé mezi bedry, hrudníkem a krkem,
  6. krajní polohy: posledních 15 % rozsahu měkce penalizované (člověk v krajních polohách nestojí).
"""

from __future__ import annotations

import numpy as np

from .species import template_sha8

D = np.radians


def _ix(t, names):
    out = {}
    for n in names:
        try:
            out[n] = t.dof_index(n)
        except (KeyError, ValueError):
            pass
    return out


class Anatomy:
    def __init__(self, t, q_rest: np.ndarray | None = None):
        self.t = t
        self.rest = np.zeros(len(t.dofs)) if q_rest is None else np.asarray(q_rest, float)
        self.lo, self.hi = (np.asarray(x, float) for x in t.rom)
        self.ix = _ix(t, [d.name for d in t.dofs])

    def _g(self, q, n):
        i = self.ix.get(n)
        return None if i is None else q[i]

    def residuals(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        g = lambda n: self._g(q, n)  # noqa: E731
        r = []
        for s in ("l", "r"):
            fl, ab = g(f"shoulder_flexion_{s}"), g(f"shoulder_abduction_{s}")
            el, pr = g(f"sternoclavicular_elevation_{s}"), g(f"sternoclavicular_protraction_{s}")
            ir = g(f"shoulder_int_rotation_{s}")
            if fl is not None and ab is not None:
                lift = max(fl, ab)  # zvednutí paže (rovina zvedání)
                if el is not None:
                    el0 = self.rest[self.ix[f"sternoclavicular_elevation_{s}"]]
                    want = el0 + 0.33 * max(lift - D(60), 0.0)  # rytmus ~1:2 nad 60°
                    r.append((el - want) * (1.0 if el > want else 0.5))
                if pr is not None:
                    pr0 = self.rest[self.ix[f"sternoclavicular_protraction_{s}"]]
                    want_p = pr0 + 0.25 * max(fl - D(60), 0.0)
                    r.append(max(abs(pr - want_p) - D(8), 0.0))
                # extenze (fl < 0) zároveň s vysokou abdukcí
                r.append(max(-fl - D(20), 0.0) * max(ab - D(60), 0.0) / D(30))
                # vnější rotace s paží dole
                if ir is not None:
                    ext_lim = D(60) + 0.3 * max(lift - D(30), 0.0)
                    r.append(max(-ir - ext_lim, 0.0))
            wf, wr = g(f"wrist_flexion_{s}"), g(f"wrist_radial_dev_{s}")
            if wf is not None and wr is not None:
                a = D(80) if wf > 0 else D(70)
                b = D(20) if wr > 0 else D(30)
                e = (wf / a) ** 2 + (wr / b) ** 2
                r.append(max(np.sqrt(e) - 1.0, 0.0) * D(30))
            hf, ha = g(f"hip_flexion_{s}"), g(f"hip_abduction_{s}")
            if hf is not None and ha is not None:
                r.append(max(hf / D(120) + max(ha, 0.0) / D(45) - 1.35, 0.0) * D(40))
                r.append(max(-hf - (D(20) - 0.3 * max(ha, 0.0)), 0.0))
            kf = g(f"knee_flexion_{s}")
            if hf is not None and kf is not None:
                # Stojící hyperextenze kyčle: záklon kyčle pod -4° při téměř propnutém koleni (< 20°)
                straight_w = max(0.0, 1.0 - max(kf, 0.0) / D(20))
                r.append(straight_w * max(-hf - D(4), 0.0) * 1.5)
        # páteř: poměr bederní/hrudní (flexe ~60/40, natočení ~20/80)
        lf, tf = g("lumbar_flexion"), g("thoracic_flexion")
        if lf is not None and tf is not None:
            tot = lf + tf
            r.append(0.3 * (tf - 0.4 * tot))
        lt, tt = g("lumbar_twist"), g("thoracic_twist")
        if lt is not None and tt is not None:
            tot = lt + tt
            r.append(0.3 * (lt - 0.2 * tot))
            r.append(0.45 * max(abs(tot) - D(15), 0.0))
        # páteř jako elastická křivka (ne lomená čára): pružina – úklon do strany ~3× tužší než ohnutí v profilu;
        # zakřivení se rozkládá plynule (bedra ~ hrudník ~ krk), bez zlomu v jednom článku
        lb, tb, cb = g("lumbar_bend"), g("thoracic_bend"), g("cervical_bend")
        cfl = g("cervical_flexion")
        if lb is not None and tb is not None:
            r.append(0.25 * max(abs(lb) + abs(tb) - D(8), 0.0) * 1.7)  # boční tuhost (měkce nad 8°)
            r.append(0.35 * (tb - 0.8 * lb))  # plynulý úklon: hrudník ~ bedra
        if lf is not None and tf is not None:
            r.append(0.12 * max(abs(lf) + abs(tf) - D(15), 0.0))  # tuhost v profilu (měkčí)
        if tb is not None and cb is not None:
            r.append(0.2 * max(abs(cb - tb) - D(15), 0.0))  # krk navazuje na hrudník
        if tf is not None and cfl is not None:
            r.append(0.15 * max(abs(cfl - tf) - D(25), 0.0))
        an = g("atlanto_nod")
        if cfl is not None and an is not None:
            r.append(0.2 * max(abs(an) - D(15), 0.0))
        # krajní polohy: per-side okraj omezený vzdáleností od neutrálu (0), aby neutrál měl vždy 0 penalizaci
        span = self.hi - self.lo
        m_base = 0.15 * span
        m_lo = np.minimum(m_base, np.maximum(np.abs(self.lo) - D(5), 0.0))
        m_hi = np.minimum(m_base, np.maximum(np.abs(self.hi) - D(5), 0.0))
        lo_on = (self.lo < -D(5)) & (m_lo > D(1)) & (span >= D(15))
        hi_on = (self.hi > D(5)) & (m_hi > D(1)) & (span >= D(15))
        lo_pen = np.where(lo_on, np.maximum(self.lo + m_lo - q, 0.0) / np.maximum(m_lo, 1e-6) * D(5), 0.0)
        hi_pen = np.where(hi_on, np.maximum(q - (self.hi - m_hi), 0.0) / np.maximum(m_hi, 1e-6) * D(5), 0.0)
        r.extend(list(lo_pen) + list(hi_pen))
        return np.asarray(r, float)

    def penalty(self, q: np.ndarray) -> float:
        """Součet čtverců reziduí (rad²) – přičítá se k loss fitu s vahou."""
        r = self.residuals(q)
        return float((r ** 2).sum())

    def report(self, q: np.ndarray) -> dict:
        """Hlavní porušení (pro stránku rag-dollu): jméno pravidla -> stupně."""
        q = np.asarray(q, float)
        out = {}
        for s in ("l", "r"):
            fl, ab = self._g(q, f"shoulder_flexion_{s}"), self._g(q, f"shoulder_abduction_{s}")
            el = self._g(q, f"sternoclavicular_elevation_{s}")
            if fl is not None and ab is not None and el is not None:
                el0 = self.rest[self.ix[f"sternoclavicular_elevation_{s}"]]
                want = el0 + 0.33 * max(max(fl, ab) - D(60), 0.0)
                if el - want > D(5):
                    out[f"rameno_{s}_zvednute"] = float(np.degrees(el - want))
        return out


_CACHE: dict[tuple, Anatomy] = {}


def _cache_key(t) -> tuple:
    dof_names = tuple(getattr(t, "dof_names", None) or (d.name for d in getattr(t, "dofs", ())))
    sha = getattr(t, "sha8", "") or (template_sha8(t) if hasattr(t, "segments") else "")
    return (str(getattr(t, "id", "")), str(sha), len(dof_names), dof_names)


def for_template(t, q_rest=None) -> Anatomy:
    k = _cache_key(t)
    if k not in _CACHE:
        _CACHE[k] = Anatomy(t, q_rest)
    elif q_rest is not None:  # klidová póza avatara má přednost (rytmus lopatky od klidu)
        _CACHE[k].rest = np.asarray(q_rest, float)
    return _CACHE[k]
