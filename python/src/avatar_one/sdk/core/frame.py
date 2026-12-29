"""L0 kanonický souřadný rámec (docs/ARCHITECTURE.md §1).

Jednotky SI: metr, radián, kilogram, sekunda, newton.

Osy těla (pravotočivé, Y nahoru jako glTF):
    +X  levá strana postavy (laterálně vlevo)
    +Y  nahoru (kraniálně)
    +Z  dopředu (anteriorně), postava se dívá do +Z

Nulová póza = anatomická poloha: stoj, paže podél těla, dlaně dopředu, segmenty
rovnoběžné s osami světa.

Zrcadlení L/P je odraz přes rovinu YZ (x -> -x). Bod se zrcadlí jako vektor,
osa rotace jako pseudovektor: a' = (a_x, -a_y, -a_z). Tím si zrcadlený kloub
zachová význam kladného směru (flexe vlevo i vpravo je kladná).
"""

from __future__ import annotations

import numpy as np

LEFT = "l"
RIGHT = "r"
SIDES = (LEFT, RIGHT)

MIRROR = np.diag([-1.0, 1.0, 1.0])


def mirror_point(p) -> np.ndarray:
    """Bod nebo posun zrcadlený na druhou stranu těla."""
    return np.asarray(p, dtype=float) @ MIRROR


def mirror_axis(a) -> np.ndarray:
    """Osa rotace (pseudovektor) zrcadlená na druhou stranu těla."""
    a = np.asarray(a, dtype=float)
    return np.array([a[0], -a[1], -a[2]])


def other_side(side: str) -> str:
    return RIGHT if side == LEFT else LEFT
