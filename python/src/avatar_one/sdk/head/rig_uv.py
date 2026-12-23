"""Načtení plného DQS tělového rigu (`base_rig.npz`) a rozklad quadů na trojúhelníky s per-corner UV."""

from __future__ import annotations

import pathlib

import numpy as np

from avatar_one.sdk.body.mesh import Mesh


def load_full_rig_and_uv(rig_path: pathlib.Path | str) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Načte plný 20 191-vrcholový DQS `Mesh` a rozloží quady na trojúhelníky `(T_v, T_uv)`."""
    rp = pathlib.Path(rig_path)
    d = np.load(rp, allow_pickle=False)
    F_quad = np.asarray(d["F"], dtype=np.int32)                         # (Q, 4)
    uv_quad = np.asarray(d["uv"], dtype=np.float32).reshape(-1, 4, 2)   # (Q, 4, 2)

    # Rozklad každého quadu [0,1,2,3] na 2 trojúhelníky [0,1,2] a [0,2,3] se shodným UV mapováním
    t1_v = F_quad[:, [0, 1, 2]]
    t2_v = F_quad[:, [0, 2, 3]]
    t1_uv = uv_quad[:, [0, 1, 2], :]
    t2_uv = uv_quad[:, [0, 2, 3], :]

    T_v = np.concatenate([t1_v, t2_v], axis=0)      # (M, 3)
    T_uv = np.concatenate([t1_uv, t2_uv], axis=0)   # (M, 3, 2)
    valid = T_v[:, 1] != T_v[:, 2]
    T_v = T_v[valid]
    T_uv = T_uv[valid]

    mesh = Mesh.from_rig(rp, coarse=False, device="cpu")
    return mesh, T_v, T_uv


_load_full_rig_and_uv = load_full_rig_and_uv

__all__ = [
    "_load_full_rig_and_uv",
    "load_full_rig_and_uv",
]
