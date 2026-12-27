"""Načtení plného DQS tělového rigu (`base_rig.npz` i `default_body_rig.npz`) s per-corner UV."""

from __future__ import annotations

import pathlib

import numpy as np

from avatar_one.sdk.body.mesh import Mesh


def load_full_rig_and_uv(
    rig_path: pathlib.Path | str,
    body_only: bool = False,
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Načte plný DQS `Mesh` a vrátí trojúhelníky `(T_v, T_uv)` pro `base_rig.npz` i `default_body_rig.npz`.

    - `base_rig.npz`: rozloží quady `F (Q, 4)` + `uv (4Q, 2)` na trojúhelníky `(M, 3)` a `(M, 3, 2)`.
    - `default_body_rig.npz`: načte trojúhelníky `T (M, 3)` a per-vertex `UV (N, 2)` -> `T_uv = UV[T] (M, 3, 2)`.
      Při `body_only=True` a přítomném `n_body` vrátí pouze trojúhelníky těla (`T.max(axis=1) < n_body`).
    """
    rp = pathlib.Path(rig_path)
    with np.load(rp, allow_pickle=False) as d:
        if "T" in d.files and "F" not in d.files:
            T_all = np.asarray(d["T"], dtype=np.int32)
            UV_vert = np.asarray(d["UV"], dtype=np.float32)
            T_uv_all = UV_vert[T_all].astype(np.float32, copy=False)
            n_body = int(d["n_body"]) if "n_body" in d.files else None
            mesh = Mesh.from_rig(rp, coarse=False, device="cpu")
            if body_only and n_body is not None:
                mask_b = T_all.max(axis=1) < n_body
                return mesh, T_all[mask_b], T_uv_all[mask_b]
            return mesh, T_all, T_uv_all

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
