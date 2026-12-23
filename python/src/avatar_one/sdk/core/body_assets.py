"""Jednotné dohledání tělových assetů avatara (bez pevných absolutních cest).

Dva druhy rigu:

- **base rig** (`base_rig.npz`): původní 20 191-vrcholová quad DQS síť s per-corner UV (`F`, `uv`, `loop_vert`).
  Je to *vstup* řetězce: přišití hlavy (`head_bridge`), UV bake textury těla, export GLB a náhledy.
- **final body rig** (`default_body_rig.npz`): nové anatomické tělo (přišité nohy, ruce, zkrácený krk).
  Trojúhelníková síť `V/T/W/UV` + hrubá varianta `*_coarse` a `n_body`
  (prvních `n_body` vrcholů je tělo, zbytek hlava). Vedle leží ITHM meshe `default_body.bin` a `default_head.bin`.

Pořadí hledání (první existující vyhrává):

1. explicitní proměnná prostředí (`AVATAR_ONE_BASE_RIG`, `AVATAR_ONE_BODY_RIG`),
2. lokální `data/derived/avatar/_base/` v tomto repu (+ `data/models/` pro base rig).

Každý projekt nese vlastní kopii současného těla – žádné čtení ze sesterských rep za běhu.

`AVATAR_ONE_BODY=base` vypne použití finálního těla (vše jede na base rigu).
"""

from __future__ import annotations

import os
import pathlib

from avatar_one.sdk.core.paths import BASE_DIR, MODELS_DIR, REPO_ROOT, env_file

BASE_RIG_NAME = "base_rig.npz"
BODY_RIG_NAME = "default_body_rig.npz"
BODY_BIN_NAME = "default_body.bin"
HEAD_BIN_NAME = "default_head.bin"


def _env_path(name: str) -> pathlib.Path | None:
    return env_file(name)


def base_rig_candidates() -> list[pathlib.Path]:
    return [BASE_DIR / BASE_RIG_NAME, MODELS_DIR / BASE_RIG_NAME]


def body_rig_candidates() -> list[pathlib.Path]:
    return [BASE_DIR / BODY_RIG_NAME]


def find_base_rig() -> pathlib.Path | None:
    """Původní quad DQS rig (`base_rig.npz`) nebo `None`."""
    env = _env_path("AVATAR_ONE_BASE_RIG")
    if env is not None:
        return env
    for p in base_rig_candidates():
        if p.is_file():
            return p
    return None


def final_body_enabled() -> bool:
    return os.environ.get("AVATAR_ONE_BODY", "").strip().lower() not in ("base", "old", "0", "off")


def find_final_body_rig() -> pathlib.Path | None:
    """Nové anatomické tělo (`default_body_rig.npz`) nebo `None` (i když je vypnuté přes `AVATAR_ONE_BODY=base`)."""
    if not final_body_enabled():
        return None
    env = _env_path("AVATAR_ONE_BODY_RIG")
    if env is not None:
        return env
    for p in body_rig_candidates():
        if p.is_file():
            return p
    return None


def find_body_rig() -> pathlib.Path | None:
    """Rig pro pózu/fit: finální tělo, pokud existuje, jinak base rig."""
    return find_final_body_rig() or find_base_rig()


def find_final_body_meshes() -> tuple[pathlib.Path, pathlib.Path | None] | None:
    """ITHM meshe finálního těla `(default_body.bin, default_head.bin | None)` vedle `default_body_rig.npz`."""
    rig = find_final_body_rig()
    if rig is None:
        return None
    body = rig.with_name(BODY_BIN_NAME)
    if not body.is_file():
        return None
    head = rig.with_name(HEAD_BIN_NAME)
    return body, (head if head.is_file() else None)


def is_final_body_rig(path: str | os.PathLike) -> bool:
    """Rozliší formát rigu podle klíčů (`T` + `n_body` = finální tělo, `F` + `uv` = base rig)."""
    import numpy as np

    with np.load(pathlib.Path(path), allow_pickle=False) as d:
        return "T" in d.files and "F" not in d.files


def resolve_pipeline_skeleton_and_rig(repo_root: str | os.PathLike) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Deterministické dohledání aktivní šablony kostry a rigu vůči `repo_root` (1:1 s C++ `pipeline_hash.cpp`)."""
    root = pathlib.Path(repo_root)
    raw_skel = os.environ.get("AVATAR_ONE_SKELETON", "").strip()
    mode = raw_skel.lower()
    if mode in ("", "rig", "human-rig", "human-ragdoll-avatar"):
        skel_p = root / "templates" / "species" / "human-rig.json"
    elif mode in ("ragdoll", "human-ragdoll"):
        skel_p = root / "templates" / "species" / "human-ragdoll.json"
    else:
        skel_p = pathlib.Path(raw_skel).expanduser()

    cands: list[pathlib.Path] = []
    if final_body_enabled():
        raw_br = os.environ.get("AVATAR_ONE_BODY_RIG", "").strip()
        if raw_br:
            cands.append(pathlib.Path(raw_br).expanduser())
        cands.append(root / "data" / "derived" / "avatar" / "_base" / BODY_RIG_NAME)
    raw_base = os.environ.get("AVATAR_ONE_BASE_RIG", "").strip()
    if raw_base:
        cands.append(pathlib.Path(raw_base).expanduser())
    cands.append(root / "data" / "derived" / "avatar" / "_base" / BASE_RIG_NAME)
    cands.append(root / "data" / "models" / BASE_RIG_NAME)
    rig_p = next((p for p in cands if p.is_file()), None)
    return skel_p, rig_p
