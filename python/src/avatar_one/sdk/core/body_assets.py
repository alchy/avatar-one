"""Jednotné dohledání tělových assetů avatara (bez pevných absolutních cest).

Dva druhy rigu:

- **final body rig** (`default_body_rig.npz`, výchozí): 59 929-vrcholové anatomické tělo
  s odhaleným anatomickým krkem, přišitýma nohama a rukama. Trojúhelníková síť `V/T/W/UV`
  + hrubá varianta `*_coarse` a `n_body` (prvních `n_body` vrcholů je tělo, zbytek hlava).
  Vedle leží ITHM meshe `default_body.bin` a `default_head.bin`.
- **base rig** (`base_rig.npz`): původní 20 191-vrcholová quad DQS síť s per-corner UV (`F`, `uv`, `loop_vert`)
  pro legacy přišití hlavy, UV bake textury těla a zpětnou kompatibilitu (`AVATAR_ONE_BODY=base`).

Pořadí hledání (první existující vyhrává):

1. explicitní proměnná prostředí (`AVATAR_ONE_BODY_RIG`, `AVATAR_ONE_BASE_RIG`),
2. lokální `data/derived/avatar/_base/` v aktivním `data_dir(repo_root)` (+ `data/models/` pro base rig).

Tělové assety jsou 100 % lokální v tomto repozitáři (žádné čtení těla ze sesterských rep);
volitelný read-only fallback pro externí video/klip/masková metadata řídí `AVATAR_ONE_DISABLE_SIBLING_FALLBACK`.

`AVATAR_ONE_BODY=base` vypne použití finálního těla (vše jede na base rigu).
"""

from __future__ import annotations

import os
import pathlib

from avatar_one.sdk.core.paths import default_species_template, derived_dir, env_file, models_dir

BASE_RIG_NAME = "base_rig.npz"
BODY_RIG_NAME = "default_body_rig.npz"
BODY_BIN_NAME = "default_body.bin"
HEAD_BIN_NAME = "default_head.bin"


def _env_path(name: str) -> pathlib.Path | None:
    return env_file(name)


def _base_dir(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    return derived_dir(repo_root) / "avatar" / "_base"


def base_rig_candidates(repo_root: str | os.PathLike | None = None) -> list[pathlib.Path]:
    return [_base_dir(repo_root) / BASE_RIG_NAME, models_dir(repo_root) / BASE_RIG_NAME]


def body_rig_candidates(repo_root: str | os.PathLike | None = None) -> list[pathlib.Path]:
    return [_base_dir(repo_root) / BODY_RIG_NAME]


def find_base_rig(repo_root: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Původní quad DQS rig (`base_rig.npz`) nebo `None`."""
    env = _env_path("AVATAR_ONE_BASE_RIG")
    if env is not None:
        return env
    for p in base_rig_candidates(repo_root):
        if p.is_file():
            return p
    return None


def final_body_enabled() -> bool:
    return os.environ.get("AVATAR_ONE_BODY", "").strip().lower() not in ("base", "old", "0", "off")


def find_final_body_rig(repo_root: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Nové anatomické tělo (`default_body_rig.npz`) nebo `None` (i když je vypnuté přes `AVATAR_ONE_BODY=base`)."""
    if not final_body_enabled():
        return None
    env = _env_path("AVATAR_ONE_BODY_RIG")
    if env is not None:
        return env
    for p in body_rig_candidates(repo_root):
        if p.is_file():
            return p
    return None


def find_body_rig(repo_root: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Rig pro pózu/fit: finální tělo, pokud existuje, jinak base rig."""
    return find_final_body_rig(repo_root) or find_base_rig(repo_root)


def find_final_body_meshes(repo_root: str | os.PathLike | None = None) -> tuple[pathlib.Path, pathlib.Path | None] | None:
    """ITHM meshe finálního těla `(default_body.bin, default_head.bin | None)` vedle `default_body_rig.npz`."""
    rig = find_final_body_rig(repo_root)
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
    try:
        skel_p = default_species_template(root)
    except ValueError:
        skel_p = pathlib.Path(os.environ.get("AVATAR_ONE_SKELETON", "").strip()).expanduser()

    rig_p = find_body_rig(root)
    return skel_p, rig_p
