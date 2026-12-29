"""Read-only loader bank hlavy z `assets/default_head/` a `$AVATAR_BANKS_DIR` (fallback `$HOME/AvatarBanks`, formát `ithaca-avatar-project` v2 / `ithaca-artifact` v1).

Nikdy nehardcoduje čísla revizí (`r1`, `r9`) ani fixní počet vrcholů — vždy čte dynamicky z `files[]`
v hlavičkách `*.artifact.json`.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from avatar_one.sdk.core.paths import (
    avatar_banks_root as _avatar_banks_root,
    default_head_bank_dir as _default_head_bank_dir,
)
from avatar_one.sdk.head.contract import HeadBankInfo, HeadPack


def default_avatar_banks_root() -> pathlib.Path:
    """Vrátí kořenovou složku AvatarBanks z `AVATAR_BANKS_DIR` s fallbackem na `$HOME/AvatarBanks`."""
    return _avatar_banks_root()


DEFAULT_AVATAR_BANKS_ROOT = default_avatar_banks_root()
_UNSET = object()


def default_head_bank_dir(repo_root: pathlib.Path | None = None) -> pathlib.Path:
    """Vrátí cestu k výchozí základní hlavě přímo v repu (`assets/default_head/`)."""
    return _default_head_bank_dir(repo_root)


def _unpack_typed_array(obj: Any) -> np.ndarray:
    """Rozbalí typované pole z `ithaca-artifact` msgpack (`{data, dtype, shape}`)."""
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, dict) and "data" in obj and "dtype" in obj:
        raw = obj["data"]
        dtype = np.dtype(obj["dtype"])
        arr = np.frombuffer(raw, dtype=dtype)
        shape = obj.get("shape")
        if shape is not None:
            arr = arr.reshape(tuple(int(s) for s in shape))
        return arr.copy()
    return np.asarray(obj)


def _read_artifact_header(json_path: pathlib.Path) -> tuple[dict[str, Any], dict[str, pathlib.Path]]:
    """Načte `*.artifact.json` a vrátí `(doc, {role_name: resolved_file_path})` z `files[]`."""
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    files_map: dict[str, pathlib.Path] = {}
    for entry in doc.get("files", []):
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("name") or entry.get("role") or "")
        rel_p = str(entry.get("path") or entry.get("file") or "")
        if role and rel_p:
            files_map[role] = json_path.parent / rel_p
    return doc, files_map


def _unpack_msgpack(path: pathlib.Path) -> dict[str, Any]:
    import msgpack

    return msgpack.unpackb(path.read_bytes(), raw=False)


def _find_neck_boundary_loop(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Najde otevřený spodní okrajový loop krku (hrany patřící právě 1 trojúhelníku, nejnižší Y)."""
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in triangles:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    boundary_verts = sorted({u for (u, v), cnt in edges.items() if cnt == 1 for u in (u, v)})
    if not boundary_verts:
        return np.zeros((0,), dtype=np.int32)
    bv = np.asarray(boundary_verts, dtype=np.int32)
    # Nejnižší komponenta / pásmo Y (spodní okraj krku, odfiltruje případné otvory očí/úst)
    y_min = float(positions[bv, 1].min())
    y_span = float(positions[:, 1].max() - positions[:, 1].min())
    neck_mask = positions[bv, 1] <= (y_min + max(0.035, 0.16 * y_span))
    return bv[neck_mask]


def inspect_head_bank(bank_dir: pathlib.Path, *, is_default: bool = False) -> HeadBankInfo | None:
    """Zkontroluje jednu složku banky hlavy (`project.json` v2 + `head_shape.artifact.json`)."""
    bank_dir = pathlib.Path(bank_dir)
    proj_p = bank_dir / "project.json"
    head_p = bank_dir / "head_fit" / "head_shape.artifact.json"
    if not (proj_p.is_file() and head_p.is_file()):
        return None
    try:
        proj = json.loads(proj_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if proj.get("format") != "ithaca-avatar-project" or int(proj.get("version", 0)) != 2:
        return None

    tex_p = bank_dir / "texture" / "texture.artifact.json"
    eye_p = bank_dir / "eye" / "eye_assembly.artifact.json"
    mouth_p = bank_dir / "mouth" / "animation.artifact.json"
    skull_p = bank_dir / "skull" / "binding.artifact.json"
    tpl_p = bank_dir / "template" / "template.artifact.json"

    topo_id = ""
    if tpl_p.is_file():
        try:
            td = json.loads(tpl_p.read_text(encoding="utf-8"))
            topo_id = str(td.get("data", {}).get("topology_id", ""))
        except (OSError, ValueError):
            pass

    return HeadBankInfo(
        id="default_head" if is_default else bank_dir.name,
        name=str(proj.get("name") or bank_dir.name),
        bank_dir=bank_dir.resolve(),
        status=str(proj.get("status") or ""),
        is_default=is_default,
        has_texture=tex_p.is_file(),
        has_eye=eye_p.is_file(),
        has_mouth=mouth_p.is_file(),
        has_skull=skull_p.is_file(),
        topology_id=topo_id,
    )


def discover_head_banks(
    banks_root: pathlib.Path | str | None | object = _UNSET,
    *,
    repo_root: pathlib.Path | None = None,
    only_final: bool = True,
) -> list[HeadBankInfo]:
    """Najde výchozí hlavu v repu (`assets/default_head`) + všechny hotové hlavy v AvatarBanks."""
    if banks_root is _UNSET:
        banks_root = default_avatar_banks_root()
    found: list[HeadBankInfo] = []

    def_dir = default_head_bank_dir(repo_root)
    if def_dir.is_dir():
        info = inspect_head_bank(def_dir, is_default=True)
        if info is not None:
            found.append(info)

    if banks_root is not None and pathlib.Path(banks_root).is_dir():
        root_p = pathlib.Path(banks_root)
        pattern = "*/texture/texture.artifact.json" if only_final else "*/head_fit/head_shape.artifact.json"
        for art_p in sorted(root_p.glob(pattern)):
            bdir = art_p.parent.parent
            if bdir.name.startswith("_"):
                continue
            info = inspect_head_bank(bdir, is_default=False)
            if info is None:
                continue
            if only_final and info.status != "final":
                continue
            found.append(info)
    return found


def load_head_pack(bank_dir: pathlib.Path | str | None = None, *, repo_root: pathlib.Path | None = None) -> HeadPack:
    """Načte zapečenou hlavu (`HeadPack`) z `bank_dir` (výchozí: `assets/default_head/` v repu)."""
    bdir = pathlib.Path(bank_dir) if bank_dir is not None else default_head_bank_dir(repo_root)
    is_def = bdir.resolve() == default_head_bank_dir(repo_root).resolve()
    info = inspect_head_bank(bdir, is_default=is_def)
    if info is None:
        raise FileNotFoundError(f"Neplatná nebo neúplná banka hlavy (chybí project.json / head_shape.artifact.json): {bdir}")

    # 1) Finální 3D pozice a trojúhelníky z head_fit/head_shape.artifact.json
    _, head_files = _read_artifact_header(bdir / "head_fit" / "head_shape.artifact.json")
    if "mesh" not in head_files or not head_files["mesh"].is_file():
        raise FileNotFoundError(f"V head_shape.artifact.json chybí příloha 'mesh': {bdir}")
    head_mp = _unpack_msgpack(head_files["mesh"])
    positions = _unpack_typed_array(head_mp["positions"]).astype(np.float32)
    triangles = _unpack_typed_array(head_mp["triangles"]).astype(np.int32)

    # 2) Per-corner UV z uv_canvas/uv_layout.artifact.json
    uv_per_corner: np.ndarray | None = None
    uv_json = bdir / "uv_canvas" / "uv_layout.artifact.json"
    if uv_json.is_file():
        _, uv_files = _read_artifact_header(uv_json)
        if "uv" in uv_files and uv_files["uv"].is_file():
            uv_mp = _unpack_msgpack(uv_files["uv"])
            if "uv" in uv_mp:
                uv_per_corner = _unpack_typed_array(uv_mp["uv"]).astype(np.float32)

    # 3) Textury z texture/texture.artifact.json
    color_png: pathlib.Path | None = None
    bump_png: pathlib.Path | None = None
    bump_strength = 0.22
    tex_json = bdir / "texture" / "texture.artifact.json"
    if tex_json.is_file():
        tex_doc, tex_files = _read_artifact_header(tex_json)
        if "color" in tex_files and tex_files["color"].is_file():
            color_png = tex_files["color"]
        if "bump" in tex_files and tex_files["bump"].is_file():
            bump_png = tex_files["bump"]
        bs = tex_doc.get("data", {}).get("bump_strength")
        if bs is not None:
            bump_strength = float(bs)

    # 4) Landmarky z template/template.artifact.json
    landmarks: dict[str, int] = {}
    tpl_json = bdir / "template" / "template.artifact.json"
    if tpl_json.is_file():
        tpl_doc, _ = _read_artifact_header(tpl_json)
        raw_lm = tpl_doc.get("data", {}).get("landmarks", {})
        if isinstance(raw_lm, dict):
            for k, v in raw_lm.items():
                if isinstance(v, (int, np.integer)):
                    landmarks[str(k)] = int(v)

    neck_loop = _find_neck_boundary_loop(positions, triangles)

    return HeadPack(
        info=info,
        positions=positions,
        triangles=triangles,
        uv_per_corner=uv_per_corner,
        color_png=color_png,
        bump_png=bump_png,
        bump_strength=bump_strength,
        landmarks=landmarks,
        neck_boundary_indices=neck_loop,
        has_animation=(info.has_mouth or info.has_eye),
    )


__all__ = [
    "DEFAULT_AVATAR_BANKS_ROOT",
    "_UNSET",
    "_find_neck_boundary_loop",
    "_read_artifact_header",
    "_unpack_msgpack",
    "_unpack_typed_array",
    "default_avatar_banks_root",
    "default_head_bank_dir",
    "discover_head_banks",
    "inspect_head_bank",
    "load_head_pack",
]
