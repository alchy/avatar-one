"""Jednotný zdroj pravdy pro cesty repozitáře, lokálních dat a čtecích fallbacků (`avatar_one.sdk.core.paths`).

Kanonické konstanty: `REPO_ROOT`, `DATA_DIR`, `DERIVED_DIR`, `MODELS_DIR`, `TEMPLATES_DIR`, `ASSETS_DIR`, `BASE_DIR`.
Proměnné prostředí: `AVATAR_ONE_SKELETON`, `AVATAR_ONE_DATA_DIR`, `AVATAR_ONE_FITNET_CKPT`, `AVATAR_ONE_MOTION_GEN_CKPT`,
`AVATAR_ONE_U2NET_ONNX`, `AVATAR_ONE_HEAD_TEMPLATE`, `AVATAR_ONE_HEAD_BANKS_DIR` / `AVATAR_BANKS_DIR`,
`AVATAR_ONE_EXTERNAL_META_DIRS`, `AVATAR_ONE_EXTERNAL_MASK_DIRS`, `AVATAR_ONE_EXTERNAL_VIDEO_DIRS`,
`AVATAR_ONE_WARM_START_DIRS`, `AVATAR_ONE_DISABLE_SIBLING_FALLBACK=1`.
"""

from __future__ import annotations

import os
import pathlib

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[5]
DATA_DIR: pathlib.Path = REPO_ROOT / "data"
DERIVED_DIR: pathlib.Path = DATA_DIR / "derived"
MODELS_DIR: pathlib.Path = DATA_DIR / "models"
TEMPLATES_DIR: pathlib.Path = REPO_ROOT / "templates"
ASSETS_DIR: pathlib.Path = REPO_ROOT / "assets"
BASE_DIR: pathlib.Path = DERIVED_DIR / "avatar" / "_base"
RIG_SPECIES_TEMPLATE: pathlib.Path = TEMPLATES_DIR / "species" / "human-rig.json"
RAGDOLL_SPECIES_TEMPLATE: pathlib.Path = TEMPLATES_DIR / "species" / "human-ragdoll.json"
DEFAULT_SPECIES_TEMPLATE: pathlib.Path = RIG_SPECIES_TEMPLATE


def default_species_template(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Vrátí aktivní výchozí šablonu kostry (`AVATAR_ONE_SKELETON=rig|ragdoll`, výchozí `rig` -> `human-rig.json`)."""
    base = (
        (pathlib.Path(repo_root) / "templates" / "species")
        if (repo_root is not None and pathlib.Path(repo_root) != REPO_ROOT)
        else (TEMPLATES_DIR / "species")
    )
    raw = os.environ.get("AVATAR_ONE_SKELETON", "").strip()
    mode = raw.lower()
    if mode in ("", "rig", "human-rig", "human-ragdoll-avatar"):
        return base / "human-rig.json"
    if mode in ("ragdoll", "human-ragdoll"):
        return base / "human-ragdoll.json"
    cand = pathlib.Path(raw).expanduser()
    if cand.is_file():
        return cand
    raise ValueError(f"Neznámá hodnota AVATAR_ONE_SKELETON={raw!r}; očekáváno 'rig' nebo 'ragdoll'.")

_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".MP4", ".MOV", ".mkv")
_PREFERRED_HEAD_BANKS: tuple[str, ...] = ("011-model-intro_hlava", "112-video-test_hlava", "199-china")


def env_path(name: str) -> pathlib.Path | None:
    """Vrátí `Path` z proměnné prostředí `name` (s `~` expanzí), nebo `None` pokud je prázdná."""
    val = os.environ.get(name, "").strip()
    return pathlib.Path(val).expanduser() if val else None


def env_file(name: str) -> pathlib.Path | None:
    """Vrátí existující soubor z proměnné prostředí `name`, nebo `None`."""
    p = env_path(name)
    return p if (p is not None and p.is_file()) else None


def env_path_list(name: str) -> list[pathlib.Path]:
    """Vrátí seznam cest z `os.pathsep`-oddělené proměnné prostředí `name`."""
    raw = os.environ.get(name, "").strip()
    return [pathlib.Path(s.strip()).expanduser() for s in raw.split(os.pathsep) if s.strip()] if raw else []


def _dedup_paths(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    seen: set[str] = set()
    out: list[pathlib.Path] = []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def data_dir(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Aktivní složka `data/` (respektuje `AVATAR_ONE_DATA_DIR`, pokud není zadán vlastní `repo_root`)."""
    if repo_root is not None and pathlib.Path(repo_root) != REPO_ROOT:
        return pathlib.Path(repo_root) / "data"
    return env_path("AVATAR_ONE_DATA_DIR") or DATA_DIR


def derived_dir(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Aktivní složka `data/derived/`."""
    return data_dir(repo_root) / "derived"


def models_dir(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Aktivní složka `data/models/`."""
    return data_dir(repo_root) / "models"


def sibling_fallback_enabled() -> bool:
    """Zda je povoleno read-only dohledávání legacy dat v sesterských pracovních složkách."""
    return os.environ.get("AVATAR_ONE_DISABLE_SIBLING_FALLBACK", "").strip().lower() not in ("1", "true", "yes", "on")


def _sibling_workspace_dirs(workspace_name: str, repo_root: str | os.PathLike | None = None) -> list[pathlib.Path]:
    if not sibling_fallback_enabled():
        return []
    root = pathlib.Path(repo_root) if repo_root is not None else REPO_ROOT
    cands = [root.parent / workspace_name, root.parent.parent / workspace_name]
    if root == REPO_ROOT:
        cands.append(pathlib.Path.home() / "Projects" / workspace_name)
    return [p for p in _dedup_paths(cands) if p.is_dir()]


def avatar_banks_root() -> pathlib.Path:
    """Kořenová složka externích bank hlav (`AVATAR_ONE_HEAD_BANKS_DIR` -> `AVATAR_BANKS_DIR` -> `~/AvatarBanks`)."""
    return env_path("AVATAR_ONE_HEAD_BANKS_DIR") or env_path("AVATAR_BANKS_DIR") or (pathlib.Path.home() / "AvatarBanks")


def default_head_bank_dir(repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Výchozí banka hlavy přímo v repozitáři (`assets/default_head/`)."""
    return (pathlib.Path(repo_root) if repo_root is not None else REPO_ROOT) / "assets" / "default_head"


def head_template_obj_candidates(repo_root: str | os.PathLike | None = None) -> list[pathlib.Path]:
    """Kandidátní `.obj` meshe hlavy pro sestavení `head_template.npz` (lokální assety -> AvatarBanks)."""
    root = pathlib.Path(repo_root) if repo_root is not None else REPO_ROOT
    ep = env_file("AVATAR_ONE_HEAD_TEMPLATE")
    cands: list[pathlib.Path] = [ep] if (ep is not None and ep.suffix.lower() == ".obj") else []
    cands.extend([root / "assets" / "default_head" / "head.obj", models_dir(root) / "head.obj"])
    explicit_banks = env_path("AVATAR_ONE_HEAD_BANKS_DIR") or env_path("AVATAR_BANKS_DIR")
    if explicit_banks is not None or (sibling_fallback_enabled() and root == REPO_ROOT):
        banks = explicit_banks if explicit_banks is not None else avatar_banks_root()
        if banks.is_dir():
            cands.extend(banks / name / "head.obj" for name in _PREFERRED_HEAD_BANKS)
            cands.extend(sorted(banks.glob("*/head.obj")))
    return _dedup_paths(cands)


def _explicit_or_env_file(explicit: str | os.PathLike | None, env_var: str) -> pathlib.Path | None:
    if explicit is not None and str(explicit).strip():
        p = pathlib.Path(explicit).expanduser()
        if p.is_file():
            return p
    return env_file(env_var)


_FITNET_CKPT_ALIASES: dict[str, str] = {
    "gen3": "m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt",
    "gen3_m1": "m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt",
    "gen3_m2": "m9_gen3_m2_core_anat.pt",
    "teacher": "fitnet_teacher.pt",
}


def find_fitnet_checkpoint(
    ckpt_path: str | os.PathLike | None = None, *, repo_root: str | os.PathLike | None = None
) -> pathlib.Path | None:
    """Dohledá FitNet checkpoint: explicitní cesta/alias -> `AVATAR_ONE_FITNET_CKPT` -> Gen 3 / lokální modely."""
    d_dir, m_dir = derived_dir(repo_root), models_dir(repo_root)
    a4_dirs = _sibling_workspace_dirs("ithaca-avatar4", repo_root)
    req_list = [
        str(ckpt_path).strip() if ckpt_path is not None else "",
        os.environ.get("AVATAR_ONE_FITNET_CKPT", "").strip(),
    ]
    for raw_req in req_list:
        if not raw_req:
            continue
        p_direct = pathlib.Path(raw_req).expanduser()
        if p_direct.is_file():
            return p_direct
        stem_name = _FITNET_CKPT_ALIASES.get(raw_req.lower()) or (raw_req if raw_req.endswith(".pt") else f"{raw_req}.pt")
        named_cands = [d_dir / "editor" / stem_name, m_dir / stem_name, *(ws / "data" / "nn" / "ckpt" / stem_name for ws in a4_dirs)]
        hit = next((c for c in _dedup_paths(named_cands) if c.is_file()), None)
        if hit is not None:
            return hit
    pref = os.environ.get("AVATAR_ONE_PREFER_GEN3", "").strip().lower()
    gen3_first = (repo_root is None and pref not in ("0", "false", "no", "off")) or pref in ("1", "true", "yes", "on")
    teacher_cands = [d_dir / "editor" / "fitnet_teacher.pt", m_dir / "fitnet_teacher.pt"]
    gen3_cands = [
        c for name in ("m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt", "m9_gen3_m2_core_anat.pt")
        for c in (d_dir / "editor" / name, m_dir / name, *(ws / "data" / "nn" / "ckpt" / name for ws in a4_dirs))
    ]
    legacy_cands = [
        c for name in ("m2s.pt", "m2r.pt")
        for c in (m_dir / name, *(ws / "data" / "nn" / "ckpt" / name for ws in a4_dirs))
    ]
    cands = (gen3_cands + teacher_cands if gen3_first else teacher_cands + gen3_cands) + legacy_cands
    return next((c for c in _dedup_paths(cands) if c.is_file()), None)


def find_motion_gen_checkpoint(
    ckpt_path: str | os.PathLike | None = None, *, repo_root: str | os.PathLike | None = None
) -> pathlib.Path | None:
    """Dohledá MotionControlNet checkpoint (`motion_gen.pt`)."""
    direct = _explicit_or_env_file(ckpt_path, "AVATAR_ONE_MOTION_GEN_CKPT")
    if direct is not None:
        return direct
    cands = [models_dir(repo_root) / "motion_gen.pt", derived_dir(repo_root) / "editor" / "motion_gen.pt"]
    return next((c for c in cands if c.is_file()), None)


def find_u2net_onnx_model(
    onnx_path: str | os.PathLike | None = None, *, repo_root: str | os.PathLike | None = None
) -> pathlib.Path | None:
    """Dohledá ONNX model `u2net_human_seg.onnx`."""
    direct = _explicit_or_env_file(onnx_path, "AVATAR_ONE_U2NET_ONNX")
    if direct is not None:
        return direct
    rel_onnx = pathlib.Path("ext/rembg/models/u2net_human_seg/u2net_human_seg.onnx")
    cands: list[pathlib.Path] = [models_dir(repo_root) / "u2net_human_seg.onnx", data_dir(repo_root) / rel_onnx]
    cands.extend(ws / "data" / rel_onnx for ws in _sibling_workspace_dirs("ithaca-avatar4", repo_root))
    if sibling_fallback_enabled():
        home = pathlib.Path.home()
        cands.extend([home / ".rembg/models/u2net_human_seg/u2net_human_seg.onnx", home / ".u2net/u2net_human_seg.onnx"])
    return next((c for c in _dedup_paths(cands) if c.is_file()), None)


def mask_cache_candidates(
    video_stem: str, cache_dir: str | os.PathLike | None = None, *, repo_root: str | os.PathLike | None = None
) -> list[pathlib.Path]:
    """Vrátí seřazené kandidátní cesty `masks.npz` pro `video_stem`."""
    cands: list[pathlib.Path] = []
    if cache_dir:
        cd = pathlib.Path(cache_dir)
        cands.extend([cd / "masks.npz", cd / video_stem / "masks.npz"])
    d_data, d_derived = data_dir(repo_root), derived_dir(repo_root)
    cands.extend([
        d_data / "masks" / video_stem / "masks.npz",
        d_derived / "masks" / video_stem / "masks.npz",
        d_data / "nn" / "real" / video_stem / "masks.npz",
    ])
    for ext_dir in env_path_list("AVATAR_ONE_EXTERNAL_MASK_DIRS"):
        cands.extend([ext_dir / video_stem / "masks.npz", ext_dir / "masks.npz"])
    cands.extend(ws / "data/nn/real" / video_stem / "masks.npz" for ws in _sibling_workspace_dirs("ithaca-avatar4", repo_root))
    return _dedup_paths(cands)


def clip_meta_search_roots(repo_root: str | os.PathLike | None = None) -> list[pathlib.Path]:
    """Kořenové složky pro vyhledávání `.arrays.npz` klipů (lokální `derived/` + env + sibling fallback)."""
    roots: list[pathlib.Path] = [derived_dir(repo_root), *env_path_list("AVATAR_ONE_EXTERNAL_META_DIRS")]
    roots.extend(ws / "data/derived/avatar/meta" for ws in _sibling_workspace_dirs("ithaca-avatar3", repo_root))
    roots.extend(ws / "data/ext/avatar/meta" for ws in _sibling_workspace_dirs("ithaca-avatar4", repo_root))
    return _dedup_paths(roots)


def find_clip_arrays(clip_rel: str | os.PathLike, *, repo_root: str | os.PathLike | None = None) -> pathlib.Path:
    """Dohledá relativní cestu klipu (např. `<video>/segments/<seg>.arrays.npz`); neexistuje-li, vrátí lokální cestu."""
    rel, d_derived = pathlib.Path(clip_rel), derived_dir(repo_root)
    cands: list[pathlib.Path] = [d_derived / "meta" / rel, d_derived / "avatar" / "meta" / rel]
    for ext_dir in env_path_list("AVATAR_ONE_EXTERNAL_META_DIRS"):
        cands.extend([ext_dir / rel, ext_dir / "meta" / rel, ext_dir / "avatar" / "meta" / rel])
    cands.extend(ws / "data/derived/avatar/meta" / rel for ws in _sibling_workspace_dirs("ithaca-avatar3", repo_root))
    cands.extend(ws / "data/ext/avatar/meta" / rel for ws in _sibling_workspace_dirs("ithaca-avatar4", repo_root))
    return next((c for c in _dedup_paths(cands) if c.is_file()), cands[0])


def find_warm_start_npz(
    video_stem: str, seg_id: str, *, repo_root: str | os.PathLike | None = None
) -> pathlib.Path | None:
    """Dohledá předpočítaný `.nn.npz` warm-start pro dané video a segment."""
    fname = f"{seg_id}.nn.npz"
    cands: list[pathlib.Path] = [
        derived_dir(repo_root) / "nn" / video_stem / fname,
        data_dir(repo_root) / "export/a3/nn" / video_stem / fname,
    ]
    for ext_dir in env_path_list("AVATAR_ONE_WARM_START_DIRS"):
        cands.extend([ext_dir / video_stem / fname, ext_dir / fname])
    cands.extend(ws / "data/export/a3/nn" / video_stem / fname for ws in _sibling_workspace_dirs("ithaca-avatar4", repo_root))
    return next((c for c in _dedup_paths(cands) if c.is_file()), None)


def find_video_for_meta(
    meta_dir: str | os.PathLike,
    video_name: str,
    extra_root: str | os.PathLike | None = None,
    *,
    repo_root: str | os.PathLike | None = None,
) -> str:
    """Dohledá zdrojové video (`.mp4`/`.mov`/`.mkv`) pro `video_name` v okolních a nakonfigurovaných složkách."""
    cands: list[pathlib.Path] = []
    for p in list(pathlib.Path(meta_dir).parents)[:5]:
        cands.extend([p / "raw", p / "raw/video", p / "input"])
    if extra_root is not None:
        er = pathlib.Path(extra_root)
        cands.extend([er / "raw", er / "raw/video", er / "input"])
    cands.extend(env_path_list("AVATAR_ONE_EXTERNAL_VIDEO_DIRS"))
    d_data = data_dir(repo_root)
    cands.extend([d_data / "raw", d_data / "raw/video", d_data / "input"])
    for ws_name in ("ithaca-avatar3", "ithaca-avatar4"):
        for ws in _sibling_workspace_dirs(ws_name, repo_root):
            cands.extend([ws / "data/raw", ws / "data/raw/video", ws / "data/input"])
    for cand_dir in _dedup_paths(cands):
        if cand_dir.is_dir():
            for ext in _VIDEO_EXTENSIONS:
                vp = cand_dir / f"{video_name}{ext}"
                if vp.is_file():
                    return str(vp.resolve())
    return ""
