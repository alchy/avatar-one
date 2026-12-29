"""Dohledání tělových rigů, videí, tvaru těla, indexace klipů a `pipeline_hash`."""

from __future__ import annotations

import json
import os
import pathlib
import shutil

import numpy as np

from avatar_one.sdk.contracts import CLIPS_FORMAT as CLIP_INDEX_FORMAT
from avatar_one.sdk.core.body_assets import (
    find_base_rig,
    find_body_rig,
    resolve_pipeline_skeleton_and_rig,
)
from avatar_one.sdk.core.paths import REPO_ROOT, find_video_for_meta


def _find_video_for_meta(
    meta_dir: pathlib.Path,
    video_name: str,
    extra_root: pathlib.Path | None = None,
) -> str:
    """Najde odpovídající video (.mp4/.mov) pro dané `video_name` přes `avatar_one.sdk.core.paths`."""
    return find_video_for_meta(meta_dir, video_name, extra_root=extra_root)


def resolve_body_shape(
    base_dir: pathlib.Path | None = None,
    video_stem: str | None = None,
    explicit_path: pathlib.Path | str | None = None,
    extra_dirs: list[pathlib.Path] | None = None,
    strict_video: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, pathlib.Path | None]:
    """Jednotné dohledání `body_shape.json` napříč preview, export-glb, bake-body a infer-nn.

    Pořadí hledání:
      1. `explicit_path` (pokud je zadána a existuje; nepodléhá `strict_video`)
      2. Per-video tvar: `<dir>/body/shapes/<video_stem>.json`
      3. Kanonická cesta: `<dir>/body/body_shape.json`
      4. Záložní cesty: `<dir>/body_shape.json` a `<repo>/out/body_shape.json`
    """
    ed_default = REPO_ROOT / "data" / "derived" / "editor"

    def _try_load(
        p: pathlib.Path,
        check_video: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, pathlib.Path | None]:
        if not p.is_file():
            return None, None, None
        try:
            bs = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None, None, None
        if check_video and video_stem:
            is_per_video = p.parent.name == "shapes" and p.stem == video_stem
            if not is_per_video and bs.get("video") != video_stem:
                return None, None, None
        bv = bs.get("bone_vec")
        gv = bs.get("girth_vec")
        if bv is not None and gv is not None:
            return np.asarray(bv, dtype=np.float32), np.asarray(gv, dtype=np.float32), p
        return None, None, None

    if explicit_path:
        ep = pathlib.Path(explicit_path)
        if ep.is_file():
            b, g, p = _try_load(ep, check_video=False)
            if b is not None:
                return b, g, p

    roots: list[pathlib.Path] = []
    if base_dir is not None:
        roots.append(pathlib.Path(base_dir))
    if ed_default not in roots:
        roots.append(ed_default)
    for d in extra_dirs or []:
        dp = pathlib.Path(d)
        if dp not in roots:
            roots.append(dp)

    cands: list[pathlib.Path] = []
    if video_stem:
        for r in roots:
            cands.append(r / "body" / "shapes" / f"{video_stem}.json")
            cands.append(r / "shapes" / f"{video_stem}.json")
    for r in roots:
        cands.append(r / "body" / "body_shape.json")
    for r in roots:
        cands.append(r / "body_shape.json")
    cands.append(REPO_ROOT / "out" / "body_shape.json")

    seen: set[str] = set()
    for c in cands:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        b, g, p = _try_load(c, check_video=strict_video)
        if b is not None:
            return b, g, p
    return None, None, None


def _find_base_rig() -> pathlib.Path | None:
    """Původní quad DQS rig (`base_rig.npz`, per-corner UV) – pro texturovaný render, UV bake a export."""
    return find_base_rig()


def _find_body_rig() -> pathlib.Path | None:
    """Rig pro geometrii/pózu: finální anatomické tělo (`default_body_rig.npz`), jinak `base_rig.npz`."""
    return find_body_rig()


_PIPELINE_HASH_FILES: tuple[str, ...] = (
    "python/src/avatar_one/sdk/nn/infer.py",
    "python/src/avatar_one/sdk/nn/model.py",
    "python/src/avatar_one/sdk/nn/model_sttr.py",
    "python/src/avatar_one/sdk/nn/refine_stages/segment.py",
    "python/src/avatar_one/sdk/nn/refine_stages/silhouette.py",
    "python/src/avatar_one/sdk/nn/refine_stages/head_eye_seating.py",
    "python/src/avatar_one/sdk/perception/masks.py",
    "python/src/avatar_one/sdk/physics/contour_slices.py",
    "python/src/avatar_one/sdk/runtime/preview_stages/exporter.py",
    "python/src/avatar_one/sdk/runtime/preview_stages/render_2d3d.py",
)


def compute_pipeline_fingerprint(repo_root: str | os.PathLike | None = None) -> str:
    """Deterministický 64bit FNV-1a otisk klíčových souborů, kostry a rigu (1:1 s C++ `pipeline_hash.cpp`)."""
    root = pathlib.Path(repo_root) if repo_root else REPO_ROOT
    h, prime, mask64, chunk_sz = 14695981039346656037, 1099511628211, (1 << 64) - 1, 65536

    def _feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h = ((h ^ b) * prime) & mask64

    def _feed_chunked(fp: pathlib.Path, prefix: str = "") -> None:
        st_size = fp.stat().st_size
        _feed(f"{prefix}{st_size}".encode("utf-8"))
        with fp.open("rb") as f:
            _feed(f.read(chunk_sz))
            if st_size > chunk_sz:
                f.seek(st_size - chunk_sz)
                _feed(f.read(chunk_sz))

    skel_fp, rig_fp = resolve_pipeline_skeleton_and_rig(root)
    for fp in [*(root / rel for rel in _PIPELINE_HASH_FILES), skel_fp]:
        if fp.is_file():
            _feed(fp.read_bytes())
        _feed(b"\xff")
    if rig_fp is not None and rig_fp.is_file():
        _feed_chunked(rig_fp, prefix=f"{rig_fp.name}:")
    _feed(b"\xff")
    raw_ckpt = os.environ.get("AVATAR_ONE_FITNET_CKPT", "").strip()
    env_ckpt = pathlib.Path(raw_ckpt).expanduser() if raw_ckpt else None
    ckpt = env_ckpt if (env_ckpt is not None and env_ckpt.is_file()) else (root / "data/derived/editor/fitnet_teacher.pt")
    if ckpt.is_file():
        _feed_chunked(ckpt)
    _feed(b"\xff")
    if os.environ.get("AVATAR_ONE_NONUNIFORM_SHAPE", "").strip().lower() in ("1", "true", "yes", "on"):
        _feed(b"nonuniform=1")
    return f"{h:016x}"


def scan_available_clips(search_roots: list[pathlib.Path]) -> dict:
    """Najde dostupné reálné `.arrays.npz` klipy a odpovídající videa pro výběr v editoru."""
    seen: set[str] = set()
    clips: list[dict] = []

    for root in search_roots:
        if not root.exists():
            continue
        for npz_p in sorted(root.rglob("*.arrays.npz")):
            rp = str(npz_p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            seg_name = npz_p.name.replace(".arrays.npz", "")
            video_name = npz_p.parent.parent.name if npz_p.parent.name == "segments" else npz_p.parent.name
            meta_dir = npz_p.parent.parent if npz_p.parent.name == "segments" else npz_p.parent
            video_path = _find_video_for_meta(meta_dir, video_name, extra_root=root)

            n_frames = 0
            has_head = False
            locomotion_m = 0.0
            head_yaw_span_deg = 0.0
            has_q_fit = False
            try:
                with np.load(npz_p, allow_pickle=False) as d:
                    files = set(d.files)
                    has_q_fit = "q_fit" in files
                    key = next((k for k in ("q_fit", "q_track", "q", "frame", "frames") if k in files), None)
                    if key:
                        n_frames = int(d[key].shape[0])
                    has_head = "head_pos_cam" in files
                    rp_k = "root_pos_fit" if "root_pos_fit" in files else ("root_pos" if "root_pos" in files else None)
                    if rp_k and len(d[rp_k]) > 1:
                        rp_arr = np.asarray(d[rp_k], float)
                        locomotion_m = float(np.linalg.norm(rp_arr[-1, [0, 2]] - rp_arr[0, [0, 2]]))
                    if "head_rot_cam" in files and len(d["head_rot_cam"]) > 1:
                        hrc = np.asarray(d["head_rot_cam"], float)
                        head_yaw_span_deg = float(np.degrees(np.ptp(hrc[:, 1])))
            except Exception:
                continue

            if has_head and head_yaw_span_deg >= 35.0 and locomotion_m < 0.75:
                category = "face_head"
                rec = ["fit-head", "face-mimic"]
            elif locomotion_m >= 0.35 or n_frames >= 70:
                category = "body_motion"
                rec = ["fit-motion", "train-nn", "treadmill"]
            else:
                category = "gesture"
                rec = ["fit-body", "gestures"]

            score = 35
            if n_frames >= 30:
                score += 20
            if has_q_fit:
                score += 20
            if has_head:
                score += 15
            if video_path:
                score += 10

            clips.append({
                "id": f"{video_name}/{seg_name}",
                "video": video_name,
                "segment": seg_name,
                "frames": n_frames,
                "category": category,
                "quality_score": min(100, score),
                "locomotion_m": round(locomotion_m, 3),
                "head_yaw_span_deg": round(head_yaw_span_deg, 1),
                "recommended_for": rec,
                "has_head_pose": has_head,
                "arrays_path": rp,
                "meta_dir": str(meta_dir.resolve()),
                "video_path": video_path,
            })

    return {
        "format": CLIP_INDEX_FORMAT,
        "count": len(clips),
        "clips": clips,
    }


DEFAULT_PREVIEW_CACHE_MAX_MB = 1024


def prune_preview_cache(
    cache_root: pathlib.Path,
    max_mb: float | None = None,
    keep_dir: pathlib.Path | None = None,
) -> int:
    """Udrží adresář `editor/cache/` pod limitem `max_mb` (výchozí `AVATAR_ONE_CACHE_MAX_MB` = 1024 MB).

    Maže nejstarší podadresáře klipů podle mtime `preview.json` (resp. adresáře), nikdy nemaže `keep_dir`.
    Vrací počet smazaných podadresářů. `max_mb <= 0` vypne limit.
    """
    if not cache_root.is_dir():
        return 0
    if max_mb is None:
        raw = os.environ.get("AVATAR_ONE_CACHE_MAX_MB", "").strip()
        try:
            budget_mb = float(raw) if raw else float(DEFAULT_PREVIEW_CACHE_MAX_MB)
        except ValueError:
            budget_mb = float(DEFAULT_PREVIEW_CACHE_MAX_MB)
    else:
        budget_mb = float(max_mb)
    if budget_mb <= 0.0:
        return 0
    budget_bytes = int(budget_mb * 1024 * 1024)
    keep_resolved = keep_dir.resolve() if keep_dir is not None else None

    entries: list[tuple[float, int, pathlib.Path]] = []
    total_bytes = 0
    for child in cache_root.iterdir():
        if not child.is_dir():
            continue
        size_b = 0
        for fp in child.rglob("*"):
            if fp.is_file():
                try:
                    size_b += fp.stat().st_size
                except OSError:
                    pass
        total_bytes += size_b
        pj = child / "preview.json"
        try:
            mtime = pj.stat().st_mtime if pj.is_file() else child.stat().st_mtime
        except OSError:
            mtime = 0.0
        entries.append((mtime, size_b, child))

    if total_bytes <= budget_bytes:
        return 0

    removed = 0
    for _mtime, size_b, child in sorted(entries, key=lambda x: x[0]):
        if total_bytes <= budget_bytes:
            break
        if keep_resolved is not None and child.resolve() == keep_resolved:
            continue
        shutil.rmtree(child, ignore_errors=True)
        total_bytes -= size_b
        removed += 1
    return removed
