"""Unit testy rozdělení `sdk/runtime/preview.py` do `sdk/runtime/preview_stages/`."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

import avatar_one.sdk.runtime.preview as preview
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE, REPO_ROOT
from avatar_one.sdk.core.species import load_template
from avatar_one.sdk.runtime.preview_stages import (
    assets_hash,
    diagnostics,
    exporter,
    render_2d3d,
)

PREVIEW_DIR = REPO_ROOT / "python" / "src" / "avatar_one" / "sdk" / "runtime"


def test_preview_facade_and_stage_line_limits() -> None:
    """Fasáda `preview.py` má <= 80 řádků a každý modul v `preview_stages/` má <= 480 řádků."""
    facade_p = PREVIEW_DIR / "preview.py"
    facade_lines = len(facade_p.read_text(encoding="utf-8").splitlines())
    assert facade_lines <= 80, f"preview.py má {facade_lines} řádků (limit 80)"

    stages_dir = PREVIEW_DIR / "preview_stages"
    stage_files = sorted(stages_dir.glob("*.py"))
    assert len(stage_files) >= 4
    for fp in stage_files:
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 480, f"{fp.name} má {n_lines} řádků (limit 480)"


def test_preview_reexports_all_public_and_private_symbols() -> None:
    """Ověří přítomnost a identitu všech veřejných i `_`-prefixovaných symbolů na fasádě `preview`."""
    expected_symbols = (
        "CLIP_INDEX_FORMAT",
        "PREVIEW_FORMAT",
        "SKELETON_EDGE_NAMES",
        "Camera",
        "Pose",
        "keypoint_positions",
        "MotionClip",
        "REPO_ROOT",
        "find_video_for_meta",
        "Template",
        "KinematicModel",
        "skeleton_edges",
        "_find_video_for_meta",
        "_yaw_only_view_matrix",
        "resolve_body_shape",
        "_find_base_rig",
        "_find_body_rig",
        "_compute_dqs_mesh",
        "_PIPELINE_HASH_FILES",
        "compute_pipeline_fingerprint",
        "_render_video_overlays",
        "_clip_poly_to_viewport",
        "_rasterize_dqs_mesh",
        "export_clip_preview",
        "scan_available_clips",
    )
    for sym in expected_symbols:
        assert hasattr(preview, sym), f"Chybí symbol preview.{sym}"

    assert preview._find_base_rig is assets_hash._find_base_rig
    assert preview._find_body_rig is assets_hash._find_body_rig
    assert preview._find_video_for_meta is assets_hash._find_video_for_meta
    assert preview.resolve_body_shape is assets_hash.resolve_body_shape
    assert preview.compute_pipeline_fingerprint is assets_hash.compute_pipeline_fingerprint
    assert preview.scan_available_clips is assets_hash.scan_available_clips
    assert preview._yaw_only_view_matrix is render_2d3d._yaw_only_view_matrix
    assert preview._compute_dqs_mesh is render_2d3d._compute_dqs_mesh
    assert preview._render_video_overlays is render_2d3d._render_video_overlays
    assert preview.skeleton_edges is render_2d3d.skeleton_edges
    assert preview.export_clip_preview is exporter.export_clip_preview
    assert callable(diagnostics._compute_adaptive_joint_splines)


def test_preview_setattr_forwards_monkeypatch_to_stages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """`monkeypatch.setattr(preview, ...)` se automaticky propíše do podřízených fázových modulů i zpět."""
    orig_base = preview._find_base_rig
    orig_body = preview._find_body_rig
    orig_hash = preview.compute_pipeline_fingerprint

    calls: list[str] = []

    def _fake_base_rig() -> None:
        calls.append("base_rig")
        return None

    def _fake_body_rig() -> None:
        calls.append("body_rig")
        return None

    def _fake_fingerprint(repo_root=None) -> str:
        calls.append("fingerprint")
        return "deadbeefcafebabe"

    with monkeypatch.context() as mp:
        mp.setattr("avatar_one.sdk.runtime.preview._find_base_rig", _fake_base_rig)
        mp.setattr(preview, "_find_body_rig", _fake_body_rig)
        mp.setattr(preview, "compute_pipeline_fingerprint", _fake_fingerprint)

        assert assets_hash._find_base_rig is _fake_base_rig
        assert assets_hash._find_body_rig is _fake_body_rig
        assert exporter._find_body_rig is _fake_body_rig
        assert render_2d3d._find_body_rig is _fake_body_rig
        assert exporter.compute_pipeline_fingerprint is _fake_fingerprint

        assert preview._find_base_rig() is None

        tpl = load_template(DEFAULT_SPECIES_TEMPLATE)
        clip = MotionClip(
            frames=np.arange(6, dtype=int),
            fps=30.0,
            q=np.zeros((6, len(tpl.dofs)), dtype=float),
            root_pos=np.zeros((6, 3), dtype=float),
            root_rot=np.zeros((6, 3), dtype=float),
        )
        assert preview._compute_dqs_mesh(clip) == (None, None)
        out_p = tmp_path / "preview.json"
        payload = preview.export_clip_preview(tpl, clip, out_p, label="split-test")

        assert "body_rig" in calls
        assert "base_rig" in calls
        assert "fingerprint" in calls
        assert payload["pipeline_hash"] == "deadbeefcafebabe"
        assert out_p.is_file()
        saved = json.loads(out_p.read_text(encoding="utf-8"))
        assert saved["format"] == "ithaca-preview/1"
        assert saved["n_frames"] == 6
        assert len(saved["joint_splines"]) > 0
        assert (tmp_path / "fits_index.json").is_file()

    # Po skončení monkeypatch kontextu musí být původní reference obnoveny ve všech modulech
    assert preview._find_base_rig is orig_base
    assert assets_hash._find_base_rig is orig_base
    assert preview._find_body_rig is orig_body
    assert exporter._find_body_rig is orig_body
    assert render_2d3d._find_body_rig is orig_body
    assert exporter.compute_pipeline_fingerprint is orig_hash


def test_prune_preview_cache_enforces_lru_budget(tmp_path: pathlib.Path) -> None:
    """Ověří LRU limit velikosti adresáře editor/cache/ a ochranu aktivního klipu."""
    import os
    from avatar_one.sdk.runtime.preview_stages.assets_hash import prune_preview_cache

    cache = tmp_path / "cache"
    cache.mkdir()
    dirs = []
    for i in range(4):
        d = cache / f"clip_{i}"
        d.mkdir()
        (d / "preview_mesh.bin").write_bytes(b"\x00" * (600 * 1024))  # 0.6 MB
        pj = d / "preview.json"
        pj.write_text("{}", encoding="utf-8")
        ts = 1_700_000_000.0 + i * 60.0
        os.utime(pj, (ts, ts))
        dirs.append(d)

    # Celkem ~2.4 MB; rozpočet 1.25 MB nechá nejvýše 2 adresáře (nejnovější clip_3 + keep_dir clip_0)
    removed = prune_preview_cache(cache, max_mb=1.25, keep_dir=dirs[0])
    assert removed == 2
    assert dirs[0].is_dir()
    assert dirs[3].is_dir()
    assert not dirs[1].exists()
    assert not dirs[2].exists()
