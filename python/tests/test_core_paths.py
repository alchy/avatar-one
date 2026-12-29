"""Unit testy pro jednotný resolver cest `avatar_one.sdk.core.paths` a lokální `body_assets`."""

from __future__ import annotations

import os
import pathlib

import pytest

from avatar_one.sdk.core import body_assets, paths


def test_canonical_repo_constants() -> None:
    assert paths.REPO_ROOT.is_dir()
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()
    assert paths.DATA_DIR == paths.REPO_ROOT / "data"
    assert paths.DERIVED_DIR == paths.DATA_DIR / "derived"
    assert paths.MODELS_DIR == paths.DATA_DIR / "models"
    assert paths.TEMPLATES_DIR == paths.REPO_ROOT / "templates"
    assert paths.ASSETS_DIR == paths.REPO_ROOT / "assets"
    assert paths.BASE_DIR == paths.DERIVED_DIR / "avatar" / "_base"
    assert paths.DEFAULT_SPECIES_TEMPLATE.is_file()


def test_data_dir_env_override_and_custom_repo_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_data = tmp_path / "custom_data"
    monkeypatch.setenv("AVATAR_ONE_DATA_DIR", str(custom_data))

    assert paths.data_dir() == custom_data
    assert paths.derived_dir() == custom_data / "derived"
    assert paths.models_dir() == custom_data / "models"

    # Explicit non-default repo_root takes precedence over AVATAR_ONE_DATA_DIR
    other_repo = tmp_path / "other_repo"
    assert paths.data_dir(other_repo) == other_repo / "data"
    assert paths.derived_dir(other_repo) == other_repo / "data" / "derived"


def test_find_fitnet_and_motion_gen_and_onnx_env_overrides(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVATAR_ONE_DISABLE_SIBLING_FALLBACK", "1")
    fake_repo = tmp_path / "repo"
    (fake_repo / "data" / "models").mkdir(parents=True)

    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) is None
    assert paths.find_motion_gen_checkpoint(repo_root=fake_repo) is None
    assert paths.find_u2net_onnx_model(repo_root=fake_repo) is None

    local_m2s = fake_repo / "data" / "models" / "m2s.pt"
    local_m2s.write_bytes(b"local")
    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) == local_m2s

    env_ckpt = tmp_path / "override_fitnet.pt"
    env_ckpt.write_bytes(b"env")
    monkeypatch.setenv("AVATAR_ONE_FITNET_CKPT", str(env_ckpt))
    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) == env_ckpt

    explicit_ckpt = tmp_path / "explicit_fitnet.pt"
    explicit_ckpt.write_bytes(b"explicit")
    assert paths.find_fitnet_checkpoint(explicit_ckpt, repo_root=fake_repo) == explicit_ckpt

    mg_ckpt = tmp_path / "mg.pt"
    mg_ckpt.write_bytes(b"mg")
    monkeypatch.setenv("AVATAR_ONE_MOTION_GEN_CKPT", str(mg_ckpt))
    assert paths.find_motion_gen_checkpoint(repo_root=fake_repo) == mg_ckpt

    onnx_p = tmp_path / "u2net.onnx"
    onnx_p.write_bytes(b"onnx")
    monkeypatch.setenv("AVATAR_ONE_U2NET_ONNX", str(onnx_p))
    assert paths.find_u2net_onnx_model(repo_root=fake_repo) == onnx_p


def test_external_meta_mask_video_and_warm_start_overrides(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVATAR_ONE_DISABLE_SIBLING_FALLBACK", "1")
    fake_repo = tmp_path / "repo"

    ext_meta_1 = tmp_path / "meta1"
    ext_meta_2 = tmp_path / "meta2"
    seg_rel = pathlib.Path("001-walk/segments/0-60.arrays.npz")
    target_arrays = ext_meta_2 / seg_rel
    target_arrays.parent.mkdir(parents=True)
    target_arrays.write_bytes(b"npz")

    monkeypatch.setenv(
        "AVATAR_ONE_EXTERNAL_META_DIRS",
        f"{ext_meta_1}{os.pathsep}{ext_meta_2}",
    )
    roots = paths.clip_meta_search_roots(fake_repo)
    assert roots == [fake_repo / "data" / "derived", ext_meta_1, ext_meta_2]
    assert paths.find_clip_arrays(seg_rel, repo_root=fake_repo) == target_arrays

    # Missing clip falls back to canonical local path under derived/meta
    missing_rel = pathlib.Path("999-none/segments/0-10.arrays.npz")
    assert paths.find_clip_arrays(missing_rel, repo_root=fake_repo) == (
        fake_repo / "data" / "derived" / "meta" / missing_rel
    )

    # Mask cache candidates
    ext_masks = tmp_path / "ext_masks"
    (ext_masks / "001-walk").mkdir(parents=True)
    mask_file = ext_masks / "001-walk" / "masks.npz"
    mask_file.write_bytes(b"mask")
    monkeypatch.setenv("AVATAR_ONE_EXTERNAL_MASK_DIRS", str(ext_masks))
    mc = paths.mask_cache_candidates("001-walk", repo_root=fake_repo)
    assert mask_file in mc
    assert not any("ithaca-avatar4" in str(p) for p in mc)

    # Warm-start lookup
    ext_ws = tmp_path / "warm_starts"
    (ext_ws / "001-walk").mkdir(parents=True)
    ws_file = ext_ws / "001-walk" / "0-60.nn.npz"
    ws_file.write_bytes(b"ws")
    monkeypatch.setenv("AVATAR_ONE_WARM_START_DIRS", str(ext_ws))
    assert paths.find_warm_start_npz("001-walk", "0-60", repo_root=fake_repo) == ws_file

    # Video lookup via AVATAR_ONE_EXTERNAL_VIDEO_DIRS
    ext_vid_dir = tmp_path / "videos"
    ext_vid_dir.mkdir()
    vid_file = ext_vid_dir / "001-walk.mp4"
    vid_file.write_bytes(b"mp4")
    monkeypatch.setenv("AVATAR_ONE_EXTERNAL_VIDEO_DIRS", str(ext_vid_dir))
    found_vid = paths.find_video_for_meta(ext_meta_2 / "001-walk", "001-walk", repo_root=fake_repo)
    assert found_vid == str(vid_file.resolve())


def test_avatar_banks_and_head_template_candidates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    banks_dir = tmp_path / "banks"
    (banks_dir / "custom_avatar").mkdir(parents=True)
    head_obj = banks_dir / "custom_avatar" / "head.obj"
    head_obj.write_text("v 0 0 0\n", encoding="utf-8")

    monkeypatch.setenv("AVATAR_BANKS_DIR", str(banks_dir))
    assert paths.avatar_banks_root() == banks_dir

    override_banks = tmp_path / "override_banks"
    monkeypatch.setenv("AVATAR_ONE_HEAD_BANKS_DIR", str(override_banks))
    assert paths.avatar_banks_root() == override_banks

    monkeypatch.delenv("AVATAR_ONE_HEAD_BANKS_DIR")
    fake_repo = tmp_path / "repo"
    cands = paths.head_template_obj_candidates(fake_repo)
    assert head_obj in cands


def test_body_assets_remains_strictly_local_only(tmp_path: pathlib.Path) -> None:
    assert body_assets._base_dir() == paths.BASE_DIR
    for cand in body_assets.base_rig_candidates() + body_assets.body_rig_candidates():
        assert cand.is_relative_to(paths.REPO_ROOT)
    fake_repo = tmp_path / "isolated_repo"
    for cand in body_assets.base_rig_candidates(fake_repo) + body_assets.body_rig_candidates(fake_repo):
        assert cand.is_relative_to(fake_repo)
