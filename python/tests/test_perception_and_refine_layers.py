"""Testy L2 vrstvy `sdk/perception` a modulární dekompozice `sdk/nn/refine` -> `sdk/nn/refine_stages`."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

import avatar_one.sdk.extract as extract_pkg
import avatar_one.sdk.extract.video as extract_video
import avatar_one.sdk.nn.masks as nn_masks
import avatar_one.sdk.nn.refine as nn_refine
import avatar_one.sdk.nn.refine_stages as refine_stages
import avatar_one.sdk.nn.refine_stages.detections as rs_detections
import avatar_one.sdk.nn.refine_stages.posture_priors as rs_priors
import avatar_one.sdk.nn.refine_stages.segment as rs_segment
import avatar_one.sdk.nn.refine_stages.silhouette as rs_silhouette
import avatar_one.sdk.perception as perception_pkg
import avatar_one.sdk.perception.masks as perc_masks
import avatar_one.sdk.perception.video as perc_video

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"


def test_perception_masks_and_video_shim_identity() -> None:
    """Ověří objektovou identitu všech veřejných i pomocných symbolů mezi `sdk.perception` a starými shimy."""
    mask_symbols = (
        "MASK_CACHE_VER",
        "ForegroundMasks",
        "_LIMB_CHAINS",
        "_clean_largest_component",
        "complete_mask_missing_limbs",
        "compute_mask_iou",
        "extract_foreground_masks",
        "extract_mask_contours",
        "extract_mask_spline",
        "filter_disconnected_by_pose",
        "find_mask_cache",
        "find_u2net_onnx",
        "mask_cache_is_fresh",
        "mask_cache_version",
        "segment_person_onnx",
        "segment_person_opencv",
    )
    for sym in mask_symbols:
        assert getattr(nn_masks, sym) is getattr(perc_masks, sym), f"Nesedí masks symbol {sym}"
    for sym in perc_masks.__all__:
        assert getattr(perception_pkg, sym) is getattr(perc_masks, sym), f"Chybí {sym} v sdk.perception"

    video_symbols = (
        "N_DOF_DEFAULT",
        "RAGDOLL_25_NAMES",
        "_COCO133_TO_RAGDOLL",
        "_build_default_detector",
        "clean_kp2d_teleports",
        "estimate_camera_intrinsics",
        "extract_video_segment",
        "map_wholebody133_to_ragdoll25",
    )
    for sym in video_symbols:
        assert getattr(extract_video, sym) is getattr(perc_video, sym), f"Nesedí video symbol {sym}"
    for sym in extract_pkg.__all__:
        assert getattr(extract_pkg, sym) is getattr(perc_video, sym), f"Nesedí sdk.extract.{sym}"


def test_nn_masks_monkeypatch_forwards_to_perception_masks(monkeypatch) -> None:
    """Monkeypatch na `sdk.nn.masks.find_u2net_onnx` se musí promítnout do `sdk.perception.masks` a korektně vrátit."""
    orig = perc_masks.find_u2net_onnx
    sentinel = lambda *_: None  # noqa: E731
    monkeypatch.setattr(nn_masks, "find_u2net_onnx", sentinel)
    assert perc_masks.find_u2net_onnx is sentinel
    monkeypatch.undo()
    assert perc_masks.find_u2net_onnx is orig
    assert nn_masks.find_u2net_onnx is orig


def test_refine_facade_reexports_all_public_and_private_helpers() -> None:
    """Ověří, že fasáda `sdk.nn.refine` re-exportuje všechny veřejné i `_` pomocné funkce ze stage modulů."""
    assert nn_refine.clean_detections is rs_detections.clean_detections
    assert nn_refine.solve_root_ls is rs_detections.solve_root_ls
    assert nn_refine._lower_body_visibility is rs_detections._lower_body_visibility
    assert nn_refine._estimate_full_hpx is rs_detections._estimate_full_hpx

    assert nn_refine._morph_clean is rs_priors._morph_clean
    assert nn_refine._normalize_floor_n is rs_priors._normalize_floor_n
    assert nn_refine._vertical_balance_loss is rs_priors._vertical_balance_loss
    assert nn_refine._posture_prior_losses is rs_priors._posture_prior_losses
    assert nn_refine._standing_floor_weight is rs_priors._standing_floor_weight
    assert nn_refine._torso_twist_loss is rs_priors._torso_twist_loss
    assert nn_refine._clamp_dpel is rs_priors._clamp_dpel

    assert nn_refine.refine_segment is rs_segment.refine_segment
    assert nn_refine.refine_shape_silhouette is rs_silhouette.refine_shape_silhouette
    assert callable(nn_refine._detect_foot_anchors)
    assert callable(nn_refine._detect_foot_2d_swing)

    for sym in refine_stages.__all__:
        assert getattr(nn_refine, sym) is getattr(refine_stages, sym), f"Nesedí refine re-export {sym}"


def test_perception_and_refine_line_budgets() -> None:
    """Každý soubor v `sdk/perception/` a `sdk/nn/refine_stages/` má <= 550 řádků a `sdk/nn/refine.py` <= 80 řádků."""
    perc_dir = PKG_ROOT / "sdk" / "perception"
    stages_dir = PKG_ROOT / "sdk" / "nn" / "refine_stages"
    refine_facade = PKG_ROOT / "sdk" / "nn" / "refine.py"

    assert perc_dir.is_dir()
    assert stages_dir.is_dir()

    for fp in sorted(perc_dir.rglob("*.py")):
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 550, f"{fp.relative_to(PKG_ROOT)} má {n_lines} řádků (> 550)"

    for fp in sorted(stages_dir.rglob("*.py")):
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 480, f"{fp.relative_to(PKG_ROOT)} má {n_lines} řádků (> 480)"

    n_refine = len(refine_facade.read_text(encoding="utf-8").splitlines())
    assert n_refine <= 80, f"sdk/nn/refine.py má {n_refine} řádků (> 80)"


def test_refine_stages_functional_smoke() -> None:
    """Rychlý funkční test `clean_detections`, `solve_root_ls` a posturálních priorů přes fasádu `sdk.nn.refine`."""
    kin = nn_refine.Kin(device="cpu")
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}
    T, K = 4, len(kin.kp_names)
    kd = np.full((T, K, 2), 180.0, dtype=np.float32)
    sc = np.full((T, K), 0.9, dtype=np.float32)
    kp_c, w_c = nn_refine.clean_detections(kd, sc, ix, img_w=640.0, img_h=360.0)
    assert kp_c.shape == (T, K, 2)
    assert w_c.shape == (T, K)

    q = torch.zeros((T, len(kin.t.dofs)), dtype=torch.float32)
    l_hip, l_arm, l_tw = nn_refine._posture_prior_losses(q, kin)
    assert torch.isfinite(l_hip) and torch.isfinite(l_arm) and torch.isfinite(l_tw)
