"""Unit testy pro úsporný formát `ITHM` v1 (`sdk.head.ithm`) a QA bránu metrik (`sdk.workflow.targets`)."""

from __future__ import annotations

import json
import math
import pathlib
import struct

import numpy as np
import pytest

import avatar_one.sdk.head.ithm as head_ithm
from avatar_one.sdk.head.ithm import write_ithm_v1
from avatar_one.sdk.workflow.targets import (
    TARGETS,
    evaluate_benchmark_suite,
    evaluate_metrics,
    rate_metric,
)


def _sample_animated_mesh(n_frames: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jednoduchá animovaná síť se sdíleným vrcholem i UV švem pro test deduplikace a binární velikosti."""
    base_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    offsets = np.arange(n_frames, dtype=np.float32)[:, None, None] * np.array([[[0.02, 0.0, 0.01]]], dtype=np.float32)
    V_seq = np.broadcast_to(base_v[None], (n_frames, 4, 3)).copy() + offsets
    T_v = np.array([[0, 1, 2], [0, 2, 3], [1, 3, 2]], dtype=np.int32)
    # Vrchol 0 má na dvou trojúhelnících rozdílné UV -> otestuje i UV split (Nv == 5)
    T_uv = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            [[0.2, 0.0], [0.5, 1.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0], [0.5, 1.0]],
        ],
        dtype=np.float32,
    )
    return V_seq, T_v, T_uv


def test_write_ithm_v1_lean_default_omits_normals_and_skips_computation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Výchozí zápis (`include_normals=False`, `N_override=None`) vynechá `N_gl` i výpočet normál."""
    V_seq, T_v, T_uv = _sample_animated_mesh(n_frames=60)

    def _boom(*_args, **_kwargs):
        raise AssertionError("compute_smooth_vertex_normals nesmí být voláno ve výchozím lean režimu")

    monkeypatch.setattr(head_ithm, "compute_smooth_vertex_normals", _boom)

    out_lean = tmp_path / "preview_lean.bin"
    meta = write_ithm_v1(V_seq, T_v, T_uv, out_lean, fps=30.0)
    assert meta["format"] == "ithaca-mesh/1"
    assert meta["has_normals"] is False
    assert json.loads(out_lean.with_suffix(".json").read_text(encoding="utf-8"))["has_normals"] is False

    raw = out_lean.read_bytes()
    magic, ver, T, Nv, Nt = struct.unpack("<4sIIII", raw[:20])
    assert (magic, ver, T, Nv, Nt) == (b"ITHM", 1, 60, 5, 3)
    expected_lean = 20 + Nt * 12 + Nv * 8 + T * Nv * 12
    assert len(raw) == expected_lean

    off_f, off_v = 20, 20 + Nt * 12 + Nv * 8
    F_read = np.frombuffer(raw, dtype=np.uint32, count=Nt * 3, offset=off_f).reshape(Nt, 3)
    V_read = np.frombuffer(raw, dtype=np.float32, count=T * Nv * 3, offset=off_v).reshape(T, Nv, 3)
    assert int(F_read.max()) == Nv - 1
    np.testing.assert_allclose(V_read[0, F_read[0]], V_seq[0, T_v[0]], atol=1e-6)
    np.testing.assert_allclose(V_read[-1, F_read[1]], V_seq[-1, T_v[1]], atol=1e-6)


def test_write_ithm_v1_include_normals_and_override_exact_sizes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`include_normals=True` a `N_override` zapíší `N_gl` (`+ T*Nv*12` B) a nastaví `has_normals=True`."""
    V_seq, T_v, T_uv = _sample_animated_mesh(n_frames=60)
    lean_bin, full_bin, ovr_bin = tmp_path / "lean.bin", tmp_path / "full.bin", tmp_path / "override.bin"

    meta_lean = write_ithm_v1(V_seq, T_v, T_uv, lean_bin, fps=30.0)
    meta_full = write_ithm_v1(V_seq, T_v, T_uv, full_bin, fps=30.0, include_normals=True)
    assert meta_lean["has_normals"] is False
    assert meta_full["has_normals"] is True
    assert json.loads(full_bin.with_suffix(".json").read_text(encoding="utf-8"))["has_normals"] is True

    raw_lean, raw_full = lean_bin.read_bytes(), full_bin.read_bytes()
    T, Nv, Nt = meta_full["n_frames"], meta_full["n_verts"], meta_full["n_tris"]
    expected_lean = 20 + Nt * 12 + Nv * 8 + T * Nv * 12
    expected_full = expected_lean + T * Nv * 12
    assert len(raw_lean) == expected_lean
    assert len(raw_full) == expected_full
    assert len(raw_lean) / len(raw_full) < 0.52

    N_full = np.frombuffer(raw_full, dtype=np.float32, count=T * Nv * 3, offset=expected_lean).reshape(T, Nv, 3)
    assert np.allclose(np.linalg.norm(N_full, axis=-1), 1.0, atol=1e-4)

    # S `N_override` se normály zapíší i při `include_normals=False`, ale `compute_smooth_vertex_normals` se nevolá
    def _boom(*_args, **_kwargs):
        raise AssertionError("compute_smooth_vertex_normals nesmí být voláno při N_override")

    monkeypatch.setattr(head_ithm, "compute_smooth_vertex_normals", _boom)
    N_custom = np.broadcast_to(np.array([[[0.0, 1.0, 0.0]]], dtype=np.float32), V_seq.shape).copy()
    meta_ovr = write_ithm_v1(V_seq, T_v, T_uv, ovr_bin, fps=30.0, N_override=N_custom)
    assert meta_ovr["has_normals"] is True
    raw_ovr = ovr_bin.read_bytes()
    assert len(raw_ovr) == expected_full
    N_ovr_read = np.frombuffer(raw_ovr, dtype=np.float32, count=T * Nv * 3, offset=expected_lean).reshape(T, Nv, 3)
    np.testing.assert_allclose(
        N_ovr_read,
        np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), N_ovr_read.shape),
        atol=1e-6,
    )


def test_targets_preserve_legacy_keys_and_rate_legacy_metrics() -> None:
    """Původní klíče `spacetime/1` zůstávají v `TARGETS` beze změny včetně prahů a pravidla `kp_pct > 4.0`."""
    legacy_keys = {
        "kp_pct", "head_kp_pct", "iou_cap", "anat", "col_mm", "wrist_p90", "wrist_acc_p90",
        "arm_flips", "com_acc_p95", "com_teeth", "head_acc_p90", "atlas_p95_deg",
        "neck_bend_p95_deg", "foot_slide_cm", "head_outline_mm",
    }
    assert legacy_keys <= set(TARGETS)
    assert (rate_metric("kp_pct", 1.5), rate_metric("kp_pct", 2.5), rate_metric("kp_pct", 3.5)) == ("ok", "warn", "bad")
    assert (rate_metric("iou_cap", 0.78), rate_metric("iou_cap", 0.72), rate_metric("iou_cap", 0.65)) == ("ok", "warn", "bad")
    assert (rate_metric("foot_slide_cm", 4.0), rate_metric("foot_slide_cm", 8.0), rate_metric("foot_slide_cm", 12.0)) == ("ok", "warn", "bad")

    assert evaluate_metrics({"kp_pct": 1.2, "iou_cap": 0.79, "foot_slide_cm": 3.0}) == ("ok", [])
    v_chk, r_chk = evaluate_metrics({"kp_pct": 2.5, "iou_cap": 0.79})
    assert v_chk == "check" and r_chk == ["kp_pct=2.5"]
    v_rej, r_rej = evaluate_metrics({"kp_pct": 4.5, "iou_cap": 0.80})
    assert v_rej == "reject" and r_rej == ["kp_pct=4.5"]


def test_rate_and_evaluate_motion_clip_metrics() -> None:
    """Ověří prahy `evaluate_motion_clip` (`ithaca-motion-metrics/1`) a odolnost vůči neznámým/NaN polím."""
    cases = [
        ("iou", 0.76, 0.70, 0.62),
        ("precniva_pct", 6.5, 11.0, 18.0),
        ("nedoplni_pct", 19.0, 25.0, 32.0),
        ("skluz_ms", 0.05, 0.10, 0.18),
        ("spin_stoj_100", 8.0, 18.0, 30.0),
        ("otoc_bez_kroku_100", 0.5, 2.0, 4.5),
        ("skoky_100", 0.2, 1.2, 3.0),
        ("kp2d_med_px", 12.0, 20.0, 29.0),
    ]
    for key, ok_v, warn_v, bad_v in cases:
        assert key in TARGETS
        assert (rate_metric(key, ok_v), rate_metric(key, warn_v), rate_metric(key, bad_v)) == ("ok", "warn", "bad"), key

    assert rate_metric("unknown_metric", 1.0) == "info"
    assert rate_metric("iou", None) == "info"
    assert rate_metric("iou", float("nan")) == "info"

    good_clip = {
        "iou": 0.78, "precniva_pct": 6.0, "nedoplni_pct": 18.0, "skluz_ms": 0.04,
        "spin_stoj_100": 9.0, "otoc_bez_kroku_100": 0.0, "skoky_100": 0.0, "kp2d_med_px": 11.5,
        "skeleton_id": "human_v1", "stupne_na_krok": None,
    }
    assert evaluate_metrics(good_clip) == ("ok", [])

    verdict_w, reasons_w = evaluate_metrics(dict(good_clip, iou=0.71, skluz_ms=0.11))
    assert verdict_w == "check" and set(reasons_w) == {"iou=0.71", "skluz_ms=0.11"}

    verdict_r, reasons_r = evaluate_metrics(dict(good_clip, iou=0.61, precniva_pct=19.0, spin_stoj_100=35.0, kp2d_med_px=20.0))
    assert verdict_r == "reject" and len(reasons_r) == 4


def test_evaluate_benchmark_suite_aggregates_verdicts_means_and_reasons() -> None:
    """Ověří agregaci multi-clip benchmarku (`ok` / `check` / `reject`, průměr `iou` a `skluz_ms`, důvody)."""
    suite = {
        "walk_clean": {
            "iou": 0.80, "precniva_pct": 5.0, "skluz_ms": 0.04,
            "spin_stoj_100": 6.0, "otoc_bez_kroku_100": 0.0, "kp2d_med_px": 10.0,
        },
        "turn_borderline": {
            "iou": 0.70, "precniva_pct": 11.0, "skluz_ms": 0.10,
            "spin_stoj_100": 15.0, "otoc_bez_kroku_100": 2.0, "kp2d_med_px": 18.0,
        },
        "spin_failed": {
            "iou": 0.60, "precniva_pct": 18.0, "skluz_ms": 0.22,
            "spin_stoj_100": 40.0, "otoc_bez_kroku_100": 5.0, "kp2d_med_px": 31.0,
        },
    }
    agg = evaluate_benchmark_suite(suite)
    assert agg["verdict"] == "reject" and agg["n_clips"] == 3
    assert agg["counts"] == {"ok": 1, "check": 1, "reject": 1}
    assert math.isclose(agg["mean_iou"], 0.70, abs_tol=1e-4)
    assert math.isclose(agg["mean_skluz_ms"], 0.12, abs_tol=1e-4)
    assert agg["clips"]["walk_clean"] == {"verdict": "ok", "reasons": []}
    assert agg["clips"]["turn_borderline"]["verdict"] == "check"
    assert "iou=0.7" in agg["clips"]["turn_borderline"]["reasons"]
    assert agg["clips"]["spin_failed"]["verdict"] == "reject"
    assert len(agg["clips"]["spin_failed"]["reasons"]) == 6

    ok_check = evaluate_benchmark_suite({"a": suite["walk_clean"], "b": suite["turn_borderline"]})
    assert ok_check["verdict"] == "check" and ok_check["counts"] == {"ok": 1, "check": 1, "reject": 0}
    assert evaluate_benchmark_suite({"a": suite["walk_clean"]})["verdict"] == "ok"

    empty = evaluate_benchmark_suite({})
    assert empty["verdict"] == "ok" and empty["n_clips"] == 0
    assert empty["mean_iou"] is None and empty["mean_skluz_ms"] is None
