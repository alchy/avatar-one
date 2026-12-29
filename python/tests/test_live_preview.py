"""Testy živé vizualizace průběhu iterací `infer-nn` (`LiveIterVisualizer` + `on_progress`)."""

from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.infer import predict_clip
from avatar_one.sdk.nn.live_preview import LiveIterVisualizer


def test_live_iter_visualizer_writes_png_and_json(tmp_path: pathlib.Path) -> None:
    kin = Kin()
    T = 8
    K = len(kin.kp_names)
    frames = np.arange(T, dtype=np.int32)
    kp2d = np.full((T, K, 2), [320.0, 240.0], dtype=np.float32)
    score = np.full((T, K), 0.9, dtype=np.float32)
    f_t = np.full(T, 800.0, dtype=np.float32)
    cx_t = np.full(T, 320.0, dtype=np.float32)
    cy_t = np.full(T, 240.0, dtype=np.float32)

    mask = np.zeros((240, 320), dtype=bool)
    mask[40:200, 120:200] = True
    masks = {int(f): mask for f in frames}

    viz = LiveIterVisualizer(
        tmp_path,
        clip_label="unit-test/0-8",
        frames=frames,
        kp2d=kp2d,
        score=score,
        f_t=f_t,
        cx_t=cx_t,
        cy_t=cy_t,
        kin=kin,
        masks=masks,
        mask_scale=0.5,
        mesh=None,
        min_interval_s=0.0,
    )

    q = np.zeros((T, len(kin.t.dofs)), dtype=np.float32)
    R = np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0)
    pel = np.repeat(np.array([[0.0, 0.0, 3.0]], dtype=np.float32), T, axis=0)
    bone = np.ones(len(FN.BONES), dtype=np.float32)

    m1 = viz.update({
        "phase": "FitNet raw",
        "phase_id": "fitnet_raw",
        "step": 1,
        "total_steps": 1,
        "loss": 1.23,
        "q": q,
        "R": R,
        "pel": pel,
        "bone": bone,
    })
    m2 = viz.update({
        "phase": "Refine Phase 1",
        "phase_id": "refine_1",
        "step": 10,
        "total_steps": 20,
        "loss": 0.45,
        "q": q,
        "R": R,
        "pel": pel,
        "bone": bone,
    })

    assert m1["seq"] == 1 and m2["seq"] == 2
    assert m2["progress"] > m1["progress"]
    assert (tmp_path / "live_iter.png").is_file()
    assert (tmp_path / "live_iter.json").is_file()

    img = cv2.imread(str(tmp_path / "live_iter.png"))
    assert img is not None and img.shape[0] > 100 and img.shape[1] > 100
    saved = json.loads((tmp_path / "live_iter.json").read_text(encoding="utf-8"))
    assert saved["format"] == "ithaca-live-iter/1"
    assert saved["phase"] == "Refine Phase 1"
    assert saved["seq"] == 2


def test_predict_clip_emits_progress_callbacks() -> None:
    kin = Kin()
    model = FN.build_model(FN.DEFAULT["core"], FN.DEFAULT["img"]).eval()
    T = 10
    K = len(kin.kp_names)
    kp2d = np.full((T, K, 2), [960.0, 540.0], dtype=np.float32)
    score = np.full((T, K), 0.85, dtype=np.float32)
    f_t = np.full(T, 1200.0, dtype=np.float32)
    cx_t = np.full(T, 960.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)

    events: list[dict] = []
    mc = predict_clip(
        kp2d, score, f_t, cx_t, cy_t, model, kin=kin,
        refine_steps=6, silhouette_steps=0,
        on_progress=events.append, progress_every=3,
    )
    assert mc.T == T
    phase_ids = [e["phase_id"] for e in events]
    assert phase_ids[0] == "fitnet_raw"
    assert "refine_1" in phase_ids
    assert len(events) >= 3
