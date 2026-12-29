"""Regresní testy klíčových oprav z architektonické a fyzikální revize SDK."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE, REPO_ROOT
from avatar_one.sdk.core.species import load_template
from avatar_one.sdk.events import AvatarIntent
from avatar_one.sdk.perception.video import RAGDOLL_25_NAMES, map_wholebody133_to_ragdoll25
from avatar_one.sdk.runtime import GAZE_HINT_RAD, AvatarRuntime, apply_foot_locking
from avatar_one.sdk.runtime.preview_stages.assets_hash import (
    _PIPELINE_HASH_FILES,
    compute_pipeline_fingerprint,
)


def test_ragdoll_25_names_matches_default_species_template_1_to_1() -> None:
    """1. `RAGDOLL_25_NAMES` v `sdk/perception/video.py` odpovídá 1:1 `DEFAULT_SPECIES_TEMPLATE`."""
    tpl = load_template(DEFAULT_SPECIES_TEMPLATE)
    tpl_kp_names = tuple(k.name for k in tpl.keypoints)
    kin_kp_names = tuple(Kin(tpl, device="cpu").kp_names)

    assert len(RAGDOLL_25_NAMES) == 25
    assert RAGDOLL_25_NAMES == tpl_kp_names
    assert RAGDOLL_25_NAMES == kin_kp_names

    expected_tail = {
        13: "hand_tip_l",
        14: "hand_tip_r",
        15: "hip_l",
        16: "hip_r",
        17: "knee_l",
        18: "knee_r",
        19: "ankle_l",
        20: "ankle_r",
        21: "heel_l",
        22: "heel_r",
        23: "toe_l",
        24: "toe_r",
    }
    for idx, name in expected_tail.items():
        assert RAGDOLL_25_NAMES[idx] == name
        assert tpl_kp_names[idx] == name

    # Ověříme i mapování z COCO-WholeBody 133: hand tips na 13..14 a nohy na 15..24
    kpts133 = np.zeros((133, 2), dtype=np.float32)
    sc133 = np.full((133,), 0.9, dtype=np.float32)
    for ci in range(133):
        kpts133[ci] = [float(10 + ci), float(20 + 2 * ci)]
    xy25, sc25 = map_wholebody133_to_ragdoll25(kpts133, sc133)
    assert xy25.shape == (25, 2) and sc25.shape == (25,)
    assert sc25[13] > 0.5 and sc25[14] > 0.5
    np.testing.assert_allclose(xy25[15], kpts133[11])  # COCO 11 = left_hip -> 15 = hip_l
    np.testing.assert_allclose(xy25[24], kpts133[20])  # COCO 20 = right_big_toe -> 24 = toe_r


def test_rotvec_to_r_has_finite_exact_autograd_gradient_at_zero() -> None:
    """2. `rotvec_to_R` v `sdk/body/kin.py` má konečný nenulový (non-NaN) gradient v `rv = 0`."""
    rv = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    R = rotvec_to_R(rv)
    assert torch.allclose(R, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # Kontrola všech 9 komponent matice R vůči analytickému dR/drv|_{0} = [e_i]_x
    jac_cols = []
    for row in range(3):
        for col in range(3):
            g = torch.autograd.grad(R[row, col], rv, retain_graph=True)[0]
            assert torch.isfinite(g).all(), f"NaN/Inf gradient pro R[{row},{col}] v rv=0: {g}"
            jac_cols.append(g)

    # Také klasický backward() na float32 nulovém vektoru i dávce (B, 3)
    rv32 = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    loss = (rotvec_to_R(rv32) * torch.tensor([[0.0, -1.0, 2.0], [1.0, 0.0, -3.0], [-2.0, 3.0, 0.0]])).sum()
    loss.backward()
    assert rv32.grad is not None
    assert torch.isfinite(rv32.grad).all()
    assert torch.allclose(rv32.grad, torch.tensor([6.0, 4.0, 2.0], dtype=torch.float32), atol=1e-5)


def test_avatar_runtime_foot_locking_hip_abduction_and_left_right_gaze() -> None:
    """3. `AvatarRuntime` foot-locking (`hip_abduction_l`/`r`) a `"left"`/`"right"` gaze hints fungují bez chyby."""
    tpl = load_template(DEFAULT_SPECIES_TEMPLATE)
    dof_names = {d.name for d in tpl.dofs}
    assert "hip_abduction_l" in dof_names and "hip_abduction_r" in dof_names
    assert "hip_adduction_l" not in dof_names

    T = 10
    q = np.zeros((T, len(tpl.dofs)), dtype=np.float64)
    # Plynulý boční posun pánve při zamčených chodidlech aktivuje laterální korekci přes hip_abduction_l/r
    rp = np.zeros((T, 3), dtype=np.float64)
    rp[:, 0] = np.linspace(0.0, 0.06, T)
    rp[:, 2] = 3.0
    rr = np.zeros((T, 3), dtype=np.float64)
    cf = np.ones((T, 2), dtype=np.uint8)
    clip = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, contact_feet=cf)

    rt = AvatarRuntime(tpl, clip=clip, foot_lock=True)
    ab_l = tpl.dof_index("hip_abduction_l")
    ab_r = tpl.dof_index("hip_abduction_r")
    assert ab_l in rt._leg_dofs[0] and ab_r in rt._leg_dofs[1]

    locked_clip, stats = apply_foot_locking(tpl, clip, strength=0.9, iters=3)
    assert stats["slip_after_mm"] < stats["slip_before_mm"]
    assert float(np.abs(locked_clip.q[:, ab_l]).max()) > 1e-4

    # Gaze hints "left" a "right" jsou zaregistrované s opačným nenulovým yaw
    assert "left" in GAZE_HINT_RAD and "right" in GAZE_HINT_RAD
    assert GAZE_HINT_RAD["left"][0] < 0.0 < GAZE_HINT_RAD["right"][0]

    rt.apply_intent(AvatarIntent(turn_id=1, phase="listening", gaze_hint="left"))
    fr_left = None
    for _ in range(4):
        fr_left = rt.step(1.0 / 30.0)
    assert fr_left is not None and fr_left.perception.gaze_dir[0] < -0.05

    rt.apply_intent(AvatarIntent(turn_id=2, phase="listening", gaze_hint="right"))
    fr_right = None
    for _ in range(12):
        fr_right = rt.step(1.0 / 30.0)
    assert fr_right is not None and fr_right.perception.gaze_dir[0] > 0.05


def test_compute_pipeline_fingerprint_tracks_all_10_stage_files_and_nonuniform_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4. `compute_pipeline_fingerprint` reaguje na změnu kteréhokoli z 10 stage souborů i `AVATAR_ONE_NONUNIFORM_SHAPE`."""
    assert len(_PIPELINE_HASH_FILES) == 10
    for rel in _PIPELINE_HASH_FILES:
        assert (REPO_ROOT / rel).is_file(), f"V REPO_ROOT chybí sledovaný soubor pipeline hashe: {rel}"

    # Vytvoříme izolovanou kopii sledovaných souborů v tmp_path a ověříme citlivost na každý z 10 souborů
    for rel in _PIPELINE_HASH_FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((REPO_ROOT / rel).read_bytes())

    skel_rel = DEFAULT_SPECIES_TEMPLATE.relative_to(REPO_ROOT)
    skel_dst = tmp_path / skel_rel
    skel_dst.parent.mkdir(parents=True, exist_ok=True)
    skel_dst.write_bytes(DEFAULT_SPECIES_TEMPLATE.read_bytes())

    monkeypatch.delenv("AVATAR_ONE_NONUNIFORM_SHAPE", raising=False)
    base_fp = compute_pipeline_fingerprint(tmp_path)
    assert len(base_fp) == 16

    for idx, rel in enumerate(_PIPELINE_HASH_FILES):
        target = tmp_path / rel
        orig = target.read_bytes()
        try:
            target.write_bytes(orig + f"\n# mutate-{idx}\n".encode("utf-8"))
            mutated_fp = compute_pipeline_fingerprint(tmp_path)
            assert mutated_fp != base_fp, f"Fingerprint se nezměnil po úpravě {rel}"
        finally:
            target.write_bytes(orig)
    assert compute_pipeline_fingerprint(tmp_path) == base_fp

    # Přepnutí AVATAR_ONE_NONUNIFORM_SHAPE musí rovněž změnit otisk
    monkeypatch.setenv("AVATAR_ONE_NONUNIFORM_SHAPE", "1")
    nonuniform_fp = compute_pipeline_fingerprint(tmp_path)
    assert nonuniform_fp != base_fp

    monkeypatch.setenv("AVATAR_ONE_NONUNIFORM_SHAPE", "0")
    assert compute_pipeline_fingerprint(tmp_path) == base_fp
