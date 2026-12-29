"""Tests for 2D-guarded post-refine stance foot anti-skate/anti-spin pin and Gen 3 / clip path resolution."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core import paths
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.metrics import evaluate_motion_clip
from avatar_one.sdk.nn import infer as infer_mod
from avatar_one.sdk.nn import model as FN


def _fk_mc(kin: Kin, mc: MotionClip) -> np.ndarray:
    with torch.no_grad():
        rr = rotvec_to_R(torch.as_tensor(mc.root_rot, dtype=torch.float32))
        rp = torch.as_tensor(mc.root_pos, dtype=torch.float32)
        q = torch.as_tensor(mc.q, dtype=torch.float32)
        ht = torch.full((mc.T,), float(mc.height), dtype=torch.float32)
        return kin.keypoints(*kin.fk(rr, rp, q, ht), ht).cpu().numpy().astype(np.float64)


def _project_sdk_to_uv(kp_sdk: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    kp_cv = kp_sdk * np.array([-1.0, -1.0, 1.0])
    z = np.maximum(kp_cv[..., 2], 0.1)
    return np.stack([f * kp_cv[..., 0] / z + cx, f * kp_cv[..., 1] / z + cy], axis=-1).astype(np.float32)


def _make_standing_clip_with_skate_and_spin(
    kin: Kin, T: int = 30, fps: float = 30.0, height: float = 1.78,
) -> tuple[MotionClip, np.ndarray, np.ndarray, np.ndarray]:
    """Build clean planted GT 2D detections + a corrupted clip exhibiting foot skate and standing yaw wobble."""
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    t = np.linspace(0.0, 2.0 * np.pi, T, dtype=np.float64)
    q_gt = np.zeros((T, kin.ndof), dtype=np.float64)
    q_gt[:, dix["shoulder_flexion_l"]] = 0.25 * np.sin(t)
    q_gt[:, dix["shoulder_flexion_r"]] = -0.25 * np.sin(t)

    rp = np.tile(np.array([0.0, -0.88, 3.4], dtype=np.float64), (T, 1))
    rr = np.tile(np.array([0.0, np.pi, 0.0], dtype=np.float64), (T, 1))
    fr = np.arange(T, dtype=np.int32)
    cf = np.ones((T, 2), dtype=np.uint8)
    mc_gt = MotionClip(frames=fr, fps=fps, q=q_gt, root_pos=rp.copy(), root_rot=rr.copy(), height=height, contact_feet=cf)
    kp_gt = _fk_mc(kin, mc_gt)
    uv_gt = _project_sdk_to_uv(kp_gt, 1100.0, 540.0, 960.0)

    # Inject stance foot skate (hip flex/abd) and standing foot yaw wobble (hip_int_rotation)
    q_bad = q_gt.copy()
    q_bad[:, dix["hip_abduction_l"]] += 0.015 * np.sin(t)
    q_bad[:, dix["hip_abduction_r"]] -= 0.015 * np.sin(t)
    q_bad[:, dix["hip_flexion_l"]] += 0.012 * np.cos(t)
    q_bad[:, dix["hip_flexion_r"]] -= 0.012 * np.cos(t)
    q_bad[:, dix["hip_int_rotation_l"]] += 0.16 * np.sin(2.0 * t)
    q_bad[:, dix["hip_int_rotation_r"]] -= 0.16 * np.sin(2.0 * t)
    mc_bad = MotionClip(
        frames=fr.copy(), fps=fps, q=q_bad, root_pos=rp.copy(), root_rot=rr.copy(),
        height=height, contact_pts=np.ones((T, 4), dtype=np.uint8), contact_feet=cf.copy(),
    )
    sc = np.full((T, kin.nkp), 0.92, dtype=np.float32)
    return mc_bad, uv_gt, sc, kp_gt


def test_guarded_stance_pin_cuts_foot_skate_and_spin_without_2d_regression() -> None:
    kin = Kin(device="cpu")
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    mc, uv_gt, sc, _ = _make_standing_clip_with_skate_and_spin(kin, T=30, height=1.78)
    T = mc.T
    f_t, cx_t, cy_t = np.full(T, 1100.0, np.float32), np.full(T, 540.0, np.float32), np.full(T, 960.0, np.float32)
    bone = np.ones(len(FN.BONES), dtype=np.float32)

    kp_before = _fk_mc(kin, mc)
    uv_before = _project_sdk_to_uv(kp_before, 1100.0, 540.0, 960.0)
    err2d_before = float(np.median(np.linalg.norm(uv_before - uv_gt, axis=-1)))
    m_before = evaluate_motion_clip(mc, template=kin.t)

    accepted = infer_mod._pin_stance_feet_guarded(
        mc, uv_gt, sc, uv_gt, sc, f_t, cx_t, cy_t, bone, kin, ix, width=1080.0, height=1920.0,
    )
    assert accepted is True

    kp_after = _fk_mc(kin, mc)
    uv_after = _project_sdk_to_uv(kp_after, 1100.0, 540.0, 960.0)
    err2d_after = float(np.median(np.linalg.norm(uv_after - uv_gt, axis=-1)))
    m_after = evaluate_motion_clip(mc, template=kin.t)

    assert m_before["skluz_ms"] > 0.12
    assert m_before["spin_stoj_100"] > 35.0
    assert m_after["skluz_ms"] < m_before["skluz_ms"] * 0.45
    assert m_after["spin_stoj_100"] < m_before["spin_stoj_100"] * 0.55
    assert err2d_after <= err2d_before + 0.75
    assert mc.height == pytest.approx(1.78)

    # Canonical uniform proportions must be preserved bit-identically
    for a, b in (("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r")):
        len_b = np.linalg.norm(kp_before[:, ix[a]] - kp_before[:, ix[b]], axis=-1)
        len_a = np.linalg.norm(kp_after[:, ix[a]] - kp_after[:, ix[b]], axis=-1)
        np.testing.assert_allclose(len_a, len_b, atol=1e-4)


def test_predict_clip_pin_stance_feet_end_to_end_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    kin = Kin(device="cpu")
    mc_bad, uv_gt, sc, _ = _make_standing_clip_with_skate_and_spin(kin, T=24, height=1.74)
    T = mc_bad.T
    f_t, cx_t, cy_t = np.full(T, 1100.0, np.float32), np.full(T, 540.0, np.float32), np.full(T, 960.0, np.float32)

    # Convert mc_bad root pose to OpenCV camera frame for deterministic refine_segment stub
    F = np.diag([-1.0, -1.0, 1.0])
    R_cv = np.einsum("ij,njk->nik", F, Rotation.from_rotvec(mc_bad.root_rot).as_matrix()).astype(np.float32)
    p_cv = (mc_bad.root_pos @ F).astype(np.float32)
    off0 = (kin.offset[0] * float(mc_bad.height)).cpu().numpy().astype(np.float32)
    pel_cv = p_cv + np.einsum("nij,j->ni", R_cv, off0)
    q_cv = mc_bad.q.astype(np.float32)

    monkeypatch.setattr(infer_mod, "refine_segment", lambda *_a, **_kw: (q_cv.copy(), R_cv.copy(), pel_cv.copy()))
    model = FN.build_model("gru", "vec").eval()

    mc_off = infer_mod.predict_clip(
        uv_gt, sc, f_t, cx_t, cy_t, model, kin=kin, fps=30.0, width=1080.0, height=1920.0,
        height_m=1.74, refine_steps=5, silhouette_steps=0, disambig_lr_flow=False, balloon_init=False,
        pin_stance_feet=False,
    )
    mc_on = infer_mod.predict_clip(
        uv_gt, sc, f_t, cx_t, cy_t, model, kin=kin, fps=30.0, width=1080.0, height=1920.0,
        height_m=1.74, refine_steps=5, silhouette_steps=0, disambig_lr_flow=False, balloon_init=False,
        pin_stance_feet=True,
    )
    assert mc_off.meta["stance_pinned"] is False
    assert mc_on.meta["stance_pinned"] is True
    assert mc_on.height == pytest.approx(1.74)
    assert mc_on.meta["fitnet_shape"]["bone_vec"] == [1.0] * len(FN.BONES)
    assert mc_on.meta["fitnet_shape"]["girth_vec"] == [1.0] * len(FN.BODY)

    m_off = evaluate_motion_clip(mc_off, template=kin.t)
    m_on = evaluate_motion_clip(mc_on, template=kin.t)
    assert m_on["skluz_ms"] < m_off["skluz_ms"] * 0.5
    assert m_on["spin_stoj_100"] < m_off["spin_stoj_100"] * 0.6


def test_guarded_stance_pin_rejects_when_2d_gate_violated() -> None:
    kin = Kin(device="cpu")
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    mc, _, sc, _ = _make_standing_clip_with_skate_and_spin(kin, T=24, height=1.70)
    # 2D detections match the moving/skating feet closely, with only foot keypoints weighted high so pinning hurts 2D > 0.75 px
    uv_moving = _project_sdk_to_uv(_fk_mc(kin, mc), 1100.0, 540.0, 960.0)
    sc_feet = np.zeros_like(sc)
    for nm in ("ankle_l", "heel_l", "toe_l", "ankle_r", "heel_r", "toe_r"):
        sc_feet[:, ix[nm]] = 0.95
    T = mc.T
    f_t, cx_t, cy_t = np.full(T, 1100.0, np.float32), np.full(T, 540.0, np.float32), np.full(T, 960.0, np.float32)
    q_orig, rp_orig = mc.q.copy(), mc.root_pos.copy()

    accepted = infer_mod._pin_stance_feet_guarded(
        mc, uv_moving, sc_feet, uv_moving, sc_feet, f_t, cx_t, cy_t,
        np.ones(len(FN.BONES), dtype=np.float32), kin, ix, width=1080.0, height=1920.0,
    )
    assert accepted is False
    assert np.array_equal(mc.q, q_orig)
    assert np.array_equal(mc.root_pos, rp_orig)


def test_bottom_cropped_clip_safely_skips_lower_limb_pinning() -> None:
    kin = Kin(device="cpu")
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    mc, uv_gt, sc, _ = _make_standing_clip_with_skate_and_spin(kin, T=24, height=1.70)
    T = mc.T
    f_t, cx_t, cy_t = np.full(T, 1100.0, np.float32), np.full(T, 540.0, np.float32), np.full(T, 960.0, np.float32)
    bone = np.ones(len(FN.BONES), dtype=np.float32)

    # Case 1: Bottom-edge cropped feet (y >= 0.965 * height = 1852.8)
    uv_crop = uv_gt.copy()
    for nm in ("ankle_l", "heel_l", "toe_l", "ankle_r", "heel_r", "toe_r"):
        uv_crop[:, ix[nm], 1] = 1895.0
    q_orig, rp_orig = mc.q.copy(), mc.root_pos.copy()
    accepted_crop = infer_mod._pin_stance_feet_guarded(
        mc, uv_crop, sc, uv_crop, sc, f_t, cx_t, cy_t, bone, kin, ix, width=1080.0, height=1920.0,
    )
    assert accepted_crop is False
    assert np.array_equal(mc.q, q_orig) and np.array_equal(mc.root_pos, rp_orig)

    # Case 2: Low-confidence occluded lower-limb detections (score <= 0.35)
    sc_low = sc.copy()
    for nm in ("ankle_l", "heel_l", "toe_l", "ankle_r", "heel_r", "toe_r"):
        sc_low[:, ix[nm]] = 0.20
    accepted_low = infer_mod._pin_stance_feet_guarded(
        mc, uv_gt, sc_low, uv_gt, sc_low, f_t, cx_t, cy_t, bone, kin, ix, width=1080.0, height=1920.0,
    )
    assert accepted_low is False
    assert np.array_equal(mc.q, q_orig) and np.array_equal(mc.root_pos, rp_orig)


def test_paths_avatar4_clip_discovery_and_gen3_checkpoint_priority(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AVATAR_ONE_DISABLE_SIBLING_FALLBACK", raising=False)
    monkeypatch.delenv("AVATAR_ONE_FITNET_CKPT", raising=False)
    monkeypatch.delenv("AVATAR_ONE_PREFER_GEN3", raising=False)

    fake_repo = tmp_path / "avatar-one"
    a4_root = tmp_path / "ithaca-avatar4"
    (fake_repo / "data" / "derived" / "editor").mkdir(parents=True)
    clip_rel = pathlib.Path("104-catwalk2slice__c01L2_26-198/segments/0-173.arrays.npz")
    a4_clip = a4_root / "data" / "ext" / "avatar" / "meta" / clip_rel
    a4_clip.parent.mkdir(parents=True)
    a4_clip.write_bytes(b"npz")

    roots = paths.clip_meta_search_roots(fake_repo)
    assert (a4_root / "data" / "ext" / "avatar" / "meta") in roots
    assert paths.find_clip_arrays(clip_rel, repo_root=fake_repo) == a4_clip

    # Checkpoint resolution: explicit repo_root prioritizes local fitnet_teacher.pt unless AVATAR_ONE_PREFER_GEN3=1
    teacher = fake_repo / "data" / "derived" / "editor" / "fitnet_teacher.pt"
    teacher.write_bytes(b"teacher")
    gen3 = a4_root / "data" / "nn" / "ckpt" / "m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt"
    gen3.parent.mkdir(parents=True)
    gen3.write_bytes(b"gen3")

    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) == teacher
    monkeypatch.setenv("AVATAR_ONE_PREFER_GEN3", "1")
    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) == gen3
    monkeypatch.setenv("AVATAR_ONE_DISABLE_SIBLING_FALLBACK", "1")
    assert paths.find_fitnet_checkpoint(repo_root=fake_repo) == teacher
    assert paths.find_clip_arrays(clip_rel, repo_root=fake_repo) == (fake_repo / "data" / "derived" / "meta" / clip_rel)
