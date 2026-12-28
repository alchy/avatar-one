"""Unit testy pro ukotvení 3D očí, strop temene vůči siluetě detektoru a shodu anatomických mezí tvaru těla."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import avatar_one.sdk.body.constants as body_constants
import avatar_one.sdk.fit.body_shape as fit_body_shape
from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.body.mesh import Mesh, extract_mesh_face_vids
from avatar_one.sdk.nn.infer import _find_coarse_rig, predict_clip
from avatar_one.sdk.nn.model import build_model
from avatar_one.sdk.nn.refine_stages.head_eye_seating import (
    apply_segment_face_weights,
    crown_top_seating_loss,
    hair_neck_zone_mask,
    neck_clavicle_preserve_loss,
)


def test_canonical_body_shape_bounds_shared_across_layers() -> None:
    """Ověří sdílenou identitu `sanitize_body_shape` mezi L1 `body.constants` a L3 `fit.body_shape` (0 px post-fit skok)."""
    assert fit_body_shape.sanitize_body_shape is body_constants.sanitize_body_shape
    assert fit_body_shape.BONE_LO is body_constants.BONE_LO
    assert fit_body_shape.GIRTH_LO is body_constants.GIRTH_LO

    raw_b = np.array([1.15, 1.14, 1.12, 0.85, 0.84, 0.97, 0.82, 0.80, 1.12, 1.01, 1.01, 0.88], dtype=np.float32)
    raw_g = np.array([1.30, 1.25, 1.22, 1.15, 1.12, 0.78, 0.78, 1.25, 0.80], dtype=np.float32)
    b1, g1 = body_constants.sanitize_body_shape(raw_b, raw_g)
    b2, g2 = body_constants.sanitize_body_shape(b1, g1)
    assert b1 is not None and g1 is not None
    assert np.allclose(b1, b2, atol=1e-6)
    assert np.allclose(g1, g2, atol=1e-4)
    assert float(b1[4]) >= 0.96 - 1e-6  # hlava nikdy neklesne na 0.84


def test_kinematic_model_fk_batch_matches_kin_with_bone_scaling() -> None:
    """`KinematicModel.fk_batch(..., bone=...)` musí dávat shodné 3D klouby jako `Kin.fk` + `Kin.keypoints`."""
    kin = Kin(device="cpu")
    km = KinematicModel(kin.t)
    T = 4
    rng = np.random.default_rng(7)
    rp = rng.normal(0.0, 0.2, size=(T, 3)).astype(np.float64)
    rr = rng.normal(0.0, 0.15, size=(T, 3)).astype(np.float64)
    q = rng.uniform(-0.1, 0.1, size=(T, len(kin.t.dofs))).astype(np.float64)
    bone = np.array([1.04, 1.06, 0.97, 0.95, 0.98, 1.03, 0.94, 0.96, 1.02, 1.01, 0.99, 1.02], dtype=np.float32)
    H = 1.70

    fk_np = km.fk_batch(rp, rr, q, H, bone=bone)["K"]
    from scipy.spatial.transform import Rotation

    Rt = torch.tensor(Rotation.from_rotvec(rr).as_matrix(), dtype=torch.float32)
    pt = torch.tensor(rp, dtype=torch.float32)
    qt = torch.tensor(q, dtype=torch.float32)
    Hh = torch.full((T,), H, dtype=torch.float32)
    bt = torch.tensor(bone, dtype=torch.float32)[None].expand(T, -1)
    with torch.no_grad():
        Rw, Pw, sf = kin.fk(Rt, pt, qt, Hh, bt)
        kp_torch = kin.keypoints(Rw, Pw, sf, Hh).numpy()
    assert np.allclose(fk_np, kp_torch, atol=1e-5)


def test_extract_mesh_face_vids_pupil_ipd_and_front_face() -> None:
    """3D zornice na DQS meshi leží na přední straně obličeje a mají anatomickou rozteč IPD ~5.0–7.5 cm při H=1.70 m."""
    rig_p = _find_coarse_rig()
    if rig_p is None:
        pytest.skip("body rig není k dispozici")
    for coarse in (True, False):
        m = Mesh.from_rig(rig_p, coarse=coarse, device="cpu")
        fv = extract_mesh_face_vids(m)
        assert {"eye_l", "eye_r", "nose"} <= set(fv.keys())
        V = (m.V0 * (1.70 / m.h0)).numpy()
        el = V[fv["eye_l"]].mean(axis=0)
        er = V[fv["eye_r"]].mean(axis=0)
        nose = V[fv["nose"]].mean(axis=0)
        ipd_m = float(np.linalg.norm(el - er))
        assert 0.048 <= ipd_m <= 0.078, f"Neočekávaná rozteč zornic IPD={ipd_m:.4f} m (coarse={coarse})"
        assert float(el[1]) > float(nose[1]), "Oči musí ležet nad špičkou nosu"
        assert float(nose[2]) > float(el[2]) - 0.01, "Špička nosu nesmí být za očima"


def test_face_weights_boost_eyes_and_suppress_coco_shoulder_neck() -> None:
    """Oči jsou posíleny (> 2x), syntetický `head_top` utlumen (< 1x) a COCO-midpoint `neck` potlačen jen na spojnici ramen."""
    kin = Kin(device="cpu")
    ix = {nm: i for i, nm in enumerate(kin.kp_names)}
    T, K = 2, len(kin.kp_names)
    uv = torch.zeros((T, K, 2), dtype=torch.float32)
    w = torch.full((T, K), 0.9, dtype=torch.float32)
    hpx = torch.full((T, 1), 500.0, dtype=torch.float32)

    # Snímek 0: COCO neck přímo na spojnici ramen (y=200); Snímek 1: skutečný C7 krk 25 px nad rameny (y=175)
    uv[:, ix["shoulder_l"]] = torch.tensor([380.0, 202.0])
    uv[:, ix["shoulder_r"]] = torch.tensor([260.0, 198.0])
    uv[0, ix["neck"]] = torch.tensor([320.0, 200.5])
    uv[1, ix["neck"]] = torch.tensor([320.0, 172.0])

    w_eff, w_pair = apply_segment_face_weights(w, uv, hpx, ix, any_cropped=False, invis_lower_t=torch.zeros(T))
    assert w_pair is not None and torch.allclose(w_pair, torch.full((T,), 0.9))
    assert float(w_eff[0, ix["eye_l"]]) > 2.0 * float(w[0, ix["eye_l"]])
    assert float(w_eff[0, ix["head_top"]]) < 0.7 * float(w[0, ix["head_top"]])
    assert float(w_eff[0, ix["neck"]]) < 0.20 * float(w[0, ix["neck"]])
    assert float(w_eff[1, ix["neck"]]) == pytest.approx(float(w[1, ix["neck"]]))


def test_crown_top_seating_loss_pushes_overhanging_head_down() -> None:
    """Když projekce hlavy trčí nad `y_top_gt` (v < y_top_gt), gradient musí tlačit v směrem dolů (+y)."""
    v_over = torch.linspace(48.0, 320.0, 64, requires_grad=True)
    z = torch.full((64,), 1.4, dtype=torch.float32)
    ub = torch.zeros(64, dtype=torch.bool)
    ub[:16] = True

    loss_over = crown_top_seating_loss(v_over, z, y_top_gt=63.0, h_px_j=300.0, top_cropped=False, upper_body_mask=ub)
    assert float(loss_over.item()) > 5.0
    loss_over.backward()
    assert v_over.grad is not None
    # Záporný gradient dL/dv < 0 znamená, že gradient descent (v -= lr * grad) posune hlavu DOLŮ (+v)
    assert float(v_over.grad[0].item()) < -0.1

    v_seated = torch.linspace(64.0, 320.0, 64)
    loss_seated = crown_top_seating_loss(v_seated, z, y_top_gt=63.0, h_px_j=300.0, top_cropped=False, upper_body_mask=ub)
    assert float(loss_seated.item()) == pytest.approx(0.0, abs=1e-4)


def test_predict_clip_defaults_to_uniform_scale_only() -> None:
    """Výchozí `predict_clip` zachová jednotkové `bone_vec == 1` a `girth_vec == 1` (žádná neuniformní deformace meshe)."""
    kin = Kin(device="cpu")
    model = build_model().eval()
    T, K = 6, len(kin.kp_names)
    kp2d = np.full((T, K, 2), 320.0, dtype=np.float32)
    sc = np.full((T, K), 0.85, dtype=np.float32)
    f = np.full(T, 600.0, dtype=np.float32)
    cx = np.full(T, 320.0, dtype=np.float32)
    cy = np.full(T, 180.0, dtype=np.float32)

    mc = predict_clip(kp2d, sc, f, cx, cy, model, kin=kin, refine_steps=4)
    fs = mc.meta["fitnet_shape"]
    assert np.allclose(fs["bone_vec"], 1.0, atol=1e-6)
    assert np.allclose(fs["girth_vec"], 1.0, atol=1e-6)


def test_neck_clavicle_preserve_loss_penalizes_turtle_neck_and_shrug() -> None:
    """Protisměrné S-prohnutí krku (`cervical_flexion > 0, atlanto_nod < 0`) a krčení ramen mají kladný postih."""
    kin = Kin(device="cpu")
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    q_neutral = torch.zeros((4, len(kin.t.dofs)), dtype=torch.float32)
    assert float(neck_clavicle_preserve_loss(q_neutral, kin).item()) == pytest.approx(0.0, abs=1e-6)

    q_turtle = q_neutral.clone()
    q_turtle[:, dix["cervical_flexion"]] = np.radians(16.0)
    q_turtle[:, dix["atlanto_nod"]] = np.radians(-12.0)
    assert float(neck_clavicle_preserve_loss(q_turtle, kin).item()) > 0.10

    q_shrug = q_neutral.clone()
    q_shrug[:, dix["sternoclavicular_elevation_l"]] = np.radians(18.0)
    q_shrug[:, dix["sternoclavicular_protraction_r"]] = np.radians(18.0)
    assert float(neck_clavicle_preserve_loss(q_shrug, kin).item()) > 0.15


def test_hair_neck_zone_mask_covers_head_and_neck() -> None:
    """Maska vlasové zóny pokrývá vrcholy hlavy a krku, ale ne dolní končetiny."""
    rig_p = _find_coarse_rig()
    if rig_p is None:
        pytest.skip("body rig není k dispozici")
    m = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    hz = hair_neck_zone_mask(m, torch.device("cpu"))
    dom = m.dom
    assert bool(hz[dom == m.seg_names.index("neck")].all())
    assert bool(hz[dom == m.seg_names.index("head")].all())
    assert not bool(hz[dom == m.seg_names.index("shank_l")].any())
