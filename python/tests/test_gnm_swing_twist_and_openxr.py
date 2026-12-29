"""Unit tests for GNM-inspired procedural limb swing-twist skinning and OpenXR 68 / ARKit 52 expression mappers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from avatar_one.sdk.body import (
    DEFAULT_LIMB_TWIST_PAIRS,
    Mesh,
    SwingTwistRig,
    build_swing_twist_rig,
    compute_limb_twists,
    extract_axial_twist,
    rotvec_to_R,
    swing_twist_dqs,
)
import avatar_one.sdk.head.expression as head_expr
import avatar_one.sdk.head.openxr_expr as oxr_expr
from avatar_one.sdk.head.expression import (
    ARKIT_52_NAMES,
    OPENXR_FB_FACE2_NAMES,
    FaceExpressionState,
    HeadExpressionParams,
    arkit52_to_face_state,
    face_state_to_arkit52,
    face_state_to_openxr68,
    openxr68_to_face_state,
)


def _load_canonical_mesh() -> Mesh:
    mesh = Mesh.default(coarse=True, device="cpu")
    assert mesh is not None, "Expected canonical body rig (default_body_rig.npz) to exist"
    return mesh


def test_extract_axial_twist_exact_and_differentiable() -> None:
    """Swing-twist extractor recovers exact signed twist angle and clean autograd gradients."""
    axis = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32)
    cases = [
        (0.0, [1.0, 0.0, 0.0], 0.0),
        (120.0, [-1.0, 0.0, 0.0], 0.0),
        (0.0, [1.0, 0.0, 0.0], 150.0),
        (140.0, [-1.0, 0.0, 0.0], 155.0),
        (85.0, [0.6, 0.0, 0.8], -120.0),
        (165.0, [0.0, 0.0, 1.0], 170.0),
    ]
    for sw_deg, sw_ax, tw_deg in cases:
        sw = torch.tensor(math.radians(sw_deg), dtype=torch.float32, requires_grad=True)
        tw = torch.tensor(math.radians(tw_deg), dtype=torch.float32, requires_grad=True)
        R_sw = rotvec_to_R(torch.tensor(sw_ax, dtype=torch.float32) * sw)
        R_tw = rotvec_to_R(axis * tw)
        # Both R_swing @ R_twist and R_twist @ R_swing yield identical twist angle around axis.
        for M in (R_sw @ R_tw, R_tw @ R_sw):
            out = extract_axial_twist(M, axis)
            assert abs(float(out.detach()) - math.radians(tw_deg)) < 1e-4
        sw.grad = None
        tw.grad = None
        out = extract_axial_twist(R_sw @ R_tw, axis)
        out.backward()
        assert torch.isfinite(tw.grad) and abs(float(tw.grad) - 1.0) < 1e-4
        assert torch.isfinite(sw.grad) and abs(float(sw.grad)) < 1e-4


def test_swing_twist_rig_invariants_and_rest_pure_bend_exact() -> None:
    """Rest pose and pure bending match standard DQS (< 1e-6 m), with exact partition of unity and scale invariance."""
    mesh = _load_canonical_mesh()
    rig = mesh.swing_twist_rig()
    assert isinstance(rig, SwingTwistRig)
    assert len(rig.limb_names) == len(DEFAULT_LIMB_TWIST_PAIRS) == 8
    assert float(rig.axial_u.min()) >= 0.0 and float(rig.axial_u.max()) <= 1.0
    assert float((rig.W_ext.sum(dim=1) - mesh.W.sum(dim=1)).abs().max()) < 1e-6

    # Batched non-trivial root rotation, translation, and uniform scale H != h0
    root_R = rotvec_to_R(torch.tensor([[0.0, 0.7, 0.0], [0.2, -1.1, 0.15]], dtype=torch.float32))
    root_p = torch.tensor([[0.3, 0.05, -0.4], [-0.2, 0.1, 0.5]], dtype=torch.float32)
    H = torch.tensor([mesh.h0, 1.85], dtype=torch.float32)
    q_rest = mesh.q_rest[None].expand(2, -1)

    V_dqs_rest = mesh.vertices(root_R, root_p, q_rest, H, swing_twist=False)
    V_st_rest = mesh.vertices(root_R, root_p, q_rest, H, swing_twist=True)
    assert float((V_st_rest - V_dqs_rest).abs().max()) < 1e-6

    # Pure single-axis bending: elbow flexion 120 deg + knee flexion 120 deg (zero axial twist)
    dix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    q_bend = q_rest.clone()
    q_bend[:, dix["elbow_flexion_l"]] = math.radians(120.0)
    q_bend[:, dix["knee_flexion_r"]] = math.radians(120.0)
    V_dqs_bend = mesh.vertices(root_R, root_p, q_bend, H, swing_twist=False)
    V_st_bend = mesh.vertices(root_R, root_p, q_bend, H, swing_twist=True)
    assert float((V_st_bend - V_dqs_bend).abs().max()) < 1e-6

    # Canonical bone lengths from FK remain 100% unchanged regardless of swing_twist
    _, P_rest, _ = mesh.k.fk(root_R[:1], root_p[:1], q_rest[:1], H[:1])
    _, P_bend, _ = mesh.k.fk(root_R[:1], root_p[:1], q_bend[:1], H[:1])
    for seg_nm, child_nm in DEFAULT_LIMB_TWIST_PAIRS:
        si, ci = mesh.seg_names.index(seg_nm), mesh.seg_names.index(child_nm)
        L0 = float((P_rest[0, ci] - P_rest[0, si]).norm())
        L1 = float((P_bend[0, ci] - P_bend[0, si]).norm())
        assert abs(L1 - L0) < 1e-6


def test_swing_twist_reduces_candy_wrapper_distortion_on_canonical_limbs() -> None:
    """Forearm pronation, shoulder rotation, and hip rotation show major reduction in peak triangle shear."""
    mesh = _load_canonical_mesh()
    dix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    zero = torch.zeros(1, 3, dtype=torch.float32)
    H = torch.tensor([mesh.h0], dtype=torch.float32)
    T = mesh.T

    for dof_name, angle_deg, seg_nm in (
        ("elbow_pronation_l", 150.0, "forearm_l"),
        ("shoulder_int_rotation_l", 70.0, "upperarm_l"),
        ("hip_int_rotation_l", 45.0, "thigh_l"),
    ):
        q = mesh.q_rest.clone()
        q[dix[dof_name]] = math.radians(angle_deg)
        V_dqs = mesh.vertices(eye, zero, q[None], H, swing_twist=False)[0]
        V_st = mesh.vertices(eye, zero, q[None], H, swing_twist=True)[0]

        si = mesh.seg_names.index(seg_nm)
        tri_mask = (mesh.dom[T] == si).any(dim=1)
        e0 = (mesh.V0[T[tri_mask, 1]] - mesh.V0[T[tri_mask, 0]]).norm(dim=-1).clamp(min=1e-6)
        r_dqs = (V_dqs[T[tri_mask, 1]] - V_dqs[T[tri_mask, 0]]).norm(dim=-1) / e0
        r_st = (V_st[T[tri_mask, 1]] - V_st[T[tri_mask, 0]]).norm(dim=-1) / e0

        assert float(r_st.max()) < float(r_dqs.max()) - 0.30
        assert float(r_st.min()) > float(r_dqs.min()) + 0.10

    # Smoothstep falloff also builds cleanly and matches rest pose
    rig_sm = mesh.swing_twist_rig(falloff="smoothstep")
    R0, P0, _ = mesh.k.fk(eye, zero, mesh.q_rest[None], H)
    Rg = R0 @ R0.transpose(-1, -2)
    tg = P0 - (Rg @ P0[..., None])[..., 0]
    V_sm_rest = swing_twist_dqs(mesh.V0[None], rig_sm, Rg, tg, P0)
    assert float((V_sm_rest - mesh.vertices(eye, zero, mesh.q_rest[None], H))[0].abs().max()) < 1e-6


def test_swing_twist_distal_child_twist_and_autograd() -> None:
    """Supports both proximal and distal child twist (plus alias names) with finite autograd gradients."""
    mesh = _load_canonical_mesh()
    dix = {d.name: i for i, d in enumerate(mesh.k.t.dofs)}
    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    zero = torch.zeros(1, 3, dtype=torch.float32)
    H = torch.tensor([mesh.h0], dtype=torch.float32)

    for is_twisted in (False, True):
        q = mesh.q_rest.clone()
        if is_twisted:
            q[dix["elbow_pronation_l"]] = math.radians(120.0)
            q[dix["hip_int_rotation_r"]] = math.radians(35.0)
        q = q[None].detach().requires_grad_(True)
        V = mesh.vertices(eye, zero, q, H, swing_twist=True)
        loss = (V ** 2).mean()
        loss.backward()
        assert q.grad is not None and bool(torch.isfinite(q.grad).all())
        assert float(q.grad[0, dix["elbow_pronation_l"]].abs()) > 1e-6

    # Synthetic 3-ring limb checking distal hand twist distribution + alias (`upper_arm_l`)
    seg_names = ["upper_arm_l", "forearm_l", "hand_l"]
    parent = [-1, 0, 1]
    P0 = torch.tensor([[0.0, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, -0.6, 0.0]], dtype=torch.float32)
    # 3 vertices along forearm at u = 0.0, 0.5, 1.0 offset by radius r = 0.05 along +X
    V0 = torch.tensor([[0.05, -0.30, 0.0], [0.05, -0.45, 0.0], [0.05, -0.60, 0.0]], dtype=torch.float32)
    W = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    rig = build_swing_twist_rig(V0, W, P0, seg_names, parent)
    assert rig.limb_names == ("upper_arm_l", "forearm_l")
    # Apply 90 deg twist on hand_l around forearm axis [0, -1, 0] (leaving forearm_l unrotated)
    R_hand = rotvec_to_R(torch.tensor([0.0, -1.0, 0.0]) * math.radians(90.0))
    Rg = torch.stack([torch.eye(3), torch.eye(3), R_hand], dim=0).unsqueeze(0)
    tg = torch.zeros(1, 3, 3)
    tau_self, tau_child = compute_limb_twists(rig, Rg)
    assert abs(float(tau_self[0, 1])) < 1e-5
    assert abs(float(tau_child[0, 1]) - math.radians(90.0)) < 1e-5
    Vp = swing_twist_dqs(V0[None], rig, Rg, tg, P0[None])[0]
    # Check smooth angle progression: u=0 -> 0 deg, u=0.5 -> 45 deg, u=1.0 -> 90 deg (radius preserved!)
    angles_deg = [math.degrees(math.atan2(float(Vp[i, 2]), float(Vp[i, 0]))) for i in range(3)]
    assert abs(angles_deg[0] - 0.0) < 1e-3
    assert abs(angles_deg[1] - 45.0) < 1e-2
    assert abs(angles_deg[2] - 90.0) < 1e-3
    radii = [math.hypot(float(Vp[i, 0]), float(Vp[i, 2])) for i in range(3)]
    assert all(abs(r - 0.05) < 1e-4 for r in radii)


def test_openxr68_and_arkit52_canonical_schemas_and_reexports() -> None:
    """Canonical tuple lengths, uniqueness, standard indices, and expression.py re-export identity."""
    assert len(OPENXR_FB_FACE2_NAMES) == 68
    assert len(set(OPENXR_FB_FACE2_NAMES)) == 68
    assert OPENXR_FB_FACE2_NAMES[12] == "eyes_closed_l"
    assert OPENXR_FB_FACE2_NAMES[13] == "eyes_closed_r"
    assert OPENXR_FB_FACE2_NAMES[24] == "jaw_drop"
    assert OPENXR_FB_FACE2_NAMES[63] == "tongue_out"
    assert OPENXR_FB_FACE2_NAMES[67] == "tongue_down"

    assert len(ARKIT_52_NAMES) == 52
    assert len(set(ARKIT_52_NAMES)) == 52
    for key in ("jawOpen", "mouthSmileLeft", "eyeBlinkRight", "browInnerUp", "cheekPuff", "tongueOut"):
        assert key in ARKIT_52_NAMES

    # Exact identity re-exports from sdk/head/expression.py
    assert head_expr.OPENXR_FB_FACE2_NAMES is oxr_expr.OPENXR_FB_FACE2_NAMES
    assert head_expr.ARKIT_52_NAMES is oxr_expr.ARKIT_52_NAMES
    assert head_expr.FaceExpressionState is oxr_expr.FaceExpressionState
    assert head_expr.face_state_to_openxr68 is oxr_expr.face_state_to_openxr68
    assert head_expr.openxr68_to_face_state is oxr_expr.openxr68_to_face_state
    assert head_expr.face_state_to_arkit52 is oxr_expr.face_state_to_arkit52
    assert head_expr.arkit52_to_face_state is oxr_expr.arkit52_to_face_state


def test_openxr68_and_arkit52_roundtrip_asymmetric_and_dict_inputs() -> None:
    """Forward and inverse mappings preserve symmetric, asymmetric, negative brow, gaze, and dict inputs."""
    # Neutral state -> all zeros
    assert np.allclose(face_state_to_openxr68(FaceExpressionState()), 0.0)
    assert np.allclose(face_state_to_arkit52(FaceExpressionState()), 0.0)

    rich = FaceExpressionState(
        jaw_open=0.65,
        smile=0.55,
        brow_raise=0.70,
        blink=0.50,
        gaze_yaw=0.36,
        gaze_pitch=-0.24,
        blink_l=0.90,
        blink_r=0.10,
        smile_l=0.80,
        smile_r=0.30,
        pucker=0.45,
        cheek_puff=0.25,
    )
    for to_fn, from_fn, n_dim, names in (
        (face_state_to_openxr68, openxr68_to_face_state, 68, OPENXR_FB_FACE2_NAMES),
        (face_state_to_arkit52, arkit52_to_face_state, 52, ARKIT_52_NAMES),
    ):
        arr = to_fn(rich)
        assert isinstance(arr, np.ndarray) and arr.shape == (n_dim,) and arr.dtype == np.float32
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0

        as_d = to_fn(rich.to_dict(), as_dict=True)
        assert isinstance(as_d, dict) and tuple(as_d.keys()) == names

        for inp in (arr, as_d):
            rec = from_fn(inp)
            assert abs(rec.jaw_open - 0.65) < 1e-5
            assert abs(rec.smile_l - 0.80) < 1e-5 and abs(rec.smile_r - 0.30) < 1e-5
            assert abs(rec.smile - 0.55) < 1e-5
            assert abs(rec.brow_raise - 0.70) < 1e-5
            assert abs(rec.blink_l - 0.90) < 1e-5 and abs(rec.blink_r - 0.10) < 1e-5
            assert abs(rec.blink - 0.50) < 1e-5
            assert abs(rec.gaze_yaw - 0.36) < 1e-5 and abs(rec.gaze_pitch - (-0.24)) < 1e-5
            assert abs(rec.pucker - 0.45) < 1e-5 and abs(rec.cheek_puff - 0.25) < 1e-5

    # Negative brow_raise (furrow), opposite gaze (-yaw right, +pitch up), and HeadExpressionParams input
    furrow_hp = HeadExpressionParams(
        jaw_open=0.20, smile=0.40, brow_raise=-0.80, blink=0.50, gaze_yaw_rad=-0.30, gaze_pitch_rad=0.20,
    )
    oxr_d = face_state_to_openxr68(furrow_hp, as_dict=True)
    ark_d = face_state_to_arkit52(furrow_hp, as_dict=True)
    assert oxr_d["brow_lowerer_l"] > 0.79 and oxr_d["inner_brow_raiser_l"] == 0.0
    assert oxr_d["eyes_look_right_l"] > 0.49 and oxr_d["eyes_look_up_l"] > 0.49
    assert ark_d["browDownLeft"] > 0.79 and ark_d["browInnerUp"] == 0.0
    assert ark_d["eyeLookInLeft"] > 0.49 and ark_d["eyeLookOutRight"] > 0.49 and ark_d["eyeLookUpLeft"] > 0.49

    rec_oxr = openxr68_to_face_state(oxr_d)
    rec_ark = arkit52_to_face_state(ark_d)
    for rec in (rec_oxr, rec_ark):
        assert abs(rec.brow_raise - (-0.80)) < 1e-5
        assert abs(rec.gaze_yaw - (-0.30)) < 1e-5
        assert abs(rec.gaze_pitch - 0.20) < 1e-5


def test_openxr_arkit_clipping_and_validation() -> None:
    """Out-of-bounds values clip cleanly to [0, 1] and wrong vector lengths raise ValueError."""
    extreme = {"jaw_open": 2.5, "smile": -0.4, "brow_raise": -3.0, "blink": 1.7, "gaze_yaw": 5.0, "gaze_pitch": -5.0}
    w68 = face_state_to_openxr68(extreme)
    w52 = face_state_to_arkit52(extreme)
    assert float(w68.min()) >= 0.0 and float(w68.max()) <= 1.0
    assert float(w52.min()) >= 0.0 and float(w52.max()) <= 1.0

    # Cross-format transfer OpenXR 68 -> FaceExpressionState -> ARKit 52 -> FaceExpressionState
    mid = openxr68_to_face_state(w68)
    back = arkit52_to_face_state(face_state_to_arkit52(mid))
    assert abs(back.jaw_open - 1.0) < 1e-5 and abs(back.brow_raise - (-1.0)) < 1e-5

    with pytest.raises(ValueError):
        openxr68_to_face_state(np.zeros(67, dtype=np.float32))
    with pytest.raises(ValueError):
        arkit52_to_face_state(np.zeros(51, dtype=np.float32))
