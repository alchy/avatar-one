"""Unit & structural tests for `sdk/fit/spacetime_stages/` and `sdk/fit/texture/body_bake_stages/` split."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"


def test_spacetime_and_body_bake_line_limits() -> None:
    """Ověří limity řádků fasád (`<= 80`) i všech podmodulů ve `spacetime_stages/` a `body_bake_stages/` (`<= 550`)."""
    spacetime_facade = PKG_ROOT / "sdk" / "fit" / "spacetime.py"
    body_bake_facade = PKG_ROOT / "sdk" / "fit" / "texture" / "body_bake.py"
    spacetime_dir = PKG_ROOT / "sdk" / "fit" / "spacetime_stages"
    body_bake_dir = PKG_ROOT / "sdk" / "fit" / "texture" / "body_bake_stages"

    assert spacetime_dir.is_dir()
    assert body_bake_dir.is_dir()

    st_lines = len(spacetime_facade.read_text(encoding="utf-8").splitlines())
    bb_lines = len(body_bake_facade.read_text(encoding="utf-8").splitlines())
    assert st_lines <= 80, f"spacetime.py má {st_lines} řádků (limit 80)"
    assert bb_lines <= 80, f"body_bake.py má {bb_lines} řádků (limit 80)"

    st_files = sorted(spacetime_dir.rglob("*.py"))
    bb_files = sorted(body_bake_dir.rglob("*.py"))
    assert len(st_files) >= 4
    assert len(bb_files) >= 4

    for fp in st_files:
        n = len(fp.read_text(encoding="utf-8").splitlines())
        assert n <= 520 <= 550, f"{fp.relative_to(PKG_ROOT)} má {n} řádků (limit 520)"

    for fp in bb_files:
        n = len(fp.read_text(encoding="utf-8").splitlines())
        assert n <= 480 <= 550, f"{fp.relative_to(PKG_ROOT)} má {n} řádků (limit 480)"


def test_spacetime_reexports_identity() -> None:
    """Ověří `is` identitu všech veřejných i `_`-prefixovaných symbolů re-exportovaných ze `sdk.fit.spacetime`."""
    import avatar_one.sdk.body.kinematic_model as body_km
    import avatar_one.sdk.fit as fit_pkg
    import avatar_one.sdk.fit.spacetime as st
    import avatar_one.sdk.fit.spacetime_stages.priors as st_priors
    import avatar_one.sdk.fit.spacetime_stages.residuals as st_res
    import avatar_one.sdk.fit.spacetime_stages.solver as st_solver
    import avatar_one.sdk.fit.spacetime_stages.viterbi as st_vit

    for sym in (
        "KinematicModel",
        "_mat_to_rotvec_batch",
        "_rodrigues_batch",
        "_rotvec_to_mat_batch",
        "_so3_left_update",
    ):
        assert getattr(st, sym) is getattr(body_km, sym), f"Nesedí {sym}"

    for sym in (
        "FrameSDF",
        "MocapPrior",
        "SpaceTimeConfig",
        "_anatomy_residuals_and_jac",
        "_huber_weights",
        "_sample_flow",
        "_seg_closest_points",
        "capsule_rim_points",
        "compute_optical_flow",
        "project_with_jacobian",
    ):
        assert getattr(st, sym) is getattr(st_priors, sym), f"Nesedí {sym}"

    for sym in (
        "LEG_NAMES",
        "PROP_GROUPS",
        "_mirror_arm_pose",
        "_scales_to_template_dict",
        "_swap_leg_kp",
        "optimize_clip_proportions",
        "viterbi_disambiguate",
    ):
        assert getattr(st, sym) is getattr(st_vit, sym), f"Nesedí {sym}"

    assert st.ResidualContext is st_res.ResidualContext
    assert st.assemble_normal_equations is st_res.assemble_normal_equations
    assert st.build_sparse_H is st_solver.build_sparse_H
    assert st.solve_spacetime is st_solver.solve_spacetime
    assert fit_pkg.solve_spacetime is st_solver.solve_spacetime
    assert fit_pkg.SpaceTimeConfig is st_priors.SpaceTimeConfig
    assert fit_pkg.MocapPrior is st_priors.MocapPrior


def test_body_bake_reexports_and_monkeypatch_forwarding(monkeypatch, tmp_path: pathlib.Path) -> None:
    """Ověří `is` identitu symbolů `body_bake` i propagaci `monkeypatch.setattr` na `_load_full_rig_and_uv`."""
    import avatar_one.sdk.fit.texture.body_bake as bb
    import avatar_one.sdk.fit.texture.body_bake_stages.baker as bb_baker
    import avatar_one.sdk.fit.texture.body_bake_stages.preview_export as bb_export
    import avatar_one.sdk.fit.texture.body_bake_stages.sequence_render as bb_render
    import avatar_one.sdk.fit.texture.body_bake_stages.uv_atlas as bb_uv
    import avatar_one.sdk.head.ithm as head_ithm
    import avatar_one.sdk.head.rig_uv as head_rig_uv

    assert bb._load_full_rig_and_uv is head_rig_uv.load_full_rig_and_uv
    assert bb.match_head_skin_to_body is head_ithm.match_head_skin_to_body
    assert bb.write_ithm_v1 is head_ithm.write_ithm_v1
    assert bb.BodyBakeResult is bb_baker.BodyBakeResult
    assert bb.bake_body_texture is bb_baker.bake_body_texture
    assert bb.render_textured_dqs_sequence is bb_render.render_textured_dqs_sequence
    assert bb.export_preview_mesh_bin is bb_export.export_preview_mesh_bin

    for sym in (
        "_aces_tonemap",
        "_delight_bgr_sh1",
        "_pull_push_fill",
        "_rasterize_uv_atlas",
        "_render_zbuffer_camera",
        "generate_body_bump_map",
    ):
        assert getattr(bb, sym) is getattr(bb_uv, sym), f"Nesedí {sym}"

    # Monkeypatching `body_bake._load_full_rig_and_uv` must intercept calls inside stage modules!
    calls: list[str] = []
    v_quad = np.array(
        [[-0.2, 0.2, 0.0], [0.2, 0.2, 0.0], [0.2, 1.2, 0.0], [-0.2, 1.2, 0.0]],
        dtype=np.float32,
    )
    t_v = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    t_uv = np.array(
        [[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9]]],
        dtype=np.float32,
    )

    class _FakeKin:
        def fk(self, rr, rp, q, H, bone=None):
            T_n = len(q)
            R = torch.eye(3, dtype=torch.float32)[None, None].expand(T_n, 1, 3, 3)
            P = torch.zeros((T_n, 1, 3), dtype=torch.float32)
            return R, P, None

    class _FakeMesh:
        seg_names = ["pelvis"]
        k = _FakeKin()

        def vertices(self, rr, rp, q, H, bone=None, girth=None):
            v_b = torch.tensor(v_quad, dtype=torch.float32)[None].expand(len(q), -1, -1)
            return v_b + rp[:, None, :]

    def _fake_loader(p):
        calls.append(str(p))
        return _FakeMesh(), t_v, t_uv

    monkeypatch.setattr("avatar_one.sdk.fit.texture.body_bake._load_full_rig_and_uv", _fake_loader)

    clip = MotionClip(
        frames=np.array([0], dtype=np.int32),
        fps=25.0,
        q=np.zeros((1, 40), dtype=np.float32),
        root_pos=np.array([[0.0, 0.0, 2.5]], dtype=np.float32),
        root_rot=np.array([[0.0, np.pi, 0.0]], dtype=np.float32),
    )
    cam = Camera(width=128, height=128, f=160.0, cx=64.0, cy=64.0)
    frame = np.full((128, 128, 3), (80, 140, 190), dtype=np.uint8)

    res = bb.bake_body_texture("fake_rig.npz", clip, [cam], [frame], resolution=64, n_views=1)
    assert res.texture_bgr.shape == (64, 64, 3)
    paths = bb.render_textured_dqs_sequence("fake_rig.npz", res.texture_bgr, clip, tmp_path / "seq", width=96, height=96)
    assert len(paths) == 1
    meta = bb.export_preview_mesh_bin("fake_rig.npz", clip, tmp_path / "preview.bin")
    assert meta["format"] == "ithaca-mesh/1"
    assert len(calls) == 3
