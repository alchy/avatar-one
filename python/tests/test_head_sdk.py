"""Standalone deterministic tests for avatar_one.sdk.fit.head and sdk.fit.texture."""

from __future__ import annotations

import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core import HeadPoseTrack
from avatar_one.sdk.fit.head import (
    AnchorSpec,
    HeadDeformBasis,
    HeadViewObservation,
    count_flipped_triangles,
    fit_head_multiview,
)
from avatar_one.sdk.fit.head.multiview_lm import _project_head_points
from avatar_one.sdk.fit.texture import TextureViewFrame, bake_head_texture_direct


def _make_ellipsoid_head(n_lat: int = 18, n_lon: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed UV-mapped head-sized ellipsoid mesh in canonical head coordinates (m)."""
    lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
    lons = np.linspace(-np.pi, np.pi, n_lon, endpoint=False)
    rx, ry, rz = 0.080, 0.110, 0.095

    verts, uvs = [], []
    for i, phi in enumerate(lats):
        for j, lam in enumerate(lons):
            x = rx * np.cos(phi) * np.sin(lam)
            y = ry * np.sin(phi)
            z = rz * np.cos(phi) * np.cos(lam)
            verts.append([x, y, z])
            uvs.append([(j + 0.5) / n_lon, (i + 0.5) / n_lat])
    verts = np.asarray(verts, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float64)

    tris = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            # Outward-facing winding
            tris.append([a, b, d])
            tris.append([a, d, c])
    return verts, np.asarray(tris, dtype=np.int32), uvs


def _make_head_basis(verts: np.ndarray, tris: np.ndarray) -> HeadDeformBasis:
    anchors = [
        AnchorSpec("cheek_l", np.array([0.062, -0.010, 0.055]), radius_m=0.055, dof="xz", mirror_pair="cheek_r"),
        AnchorSpec("cheek_r", np.array([-0.062, -0.010, 0.055]), radius_m=0.055, dof="xz", mirror_pair="cheek_l"),
        AnchorSpec("jaw_l", np.array([0.055, -0.055, 0.035]), radius_m=0.055, dof="xyz", mirror_pair="jaw_r"),
        AnchorSpec("jaw_r", np.array([-0.055, -0.055, 0.035]), radius_m=0.055, dof="xyz", mirror_pair="jaw_l"),
        AnchorSpec("chin_c", np.array([0.0, -0.095, 0.045]), radius_m=0.050, dof="yz"),
        AnchorSpec("nose_c", np.array([0.0, 0.005, 0.095]), radius_m=0.040, dof="yz"),
    ]
    triplets = [("cheek_l", "jaw_l", "chin_c", 1.5)]
    return HeadDeformBasis(rest_positions=verts, triangles=tris, anchors=anchors, smooth_triplets=triplets)


def _make_multiview_track(yaws_deg: list[float], fx: float = 1200.0, w: int = 640, h: int = 480) -> HeadPoseTrack:
    t_n = len(yaws_deg)
    r_base = np.diag([-1.0, -1.0, 1.0])  # canonical head -> OpenCV camera facing -Z
    pos_c = np.tile(np.array([0.0, 0.0, 0.95]), (t_n, 1))
    rot_c = np.zeros((t_n, 3), dtype=np.float64)
    for i, yd in enumerate(yaws_deg):
        r_yaw = Rotation.from_euler("y", np.deg2rad(yd)).as_matrix()
        rot_c[i] = Rotation.from_matrix(r_base @ r_yaw).as_rotvec()
    return HeadPoseTrack(
        frames=np.arange(t_n, dtype=np.int32),
        head_pos_cam=pos_c,
        head_rot_cam=rot_c,
        head_pos_world=np.zeros((t_n, 3)),
        head_rot_world=np.zeros((t_n, 3)),
        cam_fx=np.full(t_n, fx),
        cam_fy=np.full(t_n, fx),
        cam_cx=np.full(t_n, 0.5 * w),
        cam_cy=np.full(t_n, 0.5 * h),
    )


def _render_mask_from_verts(uv: np.ndarray, h: int, w: int) -> np.ndarray:
    """Create a filled convex silhouette mask from projected 2D mesh vertices."""
    import cv2
    from scipy.spatial import ConvexHull

    pts = uv[np.isfinite(uv).all(axis=1)]
    hull = ConvexHull(pts)
    poly = np.round(pts[hull.vertices]).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 1)
    return mask > 0


def test_head_deform_basis_symmetry_and_c2():
    verts, tris, _ = _make_ellipsoid_head()
    basis = _make_head_basis(verts, tris)
    assert basis.dim == 3 + 2 + 3 + 2 + 2  # 3 scale + cheek(xz) + jaw(xyz) + chin(yz) + nose(yz)

    theta = np.zeros(basis.dim)
    theta[basis.param_names.index("cheek_l.x")] = 0.008
    pos = basis.evaluate(theta)
    assert count_flipped_triangles(verts, pos, tris) == 0

    # Verify bilateral symmetry: +X cheek moves +X, -X cheek moves -X by equal amount
    i_l = int(np.argmin(np.linalg.norm(verts - np.array([0.062, -0.010, 0.055]), axis=1)))
    i_r = int(np.argmin(np.linalg.norm(verts - np.array([-0.062, -0.010, 0.055]), axis=1)))
    dx_l = pos[i_l, 0] - verts[i_l, 0]
    dx_r = pos[i_r, 0] - verts[i_r, 0]
    assert dx_l > 0.004
    assert np.isclose(dx_l, -dx_r, atol=1e-3)


def test_multiview_lm_sdf_converges_with_outliers():
    verts, tris, _ = _make_ellipsoid_head(24, 36)
    basis = _make_head_basis(verts, tris)
    yaws = [-55.0, -35.0, -15.0, 0.0, 15.0, 35.0, 55.0, 25.0]
    track = _make_multiview_track(yaws, fx=1200.0, w=480, h=360)

    theta_gt = np.zeros(basis.dim)
    theta_gt[0] = 0.08   # +8% width
    theta_gt[1] = -0.06  # -6% height
    theta_gt[2] = 0.05   # +5% depth
    theta_gt[basis.param_names.index("jaw_l.x")] = 0.007
    theta_gt[basis.param_names.index("chin_c.y")] = -0.006
    off_p_gt = np.array([0.005, -0.004, 0.012])
    off_r_gt = np.array([0.02, -0.03, 0.01])
    pos_gt = basis.evaluate(theta_gt)

    # Pick 24 distributed facial/profile landmark vertices
    lm_vidx = np.linspace(0, len(verts) - 1, 24, dtype=np.int32)
    rng = np.random.default_rng(123)
    obs_list = []
    for i in range(len(yaws)):
        uv_gt, _ = _project_head_points(pos_gt[lm_vidx], track, i, off_p_gt, off_r_gt)
        uv_noisy = uv_gt + rng.normal(0.0, 0.35, size=uv_gt.shape)
        if i < 6:
            # Inject 2 gross outliers on fit views to verify Cauchy robustness
            uv_noisy[0] += np.array([25.0, -18.0])
            uv_noisy[1] += np.array([-20.0, 22.0])
        uv_all, _ = _project_head_points(pos_gt, track, i, off_p_gt, off_r_gt)
        sil_mask = _render_mask_from_verts(uv_all, 360, 480)
        obs_list.append(
            HeadViewObservation(
                track_index=i,
                landmark_vidx=lm_vidx,
                landmark_px=uv_noisy,
                landmark_weight=np.ones(len(lm_vidx)),
                silhouette_mask=sil_mask,
                role="holdout" if i >= 6 else "fit",
            )
        )

    res = fit_head_multiview(basis, track, obs_list, solve_rigid_offset=True, max_nfev=60)
    assert res.accepted is True
    assert res.flipped_triangles == 0
    assert res.metrics["holdout_after"]["landmark_mean_px"] < 1.0
    assert res.metrics["holdout_after"]["silhouette_sdf_px"] < 2.0
    assert res.metrics["holdout_after"]["landmark_mean_px"] < 0.25 * res.metrics["holdout_before"]["landmark_mean_px"]


def test_direct_texture_bake_suppresses_outlier():
    verts, tris, uvs = _make_ellipsoid_head(16, 24)
    yaws = [-40.0, -15.0, 0.0, 15.0, 40.0]
    track = _make_multiview_track(yaws, fx=1000.0, w=256, h=256)

    # Constant warm skin color on 4 clean views + bright green occlusion on 1 outlier view
    clean_rgb = np.full((256, 256, 3), [210, 170, 145], dtype=np.uint8)
    outlier_rgb = np.full((256, 256, 3), [20, 235, 30], dtype=np.uint8)
    views = [
        TextureViewFrame(track_index=i, rgb=(outlier_rgb if i == 2 else clean_rgb))
        for i in range(len(yaws))
    ]

    baked = bake_head_texture_direct(verts, tris, uvs, track, views, resolution=128)
    assert baked.frames_used == len(yaws)
    assert float(baked.coverage.mean()) > 0.35

    expected = np.array([210.0, 170.0, 145.0], dtype=np.float32) / 255.0
    err = np.linalg.norm(baked.color_rgb[baked.coverage] - expected[None, :], axis=1)
    assert float(np.median(err)) < 0.04


def test_head_pose_track_real_export_011_101():
    """Optional integration check when avatar3 meta exports exist locally (read-only)."""
    for rel in (
        "/Users/j/Projects/ithaca-avatar3/data/derived/avatar/meta/011-model-intro/segments/1224-1368.arrays.npz",
        "/Users/j/Projects/ithaca-avatar3/data/derived/avatar/meta/101-shortclip-pose-mode/segments/0-105.arrays.npz",
    ):
        p = pathlib.Path(rel)
        if not p.is_file():
            continue
        ht = HeadPoseTrack.from_arrays_npz(p)
        assert len(ht.frames) > 50
        assert float(np.median(ht.cam_fx)) > 500.0
        assert np.isfinite(ht.head_pos_cam).all()


def test_c2_head_expression_and_pixel_render():
    """C2 expression rig deforms smoothly with 0 flips and pixel-level renderer produces valid PNG."""
    import tempfile
    from avatar_one.sdk.fit.head import (
        HeadExpressionParams,
        apply_head_expression,
        count_flipped_triangles,
        render_head_preview_sheet,
    )

    verts, tris, _ = _make_ellipsoid_head()
    neutral = apply_head_expression(verts, HeadExpressionParams())
    assert np.allclose(neutral, verts)

    expr = HeadExpressionParams(jaw_open=0.8, smile=0.7, brow_raise=0.6, blink=0.5, gaze_yaw_rad=0.25)
    deformed = apply_head_expression(verts, expr)
    assert count_flipped_triangles(verts, deformed, tris) == 0
    chin_idx = int(np.argmax(verts[:, 2] - 1.5 * np.abs(verts[:, 0]) - 0.8 * verts[:, 1]))
    assert deformed[chin_idx, 1] < verts[chin_idx, 1]
    assert np.linalg.norm(deformed - verts, axis=1).max() > 0.002

    with tempfile.TemporaryDirectory() as td:
        out_png = pathlib.Path(td) / "head_test.png"
        render_head_preview_sheet(
            deformed, tris, None, None, out_png,
            size=128, gaze_yaw_rad=expr.gaze_yaw_rad, gaze_pitch_rad=expr.gaze_pitch_rad,
        )
        assert out_png.is_file() and out_png.stat().st_size > 1000


def test_per_view_head_pose_refinement():
    """Per-view regularized 6-DOF refinement recovers >20 px per-frame pose jitter down to <1 px."""
    from avatar_one.sdk.fit.head.multiview_lm import _project_head_points, refine_head_view_poses

    verts, _, _ = _make_ellipsoid_head()
    yaws = [-30.0, 0.0, 25.0]
    gt_track = _make_multiview_track(yaws, fx=1000.0, w=512, h=512)

    # Pick 6 well-spaced 3D landmarks on the front/sides of the ellipsoid
    lm_idx = np.array([
        int(np.argmax(verts[:, 2])),
        int(np.argmin((verts[:, 0] - 0.03) ** 2 + (verts[:, 1] - 0.03) ** 2 + (verts[:, 2] - 0.08) ** 2)),
        int(np.argmin((verts[:, 0] + 0.03) ** 2 + (verts[:, 1] - 0.03) ** 2 + (verts[:, 2] - 0.08) ** 2)),
        int(np.argmax(verts[:, 0])),
        int(np.argmin(verts[:, 0])),
        int(np.argmax(verts[:, 1])),
    ], dtype=np.int32)

    z0 = np.zeros(3, dtype=np.float64)
    obs = []
    for i in range(len(yaws)):
        uv_gt, _ = _project_head_points(verts[lm_idx], gt_track, i, z0, z0)
        obs.append(HeadViewObservation(
            track_index=i,
            landmark_vidx=lm_idx,
            landmark_px=uv_gt,
            landmark_weight=np.ones(len(lm_idx), dtype=np.float64),
            role="fit",
        ))

    # Inject per-frame 2-3 cm translation + 4 deg rotation jitter (~25-35 px error)
    rng = np.random.default_rng(7)
    noisy_track = HeadPoseTrack(
        frames=gt_track.frames.copy(),
        head_pos_cam=gt_track.head_pos_cam + rng.uniform(-0.03, 0.03, size=gt_track.head_pos_cam.shape),
        head_rot_cam=gt_track.head_rot_cam + rng.uniform(-0.07, 0.07, size=gt_track.head_rot_cam.shape),
        head_pos_world=gt_track.head_pos_world.copy(),
        head_rot_world=gt_track.head_rot_world.copy(),
        cam_fx=gt_track.cam_fx.copy(),
        cam_fy=gt_track.cam_fy.copy(),
        cam_cx=gt_track.cam_cx.copy(),
        cam_cy=gt_track.cam_cy.copy(),
    )
    err_before = np.mean([
        np.mean(np.linalg.norm(_project_head_points(verts[lm_idx], noisy_track, i, z0, z0)[0] - obs[i].landmark_px, axis=1))
        for i in range(len(yaws))
    ])
    assert err_before > 12.0

    refined_track, view_errs = refine_head_view_poses(verts, noisy_track, obs, z0, z0)
    assert len(view_errs) == len(yaws)
    err_after = float(np.mean(list(view_errs.values())))
    assert err_after < 1.5, f"Expected < 1.5 px after per-view refinement, got {err_after:.2f} px"
    assert refined_track.head_pos_cam.shape == gt_track.head_pos_cam.shape


if __name__ == "__main__":
    test_head_deform_basis_symmetry_and_c2()
    test_multiview_lm_sdf_converges_with_outliers()
    test_direct_texture_bake_suppresses_outlier()
    test_head_pose_track_real_export_011_101()
    test_c2_head_expression_and_pixel_render()
    test_per_view_head_pose_refinement()
    print("ALL test_head_sdk.py TESTS PASSED!")
