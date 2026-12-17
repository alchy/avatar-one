"""Multi-view Gauss-Newton / LM + silhouette SDF 3D head shape solver.

Uses calibrated per-frame camera intrinsics and 6-DOF head poses from
`avatar_one.sdk.core.HeadPoseTrack` (produced by spacetime/1) to jointly solve
3D head shape parameters and the rigid head-to-neck alignment across all views.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.head_bank import HeadPoseTrack
from avatar_one.sdk.fit.head.basis import HeadDeformBasis, count_flipped_triangles


@dataclass
class HeadViewObservation:
    """Single video frame observation for multi-view head shape fitting."""

    track_index: int                         # index into HeadPoseTrack arrays
    landmark_vidx: np.ndarray                # (L,) int vertex indices on head mesh
    landmark_px: np.ndarray                  # (L, 2) float 2D target pixels
    landmark_weight: np.ndarray              # (L,) float confidence in [0, 1]
    silhouette_mask: np.ndarray | None = None  # (H, W) bool foreground/head mask
    role: str = "fit"                        # "fit" or "holdout"
    landmark_pts_local: np.ndarray | None = None  # optional (L, 3) exact 3D local points (e.g. eye centers)
    _sdf: np.ndarray | None = field(default=None, init=False, repr=False)

    def sdf(self) -> np.ndarray | None:
        """Signed distance field (positive outside mask, negative inside) in pixels."""
        if self.silhouette_mask is None:
            return None
        if self._sdf is None:
            m = np.asarray(self.silhouette_mask, dtype=bool)
            d_out = distance_transform_edt(~m)
            d_in = distance_transform_edt(m)
            self._sdf = (d_out - d_in).astype(np.float64)
        return self._sdf


@dataclass
class HeadFitResult:
    """Result of multi-view 3D head shape optimization with holdout metrics."""

    theta: np.ndarray
    head_to_neck_pos: np.ndarray             # (3,) rigid translation offset in head frame (m)
    head_to_neck_rot: np.ndarray             # (3,) rigid rotvec offset in head frame (rad)
    positions: np.ndarray                    # (N, 3) fitted 3D head vertices (m)
    accepted: bool
    flipped_triangles: int
    metrics: dict
    refined_track: HeadPoseTrack | None = None
    view_errors_px: dict[int, float] | None = None


def _cauchy_squash(r: np.ndarray, scale: float) -> np.ndarray:
    """Smooth redescending Cauchy squash applied ONLY to 2D image data terms."""
    s = max(float(scale), 1e-6)
    u = r / s
    return np.sign(r) * s * np.sqrt(np.log1p(u * u))


def _bilinear_sample(grid: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinearly sample 2D float image `grid (H, W)` at `uv (K, 2)` pixel coords."""
    h, w = grid.shape
    x = np.clip(uv[:, 0], 0.0, w - 1.001)
    y = np.clip(uv[:, 1], 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)


def _project_head_points(
    pts_local: np.ndarray,
    track: HeadPoseTrack,
    t_idx: int,
    offset_pos: np.ndarray,
    offset_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project local head points (K, 3) into OpenCV pinhole pixels using HeadPoseTrack[t_idx]."""
    r_off = Rotation.from_rotvec(offset_rot).as_matrix()
    pts_aligned = pts_local @ r_off.T + offset_pos[None, :]
    r_cam = Rotation.from_rotvec(track.head_rot_cam[t_idx]).as_matrix()
    t_cam = track.head_pos_cam[t_idx]
    p_cam = pts_aligned @ r_cam.T + t_cam[None, :]
    z = np.maximum(p_cam[:, 2], 1e-4)
    u = track.cam_fx[t_idx] * p_cam[:, 0] / z + track.cam_cx[t_idx]
    v = track.cam_fy[t_idx] * p_cam[:, 1] / z + track.cam_cy[t_idx]
    return np.stack([u, v], axis=1), p_cam


def _silhouette_boundary_vertices(
    positions: np.ndarray,
    triangles: np.ndarray,
    track: HeadPoseTrack,
    t_idx: int,
    offset_pos: np.ndarray,
    offset_rot: np.ndarray,
    max_samples: int = 72,
) -> np.ndarray:
    """Find outer 2D silhouette boundary vertices via 2D ConvexHull of visible projected mesh vertices."""
    from scipy.spatial import ConvexHull

    _ = triangles
    uv, p_cam = _project_head_points(positions, track, t_idx, offset_pos, offset_rot)
    valid = (p_cam[:, 2] > 0.05) & np.isfinite(uv).all(axis=1)
    # Exclude lower neck/shoulder bust vertices from the head silhouette hull
    y_min = float(positions[:, 1].min())
    y_span = float(positions[:, 1].max() - y_min)
    if y_span > 0.27:
        valid = valid & (positions[:, 1] >= (y_min + 0.34 * y_span))
    if int(np.sum(valid)) < 4:
        return np.empty(0, dtype=np.int32)
    v_idx = np.flatnonzero(valid)
    try:
        hull = ConvexHull(uv[v_idx])
        outer_v = v_idx[hull.vertices]
    except Exception:
        return np.empty(0, dtype=np.int32)
    if len(outer_v) > int(max_samples):
        pick = np.linspace(0, len(outer_v) - 1, int(max_samples), dtype=np.int32)
        outer_v = outer_v[pick]
    return outer_v.astype(np.int32)


def _obs_landmark_points(
    positions: np.ndarray,
    obs: HeadViewObservation,
    rest_positions: np.ndarray | None = None,
) -> np.ndarray:
    """Return (L, 3) local 3D landmark positions for an observation, deformed with `positions`."""
    if obs.landmark_pts_local is not None and len(obs.landmark_pts_local) == len(obs.landmark_px):
        pts = np.asarray(obs.landmark_pts_local, dtype=np.float64)
        if rest_positions is not None and len(obs.landmark_vidx) == len(pts):
            return pts + (positions[obs.landmark_vidx] - rest_positions[obs.landmark_vidx])
        return pts
    return positions[obs.landmark_vidx]


def refine_head_view_poses(
    positions: np.ndarray,
    track: HeadPoseTrack,
    observations: list[HeadViewObservation],
    offset_pos: np.ndarray,
    offset_rot: np.ndarray,
    rot_prior: float = 10.0,
    trans_prior: float = 1.5,
    rest_positions: np.ndarray | None = None,
) -> tuple[HeadPoseTrack, dict[int, float]]:
    """Refine per-view 6-DOF head poses around HeadPoseTrack using visible 2D landmarks (fit views only)."""
    hpc_new = np.asarray(track.head_pos_cam, dtype=np.float64).copy()
    hrc_new = np.asarray(track.head_rot_cam, dtype=np.float64).copy()
    r_off = Rotation.from_rotvec(offset_rot).as_matrix()
    view_errs: dict[int, float] = {}

    for obs in observations:
        if obs.role == "holdout":
            continue
        t_idx = int(obs.track_index)
        w_raw = np.asarray(obs.landmark_weight, dtype=np.float64)
        valid = w_raw > 0.05
        if int(np.sum(valid)) < 3:
            continue
        pts_loc = _obs_landmark_points(positions, obs, rest_positions=rest_positions)[valid]
        pts_al = pts_loc @ r_off.T + offset_pos[None, :]
        det = np.asarray(obs.landmark_px, dtype=np.float64)[valid]
        w = np.sqrt(np.clip(w_raw[valid], 0.0, 1.0))[:, None]

        r0 = Rotation.from_rotvec(hrc_new[t_idx]).as_matrix()
        t0 = hpc_new[t_idx].copy()
        fx, fy = float(track.cam_fx[t_idx]), float(track.cam_fy[t_idx])
        cx, cy = float(track.cam_cx[t_idx]), float(track.cam_cy[t_idx])

        def _res(x: np.ndarray) -> np.ndarray:
            dr = Rotation.from_rotvec(x[3:]).as_matrix()
            p_cam = (pts_al @ dr.T) @ r0.T + (t0 + x[:3])[None, :]
            z = np.maximum(p_cam[:, 2], 0.12)
            uv = np.stack([fx * p_cam[:, 0] / z + cx, fy * p_cam[:, 1] / z + cy], axis=1)
            r_lm = ((uv - det) * w).reshape(-1)
            r_reg = np.concatenate([x[:3] * float(trans_prior), x[3:] * float(rot_prior)])
            return np.concatenate([r_lm, r_reg])

        sol = least_squares(_res, np.zeros(6, dtype=np.float64), method="lm", max_nfev=40)
        dr = Rotation.from_rotvec(sol.x[3:]).as_matrix()
        r_ref = r0 @ dr
        t_ref = t0 + sol.x[:3]
        hpc_new[t_idx] = t_ref
        hrc_new[t_idx] = Rotation.from_matrix(r_ref).as_rotvec()

        p_cam = pts_al @ r_ref.T + t_ref[None, :]
        z = np.maximum(p_cam[:, 2], 0.12)
        uv = np.stack([fx * p_cam[:, 0] / z + cx, fy * p_cam[:, 1] / z + cy], axis=1)
        view_errs[t_idx] = float(np.mean(np.linalg.norm(uv - det, axis=1)))

    refined = HeadPoseTrack(
        frames=track.frames.copy(),
        head_pos_cam=hpc_new,
        head_rot_cam=hrc_new,
        head_pos_world=track.head_pos_world.copy(),
        head_rot_world=track.head_rot_world.copy(),
        cam_fx=track.cam_fx.copy(),
        cam_fy=track.cam_fy.copy(),
        cam_cx=track.cam_cx.copy(),
        cam_cy=track.cam_cy.copy(),
    )
    return refined, view_errs


def _evaluate_observations(
    positions: np.ndarray,
    triangles: np.ndarray,
    track: HeadPoseTrack,
    observations: list[HeadViewObservation],
    offset_pos: np.ndarray,
    offset_rot: np.ndarray,
    rest_positions: np.ndarray | None = None,
) -> dict:
    """Measure mean 2D landmark error (px) and silhouette boundary SDF error (px)."""
    lm_errs, sdf_errs = [], []
    for obs in observations:
        if len(obs.landmark_px) > 0:
            pts_loc = _obs_landmark_points(positions, obs, rest_positions=rest_positions)
            uv, _ = _project_head_points(pts_loc, track, obs.track_index, offset_pos, offset_rot)
            w = np.asarray(obs.landmark_weight, dtype=np.float64) > 0.05
            if np.any(w):
                lm_errs.append(np.linalg.norm(uv[w] - obs.landmark_px[w], axis=1))
        sdf_img = obs.sdf()
        if sdf_img is not None:
            sil_v = _silhouette_boundary_vertices(positions, triangles, track, obs.track_index, offset_pos, offset_rot)
            if len(sil_v) > 0:
                uv_s, _ = _project_head_points(positions[sil_v], track, obs.track_index, offset_pos, offset_rot)
                sdf_errs.append(np.abs(_bilinear_sample(sdf_img, uv_s)))
    return {
        "landmark_mean_px": float(np.mean(np.concatenate(lm_errs))) if lm_errs else 0.0,
        "silhouette_sdf_px": float(np.mean(np.concatenate(sdf_errs))) if sdf_errs else 0.0,
    }


def fit_head_multiview(
    basis: HeadDeformBasis,
    track: HeadPoseTrack,
    observations: list[HeadViewObservation],
    solve_rigid_offset: bool = True,
    sdf_weight: float = 0.65,
    cauchy_px: float = 4.0,
    reg_scale: float = 2.0,
    reg_anchor: float = 35.0,
    max_nfev: int = 80,
    refine_per_view: bool = False,
) -> HeadFitResult:
    """Jointly optimize 3D head C2 shape + rigid head-to-neck offset across all multi-view frames."""
    fit_obs = [o for o in observations if o.role != "holdout"]
    holdout_obs = [o for o in observations if o.role == "holdout"]
    if not fit_obs:
        raise ValueError("fit_head_multiview requires at least one observation with role='fit'")

    p_dim = basis.dim
    n_rigid = 6 if solve_rigid_offset else 0

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = x[:p_dim]
        if solve_rigid_offset:
            return theta, x[p_dim : p_dim + 3], x[p_dim + 3 : p_dim + 6]
        return theta, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    z0 = np.zeros(3, dtype=np.float64)
    rest_pos = basis.rest_positions
    eval_before_fit = _evaluate_observations(rest_pos, basis.triangles, track, fit_obs, z0, z0, rest_positions=rest_pos)
    eval_before_ho = (
        _evaluate_observations(rest_pos, basis.triangles, track, holdout_obs, z0, z0, rest_positions=rest_pos)
        if holdout_obs else eval_before_fit
    )

    work_track = track
    view_errs: dict[int, float] | None = None
    if refine_per_view:
        work_track, view_errs = refine_head_view_poses(
            rest_pos, track, fit_obs, z0, z0, rest_positions=rest_pos
        )

    # Precompute initial silhouette boundary vertices per view (updated once mid-solve)
    sil_cache: dict[int, np.ndarray] = {}
    for idx, obs in enumerate(fit_obs):
        if obs.silhouette_mask is not None:
            sil_cache[idx] = _silhouette_boundary_vertices(
                rest_pos, basis.triangles, work_track, obs.track_index, z0, z0
            )

    cur_cauchy = [max(float(cauchy_px) * 3.0, 14.0) if refine_per_view else float(cauchy_px)]

    def residuals(x: np.ndarray) -> np.ndarray:
        theta, off_p, off_r = unpack(x)
        pos = basis.evaluate(theta)
        c_px = cur_cauchy[0]
        res = []
        for idx, obs in enumerate(fit_obs):
            if len(obs.landmark_px) > 0:
                pts_loc = _obs_landmark_points(pos, obs, rest_positions=rest_pos)
                uv, _ = _project_head_points(pts_loc, work_track, obs.track_index, off_p, off_r)
                w = np.sqrt(np.clip(obs.landmark_weight, 0.0, 1.0))[:, None]
                r_lm = ((uv - obs.landmark_px) * w).reshape(-1)
                res.append(_cauchy_squash(r_lm, scale=c_px))
            sdf_img = obs.sdf()
            if sdf_img is not None and idx in sil_cache and len(sil_cache[idx]) > 0:
                uv_s, _ = _project_head_points(pos[sil_cache[idx]], work_track, obs.track_index, off_p, off_r)
                d_s = _bilinear_sample(sdf_img, uv_s) * float(sdf_weight)
                res.append(_cauchy_squash(d_s, scale=c_px * 1.5))
        # Regularization and C2 smoothness stay strictly quadratic (never damped by Cauchy)
        res.append(basis.smoothness_residual(theta, reg_scale=reg_scale, reg_anchor=reg_anchor))
        if solve_rigid_offset:
            res.append(off_p * 0.5)
            res.append(off_r * 2.0)
        return np.concatenate(res)

    x0 = np.zeros(p_dim + n_rigid, dtype=np.float64)
    if solve_rigid_offset:
        lb = np.concatenate([basis.bounds_lo, np.array([-0.22, -0.22, -0.22, -0.45, -0.45, -0.45])])
        ub = np.concatenate([basis.bounds_hi, np.array([0.22, 0.22, 0.22, 0.45, 0.45, 0.45])])
    else:
        lb, ub = basis.bounds_lo, basis.bounds_hi

    # Two-pass solve: pass 1 aligns global shape + rigid offset; pass 2 refreshes silhouette vertices
    sol1 = least_squares(residuals, x0, bounds=(lb, ub), method="trf", loss="linear", max_nfev=max_nfev // 2)
    th1, op1, or1 = unpack(sol1.x)
    pos1 = basis.evaluate(th1)
    if refine_per_view:
        work_track, view_errs = refine_head_view_poses(pos1, work_track, fit_obs, op1, or1, rest_positions=rest_pos)
    cur_cauchy[0] = float(cauchy_px)
    for idx, obs in enumerate(fit_obs):
        if obs.silhouette_mask is not None:
            sil_cache[idx] = _silhouette_boundary_vertices(
                pos1, basis.triangles, work_track, obs.track_index, op1, or1
            )
    sol2 = least_squares(residuals, sol1.x, bounds=(lb, ub), method="trf", loss="linear", max_nfev=max_nfev)

    theta_fit, off_p_fit, off_r_fit = unpack(sol2.x)
    pos_fit = basis.evaluate(theta_fit)
    flips = count_flipped_triangles(rest_pos, pos_fit, basis.triangles)

    if refine_per_view:
        work_track, view_errs = refine_head_view_poses(
            pos_fit, work_track, fit_obs, off_p_fit, off_r_fit, rest_positions=rest_pos
        )

    eval_after_fit = _evaluate_observations(
        pos_fit, basis.triangles, work_track, fit_obs, off_p_fit, off_r_fit, rest_positions=rest_pos
    )
    eval_after_ho = (
        _evaluate_observations(
            pos_fit, basis.triangles, work_track, holdout_obs, off_p_fit, off_r_fit, rest_positions=rest_pos
        )
        if holdout_obs else eval_after_fit
    )

    # Holdout gate: accept only if 0 flips and holdout total error improved
    score_before = eval_before_ho["landmark_mean_px"] + eval_before_ho["silhouette_sdf_px"]
    score_after = eval_after_ho["landmark_mean_px"] + eval_after_ho["silhouette_sdf_px"]
    accepted = (flips == 0) and (score_after <= score_before + 1e-6)

    if not accepted:
        pos_fit = basis.rest_positions.copy()
        theta_fit = np.zeros(p_dim, dtype=np.float64)
        off_p_fit = z0.copy()
        off_r_fit = z0.copy()
        flips = 0
        work_track = track

    metrics = {
        "fit_before": eval_before_fit,
        "fit_after": eval_after_fit,
        "holdout_before": eval_before_ho,
        "holdout_after": eval_after_ho,
        "nfev": int(sol1.nfev + sol2.nfev),
    }
    return HeadFitResult(
        theta=theta_fit,
        head_to_neck_pos=off_p_fit,
        head_to_neck_rot=off_r_fit,
        positions=pos_fit,
        accepted=accepted,
        flipped_triangles=flips,
        metrics=metrics,
        refined_track=work_track if refine_per_view else None,
        view_errors_px=view_errs,
    )
