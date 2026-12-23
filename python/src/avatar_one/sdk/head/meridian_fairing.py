"""Poledníkové 360° spline přesíťování a normal-guided fairing krčního límce (`NeckFitParams`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.head.neck_stitch import BandSurface, remesh_band
from avatar_one.sdk.head.spline_cut import Frame, boundary_loops


@dataclass(frozen=True)
class NeckFitParams:
    """Laditelné parametry spline + normal-guided přišití krku (sdílené s mini Neck Fit editorem)."""

    spline_smooth_mm: float = 0.8
    sigma_theta_mm: float = 5.5
    target_edge_mm: float = 3.0
    max_spine_tilt_deg: float = 38.0
    normal_iters: int = 16
    normal_step: float = 0.45
    z_neck_hi_front_mm: float = 18.0
    z_neck_hi_side_mm: float = 30.0
    z_neck_hi_back_mm: float = 34.0
    mandrel_radius_mm: float = 0.0
    mandrel_half_h_mm: float = 28.0
    mandrel_falloff_mm: float = 12.0
    mandrel_softness: float = 0.25
    spline_stiffness: float = 0.45


def _fair_neck_by_vertex_normals(
    V: np.ndarray,
    T: np.ndarray,
    fr: Frame,
    *,
    z_lo: float = -0.032,
    z_hi_front: float = 0.022,
    z_hi_side: float = 0.034,
    z_hi_back: float = 0.038,
    iters: int = 16,
    step: float = 0.45,
    max_spine_tilt_deg: float = 38.0,
) -> tuple[np.ndarray, dict]:
    """Detekce a odstranění deformací v pásu krku podle shody vrcholových normál a směru od osy páteře ven."""
    V_cur = V.astype(np.float64).copy()
    n_v = len(V_cur)
    th_v, zv_v, rv_v = fr.cyl(V_cur)
    c_th = np.cos(th_v)
    z_hi_v = np.where(
        c_th >= 0.0,
        z_hi_side + c_th * (z_hi_front - z_hi_side),
        z_hi_side + (-c_th) * (z_hi_back - z_hi_side),
    )
    in_band = (zv_v > z_lo) & (zv_v < z_hi_v) & (rv_v < 0.125)
    if int(in_band.sum()) < 16:
        return V_cur, {"neck_verts": 0}

    s_u = np.clip((zv_v - z_lo) / np.maximum(z_hi_v - z_lo, 1e-4), 0.0, 1.0)
    edge = 0.22
    a_lo = np.clip(s_u / edge, 0.0, 1.0)
    a_hi = np.clip((1.0 - s_u) / edge, 0.0, 1.0)
    w_band = np.where(
        in_band,
        (10.0 * a_lo**3 - 15.0 * a_lo**4 + 6.0 * a_lo**5) * (10.0 * a_hi**3 - 15.0 * a_hi**4 + 6.0 * a_hi**5),
        0.0,
    )

    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.vstack([E, E[:, [1, 0]]])
    E = np.unique(E, axis=0)
    e_use = in_band[E[:, 0]] | in_band[E[:, 1]]
    eu, ev = E[e_use, 0], E[e_use, 1]
    deg = np.bincount(eu, minlength=n_v).astype(np.float64)
    deg = np.maximum(deg, 1.0)

    d_ax = V_cur - fr.o[None, :]
    d_rad = d_ax - (d_ax @ fr.a)[:, None] * fr.a[None, :]
    u_rad = d_rad / np.maximum(np.linalg.norm(d_rad, axis=1, keepdims=True), 1e-8)

    i0, i1, i2 = T[:, 0], T[:, 1], T[:, 2]
    cos_lim = float(np.cos(np.radians(max_spine_tilt_deg)))

    def _vertex_normals(Vp: np.ndarray) -> np.ndarray:
        fn = np.cross(Vp[i1] - Vp[i0], Vp[i2] - Vp[i0])
        nv = np.zeros_like(Vp)
        np.add.at(nv, i0, fn)
        np.add.at(nv, i1, fn)
        np.add.at(nv, i2, fn)
        return nv / np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)

    def _measure_normal_diff(Nv: np.ndarray) -> tuple[float, float, float]:
        nb_n = np.zeros_like(Nv)
        np.add.at(nb_n, eu, Nv[ev])
        nb_n /= np.maximum(np.linalg.norm(nb_n, axis=1, keepdims=True), 1e-12)
        ang_nb = np.degrees(np.arccos(np.clip((Nv[in_band] * nb_n[in_band]).sum(axis=1), -1.0, 1.0)))
        ang_rad = np.degrees(np.arccos(np.clip((Nv[in_band] * u_rad[in_band]).sum(axis=1), -1.0, 1.0)))
        return float(ang_nb.mean()), float(np.percentile(ang_nb, 95)), float(np.percentile(ang_rad, 95))

    N0 = _vertex_normals(V_cur)
    nb_mean_0, nb_p95_0, rad_p95_0 = _measure_normal_diff(N0)

    for _ in range(int(iters)):
        Nv = _vertex_normals(V_cur)
        Nt = Nv.copy()
        for _ in range(2):
            acc_n = np.zeros_like(Nt)
            np.add.at(acc_n, eu, Nt[ev])
            acc_n = 0.25 * Nt + 0.75 * (acc_n / deg[:, None])
            acc_n /= np.maximum(np.linalg.norm(acc_n, axis=1, keepdims=True), 1e-12)
            Nt[in_band] = acc_n[in_band]

        dot_rad = (Nt * u_rad).sum(axis=1)
        bad_rad = in_band & (dot_rad < cos_lim)
        if np.any(bad_rad):
            Nt[bad_rad] = 0.75 * Nt[bad_rad] + 0.25 * u_rad[bad_rad]
            Nt[bad_rad] /= np.maximum(np.linalg.norm(Nt[bad_rad], axis=1, keepdims=True), 1e-12)

        n_edge = Nt[eu] + Nt[ev]
        n_edge /= np.maximum(np.linalg.norm(n_edge, axis=1, keepdims=True), 1e-12)
        proj = ((V_cur[ev] - V_cur[eu]) * n_edge).sum(axis=1)[:, None] * n_edge
        disp = np.zeros_like(V_cur)
        np.add.at(disp, eu, proj)
        disp /= deg[:, None]

        nb_pos = np.zeros_like(V_cur)
        np.add.at(nb_pos, eu, V_cur[ev])
        lap = nb_pos / deg[:, None] - V_cur
        lap_tan = lap - (lap * Nt).sum(axis=1, keepdims=True) * Nt

        V_cur += (step * w_band[:, None]) * (disp + 0.12 * lap_tan)

    N1 = _vertex_normals(V_cur)
    nb_mean_1, nb_p95_1, rad_p95_1 = _measure_normal_diff(N1)
    return V_cur, {
        "neck_verts": int(in_band.sum()),
        "normal_diff_mean_deg_before": round(nb_mean_0, 2),
        "normal_diff_mean_deg_after": round(nb_mean_1, 2),
        "normal_diff_p95_deg_before": round(nb_p95_0, 2),
        "normal_diff_p95_deg_after": round(nb_p95_1, 2),
        "normal_spine_outward_p95_deg_before": round(rad_p95_0, 2),
        "normal_spine_outward_p95_deg_after": round(rad_p95_1, 2),
    }


def _remesh_and_smooth_neck_collar(
    V: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
    part: np.ndarray,
    uv_all: np.ndarray,
    fr: Frame,
    *,
    z_chest_lo: float = -0.062,
    z_neck_lo: float = -0.028,
    z_neck_hi_front: float = 0.018,
    z_neck_hi_side: float = 0.030,
    z_neck_hi_back: float = 0.034,
    z_head_hi: float = 0.058,
    n_meridians: int = 160,
    target_edge_m: float = 0.0030,
    spline_smooth_mm: float = 0.8,
    sigma_theta_mm: float = 5.5,
    max_spine_tilt_deg: float = 38.0,
    normal_iters: int = 16,
    normal_step: float = 0.45,
    mandrel_radius_mm: float = 0.0,
    mandrel_half_h_mm: float = 28.0,
    mandrel_falloff_mm: float = 12.0,
    mandrel_softness: float = 0.25,
    spline_stiffness: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Proloží 160 svislých poledníkových splinů po celém 360° obvodu krku a přesíťuje prstenec na hustou ~3 mm síť."""
    from scipy.interpolate import RectBivariateSpline, UnivariateSpline
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    bs_orig = BandSurface(V, T, fr, (z_chest_lo, z_head_hi), n=n_meridians, step=0.001, rmax=0.22, sigma=0.0)
    th, zg, R_raw = bs_orig.th, bs_orig.zg, bs_orig.R.copy()
    dz = float(zg[1] - zg[0])

    R_spl = np.empty_like(R_raw)
    s_tol = float(len(zg)) * ((max(float(spline_smooth_mm), 0.05) * 1e-3) ** 2)
    ramp = 0.007
    curv_before_list: list[float] = []
    curv_after_list: list[float] = []
    dev_list: list[float] = []

    for i, thi in enumerate(th):
        c_th = float(np.cos(thi))
        if c_th >= 0.0:
            z_hi_i = z_neck_hi_side + c_th * (z_neck_hi_front - z_neck_hi_side)
        else:
            z_hi_i = z_neck_hi_side + (-c_th) * (z_neck_hi_back - z_neck_hi_side)

        w_anc = np.ones_like(zg, dtype=np.float64)
        for j, z in enumerate(zg):
            if z_neck_lo < z < z_hi_i:
                d_edge = min(z - z_neck_lo, z_hi_i - z)
                t = float(np.clip(d_edge / ramp, 0.0, 1.0))
                s_sm = t * t * (3.0 - 2.0 * t)
                w_anc[j] = 1.0 - 0.95 * s_sm

        ri = R_raw[i]
        ok = np.isfinite(ri)
        if int(ok.sum()) < 8:
            R_spl[i] = ri
            continue
        try:
            spl = UnivariateSpline(zg[ok], ri[ok], w=w_anc[ok], k=3, s=s_tol)
            R_spl[i] = spl(zg)
        except Exception:
            R_spl[i] = ri

        in_n = (zg > z_neck_lo) & (zg < z_hi_i)
        if np.any(in_n):
            dev_list.append(float(np.nanmean(np.abs(ri[in_n] - R_spl[i, in_n]) * 1e3)))
            d2r = np.abs(np.diff(ri, n=2)) / (dz * dz)
            d2s = np.abs(np.diff(R_spl[i], n=2)) / (dz * dz)
            m_d2 = in_n[1:-1]
            if np.any(m_d2):
                curv_before_list.append(float(np.nanpercentile(d2r[m_d2], 95)))
                curv_after_list.append(float(np.nanpercentile(d2s[m_d2], 95)))

    in_mid = (zg > z_neck_lo) & (zg < z_neck_hi_front)
    rbar = float(np.nanmean(R_spl[:, in_mid])) if np.any(in_mid) else 0.045
    if float(sigma_theta_mm) > 0.05:
        sig_th_px = (float(sigma_theta_mm) * 1e-3) / max(rbar * 2.0 * np.pi / len(th), 1e-6)
        R_spl = gaussian_filter1d(R_spl, sigma=sig_th_px, axis=0, mode="wrap")

    p_pad = 4
    thp = np.r_[th[-p_pad:] - 2.0 * np.pi, th, th[:p_pad] + 2.0 * np.pi]
    sp_spl = RectBivariateSpline(thp, zg, np.r_[R_spl[-p_pad:], R_spl, R_spl[:p_pad]], kx=3, ky=3, s=0)

    tc_pos = V[T].mean(axis=1)
    _, zf, rf = fr.cyl(tc_pos)
    z_reg_lo, z_reg_hi = -0.026, 0.018
    reg_mask = ((zf >= z_reg_lo) & (zf <= z_reg_hi) & (rf < 0.095)) | (part == 1)

    remesh_info: dict = {}
    Vn, Tn, Wn, part_n, uv_n = V.copy(), T.copy(), W.copy(), part.copy(), uv_all.copy()
    remeshed = False
    if int(reg_mask.sum()) >= 20 and len(boundary_loops(T[reg_mask])) == 2:
        def _L_of_s(s: float) -> float:
            return float(0.0042 * (1.0 - s) + target_edge_m * s)

        def _rho_of(th_q, z_q, s: float):
            tq = np.mod(np.asarray(th_q, float) + np.pi, 2.0 * np.pi) - np.pi
            zq = np.clip(np.asarray(z_q, float), zg[0], zg[-1])
            edge = 0.18
            a_lo = np.clip(s / edge, 0.0, 1.0)
            a_hi = np.clip((1.0 - s) / edge, 0.0, 1.0)
            w = (10.0 * a_lo**3 - 15.0 * a_lo**4 + 6.0 * a_lo**5) * (10.0 * a_hi**3 - 15.0 * a_hi**4 + 6.0 * a_hi**5)
            r0 = bs_orig.rho(tq, zq)
            rs = sp_spl(tq, zq, grid=False)
            return r0 + w * (rs - r0)

        rb = remesh_band(V, T, reg_mask, fr, _L_of_s, _rho_of)
        if not rb.info.get("problems"):
            Vn, Tn = rb.V, rb.T
            remesh_info = dict(rb.info)
            remeshed = True

            old_f = np.flatnonzero(~reg_mask)
            n_old = len(old_f)
            part_n = np.empty(len(Tn), dtype=int)
            part_n[:n_old] = part[old_f]
            zc_new = fr.cyl(Vn[Tn[n_old:]].mean(axis=1))[1]
            part_n[n_old:] = np.where(zc_new < 0.006, 1, 2)

            tree_w = cKDTree(V)
            dists, idxs = tree_w.query(Vn, k=3)
            inv_d = 1.0 / np.maximum(dists, 1e-6)
            inv_d /= inv_d.sum(axis=1, keepdims=True)
            Wn = np.einsum("nk,nkb->nb", inv_d, W[idxs])
            Wn /= np.maximum(Wn.sum(axis=1, keepdims=True), 1e-12)

            uv_n = np.zeros((len(Tn), 3, 2), dtype=np.float32)
            uv_n[:n_old] = uv_all[old_f]

            def _vert_uv_from(faces_m: np.ndarray, uv_m: np.ndarray):
                acc = np.zeros((len(V), 2), dtype=np.float64)
                cnt = np.zeros(len(V), dtype=np.int32)
                for fi_l, tri_l in enumerate(faces_m):
                    for k_c in range(3):
                        vi_l = int(tri_l[k_c])
                        acc[vi_l] += uv_m[fi_l, k_c]
                        cnt[vi_l] += 1
                ok_v = cnt > 0
                acc[ok_v] /= cnt[ok_v, None]
                return ok_v, acc

            ok_b, uv_vb = _vert_uv_from(T[part != 2], uv_all[part != 2])
            ok_h, uv_vh = _vert_uv_from(T[part == 2], uv_all[part == 2])
            tb_tree = cKDTree(V[ok_b])
            th_tree = cKDTree(V[ok_h])
            uv_vb_ok, uv_vh_ok = uv_vb[ok_b], uv_vh[ok_h]

            new_idx = np.arange(n_old, len(Tn))
            nb_idx = new_idx[part_n[new_idx] != 2]
            nh_idx = new_idx[part_n[new_idx] == 2]
            if len(nb_idx) > 0:
                _, nn_b = tb_tree.query(Vn[Tn[nb_idx].reshape(-1)], k=1)
                uv_n[nb_idx] = uv_vb_ok[nn_b].reshape(len(nb_idx), 3, 2).astype(np.float32)
            if len(nh_idx) > 0:
                _, nn_h = th_tree.query(Vn[Tn[nh_idx].reshape(-1)], k=1)
                uv_n[nh_idx] = uv_vh_ok[nn_h].reshape(len(nh_idx), 3, 2).astype(np.float32)

    bs_ref = bs_orig if not remeshed else BandSurface(Vn, Tn, fr, (z_chest_lo, z_head_hi), n=n_meridians, step=0.001, rmax=0.22, sigma=0.0)
    th_v, zv_v, rv_v = fr.cyl(Vn)
    z_app_lo = z_neck_lo - (0.010 if not remeshed else 0.008)
    z_app_hi_v = np.where(
        np.cos(th_v) >= 0.0,
        z_neck_hi_side + np.cos(th_v) * (z_neck_hi_front - z_neck_hi_side),
        z_neck_hi_side + (-np.cos(th_v)) * (z_neck_hi_back - z_neck_hi_side),
    ) + 0.004
    m_app = (zv_v > z_app_lo) & (zv_v < z_app_hi_v) & (rv_v < 0.13)
    if np.any(m_app):
        s_u = (zv_v[m_app] - z_app_lo) / np.maximum(z_app_hi_v[m_app] - z_app_lo, 1e-4)
        edge = 0.25
        a_lo = np.clip(s_u / edge, 0.0, 1.0)
        a_hi = np.clip((1.0 - s_u) / edge, 0.0, 1.0)
        w_z = (10.0 * a_lo**3 - 15.0 * a_lo**4 + 6.0 * a_lo**5) * (10.0 * a_hi**3 - 15.0 * a_hi**4 + 6.0 * a_hi**5)
        th_q = np.mod(th_v[m_app] + np.pi, 2.0 * np.pi) - np.pi
        z_q = np.clip(zv_v[m_app], zg[0], zg[-1])
        dr = sp_spl(th_q, z_q, grid=False) - bs_ref.rho(th_q, z_q)
        Vn[m_app] = fr.from_cyl(th_v[m_app], zv_v[m_app], rv_v[m_app] + w_z * dr)

    if int(normal_iters) > 0:
        Vn, norm_metrics = _fair_neck_by_vertex_normals(
            Vn, Tn, fr,
            z_hi_front=z_neck_hi_front + 0.004,
            z_hi_side=z_neck_hi_side + 0.004,
            z_hi_back=z_neck_hi_back + 0.004,
            iters=int(normal_iters),
            step=float(normal_step),
            max_spine_tilt_deg=float(max_spine_tilt_deg),
        )
    else:
        _, norm_metrics = _fair_neck_by_vertex_normals(Vn, Tn, fr, iters=0, max_spine_tilt_deg=float(max_spine_tilt_deg))

    if float(mandrel_radius_mm) > 1.0:
        r_cyl = float(mandrel_radius_mm) * 1e-3
        h_half = max(float(mandrel_half_h_mm) * 1e-3, 0.008)
        fall = max(float(mandrel_falloff_mm) * 1e-3, 0.004)
        s_cyl = float(np.clip(mandrel_softness, 0.0, 0.98))
        k_spl = float(np.clip(spline_stiffness, 0.0, 1.0))
        push_ratio = (1.0 - s_cyl) / max((1.0 - s_cyl) + 0.85 * k_spl * s_cyl, 1e-4)
        th_m, z_m, r_m = fr.cyl(Vn)
        az = np.abs(z_m)
        w_z = np.where(az <= h_half, 1.0, np.clip(1.0 - (az - h_half) / fall, 0.0, 1.0))
        w_z = np.where(az <= h_half, 1.0, (1.0 - (1.0 - w_z) ** 2) ** 2)
        excess = np.maximum(0.0, r_cyl - r_m)
        m_hit = (excess > 0.0) & (w_z > 0.0) & (r_m < 0.12)
        if np.any(m_hit):
            Vn[m_hit] = fr.from_cyl(th_m[m_hit], z_m[m_hit], r_m[m_hit] + excess[m_hit] * w_z[m_hit] * push_ratio)

    metrics = {
        "n_meridians": int(len(th)),
        "remeshed_dense": remeshed,
        "remesh_info": remesh_info,
        "neck_dev_mean_mm": round(float(np.mean(dev_list)), 2) if dev_list else 0.0,
        "neck_curv_p95_before": round(float(np.mean(curv_before_list)), 2) if curv_before_list else 0.0,
        "neck_curv_p95_after": round(float(np.mean(curv_after_list)), 2) if curv_after_list else 0.0,
        "normal_fairing": norm_metrics,
    }
    return Vn, Tn, Wn, part_n, uv_n, metrics


__all__ = [
    "NeckFitParams",
    "_fair_neck_by_vertex_normals",
    "_remesh_and_smooth_neck_collar",
]
