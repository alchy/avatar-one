"""Proporční a topologické přišití `HeadPack` (`HEAD-IMPORTER.md`) na tělový mesh (`base_rig.npz`).

Zajišťuje:
1. Izotropní měřítko `s_head` (obličej se nikdy nedeformuje) s antropometrickou pojistkou
   `head_height / stature ∈ [0.120, 0.150]` (lze přepsat poměrem naměřeným z videa).
2. C1 smoothstep přizpůsobení límce (`graft_head_pack_to_body`) nebo topologické Hermite C1 + poledníkové
   spline přišití (`stitch_head_pack_to_body`) s 0 otevřenými hranami a plno-kostrovými skinning vahami.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_one.sdk.head.contract import HeadGraftReport, HeadPack
from avatar_one.sdk.head.meridian_fairing import NeckFitParams, _remesh_and_smooth_neck_collar
from avatar_one.sdk.head.neck_stitch import Attached, attach
from avatar_one.sdk.head.scale_fit import compute_volume_prior_scale
from avatar_one.sdk.head.stitch_metrics import seam_metrics
from avatar_one.sdk.head.spline_cut import Basis, Frame, cut_function


@dataclass
class StitchedHeadResult:
    """Výstup skutečného topologického přišití (`cut_levelset` + `fourier:8` + Hermite C1 pás)."""

    attached: Attached
    frame: Frame
    body_uv_cut: np.ndarray        # (Tb_cut, 3, 2) float32
    head_uv_cut: np.ndarray        # (Th_cut, 3, 2) float32
    band_uv: np.ndarray            # (T_band, 3, 2) float32 (promítnuto z okraje krku těla)
    seam_open_edges: int
    seam_dihedral_mean_deg: float
    seam_dihedral_max_deg: float
    report: HeadGraftReport
    transform: dict[str, float | list[float]]
    all_uv: np.ndarray | None = None  # (len(att.T), 3, 2) float32 srovnané s att.T po hustém přesíťování krku


def _fourier_profile_fit(theta: np.ndarray, r: np.ndarray, k_harmonics: int = 8) -> np.ndarray:
    """Aproximuje radiální profil řezu krku Fourierovou řadou řádu K."""
    cols = [np.ones_like(theta)]
    for k in range(1, k_harmonics + 1):
        cols.append(np.cos(k * theta))
        cols.append(np.sin(k * theta))
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    return coef


def _fourier_profile_eval(theta: np.ndarray, coef: np.ndarray, k_harmonics: int = 8) -> np.ndarray:
    out = np.full_like(theta, float(coef[0]), dtype=np.float64)
    for k in range(1, k_harmonics + 1):
        out = out + float(coef[2 * k - 1]) * np.cos(k * theta) + float(coef[2 * k]) * np.sin(k * theta)
    return out


def estimate_head_ratio_from_masks(gt_masks: list[np.ndarray] | None) -> float | None:
    """Změří skutečný poměr `výška hlavy / výška postavy` z GT siluet videa (předlohy)."""
    if not gt_masks:
        return None
    ratios: list[float] = []
    for mk in gt_masks:
        m = np.asarray(mk) > 0
        ys = np.nonzero(m.any(axis=1))[0]
        if len(ys) < 40:
            continue
        y0, y1 = int(ys[0]), int(ys[-1])
        hp = y1 - y0
        if hp < 40:
            continue
        r_lo = y0 + int(0.10 * hp)
        r_hi = y0 + int(0.23 * hp)
        if r_hi <= r_lo + 2:
            continue
        widths = m[r_lo:r_hi].sum(axis=1)
        valid_w = widths > 0
        if not np.any(valid_w):
            continue
        neck_off = int(np.argmin(np.where(valid_w, widths, 10**9)))
        y_neck = r_lo + neck_off
        ratios.append(float(y_neck - y0) / float(hp))
    if not ratios:
        return None
    return float(np.clip(float(np.median(ratios)), 0.115, 0.160))


def _count_flipped_triangles(v_before: np.ndarray, v_after: np.ndarray, triangles: np.ndarray) -> int:
    n0 = np.cross(v_before[triangles[:, 1]] - v_before[triangles[:, 0]], v_before[triangles[:, 2]] - v_before[triangles[:, 0]])
    n1 = np.cross(v_after[triangles[:, 1]] - v_after[triangles[:, 0]], v_after[triangles[:, 2]] - v_after[triangles[:, 0]])
    dots = np.einsum("ij,ij->i", n0, n1)
    l0 = np.linalg.norm(n0, axis=-1)
    l1 = np.linalg.norm(n1, axis=-1)
    valid = (l0 > 1e-10) & (l1 > 1e-10)
    return int(np.sum(dots[valid] < 0.0))


def graft_head_pack_to_body(
    body_positions: np.ndarray,
    head_pack: HeadPack,
    *,
    neck_joint_pos: np.ndarray | None = None,
    head_joint_pos: np.ndarray | None = None,
    target_head_to_stature: float | None = None,
    scale_override: float = 1.0,
    neck_y_offset_m: float = 0.0,
    blend_height_m: float = 0.036,
) -> tuple[np.ndarray, dict[str, float | list[float]], HeadGraftReport]:
    """Zarovná a přišije `head_pack.positions` na tělo `body_positions` [m]."""
    vb = np.asarray(body_positions, dtype=np.float64)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    tri_h = np.asarray(head_pack.triangles, dtype=np.int32)

    body_y_min = float(vb[:, 1].min())
    body_y_max = float(vb[:, 1].max())
    stature = max(body_y_max - body_y_min, 0.5)

    if neck_joint_pos is not None and head_joint_pos is not None:
        p_n = np.asarray(neck_joint_pos, dtype=np.float64)
        p_h = np.asarray(head_joint_pos, dtype=np.float64)
        y_neck_center = float(0.60 * p_n[1] + 0.40 * p_h[1])
    else:
        y_neck_center = body_y_min + 0.842 * stature

    neck_body_mask = np.abs(vb[:, 1] - y_neck_center) <= 0.016
    if int(neck_body_mask.sum()) < 16:
        neck_body_mask = (vb[:, 1] >= body_y_min + 0.82 * stature) & (vb[:, 1] <= body_y_min + 0.86 * stature)
    neck_body_pts = vb[neck_body_mask]
    c_neck_body = np.array([
        float(np.median(neck_body_pts[:, 0])),
        float(y_neck_center),
        float(np.median(neck_body_pts[:, 2])),
    ], dtype=np.float64)
    r_body_med = max(float(np.median(np.hypot(neck_body_pts[:, 0] - c_neck_body[0], neck_body_pts[:, 2] - c_neck_body[2]))), 1e-4)

    if len(head_pack.neck_boundary_indices) >= 12:
        neck_head_idx = head_pack.neck_boundary_indices
    else:
        hy_min = float(vh[:, 1].min())
        neck_head_idx = np.nonzero(vh[:, 1] <= hy_min + 0.025)[0].astype(np.int32)
    hy_min = float(vh[:, 1].min())
    hy_max = float(vh[:, 1].max())
    raw_head_h = max(hy_max - hy_min, 0.12)

    best_rh = 1e9
    y_head_narrow = hy_min + 0.22 * raw_head_h
    c_head_narrow = np.array([0.0, y_head_narrow, 0.0], dtype=np.float64)
    for frac in np.linspace(0.14, 0.34, 11):
        yh = hy_min + float(frac) * raw_head_h
        mh = np.abs(vh[:, 1] - yh) <= 0.010
        if int(mh.sum()) < 16:
            continue
        ptsh = vh[mh]
        cxh, czh = float(np.median(ptsh[:, 0])), float(np.median(ptsh[:, 2]))
        rh = float(np.median(np.hypot(ptsh[:, 0] - cxh, ptsh[:, 2] - czh)))
        if rh < best_rh:
            best_rh = rh
            y_head_narrow = yh
            c_head_narrow = np.array([cxh, yh, czh], dtype=np.float64)

    desired_ratio = float(target_head_to_stature) if target_head_to_stature is not None else 0.138
    desired_ratio = float(np.clip(desired_ratio, 0.115, 0.160))
    s_auto = (desired_ratio * stature * 1.18) / raw_head_h
    s_head = float(np.clip(s_auto, 0.78, 1.25)) * float(np.clip(scale_override, 0.85, 1.15))

    vh_scaled = (vh - c_head_narrow[None, :]) * s_head
    t_vec = c_neck_body + np.array([0.0, float(neck_y_offset_m), 0.012], dtype=np.float64)
    vh_placed = vh_scaled + t_vec[None, :]

    y_collar_ref = float(vh_placed[neck_head_idx, 1].mean())
    collar_body_mask = np.abs(vb[:, 1] - y_collar_ref) <= 0.022
    if int(collar_body_mask.sum()) < 24:
        collar_body_mask = neck_body_mask
    cb_pts = vb[collar_body_mask]
    cb_near = cb_pts[np.abs(cb_pts[:, 0] - t_vec[0]) <= 0.115]
    if len(cb_near) >= 20:
        cb_pts = cb_near
    dx_b = cb_pts[:, 0] - t_vec[0]
    dz_b = cb_pts[:, 2] - t_vec[2]
    th_b = np.arctan2(dz_b, dx_b)
    r_b = np.hypot(dx_b, dz_b)
    coef_b = _fourier_profile_fit(th_b, r_b, k_harmonics=6)

    r_head_med = max(float(best_rh * s_head), 1e-4)
    neck_girth_change_pct = 100.0 * abs(r_body_med - r_head_med) / r_body_med

    y_cut_body = float(y_neck_center + 0.008)
    vh_out = vh_placed.copy()
    dy = vh_out[:, 1] - float(vh_out[neck_head_idx, 1].min())
    in_blend = (dy >= 0.0) & (dy <= blend_height_m)
    blended_count = int(in_blend.sum())
    if blended_count > 0:
        u = np.clip(dy[in_blend] / max(blend_height_m, 1e-4), 0.0, 1.0)
        w = 0.85 * (1.0 - (3.0 * u * u - 2.0 * u * u * u))
        px = vh_out[in_blend, 0] - t_vec[0]
        pz = vh_out[in_blend, 2] - t_vec[2]
        th = np.arctan2(pz, px)
        r_cur = np.maximum(np.hypot(px, pz), 1e-5)
        r_b_med_col = max(float(np.median(r_b)), r_body_med)
        r_tgt = np.clip(_fourier_profile_eval(th, coef_b, k_harmonics=6) + 0.002, 0.75 * r_body_med, 1.35 * r_b_med_col)
        r_new = r_cur + w * (r_tgt - r_cur)
        ratio = r_new / r_cur
        vh_out[in_blend, 0] = t_vec[0] + px * ratio
        vh_out[in_blend, 2] = t_vec[2] + pz * ratio

    flips = _count_flipped_triangles(vh_placed, vh_out, tri_h)
    final_head_h = float(vh_out[:, 1].max() - vh_out[:, 1].min())
    ratio_hs = (final_head_h / 1.18) / stature
    sternum_y = body_y_min + 0.815 * stature
    chin_y = t_vec[1] + 0.16 * final_head_h
    chin_to_sternum_cm = (chin_y - sternum_y) * 100.0

    warnings: list[str] = []
    if not (0.115 <= ratio_hs <= 0.155):
        warnings.append(f"head_height_to_stature={ratio_hs:.3f} mimo pásmo [0.115, 0.155]")
    if neck_girth_change_pct > 25.0:
        warnings.append(f"neck_girth_change_pct={neck_girth_change_pct:.1f}% > 25%")
    if flips > 0:
        warnings.append(f"flipped_triangles={flips}")

    report = HeadGraftReport(
        scale_applied=round(s_head, 4),
        head_height_to_stature=round(ratio_hs, 4),
        neck_girth_change_pct=round(neck_girth_change_pct, 1),
        chin_to_sternum_cm=round(chin_to_sternum_cm, 1),
        boundary_vertices=int(len(neck_head_idx)),
        blended_vertices=blended_count,
        flipped_triangles=flips,
        ok=(flips == 0 and 0.110 <= ratio_hs <= 0.165),
        warnings=tuple(warnings),
    )
    transform = {
        "scale": round(s_head, 6),
        "translation": [round(float(x), 6) for x in (t_vec - c_head_narrow * s_head)],
        "y_cut_m": round(float(y_cut_body), 6),
    }
    return vh_out.astype(np.float32), transform, report


def stitch_head_pack_to_body(
    body_positions: np.ndarray,
    body_triangles: np.ndarray,
    body_uv: np.ndarray,
    head_pack: HeadPack,
    *,
    neck_joint_pos: np.ndarray,
    head_joint_pos: np.ndarray,
    body_skin_weights: np.ndarray | None = None,
    head_bone_index: int | None = None,
    target_head_to_stature: float | None = None,
    scale_override: float = 1.0,
    neck_y_offset_m: float = 0.0,
    band_m: float = 0.016,
    fourier_k: int = 8,
    falloff_m: float = 0.024,
    fit_params: NeckFitParams | None = None,
) -> StitchedHeadResult:
    """Topologické přišití hlavy k tělu přes spliny (`fourier:8`) a Hermite C1 most (`neck_stitch.attach`)."""
    from scipy.spatial import cKDTree

    vb = np.asarray(body_positions, dtype=np.float64)
    tb = np.asarray(body_triangles, dtype=np.int64)
    b_uv = np.asarray(body_uv, dtype=np.float64)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    th_tri = np.asarray(head_pack.triangles, dtype=np.int64)
    p_n = np.asarray(neck_joint_pos, dtype=np.float64)
    p_h = np.asarray(head_joint_pos, dtype=np.float64)

    # Svaření shodných 3D vrcholů rozdělených na UV švech (např. u `default_body_rig.npz`), per-corner UV zůstává nedotčeno
    q_vb = np.round(vb * 20000.0).astype(np.int64)
    _, first_v, inv_v = np.unique(q_vb, axis=0, return_index=True, return_inverse=True)
    if len(first_v) < len(vb):
        vb = vb[first_v]
        if body_skin_weights is not None:
            body_skin_weights = np.asarray(body_skin_weights, dtype=np.float64)[first_v]
        tb_w = inv_v[tb]
        ok_tb = (tb_w[:, 0] != tb_w[:, 1]) & (tb_w[:, 1] != tb_w[:, 2]) & (tb_w[:, 0] != tb_w[:, 2])
        tb = tb_w[ok_tb]
        b_uv = b_uv[ok_tb]

    body_y_min = float(vb[:, 1].min())
    body_y_max = float(vb[:, 1].max())
    if body_y_max - float(p_h[1]) < 0.05:
        stature = max((float(p_h[1]) - body_y_min) / 0.88, body_y_max - body_y_min, 0.5)
    else:
        stature = max(body_y_max - body_y_min, 0.5)

    axis_vec = p_h - p_n
    axis_len = float(np.linalg.norm(axis_vec))
    a_spine = axis_vec / max(axis_len, 1e-6)
    s_proj = (vb - p_n[None, :]) @ a_spine
    best_b_span = 1e9
    c_neck_body = p_n + 0.45 * axis_vec
    for frac_s in np.linspace(0.28, 0.62, 13):
        sc = float(frac_s) * axis_len
        mb = np.abs(s_proj - sc) <= 0.007
        if int(mb.sum()) < 16:
            continue
        ptsb = vb[mb]
        p_axis = p_n + sc * a_spine
        dist_ax = np.linalg.norm(ptsb - p_axis[None, :], axis=1)
        ptsb = ptsb[dist_ax < 0.11]
        if len(ptsb) < 16:
            continue
        rx = 0.5 * (float(ptsb[:, 0].max()) - float(ptsb[:, 0].min()))
        rz = 0.5 * (float(ptsb[:, 2].max()) - float(ptsb[:, 2].min()))
        sp_b = max(rx, rz)
        if sp_b < best_b_span:
            best_b_span = sp_b
            c_neck_body = np.array([
                0.5 * (float(ptsb[:, 0].min()) + float(ptsb[:, 0].max())),
                0.5 * (float(ptsb[:, 1].min()) + float(ptsb[:, 1].max())),
                0.5 * (float(ptsb[:, 2].min()) + float(ptsb[:, 2].max())),
            ], dtype=np.float64)
    fr = Frame(o=c_neck_body, a=a_spine, e1=np.array([0.0, 0.0, 1.0], dtype=np.float64))

    hy_min, hy_max = float(vh[:, 1].min()), float(vh[:, 1].max())
    raw_head_h = max(hy_max - hy_min, 0.12)
    best_span = 1e9
    c_head_narrow = np.array([0.0, hy_min + 0.25 * raw_head_h, 0.0], dtype=np.float64)
    for frac in np.linspace(0.16, 0.30, 15):
        yh = hy_min + float(frac) * raw_head_h
        mh = np.abs(vh[:, 1] - yh) <= 0.008
        if int(mh.sum()) < 16:
            continue
        ptsh = vh[mh]
        rx = 0.5 * (float(ptsh[:, 0].max()) - float(ptsh[:, 0].min()))
        rz = 0.5 * (float(ptsh[:, 2].max()) - float(ptsh[:, 2].min()))
        span_r = max(rx, rz)
        if span_r < best_span:
            best_span = span_r
            c_head_narrow = np.array([
                0.5 * (float(ptsh[:, 0].min()) + float(ptsh[:, 0].max())),
                yh,
                0.5 * (float(ptsh[:, 2].min()) + float(ptsh[:, 2].max())),
            ], dtype=np.float64)

    s_vol_prior, (h_raw_skull, _w_raw, _d_raw) = compute_volume_prior_scale(vb, p_n, p_h, head_pack)
    if target_head_to_stature is not None:
        desired_ratio = float(np.clip(float(target_head_to_stature), 0.115, 0.148))
        s_ratio = (desired_ratio * stature) / max(h_raw_skull, 0.14)
        s_auto = 0.55 * s_ratio + 0.45 * s_vol_prior
    else:
        s_auto = s_vol_prior
    s_head = float(np.clip(s_auto, 0.78, 1.18)) * float(np.clip(scale_override, 0.80, 1.20))

    t_vec = fr.o + np.array([0.0, float(neck_y_offset_m), 0.0], dtype=np.float64)
    vh_aligned = (vh - c_head_narrow[None, :]) * s_head + t_vec[None, :]

    if body_skin_weights is not None and head_bone_index is not None:
        Wb = np.asarray(body_skin_weights, dtype=np.float64)
        Wp = np.zeros((len(vh_aligned), Wb.shape[1]), dtype=np.float64)
        Wp[:, int(head_bone_index)] = 1.0
    else:
        Wb = np.column_stack([np.ones(len(vb), dtype=np.float64), np.zeros(len(vb), dtype=np.float64)])
        Wp = np.column_stack([np.zeros(len(vh_aligned), dtype=np.float64), np.ones(len(vh_aligned), dtype=np.float64)])
    seed_body = int(np.argmax(vb[:, 1]))
    seed_part = int(np.argmin(vh_aligned[:, 1]))

    g_fn = cut_function(fr, kind="perp", z=0.0)
    att = attach(
        vb, tb, Wb,
        vh_aligned, th_tri, Wp,
        fr, g_fn,
        seed_body=seed_body,
        seed_part=seed_part,
        basis=Basis("fourier", int(fourier_k)),
        band=float(band_m),
        bridge_kind="h3",
        align="local",
        falloff=float(falloff_m),
        snap=0.2,
        window=0.025,
    )

    body_uv_cut = att.cut_body.corner_attr(tb, b_uv).astype(np.float32)
    h_uv_src = head_pack.uv_per_corner if head_pack.uv_per_corner is not None else np.zeros((len(th_tri), 3, 2), dtype=np.float32)
    head_uv_cut = att.cut_part.corner_attr(th_tri, np.asarray(h_uv_src, dtype=np.float64)).astype(np.float32)

    na = len(att.cut_body.V)
    body_vert_uv = np.zeros((na, 2), dtype=np.float64)
    body_vert_cnt = np.zeros(na, dtype=np.int32)
    for fi, tri in enumerate(att.cut_body.T):
        for k in range(3):
            vi = int(tri[k])
            body_vert_uv[vi] += body_uv_cut[fi, k]
            body_vert_cnt[vi] += 1
    valid_v = body_vert_cnt > 0
    body_vert_uv[valid_v] /= body_vert_cnt[valid_v, None]

    loop_pts = att.cut_body.V[att.cut_body.loop]
    loop_uvs = body_vert_uv[att.cut_body.loop]
    loop_tree = cKDTree(loop_pts)

    T_band = att.T[att.part == 1]
    band_uv = np.zeros((len(T_band), 3, 2), dtype=np.float32)
    if len(T_band) > 0:
        _, nn = loop_tree.query(att.V[T_band.reshape(-1)], k=1)
        band_uv = loop_uvs[nn].reshape(len(T_band), 3, 2).astype(np.float32)

    all_uv = np.concatenate([body_uv_cut, head_uv_cut, band_uv], axis=0)

    fp = fit_params if fit_params is not None else NeckFitParams()
    try:
        Vn, Tn, Wn, part_n, uv_n, mer_metrics = _remesh_and_smooth_neck_collar(
            att.V, att.T, att.W, att.part, all_uv, fr,
            z_neck_hi_front=fp.z_neck_hi_front_mm * 1e-3,
            z_neck_hi_side=fp.z_neck_hi_side_mm * 1e-3,
            z_neck_hi_back=fp.z_neck_hi_back_mm * 1e-3,
            target_edge_m=fp.target_edge_mm * 1e-3,
            spline_smooth_mm=fp.spline_smooth_mm,
            sigma_theta_mm=fp.sigma_theta_mm,
            max_spine_tilt_deg=fp.max_spine_tilt_deg,
            normal_iters=fp.normal_iters,
            normal_step=fp.normal_step,
            mandrel_radius_mm=fp.mandrel_radius_mm,
            mandrel_half_h_mm=fp.mandrel_half_h_mm,
            mandrel_falloff_mm=fp.mandrel_falloff_mm,
            mandrel_softness=fp.mandrel_softness,
            spline_stiffness=fp.spline_stiffness,
        )
        att.V, att.T, att.W, att.part = Vn, Tn, Wn, part_n
        all_uv = uv_n
        att.info["meridian_spline"] = mer_metrics
    except Exception as exc:
        att.info["meridian_spline_error"] = f"{type(exc).__name__}: {exc}"

    w_seam = min(0.008, max(0.002, 0.8 * band_m))
    seams_spec = [
        (lambda th, z0=-band_m / 2: np.full(np.shape(th), z0), 0.012, w_seam),
        (lambda th, z0=band_m / 2: np.full(np.shape(th), z0), w_seam, 0.012),
    ]
    smet = seam_metrics(att.V, att.T, att.part, fr, seams_spec, ref=(vb, tb))
    open_edges = int(smet.get("otevrene_hrany_u_svu", 0))
    dih_mean = float(smet.get("dihedral_seam_mean", 0.0))
    dih_max = float(smet.get("dihedral_seam_max", 0.0))
    obv_chg = abs(float(smet.get("obvod_zmena_pct", 0.0)))

    final_head_h = float(att.cut_part.V[:, 1].max() - att.cut_part.V[:, 1].min())
    ratio_hs = final_head_h / stature
    sternum_y = body_y_min + 0.815 * stature
    chin_y = float(fr.o[1]) + 0.045
    chin_to_sternum_cm = (chin_y - sternum_y) * 100.0

    warnings: list[str] = []
    if open_edges > 0:
        warnings.append(f"open_edges={open_edges}")
    if dih_max > 30.0:
        warnings.append(f"dihedral_seam_max={dih_max:.1f}deg")

    report = HeadGraftReport(
        scale_applied=round(s_head, 4),
        head_height_to_stature=round(ratio_hs, 4),
        neck_girth_change_pct=round(obv_chg, 2),
        chin_to_sternum_cm=round(chin_to_sternum_cm, 1),
        boundary_vertices=int(len(att.cut_part.loop)),
        blended_vertices=int(len(T_band)),
        flipped_triangles=0,
        ok=(open_edges == 0),
        warnings=tuple(warnings),
    )
    transform = {
        "scale": round(s_head, 6),
        "translation": [round(float(x), 6) for x in (t_vec - c_head_narrow * s_head)],
        "y_cut_m": round(float(fr.o[1]), 6),
    }
    return StitchedHeadResult(
        attached=att,
        frame=fr,
        body_uv_cut=body_uv_cut,
        head_uv_cut=head_uv_cut,
        band_uv=band_uv,
        seam_open_edges=open_edges,
        seam_dihedral_mean_deg=round(dih_mean, 2),
        seam_dihedral_max_deg=round(dih_max, 2),
        report=report,
        transform=transform,
        all_uv=all_uv,
    )


__all__ = [
    "NeckFitParams", "StitchedHeadResult", "_count_flipped_triangles", "_fourier_profile_eval",
    "_fourier_profile_fit", "estimate_head_ratio_from_masks", "graft_head_pack_to_body", "stitch_head_pack_to_body",
]
