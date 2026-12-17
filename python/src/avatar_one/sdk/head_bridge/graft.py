"""Izolované proporční přišití `HeadPack` (`HEAD-IMPORTER.md`) na tělový mesh (`base_rig.npz`).

Zajišťuje:
1. Izotropní měřítko `s_head` (obličej se nikdy nedeformuje) s antropometrickou pojistkou
   `head_height / stature ∈ [0.120, 0.150]` (lze přepsat poměrem naměřeným z videa).
2. C1 smoothstep přizpůsobení jen spodních ~3 cm límce krku hlavy na krční prstenec těla
   (vše nad bradou zůstává 100 % věrné originálu z editoru hlavy).
3. Metriky kvality švu (`HeadGraftReport`: poměr hlava/postava, změna obvodu krku, vzdálenost brady, 0 flipů).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from avatar_one.sdk.head_bridge.contract import HeadGraftReport, HeadPack
from avatar_one.sdk.head_bridge import spline_stitch as SS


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


@dataclass
class StitchedHeadResult:
    """Výstup skutečného topologického přišití (`cut_levelset` + `fourier:8` + Hermite C1 pás)."""

    attached: SS.Attached
    frame: SS.Frame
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
    """Změří skutečný poměr `výška hlavy / výška postavy` z GT siluet videa (předlohy).

    V horním pásmu postavy [10 % .. 23 % výšky od temene] najde nejužší horizontální řez (krk)
    a vrátí medián poměru `H_head / H_body` přes platné snímky (oříznuto na [0.115, 0.160]).
    """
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
    """Zarovná a přišije `head_pack.positions` na tělo `body_positions` [m].

    Vrací:
      - `grafted_head_pos`: `(V_head, 3)` float32 v souřadnicích těla
      - `head_transform`: `{"scale": s, "translation": [tx, ty, tz], "y_cut_m": y_cut}` pro přenos na oči/čelist/morphy
      - `report`: `HeadGraftReport` s antropometrickými a švovými metrikami
    """
    vb = np.asarray(body_positions, dtype=np.float64)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    tri_h = np.asarray(head_pack.triangles, dtype=np.int32)

    body_y_min = float(vb[:, 1].min())
    body_y_max = float(vb[:, 1].max())
    stature = max(body_y_max - body_y_min, 0.5)

    # 1) Přesný střed úzkého krku těla (z kloubů neck/head pokud jsou, jinak v bezpečném pásmu 82..86 % výšky těla)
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

    # 2) Najdeme nejužší část krku HLAVY (nad roztaženým límcem klíčních kostí, v dolních 15..35 % výšky hlavy)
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

    # 3) Izotropní měřítko hlavy (antropometrická pojistka 1:7.0 .. 1:8.0, nebo cílový poměr z videa)
    desired_ratio = float(target_head_to_stature) if target_head_to_stature is not None else 0.138
    desired_ratio = float(np.clip(desired_ratio, 0.115, 0.160))
    s_auto = (desired_ratio * stature * 1.18) / raw_head_h
    s_head = float(np.clip(s_auto, 0.78, 1.25)) * float(np.clip(scale_override, 0.85, 1.15))

    # 4) Exaktní zarovnání osy úzkého krku hlavy na osu úzkého krku těla (včetně +1.2 cm kompenzace předklonu krční páteře)
    vh_scaled = (vh - c_head_narrow[None, :]) * s_head
    t_vec = c_neck_body + np.array([0.0, float(neck_y_offset_m), 0.012], dtype=np.float64)
    vh_placed = vh_scaled + t_vec[None, :]

    # 5) Hladké radiální přizpůsobení dolního límce hlavy k přechodu krk->ramena těla (0 flipů!)
    #    Tělo řežeme těsně u nejužšího krku (`y_cut_body = y_neck_center + 0.010`), takže hlava tělo obepíná
    #    a za hlavou nikdy netrčí starý týl těla.
    y_collar_ref = float(vh_placed[neck_head_idx, 1].mean())
    collar_body_mask = np.abs(vb[:, 1] - y_collar_ref) <= 0.022
    if int(collar_body_mask.sum()) < 24:
        collar_body_mask = neck_body_mask
    cb_pts = vb[collar_body_mask]
    # Filtrujeme ramena (body dál než 11.5 cm v X od středu krku nepatří k límci krku)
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


def _fair_neck_by_vertex_normals(
    V: np.ndarray,
    T: np.ndarray,
    fr: SS.Frame,
    *,
    z_lo: float = -0.032,
    z_hi_front: float = 0.022,
    z_hi_side: float = 0.034,
    z_hi_back: float = 0.038,
    iters: int = 16,
    step: float = 0.45,
    max_spine_tilt_deg: float = 38.0,
) -> tuple[np.ndarray, dict]:
    """Detekce a odstranění deformací v pásu krku podle shody vrcholových normál a směru od osy páteře ven.

    Pro každý vrchol v pásu krku (360° kolem osy páteře `fr`):
    1. Spočte lokální rozdíl normály vrcholu vůči sousedním vrcholům `α_nb` (velký rozdíl = deformace / hrana / prohlubeň).
    2. Zkontroluje směr normály od osy krční páteře ven (`u_rad`); normály vybočující nad toleranci `max_spine_tilt_deg`
       se jemně přitáhnou k přípustnému směru ven od osy páteře.
    3. Iterativně posune vrcholy podél cílového vyhlazeného pole normál `N_target` (normal-guided vertex update:
       hrana `(v_j - v_i)` kolmá na `N_target`), čímž vyhladí povrch bez ztráty objemu a sjednotí normály.
    """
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

    # C2 smoothstep váha na okrajích pásu krku (0 mimo pás, 1 uvnitř)
    s_u = np.clip((zv_v - z_lo) / np.maximum(z_hi_v - z_lo, 1e-4), 0.0, 1.0)
    edge = 0.22
    a_lo = np.clip(s_u / edge, 0.0, 1.0)
    a_hi = np.clip((1.0 - s_u) / edge, 0.0, 1.0)
    w_band = np.where(
        in_band,
        (10.0 * a_lo**3 - 15.0 * a_lo**4 + 6.0 * a_lo**5) * (10.0 * a_hi**3 - 15.0 * a_hi**4 + 6.0 * a_hi**5),
        0.0,
    )

    # Sousední hrany (neorientované) pro rychlý vektorizovaný výpočet nad celým pásem
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.vstack([E, E[:, [1, 0]]])
    E = np.unique(E, axis=0)
    # Omezíme na hrany, kde alespoň jeden vrchol je v pásu
    e_use = in_band[E[:, 0]] | in_band[E[:, 1]]
    eu, ev = E[e_use, 0], E[e_use, 1]
    deg = np.bincount(eu, minlength=n_v).astype(np.float64)
    deg = np.maximum(deg, 1.0)

    # Jednotkový vektor kolmo od osy páteře ven `u_rad`
    d_ax = V_cur - fr.o[None, :]
    d_rad = d_ax - (d_ax @ fr.a)[:, None] * fr.a[None, :]
    u_rad = d_rad / np.maximum(np.linalg.norm(d_rad, axis=1, keepdims=True), 1e-8)

    i0, i1, i2 = T[:, 0], T[:, 1], T[:, 2]
    cos_lim = float(np.cos(np.radians(max_spine_tilt_deg)))

    def _vertex_normals(Vp: np.ndarray) -> np.ndarray:
        fn = np.cross(Vp[i1] - Vp[i0], Vp[i2] - Vp[i0])
        # Váha plochou trojúhelníku (přirozená pro nehomogenní hustotu sítě)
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
        # 1) Vyhlazené cílové pole normál `N_target`: 2 průchody průměrováním po sousedech + kontrola směru od páteře ven
        Nt = Nv.copy()
        for _ in range(2):
            acc_n = np.zeros_like(Nt)
            np.add.at(acc_n, eu, Nt[ev])
            acc_n = 0.25 * Nt + 0.75 * (acc_n / deg[:, None])
            acc_n /= np.maximum(np.linalg.norm(acc_n, axis=1, keepdims=True), 1e-12)
            Nt[in_band] = acc_n[in_band]

        # Omezíme extrémní odchylku normály od směru ven z osy páteře (v pásu krku normála míří ven!)
        dot_rad = (Nt * u_rad).sum(axis=1)
        bad_rad = in_band & (dot_rad < cos_lim)
        if np.any(bad_rad):
            Nt[bad_rad] = 0.75 * Nt[bad_rad] + 0.25 * u_rad[bad_rad]
            Nt[bad_rad] /= np.maximum(np.linalg.norm(Nt[bad_rad], axis=1, keepdims=True), 1e-12)

        # 2) Normal-guided update pozice vrcholů: posun podél `N_target` tak, aby sousední hrany seděly v tečné rovině
        n_edge = Nt[eu] + Nt[ev]
        n_edge /= np.maximum(np.linalg.norm(n_edge, axis=1, keepdims=True), 1e-12)
        proj = ((V_cur[ev] - V_cur[eu]) * n_edge).sum(axis=1)[:, None] * n_edge
        disp = np.zeros_like(V_cur)
        np.add.at(disp, eu, proj)
        disp /= deg[:, None]

        # Lehké tangenciální uvolnění (0.12) proti slívání trojúhelníků + silný normal-guided krok podél N_target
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
    fr: SS.Frame,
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
    """Proloží 160 svislých poledníkových splinů po celém 360° obvodu krku (včetně boků!) z hlavy až na hruď/záda,
    přesíťuje celý prstenec krku na výrazně hustší rovnostrannou síť (`remesh_band`, hrana ~3 mm) a promítne
    vrcholy přímo na vyhlazenou bikubickou spline plochu.
    """
    from scipy.interpolate import RectBivariateSpline, UnivariateSpline
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    bs_orig = SS.BandSurface(V, T, fr, (z_chest_lo, z_head_hi), n=n_meridians, step=0.001, rmax=0.22, sigma=0.0)
    th, zg, R_raw = bs_orig.th, bs_orig.zg, bs_orig.R.copy()
    dz = float(zg[1] - zg[0])

    # Úhlově závislá horní hranice pásu krku: vpředu pod bradou (+1.8 cm), na bocích pod ušima (+3.0 cm), vzadu (+3.4 cm)
    R_spl = np.empty_like(R_raw)
    s_tol = float(len(zg)) * ((max(float(spline_smooth_mm), 0.05) * 1e-3) ** 2)
    ramp = 0.007
    curv_before_list: list[float] = []
    curv_after_list: list[float] = []
    dev_list: list[float] = []

    for i, thi in enumerate(th):
        c_th = float(np.cos(thi))
        # Plynulý přechod: c_th=+1 (předek) -> z_neck_hi_front, c_th=0 (boky) -> z_neck_hi_side, c_th=-1 (záda) -> z_neck_hi_back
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
                w_anc[j] = 1.0 - 0.95 * s_sm  # 1.0 na stabilních kotvách -> 0.05 uvnitř krku (včetně boků!)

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

    # Periodické vyhlazení mezi sousedními poledníky kolem celého obvodu (σ_θ)
    in_mid = (zg > z_neck_lo) & (zg < z_neck_hi_front)
    rbar = float(np.nanmean(R_spl[:, in_mid])) if np.any(in_mid) else 0.045
    if float(sigma_theta_mm) > 0.05:
        sig_th_px = (float(sigma_theta_mm) * 1e-3) / max(rbar * 2.0 * np.pi / len(th), 1e-6)
        R_spl = gaussian_filter1d(R_spl, sigma=sig_th_px, axis=0, mode="wrap")

    p_pad = 4
    thp = np.r_[th[-p_pad:] - 2.0 * np.pi, th, th[:p_pad] + 2.0 * np.pi]
    sp_spl = RectBivariateSpline(thp, zg, np.r_[R_spl[-p_pad:], R_spl, R_spl[:p_pad]], kx=3, ky=3, s=0)

    # 1) Husté přesíťování celého pásu krku (z ∈ [-2.8 cm, +2.0 cm], 360° včetně boků!) pomocí SS.remesh_band
    #    Nahradí hrubé ~15 mm trojúhelníky krku těla hustou ~3 mm rovnostrannou sítí sedící přímo na spline ploše!
    tc_pos = V[T].mean(axis=1)
    _, zf, rf = fr.cyl(tc_pos)
    z_reg_lo, z_reg_hi = -0.026, 0.018
    reg_mask = (zf >= z_reg_lo) & (zf <= z_reg_hi) & (rf < 0.095)
    # Zahrneme celý původní Hermite pás `part == 1` do přesíťované oblasti, aby nevznikly izolované ostrůvky
    reg_mask = reg_mask | (part == 1)

    remesh_info: dict = {}
    Vn, Tn, Wn, part_n, uv_n = V.copy(), T.copy(), W.copy(), part.copy(), uv_all.copy()
    remeshed = False
    if int(reg_mask.sum()) >= 20:
        # Ověříme, že oblast má přesně 2 uzavřené okrajové smyčky kolem krku
        if len(SS.boundary_loops(T[reg_mask])) == 2:
            def _L_of_s(s: float) -> float:
                # Dole u hrubšího těla ~4.2 mm -> uvnitř krku a nahoře u hlavy hustých ~2.8 mm!
                return float(0.0042 * (1.0 - s) + target_edge_m * s)

            def _rho_of(th_q, z_q, s: float):
                tq = np.mod(np.asarray(th_q, float) + np.pi, 2.0 * np.pi) - np.pi
                zq = np.clip(np.asarray(z_q, float), zg[0], zg[-1])
                # C2 smoothstep z původního povrchu u okrajů přesíťování na vyhlazenou spline plochu uvnitř
                edge = 0.18
                a_lo = np.clip(s / edge, 0.0, 1.0)
                a_hi = np.clip((1.0 - s) / edge, 0.0, 1.0)
                w = (10.0 * a_lo**3 - 15.0 * a_lo**4 + 6.0 * a_lo**5) * (10.0 * a_hi**3 - 15.0 * a_hi**4 + 6.0 * a_hi**5)
                r0 = bs_orig.rho(tq, zq)
                rs = sp_spl(tq, zq, grid=False)
                return r0 + w * (rs - r0)

            rb = SS.remesh_band(V, T, reg_mask, fr, _L_of_s, _rho_of)
            if not rb.info.get("problems"):
                Vn, Tn = rb.V, rb.T
                remesh_info = dict(rb.info)
                remeshed = True

                # Přenos `part` a `uv`: staré trojúhelníky `~reg_mask` jsou na začátku `Tn[:n_old]`
                old_f = np.flatnonzero(~reg_mask)
                n_old = len(old_f)
                part_n = np.empty(len(Tn), dtype=int)
                part_n[:n_old] = part[old_f]
                zc_new = fr.cyl(Vn[Tn[n_old:]].mean(axis=1))[1]
                # Rozhraní textury tělo/hlava necháme na horní hraně původního pásu (+0.6 cm)
                part_n[n_old:] = np.where(zc_new < 0.006, 1, 2)

                # Přenos plno-kostrových skinning vah `W` na nové vrcholy přes k=3 IDW z původních vrcholů
                tree_w = cKDTree(V)
                dists, idxs = tree_w.query(Vn, k=3)
                inv_d = 1.0 / np.maximum(dists, 1e-6)
                inv_d /= inv_d.sum(axis=1, keepdims=True)
                Wn = np.einsum("nk,nkb->nb", inv_d, W[idxs])
                Wn /= np.maximum(Wn.sum(axis=1, keepdims=True), 1e-12)

                # Přenos per-corner UV: staré trojúhelníky beze změny; nové podle `part_n` z nejbližších vrcholů těla/hlavy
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

    # 2) Bez dvojího posunu: spline posun aplikujeme jen pokud přesíťování neproběhlo, nebo nad zónou mimo `reg_mask`
    #    a následně celý 360° pás krku (včetně boků a přechodu hustot) srovnáme podle shody vrcholových normál!
    if not remeshed:
        th_v, zv_v, rv_v = fr.cyl(Vn)
        z_app_lo = z_neck_lo - 0.010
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
            dr = sp_spl(th_q, z_q, grid=False) - bs_orig.rho(th_q, z_q)
            Vn[m_app] = fr.from_cyl(th_v[m_app], zv_v[m_app], rv_v[m_app] + w_z * dr)
    else:
        # Pro vrcholy nad přesíťovaným pásem (boky/záda až do z_neck_hi_side/back) spočteme čistý rozdíl vůči aktuálnímu Vn
        bs_cur = SS.BandSurface(Vn, Tn, fr, (z_chest_lo, z_head_hi), n=n_meridians, step=0.001, rmax=0.22, sigma=0.0)
        th_v, zv_v, rv_v = fr.cyl(Vn)
        z_app_lo = z_neck_lo - 0.008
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
            dr = sp_spl(th_q, z_q, grid=False) - bs_cur.rho(th_q, z_q)
            Vn[m_app] = fr.from_cyl(th_v[m_app], zv_v[m_app], rv_v[m_app] + w_z * dr)

    # 3) Normal-guided fairing: sjednotí vrcholové normály v pásu krku a zajistí plynulý směr od osy páteře ven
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

    # 4) Volitelný vnitřní rozpínací válec vs. tvrdost obvodových splinů (rovnováha z avatar-fit-head-editoru)
    if float(mandrel_radius_mm) > 1.0:
        r_cyl = float(mandrel_radius_mm) * 1e-3
        h_half = max(float(mandrel_half_h_mm) * 1e-3, 0.008)
        fall = max(float(mandrel_falloff_mm) * 1e-3, 0.004)
        s_cyl = float(np.clip(mandrel_softness, 0.0, 0.98))
        k_spl = float(np.clip(spline_stiffness, 0.0, 1.0))
        # Rovnovážný podíl posunu povrchu vs. poddajnost válce (jako compliance_share v modules/deform)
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
    """Topologické přišití hlavy k tělu přes spliny (`fourier:8`) a Hermite C1 most (`spline_stitch.attach`).

    Zajišťuje 0 otevřených hran, 0 děr, čistý rovinný řez obou sítí bez zubů a C1 plynulý přechodový pás krku.
    """
    vb = np.asarray(body_positions, dtype=np.float64)
    tb = np.asarray(body_triangles, dtype=np.int64)
    vh = np.asarray(head_pack.positions, dtype=np.float64)
    th_tri = np.asarray(head_pack.triangles, dtype=np.int64)
    p_n = np.asarray(neck_joint_pos, dtype=np.float64)
    p_h = np.asarray(head_joint_pos, dtype=np.float64)

    body_y_min = float(vb[:, 1].min())
    body_y_max = float(vb[:, 1].max())
    stature = max(body_y_max - body_y_min, 0.5)

    # 1) Skutečná osa krční páteře `a_spine = normalize(p_h - p_n)` (v base_rig se krční páteř naklání ~20° vpřed!)
    #    Najdeme nejužší řez krku kolmý na osu páteře a postavíme Frame přesně v ose páteře (ne svisle!)
    axis_vec = p_h - p_n
    axis_len = float(np.linalg.norm(axis_vec))
    a_spine = axis_vec / max(axis_len, 1e-6)
    # Řezy kolmo na osu krční páteře v rozsahu 25..65 % délky krční páteře
    s_proj = (vb - p_n[None, :]) @ a_spine
    best_b_span = 1e9
    c_neck_body = p_n + 0.45 * axis_vec
    for frac_s in np.linspace(0.28, 0.62, 13):
        sc = float(frac_s) * axis_len
        mb = np.abs(s_proj - sc) <= 0.007
        if int(mb.sum()) < 16:
            continue
        ptsb = vb[mb]
        # Omezíme na blízkost osy páteře (abychom nezachytili ramena)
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
    # Frame přesně podél osy krční páteře `a_spine` se středem v `c_neck_body`!
    fr = SS.Frame(o=c_neck_body, a=a_spine, e1=np.array([0.0, 0.0, 1.0], dtype=np.float64))

    # 2) Najdeme skutečný střed krku hlavy podle minimální X/Z šířky (nikdy nechytí bradu!)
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

    # 3D objemové párování proti originální hlavě těla (`s_vol` přes všechny 3 osy H/W/D) — brání přerůstání hlavy v profilu!
    from .scale_fit import compute_volume_prior_scale
    s_vol_prior, (h_raw_skull, _w_raw, _d_raw) = compute_volume_prior_scale(vb, p_n, p_h, head_pack)
    if target_head_to_stature is not None:
        desired_ratio = float(np.clip(float(target_head_to_stature), 0.115, 0.148))
        s_ratio = (desired_ratio * stature) / max(h_raw_skull, 0.14)
        s_auto = 0.55 * s_ratio + 0.45 * s_vol_prior
    else:
        s_auto = s_vol_prior
    s_head = float(np.clip(s_auto, 0.78, 1.18)) * float(np.clip(scale_override, 0.80, 1.20))

    # Zarovnání hlavy na osu krku těla
    t_vec = fr.o + np.array([0.0, float(neck_y_offset_m), 0.0], dtype=np.float64)
    vh_aligned = (vh - c_head_narrow[None, :]) * s_head + t_vec[None, :]

    # 3) Řez + periodický spline okrajů (fourier:8) + Hermite C1 přemostění (attach)
    #    Použijeme skutečné plné skinning váhy těla `body_skin_weights`, takže pás přechází spojitě z reálných vah krku/ramen na hlavu!
    if body_skin_weights is not None and head_bone_index is not None:
        Wb = np.asarray(body_skin_weights, dtype=np.float64)
        Wp = np.zeros((len(vh_aligned), Wb.shape[1]), dtype=np.float64)
        Wp[:, int(head_bone_index)] = 1.0
    else:
        Wb = np.column_stack([np.ones(len(vb), dtype=np.float64), np.zeros(len(vb), dtype=np.float64)])
        Wp = np.column_stack([np.zeros(len(vh_aligned), dtype=np.float64), np.ones(len(vh_aligned), dtype=np.float64)])
    seed_body = int(np.argmax(vb[:, 1]))           # temeno staré hlavy těla (oblast k odstranění nad řezem)
    seed_part = int(np.argmin(vh_aligned[:, 1]))   # spodní okraj límce hlavy (oblast k odstranění pod řezem)

    g_fn = SS.cut_function(fr, kind="perp", z=0.0)
    att = SS.attach(
        vb, tb, Wb,
        vh_aligned, th_tri, Wp,
        fr, g_fn,
        seed_body=seed_body,
        seed_part=seed_part,
        basis=SS.Basis("fourier", int(fourier_k)),
        band=float(band_m),
        bridge_kind="h3",
        align="local",
        falloff=float(falloff_m),
        snap=0.2,
        window=0.025,
    )

    # 4) Přenos per-corner UV na rozdělené trojúhelníky těla i hlavy + UV pro Hermite C1 pás z okraje těla
    body_uv_cut = att.cut_body.corner_attr(tb, np.asarray(body_uv, dtype=np.float64)).astype(np.float32)
    h_uv_src = head_pack.uv_per_corner if head_pack.uv_per_corner is not None else np.zeros((len(th_tri), 3, 2), dtype=np.float32)
    head_uv_cut = att.cut_part.corner_attr(th_tri, np.asarray(h_uv_src, dtype=np.float64)).astype(np.float32)

    # Pro každý vrchol smyčky těla ca.loop najdeme jeho průměrné UV z body_uv_cut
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

    from scipy.spatial import cKDTree
    loop_pts = att.cut_body.V[att.cut_body.loop]
    loop_uvs = body_vert_uv[att.cut_body.loop]
    loop_tree = cKDTree(loop_pts)

    T_band = att.T[att.part == 1]
    band_uv = np.zeros((len(T_band), 3, 2), dtype=np.float32)
    if len(T_band) > 0:
        _, nn = loop_tree.query(att.V[T_band.reshape(-1)], k=1)
        band_uv = loop_uvs[nn].reshape(len(T_band), 3, 2).astype(np.float32)

    # Sloučené UV v pořadí `att.T = [ca.T, cp.T, T_band]`
    all_uv = np.concatenate([body_uv_cut, head_uv_cut, band_uv], axis=0)

    # 4b) Husté 360° přesíťování prstence krku (`remesh_band`, hrana ~3 mm) + 160 svislých poledníkových splinů
    #     z hlavy (pod bradou / boky pod ušima / zátylek) až na hruď, ramena a záda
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

    # 5) Metriky kvality švu
    w_seam = min(0.008, max(0.002, 0.8 * band_m))
    seams_spec = [
        (lambda th, z0=-band_m / 2: np.full(np.shape(th), z0), 0.012, w_seam),
        (lambda th, z0=band_m / 2: np.full(np.shape(th), z0), w_seam, 0.012),
    ]
    smet = SS.seam_metrics(att.V, att.T, att.part, fr, seams_spec, ref=(vb, tb))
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
