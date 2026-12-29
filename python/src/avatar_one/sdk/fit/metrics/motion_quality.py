"""Objektivní metriky kvality 3D pohybu: otáčení na místě, přešlapování, ryv, skluz, opora a zdvih kroku.

Sémantický port `ithaca_nn/motion_quality.py` a pohybových metrik z `ithaca_nn/video_eval.py`
adaptovaný na kanonický rámec `avatar-one` (`sdk.core`: osa +Y nahoru, příp. obecná normála podlahy `floor_n`).
Modul leží v `sdk/fit/metrics` a importuje výhradně ze `sdk/core` a standardních vědeckých knihoven.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

YAW_DPS = 240.0
FLIP_DEG = 120.0
STAND_MS = 0.15

MOT_J: tuple[str, ...] = (
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
)
HEAD_KP_NAMES: tuple[str, ...] = ("nose", "eye_l", "eye_r", "ear_l", "ear_r")

# Referenční pásmo ryvu z CMU mocapu při 30 fps: 0,3–1,0 cm/sn.³ = 81–270 m/s³; < 40,5 m/s³ = přehlazeno
RYV_MOCAP_REF_MS3: tuple[float, float] = (0.003 * (30.0 ** 3), 0.010 * (30.0 ** 3))
RYV_OVERSMOOTH_MS3: float = 0.0015 * (30.0 ** 3)

KEYS: tuple[str, ...] = (
    "otocky_100", "predozad_100", "smer_chyba_pct", "zamena_lp_100",
    "stani_mih_100", "stani_noha_ms", "spin_stoj_100", "otoc_bez_kroku_100", "sire_postoje_ptp_cm",
)


def _project_to_floor_frame(
    kp3d: np.ndarray,
    floor_n: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Převede 3D body `(T, K, 3)` do ortonormálního rámce podlahy `(x, y_up, z)` s osou 1 kolmou k podlaze nahoru."""
    pts = np.asarray(kp3d, dtype=np.float64)
    if floor_n is None:
        return pts
    up = np.asarray(floor_n, dtype=np.float64).reshape(3)
    nrm = float(np.linalg.norm(up))
    if not math.isfinite(nrm) or nrm < 1e-8:
        return pts
    up = up / nrm
    if np.allclose(up, [0.0, 1.0, 0.0], atol=1e-12):
        return pts
    ref_z = np.array([0.0, 0.0, 1.0]) if abs(float(up[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    e_x = np.cross(up, ref_z)
    e_x /= max(float(np.linalg.norm(e_x)), 1e-9)
    e_z = np.cross(e_x, up)
    e_z /= max(float(np.linalg.norm(e_z)), 1e-9)
    basis = np.stack([e_x, up, e_z], axis=0)  # (3, 3)
    return pts @ basis.T


def effective_step_fps(
    frames: np.ndarray | Sequence[int],
    fps: float = 30.0,
    step: int | None = None,
) -> tuple[int, float]:
    """Určí krok snímků `step` a efektivní snímkovou frekvenci `eff_fps`."""
    fps_f = float(fps) if (math.isfinite(float(fps)) and float(fps) > 0.0) else 30.0
    if step is None:
        fr_arr = np.asarray(frames, dtype=np.int64)
        if len(fr_arr) >= 2:
            diffs = np.diff(fr_arr)
            pos = diffs[diffs > 0]
            step_i = max(1, int(round(float(np.median(pos))))) if len(pos) else 1
        else:
            step_i = 1
        # Pokud zdrojové fps ještě nebylo poděleno krokem (např. 60 fps video s krokem 2), přepočti na eff_fps
        eff_fps = (fps_f / float(step_i)) if (step_i > 1 and fps_f >= 20.0 * step_i) else fps_f
        return step_i, eff_fps
    step_i = max(1, int(step))
    return step_i, fps_f / float(step_i)


def ryv_ok_band(ryv_ms3: float) -> str:
    """Zařazení ryvu (m/s³) vůči CMU mocap pásmu (`oversmooth` | `low` | `ok` | `jerky`)."""
    if not np.isfinite(ryv_ms3):
        return ""
    if ryv_ms3 < RYV_OVERSMOOTH_MS3:
        return "oversmooth"
    if ryv_ms3 < RYV_MOCAP_REF_MS3[0]:
        return "low"
    if ryv_ms3 <= RYV_MOCAP_REF_MS3[1]:
        return "ok"
    return "jerky"


def _yaw(kp_f: np.ndarray, ix: dict[str, int], a: str, b: str) -> np.ndarray:
    """Natočení ve vodorovné rovině podlahy `(x, z)` z vektoru `a -> b`, v radiánech."""
    d = kp_f[:, ix[b]] - kp_f[:, ix[a]]
    return np.arctan2(d[:, 2], d[:, 0])


def _wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _count_bouts(mask: np.ndarray, cons: np.ndarray, min_len: int = 2, max_gap: int = 2) -> int:
    """Spočítá souvislé úseky `True` délky >= `min_len` (přemostí mezery <= `max_gap` na souvislých snímcích)."""
    n = len(mask)
    if n == 0:
        return 0
    m = np.asarray(mask, dtype=bool).copy()
    if max_gap > 0 and n >= 3:
        i = 0
        while i < n:
            if not m[i]:
                j = i
                while j < n and not m[j]:
                    j += 1
                if i > 0 and j < n and (j - i) <= max_gap and cons[i - 1 : j].all():
                    m[i:j] = True
                i = j
            else:
                i += 1
    bouts = 0
    run = 0
    for i in range(n):
        if i > 0 and not cons[i - 1]:
            if run >= min_len:
                bouts += 1
            run = 0
        if m[i]:
            run += 1
        else:
            if run >= min_len:
                bouts += 1
            run = 0
    if run >= min_len:
        bouts += 1
    return bouts


def quality(
    kp3d: np.ndarray, frames: np.ndarray | Sequence[int], names: Sequence[str],
    fps: float = 30.0, ref: np.ndarray | None = None, *,
    floor_n: np.ndarray | Sequence[float] | None = None, step: int | None = None,
) -> dict:
    """Metriky otáčení na místě, převracení přední/zadní strany, přešlapování a počtu kroků."""
    kp_f = _project_to_floor_frame(kp3d, floor_n=floor_n)
    fr = np.asarray(frames, dtype=np.int64)
    ix = {n: i for i, n in enumerate(names)}
    out: dict = {k: np.nan for k in KEYS}
    out.update({"stupne_na_krok": None, "kroky_n": 0, "spin_stoj_frames": 0, "otoc_bez_kroku_windows": 0, "n": int(len(fr))})
    if len(fr) < 3:
        return out

    step_i, eff_fps = effective_step_fps(fr, fps=fps, step=step)
    cons = np.diff(fr) == step_i
    nc = max(1, int(cons.sum()))

    yp = _yaw(kp_f, ix, "hip_r", "hip_l")
    yt = _yaw(kp_f, ix, "shoulder_r", "shoulder_l")
    dp, dt = np.abs(_wrap(np.diff(yp))), np.abs(_wrap(np.diff(yt)))
    rate = np.degrees(np.maximum(dp, dt)) * eff_fps
    out["otocky_100"] = 100.0 * float(((rate > YAW_DPS) & cons).sum()) / nc

    c2 = cons[:-1] & cons[1:]
    d2 = np.degrees(np.abs(_wrap(yp[2:] - yp[:-2])))
    d1 = np.degrees(dp)
    flip = (d1 > FLIP_DEG) & cons
    flip[:-1] |= (d2 > FLIP_DEG) & c2 & ~flip[1:]
    out["predozad_100"] = 100.0 * float(flip.sum()) / nc

    if ref is not None:
        ref_f = _project_to_floor_frame(ref, floor_n=floor_n)
        yr = _yaw(ref_f, ix, "hip_r", "hip_l")
        out["smer_chyba_pct"] = 100.0 * float((np.degrees(np.abs(_wrap(yp - yr))) > 90.0).mean())

    A = kp_f[:, [ix["ankle_l"], ix["ankle_r"]]]
    same = np.linalg.norm(A[1:] - A[:-1], axis=-1).sum(-1)
    cross = np.linalg.norm(A[1:] - A[:-1, ::-1], axis=-1).sum(-1)
    out["zamena_lp_100"] = 100.0 * float(((cross < 0.5 * same) & (same > 0.10) & cons).sum()) / nc

    pel = 0.5 * (kp_f[:, ix["hip_l"]] + kp_f[:, ix["hip_r"]])
    vp = np.zeros(len(fr), dtype=np.float64)
    vp[1:] = np.linalg.norm(np.diff(pel, axis=0), axis=-1) * eff_fps
    vp[0] = vp[1]
    vp[1:][~cons] = np.inf
    k_win = min(7, len(vp))
    vps = np.convolve(np.where(np.isfinite(vp), vp, 9.0), np.ones(k_win) / k_win, mode="same")
    st = vps < STAND_MS

    F = kp_f[:, [ix[n] for n in ("heel_l", "heel_r", "toe_l", "toe_r")]]
    vf = np.zeros(F.shape[:2], dtype=np.float64)
    vf[1:] = np.linalg.norm(np.diff(F[..., [0, 2]], axis=0), axis=-1) * eff_fps
    vf[0] = vf[1]
    low = F[..., 1].min(axis=0)
    c = ((F[..., 1] - low[None]) < 0.05) & (vf < 0.5)
    noha = np.stack([c[:, 0] | c[:, 2], c[:, 1] | c[:, 3]], axis=-1)
    ch = (noha[1:] != noha[:-1]).any(axis=-1) & cons & st[1:] & st[:-1]
    ns = max(1, int((cons & st[1:] & st[:-1]).sum()))
    out["stani_mih_100"] = 100.0 * float(ch.sum()) / ns if st.any() else np.nan
    vstand = vf[1:][cons & st[1:]]
    out["stani_noha_ms"] = float(np.median(vstand)) if len(vstand) else np.nan

    hip_vec = kp_f[:, ix["hip_l"]] - kp_f[:, ix["hip_r"]]
    hip_u = hip_vec / np.maximum(np.linalg.norm(hip_vec, axis=-1, keepdims=True), 1e-6)
    ank_vec = kp_f[:, ix["ankle_l"]] - kp_f[:, ix["ankle_r"]]
    out["sire_postoje_ptp_cm"] = float(np.ptp((ank_vec * hip_u).sum(axis=-1)) * 100.0)

    # Rotace stojících chodidel (spin_stoj_100): pata -> špička při rychlosti < 0,12 m/s a u podlahy (< 5 cm nad p5)
    mid_l = 0.5 * (kp_f[:, ix["heel_l"]] + kp_f[:, ix["toe_l"]])
    mid_r = 0.5 * (kp_f[:, ix["heel_r"]] + kp_f[:, ix["toe_r"]])
    low_l = np.minimum(kp_f[:, ix["heel_l"], 1], kp_f[:, ix["toe_l"], 1])
    low_r = np.minimum(kp_f[:, ix["heel_r"], 1], kp_f[:, ix["toe_r"], 1])
    floor_h = float(np.percentile(np.concatenate([low_l, low_r]), 5))
    spin_sum = 0.0
    g_any = np.zeros(len(fr) - 1, dtype=bool)
    for h_nm, t_nm, mid_f, low_f in (
        ("heel_l", "toe_l", mid_l, low_l),
        ("heel_r", "toe_r", mid_r, low_r),
    ):
        yf = _yaw(kp_f, ix, h_nm, t_nm)
        dyf_deg = np.degrees(np.abs(_wrap(np.diff(yf))))
        vf_step = np.linalg.norm(np.diff(mid_f[:, [0, 2]], axis=0), axis=-1) * eff_fps
        near_f = (low_f - floor_h) < 0.05
        g_step = cons & near_f[:-1] & near_f[1:] & (vf_step < 0.12)
        g_any |= g_step
        spin_sum += float(dyf_deg[g_step].sum())
    out["spin_stoj_100"] = 100.0 * spin_sum / (2.0 * nc)
    out["spin_stoj_frames"] = int(g_any.sum())

    # Otočka bez kroku (otoc_bez_kroku_100): okna 0,5 s (krok 1/2 okna), |Δyaw pánve| > 15° a obě chodidla < 12 cm
    win = max(2, int(round(0.5 * eff_fps)))
    stride = max(1, win // 2)
    n_eval_win = 0
    n_spin_win = 0
    if len(fr) > win:
        for t0 in range(0, len(fr) - win, stride):
            t1 = t0 + win
            if not cons[t0:t1].all():
                continue
            n_eval_win += 1
            dy_pel = abs(float(np.degrees(np.sum(_wrap(np.diff(yp[t0 : t1 + 1]))))))
            if dy_pel <= 15.0:
                continue
            disp_l = float(np.linalg.norm(mid_l[t0 : t1 + 1, [0, 2]] - mid_l[t0, [0, 2]], axis=-1).max())
            disp_r = float(np.linalg.norm(mid_r[t0 : t1 + 1, [0, 2]] - mid_r[t0, [0, 2]], axis=-1).max())
            if disp_l < 0.12 and disp_r < 0.12:
                n_spin_win += 1
    out["otoc_bez_kroku_100"] = 100.0 * float(n_spin_win) / nc
    out["otoc_bez_kroku_windows"] = int(n_eval_win)

    # Stupně otočení pánve na krok (stupne_na_krok + kroky_n) při celkovém |Δyaw pánve| >= 30°
    dyp = _wrap(np.diff(yp))
    total_yaw_deg = 0.0
    run_s = 0
    for i in range(len(fr)):
        if i == len(fr) - 1 or not cons[i]:
            if i > run_s:
                unw = np.concatenate([[0.0], np.cumsum(dyp[run_s:i])])
                total_yaw_deg += float(np.degrees(np.ptp(unw)))
            run_s = i + 1

    gr_thr = 0.45 / max(eff_fps, 1.0)  # 1,5 cm/snímek při 30 fps
    disp_f_l, disp_f_r = np.zeros(len(fr), dtype=np.float64), np.zeros(len(fr), dtype=np.float64)
    disp_f_l[1:] = np.linalg.norm(np.diff(mid_l[:, [0, 2]], axis=0), axis=-1)
    disp_f_r[1:] = np.linalg.norm(np.diff(mid_r[:, [0, 2]], axis=0), axis=-1)
    disp_f_l[0], disp_f_r[0] = disp_f_l[1], disp_f_r[1]
    disp_f_l[1:][~cons] = disp_f_r[1:][~cons] = np.inf
    gr_l, gr_r = disp_f_l < gr_thr, disp_f_r < gr_thr
    lift_l, lift_r = low_l - floor_h, low_r - floor_h

    w_mv = max(2, int(round(0.35 * eff_fps)))
    h_mv_l, h_mv_r = np.zeros(len(fr), dtype=np.float64), np.zeros(len(fr), dtype=np.float64)
    for t in range(len(fr)):
        t_lo = max(0, t - w_mv)
        if t > t_lo and cons[t_lo:t].all():
            h_mv_l[t] = float(np.linalg.norm(mid_l[t, [0, 2]] - mid_l[t_lo, [0, 2]]))
            h_mv_r[t] = float(np.linalg.norm(mid_r[t, [0, 2]] - mid_r[t_lo, [0, 2]]))
    kroky_n = _count_bouts(gr_r & ((lift_l > 0.03) | (h_mv_l > 0.08)), cons) + _count_bouts(gr_l & ((lift_r > 0.03) | (h_mv_r > 0.08)), cons)
    out["kroky_n"] = int(kroky_n)
    out["stupne_na_krok"] = float(min(total_yaw_deg / max(kroky_n, 1), 720.0)) if total_yaw_deg >= 30.0 else None
    return out


def agg(rows: list[dict]) -> dict:
    """Vážený průměr metrik přes segmenty (váha = počet snímků `n`)."""
    nf = sum(int(r.get("n", 0)) for r in rows) or 1
    res: dict = {}
    for k in KEYS:
        v = [(float(r[k]), int(r["n"])) for r in rows if r.get(k) is not None and np.isfinite(r.get(k, np.nan))]
        res[k] = float(sum(a * n for a, n in v) / max(1, sum(n for _, n in v))) if v else np.nan
    snk = [(float(r["stupne_na_krok"]), int(r["n"])) for r in rows if r.get("stupne_na_krok") is not None and np.isfinite(r["stupne_na_krok"])]
    res["stupne_na_krok"] = float(sum(a * n for a, n in snk) / max(1, sum(n for _, n in snk))) if snk else None
    res["kroky_n"] = int(sum(int(r.get("kroky_n", 0) or 0) for r in rows))
    res["spin_stoj_frames"] = int(sum(int(r.get("spin_stoj_frames", 0) or 0) for r in rows))
    res["otoc_bez_kroku_windows"] = int(sum(int(r.get("otoc_bez_kroku_windows", 0) or 0) for r in rows))
    res["n"] = int(nf)
    return res


def ankle_lift_ratio(
    uv_proj: np.ndarray, uv_det: np.ndarray, sc_det: np.ndarray,
    hpx_arr: np.ndarray, kp_names: Sequence[str], min_lift_pct: float = 3.0, min_conf: float = 0.35,
) -> float:
    """Poměr 2D zdvihu kotníku modelu ku 2D zdvihu v `kp2d_det` na švihových snímcích (`zdvih_pomer`)."""
    names = list(kp_names)
    if "ankle_l" not in names or "ankle_r" not in names:
        return float("nan")
    uv_m, uv_d = np.asarray(uv_proj, dtype=np.float64), np.asarray(uv_det, dtype=np.float64)[..., :2]
    sc_a, hpx, thr = np.asarray(sc_det, dtype=np.float64), np.maximum(np.asarray(hpx_arr, dtype=np.float64), 1.0), float(min_lift_pct) / 100.0
    ratios: list[np.ndarray] = []
    for nm in ("ankle_l", "ankle_r"):
        j = names.index(nm)
        valid = (sc_a[:, j] > min_conf) & np.isfinite(uv_d[:, j, 1]) & np.isfinite(uv_m[:, j, 1])
        if valid.sum() < 3:
            continue
        det_v, mod_v = uv_d[:, j, 1], uv_m[:, j, 1]
        det_lift = (float(np.percentile(det_v[valid], 95)) - det_v) / hpx
        mod_lift = (float(np.percentile(mod_v[valid], 95)) - mod_v) / hpx
        swing = valid & (det_lift > thr)
        if swing.any():
            r = np.maximum(mod_lift[swing], 0.0) / det_lift[swing]
            r = r[np.isfinite(r)]
            if len(r):
                ratios.append(r)
    return float(np.median(np.concatenate(ratios))) if ratios else float("nan")


def _kp2d_reproj_metrics(
    kp2d_proj: np.ndarray, kp2d_det: np.ndarray, kp2d_score: np.ndarray | None,
    ix: dict[str, int], *, img_size: tuple[float, float] | np.ndarray | None = None,
    person_h_px: np.ndarray | None = None, conf_thr: float = 0.30,
) -> tuple[np.ndarray, dict[str, float]]:
    """2D reprojekční metriky (`kp2d_med_px`, `kp2d_p90_px`, `kp_pct`, `head_kp_pct`) s hygienou ořezu."""
    uv_p = np.asarray(kp2d_proj, dtype=np.float64)[..., :2]
    det_raw = np.asarray(kp2d_det, dtype=np.float64)
    uv_d = det_raw[..., :2]
    T, K = min(len(uv_p), len(uv_d)), min(uv_p.shape[1], uv_d.shape[1])
    uv_p, uv_d = uv_p[:T, :K], uv_d[:T, :K]
    sc = (
        np.asarray(kp2d_score, dtype=np.float64)[:T, :K] if kp2d_score is not None
        else (det_raw[:T, :K, 2] if det_raw.ndim >= 3 and det_raw.shape[-1] >= 3 else np.isfinite(uv_d).all(-1).astype(np.float64))
    )
    valid = np.isfinite(uv_p).all(-1) & np.isfinite(uv_d).all(-1) & np.isfinite(sc) & (sc > float(conf_thr))
    has_bounds, w_t, h_t = False, np.zeros((T, 1)), np.zeros((T, 1))
    if img_size is not None and T > 0:
        sz = np.asarray(img_size, dtype=np.float64)
        if sz.ndim == 1 and len(sz) >= 2 and sz[0] > 0.0 and sz[1] > 0.0:
            w_t[:], h_t[:], has_bounds = float(sz[0]), float(sz[1]), True
        elif sz.ndim == 2 and len(sz) >= 1 and sz.shape[1] >= 2:
            sa = sz[:T] if len(sz) >= T else np.pad(sz, ((0, T - len(sz)), (0, 0)), mode="edge")
            if np.all(sa[:, 0] > 0.0) and np.all(sa[:, 1] > 0.0):
                w_t, h_t, has_bounds = sa[:, 0:1], sa[:, 1:2], True
    if has_bounds:
        valid &= (uv_d[..., 0] >= 0.0) & (uv_d[..., 0] <= w_t) & (uv_d[..., 1] >= 0.0) & (uv_d[..., 1] <= h_t)

    # Kinematické prořezání sirotků + spodně-okrajových halucinací dolních končetin (oříznuté záběry)
    near_bot = (uv_d[..., 1] >= 0.97 * h_t) if has_bounds else np.zeros((T, K), dtype=bool)
    on_bot = (uv_d[..., 1] >= (h_t - np.maximum(3.0, 0.01 * h_t))) if has_bounds else np.zeros((T, K), dtype=bool)
    _idx = lambda nm: ix[nm] if (nm in ix and ix[nm] < K) else None
    for s in ("l", "r"):
        hk, kk, ak = _idx(f"hip_{s}"), _idx(f"knee_{s}"), _idx(f"ankle_{s}")
        if has_bounds and hk is not None:
            valid[:, hk] &= ~on_bot[:, hk]
        h_ok = valid[:, hk] if hk is not None else np.zeros(T, dtype=bool)
        if has_bounds and kk is not None:
            valid[:, kk] &= ~(on_bot[:, kk] | (near_bot[:, kk] & ~h_ok))
        k_ok = valid[:, kk] if kk is not None else np.zeros(T, dtype=bool)
        coll = (np.abs(uv_d[:, ak, 1] - uv_d[:, kk, 1]) < 0.03 * h_t[:, 0]) if (has_bounds and ak is not None and kk is not None) else np.zeros(T, dtype=bool)
        for nm in (f"ankle_{s}", f"heel_{s}", f"toe_{s}"):
            ck = _idx(nm)
            if ck is not None:
                valid[:, ck] &= ~((~h_ok) & (~k_ok))
                if has_bounds:
                    valid[:, ck] &= ~((near_bot[:, ck] & ((~h_ok) | (~k_ok))) | (on_bot[:, ck] & (coll | (~k_ok))))
        a_ok = valid[:, ak] if ak is not None else np.zeros(T, dtype=bool)
        for nm in (f"heel_{s}", f"toe_{s}"):
            ck = _idx(nm)
            if ck is not None:
                valid[:, ck] &= ~((~k_ok) & (~a_ok))

    if person_h_px is not None:
        hpx = np.maximum(np.asarray(person_h_px, dtype=np.float64)[:T], 20.0)
    else:
        hpx = np.full(T, 400.0, dtype=np.float64)
        foot_ix = [i for n in ("ankle_l", "ankle_r", "heel_l", "heel_r", "toe_l", "toe_r") if (i := _idx(n)) is not None]
        ish_l, ish_r, iht, ink = _idx("shoulder_l"), _idx("shoulder_r"), _idx("head_top"), _idx("neck")
        for t in range(T):
            vt = valid[t]
            hr = float(np.ptp(uv_d[t, vt, 1])) if int(vt.sum()) >= 3 else 0.0
            if not any(vt[fi] for fi in foot_ix):
                ests = []
                for a_i, b_i, div in ((ish_l, ish_r, 0.23), (iht, ink, 0.17)):
                    if a_i is not None and b_i is not None and vt[a_i] and vt[b_i]:
                        d_ab = float(np.linalg.norm(uv_d[t, a_i] - uv_d[t, b_i]))
                        if d_ab > 5.0:
                            ests.append(d_ab / div)
                if ests:
                    hr = max(hr, float(np.median(ests)))
            if hr > 20.0:
                hpx[t] = hr

    res = {"kp2d_med_px": float("nan"), "kp2d_p90_px": float("nan"), "kp_pct": float("nan"), "head_kp_pct": float("nan")}
    if valid.any():
        err_px = np.linalg.norm(uv_p - uv_d, axis=-1)
        all_e, err_pct = err_px[valid], 100.0 * err_px / np.maximum(hpx[:, None], 1.0)
        res["kp2d_med_px"], res["kp2d_p90_px"], res["kp_pct"] = float(np.median(all_e)), float(np.percentile(all_e, 90)), float(err_pct[valid].mean())
        h_idx = [i for n in HEAD_KP_NAMES if (i := _idx(n)) is not None]
        if h_idx and valid[:, h_idx].any():
            res["head_kp_pct"] = float(err_pct[:, h_idx][valid[:, h_idx]].mean())
    return hpx, res


def kinematics_and_contact_metrics(
    kp3d: np.ndarray,
    frames: np.ndarray | Sequence[int],
    names: Sequence[str],
    fps: float = 30.0,
    *,
    floor_n: np.ndarray | Sequence[float] | None = None,
    step: int | None = None,
    height: float = 1.70,
    kp2d_proj: np.ndarray | None = None,
    kp2d_det: np.ndarray | None = None,
    kp2d_score: np.ndarray | None = None,
    person_h_px: np.ndarray | None = None,
    img_size: tuple[float, float] | np.ndarray | None = None,
) -> dict[str, float]:
    """Spočítá `ryv_cm`, `ryv_ms3`, `skoky_100`, `opora_pct`, `skluz_ms`, `odlepeni_100`, `zdvih_pomer` a 2D KP chyby."""
    kp_f = _project_to_floor_frame(kp3d, floor_n=floor_n)
    fr = np.asarray(frames, dtype=np.int64)
    name_list = list(names)
    ix = {n: i for i, n in enumerate(name_list)}
    step_i, eff_fps = effective_step_fps(fr, fps=fps, step=step)
    cons = np.diff(fr) == step_i

    mot_idx = [ix[n] for n in MOT_J if n in ix]
    K = kp_f[:, mot_idx] if mot_idx else kp_f
    out: dict[str, float] = {
        "ryv_cm": float("nan"), "ryv_ms3": float("nan"), "skoky_100": float("nan"),
        "opora_pct": float("nan"), "skluz_ms": float("nan"), "odlepeni_100": float("nan"),
        "zdvih_pomer": float("nan"),
    }
    hpx_2d: np.ndarray | None = None
    if kp2d_proj is not None and kp2d_det is not None:
        hpx_2d, kp_m = _kp2d_reproj_metrics(
            kp2d_proj, kp2d_det, kp2d_score, ix, img_size=img_size, person_h_px=person_h_px
        )
        out.update(kp_m)
    if len(K) >= 2 and cons.any():
        d1 = np.linalg.norm(np.diff(K, axis=0), axis=-1).max(axis=1)[cons]
        out["skoky_100"] = 100.0 * float((d1 > (3.0 / max(eff_fps, 1e-6))).mean())
    if len(K) > 3:
        c3 = cons[:-2] & cons[1:-1] & cons[2:]
        if c3.any():
            j3_mean = float(np.linalg.norm(np.diff(K, 3, axis=0), axis=-1).mean(axis=1)[c3].mean())
            out["ryv_cm"] = 100.0 * j3_mean
            out["ryv_ms3"] = j3_mean * (eff_fps ** 3)

    foot_names = ("heel_l", "heel_r", "toe_l", "toe_r")
    if len(kp_f) >= 3 and all(n in ix for n in foot_names):
        X = kp_f[:, [ix[n] for n in foot_names]]
        v = np.zeros(X.shape[:2], dtype=np.float64)
        v[1:] = np.linalg.norm(np.diff(X, axis=0), axis=-1) * eff_fps
        v[0] = v[1]
        v[1:][~cons] = np.nan
        low = np.nanmin(X[..., 1], axis=0)
        c = ((X[..., 1] - low[None]) < 0.05) & (np.nan_to_num(v, nan=9.0) < 0.5)
        noha = np.stack([c[:, 0] | c[:, 2], c[:, 1] | c[:, 3]], axis=-1)
        sk = v[c]
        out["opora_pct"] = 100.0 * float(noha.mean())
        out["skluz_ms"] = float(np.nanmedian(sk)) if np.isfinite(sk).any() else 0.0
        out["odlepeni_100"] = 100.0 * float((noha[:-1] & ~noha[1:])[cons].sum()) / max(1, 2 * int(cons.sum()))

        zp = float("nan")
        if kp2d_proj is not None and kp2d_det is not None and kp2d_score is not None:
            hpx = hpx_2d if hpx_2d is not None else np.full(len(fr), 400.0, dtype=np.float64)
            zp = ankle_lift_ratio(kp2d_proj, kp2d_det, kp2d_score, hpx, name_list)
        if not np.isfinite(zp):
            low_l, low_r = np.minimum(X[:, 0, 1], X[:, 2, 1]), np.minimum(X[:, 1, 1], X[:, 3, 1])
            fl_h = float(np.percentile(np.concatenate([low_l, low_r]), 5))
            lift_all = np.concatenate([low_l - fl_h, low_r - fl_h])
            sw_lifts = lift_all[lift_all > 0.025]
            zp = float(np.median(sw_lifts) / max(0.04 * float(height), 0.03)) if len(sw_lifts) else 0.0
        out["zdvih_pomer"] = zp

    return out
