"""Fáze 0 IK doladění: čištění surových 2D detekcí, odhad výšky postavy a 3×3 IRLS Huber odhad pozice pánve."""

from __future__ import annotations

import numpy as np

from avatar_one.sdk.core.bspline import _smooth_1d_tridiag
from avatar_one.sdk.nn.foot_turn_anchors import (
    _estimate_full_hpx,
    _lower_body_visibility,
)


def clean_detections(
    kd: np.ndarray,
    sc: np.ndarray,
    ix: dict[str, int],
    thr: float = 0.3,
    img_w: float | None = None,
    img_h: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vyčistí surové 2D detekce (T,K,2) + skóre (T,K): nízká jistota, kinematické sirotky a okrajové halucinace nohou,
    1snímkové výkyvy a L/P záměny → váha 0."""
    T, K, _ = kd.shape
    kp = np.asarray(kd, dtype=np.float32).copy()
    score = np.asarray(sc, dtype=np.float32).copy()
    ok = np.isfinite(kp).all(-1) & np.isfinite(score) & (score > thr)

    # 1) Potlačení bodů mimo rozměry obrazu (pokud jsou známy)
    has_bounds = (img_w is not None and img_h is not None and float(img_w) > 0.0 and float(img_h) > 0.0)
    if has_bounds:
        w_f, h_f = float(img_w), float(img_h)
        in_bounds = (kp[..., 0] >= 0.0) & (kp[..., 0] <= w_f) & (kp[..., 1] >= 0.0) & (kp[..., 1] <= h_f)
        n_ok = int(ok.sum())
        if n_ok > 0 and int((ok & ~in_bounds).sum()) > 0.5 * n_ok:
            has_bounds = False
        else:
            ok &= in_bounds

    # 2) Kinematické prořezání sirotků (i bez znalosti rozměrů): chybí-li kyčel I koleno, spodní chodidlo je halucinace
    for s in ("l", "r"):
        hip_k = ix.get(f"hip_{s}")
        knee_k = ix.get(f"knee_{s}")
        ank_k = ix.get(f"ankle_{s}")
        hip_ok = ok[:, hip_k] if hip_k is not None else np.zeros(T, dtype=bool)
        knee_ok = ok[:, knee_k] if knee_k is not None else np.zeros(T, dtype=bool)
        both_missing = (~hip_ok) & (~knee_ok)
        for cname in (f"ankle_{s}", f"heel_{s}", f"toe_{s}"):
            ck = ix.get(cname)
            if ck is not None:
                ok[:, ck] &= ~both_missing
        ank_ok = ok[:, ank_k] if ank_k is not None else np.zeros(T, dtype=bool)
        no_ka = (~knee_ok) & (~ank_ok)
        for cname in (f"heel_{s}", f"toe_{s}"):
            ck = ix.get(cname)
            if ck is not None:
                ok[:, ck] &= ~no_ka
        sh_k, elb_k, wri_k, tip_k = ix.get(f"shoulder_{s}"), ix.get(f"elbow_{s}"), ix.get(f"wrist_{s}"), ix.get(f"hand_tip_{s}")
        sh_ok = ok[:, sh_k] if sh_k is not None else np.zeros(T, dtype=bool)
        elb_ok = ok[:, elb_k] if elb_k is not None else np.zeros(T, dtype=bool)
        if wri_k is not None:
            ok[:, wri_k] &= ~((~sh_ok) & (~elb_ok))
        if tip_k is not None:
            ok[:, tip_k] &= ~((~sh_ok) & (~elb_ok))

    # 3) Okrajová halucinace dolních kloubů (~3–4 % od hrany obrazu), pokud chybí rodičovský kloub nebo kolabují na spodní hraně
    if has_bounds:
        w_f, h_f = float(img_w), float(img_h)
        mx, my = 0.03 * w_f, 0.04 * h_f
        m_edge = max(3.0, 0.008 * min(w_f, h_f))
        on_bot = kp[..., 1] >= (h_f - m_edge)
        near_border = (
            (kp[..., 0] < mx) | (kp[..., 0] > w_f - mx)
            | (kp[..., 1] < my) | (kp[..., 1] > h_f - my)
        )
        for s in ("l", "r"):
            hip_k = ix.get(f"hip_{s}")
            knee_k = ix.get(f"knee_{s}")
            ank_k = ix.get(f"ankle_{s}")
            if hip_k is not None:
                ok[:, hip_k] &= ~on_bot[:, hip_k]
            hip_ok = ok[:, hip_k] if hip_k is not None else np.zeros(T, dtype=bool)
            if knee_k is not None:
                ok[:, knee_k] &= ~(on_bot[:, knee_k] | (near_border[:, knee_k] & (~hip_ok)))
            knee_ok = ok[:, knee_k] if knee_k is not None else np.zeros(T, dtype=bool)
            parent_missing = (~hip_ok) | (~knee_ok)
            collapsed = (
                (np.abs(kp[:, ank_k, 1] - kp[:, knee_k, 1]) < 0.03 * h_f)
                if (ank_k is not None and knee_k is not None)
                else np.zeros(T, dtype=bool)
            )
            for cname in (f"ankle_{s}", f"heel_{s}", f"toe_{s}"):
                ck = ix.get(cname)
                if ck is not None:
                    ok[:, ck] &= ~(
                        (near_border[:, ck] & parent_missing)
                        | (on_bot[:, ck] & (collapsed | (~knee_ok) | (score[:, ck] < 0.65)))
                    )

    ys = np.where(ok, kp[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx = float(np.nanmedian(np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1))) if has_y.any() else 100.0
    if not np.isfinite(hpx) or hpx < 10.0:
        hpx = 100.0

    if T > 2:
        both = ok[:-2] & ok[1:-1] & ok[2:]
        mid = 0.5 * (kp[:-2] + kp[2:])
        d = np.linalg.norm(kp[1:-1] - mid, axis=-1)
        ok[1:-1] &= ~(both & (d > 0.12 * hpx))

        for la, ra in (("ankle_l", "ankle_r"), ("hip_l", "hip_r")):
            if la not in ix or ra not in ix:
                continue
            il, ir = ix[la], ix[ra]
            A = kp[:, [il, ir]]
            b_ok = ok[:-1, il] & ok[:-1, ir] & ok[1:, il] & ok[1:, ir]
            same = np.linalg.norm(A[1:] - A[:-1], axis=-1).sum(-1)
            cross = np.linalg.norm(A[1:] - A[:-1, ::-1], axis=-1).sum(-1)
            sw = b_ok & (cross < 0.5 * same) & (same > 0.10 * hpx)
            if sw.any():
                idx = np.nonzero(sw)[0]
                ok[idx + 1, il] = False
                ok[idx + 1, ir] = False

    w = np.where(ok, np.clip(score, 0.0, 1.0), 0.0).astype(np.float32)
    return np.nan_to_num(kp, nan=0.0, posinf=0.0, neginf=0.0), w


def solve_root_ls(
    kp_local: np.ndarray,
    uv_obs: np.ndarray,
    w_obs: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    pel_fallback: np.ndarray | None = None,
    lam_smooth: float = 1.5,
    hpx_arr: np.ndarray | None = None,
) -> np.ndarray:
    """Přesná 3×3 robustní (IRLS Huber) lineární soustava pro 3D pozici pánve (tx, ty, tz) v OpenCV kameře."""
    T, K, _ = kp_local.shape
    rx = (uv_obs[..., 0] - cx_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    ry = (uv_obs[..., 1] - cy_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    pel = np.zeros((T, 3), dtype=np.float32) if pel_fallback is None else np.asarray(pel_fallback, dtype=np.float32).copy()

    for t in range(T):
        w0 = np.asarray(w_obs[t], dtype=np.float64)
        if (w0 > 0).sum() < 4:
            if t > 0:
                pel[t] = pel[t - 1]
            continue
        px, py, pz = kp_local[t, :, 0], kp_local[t, :, 1], kp_local[t, :, 2]
        w = w0.copy()
        sol = pel[t].astype(np.float64)
        for _ in range(3):
            sw = np.sqrt(np.maximum(w, 0.0))
            A = np.zeros((2 * K, 3), dtype=np.float64)
            rhs = np.zeros(2 * K, dtype=np.float64)
            A[:K, 0] = sw
            A[:K, 2] = -sw * rx[t]
            rhs[:K] = sw * (rx[t] * pz - px)
            A[K:, 1] = sw
            A[K:, 2] = -sw * ry[t]
            rhs[K:] = sw * (ry[t] * pz - py)
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            sol[2] = max(sol[2], 0.35)
            z_i = np.maximum(pz + sol[2], 0.1)
            err = np.hypot((px + sol[0]) / z_i - rx[t], (py + sol[1]) / z_i - ry[t])
            if hpx_arr is not None and t < len(hpx_arr):
                hpx_t = float(hpx_arr[t])
            else:
                hpx_t = float(np.ptp(uv_obs[t, w0 > 0, 1])) if (w0 > 0).sum() >= 2 else 200.0
            delta = 0.03 * max(hpx_t, 50.0) / max(float(f_t[t]), 1.0)
            w = w0 * np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-6))
        pel[t] = sol.astype(np.float32)

    if lam_smooth > 0 and T >= 3:
        pel = _smooth_1d_tridiag(pel, lam_smooth)
        pel[:, 2] = np.maximum(pel[:, 2], 0.35)
    return pel


__all__ = [
    "_estimate_full_hpx",
    "_lower_body_visibility",
    "clean_detections",
    "solve_root_ls",
]
