"""Kamera – dírková komora (pinhole) a promítání bodů světa do obrazu.

Souřadnice kamery jako v OpenCV: x doprava, y dolů, z dopředu (do scény).
Svět je kanonický rámec (frame.py: +X vlevo, +Y nahoru, +Z dopředu).

Výchozí kamera stojí v počátku světa a dívá se do +Z světa:
    kamera x = -svět X, kamera y = -svět Y, kamera z = svět Z  ->  R = diag(-1, -1, 1)
Postava stojící před kamerou (z > 0) a dívající se do kamery má tedy kořen otočený o 180° kolem Y.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

R_DEFAULT = np.diag([-1.0, -1.0, 1.0])


@dataclass
class Camera:
    width: int
    height: int
    f: float  # ohnisková vzdálenost v pixelech (x, popř. společná pro x i y)
    cx: float
    cy: float
    R: np.ndarray = field(default_factory=lambda: R_DEFAULT.copy())  # svět -> kamera
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fy: float | None = None  # volitelná anizotropní ohnisková vzdálenost v ose y (px)

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float = 60.0) -> "Camera":
        """Kamera ze zorného úhlu ve vodorovném směru; střed obrazu jako hlavní bod."""
        f = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        return cls(width, height, float(f), width / 2.0, height / 2.0)

    @property
    def hfov_deg(self) -> float:
        return float(np.rad2deg(2.0 * np.arctan(self.width / 2.0 / self.f)))

    @property
    def vfov_deg(self) -> float:
        fy_v = self.f if self.fy is None else self.fy
        return float(np.rad2deg(2.0 * np.arctan(self.height / 2.0 / fy_v)))

    def to_camera(self, pw) -> np.ndarray:
        return np.asarray(pw, float) @ self.R.T + self.t

    def project(self, pw) -> tuple[np.ndarray, np.ndarray]:
        """Body světa (…,3) -> pixely (…,2) a hloubka z (…). Body za kamerou mají z <= 0."""
        pc = self.to_camera(pw)
        z = pc[..., 2]
        zs = np.where(np.abs(z) > 1e-9, z, 1e-9)
        fy_v = self.f if self.fy is None else self.fy
        uv = np.stack([self.f * pc[..., 0] / zs + self.cx, fy_v * pc[..., 1] / zs + self.cy], axis=-1)
        return uv, z

    def center_world(self) -> np.ndarray:
        """Poloha středu kamery ve světě."""
        return -self.R.T @ self.t


def _broadcast_1d(arr_like: Any, n: int, fallback: float) -> np.ndarray:
    a = np.asarray(arr_like, dtype=float).reshape(-1)
    if len(a) == 0:
        return np.full(n, float(fallback), dtype=float)
    if len(a) == 1:
        v = float(a[0]) if np.isfinite(a[0]) else float(fallback)
        return np.full(n, v, dtype=float)
    if len(a) >= n:
        out = a[:n].copy()
    else:
        out = np.concatenate([a, np.full(n - len(a), a[-1], dtype=float)])
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = float(fallback)
    return out


def _broadcast_vec3(arr_like: Any, n: int) -> np.ndarray:
    a = np.asarray(arr_like, dtype=float)
    if a.shape == (3,):
        return np.broadcast_to(a[None, :], (n, 3)).copy()
    a = a.reshape(-1, 3)
    if len(a) == 0:
        return np.zeros((n, 3), dtype=float)
    if len(a) == 1:
        return np.broadcast_to(a, (n, 3)).copy()
    if len(a) >= n:
        return a[:n].copy()
    return np.concatenate([a, np.repeat(a[-1:], n - len(a), axis=0)], axis=0)


def _broadcast_mat33(arr_like: Any, n: int) -> np.ndarray:
    a = np.asarray(arr_like, dtype=float)
    if a.shape == (3, 3):
        return np.broadcast_to(a[None, :, :], (n, 3, 3)).copy()
    a = a.reshape(-1, 3, 3)
    if len(a) == 0:
        return np.broadcast_to(R_DEFAULT[None, :, :], (n, 3, 3)).copy()
    if len(a) == 1:
        return np.broadcast_to(a, (n, 3, 3)).copy()
    if len(a) >= n:
        return a[:n].copy()
    return np.concatenate([a, np.repeat(a[-1:], n - len(a), axis=0)], axis=0)


def _infer_frame_count(d: Mapping[str, Any], keys: set[str]) -> int:
    for k in ("frame", "frames"):
        if k in keys:
            n = len(np.asarray(d[k]).reshape(-1))
            if n > 0:
                return int(n)
    for k in ("q_fit", "q", "q_track", "kp2d_det", "kp2d", "head_pos_cam", "head_pos_world"):
        if k in keys:
            sh = np.asarray(d[k]).shape
            if len(sh) >= 1 and sh[0] > 0:
                return int(sh[0])
    if "R_cw" in keys:
        rcw = np.asarray(d["R_cw"])
        if rcw.ndim == 3 and rcw.shape[0] > 0:
            return int(rcw.shape[0])
    if "t_cw" in keys:
        tcw = np.asarray(d["t_cw"])
        if tcw.ndim == 2 and tcw.shape[0] > 0:
            return int(tcw.shape[0])
    for k in ("cam_f", "cam_fx", "cam_fy", "cam_cx", "cam_cy"):
        if k in keys:
            n = len(np.asarray(d[k]).reshape(-1))
            if n > 0:
                return int(n)
    return 1


def _infer_resolution(
    d: Mapping[str, Any],
    keys: set[str],
    default_width: int,
    default_height: int,
) -> tuple[int, int]:
    w_val: int | None = None
    h_val: int | None = None

    for wk in ("W", "image_width", "width"):
        if wk in keys:
            a = np.asarray(d[wk], dtype=float).reshape(-1)
            if len(a) > 0 and np.isfinite(a[0]) and a[0] >= 16.0:
                w_val = int(round(float(a[0])))
                break
    for hk in ("H", "image_height", "height"):
        if hk in keys:
            a = np.asarray(d[hk], dtype=float).reshape(-1)
            # Pozor: 'height' ~ 1.70 m v MotionClipu je výška postavy, nikoliv výška obrazu v px (>= 16 px).
            if len(a) > 0 and np.isfinite(a[0]) and a[0] >= 16.0:
                h_val = int(round(float(a[0])))
                break

    if (w_val is None or h_val is None) and "image_size" in keys:
        isz = np.asarray(d["image_size"], dtype=float).reshape(-1)
        if len(isz) >= 2 and np.isfinite(isz[:2]).all() and isz[0] >= 16.0 and isz[1] >= 16.0:
            s0, s1 = int(round(float(isz[0]))), int(round(float(isz[1])))
            if "cam_cx" in keys and "cam_cy" in keys:
                cx_a = np.asarray(d["cam_cx"], dtype=float).reshape(-1)
                cy_a = np.asarray(d["cam_cy"], dtype=float).reshape(-1)
                cx_m = float(np.nanmedian(cx_a)) if np.isfinite(cx_a).any() else 0.0
                cy_m = float(np.nanmedian(cy_a)) if np.isfinite(cy_a).any() else 0.0
                if cx_m > 0.0 and cy_m > 0.0 and (abs(2.0 * cx_m - s1) + abs(2.0 * cy_m - s0)) < (
                    abs(2.0 * cx_m - s0) + abs(2.0 * cy_m - s1)
                ):
                    s0, s1 = s1, s0
            w_val = s0 if w_val is None else w_val
            h_val = s1 if h_val is None else h_val

    if w_val is None and "cam_cx" in keys:
        cx_a = np.asarray(d["cam_cx"], dtype=float).reshape(-1)
        cx_fin = cx_a[np.isfinite(cx_a) & (cx_a > 1.0)]
        if len(cx_fin) > 0:
            w_val = int(max(round(2.0 * float(np.median(cx_fin))), 64))
    if h_val is None and "cam_cy" in keys:
        cy_a = np.asarray(d["cam_cy"], dtype=float).reshape(-1)
        cy_fin = cy_a[np.isfinite(cy_a) & (cy_a > 1.0)]
        if len(cy_fin) > 0:
            h_val = int(max(round(2.0 * float(np.median(cy_fin))), 64))

    if w_val is None or h_val is None:
        kp_key = "kp2d_det" if "kp2d_det" in keys else ("kp2d" if "kp2d" in keys else "")
        if kp_key:
            kp = np.asarray(d[kp_key], dtype=float)
            if kp.ndim >= 2 and kp.shape[-1] >= 2:
                xy = kp[..., :2]
                fin = np.isfinite(xy).all(axis=-1) & (xy[..., 0] > 0.0) & (xy[..., 1] > 0.0)
                if "kp2d_det_score" in keys:
                    sc = np.asarray(d["kp2d_det_score"], dtype=float)
                    if sc.shape == fin.shape and (fin & (sc > 0.1)).any():
                        fin = fin & (sc > 0.1)
                if fin.any():
                    pts = xy[fin]
                    if w_val is None:
                        w_val = int(max(round(float(np.percentile(pts[:, 0], 99)) * 1.15), 64))
                    if h_val is None:
                        h_val = int(max(round(float(np.percentile(pts[:, 1], 99)) * 1.15), 64))

    return (
        int(w_val if w_val is not None else default_width),
        int(h_val if h_val is not None else default_height),
    )


def extract_cameras_from_arrays_npz(
    d: Mapping[str, Any],
    n_frames: int | None = None,
    default_width: int = 1920,
    default_height: int = 1080,
) -> tuple[list[Camera], bool]:
    """Sestaví seznam per-frame `Camera` a příznak `has_world_extrinsics` z `.arrays.npz` (nebo `dict`).

    `has_world_extrinsics` je `True` právě tehdy, když slovník obsahuje skutečnou transformaci
    svět -> kamera včetně posunu (`{"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"}`
    nebo `{"R_cw", "t_cw"}`). Samotné `R_cw` bez `t_cw` nastaví `t = 0` a `has_world_extrinsics = False`.
    """
    keys = set(d.files) if hasattr(d, "files") else set(d.keys())
    has_head_pair = {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= keys
    has_rcw_tcw = {"R_cw", "t_cw"} <= keys
    has_world_extrinsics = bool(has_head_pair or has_rcw_tcw)

    T = _infer_frame_count(d, keys) if n_frames is None else int(n_frames)
    if T <= 0:
        return [], has_world_extrinsics

    W, H = _infer_resolution(d, keys, default_width=default_width, default_height=default_height)
    f_fallback = 0.85 * float(max(W, H))

    if "cam_f" in keys:
        fx_arr = _broadcast_1d(d["cam_f"], T, f_fallback)
    elif "cam_fx" in keys:
        fx_arr = _broadcast_1d(d["cam_fx"], T, f_fallback)
    else:
        fx_arr = np.full(T, f_fallback, dtype=float)

    fy_arr = _broadcast_1d(d["cam_fy"], T, f_fallback) if "cam_fy" in keys else None
    cx_arr = _broadcast_1d(d["cam_cx"], T, 0.5 * W) if "cam_cx" in keys else np.full(T, 0.5 * W, dtype=float)
    cy_arr = _broadcast_1d(d["cam_cy"], T, 0.5 * H) if "cam_cy" in keys else np.full(T, 0.5 * H, dtype=float)

    if has_head_pair:
        R_hw = Rotation.from_rotvec(_broadcast_vec3(d["head_rot_world"], T)).as_matrix()
        R_hc = Rotation.from_rotvec(_broadcast_vec3(d["head_rot_cam"], T)).as_matrix()
        R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)
        t_hw = _broadcast_vec3(d["head_pos_world"], T)
        t_hc = _broadcast_vec3(d["head_pos_cam"], T)
        t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
    elif has_rcw_tcw:
        R_cw_seq = _broadcast_mat33(d["R_cw"], T)
        t_cw_seq = _broadcast_vec3(d["t_cw"], T)
    elif "R_cw" in keys:
        R_cw_seq = _broadcast_mat33(d["R_cw"], T)
        t_cw_seq = np.zeros((T, 3), dtype=float)
    else:
        R_cw_seq = np.broadcast_to(R_DEFAULT[None, :, :], (T, 3, 3)).copy()
        t_cw_seq = np.zeros((T, 3), dtype=float)

    cams = [
        Camera(
            width=W,
            height=H,
            f=float(fx_arr[t]),
            cx=float(cx_arr[t]),
            cy=float(cy_arr[t]),
            R=R_cw_seq[t].copy(),
            t=t_cw_seq[t].copy(),
            fy=float(fy_arr[t]) if fy_arr is not None else None,
        )
        for t in range(T)
    ]
    return cams, has_world_extrinsics


__all__ = ["Camera", "R_DEFAULT", "extract_cameras_from_arrays_npz"]
