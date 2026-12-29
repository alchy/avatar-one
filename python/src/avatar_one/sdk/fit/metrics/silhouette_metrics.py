"""Metriky překryvu 2D siluety avatara proti masce videa: IoU, přečnívání, nedoplnění, Chamfer kontury a řezy.

Modul leží v `sdk/fit/metrics` a používá výhradně `sdk/core` (`Camera`, `MotionClip`, `Pose`, `Template`,
`capsules_world`, `_rasterize_dqs_mesh`) nebo přímo předané binární masky / vrcholy meshe.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.dqs_raster import _rasterize_dqs_mesh
from avatar_one.sdk.core.kinematics import Pose, capsules_world
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template


def _to_bool_mask(m: np.ndarray, target_hw: tuple[int, int] | None = None) -> np.ndarray:
    arr = np.asarray(m) > 0
    if target_hw is not None and arr.shape[:2] != target_hw:
        th, tw = int(target_hw[0]), int(target_hw[1])
        arr = cv2.resize(arr.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    return arr


def slice_metrics(av: np.ndarray, mk: np.ndarray, n_slices: int = 32) -> dict[str, float]:
    """Vodorovné řezy přes výšku masky postavy: chyba okrajů (% výšky) a |log poměru šířek|."""
    ys = np.nonzero(mk.any(axis=1))[0]
    if len(ys) < max(4, n_slices // 2):
        return {"rez_okraje_pct": float("nan"), "rez_sirka_log": float("nan")}
    y0, y1 = int(ys[0]), int(ys[-1])
    hp = max(1, y1 - y0)
    n_use = min(int(n_slices), max(4, len(ys)))
    edges: list[float] = []
    wlogs: list[float] = []
    for k in range(n_use):
        r0 = int(y0 + k * hp / n_use)
        r1 = int(y0 + (k + 1) * hp / n_use) + 1
        a = av[r0:r1].any(axis=0)
        m = mk[r0:r1].any(axis=0)
        if not a.any() or not m.any():
            if a.any() != m.any():
                edges.append(0.25)
            continue
        xa = np.nonzero(a)[0]
        xm = np.nonzero(m)[0]
        edges.append((abs(int(xa[0]) - int(xm[0])) + abs(int(xa[-1]) - int(xm[-1]))) / 2.0 / float(hp))
        wa = float(int(xa[-1]) - int(xa[0]) + 1)
        wm = float(int(xm[-1]) - int(xm[0]) + 1)
        wlogs.append(abs(math.log(wa / wm)))
    return {
        "rez_okraje_pct": 100.0 * float(np.mean(edges)) if edges else float("nan"),
        "rez_sirka_log": float(np.mean(wlogs)) if wlogs else float("nan"),
    }


def bbox_metrics(av: np.ndarray, mk: np.ndarray) -> dict[str, float]:
    """Poměr výšky/šířky bounding boxu avatar/maska a signovaný posun temene a chodidel (% výšky masky)."""
    if not av.any() or not mk.any():
        return {
            "h_ratio": float("nan"),
            "w_ratio": float("nan"),
            "top_dy_pct": float("nan"),
            "bot_dy_pct": float("nan"),
        }
    ay, ax = np.nonzero(av)
    my, mx = np.nonzero(mk)
    av_y0, av_y1 = float(ay.min()), float(ay.max())
    av_x0, av_x1 = float(ax.min()), float(ax.max())
    mk_y0, mk_y1 = float(my.min()), float(my.max())
    mk_x0, mk_x1 = float(mx.min()), float(mx.max())
    mk_h = max(1.0, mk_y1 - mk_y0 + 1.0)
    mk_w = max(1.0, mk_x1 - mk_x0 + 1.0)
    av_h = av_y1 - av_y0 + 1.0
    av_w = av_x1 - av_x0 + 1.0
    return {
        "h_ratio": float(av_h / mk_h),
        "w_ratio": float(av_w / mk_w),
        "top_dy_pct": float(100.0 * (av_y0 - mk_y0) / mk_h),
        "bot_dy_pct": float(100.0 * (av_y1 - mk_y1) / mk_h),
    }


def compute_frame_silhouette_metrics(
    proj_mask: np.ndarray,
    gt_mask: np.ndarray,
    n_slices: int = 32,
) -> dict[str, float]:
    """Spočítá čisté siluetové metriky pro jeden snímek (`iou`, `precniva_pct`, `nedoplni_pct`, kontury, řezy)."""
    mk = _to_bool_mask(gt_mask)
    av = _to_bool_mask(proj_mask, target_hw=mk.shape[:2])

    inter = int((av & mk).sum())
    uni = int((av | mk).sum())
    iou = float(inter) / float(max(1, uni))
    av_sum = int(av.sum())
    mk_sum = int(mk.sum())
    over = float((av & ~mk).sum()) / float(max(1, av_sum)) if av_sum > 0 else 0.0
    under = float((mk & ~av).sum()) / float(max(1, mk_sum)) if mk_sum > 0 else 0.0

    ys_mk = np.nonzero(mk)[0]
    hpx = max(1.0, float(np.ptp(ys_mk))) if len(ys_mk) else 1.0

    k3 = np.ones((3, 3), dtype=np.uint8)
    e_av = av ^ (cv2.erode(av.astype(np.uint8), k3) > 0)
    e_mk = mk ^ (cv2.erode(mk.astype(np.uint8), k3) > 0)
    hm, wm = mk.shape[:2]
    by, bx = min(3, hm), min(3, wm)
    if by > 0 and mk[:by, :].any():
        e_mk[:by, :] = False
        e_av[:by, :] = False
    if by > 0 and mk[hm - by :, :].any():
        e_mk[hm - by :, :] = False
        e_av[hm - by :, :] = False
    if bx > 0 and mk[:, :bx].any():
        e_mk[:, :bx] = False
        e_av[:, :bx] = False
    if bx > 0 and mk[:, wm - bx :].any():
        e_mk[:, wm - bx :] = False
        e_av[:, wm - bx :] = False

    dt_mk = cv2.distanceTransform((~e_mk).astype(np.uint8), cv2.DIST_L2, 3)
    dt_av = cv2.distanceTransform((~e_av).astype(np.uint8), cv2.DIST_L2, 3)
    c_am = float(dt_mk[e_av].mean()) if e_av.any() else float("nan")
    c_ma = float(dt_av[e_mk].mean()) if e_mk.any() else float("nan")

    rez = slice_metrics(av, mk, n_slices=n_slices)
    bb = bbox_metrics(av, mk)
    return {
        "iou": iou,
        "precniva_pct": 100.0 * over,
        "nedoplni_pct": 100.0 * under,
        "kontura_am_pct": 100.0 * c_am / hpx if np.isfinite(c_am) else float("nan"),
        "kontura_ma_pct": 100.0 * c_ma / hpx if np.isfinite(c_ma) else float("nan"),
        **rez,
        **bb,
    }


def rasterize_pose_capsules(
    template: Template,
    pose: Pose,
    camera: Camera,
    width: int,
    height: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Rychlá 2D rasterizace anatomických kapslí ze `sdk.core` do binární masky `(height, width)`."""
    W, H = max(1, int(width)), max(1, int(height))
    canvas = np.zeros((H, W), dtype=np.uint8)
    sc = float(scale)
    for _, a_w, b_w, r_m in capsules_world(template, pose, bodies=True):
        a_c = camera.to_camera(a_w)
        b_c = camera.to_camera(b_w)
        if a_c[2] <= 0.10 or b_c[2] <= 0.10:
            continue
        ua = (camera.f * a_c[0] / a_c[2] + camera.cx) * sc
        va = (camera.f * a_c[1] / a_c[2] + camera.cy) * sc
        ub = (camera.f * b_c[0] / b_c[2] + camera.cx) * sc
        vb = (camera.f * b_c[1] / b_c[2] + camera.cy) * sc
        ra = max(1.0, camera.f * sc * float(r_m) / a_c[2])
        rb = max(1.0, camera.f * sc * float(r_m) / b_c[2])
        cv2.circle(canvas, (int(round(ua)), int(round(va))), int(round(ra)), 255, -1)
        cv2.circle(canvas, (int(round(ub)), int(round(vb))), int(round(rb)), 255, -1)
        dx, dy = ub - ua, vb - va
        dist = math.hypot(dx, dy)
        if dist > 0.5:
            nx, ny = -dy / dist, dx / dist
            quad = np.round(np.array([
                [ua + nx * ra, va + ny * ra],
                [ub + nx * rb, vb + ny * rb],
                [ub - nx * rb, vb - ny * rb],
                [ua - nx * ra, va - ny * ra],
            ], dtype=np.float32)).astype(np.int32)
            cv2.fillConvexPoly(canvas, quad, 255)
    return canvas > 0


def _dict_has_sequential_indices(d: dict, n_total: int | None = None) -> bool:
    """True only when dict keys are dense `0..N-1` sequential indices (not sparse frame numbers)."""
    if not d:
        return False
    n = len(d) if n_total is None else int(n_total)
    if len(d) != n:
        return False
    return all(k in d for k in range(n))


def _lookup_mask(container, t_idx: int, frame_id: int, n_total: int | None = None) -> np.ndarray | None:
    if container is None:
        return None
    if isinstance(container, dict):
        if frame_id in container:
            return container[frame_id]
        if t_idx in container and _dict_has_sequential_indices(container, n_total):
            return container[t_idx]
        return None
    arr = np.asarray(container) if isinstance(container, np.ndarray) else None
    if arr is not None and arr.ndim == 2:
        return arr if t_idx == 0 else None
    if 0 <= t_idx < len(container):
        return container[t_idx]
    return None


def rasterize_clip_silhouettes(
    clip: MotionClip,
    template: Template,
    masks,
    *,
    cameras: Sequence[Camera] | Camera | None = None,
    mask_scale: float = 1.0,
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Vyrasterizuje 2D siluety avatara pro snímky pokryté `masks` (DQS mesh přes `dqs_raster` nebo kapsle)."""
    cam_seq = [cameras] if isinstance(cameras, Camera) else (list(cameras) if cameras is not None else [])
    has_ground = (
        not np.allclose(clip.ground_R, np.eye(3), atol=1e-5)
        or not np.allclose(clip.ground_shift, 0.0, atol=1e-5)
        or abs(float(clip.ground_d)) > 1e-5
    )
    if has_ground and (not cam_seq or all(np.allclose(c.t, 0.0, atol=1e-5) for c in cam_seq)):
        cam_res = clip.to_camera_frame()
        if isinstance(cam_res, MotionClip):
            clip = cam_res
        else:
            from dataclasses import replace

            rp_c, rr_c = cam_res
            clip = replace(
                clip,
                root_pos=rp_c,
                root_rot=rr_c,
                ground_R=np.eye(3),
                ground_shift=np.zeros(3),
                ground_d=0.0,
            )

    out: dict[int, np.ndarray] = {}
    use_dqs = (
        vertices is not None
        and faces is not None
        and len(vertices) == clip.T
        and len(faces) > 0
    )
    f_arr = np.asarray(faces, dtype=np.int64) if use_dqs else None
    for t in range(clip.T):
        fi = int(clip.frames[t])
        gt_m = _lookup_mask(masks, t, fi, n_total=clip.T)
        if gt_m is None:
            continue
        hm, wm = np.asarray(gt_m).shape[:2]
        if cameras is None:
            cam = Camera.from_hfov(max(1, int(round(wm / max(mask_scale, 1e-3)))),
                                   max(1, int(round(hm / max(mask_scale, 1e-3)))), 60.0)
        elif isinstance(cameras, Camera):
            cam = cameras
        else:
            cam = cameras[min(t, len(cameras) - 1)]

        if use_dqs and f_arr is not None:
            m_u8, _, _ = _rasterize_dqs_mesh(
                np.asarray(vertices[t], dtype=np.float64),
                f_arr,
                cam.R,
                cam.t,
                float(cam.f),
                float(cam.f),
                float(cam.cx),
                float(cam.cy),
                float(mask_scale),
                wm,
                hm,
            )
            out[fi] = m_u8 > 0
        else:
            pose = Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height)
            out[fi] = rasterize_pose_capsules(template, pose, cam, wm, hm, scale=mask_scale)
    return out


def evaluate_silhouette_sequence(
    proj_masks,
    gt_masks,
    frames: Sequence[int] | np.ndarray | None = None,
) -> dict[str, float | int]:
    """Vyhodnotí sekvenci masek avatara proti GT maskám a vrátí agregované konečné metriky."""
    if isinstance(gt_masks, np.ndarray) and gt_masks.ndim == 2:
        fr_list = [0]
    elif frames is not None:
        fr_list = [int(f) for f in frames]
    elif isinstance(gt_masks, dict):
        fr_list = sorted(int(k) for k in gt_masks.keys())
    else:
        fr_list = list(range(len(gt_masks)))

    n_fr = len(fr_list)
    rows: list[dict[str, float]] = []
    for t_idx, fi in enumerate(fr_list):
        mk = _lookup_mask(gt_masks, t_idx, fi, n_total=n_fr)
        av = _lookup_mask(proj_masks, t_idx, fi, n_total=n_fr)
        if mk is None or av is None:
            continue
        mk_b = np.asarray(mk) > 0
        if not mk_b.any() and not (np.asarray(av) > 0).any():
            continue
        rows.append(compute_frame_silhouette_metrics(av, mk_b))

    if not rows:
        return {}

    def _mean(key: str) -> float:
        vs = [r[key] for r in rows if np.isfinite(r.get(key, np.nan))]
        return float(np.mean(vs)) if vs else 0.0

    def _med(key: str) -> float:
        vs = [r[key] for r in rows if np.isfinite(r.get(key, np.nan))]
        return float(np.median(vs)) if vs else 0.0

    ious = np.asarray([r["iou"] for r in rows if np.isfinite(r["iou"])], dtype=np.float64)
    overs = np.asarray([r["precniva_pct"] for r in rows if np.isfinite(r["precniva_pct"])], dtype=np.float64)
    return {
        "masks_n": int(len(rows)),
        "iou": _mean("iou"),
        "iou_p5": float(np.percentile(ious, 5)) if len(ious) else 0.0,
        "iou_min": float(np.min(ious)) if len(ious) else 0.0,
        "precniva_pct": _mean("precniva_pct"),
        "precniva_p90": float(np.percentile(overs, 90)) if len(overs) else 0.0,
        "precniva_max": float(np.max(overs)) if len(overs) else 0.0,
        "nedoplni_pct": _mean("nedoplni_pct"),
        "kontura_am_pct": _mean("kontura_am_pct"),
        "kontura_ma_pct": _mean("kontura_ma_pct"),
        "rez_okraje_pct": _mean("rez_okraje_pct"),
        "rez_sirka_log": _mean("rez_sirka_log"),
        "h_ratio_med": _med("h_ratio"),
        "w_ratio_med": _med("w_ratio"),
        "top_dy_med": _med("top_dy_pct"),
        "bot_dy_med": _med("bot_dy_pct"),
    }
