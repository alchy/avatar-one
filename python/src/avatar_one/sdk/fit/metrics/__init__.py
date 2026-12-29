"""Objektivní metriky kvality pohybu a siluety pro `MotionClip` (`avatar_one.sdk.fit.metrics`).

Vrstva `sdk/fit` používá výhradně `sdk/core` (`MotionClip`, `Pose`, `Template`, `kinematics`, `Camera`, `dqs_raster`).
"""

from __future__ import annotations

import math
import pathlib
from typing import Sequence

import numpy as np

from avatar_one.sdk.core.body_assets import find_body_rig
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import keypoints_batch
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import DEFAULT_SPECIES_TEMPLATE, REPO_ROOT as _REPO_ROOT, default_species_template
from avatar_one.sdk.core.species import Template, load_template, template_sha8

from .motion_quality import (
    HEAD_KP_NAMES,
    KEYS,
    MOT_J,
    RYV_MOCAP_REF_MS3,
    RYV_OVERSMOOTH_MS3,
    agg,
    ankle_lift_ratio,
    effective_step_fps,
    kinematics_and_contact_metrics,
    quality,
    ryv_ok_band,
)
from .silhouette_metrics import (
    bbox_metrics,
    compute_frame_silhouette_metrics,
    evaluate_silhouette_sequence,
    rasterize_clip_silhouettes,
    rasterize_pose_capsules,
    slice_metrics,
)


def _default_template() -> Template:
    return load_template(default_species_template())


def motion_metrics_provenance(
    template: Template | None = None,
    *,
    body_rig_path: str | pathlib.Path | None = None,
) -> dict[str, str]:
    """Vrátí identitu aktivní kostry (`skeleton_id`, `skeleton_sha8`) a rigu těla (`body_rig`)."""
    tpl = template if template is not None else _default_template()
    rp = pathlib.Path(body_rig_path) if body_rig_path else find_body_rig()
    return {
        "skeleton_id": str(tpl.id),
        "skeleton_sha8": template_sha8(tpl),
        "body_rig": rp.name if rp is not None else "",
    }


def _clean_num(val, default: float = 0.0) -> float:
    if val is None:
        return float(default)
    f = float(val)
    return round(f, 4) if math.isfinite(f) else float(default)


def evaluate_motion_clip(
    clip: MotionClip,
    template: Template | None = None,
    floor_n: np.ndarray | Sequence[float] | None = None,
    masks=None,
    proj_masks=None,
    *,
    cameras: Sequence[Camera] | Camera | None = None,
    mask_scale: float = 1.0,
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    kp2d_det: np.ndarray | None = None,
    kp2d_score: np.ndarray | None = None,
    ref_kp3d: np.ndarray | None = None,
    include_provenance: bool = False,
) -> dict[str, float | int | str]:
    """Kompletní objektivní vyhodnocení `MotionClip` -> JSON-safe `dict[str, float | int]`.

    Zahrnuje:
      - metriky otáčení a kroků (`spin_stoj_100`, `otoc_bez_kroku_100`, `otocky_100`, `predozad_100`,
        `zamena_lp_100`, `stani_mih_100`, `stani_noha_ms`, `sire_postoje_ptp_cm`, `kroky_n`, `stupne_na_krok`),
      - dynamiku a kontakt se zemí (`ryv_ms3`, `ryv_cm`, `skoky_100`, `opora_pct`, `skluz_ms`,
        `odlepeni_100`, `zdvih_pomer`),
      - siluetové metriky (`iou`, `precniva_pct`, `nedoplni_pct`, atd.), pokud jsou předány `masks`
        (s předpočítanými `proj_masks`, DQS `vertices`/`faces`, nebo automatickou rasterizací kapslí).
    """
    tpl = template if template is not None else _default_template()
    kp_names = [k.name for k in tpl.keypoints]
    cam_seq = [cameras] if isinstance(cameras, Camera) else (list(cameras) if cameras is not None else [])
    has_ground = (
        not np.allclose(clip.ground_R, np.eye(3), atol=1e-5)
        or not np.allclose(clip.ground_shift, 0.0, atol=1e-5)
        or abs(float(clip.ground_d)) > 1e-5
    )
    eff_floor_n = floor_n
    if has_ground and cam_seq and all(np.allclose(c.t, 0.0, atol=1e-5) for c in cam_seq):
        g_r_orig = np.asarray(clip.ground_R, dtype=np.float64)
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
        base_fn = np.array([0.0, 1.0, 0.0], dtype=np.float64) if floor_n is None else np.asarray(floor_n, dtype=np.float64)
        eff_floor_n = g_r_orig.T @ base_fn

    X = np.concatenate([clip.root_pos, clip.root_rot, clip.q], axis=1)
    kp3d = keypoints_batch(tpl, X, clip.height)

    kp2d_proj: np.ndarray | None = None
    img_size: tuple[float, float] | np.ndarray | None = None
    if isinstance(cameras, Camera):
        img_size = (float(cameras.width), float(cameras.height))
    elif cam_seq:
        img_size = np.array(
            [(float(cam_seq[min(t, len(cam_seq) - 1)].width), float(cam_seq[min(t, len(cam_seq) - 1)].height)) for t in range(clip.T)],
            dtype=np.float64,
        )
    if kp2d_det is not None and cameras is not None:
        kp2d_proj = np.empty((clip.T, len(kp_names), 2), dtype=np.float64)
        for t in range(clip.T):
            cam = cameras if isinstance(cameras, Camera) else cameras[min(t, len(cameras) - 1)]
            uv_t, z_t = cam.project(kp3d[t])
            kp2d_proj[t] = np.where(z_t[:, None] > 1e-3, uv_t, np.nan)

    mq = quality(kp3d, clip.frames, kp_names, fps=clip.fps, ref=ref_kp3d, floor_n=eff_floor_n)
    kc = kinematics_and_contact_metrics(
        kp3d,
        clip.frames,
        kp_names,
        fps=clip.fps,
        floor_n=eff_floor_n,
        height=clip.height,
        kp2d_proj=kp2d_proj,
        kp2d_det=kp2d_det,
        kp2d_score=kp2d_score,
        img_size=img_size,
    )

    out: dict[str, float | int] = {
        "n_frames": int(clip.T),
        "kroky_n": int(mq.get("kroky_n", 0) or 0),
        "spin_stoj_frames": int(mq.get("spin_stoj_frames", 0) or 0),
        "otoc_bez_kroku_windows": int(mq.get("otoc_bez_kroku_windows", 0) or 0),
        "spin_stoj_100": _clean_num(mq.get("spin_stoj_100")),
        "otoc_bez_kroku_100": _clean_num(mq.get("otoc_bez_kroku_100")),
        "otocky_100": _clean_num(mq.get("otocky_100")),
        "predozad_100": _clean_num(mq.get("predozad_100")),
        "zamena_lp_100": _clean_num(mq.get("zamena_lp_100")),
        "stani_mih_100": _clean_num(mq.get("stani_mih_100")),
        "stani_noha_ms": _clean_num(mq.get("stani_noha_ms")),
        "sire_postoje_ptp_cm": _clean_num(mq.get("sire_postoje_ptp_cm")),
        "stupne_na_krok": _clean_num(mq.get("stupne_na_krok")),
        "ryv_ms3": _clean_num(kc.get("ryv_ms3")),
        "ryv_cm": _clean_num(kc.get("ryv_cm")),
        "skoky_100": _clean_num(kc.get("skoky_100")),
        "opora_pct": _clean_num(kc.get("opora_pct")),
        "skluz_ms": _clean_num(kc.get("skluz_ms")),
        "odlepeni_100": _clean_num(kc.get("odlepeni_100")),
        "zdvih_pomer": _clean_num(kc.get("zdvih_pomer")),
    }
    if ref_kp3d is not None and np.isfinite(mq.get("smer_chyba_pct", np.nan)):
        out["smer_chyba_pct"] = _clean_num(mq["smer_chyba_pct"])
    if kp2d_proj is not None and kp2d_det is not None:
        for k_kp in ("kp2d_med_px", "kp2d_p90_px", "kp_pct", "head_kp_pct"):
            if np.isfinite(kc.get(k_kp, np.nan)):
                out[k_kp] = _clean_num(kc[k_kp])

    if masks is not None:
        p_masks = proj_masks
        if p_masks is None:
            p_masks = rasterize_clip_silhouettes(
                clip,
                tpl,
                masks,
                cameras=cameras,
                mask_scale=mask_scale,
                vertices=vertices,
                faces=faces,
            )
        sil = evaluate_silhouette_sequence(p_masks, masks, frames=clip.frames)
        for k, v in sil.items():
            out[k] = int(v) if isinstance(v, int) else _clean_num(v)

    if include_provenance:
        out.update(motion_metrics_provenance(tpl))

    return out


__all__ = [
    "HEAD_KP_NAMES",
    "KEYS",
    "MOT_J",
    "RYV_MOCAP_REF_MS3",
    "RYV_OVERSMOOTH_MS3",
    "agg",
    "ankle_lift_ratio",
    "bbox_metrics",
    "compute_frame_silhouette_metrics",
    "effective_step_fps",
    "evaluate_motion_clip",
    "evaluate_silhouette_sequence",
    "kinematics_and_contact_metrics",
    "motion_metrics_provenance",
    "quality",
    "rasterize_clip_silhouettes",
    "rasterize_pose_capsules",
    "ryv_ok_band",
    "slice_metrics",
]
