"""68-point facial landmark detection (RTMW / COCO-WholeBody) and canonical head mesh mapping.

Uses `rtmlib.Wholebody` (COCO-WholeBody 133 keypoints, where indices 23..90 are the
standard iBUG 68-point facial landmarks) with automatic offline loading of cached ONNX
checkpoints in `~/.cache/rtmlib/hub/checkpoints/`.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Sequence

import numpy as np

_LOG = logging.getLogger(__name__)

# COCO-WholeBody 133-keypoint slice for iBUG 68-point facial landmarks
WHOLEBODY_FACE_START = 23
WHOLEBODY_FACE_END = 91  # exclusive (68 points: 23..90)

# Canonical 14-point subset of iBUG 68 landmarks used for 3D head fitting:
#   3: right jaw, 8: chin, 13: left jaw
#  19: right brow mid, 24: left brow mid
#  30: nose tip
#  36: right eye outer, 39: right eye inner, 42: left eye inner, 45: left eye outer
#  48: right mouth corner, 51: upper lip center, 54: left mouth corner, 57: lower lip center
CANONICAL_FACE68_INDICES: tuple[int, ...] = (3, 8, 13, 19, 24, 30, 36, 39, 42, 45, 48, 51, 54, 57)

# Anatomical left (+X in canonical head coords) and right (-X) subsets for yaw occlusion gating
FACE68_LEFT_SIDE: frozenset[int] = frozenset({13, 24, 42, 45, 54})
FACE68_RIGHT_SIDE: frozenset[int] = frozenset({3, 19, 36, 39, 48})

# Candidate local cached ONNX models in priority order: (filename, input_size_wh)
_CACHED_DET_CANDIDATES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("yolox_m_8xb8-300e_humanart-c2c7a14a.onnx", (640, 640)),
    ("yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx", (416, 416)),
)
_CACHED_POSE_CANDIDATES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx", (288, 384)),
    ("rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx", (192, 256)),
    ("rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx", (192, 256)),
)


def _rtmlib_cache_root() -> pathlib.Path:
    """Return user-local rtmlib cache directory (`~/.cache/rtmlib`)."""
    return pathlib.Path.home() / ".cache" / "rtmlib"


def _find_cached_wholebody_onnx(
    cache_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, tuple[int, int], pathlib.Path, tuple[int, int]] | None:
    """Locate cached YOLOX detector and RTMW WholeBody pose ONNX files on disk."""
    if cache_dir is not None:
        sub = cache_dir / "hub" / "checkpoints"
        root = sub if sub.is_dir() else cache_dir
    else:
        root = _rtmlib_cache_root() / "hub" / "checkpoints"
    if not root.is_dir():
        return None

    det_match: tuple[pathlib.Path, tuple[int, int]] | None = None
    for fname, sz in _CACHED_DET_CANDIDATES:
        p = root / fname
        if p.is_file():
            det_match = (p, sz)
            break

    pose_match: tuple[pathlib.Path, tuple[int, int]] | None = None
    for fname, sz in _CACHED_POSE_CANDIDATES:
        p = root / fname
        if p.is_file():
            pose_match = (p, sz)
            break

    if det_match is not None and pose_match is not None:
        return det_match[0], det_match[1], pose_match[0], pose_match[1]
    return None


class FaceLandmarkDetector:
    """68-point facial landmark detector backed by `rtmlib.Wholebody` (ONNX Runtime)."""

    def __init__(
        self,
        mode: str = "performance",
        backend: str = "onnxruntime",
        device: str = "cpu",
        cache_dir: str | pathlib.Path | None = None,
        allow_download: bool = False,
    ) -> None:
        self._model = None
        self.det_path: pathlib.Path | None = None
        self.pose_path: pathlib.Path | None = None

        try:
            import rtmlib  # type: ignore[import-untyped]
        except Exception as exc:
            _LOG.debug("rtmlib is not available: %s", exc)
            return

        cdir = pathlib.Path(cache_dir) if cache_dir is not None else None
        cached = _find_cached_wholebody_onnx(cdir)
        try:
            if cached is not None:
                det_p, det_sz, pose_p, pose_sz = cached
                self._model = rtmlib.Wholebody(
                    det=str(det_p),
                    det_input_size=det_sz,
                    pose=str(pose_p),
                    pose_input_size=pose_sz,
                    backend=backend,
                    device=device,
                )
                self.det_path = det_p
                self.pose_path = pose_p
            elif allow_download:
                self._model = rtmlib.Wholebody(
                    mode=mode,
                    backend=backend,
                    device=device,
                )
        except Exception as exc:
            _LOG.debug("Failed to initialize rtmlib.Wholebody: %s", exc)
            self._model = None

    @property
    def available(self) -> bool:
        """True when the underlying ONNX WholeBody model is initialized and ready."""
        return self._model is not None

    def detect(
        self,
        bgr: np.ndarray,
        head_bbox_xyxy: tuple[float, float, float, float] | None = None,
        min_mean_score: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Detect 68 iBUG facial landmarks in a BGR image.

        Returns `(lm68_px (68, 2) float64, lm68_score (68,) float64)` for the person closest
        to `head_bbox_xyxy` (or the largest/highest-confidence person), or `None` if unavailable
        or below confidence threshold. Never raises.
        """
        if self._model is None:
            return None
        if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
            return None
        if bgr.shape[0] < 16 or bgr.shape[1] < 16 or bgr.shape[2] < 3:
            return None

        try:
            keypoints, scores = self._model(bgr)
        except Exception as exc:
            _LOG.debug("rtmlib.Wholebody inference failed: %s", exc)
            return None

        if keypoints is None or scores is None:
            return None
        kp_arr = np.asarray(keypoints, dtype=np.float64)
        sc_arr = np.asarray(scores, dtype=np.float64)
        if kp_arr.ndim != 3 or sc_arr.ndim != 2:
            return None
        if kp_arr.shape[0] == 0 or kp_arr.shape[1] < WHOLEBODY_FACE_END or kp_arr.shape[2] < 2:
            return None
        if sc_arr.shape[0] != kp_arr.shape[0] or sc_arr.shape[1] < WHOLEBODY_FACE_END:
            return None

        lm68_all = kp_arr[:, WHOLEBODY_FACE_START:WHOLEBODY_FACE_END, :2]
        sc68_all = np.clip(sc_arr[:, WHOLEBODY_FACE_START:WHOLEBODY_FACE_END], 0.0, 1.0)

        best_idx = -1
        if head_bbox_xyxy is not None and len(head_bbox_xyxy) == 4:
            x0, y0, x1, y1 = (float(v) for v in head_bbox_xyxy)
            tx = 0.5 * (x0 + x1)
            ty = 0.5 * (y0 + y1)
            scale = max(abs(x1 - x0), abs(y1 - y0), 16.0)
            best_dist = float("inf")
            for i in range(lm68_all.shape[0]):
                pts = lm68_all[i]
                sc = sc68_all[i]
                fin = np.isfinite(pts).all(axis=1) & np.isfinite(sc)
                if int(np.sum(fin)) < 20:
                    continue
                if float(np.mean(sc[fin])) < float(min_mean_score):
                    continue
                center = np.median(pts[fin], axis=0)
                d = float(np.hypot(center[0] - tx, center[1] - ty))
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_idx < 0 or best_dist > 3.5 * scale:
                return None
        else:
            best_rank = -1.0
            for i in range(lm68_all.shape[0]):
                pts = lm68_all[i]
                sc = sc68_all[i]
                fin = np.isfinite(pts).all(axis=1) & np.isfinite(sc)
                if int(np.sum(fin)) < 20:
                    continue
                mean_sc = float(np.mean(sc[fin]))
                if mean_sc < float(min_mean_score):
                    continue
                span = pts[fin].max(axis=0) - pts[fin].min(axis=0)
                area = max(float(span[0] * span[1]), 1.0)
                rank = mean_sc * float(np.sqrt(area))
                if rank > best_rank:
                    best_rank = rank
                    best_idx = i
            if best_idx < 0:
                return None

        lm68 = lm68_all[best_idx].copy()
        sc68 = sc68_all[best_idx].copy()
        valid = np.isfinite(lm68).all(axis=1) & np.isfinite(sc68)
        if int(np.sum(valid & (sc68 >= 0.20))) < 20:
            return None
        sc68[~valid] = 0.0
        lm68[~valid] = 0.0
        return lm68, sc68


_DEFAULT_DETECTOR: FaceLandmarkDetector | None = None


def _get_default_detector() -> FaceLandmarkDetector:
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = FaceLandmarkDetector()
    return _DEFAULT_DETECTOR


def detect_face_landmarks_68(
    bgr: np.ndarray,
    head_bbox_xyxy: tuple[float, float, float, float] | None = None,
    detector: FaceLandmarkDetector | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Detect 68 iBUG facial landmarks in `bgr` using a cached offline WholeBody detector.

    Returns `(lm68_px (68, 2) float64, lm68_score (68,) float64)` or `None` on failure /
    low confidence / missing runtime dependencies.
    """
    try:
        det = detector if detector is not None else _get_default_detector()
        return det.detect(bgr, head_bbox_xyxy=head_bbox_xyxy)
    except Exception as exc:
        _LOG.debug("detect_face_landmarks_68 failed: %s", exc)
        return None


def yaw_gate_face68_weights(
    lm68_indices: Sequence[int],
    scores: np.ndarray,
    yaw_deg: float,
    min_score: float = 0.35,
    weight_scale: float = 0.65,
) -> np.ndarray:
    """Smoothly gate occluded far-side facial landmark weights by head yaw (degrees).

    Convention (matching `turnaround_fit.py`):
      - `yaw_deg > 25°`: person turns toward their left (+X), occluding left-side landmarks.
      - `yaw_deg < -25°`: person turns toward their right (-X), occluding right-side landmarks.
      - `|yaw_deg| > 75°`: facial landmarks are unreliable and gated to 0.
    """
    sc = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    if abs(float(yaw_deg)) > 75.0:
        return np.zeros_like(sc)

    # Smooth attenuation as |yaw| approaches 75 deg
    global_gate = float(np.clip((75.0 - abs(float(yaw_deg))) / 20.0, 0.25, 1.0))
    left_gate = float(np.clip((55.0 - float(yaw_deg)) / 30.0, 0.0, 1.0)) if yaw_deg > 25.0 else 1.0
    right_gate = float(np.clip((55.0 + float(yaw_deg)) / 30.0, 0.0, 1.0)) if yaw_deg < -25.0 else 1.0

    weights = np.zeros_like(sc)
    for i, lm_idx in enumerate(lm68_indices):
        s_i = float(sc[i])
        if not np.isfinite(s_i) or s_i < float(min_score):
            continue
        side_gate = 1.0
        if int(lm_idx) in FACE68_LEFT_SIDE:
            side_gate = left_gate
        elif int(lm_idx) in FACE68_RIGHT_SIDE:
            side_gate = right_gate
        weights[i] = s_i * float(weight_scale) * global_gate * side_gate
    return weights


def map_face68_to_template_vertices(
    positions: np.ndarray,
    landmarks: dict[str, int] | None = None,
) -> dict[int, int]:
    """Map canonical subset of iBUG 68 landmarks onto nearest distinct vertices of a head mesh.

    Canonical head coordinates: +X = person's left, +Y = up, +Z = forward (nose).
    Uses cranial geometry (nose tip, crown, eye centers, chin) so neck/shoulder bust
    geometry never biases facial landmark placement.
    """
    from avatar_one.sdk.head.expression import estimate_eye_centers as _estimate_eye_centers

    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) < len(CANONICAL_FACE68_INDICES):
        raise ValueError(f"Expected positions (N, 3) with N >= {len(CANONICAL_FACE68_INDICES)}, got {pos.shape}")

    lms = landmarks or {}
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]

    # Cranial reference points
    if "pronasale" in lms and 0 <= int(lms["pronasale"]) < len(pos):
        v_nose = int(lms["pronasale"])
    else:
        v_nose = int(np.argmax(z - 1.2 * np.abs(x)))
    p_nose = pos[v_nose]

    if "vertex" in lms and 0 <= int(lms["vertex"]) < len(pos):
        p_top = pos[int(lms["vertex"])]
    else:
        p_top = pos[int(np.argmax(y))]

    eye_l_3d, eye_r_3d, r_eye = _estimate_eye_centers(pos)

    # Derive cranial scale from crown-to-nose height so bust shoulders never bias face targets
    head_h = max(float(p_top[1] - p_nose[1]), 0.06)
    face_band = pos[np.abs(y - p_nose[1]) < 0.5 * head_h]
    if len(face_band) < 12:
        face_band = pos
    face_hw = max(0.5 * float(face_band[:, 0].max() - face_band[:, 0].min()), 0.04)
    face_z_front = float(p_nose[2])
    face_z_mid = 0.5 * float(face_band[:, 2].min() + face_band[:, 2].max())

    cx = float(p_nose[0])
    ny = float(p_nose[1])
    eye_y = 0.5 * (float(eye_l_3d[1]) + float(eye_r_3d[1]))
    eye_dx = max(0.5 * (abs(float(eye_l_3d[0]) - cx) + abs(float(eye_r_3d[0]) - cx)), 0.18 * face_hw)
    eye_z_surf = 0.5 * (float(eye_l_3d[2]) + float(eye_r_3d[2])) + float(r_eye)

    # Symmetrized target 3D positions for canonical 14 landmarks
    inner_dx = max(eye_dx - 0.85 * float(r_eye), 0.12 * face_hw)
    outer_dx = min(eye_dx + 0.95 * float(r_eye), 0.72 * face_hw)
    mouth_dx = 0.30 * face_hw
    jaw_dx = 0.72 * face_hw

    targets_center: list[tuple[int, np.ndarray]] = [
        (30, p_nose.copy()),
        (51, np.array([cx, ny - 0.18 * head_h, face_z_front - 0.08 * head_h], dtype=np.float64)),
        (57, np.array([cx, ny - 0.31 * head_h, face_z_front - 0.12 * head_h], dtype=np.float64)),
        (
            8,
            pos[int(lms["menton"])].copy()
            if "menton" in lms and 0 <= int(lms["menton"]) < len(pos)
            else np.array([cx, ny - 0.55 * head_h, face_z_front - 0.18 * head_h], dtype=np.float64),
        ),
    ]

    # Bilateral pairs: (right_idx [-X], left_idx [+X], dx, y, z)
    targets_pairs: list[tuple[int, int, float, float, float]] = [
        (36, 45, outer_dx, eye_y + 0.01 * head_h, eye_z_surf - 0.05 * head_h),
        (39, 42, inner_dx, eye_y - 0.01 * head_h, eye_z_surf + 0.05 * head_h),
        (19, 24, eye_dx, eye_y + 0.14 * head_h, face_z_front - 0.10 * head_h),
        (48, 54, mouth_dx, ny - 0.24 * head_h, face_z_front - 0.16 * head_h),
        (3, 13, jaw_dx, ny - 0.36 * head_h, face_z_mid + 0.25 * (face_z_front - face_z_mid)),
    ]

    used: set[int] = set()
    mapping: dict[int, int] = {}

    def _pick_nearest(target_xyz: np.ndarray, side_mask: np.ndarray | None = None) -> int:
        d2 = np.sum((pos - target_xyz[None, :]) ** 2, axis=1)
        if used:
            d2[list(used)] = np.inf
        if side_mask is not None:
            masked = np.where(side_mask, d2, np.inf)
            if np.isfinite(masked).any():
                idx = int(np.argmin(masked))
                used.add(idx)
                return idx
        idx = int(np.argmin(d2))
        used.add(idx)
        return idx

    # Map center landmarks first (nose tip exact when available)
    for lm_idx, t_xyz in targets_center:
        if lm_idx == 30 and v_nose not in used:
            used.add(v_nose)
            mapping[30] = v_nose
        else:
            mapping[lm_idx] = _pick_nearest(t_xyz)

    right_mask = x < cx
    left_mask = x > cx
    for r_idx, l_idx, dx, ty, tz in targets_pairs:
        t_r = np.array([cx - dx, ty, tz], dtype=np.float64)
        t_l = np.array([cx + dx, ty, tz], dtype=np.float64)
        mapping[r_idx] = _pick_nearest(t_r, side_mask=right_mask)
        mapping[l_idx] = _pick_nearest(t_l, side_mask=left_mask)

    return mapping
