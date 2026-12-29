"""Čistá extrakce masek popředí pro libovolná (i ne-studiová) videa bez vazeb na starý kód.

3-vrstvý pipeline v `extract_foreground_masks(video_path, frames, ...)`:
  1. Okamžitá cache (`masks.npz` / `outline.npz` v `cache_dir`, `data/masks/<video>/` nebo externí keši z `core.paths`).
  2. Přímá ONNX inference `u2net_human_seg.onnx` přes `onnxruntime` (funguje na libovolném rušném pozadí bez balíčku `rembg`).
  3. OpenCV fallback: přesný ořez jednolitého pozadí (`bg_std < 20`) nebo GrabCut s volitelnou `hint_mask`.
"""

from __future__ import annotations

import logging
import os
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)
MASK_CACHE_VER = 2  # B6/4d3c999: verze keše masks.npz (starší soubory bez ver mají ver=0 a přepočítají se)


def _resolve_cache_file(cache_path: str | os.PathLike | None) -> pathlib.Path | None:
    if not cache_path:
        return None
    p = pathlib.Path(cache_path)
    p = (p / "masks.npz") if p.is_dir() else p
    return p if p.is_file() else None


def mask_cache_version(cache_path: str | os.PathLike | None) -> int:
    """Vrátí uloženou verzi `ver` z `masks.npz` (0 = neexistuje nebo starý formát bez `ver`)."""
    p = _resolve_cache_file(cache_path)
    if p is None:
        return 0
    try:
        with np.load(p, allow_pickle=False) as z:
            return int(np.asarray(z["ver"]).reshape(-1)[0]) if "ver" in z.files else 0
    except Exception:
        return 0


def mask_cache_is_fresh(cache_path: str | os.PathLike | None) -> bool:
    """True pokud `masks.npz` existuje, obsahuje pole `mask` a má `ver >= MASK_CACHE_VER`."""
    p = _resolve_cache_file(cache_path)
    if p is None:
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            return "ver" in z.files and "mask" in z.files and int(np.asarray(z["ver"]).reshape(-1)[0]) >= MASK_CACHE_VER
    except Exception:
        return False


@dataclass
class ForegroundMasks:
    """Sada binárních masek popředí pro vybrané snímky videa."""

    masks: dict[int, np.ndarray]   # frame_idx -> bool (h, w)
    scale: float                   # px masky / px zdrojového videa
    src_size: tuple[int, int]      # (W_src, H_src)
    source: str                    # "cache" | "onnx" | "studio" | "grabcut"


def find_mask_cache(
    video_stem: str, cache_dir: str | os.PathLike | None = None, require_fresh: bool = False,
) -> pathlib.Path | None:
    """Najde předpočítaný `masks.npz` pro `video_stem` (upřednostní aktuální `ver >= MASK_CACHE_VER`)."""
    from avatar_one.sdk.core.paths import mask_cache_candidates
    existing = [p for p in mask_cache_candidates(video_stem, cache_dir=cache_dir) if p.is_file()]
    fresh = next((p for p in existing if mask_cache_is_fresh(p)), None)
    return fresh if fresh is not None else (None if require_fresh else (existing[0] if existing else None))


def find_u2net_onnx(onnx_path: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Najde ONNX model `u2net_human_seg.onnx` přes `avatar_one.sdk.core.paths`."""
    from avatar_one.sdk.core.paths import find_u2net_onnx_model
    return find_u2net_onnx_model(onnx_path)


def _clean_largest_component(mask_u8: np.ndarray, close_ksize: int = 3) -> np.ndarray:
    """Morfologické vyčištění + ponechání největší souvislé oblasti (zachovává vnitřní díry / mezeru pod paží)."""
    m = mask_u8
    if close_ksize >= 3:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return (m > 0) if n_lbl <= 1 else (labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))))


def segment_person_onnx(bgr: np.ndarray, session, keep_all_components: bool = False) -> np.ndarray:
    """Segmentace osoby z BGR snímku pomocí `u2net_human_seg.onnx` (`onnxruntime.InferenceSession`)."""
    H, W = bgr.shape[:2]
    inp = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    mx = float(inp.max())
    if mx > 1e-6:
        inp /= mx
    inp = ((inp - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)).transpose(2, 0, 1)[None, ...]
    pred = np.asarray(session.run(None, {session.get_inputs()[0].name: inp})[0][0, 0], dtype=np.float32)
    pmin, pmax = float(pred.min()), float(pred.max())
    if pmax - pmin > 1e-6:
        pred = (pred - pmin) / (pmax - pmin)
    mask_u8 = (cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255
    if keep_all_components:
        return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    return _clean_largest_component(mask_u8)


def segment_person_opencv(bgr: np.ndarray, hint_mask: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Fallback bez ONNX: přesný ořez na studiovém pozadí (`bg_std < 20`), jinak GrabCut."""
    H, W = bgr.shape[:2]
    corners = np.concatenate([
        bgr[:12, :12].reshape(-1, 3), bgr[:12, -12:].reshape(-1, 3),
        bgr[-12:, :12].reshape(-1, 3), bgr[-12:, -12:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_med, bg_std = np.median(corners, axis=0), float(np.std(corners))
    has_hint = hint_mask is not None and hint_mask.shape[:2] == (H, W) and (hint_mask > 0).any()
    if bg_std < 20.0:
        m = (np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=-1) > 20.0).astype(np.uint8) * 255
        if has_hint:
            m = cv2.bitwise_and(m, cv2.dilate((hint_mask > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))))
        return _clean_largest_component(m), "studio"

    bgd_m, fgd_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    gc = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
    if has_hint:
        hm = (hint_mask > 0).astype(np.uint8)
        gc[cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) == 0] = cv2.GC_BGD
        gc[hm > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0] = cv2.GC_FGD
        mode, rect = cv2.GC_INIT_WITH_MASK, None
    else:
        mx, my = max(2, int(W * 0.12)), max(2, int(H * 0.05))
        mode, rect = cv2.GC_INIT_WITH_RECT, (mx, my, max(4, W - 2 * mx), max(4, H - 2 * my))
    try:
        cv2.grabCut(bgr, gc, rect, bgd_m, fgd_m, 2, mode)
        return _clean_largest_component(np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)), "grabcut"
    except Exception:
        return ((hint_mask > 0) if (hint_mask is not None and hint_mask.shape[:2] == (H, W)) else np.zeros((H, W), dtype=bool)), "grabcut"


def _smooth_closed_pts(pts: np.ndarray, smooth_win: int) -> np.ndarray:
    w = int(smooth_win)
    if w > 0 and len(pts) >= 2 * w + 3:
        pad = np.vstack([pts[-w:], pts, pts[:w]])
        ker = np.ones(2 * w + 1, dtype=np.float32) / float(2 * w + 1)
        return np.stack([np.convolve(pad[:, 0], ker, mode="valid"), np.convolve(pad[:, 1], ker, mode="valid")], axis=-1).astype(np.float32)
    return pts


def extract_mask_contours(mask: np.ndarray, min_hole_area: float = 24.0, smooth_win: int = 3) -> list[np.ndarray]:
    """Extrahuje vnější obrys i vnitřní díry (např. mezeru mezi rukou a pasem) přes `cv2.RETR_CCOMP`."""
    contours, hier = cv2.findContours((np.asarray(mask) > 0).astype(np.uint8) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hier is None:
        return []
    h0 = hier[0]
    outer_ids = [i for i in range(len(contours)) if int(h0[i][3]) == -1]
    if not outer_ids:
        return []
    best_outer = max(outer_ids, key=lambda i: cv2.contourArea(contours[i]))
    keep_ids = [best_outer] + [i for i in range(len(contours)) if int(h0[i][3]) == best_outer and cv2.contourArea(contours[i]) >= float(min_hole_area)]
    return [pts for cid in keep_ids if len(pts := _smooth_closed_pts(contours[cid].reshape(-1, 2).astype(np.float32), smooth_win)) >= 3]


def extract_mask_spline(mask: np.ndarray, smooth_win: int = 7) -> np.ndarray:
    """Extrahuje vyhlazený vnější obrys `(K, 2)` float32 v pixelech masky."""
    contours, _ = cv2.findContours((np.asarray(mask) > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    return _smooth_closed_pts(max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32), smooth_win)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """2D IoU dvou binárních masek stejného tvaru."""
    a, b = np.asarray(mask_a) > 0, np.asarray(mask_b) > 0
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    union = int((a | b).sum())
    return float((a & b).sum()) / float(union) if union > 0 else 0.0


def filter_disconnected_by_pose(
    mask: np.ndarray, kp2d: np.ndarray | None, scale: float = 1.0, radius: int = 6,
    score: np.ndarray | None = None, min_score: float = 0.30,
) -> np.ndarray:
    """Odstraní nespojité komponenty masky mimo ragdoll kostru (svítidla, stativy, vodoznaky, 2. osoba).
    Ponechá souvislé 8-komponenty obsahující alespoň 1 validní 2D kloub (`score >= min_score`) v `radius` px.
    """
    m = np.asarray(mask) > 0
    if kp2d is None or not m.any():
        return m
    h, w = m.shape[:2]
    n_cc, labels, _, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n_cc <= 2:
        return m  # max 1 komponenta popředí → nic neodstraňujeme
    raw_kp = np.asarray(kp2d, dtype=np.float32)
    kp = raw_kp[..., :2].copy() * float(scale)
    if score is not None:
        sc = np.asarray(score, dtype=np.float32).reshape(-1)
        kp[sc[: len(kp)] < float(min_score)] = np.nan
    elif raw_kp.ndim == 2 and raw_kp.shape[-1] >= 3:
        kp[raw_kp[:, 2] < float(min_score)] = np.nan
    finite = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1]) & (kp[:, 0] > 0) & (kp[:, 0] < w) & (kp[:, 1] > 0) & (kp[:, 1] < h)
    pts = kp[finite]
    if len(pts) < 4:
        return m
    hits = np.zeros(n_cc, dtype=int)
    rad = max(1, int(radius))
    for x, y in pts:
        ix, iy = int(round(float(x))), int(round(float(y)))
        for lb in np.unique(labels[max(0, iy - rad):min(h, iy + rad + 1), max(0, ix - rad):min(w, ix + rad + 1)]):
            if lb > 0:
                hits[int(lb)] += 1
    if hits[1:].max() == 0:
        return m
    keep_ids = np.nonzero(hits >= 1)[0]
    keep_ids = keep_ids[keep_ids > 0]
    return np.isin(labels, keep_ids) if len(keep_ids) > 0 else m


def _kp_mask_hit_rate(
    masks_by_fr: dict[int, np.ndarray],
    kp_by_fr: dict[int, tuple[np.ndarray, np.ndarray | None]],
    scale: float,
) -> float:
    hits, total = 0, 0
    for fi, mf in list(masks_by_fr.items())[:8]:
        pair = kp_by_fr.get(fi)
        if pair is None or not mf.any():
            continue
        raw_kp, sc_t = pair
        kp = np.asarray(raw_kp, dtype=np.float32)[..., :2] * float(scale)
        ok = np.isfinite(kp).all(-1)
        if sc_t is not None:
            ok &= np.asarray(sc_t, dtype=np.float32).reshape(-1)[: len(kp)] >= 0.30
        elif raw_kp.ndim == 2 and raw_kp.shape[-1] >= 3:
            ok &= np.asarray(raw_kp[:, 2], dtype=np.float32) >= 0.30
        hm, wm = mf.shape[:2]
        for x, y in kp[ok]:
            total += 1
            ix, iy = int(round(float(x))), int(round(float(y)))
            if 0 <= ix < wm and 0 <= iy < hm and mf[max(0, iy - 6):min(hm, iy + 7), max(0, ix - 6):min(wm, ix + 7)].any():
                hits += 1
    return float(hits) / float(total) if total > 0 else 0.0


def _reconcile_mask_scale(
    mask_hw: tuple[int, int], cached_scale: float, *, src_size: tuple[float, float] | None = None,
    kp2d_arr: np.ndarray | None = None, kp2d_score: np.ndarray | None = None,
    sample_masks: dict[int, np.ndarray] | None = None,
    kp_by_fr: dict[int, tuple[np.ndarray, np.ndarray | None]] | None = None,
) -> tuple[float, tuple[int, int]]:
    """Sladí `scale` keše masek se skutečným `(W_src, H_src)` z `video.json` / `kp2d_det`."""
    from avatar_one.sdk.core.camera import reconcile_source_dimensions

    mh, mw = int(mask_hw[0]), int(mask_hw[1])
    sc = float(cached_scale) if (np.isfinite(cached_scale) and float(cached_scale) > 1e-6) else 1.0
    if mw <= 0 or mh <= 0:
        return sc, (0, 0)
    w_imp, h_imp = float(mw) / sc, float(mh) / sc

    if src_size is not None and float(src_size[0]) > 0.0 and float(src_size[1]) > 0.0:
        ws, hs = float(src_size[0]), float(src_size[1])
        sw, sh = float(mw) / ws, float(mh) / hs
        if abs(sw - sh) / max(sw, sh, 1e-6) < 0.05 and abs(sc - sw) / max(sw, 1e-6) > 0.08:
            sc_c = 0.5 * (sw + sh)
            if not (sample_masks and kp_by_fr) or (
                _kp_mask_hit_rate(sample_masks, kp_by_fr, sc_c) >= _kp_mask_hit_rate(sample_masks, kp_by_fr, sc) + 0.05
                or _kp_mask_hit_rate(sample_masks, kp_by_fr, sc) < 0.10
            ):
                return sc_c, (int(round(ws)), int(round(hs)))

    if kp2d_arr is not None:
        rw, rh = reconcile_source_dimensions(w_imp, h_imp, kp2d=kp2d_arr, score=kp2d_score)
        if rw > 1.15 * w_imp or rh > 1.15 * h_imp:
            sw, sh = float(mw) / rw, float(mh) / rh
            if abs(sw - sh) / max(sw, sh, 1e-6) < 0.05:
                sc_best = 0.5 * (sw + sh)
                if sample_masks and kp_by_fr:
                    best_hit = _kp_mask_hit_rate(sample_masks, kp_by_fr, sc)
                    for c_sc in (sc_best, sc * 0.5, sc / 3.0, sc * 0.25, sc / 6.0):
                        h_c = _kp_mask_hit_rate(sample_masks, kp_by_fr, c_sc)
                        if h_c > best_hit + 0.05:
                            best_hit, sc_best = h_c, c_sc
                return sc_best, (int(round(mw / sc_best)), int(round(mh / sc_best)))

    return sc, (int(round(w_imp)), int(round(h_imp)))


def _load_frame_masks_with_outline(
    mz, cache_p: pathlib.Path, want_frames: Sequence[int], prefer_outline: bool = True,
) -> dict[int, np.ndarray]:
    """Načte masky pro `want_frames` z `masks.npz` s řídkým i hustým mapováním `outline.npz` podle ID snímku."""
    m_arr = mz["mask"]
    fr_m = mz["frame"].astype(int) if "frame" in mz.files else np.arange(len(m_arr), dtype=int)
    ix_m = {int(f): i for i, f in enumerate(fr_m)}
    om_arr, ix_o = None, None
    op = cache_p.with_name("outline.npz")
    if prefer_outline and op.is_file():
        try:
            with np.load(op, allow_pickle=True) as oz:
                if "mask" in oz.files:
                    om = oz["mask"]
                    if om.ndim == 3 and len(om) > 0 and om.shape[1:] == m_arr.shape[1:]:
                        mode = str(oz["mode"].item()) if "mode" in oz.files else ""
                        lo_r = 0.20 if mode in ("temporal", "stabilized", "repair") else 0.50
                        hi_r = 1.65 if mode == "repair" else 1.50
                        if "frame" in oz.files:
                            o_fr = np.asarray(oz["frame"], dtype=int).reshape(-1)
                            n_o = min(len(o_fr), len(om))
                            pairs = [(oi, ix_m[int(o_fr[oi])]) for oi in range(n_o) if int(o_fr[oi]) in ix_m]
                            cand_ix = {int(o_fr[oi]): oi for oi in range(n_o)}
                        elif len(om) >= len(m_arr):
                            pairs, cand_ix = [(i, i) for i in range(len(m_arr))], ix_m
                        else:
                            pairs, cand_ix = [], {}
                        if pairs:
                            rm_s = om_s = px_tot = 0
                            for s_i in range(0, len(pairs), 256):
                                ch = pairs[s_i : s_i + 256]
                                om_c, rm_c = om[[p[0] for p in ch]], m_arr[[p[1] for p in ch]]
                                om_s += int(np.count_nonzero(om_c))
                                rm_s += int(np.count_nonzero(rm_c))
                                px_tot += int(om_c.size)
                            rm_cov, om_cov = float(rm_s) / max(px_tot, 1), float(om_s) / max(px_tot, 1)
                            if 0.008 <= om_cov < 0.45 and (rm_cov <= 1e-6 or lo_r * rm_cov <= om_cov <= hi_r * rm_cov):
                                om_arr, ix_o = om, cand_ix
        except Exception as exc:
            _LOG.warning("Selhalo načtení outline.npz (%s): %s", op, exc)
    raw: dict[int, np.ndarray] = {}
    for fi in want_frames:
        fi_i = int(fi)
        if om_arr is not None and ix_o is not None and fi_i in ix_o:
            raw[fi_i] = np.asarray(om_arr[ix_o[fi_i]]) > 0
        elif fi_i in ix_m:
            raw[fi_i] = np.asarray(m_arr[ix_m[fi_i]]) > 0
    return raw


def load_cached_clip_masks(
    video_stem: str, frames: Sequence[int] | np.ndarray, kp2d_det: np.ndarray | None = None,
    kp2d_score: np.ndarray | None = None, cache_dir: str | os.PathLike | None = None,
    *, src_size: tuple[float, float] | None = None, prefer_outline: bool = True,
) -> tuple[dict[int, np.ndarray] | None, float]:
    """Načte předpočítané masky klipu z `masks.npz` (+ `outline.npz` s kontrolou pokrytí) pouze pro čtení."""
    if not video_stem or len(frames) == 0:
        return None, 1.0
    mp = find_mask_cache(video_stem, cache_dir=cache_dir)
    if mp is None or not mp.is_file():
        return None, 1.0
    try:
        with np.load(mp, allow_pickle=False) as mz:
            if "mask" not in mz.files:
                return None, 1.0
            want = [int(f) for f in frames]
            raw = _load_frame_masks_with_outline(mz, mp, want, prefer_outline=prefer_outline)
            if not raw:
                return None, 1.0
            sc = float(mz["scale"]) if "scale" in mz.files else 1.0
            kp_map = ({int(fi): (kp2d_det[ti], kp2d_score[ti] if (kp2d_score is not None and ti < len(kp2d_score)) else None) for ti, fi in enumerate(want) if ti < len(kp2d_det)} if kp2d_det is not None else None)
            eff_sc, _ = _reconcile_mask_scale(
                next(iter(raw.values())).shape[:2], sc, src_size=src_size,
                kp2d_arr=kp2d_det, kp2d_score=kp2d_score, sample_masks=raw, kp_by_fr=kp_map,
            )
            out: dict[int, np.ndarray] = {}
            for ti, fi_i in enumerate(want):
                mf = raw.get(fi_i)
                if mf is None:
                    continue
                if kp2d_det is not None and ti < len(kp2d_det):
                    sc_t = kp2d_score[ti] if (kp2d_score is not None and ti < len(kp2d_score)) else None
                    mf = filter_disconnected_by_pose(mf, kp2d_det[ti], scale=eff_sc, score=sc_t)
                out[fi_i] = mf
            return (out, eff_sc) if out else (None, 1.0)
    except Exception as exc:
        _LOG.warning("Selhalo načtení keše masek (%s): %s", mp, exc)
        return None, 1.0


def extract_foreground_masks(
    video_path: str | os.PathLike, frames: list[int] | np.ndarray, max_width: int = 640,
    prefer_outline: bool = True, cache_dir: str | os.PathLike | None = None,
    onnx_path: str | os.PathLike | None = None, hint_masks: dict[int, np.ndarray] | None = None,
    threads: int = 2, video_stem: str | None = None, kp2d_by_frame: dict[int, np.ndarray] | None = None,
    auto_rebuild: bool = True, src_size: tuple[float, float] | None = None,
) -> ForegroundMasks:
    """Extrahuje čisté masky popředí pro zadané snímky videa (`cache -> ONNX u2net_human_seg -> OpenCV`)."""
    vp, want = pathlib.Path(video_path), sorted({int(f) for f in frames})
    stem = video_stem or vp.stem
    if not want:
        return ForegroundMasks({}, 1.0, (0, 0), "cache")
    cached_masks: dict[int, np.ndarray] = {}
    cached_scale: float | None = None
    cached_src: tuple[int, int] | None = None
    cache_p = find_mask_cache(stem, cache_dir=cache_dir)
    if cache_p is not None and (mask_cache_is_fresh(cache_p) or not auto_rebuild or not vp.is_file()):
        try:
            with np.load(cache_p, allow_pickle=False) as mz:
                raw = _load_frame_masks_with_outline(mz, cache_p, want, prefer_outline=prefer_outline)
                sc = float(mz["scale"]) if "scale" in mz.files else 1.0
                if raw:
                    fm0 = next(iter(raw.values()))
                    kp_arr = np.stack([kp2d_by_frame[f] for f in want if kp2d_by_frame and f in kp2d_by_frame], axis=0) if (kp2d_by_frame and any(f in kp2d_by_frame for f in want)) else None
                    kp_map = {f: (kp2d_by_frame[f], None) for f in raw if kp2d_by_frame and f in kp2d_by_frame} if kp2d_by_frame else None
                    eff_sc, rec_src = _reconcile_mask_scale(fm0.shape[:2], sc, src_size=src_size, kp2d_arr=kp_arr, sample_masks=raw, kp_by_fr=kp_map)
                    cached_scale = eff_sc
                    W0 = rec_src[0] if abs(eff_sc - sc) > 1e-4 else (int(mz["W"]) if "W" in mz.files else fm0.shape[1])
                    H0 = rec_src[1] if abs(eff_sc - sc) > 1e-4 else (int(mz["H"]) if "H" in mz.files else fm0.shape[0])
                    cached_src = (W0, H0)
                    for f, mf in raw.items():
                        cached_masks[f] = filter_disconnected_by_pose(mf, kp2d_by_frame[f], scale=eff_sc) if (kp2d_by_frame is not None and f in kp2d_by_frame) else mf
                    if len(cached_masks) == len(want):
                        return ForegroundMasks(cached_masks, eff_sc, (W0, H0), "cache")
        except Exception as exc:
            _LOG.warning("Selhalo čtení keše masek (%s): %s", cache_p, exc)
            cached_masks = {}

    missing = [f for f in want if f not in cached_masks]
    if not vp.is_file():
        if cached_masks and cached_scale is not None and cached_src is not None:
            return ForegroundMasks(cached_masks, cached_scale, cached_src, "cache")
        raise FileNotFoundError(f"Video nebylo nalezeno: {vp}")

    session, onnx_p = None, find_u2net_onnx(onnx_path)
    if onnx_p is not None:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = max(1, min(int(threads), 4)), 1
            session = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception:
            session = None

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Nelze otevřít video: {vp}")
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = cached_scale if cached_scale is not None else min(1.0, float(max_width) / max(W0, H0, 1))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    masks, newly_computed, src_used = dict(cached_masks), {}, ("onnx" if session is not None else "grabcut")
    try:
        for f_idx in missing:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            im = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if (bgr.shape[1] != W or bgr.shape[0] != H) else bgr
            if session is not None:
                mf, src_used = segment_person_onnx(im, session, keep_all_components=(kp2d_by_frame is not None)), "onnx"
            else:
                hm = hint_masks.get(f_idx) if hint_masks else None
                if hm is not None and hm.shape[:2] != (H, W):
                    hm = cv2.resize((hm > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                mf, src_used = segment_person_opencv(im, hint_mask=hm)
            newly_computed[f_idx] = mf
            masks[f_idx] = filter_disconnected_by_pose(mf, kp2d_by_frame[f_idx], scale=scale) if (kp2d_by_frame is not None and f_idx in kp2d_by_frame) else mf
    finally:
        cap.release()

    if newly_computed and (session is not None or cache_dir is not None):
        try:
            from avatar_one.sdk.core.paths import data_dir
            cd_p = pathlib.Path(cache_dir) if cache_dir else None
            local_cache = ((cd_p / stem / "masks.npz") if (cd_p / stem / "masks.npz").is_file() else (cd_p / "masks.npz")) if cd_p is not None else (data_dir() / "masks" / stem / "masks.npz")
            local_cache.parent.mkdir(parents=True, exist_ok=True)
            merged: dict[int, np.ndarray] = {}
            if local_cache.is_file() and mask_cache_is_fresh(local_cache):
                try:
                    with np.load(local_cache, allow_pickle=False) as old:
                        old_fr, old_m = old["frame"].astype(int), old["mask"]
                        if len(old_m) > 0 and old_m.shape[1:] == (H, W):
                            for fi_o, mo in zip(old_fr, old_m):
                                merged[int(fi_o)] = np.asarray(mo) > 0
                except Exception as exc:
                    _LOG.warning("Selhalo sloučení předchozí keše masek (%s): %s", local_cache, exc)
                    merged = {}
            for fi_n, mn in newly_computed.items():
                if mn.shape == (H, W):
                    merged[int(fi_n)] = mn > 0
            if merged:
                s_fr = sorted(merged.keys())
                tmp_p = local_cache.with_name("masks.tmp.npz")
                np.savez_compressed(
                    tmp_p, frame=np.asarray(s_fr, dtype=np.int32), mask=np.stack([merged[k] for k in s_fr], axis=0).astype(bool),
                    scale=np.float32(scale), W=np.int32(W0), H=np.int32(H0), ver=np.int32(MASK_CACHE_VER),
                )
                tmp_p.replace(local_cache)
        except Exception as exc:
            _LOG.warning("Selhal zápis keše masek pro %s: %s", stem, exc)
    return ForegroundMasks(masks=masks, scale=scale, src_size=(W0, H0), source=src_used)


_LIMB_CHAINS: tuple[tuple[str, str, float], ...] = (
    ("shoulder_l", "elbow_l", 0.025), ("elbow_l", "wrist_l", 0.021),
    ("shoulder_r", "elbow_r", 0.025), ("elbow_r", "wrist_r", 0.021),
    ("hip_l", "knee_l", 0.038), ("knee_l", "ankle_l", 0.030),
    ("hip_r", "knee_r", 0.038), ("knee_r", "ankle_r", 0.030),
)


def complete_mask_missing_limbs(
    mask: np.ndarray, kp2d: np.ndarray, score: np.ndarray, ix: dict[str, int],
    *, scale: float = 1.0, conf_thr: float = 0.50,
) -> np.ndarray:
    """Doplní do binární masky končetinu vynechanou segmentací, pokud mají oba její 2D klouby
    vysokou jistotu (`>= conf_thr`), rodič navazuje na masku a dítě leží mimo masku.
    """
    mb = np.asarray(mask) > 0
    if not mb.any():
        return mb
    hm, wm = mb.shape[:2]
    ys, _ = np.nonzero(mb)
    if len(ys) < 10:
        return mb
    h_mask = max(float(ys.max() - ys.min() + 1), 24.0)
    out_u8: np.ndarray | None = None
    for parent_nm, child_nm, r_frac in _LIMB_CHAINS:
        ip, ic = ix.get(parent_nm), ix.get(child_nm)
        if ip is None or ic is None or float(score[ip]) < conf_thr or float(score[ic]) < conf_thr:
            continue
        p0 = np.asarray(kp2d[ip], dtype=np.float32) * float(scale)
        p1 = np.asarray(kp2d[ic], dtype=np.float32) * float(scale)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        if not (0.0 <= p0[0] < wm and 0.0 <= p0[1] < hm and 0.0 <= p1[0] < wm and 0.0 <= p1[1] < hm):
            continue
        seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if seg_len < 0.05 * h_mask or seg_len > 0.45 * h_mask:
            continue
        cur_mb = (out_u8 > 0) if out_u8 is not None else mb
        x0, y0, x1, y1 = int(round(p0[0])), int(round(p0[1])), int(round(p1[0])), int(round(p1[1]))
        p0_ok = bool(cur_mb[max(0, y0 - 4):min(hm, y0 + 5), max(0, x0 - 4):min(wm, x0 + 5)].any())
        p1_in = bool(mb[max(0, y1 - 1):min(hm, y1 + 2), max(0, x1 - 1):min(wm, x1 + 2)].any())
        if p0_ok and not p1_in:
            if out_u8 is None:
                out_u8 = (mb.astype(np.uint8) * 255).copy()
            cv2.line(out_u8, (x0, y0), (x1, y1), 255, max(3, int(round(2.0 * r_frac * h_mask))))
    return (out_u8 > 0) if out_u8 is not None else mb


__all__ = [
    "ForegroundMasks", "MASK_CACHE_VER", "complete_mask_missing_limbs", "compute_mask_iou",
    "extract_foreground_masks", "extract_mask_contours", "extract_mask_spline",
    "filter_disconnected_by_pose", "find_mask_cache", "find_u2net_onnx", "load_cached_clip_masks",
    "mask_cache_is_fresh", "mask_cache_version", "segment_person_onnx", "segment_person_opencv",
]
