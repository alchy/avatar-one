"""Čistá extrakce masek popředí pro libovolná (i ne-studiová) videa bez vazeb na starý kód.

3-vrstvý pipeline v `extract_foreground_masks(video_path, frames, ...)`:
  1. Okamžitá cache (`masks.npz` / `outline.npz` v `cache_dir`, `data/masks/<video>/` nebo `ithaca-avatar4/data/nn/real/<video>/`).
  2. Přímá ONNX inference `u2net_human_seg.onnx` přes `onnxruntime` (funguje na libovolném rušném pozadí bez balíčku `rembg`).
  3. OpenCV fallback: přesný ořez jednolitého pozadí (`bg_std < 20`) nebo GrabCut s volitelnou `hint_mask`.

Exportované pomocné funkce:
  - `extract_foreground_masks(...) -> ForegroundMasks`
  - `filter_disconnected_by_pose(mask, kp2d, scale=1.0, radius=6) -> np.ndarray`
  - `extract_mask_spline(mask) -> np.ndarray (K, 2)`
  - `compute_mask_iou(mask_a, mask_b) -> float`
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import cv2
import numpy as np

MASK_CACHE_VER = 2  # B6/4d3c999: verze keše masks.npz (starší soubory bez ver mají ver=0 a přepočítají se)


def mask_cache_version(cache_path: str | os.PathLike | None) -> int:
    """Vrátí uloženou verzi `ver` z `masks.npz` (0 = neexistuje nebo starý formát bez `ver`)."""
    if not cache_path:
        return 0
    p = pathlib.Path(cache_path)
    if p.is_dir():
        p = p / "masks.npz"
    if not p.is_file():
        return 0
    try:
        with np.load(p, allow_pickle=False) as z:
            return int(np.asarray(z["ver"]).reshape(-1)[0]) if "ver" in z.files else 0
    except Exception:
        return 0


def mask_cache_is_fresh(cache_path: str | os.PathLike | None) -> bool:
    """True pokud `masks.npz` existuje, obsahuje pole `mask` a má `ver >= MASK_CACHE_VER`."""
    if not cache_path:
        return False
    p = pathlib.Path(cache_path)
    if p.is_dir():
        p = p / "masks.npz"
    if not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            if "ver" not in z.files or "mask" not in z.files:
                return False
            return int(np.asarray(z["ver"]).reshape(-1)[0]) >= MASK_CACHE_VER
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
    video_stem: str,
    cache_dir: str | os.PathLike | None = None,
    require_fresh: bool = False,
) -> pathlib.Path | None:
    """Najde předpočítaný `masks.npz` pro `video_stem` (upřednostní aktuální `ver >= MASK_CACHE_VER`)."""
    repo = pathlib.Path(__file__).resolve().parents[5]
    cands: list[pathlib.Path] = []
    if cache_dir:
        cd = pathlib.Path(cache_dir)
        cands.extend([cd / "masks.npz", cd / video_stem / "masks.npz"])
    cands.extend([
        repo / "data" / "masks" / video_stem / "masks.npz",
        repo / "data" / "derived" / "masks" / video_stem / "masks.npz",
        repo.parent / "ithaca-avatar4" / "data" / "nn" / "real" / video_stem / "masks.npz",
        repo.parent.parent / "ithaca-avatar4" / "data" / "nn" / "real" / video_stem / "masks.npz",
        pathlib.Path.home() / "Projects" / "ithaca-avatar4" / "data" / "nn" / "real" / video_stem / "masks.npz",
    ])
    existing = [p for p in cands if p.is_file()]
    for p in existing:
        if mask_cache_is_fresh(p):
            return p
    if require_fresh:
        return None
    return existing[0] if existing else None


def find_u2net_onnx(onnx_path: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Najde ONNX model `u2net_human_seg.onnx`."""
    if onnx_path and pathlib.Path(onnx_path).is_file():
        return pathlib.Path(onnx_path)
    env_p = os.environ.get("AVATAR_ONE_U2NET_ONNX", "").strip()
    if env_p and pathlib.Path(env_p).is_file():
        return pathlib.Path(env_p)
    repo = pathlib.Path(__file__).resolve().parents[5]
    cands = [
        repo / "data" / "models" / "u2net_human_seg.onnx",
        repo.parent / "ithaca-avatar4" / "data" / "ext" / "rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx",
        repo.parent.parent / "ithaca-avatar4" / "data" / "ext" / "rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx",
        pathlib.Path.home() / "Projects" / "ithaca-avatar4" / "data" / "ext" / "rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx",
        pathlib.Path.home() / ".rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx",
        pathlib.Path.home() / ".u2net" / "u2net_human_seg.onnx",
    ]
    for p in cands:
        if p.is_file():
            return p
    return None


def _clean_largest_component(mask_u8: np.ndarray, close_ksize: int = 3) -> np.ndarray:
    """Morfologické vyčištění + ponechání největší souvislé oblasti (zachovává vnitřní díry / mezeru pod paží)."""
    m = mask_u8
    if close_ksize >= 3:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_lbl <= 1:
        return m > 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def segment_person_onnx(bgr: np.ndarray, session, keep_all_components: bool = False) -> np.ndarray:
    """Segmentace osoby z BGR snímku pomocí `u2net_human_seg.onnx` (`onnxruntime.InferenceSession`)."""
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    mx = float(inp.max())
    if mx > 1e-6:
        inp /= mx
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]

    in_name = session.get_inputs()[0].name
    out = session.run(None, {in_name: inp})[0]
    pred = np.asarray(out[0, 0], dtype=np.float32)
    pmin, pmax = float(pred.min()), float(pred.max())
    if pmax - pmin > 1e-6:
        pred = (pred - pmin) / (pmax - pmin)
    prob = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
    mask_u8 = (prob > 0.5).astype(np.uint8) * 255
    if keep_all_components:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kc) > 0
    return _clean_largest_component(mask_u8)


def segment_person_opencv(
    bgr: np.ndarray,
    hint_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Fallback bez ONNX: přesný ořez na studiovém pozadí (`bg_std < 20`), jinak GrabCut."""
    H, W = bgr.shape[:2]
    corners = np.concatenate([
        bgr[:12, :12].reshape(-1, 3),
        bgr[:12, -12:].reshape(-1, 3),
        bgr[-12:, :12].reshape(-1, 3),
        bgr[-12:, -12:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_med = np.median(corners, axis=0)
    bg_std = float(np.std(corners))

    if bg_std < 20.0:
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=-1)
        m = (diff > 20.0).astype(np.uint8) * 255
        if hint_mask is not None and hint_mask.shape[:2] == (H, W) and (hint_mask > 0).any():
            dil = cv2.dilate((hint_mask > 0).astype(np.uint8) * 255,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
            m = cv2.bitwise_and(m, dil)
        return _clean_largest_component(m), "studio"

    bgd_m, fgd_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    gc = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
    if hint_mask is not None and hint_mask.shape[:2] == (H, W) and (hint_mask > 0).any():
        hm = (hint_mask > 0).astype(np.uint8)
        er = cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        di = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
        gc[di == 0] = cv2.GC_BGD
        gc[hm > 0] = cv2.GC_PR_FGD
        gc[er > 0] = cv2.GC_FGD
        mode = cv2.GC_INIT_WITH_MASK
        rect = None
    else:
        mx, my = max(2, int(W * 0.12)), max(2, int(H * 0.05))
        rect = (mx, my, max(4, W - 2 * mx), max(4, H - 2 * my))
        mode = cv2.GC_INIT_WITH_RECT

    try:
        cv2.grabCut(bgr, gc, rect, bgd_m, fgd_m, 2, mode)
        m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return _clean_largest_component(m), "grabcut"
    except Exception:
        if hint_mask is not None and hint_mask.shape[:2] == (H, W):
            return (hint_mask > 0), "grabcut"
        return np.zeros((H, W), dtype=bool), "grabcut"


def extract_mask_contours(
    mask: np.ndarray,
    min_hole_area: float = 24.0,
    smooth_win: int = 3,
) -> list[np.ndarray]:
    """Extrahuje vnější obrys i vnitřní díry (např. mezeru mezi rukou a pasem) přes `cv2.RETR_CCOMP`."""
    m_u8 = (np.asarray(mask) > 0).astype(np.uint8) * 255
    contours, hier = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hier is None:
        return []
    h0 = hier[0]
    outer_ids = [i for i in range(len(contours)) if int(h0[i][3]) == -1]
    if not outer_ids:
        return []
    best_outer = max(outer_ids, key=lambda i: cv2.contourArea(contours[i]))
    keep_ids = [best_outer]
    for i in range(len(contours)):
        if int(h0[i][3]) == best_outer and cv2.contourArea(contours[i]) >= float(min_hole_area):
            keep_ids.append(i)

    out: list[np.ndarray] = []
    w = int(smooth_win)
    for cid in keep_ids:
        pts = contours[cid].reshape(-1, 2).astype(np.float32)
        if w > 0 and len(pts) >= 2 * w + 3:
            pad = np.vstack([pts[-w:], pts, pts[:w]])
            ker = np.ones(2 * w + 1, dtype=np.float32) / float(2 * w + 1)
            sx = np.convolve(pad[:, 0], ker, mode="valid")
            sy = np.convolve(pad[:, 1], ker, mode="valid")
            pts = np.stack([sx, sy], axis=-1).astype(np.float32)
        if len(pts) >= 3:
            out.append(pts)
    return out


def extract_mask_spline(mask: np.ndarray, smooth_win: int = 7) -> np.ndarray:
    """Extrahuje vyhlazený vnější obrys `(K, 2)` float32 v pixelech masky."""
    m_u8 = (np.asarray(mask) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    big = max(contours, key=cv2.contourArea)
    pts = big.reshape(-1, 2).astype(np.float32)
    w = int(smooth_win)
    if w > 0 and len(pts) >= 2 * w + 3:
        pad = np.vstack([pts[-w:], pts, pts[:w]])
        ker = np.ones(2 * w + 1, dtype=np.float32) / float(2 * w + 1)
        sx = np.convolve(pad[:, 0], ker, mode="valid")
        sy = np.convolve(pad[:, 1], ker, mode="valid")
        pts = np.stack([sx, sy], axis=-1).astype(np.float32)
    return pts


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """2D IoU dvou binárních masek stejného tvaru."""
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float((a & b).sum()) / float(union)


def filter_disconnected_by_pose(
    mask: np.ndarray,
    kp2d: np.ndarray | None,
    scale: float = 1.0,
    radius: int = 6,
    score: np.ndarray | None = None,
    min_score: float = 0.30,
) -> np.ndarray:
    """Odstraní nespojité komponenty masky mimo ragdoll kostru (svítidla, stativy, vodoznaky, 2. osoba).

    Ponechá pouze souvislé 8-komponenty obsahující alespoň 1 validní 2D kloub (`score >= min_score`)
    v toleranci `radius` px. Portováno z `ithaca-avatar4` (07901e9 + 1fbafdf + 4366f7e).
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
    finite = (
        np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
        & (kp[:, 0] > 0) & (kp[:, 0] < w)
        & (kp[:, 1] > 0) & (kp[:, 1] < h)
    )
    pts = kp[finite]
    if len(pts) < 4:
        return m
    hits = np.zeros(n_cc, dtype=int)
    rad = max(1, int(radius))
    for x, y in pts:
        ix, iy = int(round(float(x))), int(round(float(y)))
        patch = labels[max(0, iy - rad):min(h, iy + rad + 1), max(0, ix - rad):min(w, ix + rad + 1)]
        for lb in np.unique(patch):
            if lb > 0:
                hits[int(lb)] += 1
    if hits[1:].max() == 0:
        return m
    keep_ids = np.nonzero(hits >= 1)[0]
    keep_ids = keep_ids[keep_ids > 0]
    if len(keep_ids) == 0:
        return m
    return np.isin(labels, keep_ids)


def extract_foreground_masks(
    video_path: str | os.PathLike,
    frames: list[int] | np.ndarray,
    max_width: int = 640,
    prefer_outline: bool = True,
    cache_dir: str | os.PathLike | None = None,
    onnx_path: str | os.PathLike | None = None,
    hint_masks: dict[int, np.ndarray] | None = None,
    threads: int = 2,
    video_stem: str | None = None,
    kp2d_by_frame: dict[int, np.ndarray] | None = None,
    auto_rebuild: bool = True,
) -> ForegroundMasks:
    """Extrahuje čisté masky popředí pro zadané snímky videa (`cache -> ONNX u2net_human_seg -> OpenCV`).

    Parametry:
      - `video_path`: cesta k videu (.mp4/.mov).
      - `frames`: seznam nebo pole indexů snímků videa.
      - `max_width`: maximální rozměr masky (delší strana) při výpočtu z videa.
      - `prefer_outline`: pokud v cache existuje `outline.npz` (studiové otočky), použije ho místo `rembg`.
      - `cache_dir`: volitelný adresář pro načtení předpočítané cache `masks.npz`.
      - `onnx_path`: volitelná cesta k `u2net_human_seg.onnx`.
      - `hint_masks`: volitelný `dict[frame_idx, mask]` pro OpenCV fallback.
      - `threads`: strop vláken pro `onnxruntime` (1–4).
    """
    vp = pathlib.Path(video_path)
    stem = video_stem or vp.stem
    want = sorted({int(f) for f in frames})
    if not want:
        return ForegroundMasks({}, 1.0, (0, 0), "cache")

    # 1) Rychlá cache z předpočítaných masek; pokud je masks.npz zastaralé (ver < MASK_CACHE_VER)
    #    a zdrojové video existuje na disku, přepočítá se automaticky (4d3c999).
    cached_masks: dict[int, np.ndarray] = {}
    cached_scale: float | None = None
    cached_src: tuple[int, int] | None = None
    cache_p = find_mask_cache(stem, cache_dir=cache_dir)
    cache_usable = cache_p is not None and (
        mask_cache_is_fresh(cache_p) or not auto_rebuild or not vp.is_file()
    )
    if cache_usable and cache_p is not None:
        try:
            with np.load(cache_p, allow_pickle=False) as mz:
                fr_arr = mz["frame"].astype(int) if "frame" in mz.files else np.arange(len(mz["mask"]), dtype=int)
                m_arr = mz["mask"]
                op = cache_p.with_name("outline.npz")
                if prefer_outline and op.is_file():
                    oz = np.load(op, allow_pickle=True)
                    om = oz["mask"]
                    if len(om) >= len(m_arr):
                        om_sub = om[:len(m_arr)]
                        rm_cov = float(m_arr.mean())
                        om_cov = float(om_sub.mean())
                        mode = str(oz["mode"].item()) if "mode" in oz.files else ""
                        lo_ratio = 0.20 if mode in ("temporal", "stabilized", "repair") else 0.50
                        hi_ratio = 1.65 if mode == "repair" else 1.50
                        # Ochrana proti rozbitému outline.npz na nestudiových videích (ac8b82b + 07901e9)
                        if 0.008 <= om_cov < 0.45 and (rm_cov <= 1e-6 or lo_ratio * rm_cov <= om_cov <= hi_ratio * rm_cov):
                            m_arr = om_sub
                ix = {int(f): i for i, f in enumerate(fr_arr)}
                sc = float(mz["scale"]) if "scale" in mz.files else 1.0
                hit_frames = [f for f in want if f in ix]
                if hit_frames:
                    cached_scale = sc
                    W0 = int(mz["W"]) if "W" in mz.files else m_arr[ix[hit_frames[0]]].shape[1]
                    H0 = int(mz["H"]) if "H" in mz.files else m_arr[ix[hit_frames[0]]].shape[0]
                    cached_src = (W0, H0)
                    for f in hit_frames:
                        mf = np.asarray(m_arr[ix[f]]) > 0
                        if kp2d_by_frame is not None and f in kp2d_by_frame:
                            mf = filter_disconnected_by_pose(mf, kp2d_by_frame[f], scale=sc)
                        cached_masks[f] = mf
                    if len(cached_masks) == len(want):
                        return ForegroundMasks(cached_masks, sc, (W0, H0), "cache")
        except Exception:
            cached_masks = {}

    missing = [f for f in want if f not in cached_masks]
    if not vp.is_file():
        if cached_masks and cached_scale is not None and cached_src is not None:
            return ForegroundMasks(cached_masks, cached_scale, cached_src, "cache")
        raise FileNotFoundError(f"Video nebylo nalezeno: {vp}")

    # 2) Přímý ONNX `u2net_human_seg.onnx` přes onnxruntime (pokud je k dispozici)
    session = None
    onnx_p = find_u2net_onnx(onnx_path)
    if onnx_p is not None:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            n_th = max(1, min(int(threads), 4))
            so.intra_op_num_threads = n_th
            so.inter_op_num_threads = 1
            session = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception:
            session = None

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Nelze otevřít video: {vp}")

    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = cached_scale if cached_scale is not None else min(1.0, float(max_width) / max(W0, H0, 1))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))

    masks: dict[int, np.ndarray] = dict(cached_masks)
    newly_computed: dict[int, np.ndarray] = {}
    src_used = "onnx" if session is not None else "grabcut"
    try:
        for f_idx in missing:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            im = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if (bgr.shape[1] != W or bgr.shape[0] != H) else bgr
            if session is not None:
                mf = segment_person_onnx(im, session, keep_all_components=(kp2d_by_frame is not None))
                src_used = "onnx"
            else:
                hm = hint_masks.get(f_idx) if hint_masks else None
                if hm is not None and hm.shape[:2] != (H, W):
                    hm = cv2.resize((hm > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                mf, src_used = segment_person_opencv(im, hint_mask=hm)
            newly_computed[f_idx] = mf
            if kp2d_by_frame is not None and f_idx in kp2d_by_frame:
                mf = filter_disconnected_by_pose(mf, kp2d_by_frame[f_idx], scale=scale)
            masks[f_idx] = mf
    finally:
        cap.release()

    # Uložíme/sloučíme nově spočítané masky s aktuální MASK_CACHE_VER (zastaralé ver < MASK_CACHE_VER se neslučují)
    if newly_computed and (session is not None or cache_dir is not None):
        try:
            repo = pathlib.Path(__file__).resolve().parents[5]
            cd_p = pathlib.Path(cache_dir) if cache_dir else None
            if cd_p is not None:
                local_cache = (cd_p / stem / "masks.npz") if (cd_p / stem / "masks.npz").is_file() else (cd_p / "masks.npz")
            else:
                local_cache = repo / "data" / "masks" / stem / "masks.npz"
            local_cache.parent.mkdir(parents=True, exist_ok=True)
            merged: dict[int, np.ndarray] = {}
            if local_cache.is_file() and mask_cache_is_fresh(local_cache):
                try:
                    with np.load(local_cache, allow_pickle=False) as old:
                        old_fr = old["frame"].astype(int)
                        old_m = old["mask"]
                        if len(old_m) > 0 and old_m.shape[1:] == (H, W):
                            for fi_o, mo in zip(old_fr, old_m):
                                merged[int(fi_o)] = (np.asarray(mo) > 0)
                except Exception:
                    merged = {}
            for fi_n, mn in newly_computed.items():
                if mn.shape == (H, W):
                    merged[int(fi_n)] = (mn > 0)
            if merged:
                s_fr = sorted(merged.keys())
                m_stack = np.stack([merged[k] for k in s_fr], axis=0).astype(bool)
                tmp_p = local_cache.with_name("masks.tmp.npz")
                np.savez_compressed(
                    tmp_p,
                    frame=np.asarray(s_fr, dtype=np.int32),
                    mask=m_stack,
                    scale=np.float32(scale),
                    W=np.int32(W0),
                    H=np.int32(H0),
                    ver=np.int32(MASK_CACHE_VER),
                )
                tmp_p.replace(local_cache)
        except Exception:
            pass

    return ForegroundMasks(masks=masks, scale=scale, src_size=(W0, H0), source=src_used)


_LIMB_CHAINS: tuple[tuple[str, str, float], ...] = (
    ("shoulder_l", "elbow_l", 0.025),
    ("elbow_l", "wrist_l", 0.021),
    ("shoulder_r", "elbow_r", 0.025),
    ("elbow_r", "wrist_r", 0.021),
    ("hip_l", "knee_l", 0.038),
    ("knee_l", "ankle_l", 0.030),
    ("hip_r", "knee_r", 0.038),
    ("knee_r", "ankle_r", 0.030),
)


def complete_mask_missing_limbs(
    mask: np.ndarray,
    kp2d: np.ndarray,
    score: np.ndarray,
    ix: dict[str, int],
    *,
    scale: float = 1.0,
    conf_thr: float = 0.50,
) -> np.ndarray:
    """Doplní do binární masky končetinu vynechanou segmentací (např. holá paže proti béžové stěně),
    pokud mají oba její 2D klouby vysokou jistotu (`>= conf_thr`), rodič navazuje na masku a dítě leží mimo masku.

    Zero-regression: pokud jsou všechny spolehlivé klouby už uvnitř masky, vrací původní masku beze změny.
    """
    mb = np.asarray(mask) > 0
    if not mb.any():
        return mb
    hm, wm = mb.shape[:2]
    ys, xs = np.nonzero(mb)
    if len(ys) < 10:
        return mb
    h_mask = max(float(ys.max() - ys.min() + 1), 24.0)

    def _in_mask_near(x: float, y: float, pad: int = 4) -> bool:
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or xi >= wm or yi < 0 or yi >= hm:
            return False
        x0, x1 = max(0, xi - pad), min(wm, xi + pad + 1)
        y0, y1 = max(0, yi - pad), min(hm, yi + pad + 1)
        return bool(mb[y0:y1, x0:x1].any())

    out_u8: np.ndarray | None = None
    for parent_nm, child_nm, r_frac in _LIMB_CHAINS:
        ip = ix.get(parent_nm)
        ic = ix.get(child_nm)
        if ip is None or ic is None:
            continue
        if float(score[ip]) < conf_thr or float(score[ic]) < conf_thr:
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
        # Rodič musí navazovat na masku (nebo už opravenou masku), dítě leží vně masky
        cur_mb = (out_u8 > 0) if out_u8 is not None else mb
        p0_ok = bool(cur_mb[max(0, int(round(p0[1])) - 4):min(hm, int(round(p0[1])) + 5),
                            max(0, int(round(p0[0])) - 4):min(wm, int(round(p0[0])) + 5)].any())
        p1_in = _in_mask_near(float(p1[0]), float(p1[1]), pad=1)
        if p0_ok and not p1_in:
            if out_u8 is None:
                out_u8 = (mb.astype(np.uint8) * 255).copy()
            thick = max(3, int(round(2.0 * r_frac * h_mask)))
            cv2.line(out_u8, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), 255, thick)

    return (out_u8 > 0) if out_u8 is not None else mb
