"""Intrinsic UV albedo delighting (L1 SH + specular despike) and multi-scale anatomical detail synthesis."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def _as_bgr_u8(texture_bgr: np.ndarray) -> np.ndarray:
    arr = np.asarray(texture_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected BGR texture with shape (H, W, 3), got {arr.shape}")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8))


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(xc <= 0.04045, xc / 12.92, ((np.maximum(xc, 0.04045) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(xc <= 0.0031308, xc * 12.92, 1.055 * (np.maximum(xc, 0.0031308) ** (1.0 / 2.4)) - 0.055).astype(
        np.float32
    )


def _bgr_to_lab_f32(bgr_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _lab_f32_to_bgr_u8(lab_f32: np.ndarray) -> np.ndarray:
    lab_c = np.ascontiguousarray(lab_f32, dtype=np.float32)
    lab_c[..., 0] = np.clip(lab_c[..., 0], 0.0, 100.0)
    bgr_f = np.clip(cv2.cvtColor(lab_c, cv2.COLOR_Lab2BGR), 0.0, 1.0)
    return np.clip(np.round(bgr_f * 255.0), 0.0, 255.0).astype(np.uint8)


def _voronoi_pad(img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    if valid_mask.all() or not valid_mask.any():
        return img
    iy, ix = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    return img[iy, ix]


def _local_lab_median(lab_padded: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast edge-preserving local median reference in CIE Lab via working-resolution median filter."""
    h, w = lab_padded.shape[:2]
    max_dim = max(h, w)
    if max_dim > 160:
        scale = 128.0 / float(max_dim)
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        lab_s = cv2.resize(lab_padded, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        lab_s, sh, sw = lab_padded, h, w

    k = max(5, min(25, int(round(min(sh, sw) * 0.22)) | 1))
    ch_u8 = (
        np.clip(np.round(lab_s[..., 0] * 2.55), 0.0, 255.0).astype(np.uint8),
        np.clip(np.round(lab_s[..., 1] + 128.0), 0.0, 255.0).astype(np.uint8),
        np.clip(np.round(lab_s[..., 2] + 128.0), 0.0, 255.0).astype(np.uint8),
    )
    meds = []
    for idx, u8 in enumerate(ch_u8):
        m = cv2.medianBlur(u8, k).astype(np.float32)
        m = (m / 2.55) if idx == 0 else (m - 128.0)
        m = cv2.GaussianBlur(m, (0, 0), 1.2, borderType=cv2.BORDER_REFLECT_101)
        if (sh, sw) != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        meds.append(m)
    return meds[0], meds[1], meds[2]


def specular_despike(
    texture_bgr: np.ndarray,
    coverage_mask: np.ndarray | None = None,
    strength: float = 0.70,
    thresh_l: float = 5.5,
) -> np.ndarray:
    """Suppress isolated specular hotspots in CIE Lab while preserving underlying chroma and white fabric."""
    img = _as_bgr_u8(texture_bgr)
    h, w = img.shape[:2]
    cov = np.ones((h, w), dtype=bool) if coverage_mask is None else np.asarray(coverage_mask, dtype=bool)
    if cov.shape != (h, w):
        raise ValueError(f"coverage_mask shape {cov.shape} != expected {(h, w)}")
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-6 or int(cov.sum()) < 16:
        return img.copy()

    lab = _bgr_to_lab_f32(img)
    l_med, a_med, b_med = _local_lab_median(_voronoi_pad(lab, cov))
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    over = np.maximum((l_ch - l_med) - float(thresh_l), 0.0)
    if float(over[cov].max()) <= 1e-4:
        return img.copy()

    knee = 4.5
    l_clamped = l_med + float(thresh_l) + knee * np.tanh(over / knee)
    bright_gate = np.clip((l_ch - 50.0) / 16.0, 0.0, 1.0)
    w_spike = (s * bright_gate * (over > 0.0).astype(np.float32) * cov.astype(np.float32)).astype(np.float32)

    lab_out = lab.copy()
    lab_out[..., 0] = l_ch * (1.0 - w_spike) + l_clamped * w_spike
    c_cur, c_ref = np.hypot(a_ch, b_ch), np.hypot(a_med, b_med)
    desat = np.clip((c_ref - c_cur) / np.maximum(c_ref, 1.0), 0.0, 1.0) * (c_ref > 4.0)
    w_ch = w_spike * np.clip(over / 10.0, 0.0, 1.0) * desat
    lab_out[..., 1] = a_ch * (1.0 - w_ch) + a_med * w_ch
    lab_out[..., 2] = b_ch * (1.0 - w_ch) + b_med * w_ch

    res = _lab_f32_to_bgr_u8(lab_out)
    if not cov.all():
        res[~cov] = img[~cov]
    return res


def _fit_sh1_log_shading(
    log_y: np.ndarray, lum_u8: np.ndarray, cov: np.ndarray, uv_normals: np.ndarray
) -> np.ndarray | None:
    """Fit L1 Spherical Harmonics `[1, nx, ny, nz]` shading field to log-luminance via Huber IRLS."""
    h, w = log_y.shape
    nrm = np.asarray(uv_normals, dtype=np.float32)
    if nrm.shape != (h, w, 3):
        raise ValueError(f"uv_normals shape {nrm.shape} != expected {(h, w, 3)}")
    finite = np.isfinite(nrm).all(axis=-1)
    n_len = np.linalg.norm(np.where(finite[..., None], nrm, 0.0), axis=-1)
    valid = cov & finite & (n_len > 1e-3)
    if int(valid.sum()) < 64:
        return None
    nv_all = (nrm[valid] / n_len[valid, None]).astype(np.float64)
    yv_all, lv_all = log_y[valid].astype(np.float64), lum_u8[valid].astype(np.float64)
    step = max(1, len(yv_all) // 65536)
    nv, yv, lv = nv_all[::step], yv_all[::step], lv_all[::step]

    w0 = np.clip((lv - 8.0) / 14.0, 0.0, 1.0) * np.clip((248.0 - lv) / 14.0, 0.0, 1.0)
    inlier_init = w0 > 0.2
    if int(inlier_init.sum()) < 64:
        return None
    n_mean = (w0[:, None] * nv).sum(axis=0) / max(float(w0.sum()), 1e-8)
    A = np.column_stack([np.ones(len(nv), dtype=np.float64), nv - n_mean[None, :]])
    c = np.array([float(np.median(yv[inlier_init])), 0.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(6):
        r = yv - A @ c
        r_in = r[inlier_init]
        delta = max(0.15, 1.345 * 1.4826 * float(np.median(np.abs(r_in - np.median(r_in)))))
        wt = w0 * np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-8))
        wt_tot = max(float(wt.sum()), 1e-6)
        Aw, lam = A * wt[:, None], 0.015 * wt_tot
        try:
            c_new = np.linalg.solve(Aw.T @ A + np.diag([1e-6 * wt_tot, lam, lam, lam]), Aw.T @ yv)
        except np.linalg.LinAlgError:
            return None
        if float(np.linalg.norm(c_new - c)) < 1e-5:
            c = c_new
            break
        c = c_new

    shade_v = ((nv_all - n_mean[None, :]) @ c[1:]).astype(np.float32)
    shade_v -= float(np.median(shade_v))
    log_shade = np.zeros((h, w), dtype=np.float32)
    log_shade[valid] = np.clip(shade_v, -0.75, 0.75)
    return log_shade


def delight_baked_albedo(
    texture_bgr: np.ndarray,
    coverage_mask: np.ndarray,
    uv_normals: np.ndarray | None = None,
    strength: float = 0.55,
) -> np.ndarray:
    """Delight a baked UV BGR texture in CIE Lab + linear luminance space while preserving mean chroma & brightness."""
    img = _as_bgr_u8(texture_bgr)
    h, w = img.shape[:2]
    cov = np.asarray(coverage_mask, dtype=bool)
    if cov.shape != (h, w):
        raise ValueError(f"coverage_mask shape {cov.shape} != expected {(h, w)}")
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-6 or int(cov.sum()) < 16:
        return img.copy()

    despiked = specular_despike(img, coverage_mask=cov, strength=min(1.0, s * 1.15))
    lab_pre = _bgr_to_lab_f32(despiked)
    bgr_lin = _srgb_to_linear(despiked.astype(np.float32) / 255.0)
    y_lin = 0.0722 * bgr_lin[..., 0] + 0.7152 * bgr_lin[..., 1] + 0.2126 * bgr_lin[..., 2]
    log_y = np.log(np.maximum(y_lin, 1e-4)).astype(np.float32)
    lum_u8 = (0.114 * despiked[..., 0] + 0.587 * despiked[..., 1] + 0.299 * despiked[..., 2]).astype(np.float32)

    if uv_normals is not None:
        log_shade = _fit_sh1_log_shading(log_y, lum_u8, cov, uv_normals)
    else:
        sig = max(10.0, 0.16 * float(min(h, w)))
        low = cv2.GaussianBlur(_voronoi_pad(log_y, cov), (0, 0), sig, borderType=cv2.BORDER_REFLECT_101)
        log_shade = np.zeros((h, w), dtype=np.float32)
        log_shade[cov] = np.clip((low[cov] - float(np.median(low[cov]))) * 0.85, -0.40, 0.40)

    if log_shade is None or float(np.abs(log_shade[cov]).max()) <= 1e-5:
        return despiked

    gain = np.ones((h, w), dtype=np.float32)
    gain[cov] = np.exp(-s * np.clip(log_shade[cov], -0.65, 0.65))
    delit_u8 = np.clip(np.round(_linear_to_srgb(bgr_lin * gain[..., None]) * 255.0), 0.0, 255.0).astype(np.uint8)

    # Strictly preserve mean lightness and mean chromaticity (a*, b*) over covered texels
    lab_cur = _bgr_to_lab_f32(delit_u8)
    for ch_i, lim, lo, hi in ((0, 10.0, 0.0, 100.0), (1, 6.0, -127.0, 127.0), (2, 6.0, -127.0, 127.0)):
        delta_c = float(np.clip(np.mean(lab_pre[cov, ch_i]) - np.mean(lab_cur[cov, ch_i]), -lim, lim))
        lab_cur[cov, ch_i] = np.clip(lab_cur[cov, ch_i] + delta_c, lo, hi)

    out = _lab_f32_to_bgr_u8(lab_cur)
    if not cov.all():
        out[~cov] = img[~cov]
    return out


def _tileable_isotropic_grain(h: int, w: int, sigma: float = 0.8, tile_size: int = 64, seed: int = 42) -> np.ndarray:
    """Deterministic zero-mean, unit-std, seamlessly tileable isotropic grain centered at `sigma` px."""
    white = np.random.default_rng(seed).standard_normal((tile_size, tile_size)).astype(np.float32)
    r2 = (np.fft.rfftfreq(tile_size)[None, :] ** 2 + np.fft.fftfreq(tile_size)[:, None] ** 2).astype(np.float32)
    s_lo = max(float(sigma), 0.35)
    bp = np.exp(-2.0 * (np.pi * s_lo) ** 2 * r2) - np.exp(-2.0 * (np.pi * s_lo * 2.6) ** 2 * r2)
    bp[0, 0] = 0.0
    tile = np.fft.irfft2(np.fft.rfft2(white) * bp, s=(tile_size, tile_size)).astype(np.float32)
    tile = (tile - float(tile.mean())) / max(float(tile.std()), 1e-6)
    return np.tile(tile, ((h + tile_size - 1) // tile_size, (w + tile_size - 1) // tile_size))[:h, :w]


def _detect_skin_mask_ycrcb(tex_u8: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(tex_u8, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    skin = ((y > 55) & (y < 242) & (cr > 130) & (cr < 180) & (cb > 75) & (cb < 130)).astype(np.float32)
    return cv2.GaussianBlur(skin, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)


def synthesize_multiscale_detail_maps(
    texture_bgr: np.ndarray,
    coverage_mask: np.ndarray | None = None,
    micro_skin_strength: float = 0.25,
) -> dict[str, np.ndarray]:
    """Synthesize multi-scale bump (`bump_u8`) and OpenGL tangent-space normal (`normal_bgr`) detail maps."""
    tex_u8 = _as_bgr_u8(texture_bgr)
    h, w = tex_u8.shape[:2]
    cov = None if coverage_mask is None else np.asarray(coverage_mask, dtype=bool)
    if cov is not None and cov.shape != (h, w):
        raise ValueError(f"coverage_mask shape {cov.shape} != expected {(h, w)}")

    gray = cv2.cvtColor(tex_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gp = _voronoi_pad(gray, cov) if cov is not None else gray

    # Multi-scale decomposition: macro folds (sigma=6), meso anatomical contour (sigma=2), fine detail (sigma=0.8)
    b18 = cv2.GaussianBlur(gp, (0, 0), 18.0, borderType=cv2.BORDER_REFLECT_101)
    b6 = cv2.GaussianBlur(gp, (0, 0), 6.0, borderType=cv2.BORDER_REFLECT_101)
    b2 = cv2.GaussianBlur(gp, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
    b08 = cv2.GaussianBlur(gp, (0, 0), 0.8, borderType=cv2.BORDER_REFLECT_101)

    ms = max(float(micro_skin_strength), 0.0)
    if ms > 1e-6:
        skin_w = _detect_skin_mask_ycrcb(_voronoi_pad(tex_u8, cov) if cov is not None else tex_u8)
        grain = _tileable_isotropic_grain(h, w, sigma=0.8, tile_size=64, seed=42)
        micro = grain * (ms * (0.075 * skin_w + 0.018 * (1.0 - skin_w)))
    else:
        micro = np.zeros((h, w), dtype=np.float32)

    height = np.clip(1.15 * (b6 - b18) + 1.45 * (b2 - b6) + 0.85 * (b08 - b2) + micro, -0.48, 0.48).astype(np.float32)
    bump_u8 = np.clip(np.round((0.5 + height) * 255.0), 0.0, 255.0).astype(np.uint8)

    # Tangent-space OpenGL normal map (+X right, +Y up, +Z out) stored in OpenCV BGR order: flat=(255, 128, 128)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25
    nx, ny, nz = -gx * 2.6, gy * 2.6, np.ones_like(gx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    r_x = np.clip(np.round((nx * inv_len * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    g_y = np.clip(np.round((ny * inv_len * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    b_z = np.clip(np.round((nz * inv_len * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    normal_bgr = np.stack([b_z, g_y, r_x], axis=-1)

    if cov is not None and not cov.all():
        bump_u8[~cov] = 128
        normal_bgr[~cov] = (255, 128, 128)

    return {"bump_u8": bump_u8, "normal_bgr": normal_bgr}


__all__ = ["delight_baked_albedo", "specular_despike", "synthesize_multiscale_detail_maps"]
