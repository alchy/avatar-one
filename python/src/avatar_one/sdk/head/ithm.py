"""Binární I/O formátu `ithaca-mesh/1` (`ITHM` v1) a Lab harmonizace tónu pleti hlavy vůči tělu."""

from __future__ import annotations

import json
import pathlib
import struct

import cv2
import numpy as np


def write_ithm_v1(
    V_seq: np.ndarray,
    T_v: np.ndarray,
    T_uv: np.ndarray,
    out_bin: pathlib.Path,
    fps: float = 30.0,
    texture_path: pathlib.Path | str | None = None,
    bump_path: pathlib.Path | str | None = None,
    extra_meta: dict | None = None,
    N_override: np.ndarray | None = None,
) -> dict:
    """Write `(T, N_orig, 3)` + `(Nt, 3)` + `(Nt, 3, 2)` into binary `ITHM` v1 + `.json` metadata."""
    T = int(V_seq.shape[0])
    V_seq = np.asarray(V_seq, dtype=np.float32)
    T_v = np.asarray(T_v, dtype=np.int32)
    T_uv = np.asarray(T_uv, dtype=np.float32)
    if T_uv.ndim == 2:
        T_uv = T_uv[T_v]  # (Nt, 3, 2)

    # Smooth vertex normals across original topology (seamless across UV cuts and stitched seams)
    if N_override is not None:
        N_orig = np.asarray(N_override, dtype=np.float32)
    else:
        N_orig = np.zeros_like(V_seq, dtype=np.float32)
        i0, i1, i2 = T_v[:, 0], T_v[:, 1], T_v[:, 2]
        for t in range(T):
            Vt = V_seq[t]
            fn = np.cross(Vt[i1] - Vt[i0], Vt[i2] - Vt[i0])
            fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
            nt = np.zeros_like(Vt, dtype=np.float32)
            np.add.at(nt, i0, fn)
            np.add.at(nt, i1, fn)
            np.add.at(nt, i2, fn)
            nt /= np.maximum(np.linalg.norm(nt, axis=-1, keepdims=True), 1e-8)
            N_orig[t] = nt

    flat_v = T_v.reshape(-1).astype(np.int64)
    flat_uv = np.clip(T_uv.reshape(-1, 2), 0.0, 1.0).astype(np.float32)
    u_q = np.round(flat_uv[:, 0] * 10000.0).astype(np.int64)
    v_q = np.round(flat_uv[:, 1] * 10000.0).astype(np.int64)
    keys = (flat_v << 32) | ((u_q & 0xFFFF) << 16) | (v_q & 0xFFFF)
    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)

    orig_v_map = flat_v[first_idx]
    UV_gl = np.ascontiguousarray(flat_uv[first_idx], dtype=np.float32)
    F_gl = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
    V_gl = np.ascontiguousarray(V_seq[:, orig_v_map, :], dtype=np.float32)
    N_gl = np.ascontiguousarray(N_orig[:, orig_v_map, :], dtype=np.float32)

    Nv = int(UV_gl.shape[0])
    Nt = int(F_gl.shape[0])

    bin_p = pathlib.Path(out_bin)
    bin_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_p.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as f:
        f.write(struct.pack("<4sIIII", b"ITHM", 1, T, Nv, Nt))
        F_gl.tofile(f)
        UV_gl.tofile(f)
        V_gl.tofile(f)
        N_gl.tofile(f)
    tmp_bin.replace(bin_p)

    tex_str = str(pathlib.Path(texture_path).resolve()) if (texture_path and pathlib.Path(texture_path).is_file()) else ""
    bump_str = str(pathlib.Path(bump_path).resolve()) if (bump_path and pathlib.Path(bump_path).is_file()) else ""
    meta = {
        "format": "ithaca-mesh/1",
        "mesh_bin": str(bin_p.resolve()),
        "texture_file": tex_str,
        "texture_path": tex_str,
        "bump_texture_path": bump_str,
        "n_frames": T,
        "n_verts": Nv,
        "n_tris": Nt,
        "fps": float(fps),
        "uv_origin": "bottom_left",
        "coord_frame": "+X right, +Y up, +Z camera, floor Y=0",
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_p = bin_p.with_suffix(".json")
    tmp_meta = bin_p.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_p)
    return meta


def match_head_skin_to_body(
    head_tex_path: pathlib.Path,
    body_tex_path: pathlib.Path | None,
    out_path: pathlib.Path,
    blend: float = 0.65,
) -> pathlib.Path:
    """Match head texture skin Lab tone gently toward body skin tone for a seamless neck transition."""
    if not head_tex_path.is_file() or body_tex_path is None or not body_tex_path.is_file():
        return head_tex_path
    h_bgr = cv2.imread(str(head_tex_path), cv2.IMREAD_COLOR)
    b_bgr = cv2.imread(str(body_tex_path), cv2.IMREAD_COLOR)
    if h_bgr is None or b_bgr is None:
        return head_tex_path

    # Detect warm skin texels in YCrCb space (robust against black clothing, dark hair, white highlights)
    def _skin_lab_median(bgr: np.ndarray) -> np.ndarray | None:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        mask = (y > 65) & (y < 235) & (cr > 132) & (cr < 178) & (cb > 78) & (cb < 128)
        if int(mask.sum()) < 200:
            return None
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        return np.median(lab[mask], axis=0)

    h_med = _skin_lab_median(h_bgr)
    b_med = _skin_lab_median(b_bgr)
    if h_med is None or b_med is None:
        return head_tex_path

    # Apply damped Lab shift weighted toward skin pixels so hair/eyes stay authentic
    h_ycrcb = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = h_ycrcb[:, :, 0], h_ycrcb[:, :, 1], h_ycrcb[:, :, 2]
    skin_m = ((y > 55) & (y < 240) & (cr > 128) & (cr < 182) & (cb > 74) & (cb < 132)).astype(np.float32)
    skin_w = cv2.GaussianBlur(skin_m, (0, 0), 5.0)[..., None]

    delta = np.clip((b_med - h_med) * float(blend), [-20.0, -10.0, -14.0], [20.0, 10.0, 14.0]).astype(np.float32)
    h_lab = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    h_lab = np.clip(h_lab + delta[None, None, :] * skin_w, 0.0, 255.0).astype(np.uint8)
    matched = cv2.cvtColor(h_lab, cv2.COLOR_Lab2BGR)
    cv2.imwrite(str(out_path), matched)
    return out_path


__all__ = [
    "match_head_skin_to_body",
    "write_ithm_v1",
]
