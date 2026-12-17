"""Multi-layer photorealistic 3D OpenGL asset exporter (grafted detail head, 3D eyes, wet cornea, 3D hair shell).

Exports synchronized `ITHM` v1 animated binary meshes sharing the exact body animation frame, `M_view`,
and floor alignment as `preview_mesh.bin` so `avatar-one-gui` (`ithaca::view3d`) can render:
  1. Body (`preview_mesh.bin`, cut cleanly at mid-neck)
  2. Detail 3D Head (`preview_head.bin`, Fourier C1 neck-grafted + de-lit texture + pore bump)
  3. 3D Eyeballs (`preview_eyes.bin`, fibrous hazel-amber iris UV + stroma bump)
  4. Wet Cornea Shells (`preview_cornea.bin`, rendered with `Shading::Cornea` Fresnel + Purkinje catchlights)
  5. 3D Hair Shell (`preview_hair.bin`, tapered scalp volume shell + strand texture + strand bump)
"""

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


def write_head_expression_bin(
    Vh_rest: np.ndarray,
    Fh_cut: np.ndarray,
    uv_h_cut: np.ndarray,
    R_head_view_seq: np.ndarray,
    out_bin: pathlib.Path,
) -> pathlib.Path:
    """Export 4 C2 Wendland facial expression delta arrays (jaw, smile, brow, blink) in `ITHB` v1 binary format."""
    from avatar_one.sdk.fit.head.expression import HeadExpressionParams, apply_head_expression

    Vh = np.asarray(Vh_rest, dtype=np.float64)
    T_v = np.asarray(Fh_cut, dtype=np.int32)
    T_uv = np.asarray(uv_h_cut, dtype=np.float32)
    if T_uv.ndim == 2:
        T_uv = T_uv[T_v]

    # Exact same vertex deduplication key as write_ithm_v1 so vertex indices match preview_head.bin 1:1!
    flat_v = T_v.reshape(-1).astype(np.int64)
    flat_uv = np.clip(T_uv.reshape(-1, 2), 0.0, 1.0).astype(np.float32)
    u_q = np.round(flat_uv[:, 0] * 10000.0).astype(np.int64)
    v_q = np.round(flat_uv[:, 1] * 10000.0).astype(np.int64)
    keys = (flat_v << 32) | ((u_q & 0xFFFF) << 16) | (v_q & 0xFFFF)
    _, first_idx = np.unique(keys, return_index=True)
    orig_v_map = flat_v[first_idx]
    Nv = int(len(orig_v_map))

    specs = [
        HeadExpressionParams(jaw_open=1.0),
        HeadExpressionParams(smile=1.0),
        HeadExpressionParams(brow_raise=1.0),
        HeadExpressionParams(blink=1.0),
    ]
    deltas = np.zeros((len(specs), Nv, 3), dtype=np.float32)
    for si, sp in enumerate(specs):
        def_v = apply_head_expression(Vh, sp)
        d_orig = (def_v - Vh).astype(np.float32)
        deltas[si] = d_orig[orig_v_map]

    R_seq = np.ascontiguousarray(R_head_view_seq, dtype=np.float32).reshape(-1, 9)
    T = int(R_seq.shape[0])

    bin_p = pathlib.Path(out_bin)
    bin_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = bin_p.with_suffix(".bin.tmp")
    with tmp_p.open("wb") as f:
        f.write(struct.pack("<4sIIII", b"ITHB", 1, len(specs), Nv, T))
        R_seq.tofile(f)
        deltas.tofile(f)
    tmp_p.replace(bin_p)
    return bin_p


def generate_eye_iris_textures(out_dir: pathlib.Path, res: int = 512) -> tuple[pathlib.Path, pathlib.Path]:
    """Generate photorealistic procedural eyeball UV texture (sclera + fibrous iris + limbal ring + pupil) and stroma bump."""
    tex_p = out_dir / "eye_iris_uv.png"
    bump_p = out_dir / "eye_iris_bump.png"

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    # Polar mapping: u = 0.5 + 0.5 * (theta/pi) * cos(phi), v = 0.5 + 0.5 * (theta/pi) * sin(phi)
    # Center (0.5, 0.5) = optical axis (+Z pupil); radius r in [0, 0.5] maps to angle [0, pi]
    dx = (xx / float(res - 1)) - 0.5
    dy = (1.0 - yy / float(res - 1)) - 0.5
    r = np.hypot(dx, dy)
    ang = r * 2.0 * np.pi  # 0 at pupil center, pi at back of eyeball
    phi = np.arctan2(dy, dx)

    # Warm ivory sclera with subtle pinkish outer vascular warmth
    corner_w = np.clip((ang - 0.45) / 0.70, 0.0, 1.0)[..., None]
    sclera = np.array([0.87, 0.84, 0.81], dtype=np.float32) * (1.0 - 0.16 * corner_w) + (
        np.array([0.82, 0.65, 0.61], dtype=np.float32) * (0.16 * corner_w)
    )

    # Fibrous hazel-amber iris + collarette + dark limbal ring
    r_iris = 0.42
    r_pupil = 0.15
    t_ir = np.clip((ang - r_pupil) / max(r_iris - r_pupil, 1e-4), 0.0, 1.0)
    fibers = (
        0.5
        + 0.24 * np.sin(28.0 * phi + 2.5 * t_ir)
        + 0.16 * np.sin(57.0 * phi - 3.8 * t_ir)
        + 0.10 * np.cos(93.0 * phi + 1.2 * t_ir)
    )
    inner_c = np.array([0.48, 0.32, 0.17], dtype=np.float32)
    outer_c = np.array([0.23, 0.16, 0.11], dtype=np.float32)
    iris_c = (inner_c * (1.0 - t_ir[..., None]) + outer_c * t_ir[..., None]) * (0.80 + 0.40 * fibers[..., None])
    limbal = np.exp(-((ang - (r_iris - 0.03)) / 0.036) ** 2)[..., None]
    iris_c = iris_c * (1.0 - 0.70 * limbal) + np.array([0.07, 0.06, 0.06], dtype=np.float32) * (0.70 * limbal)

    iris_a = np.clip((r_iris + 0.02 - ang) / 0.04, 0.0, 1.0)[..., None]
    pupil_a = np.clip((r_pupil + 0.015 - ang) / 0.03, 0.0, 1.0)[..., None]
    rgb = sclera * (1.0 - iris_a) + iris_c * iris_a
    rgb = rgb * (1.0 - pupil_a) + np.array([0.02, 0.02, 0.025], dtype=np.float32) * pupil_a

    # Subtle upper-eyelid ambient shadow baked gently into top sclera/iris
    lid_ao = np.clip(1.0 - 0.30 * np.clip((dy - 0.04) / 0.16, 0.0, 1.0), 0.70, 1.0)[..., None]
    rgb = np.clip(rgb * lid_ao, 0.0, 1.0)

    bgr_u8 = cv2.cvtColor(np.round(rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(tex_p), bgr_u8)

    # Radial iris stroma bump map
    bump = 0.5 + (fibers - 0.5) * 0.45 * iris_a[..., 0] * (1.0 - pupil_a[..., 0])
    bump_u8 = np.clip(np.round(bump * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(bump_p), bump_u8)
    return tex_p, bump_p


def generate_hair_textures(
    out_dir: pathlib.Path,
    head_tex_path: pathlib.Path | None = None,
    res: int = 512,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Generate directional multi-tone hair strand albedo & bump textures matched to subject hair color."""
    tex_p = out_dir / "hair_uv.png"
    bump_p = out_dir / "hair_bump.png"

    # Sample authentic hair color from top crown of head_texture.png (fallback: warm chestnut brown)
    base_rgb = np.array([0.34, 0.24, 0.17], dtype=np.float32)
    if head_tex_path is not None and head_tex_path.is_file():
        bgr = cv2.imread(str(head_tex_path), cv2.IMREAD_COLOR)
        if bgr is not None and bgr.shape[0] >= 32:
            top_strip = cv2.cvtColor(bgr[: max(8, bgr.shape[0] // 8), :], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lum = top_strip.mean(axis=2)
            valid = (lum > 0.06) & (lum < 0.62)
            if int(valid.sum()) > 64:
                med = np.median(top_strip[valid], axis=0)
                base_rgb = np.clip(med, 0.10, 0.58).astype(np.float32)

    rng = np.random.default_rng(7)
    # Multi-frequency vertical strand noise (anisotropic streak pattern)
    coarse = rng.normal(0.0, 1.0, (res // 8, res)).astype(np.float32)
    fine = rng.normal(0.0, 1.0, (res // 2, res)).astype(np.float32)
    s_coarse = cv2.resize(coarse, (res, res), interpolation=cv2.INTER_CUBIC)
    s_fine = cv2.resize(fine, (res, res), interpolation=cv2.INTER_LINEAR)
    strands = cv2.GaussianBlur(0.55 * s_coarse + 0.45 * s_fine, (3, 19), 0)
    strands = strands / max(float(np.std(strands)), 1e-4)

    # Root-to-tip gentle darkening + subtle sheen variation across strands
    yy = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]
    root_grad = 0.84 + 0.24 * np.sin(np.pi * yy)
    shade = np.clip(root_grad * (1.0 + 0.14 * strands), 0.55, 1.35)
    rgb = np.clip(base_rgb[None, None, :] * shade[..., None], 0.0, 1.0)
    bgr_u8 = cv2.cvtColor(np.round(rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(tex_p), bgr_u8)

    bump = np.clip(0.5 + 0.22 * strands, 0.05, 0.95)
    cv2.imwrite(str(bump_p), np.round(bump * 255.0).astype(np.uint8))
    return tex_p, bump_p


def _build_uv_sphere(
    center: np.ndarray,
    radius: float,
    n_lat: int = 16,
    n_lon: int = 28,
    max_theta: float = np.pi - 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3D sphere centered at `center` with polar UV mapping around +Z optical axis."""
    thetas = np.linspace(0.04, max_theta, n_lat)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")
    lx = np.sin(tt) * np.cos(pp)
    ly = np.sin(tt) * np.sin(pp)
    lz = np.cos(tt)
    ldir = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)
    verts = center[None, :] + float(radius) * ldir

    # Polar UV matching generate_eye_iris_textures (bottom_left origin)
    r_uv = (tt.reshape(-1) / (2.0 * np.pi)).astype(np.float32)
    u = np.clip(0.5 + r_uv * np.cos(pp.reshape(-1)), 0.0, 1.0)
    v = np.clip(0.5 + r_uv * np.sin(pp.reshape(-1)), 0.0, 1.0)
    uv = np.stack([u, v], axis=-1).astype(np.float32)

    tris = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            tris.append([a, c, b])
            tris.append([b, c, d])
    return verts.astype(np.float64), np.asarray(tris, dtype=np.int32), uv


def build_eye_and_cornea_meshes(Vh_rest: np.ndarray) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Build combined L+R 3D eyeball mesh and slightly larger front-hemisphere wet cornea shells."""
    from avatar_one.sdk.fit.head.head_render import _estimate_eye_centers

    el_c, er_c, r_eye = _estimate_eye_centers(Vh_rest)
    ev1, et1, euv1 = _build_uv_sphere(el_c, r_eye, n_lat=14, n_lon=24)
    ev2, et2, euv2 = _build_uv_sphere(er_c, r_eye, n_lat=14, n_lon=24)
    ev = np.vstack([ev1, ev2])
    et = np.vstack([et1, et2 + len(ev1)])
    euv = np.vstack([euv1, euv2])

    # Concentric slightly larger front cornea dome for Shading::Cornea (Fresnel + Purkinje catchlights)
    cv1, ct1, cuv1 = _build_uv_sphere(el_c, r_eye * 1.035, n_lat=10, n_lon=24, max_theta=0.85)
    cv2, ct2, cuv2 = _build_uv_sphere(er_c, r_eye * 1.035, n_lat=10, n_lon=24, max_theta=0.85)
    cv = np.vstack([cv1, cv2])
    ct = np.vstack([ct1, ct2 + len(cv1)])
    cuv = np.vstack([cuv1, cuv2])
    return (ev, et, euv), (cv, ct, cuv)


def build_hair_shell(Vh_rest: np.ndarray, Fh_rest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Create a fuller, organically waved 3D hairstyle shell with a draped back/side curtain."""
    pos = np.asarray(Vh_rest, dtype=np.float64)
    tris = np.asarray(Fh_rest, dtype=np.int32)
    y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
    z_min, z_max = float(pos[:, 2].min()), float(pos[:, 2].max())
    y_span = max(y_max - y_min, 1e-4)
    z_span = max(z_max - z_min, 1e-4)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))

    # Vertex normals pointing outward
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flip = np.sum(fn * ((v0 + v1 + v2) / 3.0 - center[None, :]), axis=1) < 0.0
    fn[flip] = -fn[flip]
    vn = np.zeros_like(pos)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)

    yn = (pos[:, 1] - y_min) / y_span
    zn = (pos[:, 2] - z_min) / z_span  # 0 = back, 1 = front nose
    rel = pos - center[None, :]
    az = np.arctan2(rel[:, 0], rel[:, 2])

    # Curved hairline: frames forehead & temples cleanly, drops down behind ears & nape
    hairline_y = 0.30 + 0.44 * np.clip((zn - 0.34) / 0.46, 0.0, 1.0)
    depth = np.clip((yn - hairline_y) / 0.16, 0.0, 1.0)
    smooth_d = depth * depth * (3.0 - 2.0 * depth)
    # Organic wave volume (14-22 mm crown/sides, tapered to 2 mm at hairline)
    wave = 1.0 + 0.16 * np.sin(5.0 * az + 4.0 * yn) + 0.10 * np.cos(9.0 * az - 3.0 * yn)
    extrude_m = (0.002 + 0.0155 * smooth_d * wave) * (yn > hairline_y - 0.02)

    tri_keep = np.all(yn[tris] >= hairline_y[tris] - 0.015, axis=1)
    if int(tri_keep.sum()) < 30:
        return None
    F_sel = tris[tri_keep]
    used_v, inv = np.unique(F_sel.reshape(-1), return_inverse=True)
    V_cap = pos[used_v] + vn[used_v] * extrude_m[used_v, None]
    F_cap = inv.reshape(-1, 3).astype(np.int32)

    rel_c = V_cap - center[None, :]
    az_c = np.arctan2(rel_c[:, 0], rel_c[:, 2])
    uv_cap = np.stack([
        ((az_c / (2.0 * np.pi)) + 0.5).astype(np.float32),
        np.clip((V_cap[:, 1] - y_min) / y_span, 0.0, 1.0).astype(np.float32),
    ], axis=-1)

    # Add a graceful draped back/side hair curtain flowing from crown-back down to upper shoulders
    n_az = 26
    n_rows = 9
    # Azimuth spans back & sides (excluding face front [-68°, +68°]): from +68° around back (180°) to +292°
    az_grid = np.linspace(np.radians(68.0), np.radians(292.0), n_az)
    rx = 0.5 * float(pos[:, 0].max() - pos[:, 0].min()) * 0.92
    rz = 0.5 * float(pos[:, 2].max() - pos[:, 2].min()) * 0.92
    y_top_curtain = y_min + 0.66 * y_span
    y_bot_curtain = y_min - 0.12 * y_span  # drapes cleanly to nape / upper shoulder level

    c_verts = []
    c_uvs = []
    for ri in range(n_rows):
        t_r = float(ri) / float(n_rows - 1)  # 0=top crown-back, 1=bottom tips
        y_r = y_top_curtain * (1.0 - t_r) + y_bot_curtain * t_r
        # Slight natural flare & gentle S-wave down the length of the hair
        flare = 1.0 + 0.16 * np.sin(np.pi * t_r) + 0.06 * t_r
        for ai, a in enumerate(az_grid):
            # Taper side front edges slightly higher & closer to jaw/cheek
            edge_dist = min(ai, n_az - 1 - ai) / 4.0
            edge_w = min(1.0, edge_dist)
            wave_r = 1.0 + 0.05 * np.sin(4.0 * a + 3.5 * t_r)
            rad_x = rx * (0.94 + 0.14 * edge_w) * flare * wave_r
            rad_z = rz * (0.96 + 0.12 * edge_w) * flare * wave_r
            vx = center[0] + rad_x * np.sin(a)
            vz = center[2] + rad_z * np.cos(a) - 0.012 * t_r  # sweeps gently backward off shoulders
            vy = y_r + 0.032 * (1.0 - edge_w) * t_r
            c_verts.append([vx, vy, vz])
            c_uvs.append([float(ai) / float(n_az - 1), 1.0 - t_r])

    c_verts_arr = np.asarray(c_verts, dtype=np.float64)
    c_uvs_arr = np.asarray(c_uvs, dtype=np.float32)
    c_tris = []
    for ri in range(n_rows - 1):
        for ai in range(n_az - 1):
            a0 = ri * n_az + ai
            b0 = a0 + 1
            c0 = (ri + 1) * n_az + ai
            d0 = c0 + 1
            # Double-sided curtain so hair looks solid from every orbit angle
            c_tris.append([a0, c0, b0])
            c_tris.append([b0, c0, d0])
            c_tris.append([a0, b0, c0])
            c_tris.append([b0, d0, c0])

    V_all = np.vstack([V_cap, c_verts_arr])
    F_all = np.vstack([F_cap, np.asarray(c_tris, dtype=np.int32) + len(V_cap)])
    UV_all = np.vstack([uv_cap, c_uvs_arr])
    return V_all.astype(np.float64), F_all, UV_all
