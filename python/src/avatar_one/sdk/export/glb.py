"""Standalone glTF 2.0 (.glb) exporter for avatar-one (zero Blender dependency).

Exports 3D body meshes (`base_rig.npz` + `body_shape` + 2K UV texture), 3D head meshes
(`head_deformed.npz` + 4K UV texture), or combined multi-material avatars directly to
spec-compliant binary glTF 2.0 (.glb) files readable by Blender, QuickLook, Three.js,
and ithaca-player.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import pathlib
import struct
import sys

import cv2
import numpy as np

from avatar_one.sdk.body.constants import allow_nonuniform_body_shape, sanitize_body_shape
from avatar_one.sdk.head.expression import HeadExpressionParams, apply_head_expression
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv

_FACE_MORPH_SPECS: tuple[tuple[str, HeadExpressionParams], ...] = (
    ("jawOpen", HeadExpressionParams(jaw_open=1.0)),
    ("mouthSmile", HeadExpressionParams(smile=1.0)),
    ("browInnerUp", HeadExpressionParams(brow_raise=1.0)),
    ("eyeBlink", HeadExpressionParams(blink=1.0)),
)


@dataclass
class GlbPrimitive:
    """Single textured or untextured mesh primitive for a glTF 2.0 (.glb) asset."""

    name: str
    positions: np.ndarray                 # (N, 3) float32/float64 meters (+X right, +Y up, +Z front)
    triangles: np.ndarray                 # (M, 3) int32/uint32
    uv: np.ndarray | None = None          # (N, 2) or (M, 3, 2) in bottom-left [0,1] convention
    normals: np.ndarray | None = None     # optional (N, 3) unit vertex normals
    texture_png_bytes: bytes | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    roughness: float = 0.82
    metallic: float = 0.0
    uv_flip_v: bool = True                # convert bottom-left UV to glTF top-left UV
    normal_png_bytes: bytes | None = None
    normal_scale: float = 1.0
    morph_targets: list[tuple[str, np.ndarray]] | None = None


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth outward unit vertex normals (N, 3) float32."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32)
    v0, v1, v2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(p)
    np.add.at(vn, t[:, 0], fn)
    np.add.at(vn, t[:, 1], fn)
    np.add.at(vn, t[:, 2], fn)
    nlen = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(nlen, 1e-12)
    center = p.mean(axis=0)
    if float(np.mean(np.sum((p - center[None, :]) * vn, axis=1))) < 0.0:
        vn = -vn
    return vn.astype(np.float32)


def _encode_png_bytes(
    texture_path: pathlib.Path | str | None = None,
    texture_rgb: np.ndarray | None = None,
) -> bytes | None:
    if texture_path is not None:
        tp = pathlib.Path(texture_path)
        if tp.is_file():
            if tp.suffix.lower() == ".png":
                return tp.read_bytes()
            bgr = cv2.imread(str(tp), cv2.IMREAD_COLOR)
            if bgr is not None:
                ok, buf = cv2.imencode(".png", bgr)
                if ok:
                    return bytes(buf)
    if texture_rgb is not None:
        arr = np.asarray(texture_rgb)
        if arr.dtype != np.uint8:
            arr = np.clip(np.round(arr * (255.0 if arr.max() <= 1.5 else 1.0)), 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            return bytes(buf)
    return None


def synthesize_tangent_normal_png(
    bgr_or_path: np.ndarray | pathlib.Path | str | bytes | bytearray | None,
    strength: float = 1.5,
) -> bytes | None:
    """Synthesize an OpenGL tangent-space normal map PNG from a BGR array, path, or image bytes.

    Computes multi-scale Gaussian gradients, normalizes to unit `(nx, ny, nz)`, and encodes
    as OpenGL tangent-space RGB `(R=128+127*nx, G=128+127*ny, B=128+127*nz)`.
    """
    if bgr_or_path is None:
        return None
    img: np.ndarray | None = None
    if isinstance(bgr_or_path, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bgr_or_path, dtype=np.uint8)
        if buf.size > 0:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif isinstance(bgr_or_path, (str, pathlib.Path)):
        p = pathlib.Path(bgr_or_path)
        if p.is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    else:
        arr = np.asarray(bgr_or_path)
        if arr.size > 0:
            if arr.dtype != np.uint8:
                scale = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
                arr = np.clip(np.round(arr * scale), 0.0, 255.0).astype(np.uint8)
            img = arr

    if img is None or img.size == 0 or img.ndim < 2 or min(img.shape[:2]) < 2:
        return None

    if img.ndim == 2:
        gray = img.astype(np.float32) / 255.0
    elif img.shape[2] >= 3:
        gray = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        gray = img[..., 0].astype(np.float32) / 255.0

    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    for sigma, w_s in ((0.8, 0.50), (2.0, 0.35), (6.0, 0.15)):
        sm = cv2.GaussianBlur(gray, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
        gx += w_s * (cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25)
        gy += w_s * (cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101) * 0.25)

    gain = max(float(strength), 0.0) * 2.5
    nx, ny = -gx * gain, gy * gain
    nz = np.ones_like(gx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    r_x = np.clip(np.round(128.0 + 127.0 * (nx * inv_len)), 0.0, 255.0).astype(np.uint8)
    g_y = np.clip(np.round(128.0 + 127.0 * (ny * inv_len)), 0.0, 255.0).astype(np.uint8)
    b_z = np.clip(np.round(128.0 + 127.0 * (nz * inv_len)), 0.0, 255.0).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", np.stack([b_z, g_y, r_x], axis=-1))
    return bytes(encoded) if ok else None


def _flat_normal_png(size: int = 16) -> bytes:
    """Return a neutral flat OpenGL tangent-space normal map PNG (RGB=128,128,255)."""
    _, buf = cv2.imencode(".png", np.full((size, size, 3), (255, 128, 128), dtype=np.uint8))
    return bytes(buf)


def _remap_morph_targets(
    morph_targets: list[tuple[str, np.ndarray]] | None,
    n_orig: int,
    orig_v: np.ndarray | None,
) -> list[tuple[str, np.ndarray]]:
    if not morph_targets:
        return []
    out: list[tuple[str, np.ndarray]] = []
    for name, delta in morph_targets:
        arr = np.asarray(delta, dtype=np.float32)
        if arr.shape != (n_orig, 3):
            raise ValueError(f"Morph target {name!r} delta shape {arr.shape} != expected {(n_orig, 3)}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        mapped = arr[orig_v] if orig_v is not None else arr
        out.append((str(name), np.ascontiguousarray(mapped, dtype=np.float32)))
    return out


def _build_head_face_morphs(
    head_positions_sdk: np.ndarray,
    m_gl: np.ndarray,
    seam_mask: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Build canonical glTF facial morph target deltas in GL frame from SDK (+Z front) head positions."""
    v_sdk = np.asarray(head_positions_sdk, dtype=np.float64)
    if v_sdk.ndim != 2 or v_sdk.shape[1] != 3 or len(v_sdk) == 0:
        return []

    v_c = v_sdk.copy()
    v_c[:, 0] -= float(v_c[:, 0].mean())

    seam_fade: np.ndarray | None = None
    if seam_mask is not None and bool(np.any(seam_mask)):
        from scipy.spatial import cKDTree

        sm = np.asarray(seam_mask, dtype=bool)
        if len(sm) == len(v_sdk) and not bool(np.all(sm)):
            d_seam, _ = cKDTree(v_sdk[sm]).query(v_sdk, k=1)
            t = np.clip((d_seam - 0.002) / 0.015, 0.0, 1.0)
            seam_fade = (t * t * (3.0 - 2.0 * t))[:, None]

    targets: list[tuple[str, np.ndarray]] = []
    for name, params in _FACE_MORPH_SPECS:
        delta_sdk = apply_head_expression(v_c, params) - v_c
        if seam_fade is not None:
            delta_sdk = delta_sdk * seam_fade
        delta_gl = (delta_sdk @ m_gl.T).astype(np.float32)
        targets.append((name, np.ascontiguousarray(delta_gl, dtype=np.float32)))
    return targets


def _prepare_primitive_buffers(
    prim: GlbPrimitive,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[tuple[str, np.ndarray]]]:
    """Deduplicate per-corner UVs into indexed glTF vertex arrays (V, N, F, UV, morphs)."""
    pos = np.asarray(prim.positions, dtype=np.float32)
    tris = np.asarray(prim.triangles, dtype=np.int32)
    nrm = (
        np.asarray(prim.normals, dtype=np.float32)
        if prim.normals is not None and len(prim.normals) == len(pos)
        else _compute_smooth_normals(pos, tris)
    )
    orig_v: np.ndarray | None = None
    uv_out: np.ndarray | None = None
    f_out = tris

    if prim.uv is not None:
        uv_in = np.asarray(prim.uv, dtype=np.float32)
        if uv_in.ndim == 2 and len(uv_in) == len(pos):
            uv_out = uv_in.copy()
        else:
            # Per-corner UV (M, 3, 2): deduplicate (vertex_id, quantized u, quantized v)
            flat_v = tris.reshape(-1).astype(np.int64)
            flat_uv = uv_in.reshape(-1, 2).astype(np.float32)
            u_q = np.round(flat_uv[:, 0] * 10000.0).astype(np.int64)
            v_q = np.round(flat_uv[:, 1] * 10000.0).astype(np.int64)
            keys = (flat_v << 32) | ((u_q & 0xFFFF) << 16) | (v_q & 0xFFFF)
            _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
            orig_v = flat_v[first_idx]
            uv_out = flat_uv[first_idx].copy()
            f_out = inv.reshape(-1, 3)
        if prim.uv_flip_v:
            uv_out[:, 1] = 1.0 - uv_out[:, 1]

    v_out = pos[orig_v] if orig_v is not None else pos
    n_out = nrm[orig_v] if orig_v is not None else nrm
    return (
        np.ascontiguousarray(v_out, dtype=np.float32),
        np.ascontiguousarray(n_out, dtype=np.float32),
        np.ascontiguousarray(f_out, dtype=np.uint32),
        np.ascontiguousarray(uv_out, dtype=np.float32) if uv_out is not None else None,
        _remap_morph_targets(prim.morph_targets, len(pos), orig_v),
    )


def export_primitives_glb(
    primitives: list[GlbPrimitive],
    out_path: pathlib.Path | str,
    asset_name: str = "AvatarOne",
) -> dict:
    """Write one or more mesh primitives into a spec-compliant binary glTF 2.0 (.glb) file."""
    if not primitives:
        raise ValueError("export_primitives_glb requires at least one GlbPrimitive")

    bin_chunks: list[bytes] = []
    bin_offset = 0
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    images: list[dict] = []
    textures: list[dict] = []
    samplers: list[dict] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    gltf_primitives: list[dict] = []

    def _append_view(raw: bytes, target: int | None = None, byte_stride: int | None = None) -> int:
        nonlocal bin_offset
        padded = _pad4(raw, b"\x00")
        bv: dict = {"buffer": 0, "byteOffset": bin_offset, "byteLength": len(raw)}
        if byte_stride is not None:
            bv["byteStride"] = int(byte_stride)
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        bin_offset += len(padded)
        return idx

    def _append_acc(
        bv: int,
        comp: int,
        count: int,
        acc_type: str,
        bounds: tuple[list[float], list[float]] | None = None,
    ) -> int:
        acc: dict = {"bufferView": bv, "componentType": comp, "count": int(count), "type": acc_type}
        if bounds is not None:
            acc["min"], acc["max"] = bounds
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def _append_tex(png_bytes: bytes, img_name: str) -> int:
        bv_img = _append_view(png_bytes, target=None)
        img_idx = len(images)
        images.append({"bufferView": bv_img, "mimeType": "image/png", "name": img_name})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    prepared = [_prepare_primitive_buffers(prim) for prim in primitives]
    target_names: list[str] = []
    for _, _, _, _, mapped_morphs in prepared:
        for t_name, _ in mapped_morphs:
            if t_name not in target_names:
                target_names.append(t_name)

    total_verts = 0
    total_tris = 0
    has_normal_map = False

    for prim, (V, N, F, UV, mapped_morphs) in zip(primitives, prepared):
        total_verts += int(len(V))
        total_tris += int(len(F))

        pos_bounds = ([float(x) + 0.0 for x in V.min(axis=0)], [float(x) + 0.0 for x in V.max(axis=0)])
        acc_pos = _append_acc(_append_view(V.tobytes(), target=34962), 5126, len(V), "VEC3", pos_bounds)
        acc_nrm = _append_acc(_append_view(N.tobytes(), target=34962), 5126, len(N), "VEC3")
        attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}
        if UV is not None:
            attrs["TEXCOORD_0"] = _append_acc(_append_view(UV.tobytes(), target=34962), 5126, len(UV), "VEC2")

        idx_flat = F.reshape(-1)
        acc_idx = _append_acc(_append_view(idx_flat.tobytes(), target=34963), 5125, len(idx_flat), "SCALAR")

        pbr: dict = {
            "baseColorFactor": [float(c) for c in prim.base_color_factor],
            "metallicFactor": float(prim.metallic),
            "roughnessFactor": float(prim.roughness),
        }
        if prim.texture_png_bytes and UV is not None:
            pbr["baseColorTexture"] = {"index": _append_tex(prim.texture_png_bytes, f"{prim.name}_tex")}

        mat: dict = {"name": f"{prim.name}_mat", "pbrMetallicRoughness": pbr, "doubleSided": True}
        if prim.normal_png_bytes and UV is not None:
            mat["normalTexture"] = {
                "index": _append_tex(prim.normal_png_bytes, f"{prim.name}_normal"),
                "scale": float(prim.normal_scale),
            }
            has_normal_map = True

        mat_idx = len(materials)
        materials.append(mat)
        gltf_prim: dict = {"attributes": attrs, "indices": acc_idx, "material": mat_idx, "mode": 4}

        if target_names:
            morph_by_name = dict(mapped_morphs)
            prim_targets: list[dict[str, int]] = []
            bv_zero: int | None = None
            for t_name in target_names:
                d = morph_by_name.get(t_name)
                if d is not None:
                    d_bounds = (
                        ([float(x) + 0.0 for x in d.min(axis=0)], [float(x) + 0.0 for x in d.max(axis=0)])
                        if len(d)
                        else ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
                    )
                    acc_d = _append_acc(_append_view(d.tobytes(), target=34962), 5126, len(d), "VEC3", d_bounds)
                    prim_targets.append({"POSITION": acc_d})
                else:
                    if bv_zero is None:
                        bv_zero = _append_view(
                            np.zeros((len(V), 3), dtype=np.float32).tobytes(), target=34962, byte_stride=12
                        )
                    acc_z = _append_acc(bv_zero, 5126, len(V), "VEC3", ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
                    prim_targets.append({"POSITION": acc_z})
            gltf_prim["targets"] = prim_targets

        gltf_primitives.append(gltf_prim)

    mesh_obj: dict = {"name": asset_name, "primitives": gltf_primitives}
    if target_names:
        mesh_obj["weights"] = [0.0] * len(target_names)
        mesh_obj["extras"] = {"targetNames": target_names}

    bin_blob = b"".join(bin_chunks)
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "avatar-one-sdk"},
        "scene": 0,
        "scenes": [{"name": asset_name, "nodes": [0]}],
        "nodes": [{"name": asset_name, "mesh": 0}],
        "meshes": [mesh_obj],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": materials,
    }
    if images:
        gltf["samplers"] = samplers
        gltf["images"] = images
        gltf["textures"] = textures

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)

    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".glb.tmp")
    with tmp_p.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    tmp_p.replace(out_p)

    return {
        "format": "gltf-binary/2.0",
        "glb_path": str(out_p.resolve()),
        "bytes": int(total_len),
        "n_primitives": len(primitives),
        "n_verts": total_verts,
        "n_tris": total_tris,
        "has_texture": bool(images),
        "has_normal_map": has_normal_map,
        "morph_target_names": target_names,
    }


def export_mesh_glb(
    positions: np.ndarray,
    triangles: np.ndarray,
    out_path: pathlib.Path | str,
    uv: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    texture_path: pathlib.Path | str | None = None,
    texture_rgb: np.ndarray | None = None,
    name: str = "AvatarMesh",
    normal_texture_path: pathlib.Path | str | None = None,
    normal_scale: float = 1.0,
    morph_targets: list[tuple[str, np.ndarray]] | None = None,
) -> dict:
    """Export a single 3D mesh (with optional UV + PNG/normal textures + morph targets) directly to .glb."""
    png_bytes = _encode_png_bytes(texture_path=texture_path, texture_rgb=texture_rgb)
    nrm_bytes = _encode_png_bytes(texture_path=normal_texture_path) if normal_texture_path is not None else None
    prim = GlbPrimitive(
        name=name,
        positions=positions,
        triangles=triangles,
        uv=uv,
        normals=normals,
        texture_png_bytes=png_bytes,
        normal_png_bytes=nrm_bytes,
        normal_scale=normal_scale,
        morph_targets=morph_targets,
    )
    return export_primitives_glb([prim], out_path, asset_name=name)


def _resolve_rig_loader():
    """Return `load_full_rig_and_uv` (or an active test monkeypatch override if present)."""
    for mod_name, mod_obj in tuple(sys.modules.items()):
        if mod_name.endswith(".body_bake") and mod_obj is not None:
            cand = getattr(mod_obj, "_load_full_rig_and_uv", None)
            if callable(cand) and cand is not load_full_rig_and_uv:
                return cand
    return load_full_rig_and_uv


def export_avatar_glb(
    rig_path: pathlib.Path | str,
    out_path: pathlib.Path | str,
    texture_path: pathlib.Path | str | None = None,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    q: np.ndarray | None = None,
    height: float | None = None,
    head_npz: pathlib.Path | str | None = None,
    head_texture_path: pathlib.Path | str | None = None,
    graft_head: bool = True,
    allow_nonuniform: bool = False,
    normal_texture_path: pathlib.Path | str | None = None,
    include_normal_map: bool = False,
    include_face_morphs: bool = False,
) -> dict:
    """Export the full 3D DQS body avatar (+ optional grafted 3D detail head) to .glb."""
    import torch

    try:
        n_thr = max(1, min(int(os.environ.get("ITHACA_THREADS", "4") or 4), 16))
    except ValueError:
        n_thr = 4
    torch.set_num_threads(n_thr)
    mesh, T_v, T_uv = _resolve_rig_loader()(rig_path)

    if not (allow_nonuniform or allow_nonuniform_body_shape()):
        bone, girth = None, None
    else:
        bone, girth = sanitize_body_shape(bone, girth)

    if q is None:
        q_rest = getattr(mesh, "q_rest", None)
        q_t = (
            torch.as_tensor(q_rest, dtype=torch.float32).reshape(1, -1)
            if q_rest is not None
            else torch.zeros((1, 40), dtype=torch.float32)
        )
    else:
        q_t = torch.tensor(np.asarray(q, np.float32)).reshape(1, -1)
    h_use = float(height) if height is not None else float(getattr(mesh, "h0", 1.70))
    rp_t = torch.tensor([[0.0, 0.92, 0.0]], dtype=torch.float32)
    rr_t = torch.eye(3, dtype=torch.float32)[None]
    H_t = torch.tensor([h_use], dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None] if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None] if girth is not None else None

    with torch.no_grad():
        V_body_sdk = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t)[0].cpu().numpy()
        _, P_fk, _ = mesh.k.fk(rr_t, rp_t, q_t, H_t, bone=b_t)
        P_fk_np = P_fk[0].cpu().numpy().astype(np.float64)

    neck_joint_pos = P_fk_np[mesh.seg_names.index("neck")] if "neck" in mesh.seg_names else None
    head_joint_pos = P_fk_np[mesh.seg_names.index("head")] if "head" in mesh.seg_names else None

    M_gl = np.diag([-1.0, 1.0, -1.0])

    def _to_gl_frame(pts: np.ndarray, origin_gl: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, dtype=np.float64) @ M_gl.T).astype(np.float32) - origin_gl[None, :]

    V_body_gl_raw = (V_body_sdk @ M_gl.T).astype(np.float32)
    origin_gl = np.array([
        float(V_body_gl_raw[:, 0].mean()), float(V_body_gl_raw[:, 1].min()), float(V_body_gl_raw[:, 2].mean()),
    ], dtype=np.float32)

    primitives: list[GlbPrimitive] = []
    body_png = _encode_png_bytes(texture_path=texture_path)
    want_normal = bool(include_normal_map or normal_texture_path is not None)
    body_normal_png: bytes | None = None
    if want_normal:
        if normal_texture_path is not None:
            body_normal_png = _encode_png_bytes(texture_path=normal_texture_path)
        body_normal_png = body_normal_png or (synthesize_tangent_normal_png(body_png) if body_png else None) or _flat_normal_png()

    def _resolve_head_normal(h_png: bytes | None) -> bytes | None:
        if not want_normal:
            return None
        return synthesize_tangent_normal_png(h_png) if h_png is not None else _flat_normal_png()

    n_b_raw = getattr(mesh, "n_body", None)
    has_embedded_head = (
        n_b_raw is not None and 0 < int(n_b_raw) < len(V_body_sdk)
        and len(T_v) > 0 and bool((T_v.min(axis=1) >= int(n_b_raw)).any())
    )
    if has_embedded_head:
        n_bi = int(n_b_raw)
        mask_b, mask_h = T_v.max(axis=1) < n_bi, T_v.min(axis=1) >= n_bi
        T_body, T_uv_body = T_v[mask_b].astype(np.int32), T_uv[mask_b]
        T_head_local, T_uv_head = (T_v[mask_h] - n_bi).astype(np.int32), T_uv[mask_h]
        V_body_only_sdk = V_body_sdk[:n_bi]
    else:
        n_bi, T_body, T_uv_body, T_head_local, T_uv_head, V_body_only_sdk = 0, T_v, T_uv, T_v[:0], T_uv[:0], V_body_sdk

    if head_npz is not None and pathlib.Path(head_npz).is_file():
        with np.load(str(head_npz), allow_pickle=False) as hz:
            V_head = np.asarray(hz["positions"], dtype=np.float32)
            F_head = np.asarray(hz["triangles"], dtype=np.int32)
            UV_head = np.asarray(hz["uv"], dtype=np.float32) if "uv" in hz else None

        head_png = _encode_png_bytes(texture_path=head_texture_path)
        if graft_head:
            from avatar_one.sdk.head.fourier_graft import graft_head_to_body

            # Graft in the SAME coordinate frame (SDK +Z front) BEFORE applying M_gl to both
            graft_res = graft_head_to_body(
                V_body_only_sdk, T_body, V_head, F_head,
                body_uv=T_uv_body, head_uv=UV_head,
                neck_joint_pos=neck_joint_pos, head_joint_pos=head_joint_pos,
            )
            head_morphs = _build_head_face_morphs(graft_res.head_positions, M_gl) if include_face_morphs else None
            primitives.extend([
                GlbPrimitive(
                    "Body", _to_gl_frame(graft_res.body_positions, origin_gl), graft_res.body_triangles,
                    uv=graft_res.body_uv, texture_png_bytes=body_png, normal_png_bytes=body_normal_png,
                ),
                GlbPrimitive(
                    "Head", _to_gl_frame(graft_res.head_positions, origin_gl), graft_res.head_triangles,
                    uv=graft_res.head_uv, texture_png_bytes=head_png,
                    normal_png_bytes=_resolve_head_normal(head_png), morph_targets=head_morphs,
                ),
            ])
        else:
            V_body_gl = _to_gl_frame(V_body_only_sdk if has_embedded_head else V_body_sdk, origin_gl)
            V_head_sdk = V_head.astype(np.float64, copy=True)
            if abs(float(V_head_sdk[:, 1].mean())) < 0.5:
                anchor_sdk = (
                    head_joint_pos if head_joint_pos is not None
                    else (neck_joint_pos if neck_joint_pos is not None else np.array([0.0, 1.50, 0.0]))
                )
                V_head_sdk += np.asarray(anchor_sdk, dtype=np.float64)[None, :]
            head_morphs = _build_head_face_morphs(V_head_sdk, M_gl) if include_face_morphs else None
            primitives.extend([
                GlbPrimitive(
                    "Body", V_body_gl, T_body, uv=T_uv_body,
                    texture_png_bytes=body_png, normal_png_bytes=body_normal_png,
                ),
                GlbPrimitive(
                    "Head", _to_gl_frame(V_head_sdk, origin_gl), F_head, uv=UV_head,
                    texture_png_bytes=head_png, normal_png_bytes=_resolve_head_normal(head_png),
                    morph_targets=head_morphs,
                ),
            ])
    elif has_embedded_head:
        from scipy.spatial import cKDTree

        V_full_gl = V_body_gl_raw - origin_gl[None, :]
        weld_id = np.arange(len(V_full_gl), dtype=np.int32)
        dists, idx_b = cKDTree(V_full_gl[:n_bi]).query(V_full_gl[n_bi:], k=1)
        sm = dists < 5e-4
        if np.any(sm):
            seam_h, seam_b = n_bi + np.flatnonzero(sm), idx_b[sm]
            weld_id[seam_h] = seam_b
            N_welded = _compute_smooth_normals(V_full_gl, weld_id[T_v])
            N_welded[seam_h] = N_welded[seam_b]
        else:
            N_welded = _compute_smooth_normals(V_full_gl, T_v)

        head_png = _encode_png_bytes(texture_path=head_texture_path)
        if head_png is None:
            try:
                from avatar_one.sdk.head.loader import load_head_pack

                pack_def = load_head_pack()
                if pack_def.color_png is not None and pack_def.color_png.is_file():
                    head_png = _encode_png_bytes(texture_path=pack_def.color_png)
            except Exception:
                head_png = None

        head_morphs = _build_head_face_morphs(V_body_sdk[n_bi:], M_gl, seam_mask=sm) if include_face_morphs else None
        primitives.extend([
            GlbPrimitive(
                "Body", V_full_gl[:n_bi], T_body, uv=T_uv_body, normals=N_welded[:n_bi],
                texture_png_bytes=body_png, normal_png_bytes=body_normal_png,
            ),
            GlbPrimitive(
                "Head", V_full_gl[n_bi:], T_head_local, uv=T_uv_head, normals=N_welded[n_bi:],
                texture_png_bytes=head_png, normal_png_bytes=_resolve_head_normal(head_png),
                morph_targets=head_morphs,
            ),
        ])
    else:
        primitives.append(GlbPrimitive(
            "Body", V_body_gl_raw - origin_gl[None, :], T_v, uv=T_uv,
            texture_png_bytes=body_png, normal_png_bytes=body_normal_png,
        ))

    return export_primitives_glb(primitives, out_path, asset_name="AvatarOne")
