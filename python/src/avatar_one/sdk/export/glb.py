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
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv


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


def _prepare_primitive_buffers(prim: GlbPrimitive) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Deduplicate per-corner UVs into indexed glTF vertex arrays (V, N, F, UV)."""
    pos = np.asarray(prim.positions, dtype=np.float32)
    tris = np.asarray(prim.triangles, dtype=np.int32)
    nrm = (
        np.asarray(prim.normals, dtype=np.float32)
        if prim.normals is not None and len(prim.normals) == len(pos)
        else _compute_smooth_normals(pos, tris)
    )

    if prim.uv is None:
        return (
            np.ascontiguousarray(pos, dtype=np.float32),
            np.ascontiguousarray(nrm, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.uint32),
            None,
        )

    uv_in = np.asarray(prim.uv, dtype=np.float32)
    if uv_in.ndim == 2 and len(uv_in) == len(pos):
        uv_out = uv_in.copy()
        if prim.uv_flip_v:
            uv_out[:, 1] = 1.0 - uv_out[:, 1]
        return (
            np.ascontiguousarray(pos, dtype=np.float32),
            np.ascontiguousarray(nrm, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.uint32),
            np.ascontiguousarray(uv_out, dtype=np.float32),
        )

    # Per-corner UV (M, 3, 2): deduplicate (vertex_id, quantized u, quantized v)
    flat_v = tris.reshape(-1).astype(np.int64)
    flat_uv = uv_in.reshape(-1, 2).astype(np.float32)
    u_q = np.round(flat_uv[:, 0] * 10000.0).astype(np.int64)
    v_q = np.round(flat_uv[:, 1] * 10000.0).astype(np.int64)
    keys = (flat_v << 32) | ((u_q & 0xFFFF) << 16) | (v_q & 0xFFFF)
    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)

    orig_v = flat_v[first_idx]
    uv_gl = flat_uv[first_idx].copy()
    if prim.uv_flip_v:
        uv_gl[:, 1] = 1.0 - uv_gl[:, 1]
    return (
        np.ascontiguousarray(pos[orig_v], dtype=np.float32),
        np.ascontiguousarray(nrm[orig_v], dtype=np.float32),
        np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32),
        np.ascontiguousarray(uv_gl, dtype=np.float32),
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

    def _append_view(raw: bytes, target: int | None = None) -> int:
        nonlocal bin_offset
        padded = _pad4(raw, b"\x00")
        bv: dict = {"buffer": 0, "byteOffset": bin_offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        bin_offset += len(padded)
        return idx

    buffer_views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    images: list[dict] = []
    textures: list[dict] = []
    samplers: list[dict] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    gltf_primitives: list[dict] = []

    total_verts = 0
    total_tris = 0

    for prim in primitives:
        V, N, F, UV = _prepare_primitive_buffers(prim)
        total_verts += int(len(V))
        total_tris += int(len(F))

        bv_pos = _append_view(V.tobytes(), target=34962)
        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": int(len(V)),
            "type": "VEC3",
            "min": [float(x) for x in V.min(axis=0)],
            "max": [float(x) for x in V.max(axis=0)],
        })

        bv_nrm = _append_view(N.tobytes(), target=34962)
        acc_nrm = len(accessors)
        accessors.append({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": int(len(N)),
            "type": "VEC3",
        })

        attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}
        if UV is not None:
            bv_uv = _append_view(UV.tobytes(), target=34962)
            acc_uv = len(accessors)
            accessors.append({
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": int(len(UV)),
                "type": "VEC2",
            })
            attrs["TEXCOORD_0"] = acc_uv

        idx_flat = F.reshape(-1)
        bv_idx = _append_view(idx_flat.tobytes(), target=34963)
        acc_idx = len(accessors)
        accessors.append({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": int(len(idx_flat)),
            "type": "SCALAR",
        })

        pbr: dict = {
            "baseColorFactor": [float(c) for c in prim.base_color_factor],
            "metallicFactor": float(prim.metallic),
            "roughnessFactor": float(prim.roughness),
        }
        if prim.texture_png_bytes and UV is not None:
            bv_img = _append_view(prim.texture_png_bytes, target=None)
            img_idx = len(images)
            images.append({"bufferView": bv_img, "mimeType": "image/png", "name": f"{prim.name}_tex"})
            tex_idx = len(textures)
            textures.append({"sampler": 0, "source": img_idx})
            pbr["baseColorTexture"] = {"index": tex_idx}

        mat_idx = len(materials)
        materials.append({
            "name": f"{prim.name}_mat",
            "pbrMetallicRoughness": pbr,
            "doubleSided": True,
        })
        gltf_primitives.append({
            "attributes": attrs,
            "indices": acc_idx,
            "material": mat_idx,
            "mode": 4,
        })

    bin_blob = b"".join(bin_chunks)
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "avatar-one-sdk"},
        "scene": 0,
        "scenes": [{"name": asset_name, "nodes": [0]}],
        "nodes": [{"name": asset_name, "mesh": 0}],
        "meshes": [{"name": asset_name, "primitives": gltf_primitives}],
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
) -> dict:
    """Export a single 3D mesh (with optional UV + PNG texture) directly to .glb."""
    png_bytes = _encode_png_bytes(texture_path=texture_path, texture_rgb=texture_rgb)
    prim = GlbPrimitive(
        name=name,
        positions=positions,
        triangles=triangles,
        uv=uv,
        normals=normals,
        texture_png_bytes=png_bytes,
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

    neck_joint_pos = (
        P_fk_np[mesh.seg_names.index("neck")] if "neck" in mesh.seg_names else None
    )
    head_joint_pos = (
        P_fk_np[mesh.seg_names.index("head")] if "head" in mesh.seg_names else None
    )

    M_gl = np.diag([-1.0, 1.0, -1.0])

    def _to_gl_frame(pts: np.ndarray, origin_gl: np.ndarray) -> np.ndarray:
        out = (np.asarray(pts, dtype=np.float64) @ M_gl.T).astype(np.float32)
        out -= origin_gl[None, :]
        return out

    V_body_gl_raw = (V_body_sdk @ M_gl.T).astype(np.float32)
    origin_gl = np.array([
        float(V_body_gl_raw[:, 0].mean()),
        float(V_body_gl_raw[:, 1].min()),
        float(V_body_gl_raw[:, 2].mean()),
    ], dtype=np.float32)

    primitives: list[GlbPrimitive] = []
    body_png = _encode_png_bytes(texture_path=texture_path)

    n_b_raw = getattr(mesh, "n_body", None)
    has_embedded_head = (
        n_b_raw is not None
        and 0 < int(n_b_raw) < len(V_body_sdk)
        and len(T_v) > 0
        and bool((T_v.min(axis=1) >= int(n_b_raw)).any())
    )
    if has_embedded_head:
        n_bi = int(n_b_raw)
        mask_b = T_v.max(axis=1) < n_bi
        mask_h = T_v.min(axis=1) >= n_bi
        T_body = T_v[mask_b].astype(np.int32)
        T_uv_body = T_uv[mask_b]
        T_head_local = (T_v[mask_h] - n_bi).astype(np.int32)
        T_uv_head = T_uv[mask_h]
        V_body_only_sdk = V_body_sdk[:n_bi]
    else:
        n_bi = 0
        T_body, T_uv_body = T_v, T_uv
        T_head_local, T_uv_head = T_v[:0], T_uv[:0]
        V_body_only_sdk = V_body_sdk

    if head_npz is not None and pathlib.Path(head_npz).is_file():
        with np.load(str(head_npz), allow_pickle=False) as hz:
            V_head = np.asarray(hz["positions"], dtype=np.float32)
            F_head = np.asarray(hz["triangles"], dtype=np.int32)
            UV_head = np.asarray(hz["uv"], dtype=np.float32) if "uv" in hz else None

        if graft_head:
            from avatar_one.sdk.head.fourier_graft import graft_head_to_body

            # Graft in the SAME coordinate frame (SDK +Z front) BEFORE applying M_gl to both
            graft_res = graft_head_to_body(
                V_body_only_sdk, T_body, V_head, F_head,
                body_uv=T_uv_body, head_uv=UV_head,
                neck_joint_pos=neck_joint_pos,
                head_joint_pos=head_joint_pos,
            )
            primitives.append(GlbPrimitive(
                name="Body",
                positions=_to_gl_frame(graft_res.body_positions, origin_gl),
                triangles=graft_res.body_triangles,
                uv=graft_res.body_uv,
                texture_png_bytes=body_png,
            ))
            primitives.append(GlbPrimitive(
                name="Head",
                positions=_to_gl_frame(graft_res.head_positions, origin_gl),
                triangles=graft_res.head_triangles,
                uv=graft_res.head_uv,
                texture_png_bytes=_encode_png_bytes(texture_path=head_texture_path),
            ))
        else:
            V_body_gl = _to_gl_frame(V_body_only_sdk if has_embedded_head else V_body_sdk, origin_gl)
            V_head_sdk = V_head.astype(np.float64, copy=True)
            if abs(float(V_head_sdk[:, 1].mean())) < 0.5:
                anchor_sdk = (
                    head_joint_pos
                    if head_joint_pos is not None
                    else (neck_joint_pos if neck_joint_pos is not None else np.array([0.0, 1.50, 0.0]))
                )
                V_head_sdk += np.asarray(anchor_sdk, dtype=np.float64)[None, :]
            V_head_gl = _to_gl_frame(V_head_sdk, origin_gl)
            primitives.append(GlbPrimitive(
                name="Body", positions=V_body_gl, triangles=T_body, uv=T_uv_body, texture_png_bytes=body_png,
            ))
            primitives.append(GlbPrimitive(
                name="Head",
                positions=V_head_gl,
                triangles=F_head,
                uv=UV_head,
                texture_png_bytes=_encode_png_bytes(texture_path=head_texture_path),
            ))
    elif has_embedded_head:
        from scipy.spatial import cKDTree

        V_full_gl = V_body_gl_raw - origin_gl[None, :]
        weld_id = np.arange(len(V_full_gl), dtype=np.int32)
        dists, idx_b = cKDTree(V_full_gl[:n_bi]).query(V_full_gl[n_bi:], k=1)
        sm = dists < 5e-4
        if np.any(sm):
            seam_h = n_bi + np.flatnonzero(sm)
            seam_b = idx_b[sm]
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

        primitives.append(GlbPrimitive(
            name="Body",
            positions=V_full_gl[:n_bi],
            triangles=T_body,
            uv=T_uv_body,
            normals=N_welded[:n_bi],
            texture_png_bytes=body_png,
        ))
        primitives.append(GlbPrimitive(
            name="Head",
            positions=V_full_gl[n_bi:],
            triangles=T_head_local,
            uv=T_uv_head,
            normals=N_welded[n_bi:],
            texture_png_bytes=head_png,
        ))
    else:
        V_body_gl = V_body_gl_raw - origin_gl[None, :]
        primitives.append(GlbPrimitive(
            name="Body", positions=V_body_gl, triangles=T_v, uv=T_uv, texture_png_bytes=body_png,
        ))

    return export_primitives_glb(primitives, out_path, asset_name="AvatarOne")
