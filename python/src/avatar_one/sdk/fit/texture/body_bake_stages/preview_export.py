"""Export 3D animovaného UV meshe těla + spline-přišité hlavy do binárního formátu `ITHM` v1 (`export_preview_mesh_bin`)."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import warnings

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import DERIVED_DIR
from avatar_one.sdk.fit.body_shape import sanitize_body_shape as _default_sanitize_body_shape
from avatar_one.sdk.fit.texture.preview_layers import write_head_expression_bin
from avatar_one.sdk.head.hair_layer import (
    export_hair_layer_ithm,
    generate_cranial_hair_ribbons,
    simulate_hair_ftlx_sequence,
)
from avatar_one.sdk.head.ithm import (
    compute_smooth_vertex_normals,
    match_head_skin_to_body as _default_match_skin,
    write_ithm_v1 as _default_write_ithm,
)
from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv as _default_load_rig_uv

from .uv_atlas import _resolve_facade_attr, generate_body_bump_map

_LOG = logging.getLogger(__name__)


def _compute_seam_welded_normals(V_seq: np.ndarray, T_all: np.ndarray, n_body: int) -> tuple[np.ndarray, np.ndarray]:
    """Spočte hladké normály `(T, n_body, 3)` a `(T, N - n_body, 3)` svařené přes shodné vrcholy švu krku (`< 0.5 mm`)."""
    n_all = compute_smooth_vertex_normals(V_seq, T_all, weld_tol=5e-4)
    return n_all[:, :n_body], n_all[:, n_body:]


def _is_custom_head_request(head_bank_dir: pathlib.Path | str | None) -> bool:
    """Rozliší explicitní vlastní hlavu od prázdné / `default_head` banky."""
    if head_bank_dir is None or not str(head_bank_dir).strip():
        return False
    hb = pathlib.Path(head_bank_dir)
    if (hb / "fitted_head.json").is_file():
        return True
    if hb.name == "default_head":
        return False
    try:
        from avatar_one.sdk.head.loader import default_head_bank_dir

        return hb.resolve() != default_head_bank_dir().resolve()
    except Exception:
        return True


def _mesh_vertices(
    mesh, rr: torch.Tensor, rp: torch.Tensor, q: torch.Tensor, H: torch.Tensor,
    bone: torch.Tensor | None = None, girth: torch.Tensor | None = None, swing_twist: bool = True,
) -> torch.Tensor:
    """Volá `mesh.vertices(...)` se swing-twist DQS a bezpečným fallbackem pro mock rigy bez `swing_twist`."""
    try:
        return mesh.vertices(rr, rp, q, H, bone=bone, girth=girth, swing_twist=bool(swing_twist))
    except TypeError:
        return mesh.vertices(rr, rp, q, H, bone=bone, girth=girth)


def _maybe_export_hair_layer(
    hair_style: str | None,
    head_ctx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    out_dir: pathlib.Path,
    fps: float,
    include_normals: bool,
    extra_layer_meta: dict,
) -> None:
    """Volitelně vygeneruje a FTL-XPBD nasimuluje 3D vrstvu kraniálních vlasů (`preview_hair_mesh.bin`)."""
    raw = os.environ.get("AVATAR_ONE_HAIR_STYLE", "") if hair_style is None else str(hair_style)
    style = raw.strip().lower()
    if not style or style in ("none", "off") or head_ctx is None:
        return
    vh_local, fh, head_R_view, head_P_view = head_ctx
    if len(vh_local) < 4 or len(fh) < 1:
        return
    try:
        groom = generate_cranial_hair_ribbons(vh_local, fh, style=style)
        v_hair = simulate_hair_ftlx_sequence(groom, head_R_view, head_P_view, fps=fps)
        hair_bin = out_dir / "preview_hair_mesh.bin"
        export_hair_layer_ithm(v_hair, groom, hair_bin, fps=fps, include_normals=include_normals)
        extra_layer_meta["hair_mesh_bin"] = str(hair_bin.resolve())
        extra_layer_meta["hair_style"] = style
    except Exception as exc:
        _LOG.warning("Failed to export preview_hair_mesh.bin (%s): %s", style, exc)


def export_preview_mesh_bin(
    rig_path: pathlib.Path | str,
    clip: MotionClip,
    out_bin: pathlib.Path | str,
    texture_path: pathlib.Path | str | None = None,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
    M_view: np.ndarray | None = None,
    head_bank_dir: pathlib.Path | str | None = None,
    target_head_to_stature: float | None = None,
    arrays_path: pathlib.Path | str | None = None,
    include_normals: bool = True,
    swing_twist: bool = True,
    hair_style: str | None = None,
) -> dict:
    """Vyexportuje 3D animovaný UV mesh v binárním formátu `ITHM` v1 pro přímý real-time OpenGL render v C++ editoru.

    Binární rozložení (`<4sIIII`, little-endian):
      - header (20 B): magic="ITHM", version=1, n_frames=T, n_verts=Nv, n_tris=Nt
      - F: uint32[Nt, 3] (indexy UV-unikátních vrcholů 0..Nv-1, připraveno pro glDrawElements)
      - UV: float32[Nv, 2] (u v [0,1], v v [0,1] s počátkem vlevo dole; v obrazu y = 1 - v)
      - V: float32[T, Nv, 3] (pozice v +X doprava, +Y nahoru, +Z ke kameře, podlaha Y=0)
      - N: float32[T, Nv, 3] (hladké jednotkové vrcholové normály pro 3-bodové osvětlení)
    """
    torch.set_num_threads(4)
    sanitize_fn = _resolve_facade_attr("sanitize_body_shape", _default_sanitize_body_shape)
    load_rig_fn = _resolve_facade_attr("_load_full_rig_and_uv", _default_load_rig_uv)
    match_skin_fn = _resolve_facade_attr("match_head_skin_to_body", _default_match_skin)
    write_ithm_fn = _resolve_facade_attr("write_ithm_v1", _default_write_ithm)
    bump_fn = _resolve_facade_attr("generate_body_bump_map", generate_body_bump_map)

    bone, girth = sanitize_fn(bone, girth)
    mesh, T_v, T_uv = load_rig_fn(rig_path)
    T = clip.T

    q_t = torch.tensor(clip.q, dtype=torch.float32)
    rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
    rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
    H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
    b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
    g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None

    with torch.no_grad():
        V_all = _mesh_vertices(mesh, rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t, swing_twist=swing_twist).cpu().numpy()
        Rp_all, Pp_all, _ = mesh.k.fk(rr_t, rp_t, q_t, H_t, bone=b_t)
        Rp_np = Rp_all.cpu().numpy()
        Pp_np = Pp_all.cpu().numpy()

    if M_view is None:
        M_view = np.diag([-1.0, 1.0, -1.0])
    V_v = np.einsum("ij,tvj->tvi", M_view, V_all).astype(np.float32)
    center_xz = V_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(V_v[:, :, 1]))
    view_shift = np.array([-center_xz[0], -min_y, -center_xz[1]], dtype=np.float64)
    V_v[:, :, 0] -= center_xz[0]
    V_v[:, :, 2] -= center_xz[1]
    V_v[:, :, 1] -= min_y

    # Čisté topologické přišití hlavy ze `sdk/head` nebo přímé oddělení C2-přišité hlavy u `default_body_rig.npz` (`mesh.n_body`).
    bin_p = pathlib.Path(out_bin)
    ed_dir = bin_p.parent
    extra_layer_meta: dict = {}
    hair_head_ctx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    n_b_raw = getattr(mesh, "n_body", None)
    has_embedded_head = (
        n_b_raw is not None
        and 0 < int(n_b_raw) < V_v.shape[1]
        and len(T_v) > 0
        and bool((T_v.min(axis=1) >= int(n_b_raw)).any())
    )
    if has_embedded_head:
        n_bi = int(n_b_raw)
        mask_b_rig = T_v.max(axis=1) < n_bi
        mask_h_rig = T_v.min(axis=1) >= n_bi
        T_body_rig = T_v[mask_b_rig].astype(np.int32)
        T_uv_body_rig = T_uv[mask_b_rig]
        T_head_rig = (T_v[mask_h_rig] - n_bi).astype(np.int32)
        T_uv_head_rig = T_uv[mask_h_rig]
        V_body_default = V_v[:, :n_bi]
        T_v_default = T_body_rig
        T_uv_default = T_uv_body_rig
    else:
        n_bi = 0
        T_body_rig, T_uv_body_rig = T_v, T_uv
        T_head_rig, T_uv_head_rig = T_v[:0], T_uv[:0]
        V_body_default = V_v
        T_v_default = T_v
        T_uv_default = T_uv

    V_body_export = V_body_default
    T_v_body = T_v_default
    T_uv_body = T_uv_default
    N_body_override: np.ndarray | None = None

    if has_embedded_head and not _is_custom_head_request(head_bank_dir):
        N_body_override, N_head_override = (
            _compute_seam_welded_normals(V_v, T_v, n_bi) if include_normals else (None, None)
        )
        head_tex_use = None
        head_bump_use = None
        bank_id = "default_head"
        try:
            from avatar_one.sdk.head import load_head_pack

            pack_def = load_head_pack(head_bank_dir if (head_bank_dir and str(head_bank_dir).strip()) else None)
            head_tex_use = pack_def.color_png
            head_bump_use = pack_def.bump_png
            bank_id = pack_def.info.id
        except Exception:
            pass
        if head_tex_use is not None and head_tex_use.is_file() and texture_path and pathlib.Path(texture_path).is_file():
            head_tex_use = match_skin_fn(
                head_tex_use, pathlib.Path(texture_path), ed_dir / "head_texture_matched.png", blend=0.55
            )
        head_bin = ed_dir / "preview_head_mesh.bin"
        write_ithm_fn(
            V_v[:, n_bi:],
            T_head_rig,
            T_uv_head_rig,
            head_bin,
            fps=float(clip.fps),
            texture_path=head_tex_use,
            bump_path=head_bump_use,
            N_override=N_head_override,
            include_normals=include_normals,
        )
        extra_layer_meta["head_mesh_bin"] = str(head_bin.resolve())
        try:
            if "head" in mesh.seg_names and hasattr(mesh, "q_rest"):
                h_seg = mesh.seg_names.index("head")
                eye1 = torch.eye(3, dtype=torch.float32)[None]
                z1 = torch.zeros((1, 3), dtype=torch.float32)
                H1 = torch.tensor([float(clip.height)], dtype=torch.float32)
                b1 = b_t[:1] if b_t is not None else None
                g1 = g_t[:1] if g_t is not None else None
                with torch.no_grad():
                    vh_rest = mesh.vertices(eye1, z1, mesh.q_rest[None], H1, bone=b1, girth=g1)[0, n_bi:].cpu().numpy()
                    r0_all_e, p0_all_e, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1, bone=b1)
                r0_h = r0_all_e[0, h_seg].cpu().numpy().astype(np.float64)
                p0_h = p0_all_e[0, h_seg].cpu().numpy().astype(np.float64)
                r_head_view = np.einsum("ij,tjk,lk->til", M_view, Rp_np[:, h_seg].astype(np.float64), r0_h)
                p_head_view = np.einsum("ij,tj->ti", M_view, Pp_np[:, h_seg].astype(np.float64)) + view_shift[None, :]
                hair_head_ctx = (vh_rest.astype(np.float64) - p0_h[None, :], T_head_rig, r_head_view, p_head_view)
            else:
                vh_rest = V_all[0, n_bi:].astype(np.float64)
                r_head_view = np.broadcast_to(np.asarray(M_view, dtype=np.float64)[None], (T, 3, 3))
                hair_head_ctx = (vh_rest, T_head_rig, r_head_view, np.broadcast_to(view_shift[None], (T, 3)))
            expr_bin = ed_dir / "preview_head_expr.bin"
            write_head_expression_bin(vh_rest, T_head_rig, T_uv_head_rig, r_head_view, expr_bin)
            extra_layer_meta["head_expr_bin"] = str(expr_bin.resolve())
        except Exception as exc:
            _LOG.warning("Failed to export preview_head_expr.bin: %s", exc)
        extra_layer_meta["head_bank_id"] = bank_id
        extra_layer_meta["seam_open_edges"] = 0
    elif "head" in mesh.seg_names:
        try:
            from avatar_one.sdk.head import (
                NeckFitParams,
                estimate_head_scale_from_video,
                load_head_pack,
                stitch_head_pack_to_body,
            )

            fit_params = NeckFitParams()
            scale_override_use = 1.0
            neck_y_offset_use = 0.0
            resolved_bank_dir = head_bank_dir
            if head_bank_dir is not None:
                fh_json = pathlib.Path(head_bank_dir) / "fitted_head.json"
                if fh_json.is_file():
                    try:
                        fh_doc = json.loads(fh_json.read_text(encoding="utf-8"))
                        resolved_bank_dir = fh_doc.get("bank_dir") or None
                        scale_override_use = float(fh_doc.get("scale_override", 1.0))
                        neck_y_offset_use = float(fh_doc.get("neck_y_offset_mm", 0.0)) * 1e-3
                        nfd = fh_doc.get("params") or {}
                        fit_params = NeckFitParams(
                            **{k: nfd[k] for k in NeckFitParams.__dataclass_fields__ if k in nfd}
                        )
                    except Exception:
                        pass

            pack = load_head_pack(resolved_bank_dir)
            if scale_override_use == 1.0 and neck_y_offset_use == 0.0:
                nfp_path = ed_dir / "neck_fit_params.json"
                if not nfp_path.is_file():
                    nfp_path = DERIVED_DIR / "editor" / "neck_fit_params.json"
                if nfp_path.is_file():
                    try:
                        nfd = json.loads(nfp_path.read_text(encoding="utf-8"))
                        fit_params = NeckFitParams(
                            **{k: nfd[k] for k in NeckFitParams.__dataclass_fields__ if k in nfd}
                        )
                    except Exception:
                        pass

            h_seg = mesh.seg_names.index("head")
            n_seg = mesh.seg_names.index("neck") if "neck" in mesh.seg_names else h_seg
            eye1 = torch.eye(3, dtype=torch.float32)[None]
            z1 = torch.zeros((1, 3), dtype=torch.float32)
            H1 = torch.tensor([float(clip.height)], dtype=torch.float32)
            b1 = b_t[:1] if b_t is not None else None
            g1 = g_t[:1] if g_t is not None else None
            with torch.no_grad():
                V_rest_full = mesh.vertices(eye1, z1, mesh.q_rest[None], H1, bone=b1, girth=g1)[0].cpu().numpy()
                R_h0_all, P_h0_all, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1, bone=b1)
                R0_all = R_h0_all[0].cpu().numpy().astype(np.float64)
                P0_all = P_h0_all[0].cpu().numpy().astype(np.float64)
                P_h0 = P0_all[h_seg]
                P_n0 = P0_all[n_seg]
            W_rig_full = mesh.W.cpu().numpy().astype(np.float64)

            V_rest_stitch = V_rest_full[:n_bi] if has_embedded_head else V_rest_full
            W_rig_stitch = W_rig_full[:n_bi] if has_embedded_head else W_rig_full
            T_v_stitch = T_body_rig if has_embedded_head else T_v
            T_uv_stitch = T_uv_body_rig if has_embedded_head else T_uv

            head_scale_rep = None
            if arrays_path is not None and abs(scale_override_use - 1.0) < 1e-4:
                try:
                    head_scale_rep = estimate_head_scale_from_video(
                        pack,
                        arrays_path,
                        body_rest_positions=V_rest_stitch,
                        neck_joint_pos=P_n0,
                        head_joint_pos=P_h0,
                        stature_m=float(clip.height),
                    )
                    if head_scale_rep.scale_volume_prior > 1e-4:
                        scale_override_use = float(head_scale_rep.scale_final / head_scale_rep.scale_volume_prior)
                except Exception:
                    head_scale_rep = None

            st = stitch_head_pack_to_body(
                V_rest_stitch,
                T_v_stitch,
                T_uv_stitch,
                pack,
                neck_joint_pos=P_n0,
                head_joint_pos=P_h0,
                body_skin_weights=W_rig_stitch,
                head_bone_index=h_seg,
                target_head_to_stature=None if head_scale_rep is not None else target_head_to_stature,
                scale_override=scale_override_use,
                neck_y_offset_m=neck_y_offset_use,
                fit_params=fit_params,
            )
            att = st.attached

            def _to_view(v_w: np.ndarray) -> np.ndarray:
                v_v = np.einsum("ij,tnj->tni", M_view, v_w).astype(np.float32)
                v_v[:, :, 0] -= center_xz[0]
                v_v[:, :, 2] -= center_xz[1]
                v_v[:, :, 1] -= min_y
                return v_v

            Rt_all = Rp_np.astype(np.float64)
            Pt_all = Pp_np.astype(np.float64)
            M_R = np.einsum("tbij,bkj->tbik", Rt_all, R0_all)
            M_t = Pt_all - np.einsum("tbij,bj->tbi", M_R, P0_all)

            V_att = att.V.astype(np.float64)
            W_att = att.W.astype(np.float64)
            N_tot = len(V_att)
            V_welded_w = np.zeros((T, N_tot, 3), dtype=np.float64)
            for bi in range(W_att.shape[1]):
                wb = W_att[:, bi]
                idx_b = np.flatnonzero(wb > 1e-6)
                if len(idx_b) == 0:
                    continue
                vb_t = np.einsum("tij,nj->tni", M_R[:, bi], V_att[idx_b]) + M_t[:, bi, None, :]
                V_welded_w[:, idx_b, :] += wb[None, idx_b, None] * vb_t

            V_body_export = _to_view(V_welded_w)
            m_body = att.part != 2
            m_head = att.part == 2
            T_v_body = att.T[m_body].astype(np.int32)
            T_v_head = att.T[m_head].astype(np.int32)
            if st.all_uv is not None and len(st.all_uv) == len(att.T):
                T_uv_body = st.all_uv[m_body]
                T_uv_head = st.all_uv[m_head]
            else:
                T_uv_body = np.concatenate([st.body_uv_cut, st.band_uv], axis=0)
                T_uv_head = st.head_uv_cut

            N_welded = (
                compute_smooth_vertex_normals(V_body_export, att.T.astype(np.int32), weld_tol=0.0)
                if include_normals else None
            )
            N_body_override = N_welded
            N_head_override = N_welded

            head_tex_use = pack.color_png
            if head_tex_use is not None and head_tex_use.is_file() and texture_path and pathlib.Path(texture_path).is_file():
                head_tex_use = match_skin_fn(
                    head_tex_use, pathlib.Path(texture_path), ed_dir / "head_texture_matched.png", blend=0.55
                )
            head_bump_use = pack.bump_png

            head_bin = ed_dir / "preview_head.bin"
            write_ithm_fn(
                V_body_export,
                T_v_head,
                T_uv_head,
                head_bin,
                fps=float(clip.fps),
                texture_path=head_tex_use,
                bump_path=head_bump_use,
                N_override=N_head_override,
                include_normals=include_normals,
            )
            extra_layer_meta["head_mesh_bin"] = str(head_bin.resolve())
            if len(T_v_head) > 0:
                used_hv, inv_hv = np.unique(T_v_head.reshape(-1), return_inverse=True)
                fh_compact = inv_hv.reshape(-1, 3).astype(np.int32)
                vh_rest_st = att.V[used_hv].astype(np.float64)
                r_head_view_st = np.einsum("ij,tjk->tik", M_view, M_R[:, h_seg])
                p_head_view_st = np.einsum("ij,tj->ti", M_view, Pt_all[:, h_seg]) + view_shift[None, :]
                hair_head_ctx = (vh_rest_st - P0_all[h_seg][None, :], fh_compact, r_head_view_st, p_head_view_st)
                expr_bin = ed_dir / "preview_head_expr.bin"
                write_head_expression_bin(vh_rest_st, fh_compact, T_uv_head, r_head_view_st, expr_bin)
                extra_layer_meta["head_expr_bin"] = str(expr_bin.resolve())
            extra_layer_meta["head_bank_id"] = pack.info.id
            extra_layer_meta["head_scale"] = st.report.scale_applied
            extra_layer_meta["head_height_to_stature"] = st.report.head_height_to_stature
            extra_layer_meta["seam_open_edges"] = st.seam_open_edges
            extra_layer_meta["seam_dihedral_mean_deg"] = st.seam_dihedral_mean_deg
            extra_layer_meta["seam_dihedral_max_deg"] = st.seam_dihedral_max_deg
        except Exception as exc:
            msg = (
                f"Spline HeadPack stitching failed in export_preview_mesh_bin "
                f"({type(exc).__name__}: {exc}); falling back to body-only mesh."
            )
            _LOG.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            V_body_export = V_body_default
            T_v_body = T_v_default
            T_uv_body = T_uv_default
            N_body_override = None
            extra_layer_meta = {}
            hair_head_ctx = None

    _maybe_export_hair_layer(hair_style, hair_head_ctx, ed_dir, float(clip.fps), include_normals, extra_layer_meta)

    tex_resolved = str(pathlib.Path(texture_path).resolve()) if texture_path else ""
    bump_resolved = ""
    if texture_path and pathlib.Path(texture_path).is_file():
        tp = pathlib.Path(texture_path)
        bp = tp.with_name(tp.stem + "_bump.png")
        if not bp.is_file():
            tbgr = cv2.imread(str(tp), cv2.IMREAD_COLOR)
            if tbgr is not None:
                cv2.imwrite(str(bp), bump_fn(tbgr))
        if bp.is_file():
            bump_resolved = str(bp.resolve())

    return write_ithm_fn(
        V_body_export,
        T_v_body,
        T_uv_body,
        bin_p,
        fps=float(clip.fps),
        texture_path=tex_resolved,
        bump_path=bump_resolved,
        extra_meta=extra_layer_meta,
        N_override=N_body_override,
        include_normals=include_normals,
    )
