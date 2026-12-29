"""Typovaná služba L5 pro topologické přišití hlavy na tělo (`avatar-fit-head-editor` / `fit-head-stitch`)."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow.project import sanitize_avatar_id
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path


@dataclass(frozen=True)
class FitHeadStitchConfig:
    """Konfigurace přišití `HeadPack` na rest-pose tělo (`default_body_rig.npz` / `base_rig.npz`)."""

    bank_dir: pathlib.Path | str | None = None
    out_dir: pathlib.Path | str | None = None
    params_json: pathlib.Path | str | None = None
    scale_override: float = 1.0
    neck_y_offset_mm: float = 0.0
    save_fitted: str = ""
    body_source: str = "auto"  # "auto" | "final" | "base"
    repo: pathlib.Path = REPO_ROOT


def _find_body_texture(repo: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path | None:
    for cand in (
        repo / "data" / "derived" / "editor" / "body_texture_uv.png",
        out_dir / "body_texture_uv.png",
    ):
        if cand.is_file():
            return cand
    return None


def _write_static_final_body(repo: pathlib.Path, out_dir: pathlib.Path, t0: float) -> dict[str, Any]:
    """Rychlá kopie předpočítaného finálního těla (pouze bez vlastních `--bank-dir` / `--params-json`)."""
    import torch
    from avatar_one.sdk.core.body_assets import find_final_body_meshes, find_final_body_rig
    from avatar_one.sdk.body.mesh import Mesh

    rig_p = find_final_body_rig()
    meshes = find_final_body_meshes()
    if rig_p is None or meshes is None:
        raise FileNotFoundError("Finální tělo (default_body_rig.npz + default_body.bin) nenalezeno.")
    body_src, head_src = meshes
    body_bin = out_dir / "head_fit_body.bin"
    head_bin = out_dir / "head_fit_head.bin"
    shutil.copyfile(body_src, body_bin)
    if head_src is not None:
        shutil.copyfile(head_src, head_bin)

    meta_src = body_src.with_suffix(".json")
    meta = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src.is_file() else {"format": "ithaca-mesh/1"}
    tex = _find_body_texture(repo, out_dir)
    meta.update({
        "mesh_bin": str(body_bin.resolve()),
        "head_mesh_bin": str(head_bin.resolve()),
        "body_source": "final",
        "source_rig": str(rig_p.resolve()),
    })
    if tex is not None:
        meta["texture_file"] = meta["texture_path"] = str(tex.resolve())
        bump = tex.with_name(tex.stem + "_bump.png")
        if bump.is_file():
            meta["bump_texture_path"] = str(bump.resolve())
    with np.load(rig_p, allow_pickle=False) as d:
        n_body = int(d["n_body"]) if "n_body" in d.files else len(d["V"])
        n_v_all, n_t_all = int(len(d["V"])), int(len(d["T"]))
        meta["n_verts"] = n_body
        meta["n_tris"] = int(np.sum(np.asarray(d["T"]).max(axis=1) < n_body))
    (out_dir / "head_fit_body.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if head_src is not None:
        hmeta_src = head_src.with_suffix(".json")
        hmeta = json.loads(hmeta_src.read_text(encoding="utf-8")) if hmeta_src.is_file() else {"format": "ithaca-mesh/1"}
        hmeta["mesh_bin"] = str(head_bin.resolve())
        for k in ("texture_file", "texture_path", "bump_texture_path"):
            if k in hmeta and not pathlib.Path(str(hmeta[k])).is_file():
                hmeta.pop(k)
        (out_dir / "head_fit_head.json").write_text(json.dumps(hmeta, indent=2), encoding="utf-8")

    mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
    eye1, z1, H1 = torch.eye(3)[None], torch.zeros((1, 3)), torch.tensor([float(mesh.h0)])
    with torch.no_grad():
        _, P0, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1)
    P_n = P0[0, mesh.seg_names.index("neck")].cpu().numpy()
    P_h = P0[0, mesh.seg_names.index("head")].cpu().numpy()
    axis = P_h - P_n
    axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
    metrics: dict[str, Any] = {
        "body_source": "final",
        "source_rig": str(rig_p.resolve()),
        "bank_id": "default_head",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "n_verts": n_v_all,
        "n_tris": n_t_all,
        "neck_y_m": round(float(P_n[1]), 4),
        "neck_origin": [round(float(x), 5) for x in P_n],
        "neck_axis": [round(float(x), 5) for x in axis],
        "seam_open_edges": 0,
    }
    (out_dir / "head_fit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_fit_head_stitch(cfg: FitHeadStitchConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Přišije vybranou banku hlavy na tělovou část `default_body_rig.npz` (fallback `base_rig.npz`) a zapíše ITHM v1."""
    import torch
    from avatar_one.sdk.core.body_assets import find_base_rig, find_final_body_meshes, find_final_body_rig
    from avatar_one.sdk.head.ithm import match_head_skin_to_body, write_ithm_v1
    from avatar_one.sdk.head.loader import default_head_bank_dir, load_head_pack
    from avatar_one.sdk.head.meridian_fairing import NeckFitParams
    from avatar_one.sdk.head.pack_graft import stitch_head_pack_to_body
    from avatar_one.sdk.head.rig_uv import load_full_rig_and_uv

    c = dataclasses.replace(cfg or FitHeadStitchConfig(), **overrides) if overrides else (cfg or FitHeadStitchConfig())
    t0 = time.perf_counter()
    repo = pathlib.Path(c.repo)
    explicit_out = _opt_path(c.out_dir)
    out_dir = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "head_fit_editor")
    out_dir.mkdir(parents=True, exist_ok=True)

    explicit_bank = _opt_path(c.bank_dir)
    explicit_params = _opt_path(c.params_json)
    save_raw = str(c.save_fitted or "").strip()
    has_custom_req = (
        explicit_bank is not None
        or explicit_params is not None
        or bool(save_raw)
        or abs(float(c.scale_override) - 1.0) > 1e-4
        or abs(float(c.neck_y_offset_mm)) > 1e-4
    )

    if c.body_source != "base" and not has_custom_req:
        if find_final_body_meshes() is not None:
            metrics = _write_static_final_body(repo, out_dir, t0)
            print(json.dumps(metrics), file=sys.stdout, flush=True)
            return ServiceResult(exit_code=0, stage="head.stitch.done", detail="final_static", out_path=out_dir, metrics=metrics)
        if c.body_source == "final":
            raise FileNotFoundError("--body-source final: finální tělo nenalezeno.")

    params = NeckFitParams()
    if explicit_params is not None and explicit_params.is_file():
        d = json.loads(explicit_params.read_text(encoding="utf-8"))
        fields = {k: d[k] for k in NeckFitParams.__dataclass_fields__ if k in d}
        if "normal_iters" in fields:
            fields["normal_iters"] = int(fields["normal_iters"])
        params = NeckFitParams(**fields)

    bank_dir = explicit_bank if explicit_bank is not None else default_head_bank_dir(repo)
    if (bank_dir / "fitted_head.json").is_file():
        fh = json.loads((bank_dir / "fitted_head.json").read_text(encoding="utf-8"))
        if fh.get("bank_dir"):
            bank_dir = pathlib.Path(fh["bank_dir"])

    if c.body_source == "base":
        rig_p = find_base_rig()
        body_src_tag = "base"
    elif c.body_source == "final":
        rig_p = find_final_body_rig()
        body_src_tag = "final"
    else:
        rig_p = find_final_body_rig()
        body_src_tag = "final" if rig_p is not None else "base"
        if rig_p is None:
            rig_p = find_base_rig()
    if rig_p is None:
        raise FileNotFoundError("Nenalezen rig těla (default_body_rig.npz ani base_rig.npz).")

    try:
        n_thr = max(1, min(int(os.environ.get("ITHACA_THREADS", "4") or 4), 16))
    except ValueError:
        n_thr = 4
    torch.set_num_threads(n_thr)

    mesh, T_v, T_uv = load_full_rig_and_uv(rig_p, body_only=True)
    h_seg = mesh.seg_names.index("head")
    n_seg = mesh.seg_names.index("neck")
    eye1, z1, H1 = torch.eye(3)[None], torch.zeros((1, 3)), torch.tensor([float(mesh.h0)])
    with torch.no_grad():
        V_rest_full = mesh.vertices(eye1, z1, mesh.q_rest[None], H1)[0].cpu().numpy().astype(np.float64)
        _, P0, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1)
        P_n0 = P0[0, n_seg].cpu().numpy().astype(np.float64)
        P_h0 = P0[0, h_seg].cpu().numpy().astype(np.float64)
    W_full = mesh.W.cpu().numpy().astype(np.float64)
    n_bi = int(mesh.n_body) if (getattr(mesh, "n_body", None) is not None and 0 < int(mesh.n_body) <= len(V_rest_full)) else len(V_rest_full)
    V_rest = V_rest_full[:n_bi]
    W_rig = W_full[:n_bi]

    pack = load_head_pack(bank_dir, repo_root=repo)
    st = stitch_head_pack_to_body(
        V_rest,
        T_v.astype(np.int64),
        T_uv.astype(np.float32),
        pack,
        neck_joint_pos=P_n0,
        head_joint_pos=P_h0,
        body_skin_weights=W_rig,
        head_bone_index=h_seg,
        scale_override=float(c.scale_override),
        neck_y_offset_m=float(c.neck_y_offset_mm) * 1e-3,
        fit_params=params,
    )
    att = st.attached

    V_w = att.V.astype(np.float32)
    V_view = V_w.copy()
    V_view[:, 0] -= float(np.median(V_view[:, 0]))
    V_view[:, 2] -= float(np.median(V_view[:, 2]))
    V_view[:, 1] -= float(V_view[:, 1].min())
    V_seq = V_view[None, :, :]

    T_all = att.T.astype(np.int32)
    wi0, wi1, wi2 = T_all[:, 0], T_all[:, 1], T_all[:, 2]
    fn = np.cross(V_view[wi1] - V_view[wi0], V_view[wi2] - V_view[wi0])
    fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
    N_welded = np.zeros_like(V_view, dtype=np.float32)
    np.add.at(N_welded, wi0, fn)
    np.add.at(N_welded, wi1, fn)
    np.add.at(N_welded, wi2, fn)
    N_welded /= np.maximum(np.linalg.norm(N_welded, axis=-1, keepdims=True), 1e-8)
    N_seq = N_welded[None, :, :]

    m_body = att.part != 2
    m_head = att.part == 2
    T_body = att.T[m_body].astype(np.int32)
    T_head = att.T[m_head].astype(np.int32)
    all_uv = st.all_uv if st.all_uv is not None else np.concatenate([st.body_uv_cut, st.head_uv_cut, st.band_uv], axis=0)

    body_tex = _find_body_texture(repo, out_dir)
    body_bump = body_tex.with_name(body_tex.stem + "_bump.png") if body_tex else None
    head_tex = pack.color_png
    if head_tex is not None and head_tex.is_file() and body_tex is not None and body_tex.is_file():
        head_tex = match_head_skin_to_body(head_tex, body_tex, out_dir / "head_fit_texture_matched.png", blend=0.55)

    body_bin = out_dir / "head_fit_body.bin"
    head_bin = out_dir / "head_fit_head.bin"
    write_ithm_v1(V_seq, T_head, all_uv[m_head], head_bin, fps=30.0, texture_path=head_tex, bump_path=pack.bump_png, N_override=N_seq)
    write_ithm_v1(
        V_seq, T_body, all_uv[m_body], body_bin, fps=30.0,
        texture_path=body_tex, bump_path=body_bump if (body_bump and body_bump.is_file()) else None,
        extra_meta={"head_mesh_bin": str(head_bin.resolve()), "head_bank_id": pack.info.id, "body_source": body_src_tag},
        N_override=N_seq,
    )

    mer = att.info.get("meridian_spline", {}) or {}
    nf = mer.get("normal_fairing", {}) or {}
    neck_origin_view = [
        round(float(st.frame.o[0] - float(np.median(V_w[:, 0]))), 5),
        round(float(st.frame.o[1] - float(V_w[:, 1].min())), 5),
        round(float(st.frame.o[2] - float(np.median(V_w[:, 2]))), 5),
    ]
    metrics = {
        "body_source": body_src_tag,
        "source_rig": str(rig_p.resolve()),
        "bank_id": pack.info.id,
        "bank_dir": str(bank_dir.resolve()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "n_verts": int(len(V_view)),
        "n_tris": int(len(T_all)),
        "neck_y_m": round(neck_origin_view[1], 4),
        "neck_origin": neck_origin_view,
        "neck_axis": [round(float(x), 5) for x in st.frame.a],
        "remeshed_dense": bool(mer.get("remeshed_dense", False)),
        "seam_open_edges": int(st.seam_open_edges),
        "seam_dihedral_mean_deg": float(st.seam_dihedral_mean_deg),
        "seam_dihedral_max_deg": float(st.seam_dihedral_max_deg),
        "head_scale": float(st.report.scale_applied),
        "head_height_to_stature": float(st.report.head_height_to_stature),
        "neck_dev_mean_mm": float(mer.get("neck_dev_mean_mm", 0.0)),
        "neck_curv_p95_before": float(mer.get("neck_curv_p95_before", 0.0)),
        "neck_curv_p95_after": float(mer.get("neck_curv_p95_after", 0.0)),
        "normal_diff_mean_before": float(nf.get("normal_diff_mean_deg_before", 0.0)),
        "normal_diff_mean_after": float(nf.get("normal_diff_mean_deg_after", 0.0)),
        "normal_diff_p95_before": float(nf.get("normal_diff_p95_deg_before", 0.0)),
        "normal_diff_p95_after": float(nf.get("normal_diff_p95_deg_after", 0.0)),
    }

    if save_raw:
        fid = sanitize_avatar_id(save_raw)
        fitted_root = (repo / "data" / "derived" / "fitted_heads").resolve()
        fdir = (fitted_root / fid).resolve()
        if not fdir.is_relative_to(fitted_root):
            raise ValueError(f"Neplatný identifikátor uložené hlavy: {save_raw!r}")
        fdir.mkdir(parents=True, exist_ok=True)
        fitted_doc = {
            "format": "avatar-one-fitted-head/1",
            "id": fid,
            "name": pack.info.name,
            "bank_dir": str(bank_dir.resolve()),
            "scale_override": float(c.scale_override),
            "neck_y_offset_mm": float(c.neck_y_offset_mm),
            "params": params.__dict__,
            "metrics": metrics,
        }
        (fdir / "fitted_head.json").write_text(json.dumps(fitted_doc, indent=2), encoding="utf-8")
        metrics["saved_fitted_path"] = str((fdir / "fitted_head.json").resolve())

    (out_dir / "head_fit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), file=sys.stdout, flush=True)
    detail = f"head stitch hotov: bank={pack.info.id}, open_edges={st.seam_open_edges}, dih={st.seam_dihedral_mean_deg:.1f}°"
    return ServiceResult(exit_code=0, stage="head.stitch.done", detail=detail, out_path=out_dir, metrics=metrics)
