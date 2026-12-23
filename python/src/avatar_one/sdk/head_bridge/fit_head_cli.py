"""CLI runner pro nativní C++ `avatar-fit-head-editor` (`./run-gui-head.sh`).

Načte rest-pose tělo (`base_rig.npz`) a vybranou banku hlavy (`HEAD-IMPORTER.md`),
provede spline + husté přesíťování + normal-guided přišití krku a vyexportuje
60fps OpenGL binární meshe (`head_fit_body.bin` + `head_fit_head.bin`) i metriky švu.
S parametrem `--save-fitted <id>` uloží hotový balíček do `data/derived/fitted_heads/<id>/fitted_head.json`,
který hlavní editor (`./run-gui.sh`) jedním klikem připojuje.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from avatar_one.sdk.core.paths import REPO_ROOT

from avatar_one.sdk.head.loader import default_head_bank_dir, load_head_pack
from avatar_one.sdk.head.meridian_fairing import NeckFitParams
from avatar_one.sdk.head.pack_graft import stitch_head_pack_to_body


def _find_base_rig() -> pathlib.Path:
    from avatar_one.sdk.body.assets import find_base_rig

    p = find_base_rig()
    if p is None:
        raise FileNotFoundError("Nenalezen base_rig.npz (data/derived/avatar/_base/ nebo AVATAR_ONE_BASE_RIG).")
    return p


def _write_final_body(out_dir: pathlib.Path, t0: float) -> int:
    """Zapíše do editoru finální anatomické tělo místo přešití hlavy na původní `base_rig`.

    Finální tělo už hlavu obsahuje (přišitá + zkrácený krk + nové nohy a ruce), proto se nepřepisuje
    starým tělem. Parametry krku se v tomto režimu neuplatňují (`--body-source base` pro původní chování).
    """
    import shutil

    import torch
    from avatar_one.sdk.body.assets import find_final_body_meshes, find_final_body_rig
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
    tex = _find_body_texture(out_dir)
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
    d = np.load(rig_p, allow_pickle=False)
    n_body = int(d["n_body"]) if "n_body" in d.files else len(d["V"])
    meta["n_verts"], meta["n_tris"] = n_body, int(np.sum(np.asarray(d["T"]).max(axis=1) < n_body))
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
    eye1, z1 = torch.eye(3)[None], torch.zeros((1, 3))
    H1 = torch.tensor([float(mesh.h0)])
    with torch.no_grad():
        _, P0, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1)
    P_n = P0[0, mesh.seg_names.index("neck")].cpu().numpy()
    P_h = P0[0, mesh.seg_names.index("head")].cpu().numpy()
    axis = P_h - P_n
    axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
    metrics = {
        "body_source": "final",
        "source_rig": str(rig_p.resolve()),
        "bank_id": "default_head",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "n_verts": int(len(d["V"])),
        "n_tris": int(len(d["T"])),
        "neck_y_m": round(float(P_n[1]), 4),
        "neck_origin": [round(float(x), 5) for x in P_n],
        "neck_axis": [round(float(x), 5) for x in axis],
        "seam_open_edges": 0,
        "note": "Finální anatomické tělo; parametry krku se neuplatňují (pro přešití hlavy --body-source base).",
    }
    (out_dir / "head_fit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)
    return 0


def _find_body_texture(out_dir: pathlib.Path) -> pathlib.Path | None:
    for cand in (
        REPO_ROOT / "data" / "derived" / "editor" / "body_texture_uv.png",
        out_dir / "body_texture_uv.png",
    ):
        if cand.is_file():
            return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit head bank onto body rest mesh for avatar-fit-head-editor")
    ap.add_argument("--bank-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data" / "derived" / "head_fit_editor"))
    ap.add_argument("--params-json", type=str, default="")
    ap.add_argument("--scale-override", type=float, default=1.0)
    ap.add_argument("--neck-y-offset-mm", type=float, default=0.0)
    ap.add_argument("--save-fitted", type=str, default="")
    ap.add_argument(
        "--body-source", choices=("auto", "final", "base"), default="auto",
        help="auto/final = finální anatomické tělo (pokud existuje), base = přišití hlavy na původní base_rig",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.body_source != "base" and not args.save_fitted:
        from avatar_one.sdk.body.assets import find_final_body_meshes

        if find_final_body_meshes() is not None:
            return _write_final_body(out_dir, t0)
        if args.body_source == "final":
            raise FileNotFoundError("--body-source final: finální tělo nenalezeno.")

    params = NeckFitParams()
    if args.params_json and pathlib.Path(args.params_json).is_file():
        d = json.loads(pathlib.Path(args.params_json).read_text(encoding="utf-8"))
        fields = {k: d[k] for k in NeckFitParams.__dataclass_fields__ if k in d}
        if "normal_iters" in fields:
            fields["normal_iters"] = int(fields["normal_iters"])
        params = NeckFitParams(**fields)

    bank_dir = pathlib.Path(args.bank_dir) if args.bank_dir else default_head_bank_dir(REPO_ROOT)
    # Podpora i předání adresáře s `fitted_head.json`
    if (bank_dir / "fitted_head.json").is_file():
        fh = json.loads((bank_dir / "fitted_head.json").read_text(encoding="utf-8"))
        if fh.get("bank_dir"):
            bank_dir = pathlib.Path(fh["bank_dir"])

    import torch
    from avatar_one.sdk.head.ithm import match_head_skin_to_body, write_ithm_v1
    from avatar_one.sdk.head.rig_uv import _load_full_rig_and_uv

    rig_p = _find_base_rig()
    mesh, T_v, T_uv = _load_full_rig_and_uv(rig_p)
    h_seg = mesh.seg_names.index("head")
    n_seg = mesh.seg_names.index("neck")
    eye1, z1, H1 = torch.eye(3)[None], torch.zeros((1, 3)), torch.tensor([1.70])
    with torch.no_grad():
        V_rest = mesh.vertices(eye1, z1, mesh.q_rest[None], H1)[0].cpu().numpy().astype(np.float64)
        _, P0, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1)
        P_n0 = P0[0, n_seg].cpu().numpy().astype(np.float64)
        P_h0 = P0[0, h_seg].cpu().numpy().astype(np.float64)
    W_rig = mesh.W.cpu().numpy().astype(np.float64)

    pack = load_head_pack(bank_dir, repo_root=REPO_ROOT)
    st = stitch_head_pack_to_body(
        V_rest,
        T_v.astype(np.int64),
        T_uv.astype(np.float32),
        pack,
        neck_joint_pos=P_n0,
        head_joint_pos=P_h0,
        body_skin_weights=W_rig,
        head_bone_index=h_seg,
        scale_override=float(args.scale_override),
        neck_y_offset_m=float(args.neck_y_offset_mm) * 1e-3,
        fit_params=params,
    )
    att = st.attached

    # Převod do 3D pohledového rámu (+X doprava, +Y nahoru, +Z ke kameře, podlaha Y=0)
    V_w = att.V.astype(np.float32)
    V_view = V_w.copy()
    V_view[:, 0] -= float(np.median(V_view[:, 0]))
    V_view[:, 2] -= float(np.median(V_view[:, 2]))
    V_view[:, 1] -= float(V_view[:, 1].min())
    V_seq = V_view[None, :, :]  # (1, Nv, 3)

    # Svařené hladké normály přes celou topologii att.T -> nulový šev stínování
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
    UV_body = all_uv[m_body]
    UV_head = all_uv[m_head]

    body_tex = _find_body_texture(out_dir)
    body_bump = body_tex.with_name(body_tex.stem + "_bump.png") if body_tex else None
    head_tex = pack.color_png
    if head_tex is not None and head_tex.is_file() and body_tex is not None and body_tex.is_file():
        head_tex = match_head_skin_to_body(head_tex, body_tex, out_dir / "head_fit_texture_matched.png", blend=0.55)

    body_bin = out_dir / "head_fit_body.bin"
    head_bin = out_dir / "head_fit_head.bin"
    write_ithm_v1(V_seq, T_head, UV_head, head_bin, fps=30.0, texture_path=head_tex, bump_path=pack.bump_png, N_override=N_seq)
    write_ithm_v1(
        V_seq, T_body, UV_body, body_bin, fps=30.0,
        texture_path=body_tex, bump_path=body_bump if (body_bump and body_bump.is_file()) else None,
        extra_meta={"head_mesh_bin": str(head_bin.resolve()), "head_bank_id": pack.info.id},
        N_override=N_seq,
    )

    mer = att.info.get("meridian_spline", {}) or {}
    nf = mer.get("normal_fairing", {}) or {}
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    neck_origin_view = [
        round(float(st.frame.o[0] - float(np.median(V_w[:, 0]))), 5),
        round(float(st.frame.o[1] - float(V_w[:, 1].min())), 5),
        round(float(st.frame.o[2] - float(np.median(V_w[:, 2]))), 5),
    ]
    neck_axis_view = [round(float(x), 5) for x in st.frame.a]
    metrics = {
        "bank_id": pack.info.id,
        "bank_dir": str(bank_dir.resolve()),
        "elapsed_ms": dt_ms,
        "n_verts": int(len(V_view)),
        "n_tris": int(len(T_all)),
        "neck_y_m": round(neck_origin_view[1], 4),
        "neck_origin": neck_origin_view,
        "neck_axis": neck_axis_view,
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
    (out_dir / "head_fit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.save_fitted:
        fid = str(args.save_fitted).strip()
        fdir = REPO_ROOT / "data" / "derived" / "fitted_heads" / fid
        fdir.mkdir(parents=True, exist_ok=True)
        fitted_doc = {
            "format": "avatar-one-fitted-head/1",
            "id": fid,
            "name": pack.info.name,
            "bank_dir": str(bank_dir.resolve()),
            "scale_override": float(args.scale_override),
            "neck_y_offset_mm": float(args.neck_y_offset_mm),
            "params": params.__dict__,
            "metrics": metrics,
        }
        (fdir / "fitted_head.json").write_text(json.dumps(fitted_doc, indent=2), encoding="utf-8")
        metrics["saved_fitted_path"] = str((fdir / "fitted_head.json").resolve())

    print(json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
