"""Unit & AST layer tests for Phase 4 `avatar_one.sdk.head` (L1), backward-compat shims, and broken `fit.texture` cycles."""

from __future__ import annotations

import ast
import pathlib
import struct

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"


def _imported_modules(py_file: pathlib.Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    rel_parts = list(py_file.relative_to(PKG_ROOT.parent).with_suffix("").parts)
    pkg_parts = rel_parts[:-1]
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                if node.module:
                    mods.append(".".join([*base, node.module]))
                else:
                    for alias in node.names:
                        mods.append(".".join([*base, alias.name]))
            elif node.module:
                mods.append(node.module)
    return mods


def _matches_prefix(mod: str, prefixes: tuple[str, ...]) -> bool:
    return any(mod == pfx or mod.startswith(pfx + ".") for pfx in prefixes)


def test_head_l1_zero_upward_or_sideways_imports() -> None:
    """`sdk/head/` (L1) smí z `avatar_one` importovat POUZE `sdk.head`, `sdk.core` a `sdk.body`."""
    head_dir = PKG_ROOT / "sdk" / "head"
    assert head_dir.is_dir()
    allowed_internal = (
        "avatar_one.sdk.head",
        "avatar_one.sdk.core",
        "avatar_one.sdk.body",
    )
    violations: list[str] = []
    for fp in sorted(head_dir.rglob("*.py")):
        rel = fp.relative_to(PKG_ROOT).as_posix()
        for mod in _imported_modules(fp):
            if mod.startswith("avatar_one") and not _matches_prefix(mod, allowed_internal):
                violations.append(f"{rel} -> {mod}")
    assert not violations, f"Nepovolené importy v L1 sdk/head: {violations}"


def test_zero_cycles_between_fit_texture_fit_head_and_head_bridge() -> None:
    """Ověří nulové křížové importy mezi `sdk/fit/texture`, `sdk/fit/head` a `sdk/head_bridge`."""
    rules: list[tuple[pathlib.Path, tuple[str, ...]]] = [
        (
            PKG_ROOT / "sdk" / "fit" / "texture",
            (
                "avatar_one.sdk.fit.head",
                "avatar_one.sdk.head_bridge",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "fit" / "head",
            (
                "avatar_one.sdk.fit.texture",
                "avatar_one.sdk.head_bridge",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "head_bridge",
            (
                "avatar_one.sdk.fit.texture",
                "avatar_one.sdk.fit.head",
                "avatar_one.sdk.nn",
            ),
        ),
    ]
    violations: list[str] = []
    for folder, forbidden in rules:
        for fp in sorted(folder.rglob("*.py")):
            rel = fp.relative_to(PKG_ROOT).as_posix()
            for mod in _imported_modules(fp):
                if _matches_prefix(mod, forbidden):
                    violations.append(f"{rel} -> {mod}")
    assert not violations, f"Nalezeny zakázané křížové importy: {violations}"


def test_head_layer_and_shim_line_limits() -> None:
    """Všechny soubory v `sdk/head/` <= 550 řádků (`fourier_graft.py` <= 350) a všechny shimy <= 60 řádků."""
    head_dir = PKG_ROOT / "sdk" / "head"
    for fp in sorted(head_dir.glob("*.py")):
        n = len(fp.read_text(encoding="utf-8").splitlines())
        limit = 350 if fp.name == "fourier_graft.py" else 550
        assert n <= limit, f"{fp.name} má {n} řádků (limit {limit})"

    shim_files = [
        PKG_ROOT / "sdk" / "head_bridge" / "contract.py",
        PKG_ROOT / "sdk" / "head_bridge" / "loader.py",
        PKG_ROOT / "sdk" / "head_bridge" / "scale_fit.py",
        PKG_ROOT / "sdk" / "head_bridge" / "graft.py",
        PKG_ROOT / "sdk" / "head_bridge" / "spline_stitch.py",
        PKG_ROOT / "sdk" / "fit" / "head" / "basis.py",
        PKG_ROOT / "sdk" / "fit" / "head" / "expression.py",
        PKG_ROOT / "sdk" / "fit" / "head" / "graft.py",
        PKG_ROOT / "sdk" / "fit" / "texture" / "direct_bake.py",
    ]
    for fp in shim_files:
        n = len(fp.read_text(encoding="utf-8").splitlines())
        assert n <= 60, f"Shim {fp.relative_to(PKG_ROOT)} má {n} řádků (limit 60)"

    body_bake_lines = len((PKG_ROOT / "sdk" / "fit" / "texture" / "body_bake.py").read_text(encoding="utf-8").splitlines())
    assert body_bake_lines <= 920, f"body_bake.py má {body_bake_lines} řádků (limit 920)"


def test_head_shims_identity() -> None:
    """Ověří `is` identitu všech re-exportovaných symbolů mezi `sdk/head` a shimy ve `fit/head`, `fit/texture`, `head_bridge`."""
    import avatar_one.sdk.core.head_bank as core_bank
    import avatar_one.sdk.fit.head as fit_head
    import avatar_one.sdk.fit.head.basis as fit_basis
    import avatar_one.sdk.fit.head.expression as fit_expr
    import avatar_one.sdk.fit.head.graft as fit_graft
    import avatar_one.sdk.fit.head.head_render as fit_render
    import avatar_one.sdk.fit.texture as fit_tex
    import avatar_one.sdk.fit.texture.body_bake as body_bake
    import avatar_one.sdk.fit.texture.direct_bake as fit_direct_bake
    import avatar_one.sdk.fit.texture.preview_layers as preview_layers
    import avatar_one.sdk.head as head
    import avatar_one.sdk.head.bank as head_bank
    import avatar_one.sdk.head.basis as head_basis
    import avatar_one.sdk.head.contract as head_contract
    import avatar_one.sdk.head.direct_bake as head_direct_bake
    import avatar_one.sdk.head.expression as head_expr
    import avatar_one.sdk.head.fourier_graft as head_fg
    import avatar_one.sdk.head.ithm as head_ithm
    import avatar_one.sdk.head.loader as head_loader
    import avatar_one.sdk.head.meridian_fairing as head_mf
    import avatar_one.sdk.head.neck_stitch as head_ns
    import avatar_one.sdk.head.pack_graft as head_pg
    import avatar_one.sdk.head.rig_uv as head_rig_uv
    import avatar_one.sdk.head.scale_fit as head_sf
    import avatar_one.sdk.head.stitch_metrics as head_sm
    import avatar_one.sdk.head.spline_cut as head_sc
    import avatar_one.sdk.head_bridge as hb
    import avatar_one.sdk.head_bridge.contract as hb_contract
    import avatar_one.sdk.head_bridge.graft as hb_graft
    import avatar_one.sdk.head_bridge.loader as hb_loader
    import avatar_one.sdk.head_bridge.scale_fit as hb_sf
    import avatar_one.sdk.head_bridge.spline_stitch as hb_ss

    assert head_bank.HeadBank is core_bank.HeadBank
    assert head_bank.HeadPoseTrack is core_bank.HeadPoseTrack
    assert head_bank.FORMAT == core_bank.FORMAT

    assert fit_basis.AnchorSpec is head_basis.AnchorSpec
    assert fit_basis.HeadDeformBasis is head_basis.HeadDeformBasis
    assert fit_basis.wendland_c2 is head_basis.wendland_c2
    assert fit_basis.count_flipped_triangles is head_basis.count_flipped_triangles
    assert fit_head.HeadDeformBasis is head_basis.HeadDeformBasis

    assert fit_expr.HeadExpressionParams is head_expr.HeadExpressionParams
    assert fit_expr.apply_head_expression is head_expr.apply_head_expression
    assert fit_render._estimate_eye_centers is head_expr.estimate_eye_centers

    assert fit_graft.GraftResult is head_fg.GraftResult
    assert fit_graft.graft_head_to_body is head_fg.graft_head_to_body
    assert fit_head.graft_head_to_body is head_fg.graft_head_to_body

    assert preview_layers.write_ithm_v1 is head_ithm.write_ithm_v1
    assert preview_layers.match_head_skin_to_body is head_ithm.match_head_skin_to_body
    assert body_bake._load_full_rig_and_uv is head_rig_uv.load_full_rig_and_uv
    assert fit_direct_bake.bake_head_texture_direct is head_direct_bake.bake_head_texture_direct
    assert fit_tex.bake_head_texture_direct is head_direct_bake.bake_head_texture_direct
    assert fit_tex.TextureViewFrame is head_direct_bake.TextureViewFrame
    assert fit_tex.DirectBakeResult is head_direct_bake.DirectBakeResult

    assert hb_contract.HeadPack is head_contract.HeadPack
    assert hb_contract.HeadBankInfo is head_contract.HeadBankInfo
    assert hb_contract.HeadGraftReport is head_contract.HeadGraftReport
    assert hb_loader.load_head_pack is head_loader.load_head_pack
    assert hb_loader.discover_head_banks is head_loader.discover_head_banks
    assert hb_sf.estimate_head_scale_from_video is head_sf.estimate_head_scale_from_video
    assert hb_sf.compute_volume_prior_scale is head_sf.compute_volume_prior_scale
    assert hb_graft.NeckFitParams is head_mf.NeckFitParams
    assert hb_graft.StitchedHeadResult is head_pg.StitchedHeadResult
    assert hb_graft.graft_head_pack_to_body is head_pg.graft_head_pack_to_body
    assert hb_graft.stitch_head_pack_to_body is head_pg.stitch_head_pack_to_body
    assert hb.stitch_head_pack_to_body is head.stitch_head_pack_to_body

    for sym in ("Frame", "Basis", "SurfaceModel", "Cut", "Rim", "cut_levelset", "cut_function", "boundary_loops"):
        assert getattr(hb_ss, sym) is getattr(head_sc, sym), f"Nesedí spline_cut symbol {sym}"
    for sym in ("Attached", "BandSurface", "BandRemesh", "attach", "remesh_band"):
        assert getattr(hb_ss, sym) is getattr(head_ns, sym), f"Nesedí neck_stitch symbol {sym}"
    for sym in ("seam_metrics", "band_metrics", "meridian_jumps", "edge_profile"):
        assert getattr(hb_ss, sym) is getattr(head_sm, sym), f"Nesedí seam_metrics symbol {sym}"


def test_head_ithm_v1_write_roundtrip(tmp_path: pathlib.Path) -> None:
    """Ověří zápis `ITHM` v1 meshe přímo z `avatar_one.sdk.head.ithm`."""
    from avatar_one.sdk.head.ithm import write_ithm_v1

    V_seq = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=np.float32,
    )
    T_v = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    T_uv = np.zeros((2, 3, 2), dtype=np.float32) + 0.25
    out_bin = tmp_path / "unit_head.bin"
    meta = write_ithm_v1(V_seq, T_v, T_uv, out_bin, fps=25.0)
    assert out_bin.is_file() and out_bin.with_suffix(".json").is_file()
    assert meta["format"] == "ithaca-mesh/1"
    magic, ver, n_frames, n_verts, n_tris = struct.unpack("<4sIIII", out_bin.read_bytes()[:20])
    assert magic == b"ITHM" and ver == 1 and n_frames == 1 and n_tris == 2 and n_verts == 4
