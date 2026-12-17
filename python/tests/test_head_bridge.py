"""Testy pro izolovaný `sdk/head_bridge/` (HEAD-IMPORTER.md) + tvrdý AST hlídač segmentace."""

from __future__ import annotations

import ast
import pathlib
import numpy as np

from avatar_one.sdk.head_bridge import (
    default_head_bank_dir,
    discover_head_banks,
    graft_head_pack_to_body,
    load_head_pack,
    stitch_head_pack_to_body,
)

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_default_head_bank_loads_cleanly() -> None:
    def_dir = default_head_bank_dir(REPO)
    assert def_dir.is_dir(), f"Chybí výchozí banka hlavy: {def_dir}"

    pack = load_head_pack(def_dir, repo_root=REPO)
    assert pack.info.is_default is True
    assert pack.info.status == "final"
    assert pack.vertex_count > 1000
    assert pack.triangle_count > 1000
    assert pack.positions.shape == (pack.vertex_count, 3)
    assert pack.uv_per_corner is not None
    assert pack.uv_per_corner.shape == (pack.triangle_count, 3, 2)
    assert pack.color_png is not None and pack.color_png.is_file()
    assert pack.bump_png is not None and pack.bump_png.is_file()
    assert len(pack.neck_boundary_indices) >= 16


def test_discover_head_banks_always_includes_default() -> None:
    banks = discover_head_banks(banks_root=None, repo_root=REPO)
    assert len(banks) == 1
    assert banks[0].is_default is True
    assert banks[0].id == "default_head"


def test_graft_head_pack_to_synthetic_body_proportions() -> None:
    pack = load_head_pack(repo_root=REPO)
    # Syntetický válec těla 1.72 m s krkem ve 83.5 % výšky (poloměr krku 5.6 cm)
    ys = np.linspace(0.0, 1.72, 60)
    ths = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    pts = []
    for y in ys:
        r = 0.056 if 1.38 <= y <= 1.50 else 0.14
        for th in ths:
            pts.append([r * np.cos(th), y, r * np.sin(th)])
    body_pts = np.asarray(pts, dtype=np.float32)

    grafted, tf, rep = graft_head_pack_to_body(body_pts, pack)
    assert grafted.shape == pack.positions.shape
    assert np.isfinite(grafted).all()
    assert rep.flipped_triangles == 0
    assert 0.115 <= rep.head_height_to_stature <= 0.155
    assert rep.ok is True
    assert tf["scale"] > 0.5


def test_spline_stitch_head_pack_zero_open_edges() -> None:
    """Ověří spline (fourier:8) + Hermite C1 přišití: 0 otevřených hran, validní UV a proporce."""
    pack = load_head_pack(repo_root=REPO)
    # Syntetický uzavřený válec těla (trup + krk + stará hlava) se správnou topologií trojúhelníků
    n_y, n_th = 48, 36
    ys = np.linspace(0.0, 1.70, n_y)
    ths = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    verts = []
    for y in ys:
        if y < 1.37:
            r = 0.14
        elif y <= 1.48:
            r = 0.045
        else:
            r = 0.085
        for th in ths:
            verts.append([r * np.cos(th), y, r * np.sin(th)])
    verts_arr = np.asarray(verts, dtype=np.float64)
    tris = []
    for iy in range(n_y - 1):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            a = iy * n_th + it
            b = iy * n_th + it2
            c = (iy + 1) * n_th + it2
            d = (iy + 1) * n_th + it
            tris.append([a, b, c])
            tris.append([a, c, d])
    tris_arr = np.asarray(tris, dtype=np.int64)
    uv_arr = np.zeros((len(tris_arr), 3, 2), dtype=np.float32)

    st = stitch_head_pack_to_body(
        verts_arr,
        tris_arr,
        uv_arr,
        pack,
        neck_joint_pos=np.array([0.0, 1.39, 0.0]),
        head_joint_pos=np.array([0.0, 1.49, 0.0]),
    )
    assert st.seam_open_edges == 0
    assert st.report.ok is True
    assert st.attached.V.ndim == 2 and np.isfinite(st.attached.V).all()
    assert st.body_uv_cut.shape[0] == len(st.attached.cut_body.T)
    assert st.head_uv_cut.shape[0] == len(st.attached.cut_part.T)
    assert 0.115 <= st.report.head_height_to_stature <= 0.165


def test_body_motion_modules_never_import_head_bridge() -> None:
    """Tvrdý architektonický test: tělové a pohybové jádro NESMÍ importovat `head_bridge`."""
    protected_paths = [
        REPO / "python" / "src" / "avatar_one" / "sdk" / "core",
        REPO / "python" / "src" / "avatar_one" / "sdk" / "nn",
        REPO / "python" / "src" / "avatar_one" / "sdk" / "fit" / "spacetime.py",
        REPO / "python" / "src" / "avatar_one" / "sdk" / "fit" / "body_shape.py",
        REPO / "python" / "src" / "avatar_one" / "sdk" / "fit" / "contour_slices.py",
        REPO / "python" / "src" / "avatar_one" / "sdk" / "fit" / "physics_losses.py",
    ]
    violations: list[str] = []
    for target in protected_paths:
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for fp in files:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "head_bridge" in alias.name:
                            violations.append(f"{fp.relative_to(REPO)} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if "head_bridge" in mod:
                        violations.append(f"{fp.relative_to(REPO)} imports from {mod}")
    assert not violations, f"Porušení segmentace tělo vs hlava: {violations}"
