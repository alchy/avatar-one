"""Architektonické AST testy: zákaz zpětných importů mezi vrstvami SDK a anti-monolit limit."""

from __future__ import annotations

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"

MAX_NEW_FILE_LINES = 800
MAX_CPP_UI_FILE_LINES = 650

# Nulový allowlist monolitů: žádný Python soubor v SDK ani webu nesmí překročit MAX_NEW_FILE_LINES (800).
MONOLITH_LINE_ALLOWLIST: dict[str, int] = {}


def _imported_modules(py_file: pathlib.Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    rel_parts = list(py_file.relative_to(PKG_ROOT.parent).with_suffix("").parts)
    if rel_parts[-1] == "__init__":
        pkg_parts = rel_parts[:-1]
    else:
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


def _matches_forbidden(mod: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    for pfx in forbidden_prefixes:
        if mod == pfx or mod.startswith(pfx + "."):
            return True
    return False


def test_no_backward_layer_imports() -> None:
    """Ověří acyklickou vrstvovou architekturu SDK bez zpětných importů."""
    rules: list[tuple[pathlib.Path, tuple[str, ...]]] = [
        (
            PKG_ROOT / "sdk" / "core",
            (
                "avatar_one.sdk.body",
                "avatar_one.sdk.head",
                "avatar_one.sdk.perception",
                "avatar_one.sdk.physics",
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "body",
            (
                "avatar_one.sdk.head",
                "avatar_one.sdk.perception",
                "avatar_one.sdk.physics",
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "head",
            (
                "avatar_one.sdk.perception",
                "avatar_one.sdk.physics",
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "perception",
            (
                "avatar_one.sdk.physics",
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "physics",
            (
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "nn",
            (
                "avatar_one.sdk.fit",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "fit",
            (
                "avatar_one.sdk.nn",
                "avatar_one.sdk.head_bridge",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "fit" / "head",
            (
                "avatar_one.sdk.fit.texture",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "fit" / "texture",
            (
                "avatar_one.sdk.fit.head",
                "avatar_one.sdk.head_bridge",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "head_bridge",
            (
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "runtime",
            (
                "avatar_one.sdk.export",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "export",
            (
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "workflow",
            (
                "avatar_one.web",
            ),
        ),
    ]

    violations: list[str] = []
    for layer_dir, forbidden in rules:
        if not layer_dir.is_dir():
            continue
        for fp in sorted(layer_dir.rglob("*.py")):
            rel = fp.relative_to(PKG_ROOT).as_posix()
            for mod in _imported_modules(fp):
                if _matches_forbidden(mod, forbidden):
                    violations.append(f"{rel} -> {mod}")

    assert not violations, f"Porušení vrstvových pravidel importů: {violations}"


def test_anti_monolith_line_limits() -> None:
    """Nové Python soubory mají limit 800 řádků; existující větší soubory z allowlistu nesmí růst."""
    violations: list[str] = []
    for fp in sorted(PKG_ROOT.rglob("*.py")):
        rel = fp.relative_to(PKG_ROOT).as_posix()
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        limit = MONOLITH_LINE_ALLOWLIST.get(rel, MAX_NEW_FILE_LINES)
        if n_lines > limit:
            violations.append(f"{rel}: {n_lines} řádků (limit {limit})")

    assert not violations, f"Překročen anti-monolit limit řádků: {violations}"


def test_cpp_ui_anti_monolith_line_limits() -> None:
    """Žádný C++ soubor (.cpp, .h) v ui/src, ui/include ani ui/tests nesmí překročit 650 řádků (0 výjimek)."""
    ui_roots = (REPO / "ui" / "src", REPO / "ui" / "include", REPO / "ui" / "tests")
    violations: list[str] = []
    checked = 0
    for root in ui_roots:
        if not root.is_dir():
            continue
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and fp.suffix in (".cpp", ".h"):
                checked += 1
                rel = fp.relative_to(REPO).as_posix()
                n_lines = len(fp.read_text(encoding="utf-8").splitlines())
                if n_lines > MAX_CPP_UI_FILE_LINES:
                    violations.append(f"{rel}: {n_lines} řádků (limit {MAX_CPP_UI_FILE_LINES})")

    assert checked > 0, "Nebyly nalezeny žádné C++ soubory v ui/"
    assert not violations, f"Překročen C++ UI anti-monolit limit řádků ({MAX_CPP_UI_FILE_LINES}): {violations}"


FORBIDDEN_EXTERNAL_PATH_SUBSTRINGS: tuple[str, ...] = (
    "/Users/",
    "/home/",
    "ithaca-avatar3",
    "ithaca-avatar4",
)


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
    """Vrátí `id(node)` všech AST `Constant(str)`, které tvoří docstring modulu, třídy nebo funkce."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def test_no_hardcoded_external_paths_outside_core_paths() -> None:
    """Mimo `sdk/core/paths.py` nesmí žádný nedocstringový řetězcový literál obsahovat externí cesty ani sesterská repa."""
    allowed_rel = "sdk/core/paths.py"
    violations: list[str] = []

    for fp in sorted(PKG_ROOT.rglob("*.py")):
        rel = fp.relative_to(PKG_ROOT).as_posix()
        if rel == allowed_rel:
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        doc_ids = _docstring_constant_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                for forbidden in FORBIDDEN_EXTERNAL_PATH_SUBSTRINGS:
                    if forbidden in node.value:
                        violations.append(f"{rel}:{node.lineno} obsahuje {forbidden!r} v {node.value!r}")

    assert not violations, f"Pevné externí cesty mimo sdk/core/paths.py: {violations}"


def test_body_and_physics_layer_shims_backward_compat() -> None:
    """Ověří identitu re-exportovaných symbolů mezi novými vrstvami L1 `body` / L2 `physics` a starými shimy."""
    import avatar_one.sdk.body.assets as body_assets
    import avatar_one.sdk.body.constants as body_constants
    import avatar_one.sdk.body.kin as body_kin
    import avatar_one.sdk.body.kinematic_model as body_km
    import avatar_one.sdk.body.mesh as body_mesh
    import avatar_one.sdk.core.body_assets as core_body_assets
    import avatar_one.sdk.fit.contour_slices as fit_contour
    import avatar_one.sdk.fit.physics_flow as fit_flow
    import avatar_one.sdk.fit.physics_geometry as fit_geom
    import avatar_one.sdk.fit.physics_losses as fit_losses
    import avatar_one.sdk.fit.spacetime as fit_spacetime
    import avatar_one.sdk.nn.kin as nn_kin
    import avatar_one.sdk.nn.mesh as nn_mesh
    import avatar_one.sdk.nn.model as nn_model
    import avatar_one.sdk.physics.balance as phys_balance
    import avatar_one.sdk.physics.capsules as phys_capsules
    import avatar_one.sdk.physics.contour_slices as phys_contour
    import avatar_one.sdk.physics.flow as phys_flow
    import avatar_one.sdk.physics.footprints as phys_footprints
    import avatar_one.sdk.physics.losses as phys_losses

    assert nn_mesh.Mesh is body_mesh.Mesh
    assert nn_mesh.dqs is body_mesh.dqs
    assert nn_mesh.fit_body_shape_to_silhouette is body_mesh.fit_body_shape_to_silhouette
    assert nn_kin.Kin is body_kin.Kin
    assert nn_kin.rotvec_to_R is body_kin.rotvec_to_R
    assert nn_kin.rot6d_to_R is body_kin.rot6d_to_R
    assert nn_model.BODY is body_constants.BODY
    assert nn_model.BONES is body_constants.BONES
    assert nn_model.BODY_SEG is body_constants.BODY_SEG
    assert nn_model.BONE_SEG is body_constants.BONE_SEG
    assert fit_spacetime.KinematicModel is body_km.KinematicModel
    assert fit_spacetime._so3_left_update is body_km._so3_left_update
    assert body_assets.find_body_rig is core_body_assets.find_body_rig
    assert body_assets.find_base_rig is core_body_assets.find_base_rig
    assert body_assets.find_final_body_rig is core_body_assets.find_final_body_rig
    assert body_assets.find_final_body_meshes is core_body_assets.find_final_body_meshes
    assert body_assets.is_final_body_rig is core_body_assets.is_final_body_rig

    assert fit_contour.exp_frame_aggregate is phys_contour.exp_frame_aggregate
    assert fit_contour.part_and_slice_contour_loss_torch is phys_contour.part_and_slice_contour_loss_torch
    assert fit_geom.capsule_self_collision_torch is phys_capsules.capsule_self_collision_torch
    assert fit_geom.footprint_map_loss_torch is phys_footprints.footprint_map_loss_torch
    assert fit_flow.compute_grid_pixel_flow_stillness is phys_flow.compute_grid_pixel_flow_stillness
    assert fit_flow.compute_3d_posture_diagnostics is phys_balance.compute_3d_posture_diagnostics

    for sym in phys_losses.__all__:
        assert getattr(fit_losses, sym) is getattr(phys_losses, sym), f"Nesedí re-export {sym}"
    assert not hasattr(phys_losses, "refine_clip_physics")
    assert callable(fit_losses.refine_clip_physics)
    assert callable(fit_losses.smooth_clip_3d_joint_splines)
    assert callable(fit_losses.fit_adaptive_3d_joint_splines)


LEGACY_SHIM_MODULES: frozenset[str] = frozenset({
    "avatar_one.sdk.body.assets",
    "avatar_one.sdk.head.bank",
    "avatar_one.sdk.nn.kin",
    "avatar_one.sdk.nn.mesh",
    "avatar_one.sdk.nn.masks",
    "avatar_one.sdk.fit.contour_slices",
    "avatar_one.sdk.fit.physics_flow",
    "avatar_one.sdk.fit.physics_geometry",
    "avatar_one.sdk.fit.physics_losses",
    "avatar_one.sdk.fit.head.basis",
    "avatar_one.sdk.fit.head.expression",
    "avatar_one.sdk.fit.head.graft",
    "avatar_one.sdk.fit.texture.direct_bake",
    "avatar_one.sdk.head_bridge.contract",
    "avatar_one.sdk.head_bridge.graft",
    "avatar_one.sdk.head_bridge.loader",
    "avatar_one.sdk.head_bridge.scale_fit",
    "avatar_one.sdk.head_bridge.spline_stitch",
    "avatar_one.sdk.extract",
    "avatar_one.sdk.extract.video",
})

SHIM_COMPAT_TEST_FILES: frozenset[str] = frozenset({
    "test_architecture.py",
    "test_head_layer.py",
    "test_perception_and_refine_layers.py",
    "test_head_bridge.py",
})

MAX_TEST_FILE_LINES = 600


def test_no_internal_shim_imports_in_production_code() -> None:
    """Produkční moduly uvnitř `python/src/avatar_one/` nesmí samy importovat legacy re-export shimy."""
    shim_rel_paths = {
        m.removeprefix("avatar_one.").replace(".", "/") + ".py"
        for m in LEGACY_SHIM_MODULES
        if m != "avatar_one.sdk.extract"
    } | {"sdk/extract/__init__.py"}
    violations: list[str] = []
    for fp in sorted(PKG_ROOT.rglob("*.py")):
        rel = fp.relative_to(PKG_ROOT).as_posix()
        if rel in shim_rel_paths:
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in LEGACY_SHIM_MODULES:
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in LEGACY_SHIM_MODULES:
                    violations.append(f"{rel}:{node.lineno} from {node.module} import ...")
                else:
                    for alias in node.names:
                        cand = f"{node.module}.{alias.name}"
                        if cand in LEGACY_SHIM_MODULES:
                            violations.append(f"{rel}:{node.lineno} from {node.module} import {alias.name}")
    assert not violations, f"Produkční kód stále importuje legacy shimy: {violations}"


def test_no_shim_imports_in_non_compat_tests_and_test_line_budget() -> None:
    """Běžné testy (mimo dedikované shim-compat testy) nesmí importovat legacy shimy a mají `< 600` řádků."""
    tests_dir = REPO / "python" / "tests"
    shim_violations: list[str] = []
    line_violations: list[str] = []

    for fp in sorted(tests_dir.glob("test_*.py")):
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        if n_lines >= MAX_TEST_FILE_LINES:
            line_violations.append(f"{fp.name}: {n_lines} řádků (limit < {MAX_TEST_FILE_LINES})")
        if fp.name in SHIM_COMPAT_TEST_FILES:
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in LEGACY_SHIM_MODULES:
                        shim_violations.append(f"{fp.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in LEGACY_SHIM_MODULES:
                    shim_violations.append(f"{fp.name}:{node.lineno} from {node.module} import ...")
                else:
                    for alias in node.names:
                        cand = f"{node.module}.{alias.name}"
                        if cand in LEGACY_SHIM_MODULES:
                            shim_violations.append(f"{fp.name}:{node.lineno} from {node.module} import {alias.name}")

    assert not line_violations, f"Monolitické testovací soubory (>= {MAX_TEST_FILE_LINES} řádků): {line_violations}"
    assert not shim_violations, f"Testy mimo SHIM_COMPAT_TEST_FILES importují legacy shimy: {shim_violations}"
