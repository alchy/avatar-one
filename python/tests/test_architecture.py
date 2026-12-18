"""Architektonické AST testy: zákaz zpětných importů mezi vrstvami SDK a anti-monolit limit."""

from __future__ import annotations

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"

MAX_NEW_FILE_LINES = 800

# Explicitní allowlist existujících větších souborů (nesmí dál růst nad aktuální strop).
MONOLITH_LINE_ALLOWLIST: dict[str, int] = {
    "sdk/fit/physics_losses.py": 2310,
    "sdk/fit/spacetime.py": 1510,
    "sdk/nn/refine.py": 1427,
    "sdk/runtime/preview.py": 1179,
    "sdk/workflow/__main__.py": 1175,
    "sdk/head_bridge/spline_stitch.py": 1044,
    "sdk/fit/texture/body_bake.py": 932,
    "sdk/head_bridge/graft.py": 915,
}


def _imported_modules(py_file: pathlib.Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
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
                "avatar_one.sdk.fit",
                "avatar_one.sdk.nn",
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.workflow",
                "avatar_one.sdk.head_bridge",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "nn",
            (
                "avatar_one.sdk.runtime",
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "fit",
            (
                "avatar_one.sdk.workflow",
                "avatar_one.web",
            ),
        ),
        (
            PKG_ROOT / "sdk" / "head_bridge",
            (
                "avatar_one.sdk.workflow",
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
