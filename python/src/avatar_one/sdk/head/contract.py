"""Datový kontrakt pro import zapečené banky hlavy (`ithaca-avatar-project` v2 / `ithaca-artifact` v1)."""

from __future__ import annotations

from dataclasses import dataclass, field
import pathlib

import numpy as np


@dataclass(frozen=True)
class HeadBankInfo:
    """Metadata jedné objevené banky hlavy (`assets/default_head` nebo `$AVATAR_BANKS_DIR/<avatar>`)."""

    id: str
    name: str
    bank_dir: pathlib.Path
    status: str = "final"
    is_default: bool = False
    has_texture: bool = False
    has_eye: bool = False
    has_mouth: bool = False
    has_skull: bool = False
    topology_id: str = ""


@dataclass
class HeadPack:
    """Načtená read-only zapečená hlava v lokálních souřadnicích (`+X` vlevo, `+Y` nahoru, `+Z` dopředu, metry)."""

    info: HeadBankInfo
    positions: np.ndarray              # (V, 3) float32 — finální klidové 3D vrcholy hlavy [m]
    triangles: np.ndarray              # (T, 3) int32 — indexy trojúhelníků
    uv_per_corner: np.ndarray | None   # (T, 3, 2) float32 — BottomLeft UV (v=0 dole)
    color_png: pathlib.Path | None = None
    bump_png: pathlib.Path | None = None
    bump_strength: float = 0.22
    landmarks: dict[str, int] = field(default_factory=dict)
    neck_boundary_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    has_animation: bool = False

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def head_height_m(self) -> float:
        return float(self.positions[:, 1].max() - self.positions[:, 1].min())


@dataclass(frozen=True)
class HeadGraftReport:
    """Výsledek a metriky kvality přišití hlavy k tělu (včetně antropometrických pojistek)."""

    scale_applied: float
    head_height_to_stature: float
    neck_girth_change_pct: float
    chin_to_sternum_cm: float
    boundary_vertices: int
    blended_vertices: int
    flipped_triangles: int
    ok: bool
    warnings: tuple[str, ...] = ()


__all__ = [
    "HeadBankInfo",
    "HeadGraftReport",
    "HeadPack",
]
