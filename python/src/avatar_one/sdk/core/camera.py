"""Kamera – dírková komora (pinhole) a promítání bodů světa do obrazu.

Souřadnice kamery jako v OpenCV: x doprava, y dolů, z dopředu (do scény).
Svět je kanonický rámec (frame.py: +X vlevo, +Y nahoru, +Z dopředu).

Výchozí kamera stojí v počátku světa a dívá se do +Z světa:
    kamera x = -svět X, kamera y = -svět Y, kamera z = svět Z  ->  R = diag(-1, -1, 1)
Postava stojící před kamerou (z > 0) a dívající se do kamery má tedy kořen otočený o 180° kolem Y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R_DEFAULT = np.diag([-1.0, -1.0, 1.0])


@dataclass
class Camera:
    width: int
    height: int
    f: float  # ohnisková vzdálenost v pixelech (stejná pro x i y)
    cx: float
    cy: float
    R: np.ndarray = field(default_factory=lambda: R_DEFAULT.copy())  # svět -> kamera
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float = 60.0) -> "Camera":
        """Kamera ze zorného úhlu ve vodorovném směru; střed obrazu jako hlavní bod."""
        f = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        return cls(width, height, float(f), width / 2.0, height / 2.0)

    @property
    def hfov_deg(self) -> float:
        return float(np.rad2deg(2.0 * np.arctan(self.width / 2.0 / self.f)))

    @property
    def vfov_deg(self) -> float:
        return float(np.rad2deg(2.0 * np.arctan(self.height / 2.0 / self.f)))

    def to_camera(self, pw) -> np.ndarray:
        return np.asarray(pw, float) @ self.R.T + self.t

    def project(self, pw) -> tuple[np.ndarray, np.ndarray]:
        """Body světa (…,3) -> pixely (…,2) a hloubka z (…). Body za kamerou mají z <= 0."""
        pc = self.to_camera(pw)
        z = pc[..., 2]
        zs = np.where(np.abs(z) > 1e-9, z, 1e-9)
        uv = np.stack([self.f * pc[..., 0] / zs + self.cx, self.f * pc[..., 1] / zs + self.cy], axis=-1)
        return uv, z

    def center_world(self) -> np.ndarray:
        """Poloha středu kamery ve světě."""
        return -self.R.T @ self.t
