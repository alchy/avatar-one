"""Rovnoměrná kubická C² B-spline báze a least-squares fit kontrolních bodů (sdílený core modul)."""

from __future__ import annotations

import torch


def _bspline_basis(T: int, stride: int = 5, device="cpu") -> torch.Tensor:
    """Rovnoměrná kubická C² B-spline báze B (T, M) — brání cukání mezi snímky."""
    if T <= 4:
        return torch.eye(T, dtype=torch.float32, device=device)
    n_seg = max(2, int(round((T - 1) / max(2, stride))))
    M = n_seg + 3
    t = torch.linspace(0.0, float(n_seg) - 1e-6, T, device=device)
    seg = t.floor().long().clamp(0, n_seg - 1)
    u = t - seg.float()
    u2, u3 = u * u, u * u * u
    b0 = ((1.0 - u) ** 3) / 6.0
    b1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
    b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
    b3 = u3 / 6.0
    B = torch.zeros((T, M), dtype=torch.float32, device=device)
    ar = torch.arange(T, device=device)
    B[ar, seg] = b0
    B[ar, seg + 1] = b1
    B[ar, seg + 2] = b2
    B[ar, seg + 3] = b3
    return B


def _fit_ctrl(B: torch.Tensor, y: torch.Tensor, lam: float = 1e-3) -> torch.Tensor:
    """Nejmenší čtverce pro počáteční kontrolní body B-spline."""
    BtB = B.T @ B + lam * torch.eye(B.shape[1], dtype=B.dtype, device=B.device)
    return torch.linalg.solve(BtB, B.T @ y)


__all__ = ["_bspline_basis", "_fit_ctrl"]
