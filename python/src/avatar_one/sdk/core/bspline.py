"""Rovnoměrná kubická C² B-spline báze a least-squares fit kontrolních bodů (sdílený core modul)."""

from __future__ import annotations

import numpy as np
import torch


def _smooth_1d_tridiag(x: np.ndarray, lam: float) -> np.ndarray:
    T = len(x)
    if T < 3 or lam <= 0:
        return x.copy()
    A = np.zeros((T, T), dtype=np.float64)
    A[0, 0] = 1.0 + lam
    A[0, 1] = -lam
    A[-1, -1] = 1.0 + lam
    A[-1, -2] = -lam
    for t in range(1, T - 1):
        A[t, t - 1] = -lam
        A[t, t] = 1.0 + 2.0 * lam
        A[t, t + 1] = -lam
    return np.linalg.solve(A, x.astype(np.float64)).astype(np.float32)


def _smooth_R_geodesic(R_in: np.ndarray, lam: float = 15.0, iters: int = 4) -> np.ndarray:
    """Geodetické C² vyhlazení posloupnosti rotací R (T,3,3) na SO(3) (z ithaca-avatar4)."""
    from scipy.spatial.transform import Rotation as _Rot
    T = len(R_in)
    if T < 3 or lam <= 0:
        return np.asarray(R_in, dtype=np.float32).copy()
    R = np.asarray(R_in, dtype=np.float64).copy()
    for _ in range(iters):
        R_rel = np.einsum("nji,njk->nik", R[:-1], R[1:])
        w = _Rot.from_matrix(R_rel).as_rotvec()
        cum = np.vstack([np.zeros((1, 3)), np.cumsum(w, axis=0)])
        cum_sm = _smooth_1d_tridiag(cum, lam=lam).astype(np.float64)
        delta = cum_sm - cum
        R = np.einsum("nij,njk->nik", R, _Rot.from_rotvec(delta).as_matrix())
    return R.astype(np.float32)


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


__all__ = ["_bspline_basis", "_fit_ctrl", "_smooth_1d_tridiag", "_smooth_R_geodesic"]
