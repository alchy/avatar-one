"""Neurální multi-view helper tvaru hlavy (`avatar_one.sdk.nn.head_helper`) 1:1 nad `HeadDeformBasis`.

Navrženo společně s `avatar-head` (`/state/sdk_head_helper_v1`):
  - Vstup: N zarovnaných výřezů hlavy `(B, N, 4, 128, 128)` (RGB + maska), 6-DOF `head_pose_cam (B, N, 6)`
    ze `spacetime/1` a intrinsika `(B, N, 4)` `[fx, fy, cx, cy]`.
  - Výstup: `theta (B, P)` + `log_sigma (B, P)` v kanonickém pořadí `basis.param_names` (v metrech /
    relativní škále) a per-view jemná oprava pózy `delta_pose (B, N, 6)` pro 4K pečení textury.
  - Empirická vazba `head` segment (`human-rig.json` / `human-ragdoll.json`, H=1,70 m) → počátek lebky `avatar-head`:
    `HEAD_TO_NECK_OFFSET_M = (0.0, 0.0772, -0.0047)` (ověřeno na 525 čelních snímcích 100/101/102/011).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from avatar_one.sdk.nn.losses import gauss_nll, huber

HEAD_TO_NECK_OFFSET_M = (0.0, 0.0772, -0.0047)
CANON_IOD_M = 0.0644


def estimate_head_scale_from_iod(iod_at_height_lock_m: float, canon_iod_m: float = CANON_IOD_M,
                                 height_lock_m: float = 1.70) -> tuple[float, float]:
    """Z empirického IOD při `height_lock` vrátí `(scale_head, estimated_real_height_m)`."""
    scale_head = float(iod_at_height_lock_m) / max(float(canon_iod_m), 1e-6)
    h_real = float(height_lock_m) / max(scale_head, 1e-6)
    return scale_head, h_real


class HeadHelperNet(nn.Module):
    """Lehký multi-view neurální warm-start pro `HeadDeformBasis` (`theta` + `log_sigma` + `delta_pose`)."""

    def __init__(self, n_params: int = 18, in_ch: int = 4, d_feat: int = 128,
                 bounds_lo: np.ndarray | None = None, bounds_hi: np.ndarray | None = None):
        super().__init__()
        self.n_params = int(n_params)

        def conv(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, stride=2, padding=1), nn.GroupNorm(4, co), nn.SiLU())

        # 128x128 -> 8x8 -> global avg pool -> d_feat
        self.enc = nn.Sequential(
            conv(in_ch, 16), conv(16, 32), conv(32, 64), conv(64, d_feat),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.pose_enc = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.view_fuse = nn.Sequential(nn.Linear(d_feat + 32, d_feat), nn.LayerNorm(d_feat), nn.SiLU())
        self.view_att = nn.Linear(d_feat, 1)
        self.theta_head = nn.Sequential(nn.Linear(d_feat, 96), nn.SiLU(), nn.Linear(96, 2 * self.n_params))
        self.delta_pose_head = nn.Sequential(nn.Linear(d_feat, 64), nn.SiLU(), nn.Linear(64, 6))

        if bounds_lo is not None and bounds_hi is not None:
            lo = torch.tensor(np.asarray(bounds_lo, np.float32))
            hi = torch.tensor(np.asarray(bounds_hi, np.float32))
            self.register_buffer("bounds_lo", lo)
            self.register_buffer("bounds_hi", hi)
        else:
            self.bounds_lo = None
            self.bounds_hi = None

    @classmethod
    def from_basis(cls, basis, in_ch: int = 4, d_feat: int = 128) -> "HeadHelperNet":
        """Sestaví síť 1:1 podle `HeadDeformBasis` (`param_names`, `bounds_lo`, `bounds_hi`)."""
        return cls(
            n_params=len(basis.param_names), in_ch=in_ch, d_feat=d_feat,
            bounds_lo=getattr(basis, "bounds_lo", None),
            bounds_hi=getattr(basis, "bounds_hi", None),
        )

    def forward(self, crops: torch.Tensor, head_pose_cam: torch.Tensor, cam_intr: torch.Tensor) -> dict[str, torch.Tensor]:
        """crops (B,N,C,128,128), head_pose_cam (B,N,6), cam_intr (B,N,4) → dict(theta, log_sigma, delta_pose, attn)."""
        B, N = crops.shape[:2]
        f_img = self.enc(crops.reshape(B * N, *crops.shape[2:])).view(B, N, -1)
        # normovaná kamera + 6-DOF póza
        cam_norm = torch.stack([
            torch.log(cam_intr[..., 0].clamp(min=1.0) / 1000.0),
            torch.log(cam_intr[..., 1].clamp(min=1.0) / 1000.0),
            cam_intr[..., 2] / 1000.0,
            cam_intr[..., 3] / 1000.0,
        ], dim=-1)
        f_pose = self.pose_enc(torch.cat([head_pose_cam, cam_norm], dim=-1))
        h = self.view_fuse(torch.cat([f_img, f_pose], dim=-1))  # (B, N, d_feat)
        attn = torch.softmax(self.view_att(h), dim=1)  # (B, N, 1)
        pooled = (attn * h).sum(dim=1)  # (B, d_feat)
        raw = self.theta_head(pooled)
        theta_raw, log_sigma = raw[:, :self.n_params], raw[:, self.n_params:]
        if self.bounds_lo is not None and self.bounds_hi is not None:
            mid = 0.5 * (self.bounds_lo + self.bounds_hi)
            half = 0.5 * (self.bounds_hi - self.bounds_lo)
            theta = mid + half * torch.tanh(theta_raw)
        else:
            theta = theta_raw
        delta_pose = self.delta_pose_head(h) * 0.05  # jemná korekce (m / rad)
        return {"theta": theta, "log_sigma": log_sigma, "delta_pose": delta_pose, "attn": attn.squeeze(-1)}


def head_helper_loss(pred: dict[str, torch.Tensor], target_theta: torch.Tensor,
                     target_delta_pose: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Trénovací loss pro `HeadHelperNet`: Gaussova NLL na `theta` + Huber na `delta_pose`."""
    L = {"theta_nll": gauss_nll(pred["theta"], pred["log_sigma"], target_theta)}
    if target_delta_pose is not None:
        L["delta_pose"] = huber(pred["delta_pose"] - target_delta_pose, 0.01).mean()
    L["total"] = sum(L.values())
    return L
