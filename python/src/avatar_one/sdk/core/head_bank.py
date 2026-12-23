"""Kanonický kontrakt hlavy (`HeadBank/1`, sladěno s `avatar-head` v `/state/sdk_head_v1`).

Lokální souřadný rám hlavy je 1:1 shodný s `human-rig.json` (`human-ragdoll.json`):
  +X anatomicky vlevo, +Y nahoru, +Z dopředu, jednotky m/rad/s.
Počátek (0, 0, 0): střed lebky zhruba v ose uší / úrovni špičky nosu.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FORMAT = "ithaca-head-bank/1"


@dataclass
class HeadPoseTrack:
    """Per-frame 6-DOF trajektorie segmentu `head` + kalibrovaná kamera (vstup z `MotionClip/1` pro multi-view fit hlavy)."""

    frames: np.ndarray          # (T,) int – indexy snímků videa
    head_pos_cam: np.ndarray    # (T, 3) float – poloha hlavy v OpenCV kameře (m)
    head_rot_cam: np.ndarray    # (T, 3) float – rotace hlavy v OpenCV kameře (rotvec rad)
    head_pos_world: np.ndarray  # (T, 3) float – poloha hlavy v rámu podlahy (m)
    head_rot_world: np.ndarray  # (T, 3) float – rotace hlavy v rámu podlahy (rotvec rad)
    cam_fx: np.ndarray          # (T,) float – ohnisko x (px)
    cam_fy: np.ndarray          # (T,) float – ohnisko y (px)
    cam_cx: np.ndarray          # (T,) float – hlavní bod x (px)
    cam_cy: np.ndarray          # (T,) float – hlavní bod y (px)

    @classmethod
    def from_arrays_npz(cls, path) -> "HeadPoseTrack":
        d = np.load(path, allow_pickle=False)
        return cls(
            frames=np.asarray(d["frame"], int),
            head_pos_cam=np.asarray(d["head_pos_cam"], float),
            head_rot_cam=np.asarray(d["head_rot_cam"], float),
            head_pos_world=np.asarray(d["head_pos_world"], float),
            head_rot_world=np.asarray(d["head_rot_world"], float),
            cam_fx=np.asarray(d["cam_fx"], float),
            cam_fy=np.asarray(d["cam_fy"], float),
            cam_cx=np.asarray(d["cam_cx"], float),
            cam_cy=np.asarray(d["cam_cy"], float),
        )


@dataclass
class HeadBank:
    """Kontrakt RT banky hlavy (plní `avatar-head` v `sdk/fit/head` a `sdk/fit/texture`)."""

    subject: str
    head_shape_path: str = ""
    uv_layout_path: str = ""
    texture_4k_path: str = ""
    eye_bank_path: str = ""
    brow_bank_path: str = ""
    mouth_bank_path: str = ""
    rt_deformer_path: str = ""
    iod_m: float = 0.0644
    head_to_neck_offset_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    meta: dict = field(default_factory=dict)
