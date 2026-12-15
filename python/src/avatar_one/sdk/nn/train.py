"""Čisté trénovací/destilační API `sdk.nn.train` pro `avatar-one` (bez vazeb na staré cesty a web)."""

from __future__ import annotations

import math

import numpy as np
import torch

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.nn import losses as L
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.kin import Kin
from avatar_one.sdk.nn.refine import clean_detections


def prepare_clip_inputs(
    kp2d: np.ndarray,
    score: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    kin: Kin,
    width: float = 1920.0,
    height: float = 1080.0,
    is_cnn: bool = False,
    device="cpu",
) -> dict[str, torch.Tensor]:
    """Převede 2D detekce a kameru na vstupní tenzory pro FitNet."""
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = len(kp2d)
    f_t = np.broadcast_to(np.asarray(f_t, np.float32), (T,))
    cx_t = np.broadcast_to(np.asarray(cx_t, np.float32), (T,))
    cy_t = np.broadcast_to(np.asarray(cy_t, np.float32), (T,))
    kp_c, w_c = clean_detections(kp2d, score, ix)
    flow = np.zeros_like(kp_c)
    if T > 1:
        flow[:-1] = kp_c[1:] - kp_c[:-1]
    rays = np.stack([
        (kp_c[..., 0] - cx_t[:, None]) / np.maximum(f_t[:, None], 1.0),
        (kp_c[..., 1] - cy_t[:, None]) / np.maximum(f_t[:, None], 1.0),
    ], -1) * (w_c > 0)[..., None]
    fl = np.clip(flow / np.maximum(f_t[:, None, None], 1.0) * 100.0 * (w_c > 0)[..., None], -10.0, 10.0)
    kp_in = torch.tensor(np.concatenate([rays, w_c[..., None], fl], -1).reshape(1, T, -1), dtype=torch.float32, device=device)

    cam0 = np.array([
        math.log(max(float(f_t[0]) / max(height, 1.0), 1e-3)), math.log(0.1), 1.0,
        1.0 / 1.7, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, width / max(height, 1.0),
    ], dtype=np.float32)
    stab = np.zeros((T, 4), dtype=np.float32)
    stab[:, 0] = np.log(np.maximum(f_t, 1.0) / max(float(f_t[0]), 1.0))
    stab[:, 1] = (cx_t - cx_t[0]) / max(height, 1.0)
    stab[:, 2] = (cy_t - cy_t[0]) / max(height, 1.0)
    cam_in = torch.tensor(np.concatenate([np.repeat(cam0[None], T, 0), stab], -1)[None], dtype=torch.float32, device=device)
    shape_in = torch.zeros(1, len(FN.SHAPE_IN), dtype=torch.float32, device=device)
    im_in = torch.zeros(1, T, len(FN.IMG_CH), *FN.CROP, dtype=torch.float32, device=device) if is_cnn \
        else torch.zeros(1, T, FN.D_VEC_IMG, dtype=torch.float32, device=device)
    return {"kp_in": kp_in, "im_in": im_in, "cam_in": cam_in, "shape_in": shape_in}


def train_step_teacher(
    model,
    optimizer: torch.optim.Optimizer,
    inputs: dict[str, torch.Tensor],
    clip: MotionClip,
    kin: Kin,
    w_q: float = 1.0,
    w_contact: float = 0.2,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Jeden trénovací krok destilace FitNet z kanonického `MotionClip/1` (`spacetime/1`)."""
    model.train()
    dev = inputs["kp_in"].device
    out = model(inputs["kp_in"], inputs["im_in"], inputs["cam_in"], inputs["shape_in"])
    q_fit = torch.as_tensor(clip.q, dtype=torch.float32, device=dev)
    c_pts = torch.as_tensor(clip.contact_pts, dtype=torch.float32, device=dev) if clip.contact_pts is not None else None
    loss_dict = L.teacher_loss(out, q_fit, c_pts, kin=kin, w_q=w_q, w_contact=w_contact)
    tot = loss_dict["total"]
    if torch.isfinite(tot):
        optimizer.zero_grad()
        tot.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return {k: float(v.detach().cpu()) for k, v in loss_dict.items()}
