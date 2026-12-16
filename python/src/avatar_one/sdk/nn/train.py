"""Čisté trénovací/destilační API `sdk.nn.train` pro `avatar-one` (bez vazeb na staré cesty a web)."""

from __future__ import annotations

import math
import os
import pathlib
from typing import Callable

import numpy as np
import torch

from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.physics_losses import capsule_self_collision_torch, footprint_map_loss_torch
from avatar_one.sdk.nn import losses as L
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.kin import Kin, rotvec_to_R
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
    w_collision: float = 2.0,
    w_footprint: float = 1.0,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Jeden trénovací krok destilace FitNet z kanonického `MotionClip/1` (`spacetime/1`) s physics losses."""
    model.train()
    dev = inputs["kp_in"].device
    out = model(inputs["kp_in"], inputs["im_in"], inputs["cam_in"], inputs["shape_in"])
    q_fit = torch.as_tensor(clip.q, dtype=torch.float32, device=dev)
    c_pts = torch.as_tensor(clip.contact_pts, dtype=torch.float32, device=dev) if clip.contact_pts is not None else None
    loss_dict = L.teacher_loss(out, q_fit, c_pts, kin=kin, w_q=w_q, w_contact=w_contact)
    tot = loss_dict["total"]

    if w_collision > 0.0 or w_footprint > 0.0:
        q_all, _, _, _, conf = FN.unpack(out["hyp"])
        w_k = torch.softmax(conf[0], dim=-1)
        q_hat = (w_k.unsqueeze(-1) * q_all[0]).sum(dim=1)
        T = q_hat.shape[0]
        rp_t = torch.as_tensor(np.asarray(clip.root_pos[:T], np.float32), device=dev)
        rr_t = rotvec_to_R(torch.as_tensor(np.asarray(clip.root_rot[:T], np.float32), device=dev))
        Ht = torch.full((T,), float(clip.height), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(rr_t, rp_t, q_hat, Ht)
        kp3 = kin.keypoints(Rw, Pw, sf, Ht)
        if w_collision > 0.0:
            l_coll = capsule_self_collision_torch(kp3, kin.kp_names, height=float(clip.height))
            loss_dict["collision"] = l_coll
            tot = tot + float(w_collision) * l_coll
        if w_footprint > 0.0:
            cf_t = torch.as_tensor(np.asarray(clip.contact_feet[:T], np.float32), device=dev) \
                if clip.contact_feet is not None and len(clip.contact_feet) >= T else None
            l_foot = footprint_map_loss_torch(kp3, kin.kp_names, contact_feet=cf_t)
            loss_dict["footprint"] = l_foot
            tot = tot + float(w_footprint) * l_foot
        loss_dict["total"] = tot

    if torch.isfinite(tot):
        optimizer.zero_grad()
        tot.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return {k: float(v.detach().cpu()) for k, v in loss_dict.items()}


def _load_clip_sample(item, kin: Kin, is_cnn: bool, device="cpu") -> tuple[dict[str, torch.Tensor], MotionClip]:
    """Převod jedné položky `clips` (cesta na `.arrays.npz`, dict nebo `(MotionClip, kp2d, score, cam)`) na vstupy + MotionClip."""
    if isinstance(item, (str, os.PathLike)):
        p = pathlib.Path(item)
        z = np.load(p, allow_pickle=False)
        q_fit = z["q_fit"] if "q_fit" in z.files else z["q_track"]
        T = len(q_fit)
        fr = z["frame"] if "frame" in z.files else np.arange(T, dtype=np.int32)
        rp = z["root_pos_fit"] if "root_pos_fit" in z.files else np.zeros((T, 3), np.float32)
        rr = z["root_rot_fit"] if "root_rot_fit" in z.files else np.zeros((T, 3), np.float32)
        c_pts = z["contact_pts"] if "contact_pts" in z.files else None
        c_feet = z["contact_feet"] if "contact_feet" in z.files else None
        mc = MotionClip(
            frames=fr, fps=float(z["fps"]) if "fps" in z.files else 30.0,
            q=q_fit, root_pos=rp, root_rot=rr,
            contact_pts=c_pts, contact_feet=c_feet, solver="spacetime/1",
        )
        kp2d = z["kp2d_det"][..., :2] if "kp2d_det" in z.files else z["kp2d"][..., :2]
        sc = z["kp2d_det_score"] if "kp2d_det_score" in z.files else np.isfinite(kp2d).all(-1).astype(np.float32)
        f_t = z["cam_fx"] if "cam_fx" in z.files else np.full(T, 1200.0, np.float32)
        cx_t = z["cam_cx"] if "cam_cx" in z.files else np.full(T, 960.0, np.float32)
        cy_t = z["cam_cy"] if "cam_cy" in z.files else np.full(T, 540.0, np.float32)
        inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, is_cnn=is_cnn, device=device)
        return inp, mc

    if isinstance(item, dict):
        mc = item["clip"]
        T = len(mc.q)
        kp2d = item["kp2d"]
        sc = item.get("score", np.isfinite(kp2d).all(-1).astype(np.float32))
        f_t = item.get("f_t", np.full(T, 1200.0, np.float32))
        cx_t = item.get("cx_t", np.full(T, 960.0, np.float32))
        cy_t = item.get("cy_t", np.full(T, 540.0, np.float32))
        inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, is_cnn=is_cnn, device=device)
        return inp, mc

    mc, kp2d, sc, cam = item
    f_t, cx_t, cy_t = cam
    inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, is_cnn=is_cnn, device=device)
    return inp, mc


def train_on_clips(
    clips: list,
    steps: int = 50,
    lr: float = 1e-4,
    ckpt_in: str | os.PathLike | None = None,
    ckpt_out: str | os.PathLike | None = None,
    on_step: Callable[[int, int, dict[str, float]], None] | None = None,
    kin: Kin | None = None,
    w_q: float = 1.0,
    w_contact: float = 0.2,
    threads: int = 2,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Čisté doučení FitNet nad seznamem klipů (`.arrays.npz`, dict nebo `(MotionClip, kp2d, score, cam)`).

    Volatelné přímo z CLI akce `train-nn` v `avatar-one-gui`. Vrací souhrn `{steps, loss_start, loss_end,
    ckpt_out, history}` a po každém kroku volá `on_step(step, steps, metrics)` pro živý průběh v UI.
    """
    if not clips:
        raise ValueError("train_on_clips vyžaduje alespoň jeden klip")
    torch.set_num_threads(max(1, min(int(threads), 7)))
    torch.manual_seed(int(seed))
    kin = kin or Kin(device=device)

    if ckpt_in is not None and pathlib.Path(ckpt_in).exists():
        ck_meta = torch.load(ckpt_in, weights_only=False, map_location=device)
        model = FN.load_checkpoint(ck_meta, device=device)
        variant = str(ck_meta.get("variant", "gru-vec"))
    else:
        variant = f"{FN.DEFAULT['core']}-{FN.DEFAULT['img']}"
        model = FN.build_model(FN.DEFAULT["core"], FN.DEFAULT["img"]).to(device)
        ck_meta = {"variant": variant}

    is_cnn = variant.endswith("cnn")
    samples = [_load_clip_sample(c, kin, is_cnn=is_cnn, device=device) for c in clips]
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    rng = np.random.default_rng(int(seed))

    history: list[dict[str, float]] = []
    for step in range(1, int(steps) + 1):
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, int(steps) - 1)))
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * scale
        inp, mc = samples[int(rng.integers(len(samples)))]
        metrics = train_step_teacher(model, opt, inp, mc, kin, w_q=w_q, w_contact=w_contact)
        metrics["step"] = float(step)
        history.append(metrics)
        if on_step is not None:
            on_step(step, int(steps), metrics)

    out_path = None
    if ckpt_out is not None:
        p_out = pathlib.Path(ckpt_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **ck_meta,
            "variant": variant,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "m2": {
                "steps": int(steps),
                "lr": float(lr),
                "n_clips": len(samples),
                "loss_start": history[0]["total"],
                "loss_end": history[-1]["total"],
            },
        }
        tmp = p_out.with_suffix(p_out.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p_out)
        out_path = str(p_out)

    return {
        "steps": int(steps),
        "n_clips": len(samples),
        "loss_start": history[0]["total"],
        "loss_end": history[-1]["total"],
        "ckpt_out": out_path,
        "history": history,
    }
