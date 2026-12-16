"""Čisté trénovací/destilační API `sdk.nn.train` pro `avatar-one` (bez vazeb na staré cesty a web)."""

from __future__ import annotations

import json
import math
import os
import pathlib
from typing import Callable, Sequence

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
    return {
        "kp_in": kp_in, "im_in": im_in, "cam_in": cam_in, "shape_in": shape_in,
        "kp2d": torch.tensor(kp_c, dtype=torch.float32, device=device),
        "w2d": torch.tensor(w_c, dtype=torch.float32, device=device),
        "f_t": torch.tensor(f_t, dtype=torch.float32, device=device),
        "cx_t": torch.tensor(cx_t, dtype=torch.float32, device=device),
        "cy_t": torch.tensor(cy_t, dtype=torch.float32, device=device),
        "img_h": float(max(height, 1.0)),
    }


def train_step_teacher(
    model,
    optimizer: torch.optim.Optimizer,
    inputs: dict[str, torch.Tensor],
    clip: MotionClip,
    kin: Kin,
    w_q: float = 1.0,
    w_contact: float = 0.2,
    w_reproj: float = 6.0,
    w_collision: float = 2.0,
    w_footprint: float = 1.0,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Jeden trénovací krok destilace FitNet z `MotionClip/1` (`spacetime/1`) s 2D reprojekcí a physics losses."""
    model.train()
    dev = inputs["kp_in"].device
    out = model(inputs["kp_in"], inputs["im_in"], inputs["cam_in"], inputs["shape_in"])
    q_fit = torch.as_tensor(clip.q, dtype=torch.float32, device=dev)
    c_pts = torch.as_tensor(clip.contact_pts, dtype=torch.float32, device=dev) if clip.contact_pts is not None else None
    loss_dict = L.teacher_loss(out, q_fit, c_pts, kin=kin, w_q=w_q, w_contact=w_contact)
    tot = loss_dict["total"]

    if w_reproj > 0.0 or w_collision > 0.0 or w_footprint > 0.0:
        q_all, _, _, _, conf = FN.unpack(out["hyp"])
        w_k = torch.softmax(conf[0], dim=-1)
        q_hat = (w_k.unsqueeze(-1) * q_all[0]).sum(dim=1)
        T = q_hat.shape[0]
        rp_t = torch.as_tensor(np.asarray(clip.root_pos[:T], np.float32), device=dev)
        rr_t = rotvec_to_R(torch.as_tensor(np.asarray(clip.root_rot[:T], np.float32), device=dev))
        Ht = torch.full((T,), float(clip.height), dtype=torch.float32, device=dev)
        Rw, Pw, sf = kin.fk(rr_t, rp_t, q_hat, Ht)
        kp3 = kin.keypoints(Rw, Pw, sf, Ht)
        if w_reproj > 0.0 and "kp2d" in inputs and "w2d" in inputs and "R_cw" in inputs and "t_cw" in inputs:
            R_cw_t = inputs["R_cw"][:T]
            t_cw_t = inputs["t_cw"][:T]
            pc = torch.einsum("tij,tkj->tki", R_cw_t, kp3) + t_cw_t[:, None, :]
            z_c = pc[..., 2].clamp(min=0.15)
            fa = inputs["f_t"][:T, None]
            ca = inputs["cx_t"][:T, None]
            da = inputs["cy_t"][:T, None]
            uv = torch.stack([fa * pc[..., 0] / z_c + ca, fa * pc[..., 1] / z_c + da], dim=-1)
            w2 = inputs["w2d"][:T]
            if float(w2.sum()) > 1.0:
                d2 = (uv - inputs["kp2d"][:T]).norm(dim=-1) / float(inputs.get("img_h", 1080.0))
                h2 = torch.where(d2 < 0.02, 0.5 * d2 * d2 / 0.02, d2 - 0.01)
                l_rep = (w2 * h2).sum() / w2.sum().clamp(min=1.0)
                loss_dict["reproj_2d"] = l_rep
                tot = tot + float(w_reproj) * l_rep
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
        est_w = max(64.0, float(np.median(cx_t)) * 2.0)
        est_h = max(64.0, float(np.median(cy_t)) * 2.0)
        inp = prepare_clip_inputs(kp2d, sc, f_t, cx_t, cy_t, kin, width=est_w, height=est_h, is_cnn=is_cnn, device=device)
        if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= set(z.files):
            from scipy.spatial.transform import Rotation as _Rot
            R_hw = _Rot.from_rotvec(np.asarray(z["head_rot_world"], float)).as_matrix()
            R_hc = _Rot.from_rotvec(np.asarray(z["head_rot_cam"], float)).as_matrix()
            R_cw = np.einsum("tij,tkj->tik", R_hc, R_hw)
            t_cw = np.asarray(z["head_pos_cam"], float) - np.einsum("tij,tj->ti", R_cw, np.asarray(z["head_pos_world"], float))
            inp["R_cw"] = torch.tensor(R_cw, dtype=torch.float32, device=device)
            inp["t_cw"] = torch.tensor(t_cw, dtype=torch.float32, device=device)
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


def discover_corpus_clips(
    clips_index_path: str | os.PathLike | None = None,
    extra_clips: Sequence[str | os.PathLike] | None = None,
    min_frames: int = 12,
    extra_boost: float = 2.0,
) -> tuple[list[pathlib.Path], list[float], list[str]]:
    """Načte celý korpus dostupných `.arrays.npz` klipů z `clips_index.json` + případné nové `extra_clips`.

    Vrací `(paths, weights, clip_ids)`:
      - deduplikované existující soubory `.arrays.npz`,
      - váhy vzorkování podle `quality_score` (nové/vybrané `extra_clips` mají `extra_boost` pro rychlé doučení
        při současném replay všech starších klipů proti zapomínání).
    """
    by_path: dict[str, tuple[pathlib.Path, float, str]] = {}

    if clips_index_path is not None:
        idx_p = pathlib.Path(clips_index_path)
        if idx_p.is_file():
            try:
                data = json.loads(idx_p.read_text(encoding="utf-8"))
                for c in data.get("clips", []):
                    ap = c.get("arrays_path", "")
                    if not ap:
                        continue
                    p = pathlib.Path(ap)
                    if not p.is_file():
                        continue
                    if int(c.get("frames", 0)) < int(min_frames):
                        continue
                    key = str(p.resolve())
                    q_sc = max(10.0, float(c.get("quality_score", 50.0)))
                    cid = str(c.get("id") or f"{p.parent.parent.name}/{p.stem}")
                    by_path[key] = (p, q_sc, cid)
            except Exception:
                pass

    for item in (extra_clips or []):
        if not item:
            continue
        p = pathlib.Path(item)
        if not p.is_file():
            continue
        key = str(p.resolve())
        if key in by_path:
            orig_p, orig_w, orig_id = by_path[key]
            by_path[key] = (orig_p, orig_w * float(extra_boost), orig_id)
        else:
            cid = f"{p.parent.parent.name}/{p.stem}" if p.parent.name == "segments" else p.stem
            by_path[key] = (p, 100.0 * float(extra_boost), cid)

    ordered = list(by_path.values())
    paths = [x[0] for x in ordered]
    weights = [x[1] for x in ordered]
    ids = [x[2] for x in ordered]
    return paths, weights, ids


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
    clip_weights: Sequence[float] | None = None,
    clip_ids: Sequence[str] | None = None,
    threads: int = 2,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Kumulativní učení/doučení FitNet nad seznamem klipů (`.arrays.npz`, dict nebo `(MotionClip, kp2d, score, cam)`).

    Volatelné přímo z CLI akce `train-nn` v `avatar-one-gui`. Pokud existuje `ckpt_in`, naváže na předchozí
    váhy i kumulativní statistiky (`total_steps`, `trained_clip_ids`, `runs`).
    """
    if not clips:
        raise ValueError("train_on_clips vyžaduje alespoň jeden klip")
    torch.set_num_threads(max(1, min(int(threads), 7)))
    torch.manual_seed(int(seed))
    kin = kin or Kin(device=device)

    resumed_from = ""
    if ckpt_in is not None and pathlib.Path(ckpt_in).exists():
        ck_meta = torch.load(ckpt_in, weights_only=False, map_location=device)
        model = FN.load_checkpoint(ck_meta, device=device)
        variant = str(ck_meta.get("variant", "gru-vec"))
        resumed_from = str(pathlib.Path(ckpt_in).resolve())
    else:
        variant = f"{FN.DEFAULT['core']}-{FN.DEFAULT['img']}"
        model = FN.build_model(FN.DEFAULT["core"], FN.DEFAULT["img"]).to(device)
        ck_meta = {"variant": variant}

    is_cnn = variant.endswith("cnn")
    samples = [_load_clip_sample(c, kin, is_cnn=is_cnn, device=device) for c in clips]
    if clip_weights is not None and len(clip_weights) == len(samples):
        w_arr = np.maximum(np.asarray(clip_weights, dtype=np.float64), 1e-3)
        probs = w_arr / w_arr.sum()
    else:
        probs = np.full(len(samples), 1.0 / len(samples), dtype=np.float64)

    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    rng = np.random.default_rng(int(seed))

    history: list[dict[str, float]] = []
    for step in range(1, int(steps) + 1):
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, int(steps) - 1)))
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * scale
        idx_s = int(rng.choice(len(samples), p=probs))
        inp, mc = samples[idx_s]
        metrics = train_step_teacher(model, opt, inp, mc, kin, w_q=w_q, w_contact=w_contact)
        metrics["step"] = float(step)
        history.append(metrics)
        if on_step is not None:
            on_step(step, int(steps), metrics)

    prev_cum = ck_meta.get("cumulative") if isinstance(ck_meta.get("cumulative"), dict) else {}
    prev_ids = set(prev_cum.get("trained_clip_ids", []))
    cur_ids = set(clip_ids) if clip_ids else {str(c) for c in clips if isinstance(c, (str, os.PathLike))}
    all_ids = sorted(prev_ids | cur_ids)
    total_steps = int(prev_cum.get("total_steps", 0)) + int(steps)
    runs = int(prev_cum.get("runs", 0)) + 1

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
            "cumulative": {
                "total_steps": total_steps,
                "runs": runs,
                "n_unique_clips": len(all_ids),
                "trained_clip_ids": all_ids,
            },
        }
        tmp = p_out.with_suffix(p_out.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p_out)
        out_path = str(p_out)

    return {
        "steps": int(steps),
        "total_steps": total_steps,
        "runs": runs,
        "n_clips": len(samples),
        "n_unique_clips": len(all_ids),
        "resumed_from": resumed_from,
        "loss_start": history[0]["total"],
        "loss_end": history[-1]["total"],
        "ckpt_out": out_path,
        "history": history,
    }
