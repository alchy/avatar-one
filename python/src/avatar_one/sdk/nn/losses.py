"""Ztrátové funkce pro učení a destilaci FitNet v `avatar-one` SDK (syntetika i `spacetime/1` učitel)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fn

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn import model as FN

NB, NG = len(FN.BONES), len(FN.BODY)


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.where(x.abs() < delta, 0.5 * x * x / delta, x.abs() - 0.5 * delta)


def pose_kp(kin: Kin, q: torch.Tensor, R: torch.Tensor, H: torch.Tensor, bone_log: torch.Tensor) -> torch.Tensor:
    """Body 3D vůči pánvi: q (...,40), R (...,3,3), H (B,), bone_log (B,12) → (...,25,3)."""
    sh = q.shape[:-1]
    B = sh[0]
    n = int(np.prod(sh))
    rep = n // B
    Hn = H[:, None].expand(B, rep).reshape(n)
    bn = torch.exp(bone_log)[:, None].expand(B, rep, NB).reshape(n, NB)
    Rw, Pw, sf = kin.fk(R.reshape(n, 3, 3), torch.zeros(n, 3, device=q.device), q.reshape(n, -1), Hn, bn)
    kp = kin.keypoints(Rw, Pw, sf, Hn) - Pw[:, :1]
    return kp.view(*sh, -1, 3)


def gauss_nll(mu: torch.Tensor, logsig: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    logsig = logsig.clamp(-6.0, 3.0)
    return (0.5 * ((x - mu) / torch.exp(logsig)) ** 2 + logsig).mean()


def synth_loss(model_out: dict, batch: dict, kin: Kin, w_smooth: float = 0.5) -> dict[str, torch.Tensor]:
    """Loss učení na syntetice se známou pravdou: uvolněný WTA (0,95 best + 0,05 avg), jistota, hloubka,
    pořadí v hloubce, hladkost, meze ROM, kamera, tvar a kontakty chodidel."""
    hyp = model_out["hyp"]
    B, T, K, _ = hyp.shape
    q, R, logz, ray, cl = FN.unpack(hyp)
    kp = pose_kp(kin, q, R, batch["H"], batch["bone"])
    gt = batch["kp_rel"][:, :, None]
    e = (kp - gt).norm(dim=-1).mean(-1)
    ea = (q - batch["q"][:, :, None]).abs().mean(-1)
    tot = e + 0.05 * ea
    win = tot.detach().argmin(-1)

    def gw(x):
        ix = win.view(B, T, 1, *([1] * (x.dim() - 3))).expand(B, T, 1, *x.shape[3:])
        return x.gather(2, ix).squeeze(2)

    L = {}
    L["pose"] = 0.95 * gw(tot).mean() + 0.05 * tot.mean()
    L["conf"] = 0.1 * Fn.cross_entropy(cl.reshape(-1, K), win.reshape(-1))
    L["depth"] = 0.5 * (gw(logz) - batch["root_logz"]).abs().mean() + 2.0 * (gw(ray) - batch["root_ray"]).abs().mean()
    o = model_out["order"].gather(2, win[..., None, None].expand(-1, -1, 1, len(FN.ORDER_PAIRS))).squeeze(2)
    bce = Fn.binary_cross_entropy_with_logits(o, batch["order"], reduction="none")
    m = batch["order_mask"]
    L["order"] = 0.1 * ((bce * (m + 0.1)).sum() / (m + 0.1).sum())
    kw = gw(kp)
    if T >= 3:
        acc_p = kw[:, 2:] - 2.0 * kw[:, 1:-1] + kw[:, :-2]
        acc_g = batch["kp_rel"][:, 2:] - 2.0 * batch["kp_rel"][:, 1:-1] + batch["kp_rel"][:, :-2]
        L["smooth"] = w_smooth * (acc_p - acc_g).norm(dim=-1).mean()
    qw = gw(q)
    L["rom"] = (torch.relu(kin.rom_lo - qw) + torch.relu(qw - kin.rom_hi)).mean()
    cf = model_out["camfix"]
    L["cam"] = 0.1 * gauss_nll(cf[:, :3], cf[:, 3:], batch["camfix"])
    tb = batch["bone"] - batch["shape_in"][:, :NB]
    tg = batch["girth"] - batch["shape_in"][:, NB:]
    L["bones"] = 0.1 * gauss_nll(model_out["bones"][:, :NB], model_out["bones"][:, NB:], tb)
    L["body"] = 0.1 * gauss_nll(model_out["body"][:, :NG], model_out["body"][:, NG:], tg)
    if "contact" in model_out and "contact" in batch:
        L["contact"] = 0.1 * Fn.binary_cross_entropy_with_logits(model_out["contact"], batch["contact"])
    L["total"] = sum(L.values())
    return L


def teacher_loss(model_out: dict, q_fit: torch.Tensor, contact_pts_canonical: torch.Tensor | None = None,
                 kin: Kin | None = None, w_q: float = 1.0, w_contact: float = 0.2,
                 w_smooth: float = 0.4, w_rom: float = 0.5) -> dict[str, torch.Tensor]:
    """Destilační loss M2 z čistého učitele `spacetime/1` (`MotionClip/1`).

    Učí WTA (0.95 nejlepší hypotéza + 0.05 průměr všech hypotéz), hlavičku jistoty `conf`
    (aby mezi snímky nepřeskakovaly hypotézy) a časovou plynulost rychlosti i zrychlení.
    `contact_pts_canonical` má kanonické pořadí `avatar-one`: `[heel_l, toe_l, heel_r, toe_r]`
    a automaticky se přemapuje na pořadí hlavy FitNet `[heel_l, heel_r, toe_l, toe_r]`.
    """
    q, _, _, _, cl = FN.unpack(model_out["hyp"])
    q0 = q[0]   # (T, K, D)
    cl0 = cl[0]  # (T, K)
    T, K, _ = q0.shape

    err_k = huber(q0 - q_fit[:, None, :], 0.1).mean(-1)  # (T, K)
    k_best = err_k.detach().argmin(-1)
    ar = torch.arange(T, device=q.device)
    q_best = q0[ar, k_best]
    probs = torch.softmax(cl0, dim=-1)
    q_hat = (probs[..., None] * q0).sum(dim=1)  # (T, D)

    L: dict[str, torch.Tensor] = {
        "teacher_q": w_q * (0.95 * err_k[ar, k_best].mean() + 0.05 * err_k.mean() + 0.35 * huber(q_hat - q_fit, 0.1).mean()),
        "teacher_conf": 0.15 * Fn.cross_entropy(cl0, k_best),
    }
    if T >= 2:
        # Plynulost výběru hypotézy i 1. derivace (rychlosti) úhlů brání skokům mezi snímky
        L["conf_smooth"] = 0.10 * (cl0[1:] - cl0[:-1]).pow(2).mean()
        if w_smooth > 0:
            qv_err = (q_hat[1:] - q_hat[:-1]) - (q_fit[1:] - q_fit[:-1])
            L["vel_smooth"] = (0.5 * w_smooth) * qv_err.pow(2).mean()
    if contact_pts_canonical is not None and "contact" in model_out:
        # kanonické [heel_l, toe_l, heel_r, toe_r] → model.CONTACT [heel_l, heel_r, toe_l, toe_r]
        c_model = contact_pts_canonical[:, [0, 2, 1, 3]].float()
        L["teacher_contact"] = w_contact * Fn.binary_cross_entropy_with_logits(model_out["contact"][0], c_model)
    if T >= 3 and w_smooth > 0:
        qa_hat = q_hat[2:] - 2.0 * q_hat[1:-1] + q_hat[:-2]
        qa_best = q_best[2:] - 2.0 * q_best[1:-1] + q_best[:-2]
        L["smooth"] = w_smooth * (0.6 * qa_hat.abs().mean() + 0.4 * qa_best.abs().mean())
    if kin is not None and w_rom > 0:
        L["rom"] = w_rom * (torch.relu(kin.rom_lo - q_hat) + torch.relu(q_hat - kin.rom_hi)).mean()
    L["total"] = sum(L.values())
    return L
