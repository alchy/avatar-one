"""Anatomické posturální a rovnovážné priory pro IK doladění (`refine_segment` a `refine_shape_silhouette`)."""

from __future__ import annotations

import math

import numpy as np
import torch

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.nn.anchor_propagate import standing_floor_weights
from avatar_one.sdk.nn.foot_turn_anchors import (
    _morph_clean,
    _normalize_floor_n,
)


def _vertical_balance_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    floor_n_t: torch.Tensor,
    w_bal: torch.Tensor | None = None,
    deadzone_m: float = 0.04,
) -> torch.Tensor:
    """Vertikální rovnováha: projekce těžiště (CoM) podél `floor_n_t` na rovinu podlahy nad oporu chodidel.

    Penalizuje odchylku těžiště od středu opory chodidel přesahující `deadzone_m` (výchozí 4 cm).
    """
    req_com = ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "head_top", "knee_l", "knee_r")
    if any(k not in ix for k in req_com):
        return kp3.new_zeros(())
    if all(k in ix for k in ("heel_l", "heel_r", "toe_l", "toe_r")):
        foot_mid = 0.35 * (kp3[:, ix["heel_l"]] + kp3[:, ix["heel_r"]]) + 0.15 * (
            kp3[:, ix["toe_l"]] + kp3[:, ix["toe_r"]]
        )
    elif "ankle_l" in ix and "ankle_r" in ix:
        foot_mid = 0.5 * (kp3[:, ix["ankle_l"]] + kp3[:, ix["ankle_r"]])
    else:
        return kp3.new_zeros(())

    com = (
        0.17 * kp3[:, ix["hip_l"]] + 0.17 * kp3[:, ix["hip_r"]]
        + 0.17 * kp3[:, ix["shoulder_l"]] + 0.17 * kp3[:, ix["shoulder_r"]]
        + 0.08 * kp3[:, ix["head_top"]]
        + 0.12 * kp3[:, ix["knee_l"]] + 0.12 * kp3[:, ix["knee_r"]]
    )
    diff = com - foot_mid  # (T, 3)
    diff_n = (diff * floor_n_t[None, :]).sum(dim=-1, keepdim=True)
    diff_horiz = diff - diff_n * floor_n_t[None, :]
    dist_horiz = torch.sqrt((diff_horiz * diff_horiz).sum(dim=-1) + 1e-8)
    excess = torch.relu(dist_horiz - float(deadzone_m))
    if w_bal is not None:
        return (w_bal * excess.pow(2)).sum() / w_bal.sum().clamp(min=1.0)
    return excess.pow(2).mean()


def _posture_prior_losses(
    q: torch.Tensor,
    kin: Kin,
    standing_t: torch.Tensor | None = None,
    kp3: torch.Tensor | None = None,
    ix: dict[str, int] | None = None,
    fn_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anatomické posturální priory: (hip_hyperextension, relaxed_arm, torso_twist)."""
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    zero = q.new_zeros(())

    # 1) Stojící hyperextenze kyčle (záklon < -4° při téměř propnutém koleni < 20°)
    l_hip = zero
    w_stand = (0.5 + 0.5 * standing_t) if standing_t is not None else None
    ws = standing_t if standing_t is not None else torch.ones(len(q), dtype=q.dtype, device=q.device)
    for s in ("l", "r"):
        ihf, ikf = dix.get(f"hip_flexion_{s}"), dix.get(f"knee_flexion_{s}")
        if ihf is not None and ikf is not None:
            straight_w = torch.clamp(1.0 - torch.relu(q[:, ikf]) / math.radians(20.0), 0.0, 1.0)
            hyp = torch.relu(-q[:, ihf] - math.radians(4.0))
            term = straight_w * hyp.pow(2)
            if w_stand is not None:
                term = term * w_stand
            l_hip = l_hip + term.mean()

    # 2) Prior uvolněných paží jen pro skutečně svisle spuštěné paže (drop > 18 cm, dffbf4c) bez boje s gesty
    l_arm = zero
    for s in ("l", "r"):
        ief = dix.get(f"elbow_flexion_{s}")
        isf = dix.get(f"shoulder_flexion_{s}")
        ipr = dix.get(f"sternoclavicular_protraction_{s}")
        if kp3 is not None and ix is not None and fn_t is not None and f"elbow_{s}" in ix and f"wrist_{s}" in ix:
            drop = ((kp3[:, ix[f"elbow_{s}"]] - kp3[:, ix[f"wrist_{s}"]]) * fn_t[None, :]).sum(dim=-1)
            w_hang = (torch.sigmoid(15.0 * (drop - 0.18)) * ws).detach()
            if ief is not None:
                l_arm = l_arm + (w_hang * torch.relu(q[:, ief] - math.radians(15.0)).pow(2)).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * (w_hang * torch.relu(q[:, isf] - math.radians(15.0)).pow(2)).mean()
        else:
            if ief is not None:
                l_arm = l_arm + torch.relu(q[:, ief] - math.radians(15.0)).pow(2).mean()
            if isf is not None:
                l_arm = l_arm + 0.6 * torch.relu(q[:, isf] - math.radians(15.0)).pow(2).mean()
        if ipr is not None:
            l_arm = l_arm + 1.5 * (ws * torch.relu(q[:, ipr].abs() - math.radians(6.0)).pow(2)).mean()

    # 3) Penalizace nadměrného celkového zkroucení trupu (|lumbar_twist + thoracic_twist| > 15°)
    l_twist = zero
    ilt, itt = dix.get("lumbar_twist"), dix.get("thoracic_twist")
    if ilt is not None and itt is not None:
        tot_tw = q[:, ilt] + q[:, itt]
        l_twist = torch.relu(tot_tw.abs() - math.radians(15.0)).pow(2).mean()

    return l_hip, l_arm, l_twist


def _standing_floor_weight(
    kp3_np: np.ndarray,
    q_np: np.ndarray,
    ix: dict[str, int],
    dof_ix: dict[str, int],
    floor_n: np.ndarray | None = None,
    kind: str = "",
) -> float:
    """Určí váhu podlahy a stojící olovnice ∈ [0.05, 1.0]: 1.0 pro stání/chůzi, 0.05–0.15 pro sed, kladinu či akrobacii."""
    return standing_floor_weights(kp3_np, q_np, ix, dof_ix, _normalize_floor_n(floor_n), kind=kind)[0]


def _torso_twist_loss(
    kp3: torch.Tensor,
    ix: dict[str, int],
    fn_t: torch.Tensor,
    deadzone_deg: float = 10.0,
) -> torch.Tensor:
    """Půdorysné srovnání ramen vůči pánvi kolem `fn_t` (z ithaca-avatar4 6eb7f35):
    mrtvá zóna ±10° pro přirozenou chůzi; přetrvávající zkroucení v klouzavém okně 15 snímků dostává až 5× trest.
    """
    if not all(k in ix for k in ("shoulder_l", "shoulder_r", "hip_l", "hip_r")):
        return kp3.new_zeros(())
    sh = kp3[:, ix["shoulder_l"]] - kp3[:, ix["shoulder_r"]]
    hp = kp3[:, ix["hip_l"]] - kp3[:, ix["hip_r"]]
    sh_h = sh - (sh * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    hp_h = hp - (hp * fn_t[None, :]).sum(dim=-1, keepdim=True) * fn_t[None, :]
    cr = torch.cross(hp_h, sh_h, dim=-1)
    sin_a = (cr * fn_t[None, :]).sum(dim=-1)
    cos_a = (hp_h * sh_h).sum(dim=-1)
    ang = torch.atan2(sin_a, cos_a + 1e-8).abs()
    ex = torch.relu(ang - math.radians(deadzone_deg))
    if len(ex) >= 5:
        k = min(15, len(ex))
        pad = k // 2
        ex_pad = torch.nn.functional.pad(ex[None, None, :], (pad, k - 1 - pad), mode="replicate")
        pers = torch.nn.functional.avg_pool1d(ex_pad, kernel_size=k, stride=1)[0, 0]
        mult = 1.0 + 4.0 * torch.clamp(pers / math.radians(15.0), 0.0, 1.0)
        return (mult * ex.pow(2)).mean()
    return ex.pow(2).mean()


def _clamp_dpel(d: torch.Tensor) -> torch.Tensor:
    """Clamp dpel XZ ±3 cm, Y ±6 cm (d0bc98c: brání horizontálnímu ujíždění pánve při boční chůzi!)."""
    return torch.stack([d[:, 0].clamp(-0.03, 0.03), d[:, 1].clamp(-0.06, 0.06), d[:, 2].clamp(-0.03, 0.03)], dim=-1)


__all__ = [
    "_clamp_dpel",
    "_morph_clean",
    "_normalize_floor_n",
    "_posture_prior_losses",
    "_standing_floor_weight",
    "_torso_twist_loss",
    "_vertical_balance_loss",
]
