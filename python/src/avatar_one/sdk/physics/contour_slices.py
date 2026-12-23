"""Diferencovatelné měření částí těla (6 zón), 32 vodorovných + 16 vertikálních řezů a exponenciální agregace snímků.

Poskytuje:
  1. `exp_frame_aggregate`: místo prostého průměru přes snímky exponenciálně penalizuje snímky
     vyskakující nad medián sekvence i prudké mezisnímkové skoky `|L[t+1] - L[t]|`.
  2. `vertex_part_indices`: rozdělení vrcholů DQS meshe do 6 částí těla
     (`0=hlava`, `1=trup`, `2=nadlokti`, `3=predlokti`, `4=stehna`, `5=lytka`).
  3. `part_and_slice_contour_loss_torch`:
     - `casti_exp`: každá z 6 částí těla se měří zvlášť (přečnívání + okrajová odchylka od SDF kontury)
       s exponenciálním postihem,
     - `rezy_exp`: 32 vodorovných řezů (`rezy`) + 16 vertikálních řezů (`rezy_v`) s exponenciálním
       postihem za velkou lokální odchylku (`> 3 %` výšky) i za prudký skok mezi sousedními řezy (`> 2 %` výšky).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PART_NAMES: tuple[str, ...] = ("hlava", "trup", "nadlokti", "predlokti", "stehna", "lytka")


def exp_frame_aggregate(
    per_frame_loss: torch.Tensor,
    alpha: float = 2.5,
    jump_alpha: float = 3.0,
    w_spike: float = 0.5,
    w_jump: float = 0.35,
) -> torch.Tensor:
    """Exponenciální agregace ztráty přes snímky `(T,)`:
    průměr + exponenciální penalizace snímků nad mediánem + exponenciální penalizace prudkých skoků `|L[t+1] - L[t]|`.
    """
    L = per_frame_loss.reshape(-1)
    T = int(L.numel())
    if T == 0:
        return per_frame_loss.new_zeros(())
    if T == 1:
        return L[0]

    base = L.mean()
    med = L.detach().median()
    scale = med.abs().clamp(min=1e-2)
    # Snímky vyskakující nad medián sekvence dostávají exponenciální postih
    spike_ex = F.relu((L - med) / scale)
    l_spike = (torch.expm1(torch.clamp(float(alpha) * spike_ex, 0.0, 4.0)) * scale).mean()

    # Prudké mezisnímkové skoky |L[t+1] - L[t]|
    dL = (L[1:] - L[:-1]).abs()
    d_med = dL.detach().median()
    jump_ex = F.relu((dL - d_med) / scale)
    l_jump = (torch.expm1(torch.clamp(float(jump_alpha) * jump_ex, 0.0, 4.0)) * scale).mean()

    return base + float(w_spike) * l_spike + float(w_jump) * l_jump


def _seg_name_to_part_id(seg_name: str) -> int:
    s = seg_name.lower()
    if any(k in s for k in ("head", "neck", "hlava", "krk")):
        return 0  # hlava
    if any(k in s for k in ("upperarm", "upper_arm", "nadlokti")):
        return 2  # nadlokti
    if any(k in s for k in ("forearm", "hand", "wrist", "predlokti", "ruka")):
        return 3  # predlokti
    if any(k in s for k in ("thigh", "stehno")):
        return 4  # stehna
    if any(k in s for k in ("shin", "shank", "calf", "foot", "ankle", "holeň", "lytko", "chodidlo")):
        return 5  # lytka
    return 1      # trup (pelvis, spine, lumbar, thoracic, clavicle)


def vertex_part_indices(mesh) -> torch.Tensor:
    """Vrátí `(N_v,)` int64 indexy 6 částí těla (`0..5`) podle dominantní skinningové kosti každého vrcholu."""
    seg_names = list(getattr(mesh, "seg_names", ()))
    if not seg_names:
        n_v = int(mesh.V0.shape[0])
        return torch.ones(n_v, dtype=torch.long, device=mesh.V0.device)

    seg_to_part = torch.tensor([_seg_name_to_part_id(nm) for nm in seg_names], dtype=torch.long, device=mesh.V0.device)
    if hasattr(mesh, "w") and hasattr(mesh, "bi"):
        # Sparse top-k skinning weights (N_v, K) + bone indices (N_v, K)
        dom = mesh.w.argmax(dim=-1)
        dom_bone = mesh.bi[torch.arange(mesh.bi.shape[0], device=mesh.V0.device), dom]
        return seg_to_part[dom_bone.clamp(0, len(seg_to_part) - 1)]
    if hasattr(mesh, "W"):
        dom_bone = mesh.W.argmax(dim=-1)
        return seg_to_part[dom_bone.clamp(0, len(seg_to_part) - 1)]
    n_v = int(mesh.V0.shape[0])
    return torch.ones(n_v, dtype=torch.long, device=mesh.V0.device)


def part_and_slice_contour_loss_torch(
    u: torch.Tensor,
    v: torch.Tensor,
    sdf_pct: torch.Tensor,
    w_rim: torch.Tensor,
    part_idx: torch.Tensor | None = None,
    n_horiz: int = 32,
    n_vert: int = 16,
    slice_thr_pct: float = 3.0,
    jump_thr_pct: float = 2.0,
    exp_alpha: float = 0.45,
    vertex_weight: torch.Tensor | None = None,
    under_weight: float = 0.45,
) -> dict[str, torch.Tensor]:
    """Diferencovatelný loss pro 6 částí těla (`casti_exp`) + 32 vodorovných a 16 vertikálních řezů (`rezy_exp`).

    Parametry:
      u, v: `(N_v,)` 2D projekce vrcholů v pixelech kamery.
      sdf_pct: `(N_v,)` znaménková vzdálenost od GT obrysu v **procentech výšky postavy** (`> 0` vně, `< 0` uvnitř).
      w_rim: `(N_v,)` váha obrysových vrcholů (`exp(-(n_z/0.25)^2)`).
      part_idx: `(N_v,)` indexy částí těla `0..5` (`hlava, trup, nadlokti, predlokti, stehna, lytka`).
      vertex_weight: volitelná `(N_v,)` hladká váha viditelnosti vrcholu v záběru (např. soft-frustum ∈ [0, 1]).
        Části těla s celkovou vahou `< 4.0` jsou přeskočeny (neviditelné nohy mimo záběr se nepenalizují).
      under_weight: váha penalizace nedoplnění řezů `nedoplni_rezy` (u oříznutých záběrů lze utlumit).
    """
    zero = sdf_pct.new_zeros(())
    vw = vertex_weight if (vertex_weight is not None and len(vertex_weight) == len(sdf_pct)) else None

    # 1) Části těla zvlášť (přečnívání + okrajová odchylka od kontury) -> casti_exp
    casti_terms: list[torch.Tensor] = []
    if part_idx is not None and len(part_idx) == len(sdf_pct):
        for pid in range(len(PART_NAMES)):
            pm = part_idx == pid
            if int(pm.sum()) < 8:
                continue
            sdf_p = sdf_pct[pm]
            if vw is not None:
                vw_p = vw[pm]
                vw_sum = vw_p.sum()
                if float(vw_sum.detach().item()) < 4.0:
                    continue
                wr_p = w_rim[pm] * vw_p
                rim_err = (wr_p * sdf_p.abs()).sum() / wr_p.sum().clamp(min=1e-3)
                over_err = (vw_p * F.relu(sdf_p)).sum() / vw_sum.clamp(min=1e-3)
            else:
                wr_p = w_rim[pm]
                rim_err = (wr_p * sdf_p.abs()).sum() / wr_p.sum().clamp(min=1e-3)
                over_err = F.relu(sdf_p).mean()
            part_err = rim_err + 0.6 * over_err
            ex_p = F.relu(part_err - float(slice_thr_pct))
            casti_terms.append(torch.expm1(torch.clamp(float(exp_alpha) * ex_p, 0.0, 4.0)))
    casti_exp = torch.stack(casti_terms).mean() if casti_terms else zero

    # 2) Řezy: 32 vodorovných řezů (`rezy` podél v) + 16 vertikálních řezů (`rezy_v` podél u)
    #    Symetrické nedoplnění (`nedoplni_rezy`) proti „skrčení“ avatara
    def _axis_slices_exp(coord: torch.Tensor, n_bins: int) -> tuple[torch.Tensor, torch.Tensor]:
        if len(coord) < 16 or n_bins < 2:
            return zero, zero
        if vw is not None:
            vis_m = vw.detach() > 0.25
            if int(vis_m.sum()) < 16:
                return zero, zero
            c_ref = coord.detach()[vis_m]
        else:
            c_ref = coord.detach()
        c_min = c_ref.min()
        c_max = c_ref.max()
        span = (c_max - c_min).clamp(min=1.0)
        bin_id = torch.clamp(((coord.detach() - c_min) / span * float(n_bins)).long(), 0, n_bins - 1)

        slice_errs: list[torch.Tensor] = []
        under_errs: list[torch.Tensor] = []
        for b in range(n_bins):
            bm = bin_id == b
            if int(bm.sum()) < 4:
                continue
            sdf_b = sdf_pct[bm]
            if vw is not None:
                vw_b = vw[bm]
                vw_b_sum = vw_b.sum()
                if float(vw_b_sum.detach().item()) < 2.0:
                    continue
                wr_b = w_rim[bm] * vw_b
                err_b = (
                    (wr_b * sdf_b.abs()).sum() / wr_b.sum().clamp(min=1e-3)
                    + 0.5 * (vw_b * F.relu(sdf_b)).sum() / vw_b_sum.clamp(min=1e-3)
                )
                under_b = (wr_b * F.relu(-sdf_b - 1.2)).sum() / wr_b.sum().clamp(min=1e-3)
            else:
                wr_b = w_rim[bm]
                err_b = (wr_b * sdf_b.abs()).sum() / wr_b.sum().clamp(min=1e-3) + 0.5 * F.relu(sdf_b).mean()
                under_b = (wr_b * F.relu(-sdf_b - 1.2)).sum() / wr_b.sum().clamp(min=1e-3)
            slice_errs.append(err_b)
            under_errs.append(under_b)
        if not slice_errs:
            return zero, zero
        se = torch.stack(slice_errs)  # (M,)
        ue = torch.stack(under_errs)  # (M,)
        # Lokální odchylka řezu > 3 % výšky
        loc_ex = F.relu(se - float(slice_thr_pct))
        l_loc = torch.expm1(torch.clamp(float(exp_alpha) * loc_ex, 0.0, 4.0)).mean()
        # Prudký skok mezi sousedními řezy > 2 % výšky
        if len(se) >= 2:
            jump_ex = F.relu((se[1:] - se[:-1]).abs() - float(jump_thr_pct))
            l_jmp = torch.expm1(torch.clamp(float(exp_alpha) * 1.2 * jump_ex, 0.0, 4.0)).mean()
        else:
            l_jmp = zero
        return l_loc + 0.7 * l_jmp, ue.mean()

    rezy_h, under_h = _axis_slices_exp(v, int(n_horiz))
    rezy_v, under_v = _axis_slices_exp(u, int(n_vert))
    nedoplni_rezy = 0.6 * under_h + 0.4 * under_v
    rezy_exp = 0.6 * rezy_h + 0.4 * rezy_v + float(under_weight) * nedoplni_rezy

    return {
        "casti_exp": casti_exp,
        "rezy_h": rezy_h,
        "rezy_v": rezy_v,
        "nedoplni_rezy": nedoplni_rezy,
        "rezy_exp": rezy_exp,
    }


# Segmentově citlivé váhy a exponenciální strmosti pro únik (průnik) projekce avatara ven za konturu
# Pořadí odpovídá PART_NAMES: ("hlava", "trup", "nadlokti", "predlokti", "stehna", "lytka")
SEGMENT_ESCAPE_WEIGHTS: tuple[float, ...] = (1.80, 1.60, 1.15, 1.10, 1.35, 1.45)
SEGMENT_ESCAPE_ALPHA: tuple[float, ...] = (45.0, 40.0, 32.0, 30.0, 36.0, 38.0)


def keypoint_part_indices(kp_names: list[str] | tuple[str, ...]) -> list[int]:
    """Namapuje názvy kloubů (`kp_names`) na 6 anatomických segmentů (`PART_NAMES` 0..5)."""
    out: list[int] = []
    for nm in kp_names:
        s = nm.lower()
        if any(k in s for k in ("head", "nose", "eye", "ear", "neck")):
            out.append(0)  # hlava
        elif any(k in s for k in ("shoulder", "elbow")):
            out.append(2)  # nadlokti
        elif any(k in s for k in ("wrist", "hand")):
            out.append(3)  # predlokti
        elif any(k in s for k in ("hip", "knee")):
            out.append(4)  # stehna
        elif any(k in s for k in ("ankle", "heel", "toe", "foot")):
            out.append(5)  # lytka
        else:
            out.append(1)  # trup
    return out


def compute_outer_distance_field(mask: np.ndarray) -> np.ndarray:
    """Spočítá vnější vzdálenostní pole `d_out_norm (H, W)` float32:
      - uvnitř kontury `0.0`,
      - vně kontury vzdálenost od hrany kontury normovaná výškou siluety `H_sil`.
    """
    import cv2

    m_bin = (np.asarray(mask) > 0).astype(np.uint8)
    H, W = m_bin.shape[:2]
    ys = np.where(m_bin.any(axis=1))[0]
    h_sil = float(max(int(ys[-1] - ys[0] + 1), 16)) if len(ys) >= 2 else float(max(H * 0.65, 16.0))
    inv = (1 - m_bin).astype(np.uint8)
    d_out_px = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
    return (d_out_px / h_sil).astype(np.float32)


def compute_signed_distance_field(
    mask: np.ndarray,
    open_borders: bool = False,
    norm_height: float | None = None,
) -> np.ndarray:
    """Spočítá znaménkové vzdálenostní pole `sdf_norm (H, W)` float32 normované výškou siluety:
      - `< 0` uvnitř kontury (hloubka v měkkých tkáních),
      - `0` na hraně kontury,
      - `> 0` vně kontury.

    Při `open_borders=True` jsou hrany obrazu, kterých se maska dotýká (oříznutý záběr),
    před `distanceTransform` doplněny replikací (~25 % rozměru) a poté oříznuty zpět,
    takže okraj snímku není považován za obrys těla.
    """
    import cv2

    m_bin = (np.asarray(mask) > 0).astype(np.uint8)
    H, W = m_bin.shape[:2]
    if norm_height is not None and float(norm_height) > 1.0:
        h_sil = float(norm_height)
    else:
        ys = np.where(m_bin.any(axis=1))[0]
        h_sil = float(max(int(ys[-1] - ys[0] + 1), 16)) if len(ys) >= 2 else float(max(H * 0.65, 16.0))

    if open_borders and H >= 4 and W >= 4:
        pad_sz = max(24, int(round(0.25 * max(H, W))))
        pad_t = pad_sz if bool(m_bin[:2, :].any()) else 0
        pad_b = pad_sz if bool(m_bin[-2:, :].any()) else 0
        pad_l = pad_sz if bool(m_bin[:, :2].any()) else 0
        pad_r = pad_sz if bool(m_bin[:, -2:].any()) else 0
        if pad_t or pad_b or pad_l or pad_r:
            m_work = m_bin.copy()
            if pad_t:
                m_work[0, :] |= m_work[1, :]
            if pad_b:
                m_work[-1, :] |= m_work[-2, :]
            if pad_l:
                m_work[:, 0] |= m_work[:, 1]
            if pad_r:
                m_work[:, -1] |= m_work[:, -2]
            m_pad = cv2.copyMakeBorder(m_work, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            d_out_p = cv2.distanceTransform((1 - m_pad).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            d_in_p = cv2.distanceTransform(m_pad, cv2.DIST_L2, 5).astype(np.float32)
            d_out = d_out_p[pad_t:pad_t + H, pad_l:pad_l + W]
            d_in = d_in_p[pad_t:pad_t + H, pad_l:pad_l + W]
            return ((d_out - d_in) / h_sil).astype(np.float32)

    d_out = cv2.distanceTransform((1 - m_bin).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    d_in = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5).astype(np.float32)
    return ((d_out - d_in) / h_sil).astype(np.float32)


def skeleton_inside_margin_loss_torch(
    uv: torch.Tensor,
    sdf_norm: torch.Tensor,
    img_w: float,
    img_h: float,
    margin_norm: float = 0.012,
) -> torch.Tensor:
    """Pravidlo 3 (`kostra`): kontroluje, zda 3D kostra leží uvnitř siluety s rezervou měkkých tkání (`sdf <= -margin`)."""
    T, N, _ = uv.shape
    if T == 0 or N == 0:
        return uv.new_zeros(())
    gx = (uv[..., 0] / max(float(img_w) - 1.0, 1.0)) * 2.0 - 1.0
    gy = (uv[..., 1] / max(float(img_h) - 1.0, 1.0)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (T, N, 1, 2)
    field = sdf_norm.unsqueeze(1).to(dtype=uv.dtype, device=uv.device)
    sdf_v = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).squeeze(-1)
    # Kladná hodnota znamená, že kloub vylezl z bezpečné rezervy uvnitř měkkých tkání k hraně nebo ven!
    ex = F.relu(sdf_v + float(margin_norm))
    return (ex * ex).mean()


def segment_contour_escape_loss_torch(
    uv: torch.Tensor,
    d_out_norm: torch.Tensor,
    part_ids: torch.Tensor,
    img_w: float,
    img_h: float,
    *,
    seg_weights: tuple[float, ...] = SEGMENT_ESCAPE_WEIGHTS,
    seg_alphas: tuple[float, ...] = SEGMENT_ESCAPE_ALPHA,
    max_exp_arg: float = 5.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Segmentově citlivý exponenciální loss za průnik/únik projekce avatara ven za konturu:

      - `uv`: `(T, N, 2)` 2D projekce bodů avatara v souřadnicích `img_w × img_h`.
      - `d_out_norm`: `(T, H, W)` vnější vzdálenostní pole (0 uvnitř kontury, >0 roste se vzdáleností úniku).
      - `part_ids`: `(N,)` int64 ID anatomického segmentu (0..5: hlava, trup, nadlokti, predlokti, stehna, lytka).

    Každý bod mimo konturu dostává `w_seg * (exp(clamp(alpha_seg * d_esc, 0, max_exp_arg)) - 1)`.
    Vrací `(total_loss, per_segment_dict)`.
    """
    T, N, _ = uv.shape
    if T == 0 or N == 0:
        return uv.new_zeros(()), {}

    gx = (uv[..., 0] / max(float(img_w) - 1.0, 1.0)) * 2.0 - 1.0
    gy = (uv[..., 1] / max(float(img_h) - 1.0, 1.0)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (T, N, 1, 2)
    field = d_out_norm.unsqueeze(1).to(dtype=uv.dtype, device=uv.device)  # (T, 1, H, W)
    d_esc = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).squeeze(-1)  # (T, N)
    d_esc = F.relu(d_esc)

    per_part: dict[str, float] = {}
    tot = uv.new_zeros(())
    n_active = 0
    for pid, pname in enumerate(PART_NAMES):
        pm = part_ids == pid
        if not bool(pm.any()):
            continue
        w_s = float(seg_weights[pid])
        a_s = float(seg_alphas[pid])
        d_p = d_esc[:, pm]  # (T, N_p)
        l_p = w_s * torch.expm1(torch.clamp(a_s * d_p, 0.0, float(max_exp_arg))).mean()
        tot = tot + l_p
        n_active += 1
        per_part[pname] = round(float(l_p.detach().cpu().item()), 4)
    if n_active > 0:
        tot = tot / float(n_active)
    return tot, per_part


__all__ = [
    "PART_NAMES",
    "SEGMENT_ESCAPE_ALPHA",
    "SEGMENT_ESCAPE_WEIGHTS",
    "_seg_name_to_part_id",
    "compute_outer_distance_field",
    "compute_signed_distance_field",
    "exp_frame_aggregate",
    "keypoint_part_indices",
    "part_and_slice_contour_loss_torch",
    "segment_contour_escape_loss_torch",
    "skeleton_inside_margin_loss_torch",
    "vertex_part_indices",
]
