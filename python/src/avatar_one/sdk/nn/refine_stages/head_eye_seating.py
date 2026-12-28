"""Ukotvení 2D detekcí očí/nosu, potlačení COCO-midpoint krku a strop temene hlavy proti siluetě detektoru."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from avatar_one.sdk.body.mesh import extract_mesh_face_vids
from avatar_one.sdk.perception.masks import complete_mask_missing_limbs
from avatar_one.sdk.physics.contour_slices import compute_signed_distance_field


def extract_mesh_face_vids_torch(mesh, device: torch.device) -> dict[str, torch.Tensor]:
    """Vrátí slovník `{'eye_l', 'eye_r', 'nose'}` indexů vrcholů DQS meshe jako `torch.long` na `device`."""
    raw = extract_mesh_face_vids(mesh)
    return {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in raw.items()}


def hair_neck_zone_mask(mesh, device: torch.device) -> torch.Tensor:
    """Vrátí bool masku `(N_v,)` vrcholů hlavy, krku a horní hrany ramen/trapézů, kde vlasy ve videu
    často přesahují holý krk našeho meshe (zakázáno vtahovat ramena/hlavu dovnitř vlasové siluety)."""
    n_v = int(mesh.V0.shape[0])
    seg_names = list(getattr(mesh, "seg_names", ()))
    h0 = max(float(getattr(mesh, "h0", 1.68)), 0.5)
    top_band = (mesh.V0[:, 1] >= 0.78 * h0).to(device=device)
    if not seg_names or not hasattr(mesh, "dom"):
        return top_band
    hair_segs = {i for i, nm in enumerate(seg_names) if nm in ("head", "neck", "clavicle_l", "clavicle_r")}
    if not hair_segs:
        return top_band
    dom = mesh.dom.to(device=device)
    seg_m = torch.zeros(n_v, dtype=torch.bool, device=device)
    for si in hair_segs:
        seg_m |= dom == si
    return seg_m | top_band


def neck_clavicle_preserve_loss(q: torch.Tensor, kin) -> torch.Tensor:
    """Anatomická ochrana krku a klíčních kostí (aktivní na všech klipech vč. oříznutých):
    1) Zabraňuje S-prohnutí krku ('želví krk': `cervical_flexion > 0` + `atlanto_nod < 0`), které opticky schová krk pod bradu.
    2) Zabraňuje umělému krčení/hrbení ramen (`sternoclavicular_elevation` a `sternoclavicular_protraction`) do siluety vlasů.
    """
    dix = {d.name: i for i, d in enumerate(kin.t.dofs)}
    loss = q.new_zeros(())

    icf = dix.get("cervical_flexion")
    ian = dix.get("atlanto_nod")
    if icf is not None and ian is not None:
        q_cf = q[:, icf]
        q_an = q[:, ian]
        # Protisměrné S-zalomení (krk dopředu + lebka dozadu) zkracuje viditelný krk bez změny pohledu
        anti_s = F.relu(-q_cf * q_an) + 0.45 * (0.50 * q_cf - q_an).pow(2)
        loss = loss + 2.2 * anti_s.mean()
    if icf is not None:
        loss = loss + 0.85 * F.relu(q[:, icf].abs() - math.radians(7.0)).pow(2).mean()
    if ian is not None:
        loss = loss + 0.65 * F.relu(q[:, ian].abs() - math.radians(7.0)).pow(2).mean()

    for s in ("l", "r"):
        iel = dix.get(f"sternoclavicular_elevation_{s}")
        ipr = dix.get(f"sternoclavicular_protraction_{s}")
        isf = dix.get(f"shoulder_flexion_{s}")
        isa = dix.get(f"shoulder_abduction_{s}")
        # Přirozený zdvih klíční kosti povolíme jen při skutečně zvednuté paži nad rameno (> 55°)
        arm_up = q.new_zeros(len(q))
        if isf is not None:
            arm_up = torch.maximum(arm_up, q[:, isf])
        if isa is not None:
            arm_up = torch.maximum(arm_up, q[:, isa])
        allow_elev = math.radians(3.5) + 0.22 * F.relu(arm_up - math.radians(55.0))
        if iel is not None:
            shrug_up = F.relu(q[:, iel] - allow_elev)
            shrug_dn = F.relu(-q[:, iel] - math.radians(6.0))
            loss = loss + 2.4 * (shrug_up.pow(2) + 0.5 * shrug_dn.pow(2)).mean()
        if ipr is not None:
            hunch = F.relu(q[:, ipr].abs() - math.radians(5.0))
            loss = loss + 2.0 * hunch.pow(2).mean()
    return loss


def _suppress_coco_shoulder_neck(
    w_eff: torch.Tensor,
    w_raw: torch.Tensor,
    uv_t: torch.Tensor,
    hpx_col: torch.Tensor,
    ix: dict[str, int],
) -> None:
    """Utlumí detekci `neck`, pokud detektor (COCO-18/Halpe) klade krk přímo na spojnici ramen (o ~6.5 cm pod C7)."""
    if all(k in ix for k in ("neck", "shoulder_l", "shoulder_r")):
        i_nk, i_sl, i_sr = ix["neck"], ix["shoulder_l"], ix["shoulder_r"]
        sh_ok = (w_raw[:, i_nk] > 0.3) & (w_raw[:, i_sl] > 0.3) & (w_raw[:, i_sr] > 0.3)
        v_sh_mid = 0.5 * (uv_t[:, i_sl, 1] + uv_t[:, i_sr, 1])
        coco_neck = sh_ok & ((uv_t[:, i_nk, 1] - v_sh_mid).abs() < 0.026 * hpx_col)
        if bool(coco_neck.any()):
            w_eff[:, i_nk] = torch.where(coco_neck, w_eff[:, i_nk] * 0.12, w_eff[:, i_nk])


def apply_segment_face_weights(
    w_t: torch.Tensor,
    uv_t: torch.Tensor,
    hpx_t: torch.Tensor,
    ix: dict[str, int],
    any_cropped: bool,
    invis_lower_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Váhy 2D kloubů pro `refine_segment`: silné oči/nos/uši, utlumený syntetický `head_top` a COCO `neck`."""
    w_eff = w_t.clone()
    limb_boost = {
        "wrist_l": 2.0, "wrist_r": 2.0, "elbow_l": 1.6, "elbow_r": 1.6,
        "ankle_l": 1.6, "ankle_r": 1.6, "knee_l": 1.45, "knee_r": 1.45,
        "eye_l": 2.4, "eye_r": 2.4, "nose": 1.65, "ear_l": 1.35, "ear_r": 1.35,
        "head_top": 0.50, "shoulder_l": 1.35, "shoulder_r": 1.35,
    }
    for kname, mult in limb_boost.items():
        if kname in ix:
            ia_ = ix[kname]
            w_eff[:, ia_] = torch.where(w_t[:, ia_] > 0.35, w_eff[:, ia_] * float(mult), w_eff[:, ia_])
    _suppress_coco_shoulder_neck(w_eff, w_t, uv_t, hpx_t[:, 0], ix)
    if any_cropped:
        for kname in ("eye_l", "eye_r", "nose", "ear_l", "ear_r", "shoulder_l", "shoulder_r"):
            if kname in ix:
                ia_ = ix[kname]
                boost_c = 1.0 + 0.65 * invis_lower_t
                w_eff[:, ia_] = torch.where(w_t[:, ia_] > 0.35, w_eff[:, ia_] * boost_c, w_eff[:, ia_])
    w_eye_pair = (
        torch.minimum(w_t[:, ix["eye_l"]], w_t[:, ix["eye_r"]])
        if ("eye_l" in ix and "eye_r" in ix) else None
    )
    return w_eff, w_eye_pair


def eye_line_2d_loss(
    uv: torch.Tensor,
    uv_t: torch.Tensor,
    hpx_t: torch.Tensor,
    w_eye_pair: torch.Tensor | None,
    ix: dict[str, int],
) -> torch.Tensor:
    """Per-frame 2D ukotvení oční linie (sklon + IPD rozteč + svislá výška očí)."""
    if w_eye_pair is None or "eye_l" not in ix or "eye_r" not in ix:
        return uv.new_zeros(uv.shape[0])
    eye_ok = (w_eye_pair > 0.45).to(dtype=uv.dtype)
    if not bool((eye_ok > 0).any()):
        return uv.new_zeros(uv.shape[0])
    i_el, i_er = ix["eye_l"], ix["eye_r"]
    d_vec = ((uv[:, i_el] - uv[:, i_er]) - (uv_t[:, i_el] - uv_t[:, i_er])).norm(dim=-1) / hpx_t[:, 0]
    d_y = (0.5 * (uv[:, i_el, 1] + uv[:, i_er, 1]) - 0.5 * (uv_t[:, i_el, 1] + uv_t[:, i_er, 1])).abs() / hpx_t[:, 0]
    h_ev = torch.where(d_vec < 0.012, 0.5 * d_vec * d_vec / 0.012, d_vec - 0.006)
    h_ey = torch.where(d_y < 0.012, 0.5 * d_y * d_y / 0.012, d_y - 0.006)
    return eye_ok * w_eye_pair * (0.40 * h_ev + 0.50 * h_ey)


def cropped_upper_spine_loss(
    q: torch.Tensor,
    invis_lower_t: torch.Tensor,
    only_leg_idx: list[int],
    lumbar_idx: list[int],
    thoracic_ub_idx: list[int],
    neck_ub_idx: list[int],
) -> torch.Tensor:
    """Zabraňuje skládání neviditelných nohou i umělému +25° předklonu hlavy do kamery u oříznutých záběrů."""
    loss = 2.0 * (invis_lower_t[:, None] * q[:, only_leg_idx].pow(2)).mean()
    if lumbar_idx:
        loss = loss + 1.2 * (invis_lower_t[:, None] * q[:, lumbar_idx].pow(2)).mean()
    if thoracic_ub_idx:
        q_th_ex = torch.relu(q[:, thoracic_ub_idx].abs() - math.radians(5.0))
        loss = loss + 0.95 * (invis_lower_t[:, None] * q_th_ex.pow(2)).mean()
    if neck_ub_idx:
        q_nk_ex = torch.relu(q[:, neck_ub_idx].abs() - math.radians(6.5))
        loss = loss + 0.70 * (invis_lower_t[:, None] * q_nk_ex.pow(2)).mean()
    return loss


def apply_silhouette_face_weights(
    w_sub: torch.Tensor,
    uv_sub: torch.Tensor,
    hpx_sub: torch.Tensor,
    ix: dict[str, int],
) -> torch.Tensor:
    """Váhy klíčových bodů pro Kolo 2a/2b siluetového dotažení."""
    w_eff = w_sub.clone()
    boosts = (
        ("wrist_l", 2.0), ("wrist_r", 2.0), ("elbow_l", 1.6), ("elbow_r", 1.6),
        ("ankle_l", 1.5), ("ankle_r", 1.5),
        ("eye_l", 2.5), ("eye_r", 2.5), ("nose", 1.7), ("ear_l", 1.35), ("ear_r", 1.35),
        ("head_top", 0.45), ("shoulder_l", 1.30), ("shoulder_r", 1.30),
    )
    for kn_, m_ in boosts:
        if kn_ in ix:
            ki = ix[kn_]
            w_eff[:, ki] = torch.where(w_sub[:, ki] > 0.35, w_eff[:, ki] * float(m_), w_eff[:, ki])
    _suppress_coco_shoulder_neck(w_eff, w_sub, uv_sub, hpx_sub[:, 0], ix)
    return w_eff


def mesh_face_2d_loss(
    Vt: torch.Tensor,
    face_vids: dict[str, torch.Tensor],
    fa: torch.Tensor,
    ca: torch.Tensor,
    da: torch.Tensor,
    uv_sub: torch.Tensor | None,
    w_sub_raw: torch.Tensor | None,
    hpx_sub: torch.Tensor | None,
    ix: dict[str, int],
) -> torch.Tensor:
    """Přímé usazení skutečných 3D zornic (`IPD ~6.14 cm`) a špičky nosu DQS meshe (`Vt`) na 2D detekce."""
    if not face_vids or uv_sub is None or w_sub_raw is None or hpx_sub is None:
        return Vt.new_zeros(())
    terms: list[torch.Tensor] = []
    uv_eyes: dict[str, torch.Tensor] = {}
    for nm in ("eye_l", "eye_r", "nose"):
        if nm not in face_vids or nm not in ix:
            continue
        ki = ix[nm]
        wk = w_sub_raw[:, ki]
        if not bool((wk > 0.40).any()):
            continue
        p3 = Vt[:, face_vids[nm], :].mean(dim=1)
        zc = p3[:, 2].clamp(min=0.1)
        uv_m = torch.stack([fa[:, 0] * p3[:, 0] / zc + ca[:, 0], fa[:, 0] * p3[:, 1] / zc + da[:, 0]], dim=-1)
        uv_eyes[nm] = uv_m
        d = (uv_m - uv_sub[:, ki]).norm(dim=-1) / hpx_sub[:, 0]
        dy = (uv_m[:, 1] - uv_sub[:, ki, 1]).abs() / hpx_sub[:, 0]
        d_comb = 0.55 * d + 0.70 * dy
        hd = torch.where(d_comb < 0.014, 0.5 * d_comb * d_comb / 0.014, d_comb - 0.007)
        w_mult = 1.45 if nm.startswith("eye_") else 0.90
        ok_m = (wk > 0.40).to(dtype=Vt.dtype)
        terms.append(w_mult * (ok_m * wk * hd).sum() / (ok_m * wk).sum().clamp(min=1e-3))

    if "eye_l" in uv_eyes and "eye_r" in uv_eyes and "eye_l" in ix and "eye_r" in ix:
        w_pair = torch.minimum(w_sub_raw[:, ix["eye_l"]], w_sub_raw[:, ix["eye_r"]])
        ok_p = (w_pair > 0.45).to(dtype=Vt.dtype)
        if bool((ok_p > 0).any()):
            vec_m = uv_eyes["eye_l"] - uv_eyes["eye_r"]
            vec_gt = uv_sub[:, ix["eye_l"]] - uv_sub[:, ix["eye_r"]]
            d_vec = (vec_m - vec_gt).norm(dim=-1) / hpx_sub[:, 0]
            h_vec = torch.where(d_vec < 0.012, 0.5 * d_vec * d_vec / 0.012, d_vec - 0.006)
            terms.append(1.05 * (ok_p * w_pair * h_vec).sum() / (ok_p * w_pair).sum().clamp(min=1e-3))
    return torch.stack(terms).mean() if terms else Vt.new_zeros(())


def crown_top_seating_loss(
    v_j: torch.Tensor,
    z_j: torch.Tensor,
    y_top_gt: float,
    h_px_j: float,
    top_cropped: bool,
    upper_body_mask: torch.Tensor,
    w_fr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymetrický strop temene a ramen: přísně brání přečnívání meshe NAD horní okraj siluety detektoru."""
    if top_cropped or y_top_gt <= 0.5:
        return v_j.new_zeros(())
    vis = (z_j > 0.15) if w_fr is None else ((z_j > 0.15) & (w_fr > 0.25))
    if int(vis.sum()) < 16:
        return v_j.new_zeros(())
    hp = max(float(h_px_j), 24.0)
    v_vis = v_j[vis]
    # Ostrý (tau = 1.2 px) bezbiasový Boltzmannův odhad horního vrcholu projekce meshe (< 0.4 px od min(v_vis))
    w_top = torch.softmax(-v_vis / 1.2, dim=0)
    v_top_mesh = (w_top * v_vis).sum()
    over_top_pct = (float(y_top_gt) - v_top_mesh) * (100.0 / hp)  # > 0 => náš obrys trčí NAD obrys detektoru!
    l_over = F.relu(over_top_pct) ** 2
    ub_vis = vis & upper_body_mask
    if bool(ub_vis.any()):
        ub_over_pct = F.relu(float(y_top_gt) - v_j[ub_vis]) * (100.0 / hp)
        l_over = l_over + 0.85 * (ub_over_pct ** 2).mean()
    l_under = 0.08 * (F.relu(-over_top_pct - 3.0) ** 2)
    return 3.2 * l_over + l_under


def precompute_silhouette_targets(
    idx: list[int],
    frames: np.ndarray,
    masks: dict[int, np.ndarray],
    sc_m: float,
    pel_out: np.ndarray,
    f_t: np.ndarray,
    H: float,
    vis_lower_sil: np.ndarray,
    hpx_sil_est: np.ndarray | None,
    uv_obs: np.ndarray | None,
    w_obs: np.ndarray | None,
    ix_sil: dict[str, int],
    dev: torch.device,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor | None],
    list[float],
    list[float],
    list[float],
    list[float],
    list[tuple[bool, bool, bool, bool]],
    list[bool],
]:
    """Předvýpočet SDF polí, vnitřních bodů, horního okraje siluety `y_top_gt` a příznaků ořezu pro vybrané snímky."""
    sdf_tensors: list[torch.Tensor] = []
    inner_pts: list[torch.Tensor | None] = []
    h_px_list: list[float] = []
    w_mask_list: list[float] = []
    h_mask_list: list[float] = []
    y_top_gt_list: list[float] = []
    crop_borders_list: list[tuple[bool, bool, bool, bool]] = []
    is_cropped_list: list[bool] = []
    rng = np.random.default_rng(42)

    for i in idx:
        mb = np.asarray(masks[int(frames[i])]) > 0
        if uv_obs is not None and w_obs is not None:
            mb = complete_mask_missing_limbs(mb, uv_obs[i], w_obs[i], ix_sil, scale=sc_m)
        hm, wm = mb.shape[:2]
        ys_m, xs_m = np.nonzero(mb)
        y_top_gt_list.append(float(ys_m.min()) if len(ys_m) >= 10 else 0.0)
        h_mask = max(float(ys_m.max() - ys_m.min() + 1), 24.0) if len(ys_m) >= 10 else max(float(hm) * 0.5, 24.0)
        z_i = max(float(pel_out[i, 2]), 0.35)
        h_geom = float(f_t[i] * sc_m * float(H) / z_i)
        touch_t = bool(mb[:2, :].any())
        touch_b = bool(mb[-2:, :].any())
        touch_l = bool(mb[:, :2].any())
        touch_r = bool(mb[:, -2:].any())
        vl_i = float(vis_lower_sil[i])
        if vl_i >= 0.70 and h_mask >= 0.78 * h_geom:
            touch_b = False
        is_crop = (touch_t or touch_b or touch_l or touch_r) and (vl_i < 0.70 or h_mask < 0.78 * h_geom)
        is_cropped_list.append(is_crop)
        crop_borders_list.append((touch_t, touch_b, touch_l, touch_r) if is_crop else (False, False, False, False))

        if is_crop:
            h_anat = float(hpx_sil_est[i]) if hpx_sil_est is not None else h_geom
            h_px = max(h_mask, h_anat, 0.75 * h_geom)
            sdf = compute_signed_distance_field(mb, open_borders=True, norm_height=h_px) * 100.0
        else:
            h_px = h_mask
            sdf = compute_signed_distance_field(mb) * 100.0
        sdf_tensors.append(torch.as_tensor(sdf, dtype=torch.float32, device=dev)[None, None])
        h_px_list.append(h_px)
        w_mask_list.append(float(wm))
        h_mask_list.append(float(hm))
        if len(ys_m) >= 32:
            ok_in = np.ones(len(ys_m), dtype=bool)
            # Vynechat horní pásmo hlavy a krku (kde rozpuštěné vlasy rozšiřují GT masku kolem holého krku našeho meshe)
            y_hair_cut = float(ys_m.min()) + 0.25 * float(h_mask)
            ok_in &= ys_m >= y_hair_cut
            if is_crop:
                bm_px = max(4, int(round(0.03 * min(hm, wm))))
                if touch_t:
                    ok_in &= ys_m >= bm_px
                if touch_b:
                    ok_in &= ys_m < hm - bm_px
                if touch_l:
                    ok_in &= xs_m >= bm_px
                if touch_r:
                    ok_in &= xs_m < wm - bm_px
            ys_use, xs_use = (ys_m[ok_in], xs_m[ok_in]) if int(ok_in.sum()) >= 32 else (ys_m, xs_m)
            take = rng.choice(len(ys_use), size=min(120, len(ys_use)), replace=False)
            pts = np.stack([xs_use[take].astype(np.float32), ys_use[take].astype(np.float32)], axis=-1)
            inner_pts.append(torch.as_tensor(pts, dtype=torch.float32, device=dev))
        else:
            inner_pts.append(None)

    return (
        sdf_tensors,
        inner_pts,
        h_px_list,
        w_mask_list,
        h_mask_list,
        y_top_gt_list,
        crop_borders_list,
        is_cropped_list,
    )
