"""Mapa chůze / došlapy chodidel (`footprint_map_loss_*`) a rovnováha obráceného kyvadla se závažími na zápěstích."""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def extract_footprints_and_loss_np(
    kp3d: np.ndarray,
    kp_names: Sequence[str],
    contact_feet: np.ndarray | None = None,
    fps: float = 30.0,
    horiz_axes: tuple[int, int] = (0, 2),
    up_axis: int = 1,
) -> tuple[float, list[dict], dict]:
    """Vypočte **Mapu chůze (stopy došlapu L/R chodidel)** a kvantitativní `footprint_map_loss`.

    Chaotičnost a nelinearita mapy stop je přímý indikátor špatného fitu:
      - `slip_mm`: průměrný prokluz chodidla během kontaktu se zemí,
      - `linearity_mm`: 2. diference po sobě jdoucích středů kroků (cik-cak / nelinearita),
      - `crossing_mm`: křížení levé nohy doprava / pravé nohy doleva přes osu postupu,
      - `stride_var_mm`: nepravidelnost délek kroků,
      - `walk_map_score`: souhrnné skóre 0..100 (100 = čistá stabilní chůze bez prokluzu a chaosu).
    """
    kp = np.asarray(kp3d, dtype=np.float64)
    T = kp.shape[0]
    kix = {n: i for i, n in enumerate(kp_names)}
    if T < 3 or "ankle_l" not in kix or "ankle_r" not in kix:
        return 0.0, [], {"slip_mm": 0.0, "linearity_mm": 0.0, "crossing_mm": 0.0, "stride_var_mm": 0.0, "walk_map_score": 100.0, "n_steps": 0}

    dt = 1.0 / max(float(fps), 1.0)
    hx, hz = horiz_axes
    fl = kp[:, kix["ankle_l"], :]
    fr = kp[:, kix["ankle_r"], :]

    cf_kin = np.zeros((T, 2), dtype=bool)
    for s_i, fpos in enumerate((fl, fr)):
        fy = fpos[:, up_axis]
        y_low = fy < (float(np.percentile(fy, 25)) + 0.065)
        vel = np.zeros(T, dtype=np.float64)
        vel[:-1] = np.linalg.norm(np.diff(fpos[:, [hx, hz]], axis=0), axis=-1) / dt
        vel[-1] = vel[-2]
        cf_kin[:, s_i] = y_low & (vel < 0.45)
    if contact_feet is not None and len(contact_feet) == T:
        cf_in = np.asarray(contact_feet, dtype=bool)
        cf = cf_in & cf_kin
        if int(cf.sum()) < 2:
            cf = cf_in
    else:
        cf = cf_kin

    # 1) Extrakce jednotlivých stop (souvislé intervaly kontaktu >= 2 snímky)
    footprints: list[dict] = []
    slips: list[float] = []
    for s_i, (side_name, fpos) in enumerate((("L", fl), ("R", fr))):
        c_col = cf[:, s_i]
        t = 0
        while t < T:
            if not c_col[t]:
                t += 1
                continue
            t0 = t
            while t < T and c_col[t]:
                t += 1
            t1 = t - 1
            if t1 - t0 >= 1:
                pts_xz = fpos[t0:t1 + 1, [hx, hz]]
                mean_xz = pts_xz.mean(axis=0)
                slip_m = float(np.mean(np.linalg.norm(pts_xz - mean_xz[None, :], axis=-1)))
                slips.append(slip_m)
                footprints.append({
                    "side": side_name,
                    "t_start": int(t0),
                    "t_end": int(t1),
                    "t_mid": round(0.5 * (t0 + t1), 1),
                    "x": round(float(mean_xz[0]), 4),
                    "z": round(float(mean_xz[1]), 4),
                    "slip_mm": round(slip_m * 1000.0, 2),
                })

    footprints.sort(key=lambda fp: fp["t_mid"])

    # 2) Nelinearita mapy kroků (2. diference středů po sobě jdoucích dvojic kroků)
    lin_errs: list[float] = []
    stride_lens: list[float] = []
    cross_errs: list[float] = []

    if len(footprints) >= 3:
        mids = np.array([
            [0.5 * (footprints[i]["x"] + footprints[i + 1]["x"]),
             0.5 * (footprints[i]["z"] + footprints[i + 1]["z"])]
            for i in range(len(footprints) - 1)
        ], dtype=np.float64)
        if len(mids) >= 3:
            acc = mids[2:] - 2.0 * mids[1:-1] + mids[:-2]
            lin_errs = np.linalg.norm(acc, axis=-1).tolist()

        for i in range(len(footprints) - 1):
            p0 = np.array([footprints[i]["x"], footprints[i]["z"]])
            p1 = np.array([footprints[i + 1]["x"], footprints[i + 1]["z"]])
            stride_lens.append(float(np.linalg.norm(p1 - p0)))

        # Směr postupu z prvního na poslední krok -> kontrola bočního křížení L/R
        p_start = np.array([footprints[0]["x"], footprints[0]["z"]])
        p_end = np.array([footprints[-1]["x"], footprints[-1]["z"]])
        d_walk = p_end - p_start
        dist_walk = float(np.linalg.norm(d_walk))
        if dist_walk > 0.25:
            fwd = d_walk / dist_walk
            # Normála doleva v 2D (x, z)
            left_n = np.array([-fwd[1], fwd[0]])
            l_lats = [float(np.dot(np.array([f["x"], f["z"]]) - p_start, left_n)) for f in footprints if f["side"] == "L"]
            r_lats = [float(np.dot(np.array([f["x"], f["z"]]) - p_start, left_n)) for f in footprints if f["side"] == "R"]
            if l_lats and r_lats:
                # Znaménko boční osy může být + nebo - podle orientace kamery, ale L a R se nesmí chaoticky střídat
                sign = 1.0 if (np.mean(l_lats) >= np.mean(r_lats)) else -1.0
                mid_lat = 0.5 * (float(np.mean(l_lats)) + float(np.mean(r_lats)))
                for v in l_lats:
                    pen_c = max(0.0, mid_lat - sign * v)
                    if pen_c > 0.0:
                        cross_errs.append(pen_c)
                for v in r_lats:
                    pen_c = max(0.0, sign * v - mid_lat)
                    if pen_c > 0.0:
                        cross_errs.append(pen_c)

    slip_m = float(np.mean(slips)) if slips else 0.0
    lin_m = float(np.mean(lin_errs)) if lin_errs else 0.0
    cross_m = float(np.mean(cross_errs)) if cross_errs else 0.0
    stride_var_m = float(np.std(stride_lens)) if len(stride_lens) >= 2 else 0.0

    # Celkový loss v m^2
    loss = (
        1.0 * (slip_m ** 2)
        + 0.8 * (lin_m ** 2)
        + 0.6 * (cross_m ** 2)
        + 0.3 * (stride_var_m ** 2)
    )
    # Přehledné skóre kvality mapy chůze 0..100
    penalty_score = (slip_m * 1000.0) * 0.45 + (lin_m * 1000.0) * 0.25 + (cross_m * 1000.0) * 0.25 + (stride_var_m * 1000.0) * 0.10
    score = float(np.clip(100.0 - penalty_score, 0.0, 100.0))

    stats = {
        "slip_mm": round(slip_m * 1000.0, 2),
        "linearity_mm": round(lin_m * 1000.0, 2),
        "crossing_mm": round(cross_m * 1000.0, 2),
        "stride_var_mm": round(stride_var_m * 1000.0, 2),
        "walk_map_score": round(score, 1),
        "n_steps": len(footprints),
    }
    return loss, footprints, stats


def weighted_wrist_instability_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    floor_n: "torch.Tensor | None" = None,
    height: float = 1.70,
    wrist_mass_frac: float = 0.12,
    fps: float = 30.0,
    lateral_accel_gain: float = 4.0,
    obs_w: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Fyzikální závaží na zápěstích + super-lineární akcelerace boční nestability (obrácené kyvadlo).

    Přidává virtuální těžká závaží (`wrist_mass_frac` hmotnosti těla na každé zápěstí):
      1. Posouvá efektivní těžiště `c_eff` těla směrem k rukám — jakékoli vychýlení rukou či trupu
         do stran / dopředu vytváří moment a posouvá `c_eff` mimo opornou základnu chodidel.
      2. Horizontální vychýlení `d_perp = (c_eff - p_sup)_perp` je fyzikálně akcelerováno
         super-lineárně: `ex^2 * (1 + lateral_accel_gain * (ex / 0.08)^2)` (nestabilita obráceného kyvadla),
         plus penalizace bočního zrychlení `||d''_perp||^2`.
      3. Moment závaží na zápěstí kolem ramene `(p_wrist - p_shoulder)_perp` s gravitací stahuje
         nepozorované ruce svisle dolů pod ramena (učí vzpřímený postoj a potlačuje kývání i „zombie ruce“).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "wrist_l", "wrist_r")
    if any(r not in kix for r in req):
        return kp3d.new_zeros(())

    dev = kp3d.device
    dtype = kp3d.dtype
    if floor_n is None:
        up = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=dev)
    else:
        up = floor_n.to(device=dev, dtype=dtype)
        up = up / up.norm().clamp(min=1e-6)

    def _horiz(v: "torch.Tensor") -> "torch.Tensor":
        return v - (v * up).sum(dim=-1, keepdim=True) * up

    # 1) Základní těžiště těla (bez zápěstí) -> měříme počáteční vychýlení z rovnováhy
    body_specs = (
        ("hip_l", 0.22), ("hip_r", 0.22),
        ("shoulder_l", 0.16), ("shoulder_r", 0.16),
        ("head_top", 0.10),
        ("knee_l", 0.07), ("knee_r", 0.07),
    )
    com_num = kp3d.new_zeros(kp3d[..., 0, :].shape)
    com_den = 0.0
    for nm, w in body_specs:
        if nm in kix:
            com_num = com_num + float(w) * kp3d[..., kix[nm], :]
            com_den += float(w)
    com_body = com_num / max(com_den, 1e-6)

    # Oporná základna chodidel (anatomické těžiště opory 70 % paty / 30 % špičky, ~1 cm před kotníkem)
    if all(n in kix for n in ("heel_l", "heel_r", "toe_l", "toe_r")):
        p_sup = 0.35 * (kp3d[..., kix["heel_l"], :] + kp3d[..., kix["heel_r"], :]) + 0.15 * (
            kp3d[..., kix["toe_l"], :] + kp3d[..., kix["toe_r"], :]
        )
    else:
        foot_keys = [kix[n] for n in ("ankle_l", "ankle_r") if n in kix]
        if foot_keys:
            p_sup = kp3d[..., foot_keys, :].mean(dim=-2)
        else:
            p_sup = 0.5 * (kp3d[..., kix["hip_l"], :] + kp3d[..., kix["hip_r"], :])

    scale_h = max(float(height) / 1.70, 0.5)
    dz = 0.050 * scale_h
    ref_len = 0.08 * scale_h

    # Dynamické zesilování váhy závaží na zápěstích při každém vychýlení z rovnováhy (kladná zpětná vazba)
    sh_l = kp3d[..., kix["shoulder_l"], :]
    sh_r = kp3d[..., kix["shoulder_r"], :]
    sh_mid = 0.5 * (sh_l + sh_r)
    hip_l_p = kp3d[..., kix["hip_l"], :]
    hip_r_p = kp3d[..., kix["hip_r"], :]
    hip_mid = 0.5 * (hip_l_p + hip_r_p)
    base_dev = _horiz(com_body - p_sup).norm(dim=-1)
    spine_vec_h = _horiz(sh_mid - hip_mid)
    lat_axis = _horiz(hip_l_p - hip_r_p)
    lat_axis = lat_axis / lat_axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    fwd_axis = torch.cross(lat_axis, up.expand_as(lat_axis), dim=-1)
    spine_lat = (spine_vec_h * lat_axis).sum(dim=-1).abs()
    spine_sag = (spine_vec_h * fwd_axis).sum(dim=-1).abs()
    spine_h = spine_vec_h.norm(dim=-1)
    sp_ex = torch.relu(spine_lat - 0.025 * scale_h) + torch.relu(spine_sag - 0.085 * scale_h)
    lean_sig = torch.relu(base_dev - dz) + sp_ex
    # Čím víc se avatar naklání, tím těžší jsou závaží na zápěstích (až 8× základní hmotnost; IRLS detach pro stabilní gradient)
    weight_amp = (1.0 + float(lateral_accel_gain) * (lean_sig.detach() / ref_len).pow(2)).clamp(1.0, 8.0)

    mw0 = max(0.0, float(wrist_mass_frac))
    mw_eff = mw0 * weight_amp  # (...,)
    wl = kp3d[..., kix["wrist_l"], :]
    wr = kp3d[..., kix["wrist_r"], :]
    # Pozorované ruce (oranžové 2D detekce) nesmí závaží stahovat zpět k ramenům — platí jen pro nepozorované!
    unobs_l = (1.0 - (obs_w[..., kix["wrist_l"]] / 0.45).clamp(0.0, 1.0)) if obs_w is not None else kp3d.new_ones(wl.shape[:-1])
    unobs_r = (1.0 - (obs_w[..., kix["wrist_r"]] / 0.45).clamp(0.0, 1.0)) if obs_w is not None else kp3d.new_ones(wr.shape[:-1])
    mw_l = mw_eff * unobs_l
    mw_r = mw_eff * unobs_r
    c_eff = (com_num + mw_l.unsqueeze(-1) * wl + mw_r.unsqueeze(-1) * wr) / (com_den + mw_l + mw_r).unsqueeze(-1).clamp(min=1e-6)

    # 2) Obrácené kyvadlo + kolizní/pádová bariéra při překročení meze stability
    d_perp = _horiz(c_eff - p_sup)
    d_norm = d_perp.norm(dim=-1)
    ex = torch.relu(d_norm - dz)
    l_pendulum = (ex * ex * (1.0 + float(lateral_accel_gain) * (ex / ref_len).pow(2))).mean()

    # Kolizní / pádová bariéra: při silném náklonu zesílená závaží strhnou postavu do kolize s podlahou/trupem
    crit_lean = 0.11 * scale_h
    collapse_ex = torch.relu(d_norm - crit_lean) + 0.5 * torch.relu(spine_h - crit_lean)
    l_collapse = (4.0 * weight_amp * collapse_ex * collapse_ex).mean()

    # Boční akcelerace kývání těžiště v čase (2. derivace d_perp)
    l_sway_acc = kp3d.new_zeros(())
    if d_perp.shape[-2] >= 3:
        acc_perp = (d_perp[..., 2:, :] - 2.0 * d_perp[..., 1:-1, :] + d_perp[..., :-2, :]) * (float(fps) * 0.04)
        l_sway_acc = (acc_perp * acc_perp).sum(dim=-1).mean()

    # 3) Moment zesílených závaží na zápěstích vůči ramenům (svislá olovnice pod ramenem)
    lev_l = _horiz(wl - sh_l).norm(dim=-1)
    lev_r = _horiz(wr - sh_r).norm(dim=-1)
    w_dz = 0.08 * scale_h
    ex_wl = torch.relu(lev_l - w_dz)
    ex_wr = torch.relu(lev_r - w_dz)
    w_ref = 0.14 * scale_h
    l_wrist = 0.5 * (
        (unobs_l * weight_amp * ex_wl * ex_wl * (1.0 + 2.0 * (ex_wl / w_ref).pow(2))).mean()
        + (unobs_r * weight_amp * ex_wr * ex_wr * (1.0 + 2.0 * (ex_wr / w_ref).pow(2))).mean()
    )

    # 4) Vzpřímená osa trupu (boční náklon > 3.5 cm nebo předozadní vyklonění mimo přirozenou S-křivku > 8.5 cm)
    l_spine = (sp_ex * sp_ex * (1.0 + float(lateral_accel_gain) * (sp_ex / ref_len).pow(2))).mean()

    return l_pendulum + l_collapse + 0.35 * l_sway_acc + (0.65 * (mw0 / 0.12)) * l_wrist + 0.90 * l_spine


def footprint_map_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    contact_feet: "torch.Tensor | None" = None,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Diferencovatelný footprint / walk-map loss v PyTorch pro učení plynulé chůze bez prokluzu a chaosu.

    Kombinuje:
      1. prokluz opěrného chodidla v kontaktu (`contact_feet * ||f(t+1) - f(t)||^2`),
      2. 2. diferenci (hladkost/linearitu) horizontální dráhy středu chodidel (`||m(t+1) - 2 m(t) + m(t-1)||^2`).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    if "ankle_l" not in kix or "ankle_r" not in kix or kp3d.shape[-3] < 3:
        return kp3d.new_zeros(())
    hx, hz = horiz_axes
    fl = torch.stack([kp3d[..., kix["ankle_l"], hx], kp3d[..., kix["ankle_l"], hz]], dim=-1)
    fr = torch.stack([kp3d[..., kix["ankle_r"], hx], kp3d[..., kix["ankle_r"], hz]], dim=-1)

    # 1) Prokluz v kontaktu
    dfl = fl[..., 1:, :] - fl[..., :-1, :]
    dfr = fr[..., 1:, :] - fr[..., :-1, :]
    if contact_feet is not None:
        cf = contact_feet.to(kp3d.dtype)
        w_l = cf[..., :-1, 0] * cf[..., 1:, 0]
        w_r = cf[..., :-1, 1] * cf[..., 1:, 1]
        slip = ((dfl * dfl).sum(dim=-1) * w_l + (dfr * dfr).sum(dim=-1) * w_r).mean()
    else:
        slip = kp3d.new_zeros(())

    # 2) Linearita a hladkost mapy chůze (střed obou chodidel v (X, Z))
    mid = 0.5 * (fl + fr)
    acc = mid[..., 2:, :] - 2.0 * mid[..., 1:-1, :] + mid[..., :-2, :]
    lin = (acc * acc).sum(dim=-1).mean()

    # 3) Boční ujíždění chodidla při kontaktu se zemí během dopředného posunu přesného váženého těžiště (CoM)
    l_lat_foot = kp3d.new_zeros(())
    com_spec = (
        ("hip_l", 0.12), ("hip_r", 0.12),
        ("shoulder_l", 0.13), ("shoulder_r", 0.13),
        ("head_top", 0.08),
        ("elbow_l", 0.03), ("elbow_r", 0.03),
        ("wrist_l", 0.02), ("wrist_r", 0.02),
        ("knee_l", 0.10), ("knee_r", 0.10),
        ("ankle_l", 0.06), ("ankle_r", 0.06),
    )
    com_terms = [(kix[n], w) for n, w in com_spec if n in kix]
    if com_terms and kp3d.shape[-3] >= 2:
        w_sum = sum(w for _, w in com_terms)
        com_x = sum(kp3d[..., ki, hx] * w for ki, w in com_terms) / w_sum
        com_z = sum(kp3d[..., ki, hz] * w for ki, w in com_terms) / w_sum
        com_xz = torch.stack([com_x, com_z], dim=-1)  # (..., T, 2) přesné vážené CoM celého těla
        dcom = com_xz[..., 1:, :] - com_xz[..., :-1, :]  # (..., T-1, 2)
        com_spd = torch.sqrt(dcom.pow(2).sum(dim=-1) + 1e-10)  # [m/frame]
        # Aktivní, když se těžiště/trup posouvá dopředu (> 5 mm/snímek ≈ 0.15 m/s při 30 fps)
        w_fwd = ((com_spd - 0.005) / 0.012).clamp(0.0, 1.0)
        fwd_u = dcom / com_spd.clamp(min=1e-4).unsqueeze(-1)
        # Boční osa kolmá na směr posunu těžiště: (-fz, fx)
        lat_u = torch.stack([-fwd_u[..., 1], fwd_u[..., 0]], dim=-1)

        # Kontakty chodidel (buď explicitní contact_feet, nebo měkký kontakt podle výšky nad podlahou)
        if contact_feet is not None:
            cf = contact_feet.to(kp3d.dtype)
            c_l = cf[..., :-1, 0] * cf[..., 1:, 0]
            c_r = cf[..., :-1, 1] * cf[..., 1:, 1]
        else:
            yl = kp3d[..., kix["ankle_l"], 1]
            yr = kp3d[..., kix["ankle_r"], 1]
            y_min = torch.minimum(yl, yr).amin(dim=-1, keepdim=True)
            c_l = torch.exp(-torch.relu(0.5 * (yl[..., :-1] + yl[..., 1:]) - y_min - 0.03).pow(2) / (0.04 ** 2))
            c_r = torch.exp(-torch.relu(0.5 * (yr[..., :-1] + yr[..., 1:]) - y_min - 0.03).pow(2) / (0.04 ** 2))

        lat_l = (dfl * lat_u).sum(dim=-1).abs()  # boční posun levého chodidla [m/frame]
        lat_r = (dfr * lat_u).sum(dim=-1).abs()  # boční posun pravého chodidla [m/frame]
        l_lat_foot = 0.5 * (
            (w_fwd * c_l * (lat_l.pow(2) * 25.0 + 0.25 * torch.expm1(torch.clamp(60.0 * torch.relu(lat_l - 0.002), 0.0, 4.0)))).mean()
            + (w_fwd * c_r * (lat_r.pow(2) * 25.0 + 0.25 * torch.expm1(torch.clamp(60.0 * torch.relu(lat_r - 0.002), 0.0, 4.0)))).mean()
        )

        # 4) Úhel špičky nohy v půdorysu vůči rovnoběžce pohybu středu těžiště
        #    Pokud se těžiště pohybuje dopředu a špička (heel -> toe) vybočuje z rovnoběžky pohybu (> ~12°), penalizuj!
        l_toe_angle = kp3d.new_zeros(())
        if all(n in kix for n in ("heel_l", "toe_l", "heel_r", "toe_r")):
            toe_terms = []
            for h_name, t_name, c_side in (("heel_l", "toe_l", c_l), ("heel_r", "toe_r", c_r)):
                v_ft = torch.stack([
                    kp3d[..., :-1, kix[t_name], hx] - kp3d[..., :-1, kix[h_name], hx],
                    kp3d[..., :-1, kix[t_name], hz] - kp3d[..., :-1, kix[h_name], hz],
                ], dim=-1)  # (..., T-1, 2)
                ft_len = torch.sqrt(v_ft.pow(2).sum(dim=-1) + 1e-8)
                ft_u = v_ft / ft_len.clamp(min=0.04).unsqueeze(-1)
                cos_a = (ft_u * fwd_u).sum(dim=-1).clamp(-1.0, 1.0)
                sin_a = (ft_u[..., 0] * fwd_u[..., 1] - ft_u[..., 1] * fwd_u[..., 0]).abs()
                # Přirozená tolerance mírného vytočení špičky ~12° (sin(12°) ≈ 0.21, cos(12°) ≈ 0.978)
                ex_sin = torch.relu(sin_a - 0.21)
                ex_cos = torch.relu(0.92 - cos_a)
                toe_terms.append((w_fwd * (0.5 + c_side) * (ex_sin.pow(2) + 1.5 * ex_cos.pow(2))).mean())
            l_toe_angle = 0.5 * (toe_terms[0] + toe_terms[1])
        return slip + 0.5 * lin + 1.5 * l_lat_foot + 1.2 * l_toe_angle
    return slip + 0.5 * lin + 1.5 * l_lat_foot


__all__ = [
    "extract_footprints_and_loss_np",
    "footprint_map_loss_torch",
    "weighted_wrist_instability_loss_torch",
]
