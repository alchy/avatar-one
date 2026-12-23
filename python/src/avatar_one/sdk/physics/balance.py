"""Posturální vazby (hlava-chodidla-pánev-ramena), rovnováha těžiště, gravitační půdorys a 3D diagnostika."""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def head_feet_pelvis_shoulder_coupling_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    height: float = 1.70,
    up_axis: int = 1,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Fyzikálně-geometrická sin/cos vazba mezi:
      1. **Výškou kontrolního bodu na hlavě (`head_top`) a polohou obou bodů chodidel (`ankle_l/r`, `heel_l/r`)**:
         Při rozkroku chodidel `d_stride = ||foot_l - foot_r||_XZ` platí zákon obráceného kyvadla (compass gait):
             sin(theta) = clip(d_stride / (2 * L_leg), 0, 0.85),   cos(theta) = sqrt(1 - sin^2(theta))
             y_head_geom(t) = y_floor(t) + H_ref - L_leg * (1 - cos(theta(t)))
         Penalizuje nesoulad mezi skutečnou změnou výšky `head_top` a geometrickou `cos(theta)` predikcí
         ze vzájemné polohy chodidel, plus horizontální vybočení hlavy mimo střed mezi chodidly.
      2. **Pánví (`hip_l`, `hip_r`) a rameny (`shoulder_l`, `shoulder_r`)**:
         Vektor trupu `t = sh_mid - hip_mid` musí držet stálou délku `L_torso` (`t_y = L_torso * cos(alpha)`,
         `||t_xz|| = L_torso * sin(alpha)`), a sin/cos rozdílu yaw + roll ramen vůči pánvi zůstává
         hladký a vykompenzovaný (žádné nekoordinované kývání ramen vůči pánvi).
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "ankle_l", "ankle_r", "hip_l", "hip_r", "shoulder_l", "shoulder_r")
    if not all(n in kix for n in req) or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())

    hx, hz = horiz_axes
    uy = up_axis
    H = max(float(height), 1.0)
    L_leg = 0.53 * H

    head = kp3d[..., kix["head_top"], :]
    fl = kp3d[..., kix["heel_l"], :] if "heel_l" in kix else kp3d[..., kix["ankle_l"], :]
    fr = kp3d[..., kix["heel_r"], :] if "heel_r" in kix else kp3d[..., kix["ankle_r"], :]
    hl = kp3d[..., kix["hip_l"], :]
    hr = kp3d[..., kix["hip_r"], :]
    sl = kp3d[..., kix["shoulder_l"], :]
    sr = kp3d[..., kix["shoulder_r"], :]

    # --- 1) sin/cos vazba: výška bodu na hlavě <-> obě chodidla ---
    d_xz = torch.stack([fl[..., hx] - fr[..., hx], fl[..., hz] - fr[..., hz]], dim=-1)
    stride = torch.sqrt(d_xz.pow(2).sum(dim=-1) + 1e-8)  # (..., T)
    sin_th = (stride / max(2.0 * L_leg, 0.5)).clamp(0.0, 0.85)
    cos_th = torch.sqrt((1.0 - sin_th * sin_th).clamp(min=1e-4))
    y_foot_low = torch.minimum(fl[..., uy], fr[..., uy])
    # Geometrická variace výšky hlavy podle cos(theta) kroku (vycentrovaná přes čas)
    h_actual = head[..., uy] - y_foot_low
    h_geom = L_leg * cos_th
    h_act_c = h_actual - h_actual.mean(dim=-1, keepdim=True)
    h_geo_c = h_geom - h_geom.mean(dim=-1, keepdim=True)
    # Změna výšky hlavy musí sledovat cos(theta) chodidel (tolerance 2.5 cm pro pružení kolen)
    h_err = torch.relu((h_act_c - h_geo_c).abs() - 0.025)
    l_head_cos = (h_err * h_err).mean()

    # Hlava v (X, Z) musí sedět nad opěrnou základnou obou chodidel (neulétávat mimo krok)
    foot_mid_xz = 0.5 * torch.stack([fl[..., hx] + fr[..., hx], fl[..., hz] + fr[..., hz]], dim=-1)
    head_xz = torch.stack([head[..., hx], head[..., hz]], dim=-1)
    head_off = torch.sqrt((head_xz - foot_mid_xz).pow(2).sum(dim=-1) + 1e-8)
    head_lim = 0.55 * stride + 0.14 * H
    l_head_base = torch.relu(head_off - head_lim).pow(2).mean()

    # --- 2) sin/cos vazba: pánev <-> ramena ---
    hip_mid = 0.5 * (hl + hr)
    sh_mid = 0.5 * (sl + sr)
    torso_vec = sh_mid - hip_mid
    torso_len = torch.sqrt(torso_vec.pow(2).sum(dim=-1) + 1e-8)
    torso_xz = torch.sqrt((torso_vec[..., hx].pow(2) + torso_vec[..., hz].pow(2)) + 1e-8)
    sin_alpha = (torso_xz / torso_len.clamp(min=0.1)).clamp(0.0, 0.95)
    cos_alpha = (torso_vec[..., uy] / torso_len.clamp(min=0.1)).clamp(-1.0, 1.0)
    # Konzistence sin^2 + cos^2 a omezení nadměrného náklonu trupu (sin_alpha > sin(18°))
    l_torso_tilt = torch.relu(sin_alpha - 0.31).pow(2).mean() + torch.relu(0.95 - cos_alpha).pow(2).mean()

    # Osa pánve vs osa ramen: yaw úhel (sin, cos) a boční roll náklon
    u_hip = hr - hl
    u_sh = sr - sl
    yaw_hip = torch.atan2(u_hip[..., hz], u_hip[..., hx])
    yaw_sh = torch.atan2(u_sh[..., hz], u_sh[..., hx])
    d_yaw = yaw_sh - yaw_hip
    # Proti-rotace ramen vs pánve musí zůstat v přirozeném sin/cos koridoru (|sin(d_yaw)| <= sin(28°))
    l_yaw_couple = torch.relu(torch.sin(d_yaw).abs() - 0.47).pow(2).mean()

    # Boční roll (výškový rozdíl L vs R ramen a pánve): ramena vyrovnávají pánev (hladký roll)
    roll_hip = u_hip[..., uy] / torch.sqrt(u_hip.pow(2).sum(dim=-1) + 1e-6)
    roll_sh = u_sh[..., uy] / torch.sqrt(u_sh.pow(2).sum(dim=-1) + 1e-6)
    # Souhlasné sčítání náklonu pánve a ramen (kolaps na jednu stranu) dostává postih
    l_roll_couple = torch.relu((roll_sh + 0.5 * roll_hip).abs() - 0.14).pow(2).mean()

    return 4.0 * l_head_cos + 2.0 * l_head_base + 1.5 * l_torso_tilt + 1.2 * l_yaw_couple + 1.5 * l_roll_couple


if torch is not None:
    class SinCosKinCouplingNet(torch.nn.Module):
        """Lehký Fourierův (sin/cos) NN modul mapující vztah:
          - obě chodidla `(foot_l, foot_r)` -> predikovaná výška bodu na hlavě `head_y` a poloha `head_xz`,
          - pánev `(hip_l, hip_r)` -> predikovaná osa ramen `(sh_mid_rel, sin/cos yaw, roll)`.
        """

        def __init__(self, hidden: int = 48):
            super().__init__()
            # Vstupy: [stride, sin(th), cos(th), foot_dy, y_foot_low, hip_yaw_sin, hip_yaw_cos, hip_roll] = 8
            self.net = torch.nn.Sequential(
                torch.nn.Linear(8, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, 5),  # [head_y_rel, sh_dy, sh_yaw_sin, sh_yaw_cos, sh_roll]
            )

        @staticmethod
        def build_features(
            foot_l: "torch.Tensor",
            foot_r: "torch.Tensor",
            hip_l: "torch.Tensor",
            hip_r: "torch.Tensor",
            height: float = 1.70,
        ) -> "torch.Tensor":
            L_leg = max(0.53 * float(height), 0.5)
            d_xz = torch.stack([foot_l[..., 0] - foot_r[..., 0], foot_l[..., 2] - foot_r[..., 2]], dim=-1)
            stride = torch.sqrt(d_xz.pow(2).sum(dim=-1) + 1e-8)
            sin_th = (stride / (2.0 * L_leg)).clamp(0.0, 0.90)
            cos_th = torch.sqrt((1.0 - sin_th * sin_th).clamp(min=1e-4))
            foot_dy = foot_l[..., 1] - foot_r[..., 1]
            y_low = torch.minimum(foot_l[..., 1], foot_r[..., 1])
            u_hip = hip_r - hip_l
            yaw_h = torch.atan2(u_hip[..., 2], u_hip[..., 0])
            roll_h = u_hip[..., 1] / torch.sqrt(u_hip.pow(2).sum(dim=-1) + 1e-6)
            return torch.stack(
                [stride / L_leg, sin_th, cos_th, foot_dy, y_low, torch.sin(yaw_h), torch.cos(yaw_h), roll_h],
                dim=-1,
            )

        def forward(
            self,
            foot_l: "torch.Tensor",
            foot_r: "torch.Tensor",
            hip_l: "torch.Tensor",
            hip_r: "torch.Tensor",
            height: float = 1.70,
        ) -> "torch.Tensor":
            x = self.build_features(foot_l, foot_r, hip_l, hip_r, height=height)
            return self.net(x)


def gravity_floor_projection_loss_torch(
    kp3d: "torch.Tensor",
    w_still: "torch.Tensor | None" = None,
    *,
    dis_flow_norm_hp: "torch.Tensor | None" = None,
    fps: float = 30.0,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Gravitační stabilita půdorysné projekce všech 25 kloubů na zem:

      - Pro každý snímek `t` spočítá plochu půdorysu projekce všech kloubů na zem:
            area_t = span_x(t) * span_z(t) = (max_x - min_x) * (max_z - min_z)   [m²]
      - Mezisnímkovou změnu plochy půdorysu `|area[t+1] - area[t]|` násobí bránou nízkého DIS optického toku
            w_gate = exp(-mean(|DIS_flow| / hp) / 0.004)
        — čím menší optický tok a čím větší změna plochy půdorysu na zemi (vyjetí rukou/nohou do hloubky Z),
        tím větší loss!
    """
    if torch is None or kp3d.shape[0] < 2:
        return kp3d.new_zeros(())
    hx, hz = horiz_axes
    fps_f = max(float(fps), 1.0)
    px = kp3d[:, :, hx]  # (T, K)
    pz = kp3d[:, :, hz]  # (T, K)

    # Plocha půdorysu projekce všech 25 kloubů na zem: area_t = span_x * span_z [m²]
    span_x = px.amax(dim=-1) - px.amin(dim=-1)  # (T,)
    span_z = pz.amax(dim=-1) - pz.amin(dim=-1)  # (T,)
    area_floor = span_x * span_z                # (T,) [m²]

    # Mezisnímková změna plochy půdorysu |area[t+1] - area[t]|
    d_area_frame = (area_floor[1:] - area_floor[:-1]).abs()  # (T-1,) [m²/frame]
    d_area_s = d_area_frame * fps_f                          # (T-1,) [m²/s]

    if dis_flow_norm_hp is not None:
        # Přesná brána nízkého DIS optického toku: exp(-mean(|DIS_flow| / hp) / 0.004)
        ws_pair = torch.exp(-dis_flow_norm_hp.to(dtype=kp3d.dtype, device=kp3d.device).clamp(min=0.0) / 0.004)
    elif w_still is not None:
        ws_pair = torch.minimum(w_still[1:], w_still[:-1]).mean(dim=-1)  # (T-1,) ∈ [0, 1]
    else:
        mx = px.mean(dim=-1)
        mz = pz.mean(dim=-1)
        v_com = torch.sqrt((mx[1:] - mx[:-1]).pow(2) + (mz[1:] - mz[:-1]).pow(2) + 1e-10) * fps_f
        ws_pair = torch.exp(-(v_com / 0.18).pow(2))

    # Čím menší optický tok (ws_pair -> 1) a čím větší změna plochy půdorysu (d_area), tím větší loss!
    l_area = (ws_pair * ((3.5 * d_area_s).pow(2) + 0.30 * torch.expm1(torch.clamp(6.0 * d_area_s, 0.0, 3.5)))).mean()
    return l_area


def com_lateral_centering_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    *,
    horiz_axes: tuple[int, int] = (0, 2),
) -> "torch.Tensor":
    """Boční vycentrování na střed těžiště při pohybu vpřed:
      - Hlava (`head_top`), trup (`shoulder_mid`), pánev (`hip_mid`), střed loktů (`elbow_mid`)
        i střed zápěstí (`wrist_mid`) musí ležet na ose středu těžiště podél směru pohybu vpřed.
      - Jakákoli boční nestabilita na jednu nebo druhou stranu (odchylka od centra těžiště) je přímý loss!
    """
    if torch is None or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "hip_l", "hip_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r")
    if not all(n in kix for n in req):
        return kp3d.new_zeros(())

    hx, hz = horiz_axes

    def _xz(name: str) -> "torch.Tensor":
        return torch.stack([kp3d[..., kix[name], hx], kp3d[..., kix[name], hz]], dim=-1)

    head = _xz("head_top")
    pel_mid = 0.5 * (_xz("hip_l") + _xz("hip_r"))
    sh_mid = 0.5 * (_xz("shoulder_l") + _xz("shoulder_r"))
    elb_mid = 0.5 * (_xz("elbow_l") + _xz("elbow_r"))
    wri_mid = 0.5 * (_xz("wrist_l") + _xz("wrist_r"))

    # Přesné antropometricky vážené těžiště (CoM) celého těla: hlava + trup + pánev + paže + nohy (Winter/Dempster)
    com_spec = (
        ("hip_l", 0.12), ("hip_r", 0.12),
        ("shoulder_l", 0.13), ("shoulder_r", 0.13),
        ("head_top", 0.08),
        ("elbow_l", 0.03), ("elbow_r", 0.03),
        ("wrist_l", 0.02), ("wrist_r", 0.02),
        ("knee_l", 0.10), ("knee_r", 0.10),
        ("ankle_l", 0.06), ("ankle_r", 0.06),
    )
    com_items = [(n, w) for n, w in com_spec if n in kix]
    w_tot = sum(w for _, w in com_items)
    com = sum(_xz(n) * w for n, w in com_items) / max(w_tot, 1e-6)
    # Dopředná osa pohybu těžiště (t -> t+1) a boční osa kolmá na pohyb
    dcom = com[..., 1:, :] - com[..., :-1, :]
    spd = torch.sqrt(dcom.pow(2).sum(dim=-1) + 1e-10)  # [m/frame]
    w_fwd = ((spd - 0.004) / 0.010).clamp(0.0, 1.0)    # aktivní při pohybu těžiště vpřed
    fwd_u = dcom / spd.clamp(min=1e-4).unsqueeze(-1)
    lat_u = torch.stack([-fwd_u[..., 1], fwd_u[..., 0]], dim=-1)

    c0 = com[..., :-1, :]
    terms = []
    for pt, tol, w_part in (
        (head[..., :-1, :], 0.030, 1.6),
        (sh_mid[..., :-1, :], 0.025, 1.5),
        (pel_mid[..., :-1, :], 0.025, 1.4),
        (elb_mid[..., :-1, :], 0.045, 1.1),
        (wri_mid[..., :-1, :], 0.055, 1.0),
    ):
        lat_off = ((pt - c0) * lat_u).sum(dim=-1).abs()  # boční odchylka od centra těžiště [m]
        ex = torch.relu(lat_off - tol)
        terms.append(w_part * (w_fwd * (ex.pow(2) * 20.0 + 0.20 * torch.expm1(torch.clamp(12.0 * ex, 0.0, 3.5)))).mean())
    return sum(terms) / float(len(terms))


def standing_knee_ankle_loss_torch(
    kp3d: "torch.Tensor",
    kp_names: Sequence[str],
    fps: float = 30.0,
) -> "torch.Tensor":
    """Loss proti cukání/poskakování kotníků při klidných kolenou a stání:

      1. Měří vzdálenost mezi bodem na hlavě (`head_top`) a koleny (`knee_l`, `knee_r`).
      2. Pokud se tato výška avatara v čase nemění (`|Δh_hk| ≈ 0`), indikuje to stání (`w_stand -> 1`).
      3. V tomto režimu (a obzvlášť pokud jsou kolena v klidu) přímo penalizuje rozdíl mezi pohybem
         kotníků/chodidel a pohybem kolen — kotníky se nemohou samovolně hýbat, když kolena stojí!
    """
    if torch is None:
        raise RuntimeError("PyTorch není dostupný")
    kix = {n: i for i, n in enumerate(kp_names)}
    req = ("head_top", "knee_l", "knee_r", "ankle_l", "ankle_r")
    if not all(n in kix for n in req) or kp3d.shape[-3] < 2:
        return kp3d.new_zeros(())

    head = kp3d[..., kix["head_top"], :]
    kl = kp3d[..., kix["knee_l"], :]
    kr = kp3d[..., kix["knee_r"], :]
    al = kp3d[..., kix["ankle_l"], :]
    ar = kp3d[..., kix["ankle_r"], :]

    # 1) Indikátor stání: stálá vzdálenost mezi hlavou a koleny
    d_hl = torch.sqrt((head - kl).pow(2).sum(dim=-1) + 1e-10)
    d_hr = torch.sqrt((head - kr).pow(2).sum(dim=-1) + 1e-10)
    h_hk = 0.5 * (d_hl + d_hr)  # (..., T)
    dh_dt = (h_hk[..., 1:] - h_hk[..., :-1]).abs() * float(fps)  # [m/s]
    w_stand = torch.exp(-(dh_dt / 0.08).pow(2))  # ~1 když se výška hlava-koleno nemění

    # 2) Pro každou nohu: když jsou kolena v klidu a kotníky se hýbou, nebo při stání rozdíl pohybu kolen a nohou
    tot = kp3d.new_zeros(())
    for knee_p, ankle_p in ((kl, al), (kr, ar)):
        dk = (knee_p[..., 1:, :] - knee_p[..., :-1, :]) * float(fps)   # [m/s]
        da = (ankle_p[..., 1:, :] - ankle_p[..., :-1, :]) * float(fps) # [m/s]
        vk = torch.sqrt(dk.pow(2).sum(dim=-1) + 1e-10)
        va = torch.sqrt(da.pow(2).sum(dim=-1) + 1e-10)
        # Brána klidného kolene (~1 když se koleno téměř nehýbe)
        w_knee_still = torch.exp(-(vk / 0.18).pow(2))
        # Přebytečný pohyb kotníku oproti kolenu + vektorový rozdíl pohybu nohy vs kolene při stání
        ex_ankle = torch.relu(va - 1.15 * vk)
        v_diff_sq = (da - dk).pow(2).sum(dim=-1)
        tot = tot + (
            w_stand * ((1.0 + 2.5 * w_knee_still) * ex_ankle.pow(2) + 0.30 * w_knee_still * v_diff_sq)
        ).mean()
    return 0.5 * tot


def root_rotation_and_pelvis_smoothness_loss_torch(
    R_root: "torch.Tensor",
    pel: "torch.Tensor",
    *,
    fps: float = 30.0,
    max_ang_vel_deg_s: float = 160.0,
    max_pel_acc_mps2: float = 2.0,
) -> "torch.Tensor":
    """Pravidlo 11 (`otocka`): tvrdý strop úhlové rychlosti pánve/kořene (`160 °/s`, p95 lidského mocapu),
    postih úhlového zrychlení `R_rel` a zrychlení pánve `pel_a > 2 m/s²`."""
    if torch is None or pel.shape[0] < 3:
        return pel.new_zeros(())
    fps_f = max(float(fps), 1.0)
    # Relativní rotace R_rel(t) = R(t)^T @ R(t+1) -> úhel otočení z trace
    R_rel = torch.matmul(R_root[:-1].transpose(-1, -2), R_root[1:])
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_a)  # (T-1,) [rad]
    ang_vel_deg_s = ang * (180.0 / float(np.pi) * fps_f)
    l_vel_cap = torch.relu(ang_vel_deg_s - float(max_ang_vel_deg_s)).pow(2).mean() * 1e-4

    # Úhlové zrychlení (změna rychlosti otočky mezi sousedními snímky)
    d_ang_acc = (ang[1:] - ang[:-1]) * fps_f
    l_ang_acc = d_ang_acc.pow(2).mean()

    # Zrychlení pánve pel_a > max_pel_acc_mps2 [m/s²]
    pel_acc = torch.sqrt((pel[2:] - 2.0 * pel[1:-1] + pel[:-2]).pow(2).sum(dim=-1) + 1e-10) * (fps_f ** 2)
    l_pel_acc = torch.relu(pel_acc - float(max_pel_acc_mps2)).pow(2).mean() * 0.05
    return l_vel_cap + 0.35 * l_ang_acc + l_pel_acc


def compute_3d_posture_diagnostics(
    pts: np.ndarray,
    q: np.ndarray,
    kp_names: Sequence[str],
    dof_names: Sequence[str],
    *,
    w_still_fl: np.ndarray | None = None,
    fps: float = 30.0,
) -> dict[str, float]:
    """Spočítá 7 klíčových 3D diagnostických metrik pro prohlížeč / editor:
      - `foot_dz_l_cm`, `foot_dz_r_cm`: posun kotníků před (+) / za (-) pánví (dobré: -10 až +10 cm)
      - `foot_y_cm`: výška nejnižšího bodu chodidel nad podlahou y=0 (dobré: -3 až +3 cm)
      - `hand_dz_l_cm`, `hand_dz_r_cm`: posun zápěstí před pánví (dobré: <= +18 cm)
      - `hip_fl_deg`: minimální flexe kyčlí (dobré: >= -5°)
      - `elb_fl_deg`, `protr_deg`: průměrná flexe loktů / protrakce ramen (dobré: < 25° / < 8°)
      - `twist_med_deg`, `twist_max_deg`: zkroucení trupu (ramena vs. pánev v půdorysu, dobré: med <= 12°)
      - `falesny_pohyb_pct`: % kloubů-snímků s 3D zrychlením > 2.5 m/s² při statickém DIS toku (dobré: < 3 %)
    """
    P = np.asarray(pts, dtype=np.float64)
    Q = np.asarray(q, dtype=np.float64)
    T = int(P.shape[0])
    kix = {n: i for i, n in enumerate(kp_names)}
    dix = {n: i for i, n in enumerate(dof_names)}

    # Lokální přední osa postavy z orientace pánve (hip_l -> hip_r kolmo na Y)
    if "hip_l" in kix and "hip_r" in kix:
        pel_mid = 0.5 * (P[:, kix["hip_l"]] + P[:, kix["hip_r"]])
        right_v = P[:, kix["hip_r"]] - P[:, kix["hip_l"]]
        right_xz = np.stack([right_v[:, 0], np.zeros(T), right_v[:, 2]], axis=-1)
        rn = np.linalg.norm(right_xz, axis=-1, keepdims=True)
        right_u = np.where(rn > 1e-4, right_xz / np.maximum(rn, 1e-4), np.array([1.0, 0.0, 0.0]))
        # Dopředný vektor = up(0,1,0) × right_u
        fwd_u = np.stack([right_u[:, 2], np.zeros(T), -right_u[:, 0]], axis=-1)
        # Ověření znaménka dopředné osy pomocí nosu nebo špiček chodidel
        if "nose" in kix and "head_top" in kix:
            dn = P[:, kix["nose"]] - pel_mid
            if float(np.median(np.einsum("ti,ti->t", dn, fwd_u))) < 0.0:
                fwd_u = -fwd_u
    else:
        pel_mid = P.mean(axis=1)
        fwd_u = np.tile(np.array([0.0, 0.0, 1.0]), (T, 1))

    def _dz_cm(kname: str) -> float:
        if kname not in kix:
            return 0.0
        dv = P[:, kix[kname]] - pel_mid
        return round(float(np.median(np.einsum("ti,ti->t", dv, fwd_u)) * 100.0), 1)

    foot_dz_l = _dz_cm("ankle_l")
    foot_dz_r = _dz_cm("ankle_r")
    hand_dz_l = _dz_cm("wrist_l")
    hand_dz_r = _dz_cm("wrist_r")

    foot_k = [kix[n] for n in ("heel_l", "toe_l", "heel_r", "toe_r", "ankle_l", "ankle_r") if n in kix]
    foot_y_cm = round(float(np.median(P[:, foot_k, 1].min(axis=1)) * 100.0), 1) if foot_k else 0.0

    # Kyčle, lokty, protrakce ramen
    hip_vals = [Q[:, dix[n]] for n in ("hip_flexion_l", "hip_flexion_r") if n in dix]
    hip_fl_deg = round(float(np.degrees(np.min(np.concatenate(hip_vals)))), 1) if hip_vals else 0.0

    elb_vals = [Q[:, dix[n]] for n in ("elbow_flexion_l", "elbow_flexion_r") if n in dix]
    elb_fl_deg = round(float(np.degrees(np.mean(np.abs(np.concatenate(elb_vals))))), 1) if elb_vals else 0.0

    protr_vals = [Q[:, dix[n]] for n in ("sternoclavicular_protraction_l", "sternoclavicular_protraction_r") if n in dix]
    protr_deg = round(float(np.degrees(np.mean(np.abs(np.concatenate(protr_vals))))), 1) if protr_vals else 0.0

    # Zkroucení trupu: úhel mezi linií ramen a linií pánve v půdorysu (X, Z)
    if all(n in kix for n in ("hip_l", "hip_r", "shoulder_l", "shoulder_r")):
        uh = P[:, kix["hip_r"]] - P[:, kix["hip_l"]]
        us = P[:, kix["shoulder_r"]] - P[:, kix["shoulder_l"]]
        yaw_h = np.arctan2(uh[:, 2], uh[:, 0])
        yaw_s = np.arctan2(us[:, 2], us[:, 0])
        dy = np.abs(np.degrees(np.arctan2(np.sin(yaw_s - yaw_h), np.cos(yaw_s - yaw_h))))
        twist_med_deg = round(float(np.median(dy)), 1)
        twist_max_deg = round(float(np.max(dy)), 1)
    else:
        twist_med_deg, twist_max_deg = 0.0, 0.0

    # Falešný pohyb (%): klouby-snímky s 3D zrychlením > 2.5 m/s² při statickém DIS toku (w_still > 0.5)
    falesny_pct = 0.0
    if T >= 3:
        acc_mps2 = np.linalg.norm(P[2:] - 2.0 * P[1:-1] + P[:-2], axis=-1) * (float(fps) ** 2)
        if w_still_fl is not None and w_still_fl.shape == (T, P.shape[1]):
            still_m = w_still_fl[1:-1] > 0.5
            if still_m.any():
                falesny_pct = round(float(100.0 * (acc_mps2[still_m] > 2.5).mean()), 1)
        else:
            falesny_pct = round(float(100.0 * (acc_mps2 > 4.0).mean()), 1)

    return {
        "foot_dz_l_cm": foot_dz_l,
        "foot_dz_r_cm": foot_dz_r,
        "foot_y_cm": foot_y_cm,
        "hand_dz_l_cm": hand_dz_l,
        "hand_dz_r_cm": hand_dz_r,
        "hip_fl_deg": hip_fl_deg,
        "elb_fl_deg": elb_fl_deg,
        "protr_deg": protr_deg,
        "twist_med_deg": twist_med_deg,
        "twist_max_deg": twist_max_deg,
        "falesny_pohyb_pct": falesny_pct,
    }


__all__ = [
    "com_lateral_centering_loss_torch",
    "compute_3d_posture_diagnostics",
    "gravity_floor_projection_loss_torch",
    "head_feet_pelvis_shoulder_coupling_loss_torch",
    "root_rotation_and_pelvis_smoothness_loss_torch",
    "standing_knee_ankle_loss_torch",
]
if torch is not None:
    __all__.append("SinCosKinCouplingNet")
