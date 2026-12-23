"""Optical flow / DIS stillness, posture coupling, and 3D posture diagnostics."""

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


def compute_grid_pixel_flow_stillness(
    grays: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    silhouette_masks: Sequence[np.ndarray] | None = None,
    src_size: tuple[int, int] | None = None,
    grid_cols: int = 8,
    grid_rows: int = 12,
    flow_ref_px: float = 0.45,
    contrast_ref: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Rozdělí video (oblast postavy) na segmentované čtverce (`grid_rows × grid_cols`), spočítá hustý
    optický tok (pixel flow přes `cv2.DISOpticalFlow`) a změnu kontrastu v každém čtverci.

    Pokud v čtverci kolem kloubu `k` pixel flow nic nedetekuje (`flow_mag ≈ 0`) a kontrast videa se
    nemění (`contrast_diff ≈ 0`), vrací `w_still[t, k] -> 1.0` (statická pozice — avatar se nesmí
    hýbat ani naklápět!).

    Vrací `(flow_activity (T, K), w_still (T, K))` float32 v `[0, 1]`.
    """
    import cv2

    T = len(grays)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T < 2 or K == 0:
        return np.zeros((T, K), dtype=np.float32), np.zeros((T, K), dtype=np.float32)

    # Sjednotit rozlišení na max 320px šířky pro bleskový DIS optical flow (~1 ms / snímek)
    g0 = np.asarray(grays[0])
    H0, W0 = g0.shape[:2]
    scale_f = min(1.0, 320.0 / max(float(W0), 1.0))
    Wf = max(32, int(round(W0 * scale_f)))
    Hf = max(32, int(round(H0 * scale_f)))

    sx = float(Wf) / float(src_size[0]) if (src_size is not None and src_size[0] > 0) else scale_f
    sy = float(Hf) / float(src_size[1]) if (src_size is not None and src_size[1] > 0) else scale_f

    g_seq = []
    for t in range(T):
        gt = np.asarray(grays[t])
        if gt.ndim == 3:
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        if gt.shape[:2] != (Hf, Wf):
            gt = cv2.resize(gt, (Wf, Hf), interpolation=cv2.INTER_AREA)
        g_seq.append(gt.astype(np.uint8))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow_mag = np.zeros((T, Hf, Wf), dtype=np.float32)
    c_diff = np.zeros((T, Hf, Wf), dtype=np.float32)
    for t in range(T - 1):
        fl = dis.calc(g_seq[t], g_seq[t + 1], None)  # (Hf, Wf, 2) v px na zmenšeném obraze
        mag = np.hypot(fl[..., 0], fl[..., 1]) / max(scale_f, 1e-3)  # přepočet zpět na px zdrojového videa
        cd = np.abs(g_seq[t + 1].astype(np.float32) - g_seq[t].astype(np.float32)) / 255.0
        if t == 0:
            flow_mag[0] = mag
            c_diff[0] = cd
        else:
            flow_mag[t] = 0.5 * (flow_mag[t] + mag)
            c_diff[t] = 0.5 * (c_diff[t] + cd)
        flow_mag[t + 1] = mag
        c_diff[t + 1] = cd

    # Segmentované čtverce (grid_rows × grid_cols) přes bbox siluety (nebo přes celý snímek)
    nc = max(4, int(grid_cols))
    nr = max(4, int(grid_rows))
    flow_activity = np.zeros((T, K), dtype=np.float32)
    w_still = np.zeros((T, K), dtype=np.float32)

    for t in range(T):
        x0_b, y0_b, x1_b, y1_b = 0, 0, Wf, Hf
        if silhouette_masks is not None and t < len(silhouette_masks):
            m = np.asarray(silhouette_masks[t]) > 0
            if m.shape[:2] != (Hf, Wf):
                m = cv2.resize(m.astype(np.uint8), (Wf, Hf), interpolation=cv2.INTER_NEAREST) > 0
            ys = np.where(m.any(axis=1))[0]
            xs = np.where(m.any(axis=0))[0]
            if len(ys) >= 4 and len(xs) >= 4:
                y0_b, y1_b = int(ys[0]), int(ys[-1]) + 1
                x0_b, x1_b = int(xs[0]), int(xs[-1]) + 1

        xe = np.linspace(x0_b, x1_b, nc + 1)
        ye = np.linspace(y0_b, y1_b, nr + 1)
        cell_act = np.zeros((nr, nc), dtype=np.float32)
        for ri in range(nr):
            r0 = max(0, min(Hf - 1, int(round(ye[ri]))))
            r1 = max(r0 + 1, min(Hf, int(round(ye[ri + 1]))))
            for ci in range(nc):
                c0 = max(0, min(Wf - 1, int(round(xe[ci]))))
                c1 = max(c0 + 1, min(Wf, int(round(xe[ci + 1]))))
                fm_c = float(np.percentile(flow_mag[t, r0:r1, c0:c1], 80))
                cd_c = float(np.percentile(c_diff[t, r0:r1, c0:c1], 85))
                # Kombinovaná aktivita buňky: pokud ani pixel flow, ani kontrast nic nedetekují -> ~0
                a_fl = fm_c / max(float(flow_ref_px), 1e-3)
                a_cd = cd_c / max(float(contrast_ref), 1e-4)
                cell_act[ri, ci] = float(max(a_fl, a_cd))

        bw = max(float(x1_b - x0_b), 1.0)
        bh = max(float(y1_b - y0_b), 1.0)
        for k in range(K):
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk)):
                act = float(np.median(cell_act))
            else:
                ci = int(np.clip(np.floor((uk - x0_b) / bw * nc), 0, nc - 1))
                ri = int(np.clip(np.floor((vk - y0_b) / bh * nr), 0, nr - 1))
                act = float(cell_act[ri, ci])
            flow_activity[t, k] = float(np.clip(act, 0.0, 5.0))
            # Hladká brána klidu: při act=0 -> 1.0 (tuhé stání), při act=1 -> 0.37, při act>=2 -> ~0
            w_still[t, k] = float(np.exp(-(act * act)))

    return flow_activity, w_still


def still_flow_freeze_and_overlay_loss_torch(
    kp3d: "torch.Tensor",
    q: "torch.Tensor",
    uv_proj: "torch.Tensor",
    w_still: "torch.Tensor",
    torso_dof_idx: Sequence[int],
    *,
    fps: float = 30.0,
    img_h: float = 1080.0,
) -> "torch.Tensor":
    """Zastaví bezdůvodné naklápění a kývání avatara ve statické pozici (když pixel flow a kontrast
    v segmentovaných čtvercích videa nic nedetekují):

      1. Penalizuje 3D pohyb kloubů `||P(t+1) - P(t)||` a 2D posun promítnuté zelené kontury
         `||uv(t+1) - uv(t)||` (udržení stabilního overlay zelená vs. modrá) vážený `w_still`.
      2. Přímo trestá naklápění trupu (`lumbar_bend/flexion`, `thoracic_bend/flexion`) v čase i odchylku
         od mediánu statické pózy — model pak umí stát zcela v klidu bez kývání ze strany na stranu!
    """
    if torch is None or kp3d.shape[0] < 2:
        return kp3d.new_zeros(())

    ws_pair = torch.minimum(w_still[1:], w_still[:-1])  # (T-1, K)
    if float(ws_pair.sum()) < 1e-3:
        return kp3d.new_zeros(())

    # 1) 3D rychlost kloubů + červený-spline bez DIS pixel-flow (prudké zrychlení v klidových čtvercích!)
    dp3 = (kp3d[1:] - kp3d[:-1]).pow(2).sum(dim=-1)  # (T-1, K) [m^2]
    v3_mps = torch.sqrt(dp3 + 1e-10) * float(fps)
    l_p3 = (ws_pair * (dp3 * (float(fps) ** 2) + 0.35 * torch.expm1(torch.clamp(3.0 * v3_mps, 0.0, 4.0)))).mean()
    l_red_no_flow = kp3d.new_zeros(())
    if kp3d.shape[0] >= 3:
        acc_mps2 = torch.sqrt((kp3d[2:] - 2.0 * kp3d[1:-1] + kp3d[:-2]).pow(2).sum(dim=-1) + 1e-12) * (float(fps) ** 2)
        ws_mid = torch.minimum(w_still[1:-1], torch.minimum(w_still[:-2], w_still[2:]))
        ex_red = torch.relu(acc_mps2 - 0.55)
        l_red_no_flow = (ws_mid * (0.08 * ex_red.pow(2) + 0.25 * torch.expm1(torch.clamp(0.45 * ex_red, 0.0, 3.5)))).mean()

    # 2) Stabilita 2D projekce zelené kontury v obraze (zelená přes modrou se nesmí hýbat při 0 pixel flow)
    duv = (uv_proj[1:] - uv_proj[:-1]).pow(2).sum(dim=-1) / max(float(img_h) ** 2, 1.0)
    l_uv = (ws_pair * duv * 400.0).mean()

    # 3) Přímé znehybnění náklonů trupu při statickém videu (když průměrný pixel flow na těle ≈ 0)
    l_torso = kp3d.new_zeros(())
    if torso_dof_idx:
        ws_body = ws_pair.mean(dim=-1)  # (T-1,)
        q_t = q[:, list(torso_dof_idx)]  # (T, n_torso)
        dq_t = (q_t[1:] - q_t[:-1]) * float(fps)  # [rad/s]
        # Jakákoli úhlová rychlost náklonu trupu při statickém flow + odchylka od mediánu statického stoje
        l_torso_vel = (ws_body[:, None] * dq_t.pow(2)).mean()
        ws_f = w_still.mean(dim=-1)  # (T,)
        q_med = q_t.detach().median(dim=0, keepdim=True).values
        l_torso_drift = (ws_f[:, None] * (q_t - q_med).pow(2)).mean()
        l_torso = 2.5 * l_torso_vel + 6.0 * l_torso_drift

    return l_p3 + 0.8 * l_red_no_flow + l_uv + l_torso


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


def compute_dis_flow_at_joints(
    grays: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    src_size: tuple[int, int] | None = None,
    frames: Sequence[int] | np.ndarray | None = None,
    kp_score: np.ndarray | None = None,
    min_score: float = 0.25,
) -> np.ndarray:
    """Pravidlo 12 (`tok_klouby`): navzorkuje hustý 2D DIS optický tok `(T-1, K, 2)` v px zdrojového videa
    v polohách kloubů `uv_joints`. Nuluje tok přes časové mezery ve `frames` a detekční díry (`kp_score < min_score`)."""
    import cv2

    T = len(grays)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T < 2 or K == 0:
        return np.zeros((max(T - 1, 0), K, 2), dtype=np.float32)

    no_gap = np.ones(T - 1, dtype=bool)
    if frames is not None and len(frames) >= T:
        fr_diff = np.diff(np.asarray(frames[:T], dtype=np.int64))
        pos_d = fr_diff[fr_diff > 0]
        f_step = max(1, int(round(float(np.median(pos_d))))) if len(pos_d) else 1
        no_gap = (fr_diff > 0) & (fr_diff <= f_step)

    sc_ok = None
    if kp_score is not None:
        sc_arr = np.asarray(kp_score, dtype=np.float32)
        if sc_arr.shape[:2] == (T, K):
            sc_ok = sc_arr >= float(min_score)

    g0 = np.asarray(grays[0])
    H0, W0 = g0.shape[:2]
    scale_f = min(1.0, 320.0 / max(float(W0), 1.0))
    Wf = max(32, int(round(W0 * scale_f)))
    Hf = max(32, int(round(H0 * scale_f)))
    sx = float(Wf) / float(src_size[0]) if (src_size is not None and src_size[0] > 0) else scale_f
    sy = float(Hf) / float(src_size[1]) if (src_size is not None and src_size[1] > 0) else scale_f

    g_seq = []
    for t in range(T):
        gt = np.asarray(grays[t])
        if gt.ndim == 3:
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        if gt.shape[:2] != (Hf, Wf):
            gt = cv2.resize(gt, (Wf, Hf), interpolation=cv2.INTER_AREA)
        g_seq.append(gt.astype(np.uint8))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow_uv = np.zeros((T - 1, K, 2), dtype=np.float32)
    for t in range(T - 1):
        if not no_gap[t]:
            continue
        fl = dis.calc(g_seq[t], g_seq[t + 1], None)  # (Hf, Wf, 2)
        for k in range(K):
            if sc_ok is not None and not (sc_ok[t, k] and sc_ok[t + 1, k]):
                continue
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk) and np.isfinite(uv[t + 1, k]).all()):
                continue
            xi = int(np.clip(round(uk), 0, Wf - 1))
            yi = int(np.clip(round(vk), 0, Hf - 1))
            # Malé 3x3 okno pro robustní vzorek toku v poloze kloubu
            patch = fl[max(0, yi - 1):min(Hf, yi + 2), max(0, xi - 1):min(Wf, xi + 2)]
            flow_uv[t, k, 0] = float(np.median(patch[..., 0])) / max(sx, 1e-4)
            flow_uv[t, k, 1] = float(np.median(patch[..., 1])) / max(sy, 1e-4)
    return flow_uv


def dis_flow_joint_consistency_loss_torch(
    uv_proj: "torch.Tensor",
    flow_uv_gt: "torch.Tensor",
    *,
    img_h: float = 1080.0,
) -> "torch.Tensor":
    """Pravidlo 12 (`tok_klouby`): Huberova shoda 2D rychlosti promítnutých kloubů `uv[t+1] - uv[t]`
    s 2D vektorem DIS optického toku videa."""
    if torch is None or uv_proj.shape[0] < 2:
        return uv_proj.new_zeros(())
    duv = (uv_proj[1:] - uv_proj[:-1]) - flow_uv_gt.to(dtype=uv_proj.dtype, device=uv_proj.device)
    err = torch.sqrt(duv.pow(2).sum(dim=-1) + 1e-8) / max(float(img_h), 1.0)
    delta = 0.015
    huber = torch.where(err < delta, 0.5 * err * err / delta, err - 0.5 * delta)
    return huber.mean() * 40.0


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


def compute_joint_silhouette_dynamics(
    silhouette_masks: Sequence[np.ndarray],
    uv_joints: np.ndarray,
    *,
    grays: Sequence[np.ndarray] | None = None,
    mask_size: tuple[int, int] | None = None,
    src_size: tuple[int, int] | None = None,
    n_vstrips: int = 24,
    radius_frac: float = 0.09,
    ref_change: float = 0.12,
    lam_min: float = 0.04,
    lam_max: float = 22.0,
    a_base_mps2: float = 0.65,
    a_gain_mps2: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rozřeže siluetu **vertikálně** na pásy, změří odečtenou plochu siluety + změnu kontrastu videa
    v vertikálním pásu křivky pro každý kloub a snímek, a z toho odvodí:
      1. `band_change (T, K)`: kombinovaná změna vertikálního pásu siluety a kontrastu videa ∈ [0, 1].
      2. `smooth_strength (T, K)`: **reverzní** síla utažení splinu ∈ [0, 1] (klidný pás → 1.0).
      3. `lam_tk (T, K)`: per-joint, per-frame váha křivosti splinu ∈ [lam_min, lam_max].
      4. `a_max_tk (T, K)`: maximální fyzikálně dovolené zrychlení na křivce [m/s²] v pásu křivky
         — nemůže existovat rapidní zrychlení, pokud se nemění kontrast ani kontura videa v pásu křivky!
    """
    T = len(silhouette_masks)
    uv = np.asarray(uv_joints, dtype=np.float32)
    K = int(uv.shape[1]) if uv.ndim == 3 else 0
    if T == 0 or K == 0:
        z = np.zeros((T, K), dtype=np.float32)
        return (
            z,
            np.full((T, K), 0.5, dtype=np.float32),
            np.full((T, K), float(np.sqrt(lam_min * lam_max)), dtype=np.float32),
            np.full((T, K), float(a_base_mps2 + 0.5 * a_gain_mps2), dtype=np.float32),
        )

    m_bin = np.stack([(np.asarray(m) > 0).astype(np.float32) for m in silhouette_masks], axis=0)  # (T, H, W)
    _, Hm, Wm = m_bin.shape
    sx = 1.0
    sy = 1.0
    if src_size is not None and src_size[0] > 0 and src_size[1] > 0:
        mw, mh = mask_size if mask_size is not None else (Wm, Hm)
        sx = float(mw) / float(src_size[0])
        sy = float(mh) / float(src_size[1])

    # 1) Odečtená plocha siluety mezi sousedními snímky (symmetric difference)
    diff = np.zeros_like(m_bin)
    union = m_bin.copy()
    if T >= 2:
        d_pair = np.abs(m_bin[1:] - m_bin[:-1])
        diff[0] = d_pair[0]
        diff[-1] = d_pair[-1]
        union[0] = np.maximum(m_bin[0], m_bin[1])
        union[-1] = np.maximum(m_bin[-1], m_bin[-2])
        if T >= 3:
            diff[1:-1] = 0.5 * (d_pair[:-1] + d_pair[1:])
            union[1:-1] = np.maximum(m_bin[1:-1], np.maximum(m_bin[:-2], m_bin[2:]))

    # 2) Volitelná změna kontrastu videa mezi sousedními snímky (|ΔI| + |Δ∇I|) v rozlišení masky
    contrast_diff = None
    if grays is not None and len(grays) >= T:
        import cv2
        g_stack = np.empty((T, Hm, Wm), dtype=np.float32)
        for t in range(T):
            g = np.asarray(grays[t], dtype=np.float32)
            if g.ndim == 3:
                g = g.mean(axis=-1)
            if g.shape[0] != Hm or g.shape[1] != Wm:
                g = cv2.resize(g, (Wm, Hm), interpolation=cv2.INTER_AREA)
            if float(g.max()) > 1.5:
                g = g / 255.0
            g_stack[t] = g
        # Lokální prostorový kontrast (hrany): |dI/dx| + |dI/dy|
        grad_x = np.abs(np.diff(g_stack, axis=2, prepend=g_stack[:, :, :1]))
        grad_y = np.abs(np.diff(g_stack, axis=1, prepend=g_stack[:, :1, :]))
        edge_mag = grad_x + grad_y
        contrast_diff = np.zeros((T, Hm, Wm), dtype=np.float32)
        if T >= 2:
            c_pair = 0.55 * np.abs(g_stack[1:] - g_stack[:-1]) + 0.45 * np.abs(edge_mag[1:] - edge_mag[:-1])
            contrast_diff[0] = c_pair[0]
            contrast_diff[-1] = c_pair[-1]
            if T >= 3:
                contrast_diff[1:-1] = 0.5 * (c_pair[:-1] + c_pair[1:])

    # 3) Vertikální rozřezání siluety na pásy (sloupce) + lokální vertikální pás kolem každého kloubu
    nv = max(4, int(n_vstrips))
    band_change = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        ys = np.where(union[t].any(axis=1))[0]
        xs = np.where(union[t].any(axis=0))[0]
        y_top = int(ys[0]) if len(ys) >= 2 else 0
        y_bot = int(ys[-1]) + 1 if len(ys) >= 2 else Hm
        x_lft = int(xs[0]) if len(xs) >= 2 else 0
        x_rgt = int(xs[-1]) + 1 if len(xs) >= 2 else Wm
        bbox_h = max(y_bot - y_top, 16)
        bbox_w = max(x_rgt - x_lft, 16)

        # Vertikální řezy siluety přes šířku postavy: pro každý svislý pás [xs0, xs1]
        vstrip_vals = np.zeros(nv, dtype=np.float32)
        edges_x = np.linspace(x_lft, x_rgt, nv + 1)
        for s_i in range(nv):
            xs0 = max(0, min(Wm - 1, int(round(edges_x[s_i]))))
            xs1 = max(xs0 + 1, min(Wm, int(round(edges_x[s_i + 1]))))
            d_s = float(diff[t, y_top:y_bot, xs0:xs1].sum())
            u_s = float(union[t, y_top:y_bot, xs0:xs1].sum())
            a_s = float((y_bot - y_top) * (xs1 - xs0))
            vstrip_vals[s_i] = float(np.clip(d_s / max(u_s, 0.10 * a_s, 1.0), 0.0, 1.0))

        rad_x = max(4, int(round(max(float(bbox_w) / float(nv) * 1.25, float(radius_frac) * 0.55 * bbox_h))))
        rad_y = max(8, int(round(float(radius_frac) * 1.15 * bbox_h)))

        ii_d = np.pad(diff[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ii_u = np.pad(union[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ii_c = (
            np.pad(contrast_diff[t], ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
            if contrast_diff is not None
            else None
        )
        glob_d = float(ii_d[Hm, Wm]) / max(float(ii_u[Hm, Wm]), 1.0)

        for k in range(K):
            uk = float(uv[t, k, 0]) * sx
            vk = float(uv[t, k, 1]) * sy
            if not (np.isfinite(uk) and np.isfinite(vk)):
                band_change[t, k] = float(np.clip(glob_d, 0.0, 1.0))
                continue

            # a) Příslušný vertikální řez siluety pro sloupec x = uk
            s_idx = int(np.clip(np.floor((uk - x_lft) / max(float(bbox_w), 1.0) * nv), 0, nv - 1))
            ch_vstrip = float(vstrip_vals[s_idx])

            # b) Lokální vertikální pás kolem kloubu (úzký v X, delší v Y)
            x0 = max(0, min(Wm - 1, int(round(uk)) - rad_x))
            x1 = max(x0 + 1, min(Wm, int(round(uk)) + rad_x + 1))
            y0 = max(0, min(Hm - 1, int(round(vk)) - rad_y))
            y1 = max(y0 + 1, min(Hm, int(round(vk)) + rad_y + 1))
            area_win = float((x1 - x0) * (y1 - y0))
            d_sum = float(ii_d[y1, x1] - ii_d[y0, x1] - ii_d[y1, x0] + ii_d[y0, x0])
            u_sum = float(ii_u[y1, x1] - ii_u[y0, x1] - ii_u[y1, x0] + ii_u[y0, x0])
            ch_local_sil = float(np.clip(d_sum / max(u_sum, 0.15 * area_win, 1.0), 0.0, 1.0))

            # Kombinace vertikálního řezu siluety a lokálního pásu (55 % lokální pás + 45 % celý vertikální řez)
            ch_sil = 0.55 * ch_local_sil + 0.45 * ch_vstrip

            # c) Změna kontrastu videa v tomto vertikálním pásu křivky
            if ii_c is not None:
                c_sum = float(ii_c[y1, x1] - ii_c[y0, x1] - ii_c[y1, x0] + ii_c[y0, x0])
                # Průměrná změna kontrastu v pásu škálovaná tak, aby ~0.12 ΔI/Δ∇I odpovídalo silnému pohybu
                ch_contrast = float(np.clip((c_sum / max(area_win, 1.0)) * 3.5, 0.0, 1.0))
                # Pokud se nemění ani silueta, ani kontrast videa v pásu -> band_change -> 0!
                band_change[t, k] = float(np.clip(0.65 * ch_sil + 0.35 * ch_contrast, 0.0, 1.0))
            else:
                band_change[t, k] = ch_sil

    # Reverzní mapování: malá odečtená plocha & klidný kontrast v vertikálním pásu -> maximální utažení (1.0)
    ref = max(float(ref_change), 1e-4)
    smooth_strength = (1.0 / (1.0 + (band_change / ref) ** 2)).astype(np.float32)
    lmin = max(float(lam_min), 1e-4)
    lmax = max(float(lam_max), lmin)
    lam_tk = (lmin * np.power(lmax / lmin, smooth_strength)).astype(np.float32)
    # Maximální fyzikálně přípustné zrychlení na křivce [m/s²] řízené změnou kontury/kontrastu v pásu
    a_max_tk = (float(a_base_mps2) + float(a_gain_mps2) * band_change).astype(np.float32)
    return band_change, smooth_strength, lam_tk, a_max_tk
