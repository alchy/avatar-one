"""DIS optical flow stillness, konzistence 2D toku na kloubech a vertikální dynamika siluety."""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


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


__all__ = [
    "compute_dis_flow_at_joints",
    "compute_grid_pixel_flow_stillness",
    "compute_joint_silhouette_dynamics",
    "dis_flow_joint_consistency_loss_torch",
    "still_flow_freeze_and_overlay_loss_torch",
]
