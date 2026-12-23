"""Průzkum natočení těla kolem osy páteře (yaw kolem normály podlahy `fn`) pro `refine_segment`.

Tři nezávisle vypínatelné části (ablace přes `YawExploreConfig` nebo env `AVATAR_YAW_*`):
  A) `yaw_sweep_apply`: před Fází 1 vyzkouší diskrétní yaw offsety δ ∈ ±{8, 16, 25, 35}° kolem `fn` (rigidní rotace
     kolem pánve + vektorizované přepočítání pozice pánve IRLS), Viterbi přes kandidáty s penalizací yaw rychlosti,
     vyhlazení a přijetí jen oken se zřetelným zlepšením normalizované 2D reprojekční chyby.
  B) `YawSplit`: kotva rotace pánve ve Fázi 1 rozdělená na yaw (kolem `fn`) a náklon — slabší kotva na yaw.
  C) `twist_settings`: volnější torzní prior trupu (mrtvá zóna 10° → 15°) jen při chůzi/lokomoci.
Plus čisté metriky pro měření (`reproj_err_2d`, `yaw_rate_stats`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from avatar_one.sdk.core.bspline import _smooth_1d_tridiag
from avatar_one.sdk.nn.kin import rotvec_to_R as _rotvec_to_R

YAW_RATE_LIMIT_DEG_S = 260.0
_LOCO_TOKENS = ("walk", "catwalk", "runway", "run", "jog", "gait")


@dataclass(frozen=True)
class YawExploreConfig:
    sweep: bool = True                     # A) yaw sweep před Fází 1
    sweep_deg: tuple[float, ...] = (0.0, 8.0, -8.0, 16.0, -16.0, 25.0, -25.0, 35.0, -35.0)
    sweep_rel_margin: float = 0.04         # min. relativní zlepšení per-frame 2D chyby (vyhlazené)
    sweep_abs_margin: float = 0.0015       # min. absolutní zlepšení (normalizováno výškou postavy)
    sweep_rate_cap_deg_s: float = 120.0    # max. rychlost změny offsetu δ(t) (celek hlídá 260 °/s ve Fázi 1)
    sweep_pair_w: float = 0.08             # Viterbi penalizace změny δ mezi snímky (na krok 8°)
    sweep_minifit_steps: int = 20          # krátké vektorizované doladění kloubů per kandidát (0 = jen rigidní)
    sweep_max_batch: int = 1400            # max. kandidátů × snímků v jedné dávce (jinak podvzorkování snímků)
    sweep_global_margin: float = 0.01      # min. globální relativní zlepšení pro přijetí
    axis: str = "spine"                    # osa yaw: "spine" (lokální osa páteře pánve R·e_y) | "floor" (fn)
    anchor_split: bool = True              # B) oddělená yaw/tilt kotva
    yaw_anchor_w: float = 0.25             # váha yaw složky kotvy relativně k tilt (1.0 = původní izotropní)
    yaw_lr_mult: float = 1.0               # >1 přidá samostatný yaw B-spline parametr s lr * mult
    twist_loco: bool = True                # C) volnější torzní prior při lokomoci
    twist_deadzone_deg: float = 10.0
    twist_deadzone_loco_deg: float = 15.0
    twist_q_w_loco: float = 0.5            # násobek váhy |lumbar+thoracic twist| prioru při lokomoci

    @classmethod
    def from_env(cls, base: "YawExploreConfig | None" = None) -> "YawExploreConfig":
        """Env override: AVATAR_YAW_SWEEP / AVATAR_YAW_ANCHOR / AVATAR_YAW_TWIST_LOCO (0/1),
        AVATAR_YAW_ANCHOR_W, AVATAR_YAW_LR_MULT, AVATAR_YAW_SWEEP_DEG (čárkami oddělené stupně)."""
        cfg = base or cls()
        env = os.environ
        upd: dict = {}
        for key, name in (("AVATAR_YAW_SWEEP", "sweep"), ("AVATAR_YAW_ANCHOR", "anchor_split"),
                          ("AVATAR_YAW_TWIST_LOCO", "twist_loco")):
            if env.get(key, "").strip() != "":
                upd[name] = env[key].strip().lower() not in ("0", "false", "no", "off")
        for key, name in (("AVATAR_YAW_ANCHOR_W", "yaw_anchor_w"), ("AVATAR_YAW_LR_MULT", "yaw_lr_mult"),
                          ("AVATAR_YAW_TWIST_DZ", "twist_deadzone_loco_deg"),
                          ("AVATAR_YAW_MINIFIT", "sweep_minifit_steps")):
            if env.get(key, "").strip() != "":
                upd[name] = type(getattr(cfg, name))(float(env[key]))
        if env.get("AVATAR_YAW_AXIS", "").strip():
            upd["axis"] = env["AVATAR_YAW_AXIS"].strip()
        if env.get("AVATAR_YAW_SWEEP_DEG", "").strip():
            upd["sweep_deg"] = tuple(float(x) for x in env["AVATAR_YAW_SWEEP_DEG"].split(",") if x.strip())
        valid = {f.name for f in fields(cls)}
        return replace(cfg, **{k: v for k, v in upd.items() if k in valid})


# ----------------------------------------------------------------------------------------------- geometrie
def rot_about_axis_np(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rodrigues: jednotková osa (3,), úhly (N,) → (N, 3, 3)."""
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    ang = np.asarray(ang, dtype=np.float64).reshape(-1)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1.0 - c) * (K @ K)[None]


def hpx_from_obs(uv_obs: np.ndarray, w_obs: np.ndarray, hpx_est: np.ndarray | None = None) -> np.ndarray:
    """Per-frame výška postavy v px (T,) — shodné s normalizací `init_err_2d` v `refine_segment`."""
    if hpx_est is not None:
        return np.asarray(hpx_est, dtype=np.float64)
    T = len(uv_obs)
    ys = np.where(w_obs > 0, uv_obs[..., 1], np.nan)
    has_y = np.isfinite(ys).any(axis=1)
    hpx = np.full(T, np.nan, dtype=np.float64)
    if has_y.any():
        hpx[has_y] = np.nanmax(ys[has_y], axis=1) - np.nanmin(ys[has_y], axis=1)
    med = float(np.nanmedian(hpx)) if np.isfinite(hpx).any() else 200.0
    return np.where(np.isfinite(hpx) & (hpx > 20.0), hpx, max(med, 50.0))


def _frame_err(X: np.ndarray, uv_obs, w_obs, f_t, cx_t, cy_t, hpx) -> tuple[np.ndarray, np.ndarray]:
    """X (..., T, K, 3) → (per-frame vážená normalizovaná chyba (..., T), suma vah (T,))."""
    z = np.maximum(X[..., 2], 0.1)
    u = f_t[:, None] * X[..., 0] / z + cx_t[:, None]
    v = f_t[:, None] * X[..., 1] / z + cy_t[:, None]
    d = np.hypot(u - uv_obs[..., 0], v - uv_obs[..., 1]) / np.maximum(hpx[:, None], 50.0)
    wsum = w_obs.sum(-1)
    return (w_obs * d).sum(-1) / np.maximum(wsum, 1e-6), wsum


def reproj_err_2d(X: np.ndarray, uv_obs, w_obs, f_t, cx_t, cy_t, hpx) -> float:
    """Globální metrika identická s `init_err_2d` (vážený průměr přes všechny snímky a klouby)."""
    e_t, wsum = _frame_err(np.asarray(X, np.float64), uv_obs, w_obs, f_t, cx_t, cy_t, hpx)
    return float((e_t * wsum).sum() / max(float(w_obs.sum()), 1.0))


def batched_root_ls(kp_loc: np.ndarray, uv_obs, w_obs, f_t, cx_t, cy_t, hpx, iters: int = 3) -> np.ndarray:
    """Vektorizovaná IRLS-Huber 3×3 soustava pro pozici pánve: kp_loc (..., T, K, 3) → pel (..., T, 3).

    Stejná formulace jako `refine.solve_root_ls` (bez časového vyhlazení), ale přes všechny kandidáty a snímky naráz.
    """
    kp = np.asarray(kp_loc, dtype=np.float64)
    rx = (uv_obs[..., 0] - cx_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    ry = (uv_obs[..., 1] - cy_t[:, None]) / np.maximum(f_t[:, None], 1.0)
    px, py, pz = kp[..., 0], kp[..., 1], kp[..., 2]
    w0 = np.broadcast_to(np.asarray(w_obs, np.float64), px.shape)
    w = w0.copy()
    delta = (0.03 * np.maximum(hpx, 50.0) / np.maximum(f_t, 1.0))[:, None]
    sol = np.zeros(px.shape[:-1] + (3,), dtype=np.float64)
    for _ in range(iters):
        # Normální rovnice: řádky [1, 0, -rx] (x) a [0, 1, -ry] (y)
        Sw, Swx, Swy = w.sum(-1), (w * rx).sum(-1), (w * ry).sum(-1)
        Swr2 = (w * (rx * rx + ry * ry)).sum(-1)
        bx = (w * (rx * pz - px)).sum(-1)
        by = (w * (ry * pz - py)).sum(-1)
        bz = -(w * rx * (rx * pz - px)).sum(-1) - (w * ry * (ry * pz - py)).sum(-1)
        A = np.zeros(Sw.shape + (3, 3))
        A[..., 0, 0] = Sw
        A[..., 1, 1] = Sw
        A[..., 0, 2] = A[..., 2, 0] = -Swx
        A[..., 1, 2] = A[..., 2, 1] = -Swy
        A[..., 2, 2] = Swr2
        A = A + 1e-9 * np.eye(3)
        b = np.stack([bx, by, bz], -1)
        sol = np.linalg.solve(A, b[..., None])[..., 0]
        sol[..., 2] = np.maximum(sol[..., 2], 0.35)
        zi = np.maximum(pz + sol[..., 2:3], 0.1)
        err = np.hypot((px + sol[..., 0:1]) / zi - rx, (py + sol[..., 1:2]) / zi - ry)
        w = w0 * np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-9))
    return sol


def _viterbi(cost: np.ndarray, deltas: np.ndarray, max_step: float, pair_w: float, step_unit: float) -> np.ndarray:
    """cost (C, T) → index kandidáta pro každý snímek (T,) s penalizací/limitem změny δ mezi snímky."""
    C, T = cost.shape
    dd = np.abs(deltas[:, None] - deltas[None, :])
    trans = pair_w * (dd / step_unit) ** 2
    trans[dd > max_step + 1e-9] = np.inf
    acc = cost[:, 0].copy()
    back = np.zeros((C, T), dtype=np.int64)
    for t in range(1, T):
        tot = acc[:, None] + trans  # (prev, cur)
        back[:, t] = np.argmin(tot, axis=0)
        acc = tot[back[:, t], np.arange(C)] + cost[:, t]
    path = np.zeros(T, dtype=np.int64)
    path[-1] = int(np.argmin(acc))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def _box(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), len(x)))
    if k <= 1:
        return x.astype(np.float64)
    pad = k // 2
    xp = np.pad(np.asarray(x, np.float64), (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def _rate_clamp(d: np.ndarray, max_step: float) -> np.ndarray:
    """Symetrické omezení |Δδ| ≤ max_step (průměr dopředného a zpětného průchodu, opakováno do konvergence)."""
    out = np.asarray(d, np.float64).copy()
    for _ in range(8):
        fw = out.copy()
        for t in range(1, len(fw)):
            fw[t] = np.clip(fw[t], fw[t - 1] - max_step, fw[t - 1] + max_step)
        bw = out.copy()
        for t in range(len(bw) - 2, -1, -1):
            bw[t] = np.clip(bw[t], bw[t + 1] - max_step, bw[t + 1] + max_step)
        out = 0.5 * (fw + bw)
        if len(out) < 2 or np.abs(np.diff(out)).max() <= max_step * 1.001:
            break
    return out


def _spine_axes(Rt0: torch.Tensor, fn: np.ndarray, axis: str) -> np.ndarray:
    """Světová osa yaw pro každý snímek (T, 3): lokální osa páteře pánve `R @ e_y` (\"spine\") nebo normála podlahy."""
    if axis == "floor":
        return np.broadcast_to(np.asarray(fn, np.float64), (len(Rt0), 3)).copy()
    a = Rt0[:, :, 1].detach().cpu().numpy().astype(np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def _rot_per_frame(axes: np.ndarray, d: np.ndarray) -> np.ndarray:
    """axes (T, 3), d (..., T) → rotace (..., T, 3, 3) kolem osy snímku."""
    a = axes / np.maximum(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-9)
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -a[..., 2], a[..., 1], -a[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = a[..., 2], -a[..., 1], a[..., 0]
    s, c = np.sin(d)[..., None, None], np.cos(d)[..., None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


class _Scorer:
    """Per-frame 2D chyba (metrika `init_err_2d`) pro yaw offsety δ (C, Ts) na podvzorkovaných snímcích `sel`.

    `minifit_steps > 0`: krátké vektorizované doladění (q, náklon pánve, pozice pánve) pro všechny kandidáty naráz
    (yaw zůstává pevně na kandidátovi) — férové porovnání yaw po přizpůsobení kloubů, ne jen rigidní rotace.
    """

    def __init__(self, ctx: dict, sel: np.ndarray, cfg: YawExploreConfig):
        self.c, self.sel, self.cfg = ctx, sel, cfg
        g = lambda k: np.asarray(ctx[k], np.float64)[sel]  # noqa: E731
        self.uv, self.w, self.f, self.cx, self.cy, self.hpx = g("uv"), g("w"), g("f"), g("cx"), g("cy"), g("hpx")
        self.kp, self.axes = g("kp"), g("axes")

    def __call__(self, d: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(d)
        Ry = _rot_per_frame(self.axes, d)                                    # (C, Ts, 3, 3)
        kp_c = np.einsum("ctij,tkj->ctki", Ry, self.kp)
        pel_c = batched_root_ls(kp_c, self.uv, self.w, self.f, self.cx, self.cy, self.hpx)
        if int(self.cfg.sweep_minifit_steps) <= 0 or self.c.get("kin") is None:
            return _frame_err(kp_c + pel_c[:, :, None], self.uv, self.w, self.f, self.cx, self.cy, self.hpx)[0]
        return self._minifit(Ry, pel_c)

    def _minifit(self, Ry: np.ndarray, pel_c: np.ndarray) -> np.ndarray:
        c, kin = self.c, self.c["kin"]
        C, Ts = Ry.shape[:2]
        N = C * Ts
        dev, dt = c["qt0"].device, torch.float32
        sel_t = torch.as_tensor(self.sel, device=dev)
        R0 = (torch.as_tensor(Ry, dtype=dt, device=dev) @ c["Rt0"][sel_t][None]).reshape(N, 3, 3)
        q0 = c["qt0"][sel_t].repeat(C, 1)
        bt, Hh = c["bt"][sel_t].repeat(C, 1), c["Hh"][sel_t].repeat(C)
        off0 = kin.offset[0] * Hh[:, None]
        pel0 = torch.as_tensor(pel_c.reshape(N, 3), dtype=dt, device=dev)
        rep = lambda x: torch.as_tensor(np.tile(x, (C,) + (1,) * (x.ndim - 1)), dtype=dt, device=dev)  # noqa: E731
        uv, w, hpx = rep(self.uv), rep(self.w), rep(self.hpx)[:, None]
        fa, ca, da = rep(self.f)[:, None], rep(self.cx)[:, None], rep(self.cy)[:, None]
        z_sc = torch.ones(3, dtype=dt, device=dev)
        z_sc[2] = max(1.0, min(10.0, float(np.median(pel_c[..., 2])) / 3.0))
        dq = torch.zeros_like(q0, requires_grad=True)
        dtilt = torch.zeros((N, 2), dtype=dt, device=dev, requires_grad=True)  # lokální x/z → yaw (y) zůstává pevný
        dpel = torch.zeros((N, 3), dtype=dt, device=dev, requires_grad=True)
        opt = torch.optim.Adam([{"params": [dq], "lr": 0.045}, {"params": [dtilt, dpel], "lr": 0.02}])
        n = int(self.cfg.sweep_minifit_steps)

        def _kp():
            rv = torch.stack([dtilt[:, 0], torch.zeros_like(dtilt[:, 0]), dtilt[:, 1]], -1)
            R = R0 @ _rotvec_to_R(rv)
            pel = pel0 + dpel * z_sc
            q = q0 + dq
            Rw, Pw, sf = kin.fk(R, pel - (R @ off0[..., None])[..., 0], q, Hh, bt)
            return kin.keypoints(Rw, Pw, sf, Hh), q

        for st in range(n):
            for pg, lr0 in zip(opt.param_groups, (0.045, 0.02)):
                pg["lr"] = lr0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, n - 1))))
            kp3, q = _kp()
            z = kp3[..., 2].clamp(min=0.1)
            uvp = torch.stack([fa * kp3[..., 0] / z + ca, fa * kp3[..., 1] / z + da], -1)
            d2 = (uvp - uv).norm(dim=-1) / hpx.clamp(min=50.0)
            h2 = torch.where(d2 < 0.015, 0.5 * d2 * d2 / 0.015, d2 - 0.0075)
            l2d = (w * h2).sum(-1) / w.sum(-1).clamp(min=1.0)
            rom = (torch.relu(kin.rom_lo - q) + torch.relu(q - kin.rom_hi)).pow(2).mean(-1)
            reg = 0.05 * dq.pow(2).mean(-1) + 0.35 * dtilt.pow(2).mean(-1) + 0.6 * dpel.pow(2).mean(-1)
            loss = (22.0 * l2d + reg + 6.0 * rom).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            kp3, _ = _kp()
        X = kp3.reshape(C, Ts, -1, 3).cpu().numpy().astype(np.float64)
        return _frame_err(X, self.uv, self.w, self.f, self.cx, self.cy, self.hpx)[0]


def _clean_mask(ok: np.ndarray, gap: int = 4, min_run: int = 5) -> np.ndarray:
    """Zavře krátké mezery (≤ gap) a zahodí krátké úseky (< min_run)."""
    m = ok.copy()
    T = len(m)
    for val, ln in ((False, gap), (True, min_run)):
        i = 0
        while i < T:
            if m[i] != val:
                i += 1
                continue
            j = i
            while j < T and m[j] == val:
                j += 1
            if val and (j - i) < ln:
                m[i:j] = False
            elif (not val) and i > 0 and j < T and (j - i) <= ln:
                m[i:j] = True
            i = j
    return m


def yaw_sweep(ctx: dict, fps: float, cfg: YawExploreConfig) -> tuple[np.ndarray, dict]:
    """Najde časově koherentní yaw offset δ(t) [rad] kolem osy páteře minimalizující 2D chybu → (δ (T,), info)."""
    kp, uv, w = (np.asarray(ctx[k], np.float64) for k in ("kp", "uv", "w"))
    T = len(kp)
    f, cx, cy, hpx = (np.asarray(ctx[k], np.float64) for k in ("f", "cx", "cy", "hpx"))
    err0_glob = reproj_err_2d(kp + np.asarray(ctx["pel"], np.float64)[:, None], uv, w, f, cx, cy, hpx)
    info: dict = {"sweep_err0": err0_glob, "sweep_err": err0_glob, "sweep_accept_frac": 0.0,
                  "sweep_mean_abs_deg": 0.0, "sweep_max_abs_deg": 0.0, "sweep_applied": False}
    degs = np.array(sorted(set(float(d) for d in cfg.sweep_deg) | {0.0}), dtype=np.float64)
    if T < 6 or len(degs) < 2:
        return np.zeros(T), info
    deltas = np.radians(degs)
    C = len(deltas)
    stride = max(1, int(math.ceil(C * T / max(int(cfg.sweep_max_batch), C))))
    sel = np.unique(np.r_[np.arange(0, T, stride), T - 1])
    fps_s = float(fps) * (len(sel) - 1) / max(T - 1, 1)
    scorer = _Scorer(ctx, sel, cfg)
    err_c = scorer(np.repeat(deltas[:, None], len(sel), axis=1))          # (C, Ts)
    wsum = w[sel].sum(-1)
    i0 = int(np.argmin(np.abs(degs)))
    valid = wsum > 1e-6
    scale = max(float(np.median(err_c[i0][valid])) if valid.any() else 0.05, 0.005)
    cost = err_c / scale + 0.02 * (deltas[:, None] / max(np.abs(deltas).max(), 1e-6)) ** 2
    cost[:, ~valid] = 0.0
    gaps = np.diff(np.sort(deltas))
    max_step = max(math.radians(YAW_RATE_LIMIT_DEG_S) / max(fps_s, 1.0), 1.05 * float(gaps.max()))
    d = deltas[_viterbi(cost, deltas, max_step, cfg.sweep_pair_w, math.radians(8.0))]
    d = _smooth_1d_tridiag(d.astype(np.float32), lam=4.0 / stride).astype(np.float64)
    e0 = err_c[i0]
    gain = _box(np.where(valid, e0 - scorer(d)[0], 0.0), max(3, 7 // stride))
    ok = _clean_mask(gain > np.maximum(cfg.sweep_abs_margin, cfg.sweep_rel_margin * _box(e0, max(3, 7 // stride))),
                     gap=max(1, 4 // stride), min_run=max(2, 5 // stride))
    if not ok.any():
        return np.zeros(T), info
    # Měkké náběhy/doběhy přijatých oken, interpolace na všechny snímky a limit rychlosti změny offsetu
    m = np.clip(_box(ok.astype(np.float64), max(3, 5 // stride)), 0.0, 1.0)
    d_full = np.interp(np.arange(T), sel, d * m)
    d_full = _rate_clamp(d_full, math.radians(cfg.sweep_rate_cap_deg_s) / max(float(fps), 1.0))
    e_f = scorer(d_full[sel])[0]
    glob0 = float((e0 * wsum).sum() / max(wsum.sum(), 1.0))
    glob_f = float((e_f * wsum).sum() / max(wsum.sum(), 1.0))
    info["sweep_fit_gain_rel"] = float(1.0 - glob_f / max(glob0, 1e-9))
    if not glob_f < glob0 * (1.0 - cfg.sweep_global_margin):
        info["sweep_rejected_global"] = True
        return np.zeros(T), info
    info.update({"sweep_accept_frac": float(ok.mean()), "sweep_mean_abs_deg": float(np.degrees(np.abs(d_full)).mean()),
                 "sweep_max_abs_deg": float(np.degrees(np.abs(d_full)).max()), "sweep_applied": True})
    return d_full, info


def yaw_sweep_apply(Rt0: torch.Tensor, kp_loc0: np.ndarray, pel_ls: np.ndarray, uv_obs, w_obs, f_t, cx_t, cy_t,
                    hpx_est: np.ndarray | None, fn: np.ndarray, fps: float, cfg: YawExploreConfig, solve_root_ls,
                    pel_nn: np.ndarray, stats: dict | None = None, kin=None, qt0: torch.Tensor | None = None,
                    bt: torch.Tensor | None = None, Hh: torch.Tensor | None = None,
                    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """A) Aplikuje nalezený δ(t): R' = Rot(a_t, δ) @ R (a_t = osa páteře), rigidní rotace bodů kolem pánve + nové `pel_ls`."""
    hpx = hpx_from_obs(uv_obs, w_obs, hpx_est)
    axes = _spine_axes(Rt0, fn, cfg.axis)
    ctx = dict(kp=kp_loc0, pel=pel_ls, uv=uv_obs, w=w_obs, f=f_t, cx=cx_t, cy=cy_t, hpx=hpx, axes=axes,
               kin=kin if (qt0 is not None and bt is not None and Hh is not None) else None, qt0=qt0, Rt0=Rt0, bt=bt, Hh=Hh)
    delta, info = yaw_sweep(ctx, fps, cfg)
    if stats is not None:
        stats.update(info)
    if not info.get("sweep_applied") or not np.any(np.abs(delta) > 1e-6):
        return Rt0, kp_loc0, pel_ls
    Ry = _rot_per_frame(axes, delta).astype(np.float32)
    kp_new = np.einsum("tij,tkj->tki", Ry, np.asarray(kp_loc0, np.float32)).astype(np.float32)
    Rt_new = torch.as_tensor(Ry, dtype=Rt0.dtype, device=Rt0.device) @ Rt0
    pel_new = solve_root_ls(kp_new, uv_obs, w_obs, f_t, cx_t, cy_t, pel_fallback=pel_nn, lam_smooth=1.5, hpx_arr=hpx_est)
    err_new = reproj_err_2d(kp_new + pel_new[:, None], np.asarray(uv_obs, np.float64), np.asarray(w_obs, np.float64),
                            np.asarray(f_t, np.float64), np.asarray(cx_t, np.float64), np.asarray(cy_t, np.float64), hpx)
    if stats is not None:
        stats["sweep_err"] = err_new
    return Rt_new, kp_new, pel_new


# ----------------------------------------------------------------------------------------------- B) kotva
class YawSplit:
    """Rozklad lokálního rotačního vektoru `d_rot` (R = Rt0 @ exp(d_rot)) na yaw kolem osy páteře a náklon.

    Osa yaw v lokálním rámu pánve: `e_y` ("spine") nebo `a_t = Rt0ᵀ fn` ("floor"); yaw složka = ⟨d_rot, a_t⟩.
    Při `anchor_split=False` je vše bitově shodné s původní izotropní kotvou `d_rot.pow(2).mean()`.
    """

    def __init__(self, Rt0: torch.Tensor, fn_t: torch.Tensor, n_ctrl: int, cfg: YawExploreConfig, base_lr: float):
        self.cfg = cfg
        if cfg.axis == "floor":
            self.a = (Rt0.transpose(-1, -2) @ fn_t).detach()  # (T, 3)
        else:
            self.a = torch.zeros((len(Rt0), 3), dtype=Rt0.dtype, device=Rt0.device)
            self.a[:, 1] = 1.0
        self.base_lr = float(base_lr)
        use_lr = bool(cfg.anchor_split) and float(cfg.yaw_lr_mult) != 1.0
        self.yaw_ctrl = (torch.zeros((n_ctrl, 1), dtype=Rt0.dtype, device=Rt0.device, requires_grad=True)
                         if use_lr else None)

    def param_groups(self) -> list[dict]:
        if self.yaw_ctrl is None:
            return []
        return [{"params": [self.yaw_ctrl], "lr": self.base_lr * float(self.cfg.yaw_lr_mult)}]

    def params(self) -> list[torch.Tensor]:
        return [] if self.yaw_ctrl is None else [self.yaw_ctrl]

    def d_rot(self, B: torch.Tensor, drot_ctrl: torch.Tensor) -> torch.Tensor:
        d = B @ drot_ctrl
        if self.yaw_ctrl is not None:
            d = d + (B @ self.yaw_ctrl) * self.a
        return d

    def anchor(self, d_rot: torch.Tensor) -> torch.Tensor:
        if not self.cfg.anchor_split:
            return d_rot.pow(2).mean()
        y = (d_rot * self.a).sum(-1, keepdim=True)
        tilt = d_rot - y * self.a
        return (float(self.cfg.yaw_anchor_w) * y.pow(2) + tilt.pow(2).sum(-1, keepdim=True)).mean() / 3.0


# ----------------------------------------------------------------------------------------------- C) twist
def is_locomotion(kind: str, q_init: np.ndarray, dof_ix: dict[str, int]) -> bool:
    """Chůze/lokomoce: token v názvu klipu nebo protifázové střídání flexe kyčlí (rozkmit > 30°, ≥ 2 přechody)."""
    k_low = (kind or "").lower()
    if any(tok in k_low for tok in _LOCO_TOKENS):
        return True
    il, ir = dof_ix.get("hip_flexion_l"), dof_ix.get("hip_flexion_r")
    if il is None or ir is None or len(q_init) < 10:
        return False
    d = _box(np.asarray(q_init[:, il] - q_init[:, ir], np.float64), 3)
    amp = float(np.percentile(d, 90) - np.percentile(d, 10))
    dc = d - float(np.median(d))
    crossings = int(np.sum(np.sign(dc[1:]) * np.sign(dc[:-1]) < 0))
    return amp > math.radians(30.0) and crossings >= 2


def twist_settings(cfg: YawExploreConfig, kind: str, q_init: np.ndarray, dof_ix: dict[str, int],
                   stats: dict | None = None) -> tuple[float, float]:
    """→ (mrtvá zóna půdorysného zkroucení trupu [°], násobek váhy q-twist prioru)."""
    loco = is_locomotion(kind, q_init, dof_ix)
    if stats is not None:
        stats["locomotion"] = bool(loco)
    if cfg.twist_loco and loco:
        return float(cfg.twist_deadzone_loco_deg), float(cfg.twist_q_w_loco)
    return float(cfg.twist_deadzone_deg), 1.0


# ----------------------------------------------------------------------------------------------- metriky
def yaw_rate_stats(R: np.ndarray, fn: np.ndarray, fps: float, prefix: str = "") -> dict:
    """Yaw rychlost pánve kolem `fn` z rotací (T,3,3): p95 [°/s], max skok [°/snímek], počet porušení 260 °/s."""
    R = np.asarray(R, np.float64)
    fn = np.asarray(fn, np.float64) / max(float(np.linalg.norm(fn)), 1e-9)
    if len(R) < 2:
        return {f"{prefix}yaw_rate_p95": 0.0, f"{prefix}yaw_jump_max_deg": 0.0, f"{prefix}yaw_rate_viol": 0}
    # Laterální osa pánve (lokální x) promítnutá do roviny podlahy; fallback na dopřednou osu (z) u ležících póz
    ax = R[:, :, 0]
    ax_h = ax - (ax @ fn)[:, None] * fn[None]
    fz = R[:, :, 2] - (R[:, :, 2] @ fn)[:, None] * fn[None]
    weak = np.linalg.norm(ax_h, axis=-1) < 0.3
    ax_h[weak] = fz[weak]
    s = np.einsum("ti,ti->t", np.cross(ax_h[:-1], ax_h[1:]), np.broadcast_to(fn, ax_h[1:].shape))
    c = np.einsum("ti,ti->t", ax_h[:-1], ax_h[1:])
    jump = np.degrees(np.abs(np.arctan2(s, c)))
    rate = jump * float(fps)
    return {f"{prefix}yaw_rate_p95": float(np.percentile(rate, 95)), f"{prefix}yaw_jump_max_deg": float(jump.max()),
            f"{prefix}yaw_rate_viol": int((rate > YAW_RATE_LIMIT_DEG_S).sum())}


def segment_stats(kin, q: torch.Tensor, R: torch.Tensor, pel: torch.Tensor, bt: torch.Tensor, Hh: torch.Tensor,
                  uv_obs, w_obs, f_t, cx_t, cy_t, hpx, fn: np.ndarray, fps: float, prefix: str) -> dict:
    """2D chyba (metrika `init_err_2d`) + yaw statistiky pro jednu fázi `refine_segment`."""
    with torch.no_grad():
        off0 = kin.offset[0] * Hh[0]
        Rw, Pw, sf = kin.fk(R, pel - (R @ off0), q.clamp(kin.rom_lo, kin.rom_hi), Hh, bt)
        X = kin.keypoints(Rw, Pw, sf, Hh).cpu().numpy().astype(np.float64)
    out = {f"{prefix}err_2d": reproj_err_2d(X, np.asarray(uv_obs, np.float64), np.asarray(w_obs, np.float64),
                                            np.asarray(f_t, np.float64), np.asarray(cx_t, np.float64),
                                            np.asarray(cy_t, np.float64), np.asarray(hpx, np.float64))}
    out.update(yaw_rate_stats(R.detach().cpu().numpy(), fn, fps, prefix=prefix))
    return out
