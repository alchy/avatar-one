"""Konfigurace, priory (CMU Mocap PCA), SDF siluet, optický tok DIS a čisté geometrické pomocníky pro `spacetime/1`."""

from __future__ import annotations

import glob
import pathlib
from dataclasses import dataclass

import cv2
import numpy as np

from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.core import anatomy as anat_mod
from avatar_one.sdk.core.camera import Camera


def project_with_jacobian(cam: Camera, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Promítnutí 3D bodů (..., 3) kamerou + exaktní Jacobián d(u, v) / d(p_world) (..., 2, 3)."""
    pc = pts_w @ cam.R.T + cam.t
    x, y, z = pc[..., 0], pc[..., 1], pc[..., 2]
    zs = np.where(np.abs(z) > 1e-6, z, 1e-6)
    inv_z = 1.0 / zs
    inv_z2 = inv_z * inv_z
    u = cam.f * x * inv_z + cam.cx
    v = cam.f * y * inv_z + cam.cy
    uv = np.stack([u, v], axis=-1)

    # d(uv)/d(pc): (..., 2, 3)
    J_c = np.zeros(pts_w.shape[:-1] + (2, 3), float)
    J_c[..., 0, 0] = cam.f * inv_z
    J_c[..., 0, 2] = -cam.f * x * inv_z2
    J_c[..., 1, 1] = cam.f * inv_z
    J_c[..., 1, 2] = -cam.f * y * inv_z2
    # d(uv)/d(pw) = J_c @ cam.R
    J_w = np.einsum("...ij,jk->...ik", J_c, cam.R)
    return uv, z, J_w


class MocapPrior:
    """Explicitní gaussovský (PCA / Mahalanobis) prior póz z CMU mocapu (`data/derived/mocap/*.npz`).

    Žádná neuronová síť – čistá lineární algebra (průměr + bělící matice), 15 řádků v C++.
    Regularizuje nepozorovatelné DOF (torze kolem osy kosti, klíční kosti, neobvyklé kombinace),
    aniž by rozmazával reálné pohyby.
    """

    def __init__(self, mean: np.ndarray, W: np.ndarray, reg_scale: float = 1.0):
        self.mean = np.asarray(mean, float)  # (n_dof,)
        self.W = np.asarray(W, float)        # (k, n_dof) bělící matice: r = W @ (q - mean)
        self.reg_scale = reg_scale

    @classmethod
    def from_mocap_dir(
        cls,
        mocap_dir: pathlib.Path | str,
        n_dof: int = 40,
        min_std_rad: float = 0.22,
        max_files: int = 250,
    ) -> "MocapPrior":
        """Spočítá průměr a regularizovanou bělící matici z CMU mocap `.npz` souborů."""
        files = sorted(glob.glob(str(pathlib.Path(mocap_dir) / "*.npz")))[:max_files]
        qs = []
        for f in files:
            try:
                d = np.load(f)
                if "q" in d.files and d["q"].shape[1] == n_dof:
                    q = d["q"][::3]  # podvzorkování pro vyváženou distribuci
                    qs.append(q)
            except Exception:
                continue
        if not qs:
            return cls(np.zeros(n_dof), np.eye(n_dof) * 0.5)
        Q = np.concatenate(qs, axis=0)
        mean = Q.mean(axis=0)
        Qc = Q - mean
        cov = (Qc.T @ Qc) / max(len(Qc) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Regularizace malých vlastních čísel (aby neobvyklé validní pózy typu jóga/kladina nedostaly extrémní trest)
        std = np.sqrt(np.maximum(eigvals, min_std_rad ** 2))
        # Bělící matice: W = diag(1 / std) @ V^T
        W = (eigvecs / std[None, :]).T
        return cls(mean, W)

    def residual_and_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """q (T, n_dof) -> r (T, k), J_q (k, n_dof) (konstantní přes čas!)."""
        r = (q - self.mean[None, :]) @ self.W.T
        return r, self.W


@dataclass
class FrameSDF:
    """Předpočítané Signed Distance Field z binární masky snímku (jednou na snímek)."""

    d_out: np.ndarray  # (H, W) float32: 0 uvnitř masky, >0 vně (px)
    sdf: np.ndarray    # (H, W) float32: d_out - d_in (<0 uvnitř, 0 na hraně, >0 vně)
    gx_out: np.ndarray
    gy_out: np.ndarray
    gx_sdf: np.ndarray
    gy_sdf: np.ndarray

    @classmethod
    def from_mask(cls, mask: np.ndarray) -> "FrameSDF":
        m = (np.asarray(mask) > 0).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5).astype(np.float32)
        d_in = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)
        sdf = d_out - d_in
        gy_out, gx_out = np.gradient(d_out)
        gy_sdf, gx_sdf = np.gradient(sdf)
        return cls(
            d_out,
            sdf,
            gx_out.astype(np.float32),
            gy_out.astype(np.float32),
            gx_sdf.astype(np.float32),
            gy_sdf.astype(np.float32),
        )

    def sample(self, uv: np.ndarray, field_name: str = "out") -> tuple[np.ndarray, np.ndarray]:
        """Bilineární vzorkování pole a jeho gradientu v bodech uv (M, 2) -> (val (M,), grad (M, 2))."""
        arr = self.d_out if field_name == "out" else self.sdf
        gx = self.gx_out if field_name == "out" else self.gx_sdf
        gy = self.gy_out if field_name == "out" else self.gy_sdf
        h, w = arr.shape
        u = np.clip(uv[:, 0], 0.0, w - 1.001)
        v = np.clip(uv[:, 1], 0.0, h - 1.001)
        x0 = np.floor(u).astype(int)
        y0 = np.floor(v).astype(int)
        fx = u - x0
        fy = v - y0
        w00 = (1 - fx) * (1 - fy)
        w10 = fx * (1 - fy)
        w01 = (1 - fx) * fy
        w11 = fx * fy

        def _interp(A):
            return w00 * A[y0, x0] + w10 * A[y0, x0 + 1] + w01 * A[y0 + 1, x0] + w11 * A[y0 + 1, x0 + 1]

        val = _interp(arr)
        g = np.stack([_interp(gx), _interp(gy)], axis=-1)
        return val, g


def capsule_rim_points(
    km: KinematicModel,
    fk: dict,
    cams: list[Camera],
    height: float,
    n_axial: int = 3,
    radius_scale: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Vzorkuje 3D obrysové (rim) body kapslí kolmo na paprsek kamery pro každý snímek.

    Vrací:
      pts: (T, M, 3) světové polohy obrysových bodů
      seg_ids: (M,) index segmentu každého bodu (pro exaktní Jacobián)
    """
    n_cap = len(km.cap_seg)
    ts = np.linspace(0.15, 0.85, n_axial)
    A = km.cap_a * height
    B = km.cap_b * height
    R_cap = km.cap_r * height * radius_scale  # (n_cap,)

    R_c = fk["R"][:, km.cap_seg]  # (T, n_cap, 3, 3)
    O_c = fk["O"][:, km.cap_seg]  # (T, n_cap, 3)
    Aw = O_c + np.einsum("tcij,cj->tci", R_c, A)  # (T, n_cap, 3)
    Bw = O_c + np.einsum("tcij,cj->tci", R_c, B)  # (T, n_cap, 3)
    axis = Bw - Aw
    axis_n = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-6)

    # Střed kamery ve světě pro každý snímek
    C_w = np.array([c.center_world() for c in cams], float)  # (T, 3)
    mid = 0.5 * (Aw + Bw)
    view = mid - C_w[:, None, :]
    view_n = view / np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-6)

    # Směr obrysu kolmý na osu kapsle i na paprsek kamery
    rim_dir = np.cross(axis_n, view_n)
    rn = np.linalg.norm(rim_dir, axis=-1, keepdims=True)
    # Když kapsle míří přímo ke kameře, vezmeme kolmici z pohledu
    fallback = np.cross(view_n, np.array([0.0, 1.0, 0.0])[None, None, :])
    fn = np.linalg.norm(fallback, axis=-1, keepdims=True)
    rim_dir = np.where(rn > 1e-4, rim_dir / np.maximum(rn, 1e-6), fallback / np.maximum(fn, 1e-6))

    pts_list = []
    seg_list = []
    for alpha in ts:
        center = (1.0 - alpha) * Aw + alpha * Bw  # (T, n_cap, 3)
        for sign in (+1.0, -1.0):
            pts_list.append(center + sign * rim_dir * R_cap[None, :, None])
            seg_list.append(km.cap_seg)
    pts = np.concatenate(pts_list, axis=1)      # (T, 2*n_axial*n_cap, 3)
    seg_ids = np.concatenate(seg_list, axis=0)  # (2*n_axial*n_cap,)
    return pts, seg_ids


def compute_optical_flow(grays: list[np.ndarray]) -> list[np.ndarray]:
    """Hustý optický tok DIS (MEDIUM) mezi po sobě jdoucími snímky (t -> t+1).

    Vrací seznam T-1 polí tvaru (H, W, 2) float32 (posun v pixelech).
    """
    if len(grays) < 2:
        return []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows = []
    for t in range(len(grays) - 1):
        f = dis.calc(grays[t], grays[t + 1], None)
        flows.append(f.astype(np.float32))
    return flows


def _sample_flow(flow: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilineární vzorkování optického toku (H, W, 2) v bodech uv (K, 2) -> (K, 2)."""
    h, w, _ = flow.shape
    u = np.clip(uv[:, 0], 0.0, w - 1.001)
    v = np.clip(uv[:, 1], 0.0, h - 1.001)
    x0 = np.floor(u).astype(int)
    y0 = np.floor(v).astype(int)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    return (
        (1 - fx) * (1 - fy) * flow[y0, x0]
        + fx * (1 - fy) * flow[y0, x0 + 1]
        + (1 - fx) * fy * flow[y0 + 1, x0]
        + fx * fy * flow[y0 + 1, x0 + 1]
    )


def _seg_closest_points(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray):
    """Nejbližší body na dvojicích úseček (N, 3) -> (c1, c2, s, t, dist, diff)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-12), 0.0, 1.0)
    s = np.where(
        t <= 0.0,
        np.clip(-c / np.maximum(a, 1e-12), 0.0, 1.0),
        np.where(t >= 1.0, np.clip((b - c) / np.maximum(a, 1e-12), 0.0, 1.0), s),
    )
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    diff = c1 - c2
    dist = np.linalg.norm(diff, axis=-1)
    return c1, c2, s, t, dist, diff


def _huber_weights(r_norm: np.ndarray, delta: float) -> np.ndarray:
    """IRLS váhy pro Cauchyho robustní ztrátu (vektorizovaně): 1 pro malé chyby, ~delta/|r| pro odlehlé."""
    return 1.0 / np.sqrt(1.0 + (r_norm / max(delta, 1e-9)) ** 2)


def _anatomy_residuals_and_jac(anat: anat_mod.Anatomy, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vektorizovaná rezidua a numerický Jacobián anatomie v prostoru q (rychlé: čistý numpy bez FK).

    q: (T, n_dof) -> R (T, m), J (T, m, n_dof).
    """
    T, n_dof = q.shape
    r0 = np.stack([anat.residuals(q[t]) for t in range(T)], axis=0)  # (T, m)
    m = r0.shape[1]
    J = np.zeros((T, m, n_dof), float)
    eps = 1e-5
    for j in range(n_dof):
        qp = q.copy()
        qp[:, j] += eps
        rp = np.stack([anat.residuals(qp[t]) for t in range(T)], axis=0)
        J[:, :, j] = (rp - r0) / eps
    return r0, J


def _neck_clavicle_residuals_and_jac(km: KinematicModel, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytická rezidua `(T, M)` a exaktní Jacobián `(T, M, n_dof)` pro ochranu krku a klíčních kostí.

    1) Anti-S-prohnutí krku (`0.50 * cervical_flexion - atlanto_nod`) a deadzone `|q| > 8°`.
    2) Ochrana klíčních kostí proti krčení/hrbení s povoleným zdvihem při paži nad 55°.
    """
    q_arr = np.asarray(q, dtype=float)
    T, n_dof = q_arr.shape
    dix = {d.name: i for i, d in enumerate(km.t.dofs)}
    r_cols: list[np.ndarray] = []
    j_rows: list[np.ndarray] = []

    icf = dix.get("cervical_flexion")
    ian = dix.get("atlanto_nod")
    if icf is not None and ian is not None:
        w_sc = 0.9
        r_cols.append(w_sc * (0.50 * q_arr[:, icf] - q_arr[:, ian]))
        J_sc = np.zeros((T, n_dof), float)
        J_sc[:, icf] = 0.50 * w_sc
        J_sc[:, ian] = -w_sc
        j_rows.append(J_sc)

    lim_neck = float(np.radians(8.0))
    for idx_n, w_n in ((icf, 0.9), (ian, 0.8)):
        if idx_n is not None:
            qn = q_arr[:, idx_n]
            act = np.abs(qn) > lim_neck
            r_cols.append(np.where(act, w_n * (np.abs(qn) - lim_neck) * np.sign(qn), 0.0))
            J_n = np.zeros((T, n_dof), float)
            J_n[act, idx_n] = w_n
            j_rows.append(J_n)

    lim_elev0 = float(np.radians(4.0))
    lim_arm = float(np.radians(55.0))
    lim_drop = float(np.radians(6.0))
    lim_pro = float(np.radians(5.5))
    for s in ("l", "r"):
        iel = dix.get(f"sternoclavicular_elevation_{s}")
        ipr = dix.get(f"sternoclavicular_protraction_{s}")
        isf = dix.get(f"shoulder_flexion_{s}")
        isa = dix.get(f"shoulder_abduction_{s}")
        if iel is not None:
            if isf is not None and isa is not None:
                use_sf = q_arr[:, isf] >= q_arr[:, isa]
                arm_up = np.where(use_sf, q_arr[:, isf], q_arr[:, isa])
            elif isf is not None:
                use_sf = np.ones(T, dtype=bool)
                arm_up = q_arr[:, isf]
            elif isa is not None:
                use_sf = np.zeros(T, dtype=bool)
                arm_up = q_arr[:, isa]
            else:
                use_sf = np.zeros(T, dtype=bool)
                arm_up = np.zeros(T, float)
            lift_on = arm_up > lim_arm
            allow = lim_elev0 + 0.22 * np.maximum(arm_up - lim_arm, 0.0)

            q_el = q_arr[:, iel]
            w_up = 1.5
            act_up = q_el > allow
            r_cols.append(np.where(act_up, w_up * (q_el - allow), 0.0))
            J_up = np.zeros((T, n_dof), float)
            J_up[act_up, iel] = w_up
            if isf is not None:
                J_up[act_up & lift_on & use_sf, isf] = -0.22 * w_up
            if isa is not None:
                J_up[act_up & lift_on & (~use_sf), isa] = -0.22 * w_up
            j_rows.append(J_up)

            w_dn = 1.0
            act_dn = (-q_el) > lim_drop
            r_cols.append(np.where(act_dn, w_dn * (-q_el - lim_drop), 0.0))
            J_dn = np.zeros((T, n_dof), float)
            J_dn[act_dn, iel] = -w_dn
            j_rows.append(J_dn)

        if ipr is not None:
            q_pr = q_arr[:, ipr]
            w_pr = 1.4
            act_pr = np.abs(q_pr) > lim_pro
            r_cols.append(np.where(act_pr, w_pr * (np.abs(q_pr) - lim_pro) * np.sign(q_pr), 0.0))
            J_pr = np.zeros((T, n_dof), float)
            J_pr[act_pr, ipr] = w_pr
            j_rows.append(J_pr)

    if not r_cols:
        return np.zeros((T, 0), float), np.zeros((T, 0, n_dof), float)
    return np.stack(r_cols, axis=1), np.stack(j_rows, axis=1)


@dataclass
class SpaceTimeConfig:
    """Váhy a parametry časoprostorového řešiče (všechny bezrozměrné / kalibrované vůči výšce postavy)."""

    max_iters: int = 20
    huber_kp: float = 0.035      # práh Huberovy ztráty pro 2D body (v podílu výšky postavy ~ 3,5 %)
    w_kp: float = 12.0           # 2D klíčové body (hlavní kotva v obraze)
    w_sdf_out: float = 2.5       # obrysové body kapslí vně siluety videa
    w_flow: float = 3.0          # optický tok jako cíl 2D rychlosti kloubů
    w_vel_q: float = 0.45        # plynulost úhlů – 1. diference (rad/s normované)
    w_acc_q: float = 1.6         # plynulost úhlů – 2. diference (zrychlení)
    w_vel_root: float = 0.8      # plynulost kořene – 1. diference
    w_acc_root: float = 2.5      # plynulost kořene – 2. diference
    w_com_acc: float = 3.5       # setrvačnost těžiště v půdorysu (m/s² -> nulové zuby)
    w_foot_floor: float = 15.0   # neprostupnost podlahy (chodidla nad zemí)
    w_foot_lock: float = 10.0    # nulový skluz a výška opěrného chodidla v kontaktu
    w_anat: float = 1.4          # anatomická pravidla (anatomy.residuals)
    w_rom: float = 20.0          # tvrdá měkká bariéra ROM
    w_col: float = 18.0          # kolize kapslí
    w_prior: float = 0.14        # mocap PCA prior (drží nepozorovatelné DOF přirozené)
    w_torso_tw: float = 0.6      # měkký strop torze ramen vůči bokům
    w_head_acc: float = 2.8      # stabilizace hlavy v prostoru (zrychlení head_top + očí/nosa – bez kývání)
    w_head_com: float = 2.0      # hlava nad těžištěm v půdorysu (nad 10 cm, pravidlo head_com)
    w_com_balance: float = 5.5   # rovnováha CoM nad opornou základnou chodidel (proti kývání a ztrátě rovnováhy)
    wrist_weight_frac: float = 0.12  # virtuální závaží na každém zápěstí (posouvá CoM a akceleruje boční nestabilitu)
    w_wrist_instab: float = 3.5  # moment závaží na zápěstích kolem ramen (svislý vzpřímený postoj)
    w_spine_upright: float = 5.0  # vzpřímená osa trupu (shoulder_mid nad hip_mid podél gravitace)
    max_tilt_rate_deg_s: float = 20.0  # max povolená rychlost náklonu trupu (°/s — náklon vyžaduje čas)
    w_tilt_rate: float = 24.0    # váha bariéry a tlumení rychlosti náklonu trupu
    auto_tilt_rate: bool = True  # adaptivní úprava max_tilt_rate podle dynamiky videa/kontur
    head_kp_boost: float = 1.6   # vyšší váha 2D bodů hlavy/obličeje (malá základna -> citlivé na rotaci)
    head_dof_smooth: float = 2.6  # násobek úhlového vyhlazení pro krk a atlas (proti kývání hlavy)
    torso_dof_smooth: float = 2.6  # násobek úhlového vyhlazení pro páteř/trup (proti neklidnému stání)
    still_boost: float = 5.0     # zesílení vyhlazení v klidových snímcích (nízký tok / statické stání)
    fit_proportions: bool = False  # sdílená optimalizace proporcí (ramena + končetiny) přes celý klip
    force_proportions: bool = False  # vynutit optimalizaci proporcí i bez AVATAR_ONE_NONUNIFORM_SHAPE=1
    w_prop_prior: float = 0.10   # Vitruviánský prior délek kostí kolem 1,0 (σ ~ 12 %)
    lm_init: float = 1e-2
    tol: float = 1e-5
    use_viterbi: bool = True     # Stupeň 1: globální vyřešení diskrétních přeskoků před LM
