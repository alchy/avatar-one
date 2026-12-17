"""Časoprostorový řešič fitu pohybu (Space-Time Levenberg-Marquardt + SDF siluety + tok + kontakty + mocap prior).

Nahrazuje chamtivý souřadnicový sestup po snímcích (`fit_pose` + 5 opravných průchodů) jednotnou
optimalizací celé trajektorie klipu najednou:
  1. Exaktní analytický geometrický Jacobián dopředné kinematiky (bez konečných diferencí, 100× rychlejší).
  2. Hladké, diferencovatelné členy přímo v jedné řídké pásové soustavě (block-pentadiagonal LM):
     - 2D klíčové body s Huberovým robustním jádrem (odolné vůči teleportům detektoru),
     - 2D silueta přes Signed Distance Field (SDF) na obrysech kapslí (< 1 ms/snímek, bez renderu 40k meshe),
     - optický tok jako přímý cíl 2D rychlosti kloubů mezi snímky (t, t+1),
     - kontakty chodidel a neprostupnost podlahy (společně s dráhou kořene),
     - setrvačnost těžiště (zrychlení CoM v půdorysu) + plynulost úhlů (rychlost a zrychlení),
     - anatomie, ROM, kolize kapslí a lineární mocap prior (PCA/Mahalanobis z CMU).
  3. Globální vyřešení diskrétních nejednoznačností (záměna L/P nohou, hloubkové zrcadlení paží)
     pomocí dynamického programování (Viterbi) s obrazovým důkazem před spojitou optimalizací.

Explicitní kód v NumPy/SciPy – přímo přenositelný do C++ (Eigen / SuiteSparse).
"""

from __future__ import annotations

import glob
import pathlib
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core import anatomy as anat_mod
from avatar_one.sdk.core import collision as col_mod
from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose
from avatar_one.sdk.core.species import Template


# --------------------------------------------------------------------------- Pomocné rotace (vektorizované)

def _rodrigues_batch(axes: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rodriguesova formule: axes (..., 3) jednotkové, angles (...) -> matice rotace (..., 3, 3)."""
    c = np.cos(angles)[..., None, None]
    s = np.sin(angles)[..., None, None]
    ax = axes
    x, y, z = ax[..., 0], ax[..., 1], ax[..., 2]
    o = np.zeros_like(x)
    K = np.stack([
        np.stack([o, -z, y], -1),
        np.stack([z, o, -x], -1),
        np.stack([-y, x, o], -1),
    ], -2)
    outer = ax[..., :, None] * ax[..., None, :]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye * c + (1.0 - c) * outer + s * K


def _rotvec_to_mat_batch(rv: np.ndarray) -> np.ndarray:
    """Rotační vektory (T, 3) -> matice rotace (T, 3, 3)."""
    rv = np.asarray(rv, float)
    ang = np.linalg.norm(rv, axis=-1)
    safe = np.where(ang > 1e-12, ang, 1.0)
    axes = np.where(ang[..., None] > 1e-12, rv / safe[..., None], np.array([1.0, 0.0, 0.0]))
    return _rodrigues_batch(axes, ang)


def _mat_to_rotvec_batch(R: np.ndarray) -> np.ndarray:
    """Matice rotace (T, 3, 3) -> rotační vektory (T, 3)."""
    return Rotation.from_matrix(R).as_rotvec()


def _so3_left_update(rv: np.ndarray, domega: np.ndarray) -> np.ndarray:
    """Aktualizace na SO(3) zleva: R_new = exp([domega]_x) @ R(rv)."""
    R = _rotvec_to_mat_batch(rv)
    dR = _rotvec_to_mat_batch(domega)
    return _mat_to_rotvec_batch(np.einsum("tij,tjk->tik", dR, R))


# --------------------------------------------------------------------------- Exaktní analytická FK + Jacobián

class KinematicModel:
    """Předpočítaný kinematický strom s exaktním analytickým geometrickým Jacobiánem.

    Proměnné jednoho snímku (D = 6 + n_dof):
      0..2: root_pos (svět, m)
      3..5: delta_omega (levá perturbace rotace kořene na SO(3), rad)
      6..:  q (úhly DOF v rad)
    """

    def __init__(self, template: Template):
        self.t = template
        self.n_seg = len(template.segments)
        self.n_dof = len(template.dofs)
        self.n_kp = len(template.keypoints)
        self.D = 6 + self.n_dof
        self.lo, self.hi = template.rom
        self.dof_axes = np.array([d.axis for d in template.dofs], float)  # (n_dof, 3)
        self.seg_parent = np.array([s.parent for s in template.segments], int)
        self.seg_offset = np.array([s.offset for s in template.segments], float)  # (n_seg, 3)
        self.seg_dofs = [tuple(s.dofs) for s in template.segments]
        self.kp_seg = np.array([k.segment for k in template.keypoints], int)
        self.kp_off = np.array([k.offset for k in template.keypoints], float)  # (n_kp, 3)
        self.kp_names = [k.name for k in template.keypoints]
        self.kp_idx = {n: i for i, n in enumerate(self.kp_names)}

        # Hmotnosti a lokální těžiště segmentů pro CoM
        self.seg_mass = np.array([s.mass_frac for s in template.segments], float)
        self.total_mass = float(self.seg_mass.sum()) if self.seg_mass.sum() > 0 else 1.0
        self.seg_com_local = np.zeros((self.n_seg, 3), float)
        for i, s in enumerate(template.segments):
            if s.capsule is not None:
                a, b, _ = s.capsule
                self.seg_com_local[i] = a + (b - a) * s.com_frac

        # Předkové každého segmentu (které DOF ovlivňují daný segment)
        self.seg_anc_dofs: list[list[int]] = []
        self.dof_seg = np.zeros(self.n_dof, int)
        for s_idx, dofs in enumerate(self.seg_dofs):
            for di in dofs:
                self.dof_seg[di] = s_idx
        for s_idx in range(self.n_seg):
            chain = []
            cur = s_idx
            while cur >= 0:
                chain.append(cur)
                cur = self.seg_parent[cur]
            dofs_on_chain = []
            for anc in reversed(chain):
                dofs_on_chain.extend(self.seg_dofs[anc])
            self.seg_anc_dofs.append(dofs_on_chain)

        # Kapsle pro SDF siluetu (hlavní + extra tělesa)
        cap_segs, cap_a, cap_b, cap_r = [], [], [], []
        for i, s in enumerate(template.segments):
            if s.capsule is not None and getattr(s, "capsule_collides", True):
                a, b, r = s.capsule
                cap_segs.append(i)
                cap_a.append(a)
                cap_b.append(b)
                cap_r.append(r)
            for a, b, r in getattr(s, "extra", ()):
                cap_segs.append(i)
                cap_a.append(a)
                cap_b.append(b)
                cap_r.append(r)
        self.cap_seg = np.array(cap_segs, int)
        self.cap_a = np.array(cap_a, float)
        self.cap_b = np.array(cap_b, float)
        self.cap_r = np.array(cap_r, float)

    def fk_batch(self, root_pos: np.ndarray, root_rot: np.ndarray, q: np.ndarray, height: float) -> dict:
        """Vektorizovaná dopředná kinematika pro T snímků + osy a počátky všech DOF ve světě.

        Vrací slovník:
          R: (T, n_seg, 3, 3) světové rotace segmentů
          O: (T, n_seg, 3) světové polohy kloubů segmentů
          dof_origin: (T, n_dof, 3) počátky rotace jednotlivých DOF ve světě
          dof_axis: (T, n_dof, 3) jednotkové osy rotace jednotlivých DOF ve světě
          K: (T, n_kp, 3) polohy klíčových bodů ve světě
          com: (T, 3) těžiště těla ve světě
        """
        T = len(root_pos)
        R = np.zeros((T, self.n_seg, 3, 3), float)
        O = np.zeros((T, self.n_seg, 3), float)
        dof_origin = np.zeros((T, self.n_dof, 3), float)
        dof_axis = np.zeros((T, self.n_dof, 3), float)

        R_root = _rotvec_to_mat_batch(root_rot)  # (T, 3, 3)
        for i in range(self.n_seg):
            p = self.seg_parent[i]
            off = self.seg_offset[i] * height
            if p < 0:
                R_cur = R_root.copy()
                O[:, i] = root_pos + np.einsum("tij,j->ti", R_root, off)
            else:
                R_cur = R[:, p].copy()
                O[:, i] = O[:, p] + np.einsum("tij,j->ti", R[:, p], off)
            for di in self.seg_dofs[i]:
                ax_local = self.dof_axes[di]
                # osa DOF ve světě = aktuální rotace před touto rotací * lokální osa
                dof_origin[:, di] = O[:, i]
                dof_axis[:, di] = np.einsum("tij,j->ti", R_cur, ax_local)
                R_dof = _rodrigues_batch(np.broadcast_to(ax_local, (T, 3)), q[:, di])
                R_cur = np.einsum("tij,tjk->tik", R_cur, R_dof)
            R[:, i] = R_cur

        # Klíčové body
        R_kp = R[:, self.kp_seg]  # (T, n_kp, 3, 3)
        O_kp = O[:, self.kp_seg]  # (T, n_kp, 3)
        K = O_kp + np.einsum("tkij,kj->tki", R_kp, self.kp_off * height)

        # Těžiště
        seg_coms = O + np.einsum("tsij,sj->tsi", R, self.seg_com_local * height)  # (T, n_seg, 3)
        com = np.einsum("tsi,s->ti", seg_coms, self.seg_mass) / self.total_mass

        return {
            "R": R, "O": O, "dof_origin": dof_origin, "dof_axis": dof_axis,
            "K": K, "com": com, "seg_coms": seg_coms, "root_pos": root_pos,
        }

    def point_jacobian(self, fk: dict, pts: np.ndarray, seg_ids: np.ndarray) -> np.ndarray:
        """Exaktní geometrický Jacobián poloh bodů `pts` (T, M, 3) připojených k segmentům `seg_ids` (M,).

        Vrací J (T, M, 3, D), kde D = 6 + n_dof:
          [:, :, :, 0:3] = I_3  (posun kořene)
          [:, :, :, 3:6] = -[p - root_pos]_x  (levá rotace kořene: d(p) = domega × (p - root_pos))
          [:, :, :, 6+j] = dof_axis_j × (p - dof_origin_j) pro předky segmentu
        """
        T, M, _ = pts.shape
        J = np.zeros((T, M, 3, self.D), float)
        # posun kořene
        J[:, :, 0, 0] = 1.0
        J[:, :, 1, 1] = 1.0
        J[:, :, 2, 2] = 1.0
        # levá rotace kořene: domega × r = -[r]_x domega
        r_root = pts - fk["root_pos"][:, None, :]  # (T, M, 3)
        J[:, :, 0, 4] = r_root[:, :, 2]
        J[:, :, 0, 5] = -r_root[:, :, 1]
        J[:, :, 1, 3] = -r_root[:, :, 2]
        J[:, :, 1, 5] = r_root[:, :, 0]
        J[:, :, 2, 3] = r_root[:, :, 1]
        J[:, :, 2, 4] = -r_root[:, :, 0]

        # kloubové DOF
        dof_ax = fk["dof_axis"]      # (T, n_dof, 3)
        dof_or = fk["dof_origin"]    # (T, n_dof, 3)
        for m in range(M):
            dofs = self.seg_anc_dofs[int(seg_ids[m])]
            if not dofs:
                continue
            dofs_arr = np.array(dofs, int)
            # (T, len(dofs), 3)
            r_j = pts[:, m:m + 1, :] - dof_or[:, dofs_arr, :]
            ax_j = dof_ax[:, dofs_arr, :]
            cr = np.cross(ax_j, r_j)  # (T, len(dofs), 3)
            J[:, m, :, 6 + dofs_arr] = cr.transpose(1, 0, 2)
        return J

    def com_jacobian(self, fk: dict) -> np.ndarray:
        """Exaktní Jacobián těžiště CoM (T, 3, D)."""
        J_segs = self.point_jacobian(fk, fk["seg_coms"], np.arange(self.n_seg))  # (T, n_seg, 3, D)
        return np.einsum("tsid,s->tid", J_segs, self.seg_mass) / self.total_mass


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


# --------------------------------------------------------------------------- Lineární mocap prior (PCA/Mahalanobis)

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
    def from_mocap_dir(cls, mocap_dir: pathlib.Path | str, n_dof: int = 40,
                       min_std_rad: float = 0.22, max_files: int = 250) -> "MocapPrior":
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


# --------------------------------------------------------------------------- Rychlé SDF siluety (obrysy kapslí)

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
        return cls(d_out, sdf, gx_out.astype(np.float32), gy_out.astype(np.float32),
                   gx_sdf.astype(np.float32), gy_sdf.astype(np.float32))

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


def capsule_rim_points(km: KinematicModel, fk: dict, cams: list[Camera], height: float,
                       n_axial: int = 3, radius_scale: float = 0.92) -> tuple[np.ndarray, np.ndarray]:
    """Vzorkuje 3D obrysové (rim) body kapslí kolmo na paprsek kamery pro každý snímek.

    Vrací:
      pts: (T, M, 3) světové polohy obrysových bodů
      seg_ids: (M,) index segmentu každého bodu (pro exaktní Jacobián)
    """
    T = fk["R"].shape[0]
    n_cap = len(km.cap_seg)
    ts = np.linspace(0.15, 0.85, n_axial)
    # Lokální body os kapslí: (n_cap, n_axial, 3)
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


# --------------------------------------------------------------------------- Optický tok (DIS)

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
    return ((1 - fx) * (1 - fy) * flow[y0, x0]
            + fx * (1 - fy) * flow[y0, x0 + 1]
            + (1 - fx) * fy * flow[y0 + 1, x0]
            + fx * fy * flow[y0 + 1, x0 + 1])


# --------------------------------------------------------------------------- Kolize kapslí s analytickým Jacobiánem

def _seg_closest_points(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray):
    """Nejbližší body na dvojicích úseček (N, 3) -> (c1, c2, s, t, dist)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-12), 0.0, 1.0)
    s = np.where(t <= 0.0, np.clip(-c / np.maximum(a, 1e-12), 0.0, 1.0),
                 np.where(t >= 1.0, np.clip((b - c) / np.maximum(a, 1e-12), 0.0, 1.0), s))
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    diff = c1 - c2
    dist = np.linalg.norm(diff, axis=-1)
    return c1, c2, s, t, dist, diff


# --------------------------------------------------------------------------- Konfigurace řešiče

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
    wrist_weight_frac: float = 0.12 # virtuální závaží na každém zápěstí (posouvá CoM a akceleruje boční nestabilitu)
    w_wrist_instab: float = 3.5  # moment závaží na zápěstích kolem ramen (svislý vzpřímený postoj)
    w_spine_upright: float = 5.0 # vzpřímená osa trupu (shoulder_mid nad hip_mid podél gravitace)
    max_tilt_rate_deg_s: float = 20.0 # max povolená rychlost náklonu trupu (°/s — náklon vyžaduje čas)
    w_tilt_rate: float = 24.0    # váha bariéry a tlumení rychlosti náklonu trupu
    auto_tilt_rate: bool = True  # adaptivní úprava max_tilt_rate podle dynamiky videa/kontur
    head_kp_boost: float = 1.6   # vyšší váha 2D bodů hlavy/obličeje (malá základna -> citlivé na rotaci)
    head_dof_smooth: float = 2.6 # násobek úhlového vyhlazení pro krk a atlas (proti kývání hlavy)
    torso_dof_smooth: float = 2.6 # násobek úhlového vyhlazení pro páteř/trup (proti neklidnému stání)
    still_boost: float = 5.0     # zesílení vyhlazení v klidových snímcích (nízký tok / statické stání)
    fit_proportions: bool = False # sdílená optimalizace proporcí (ramena + končetiny) přes celý klip
    w_prop_prior: float = 0.10   # Vitruviánský prior délek kostí kolem 1,0 (σ ~ 12 %)
    lm_init: float = 1e-2
    tol: float = 1e-5
    use_viterbi: bool = True     # Stupeň 1: globální vyřešení diskrétních přeskoků před LM


# --------------------------------------------------------------------------- Stupeň 1: Globální Viterbi

LEG_NAMES = ("hip", "knee", "ankle", "heel", "toe")


def _swap_leg_kp(kp: dict) -> dict:
    out = dict(kp)
    for n in LEG_NAMES:
        kl, kr = f"{n}_l", f"{n}_r"
        if kl in kp and kr in kp:
            out[kl], out[kr] = kp[kr], kp[kl]
    return out


def _mirror_arm_pose(km: KinematicModel, pose: Pose, cam: Camera, side: str) -> Pose | None:
    """Zrcadlení lokte a zápěstí jedné paže podle roviny ramene kolmé na paprsek kamery (hloubková nejednoznačnost).

    Rychlá 3D IK paže (rameno 3 DOF + loket 1 DOF) na zrcadlené polohy lokte a zápěstí.
    """
    from scipy.optimize import least_squares
    fk = km.fk_batch(pose.root_pos[None], pose.root_rot[None], pose.q[None], pose.height)
    K = fk["K"][0]
    i_sh = km.kp_idx[f"shoulder_{side}"]
    i_el = km.kp_idx[f"elbow_{side}"]
    i_wr = km.kp_idx[f"wrist_{side}"]
    sh, el, wr = K[i_sh], K[i_el], K[i_wr]
    v = sh - cam.center_world()
    vn = np.linalg.norm(v)
    if vn < 1e-6:
        return None
    v = v / vn
    # Zrcadlení podél paprsku v rovině ramene
    el_m = el - 2.0 * ((el - sh) @ v) * v
    wr_m = wr - 2.0 * ((wr - sh) @ v) * v
    if np.linalg.norm(wr_m - wr) < 0.08:
        return None  # paže leží v rovině ramene -> zrcadlo je skoro totožné

    dof_names = (f"shoulder_flexion_{side}", f"shoulder_abduction_{side}",
                 f"shoulder_int_rotation_{side}", f"elbow_flexion_{side}")
    didx = np.array([km.t.dof_index(n) for n in dof_names], int)
    lo, hi = km.lo[didx], km.hi[didx]
    q0 = pose.q.copy()

    def res(x):
        qx = q0.copy()
        qx[didx] = x
        f_ = km.fk_batch(pose.root_pos[None], pose.root_rot[None], qx[None], pose.height)
        K_ = f_["K"][0]
        return np.concatenate([K_[i_el] - el_m, K_[i_wr] - wr_m, 0.02 * (x - q0[didx])])

    # Dva starty: stávající a převrácená flexe/rotace
    x_init = np.clip(q0[didx], lo, hi)
    r = least_squares(res, x_init, bounds=(lo - 1e-6, hi + 1e-6), max_nfev=35)
    q_new = q0.copy()
    q_new[didx] = np.clip(r.x, lo, hi)
    # Ověření, že 3D cíl byl zhruba dosažen (< 7 cm RMS)
    f_chk = km.fk_batch(pose.root_pos[None], pose.root_rot[None], q_new[None], pose.height)["K"][0]
    rms = np.sqrt(0.5 * (np.sum((f_chk[i_el] - el_m) ** 2) + np.sum((f_chk[i_wr] - wr_m) ** 2)))
    if rms > 0.07:
        return None
    return Pose(pose.root_pos.copy(), pose.root_rot.copy(), q_new, pose.height)


def viterbi_disambiguate(
    km: KinematicModel,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    kp2d_list: list[dict],
    cams: list[Camera],
    height: float,
    sdfs: list[FrameSDF | None] | None = None,
    collider: col_mod.Collider | None = None,
    anat: anat_mod.Anatomy | None = None,
) -> tuple[np.ndarray, list[dict], dict]:
    """Stupeň 1: globální vyřešení diskrétních nejednoznačností přes celý klip pomocí Viterbiho DP.

    1) Záměna L/P nohou v detekcích `kp2d_list`: hledá globálně konzistentní přiřazení L/P
       (obrazová chyba detekce + plynulost 2D/3D kotníků a kolen).
    2) Hloubkové zrcadlení paží (L a P zvlášť): pro každý snímek porovná původní vs. zrcadlenou
       paži pomocí unární ceny (kolize + SDF silueta + hloubka před trupem) a párové ceny (3D rychlost
       zápěstí a lokte mezi snímky).
    """
    T = len(q)
    info = {"leg_swaps": 0, "arm_flips_fixed": 0}
    kp_out = [dict(k) for k in kp2d_list]

    # --- 1) Globální L/P přiřazení nohou (Viterbi nad 2 stavy: 0=původní, 1=prohozené) ---
    if T >= 2:
        fk0 = km.fk_batch(root_pos, root_rot, q, height)
        leg_kps = [f"{n}_{s}" for s in ("l", "r") for n in ("knee", "ankle", "heel", "toe")]
        # Unární a párové ceny pro L/P přiřazení detekcí
        dp = np.zeros((T, 2), float)
        back = np.zeros((T, 2), int)
        # Uložíme 2D polohy detekovaných kotníků/kolen pro oba stavy
        det_uv = np.full((T, 2, 4, 2), np.nan, float)  # (T, state, [kl, kr, al, ar], 2)
        track_pts = ("knee_l", "knee_r", "ankle_l", "ankle_r")
        for t in range(T):
            kps_pair = (kp2d_list[t], _swap_leg_kp(kp2d_list[t]))
            # Výška postavy v obraze
            ys = [v[1] for v in kp2d_list[t].values()]
            ph = max(float(np.ptp(ys)) if len(ys) >= 2 else 200.0, 50.0)
            uv_proj, _ = cams[t].project(fk0["K"][t])
            for st in (0, 1):
                kd = kps_pair[st]
                err_sum, w_sum = 0.0, 0.0
                for name in leg_kps:
                    if name in kd and name in km.kp_idx:
                        u_d, v_d, sc = kd[name]
                        u_p, v_p = uv_proj[km.kp_idx[name]]
                        err_sum += sc * min(np.hypot(u_p - u_d, v_p - v_d) / ph, 0.5)
                        w_sum += sc
                # Mírná preference pro původní štítek detektoru (při remíze)
                dp[t, st] = (err_sum / max(w_sum, 1e-6)) + (0.015 if st == 1 else 0.0)
                for j, tn in enumerate(track_pts):
                    if tn in kd:
                        det_uv[t, st, j] = kd[tn][:2]
            if t > 0:
                prev_dp = dp[t - 1].copy()
                for st in (0, 1):
                    best_c, best_p = 1e18, 0
                    for pst in (0, 1):
                        # Párová cena: 2D posun kolen a kotníků v detekci mezi t-1 a t
                        diff = det_uv[t, st] - det_uv[t - 1, pst]
                        valid = ~np.isnan(diff[:, 0])
                        if valid.any():
                            jump = float(np.linalg.norm(diff[valid], axis=1).mean()) / ph
                        else:
                            jump = 0.0
                        # Přepnutí stavu samo o sobě má malou cenu jen při skoku detekce
                        cost = prev_dp[pst] + 1.2 * jump
                        if cost < best_c:
                            best_c, best_p = cost, pst
                    dp[t, st] += best_c
                    back[t, st] = best_p
        # Backtrack
        states = np.zeros(T, int)
        states[-1] = int(np.argmin(dp[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = back[t + 1, states[t + 1]]
        for t in range(T):
            if states[t] == 1:
                kp_out[t] = _swap_leg_kp(kp2d_list[t])
                info["leg_swaps"] += 1

    # --- 2) Globální hloubková konfigurace paží (Viterbi pro L a P zvlášť) ---
    q_out = q.copy()
    if T >= 3:
        for side in ("l", "r"):
            i_el = km.kp_idx[f"elbow_{side}"]
            i_wr = km.kp_idx[f"wrist_{side}"]
            i_sh = km.kp_idx[f"shoulder_{side}"]
            dnames = (f"shoulder_flexion_{side}", f"shoulder_abduction_{side}",
                      f"shoulder_int_rotation_{side}", f"elbow_flexion_{side}")
            didx = np.array([km.t.dof_index(n) for n in dnames], int)

            # Pro každý snímek 2 kandidáti: [původní q_arm, zrcadlené q_arm (pokud existuje)]
            cands_q: list[list[np.ndarray]] = []
            cands_p3: list[list[np.ndarray]] = []  # (2, 3) = [elbow, wrist] ve světě
            unary: list[list[float]] = []

            for t in range(T):
                p0 = Pose(root_pos[t], root_rot[t], q_out[t], height)
                pm = _mirror_arm_pose(km, p0, cams[t], side)
                qs_t = [p0.q] + ([pm.q] if pm is not None else [])
                p3_t, u_t = [], []
                for qc in qs_t:
                    fk_c = km.fk_batch(root_pos[t:t + 1], root_rot[t:t + 1], qc[None], height)
                    Kc = fk_c["K"][0]
                    p3_t.append(np.stack([Kc[i_el], Kc[i_wr]], axis=0))
                    # Unární cena: anatomie + mírná kolize + SDF silueta + preference původní větve
                    uc = 0.0
                    if anat is not None:
                        uc += 2.0 * anat.penalty(qc)
                    if collider is not None:
                        uc += 5.0 * collider.loss(Pose(root_pos[t], root_rot[t], qc, height))
                    if sdfs is not None and sdfs[t] is not None:
                        uv_w, _ = cams[t].project(Kc[[i_el, i_wr]])
                        d_o, _ = sdfs[t].sample(uv_w, "out")
                        uc += 0.02 * float(d_o.mean())
                    # Silnější preference původní větve – zrcadlit jen při skutečném skoku nebo silném porušení
                    if len(u_t) == 1:
                        uc += 0.25
                    u_t.append(uc)
                cands_q.append(qs_t)
                cands_p3.append(p3_t)
                unary.append(u_t)

            # Viterbi přes čas
            dp_v = [np.array(unary[0], float)]
            bp_v = []
            for t in range(1, T):
                nt = len(cands_q[t])
                np_ = len(cands_q[t - 1])
                cur = np.full(nt, 1e18, float)
                bp = np.zeros(nt, int)
                for j in range(nt):
                    for i in range(np_):
                        # 3D skok lokte a zápěstí mezi t-1 a t
                        jump3 = float(np.linalg.norm(cands_p3[t][j] - cands_p3[t - 1][i], axis=1).sum())
                        c_tot = dp_v[t - 1][i] + 2.5 * jump3 + unary[t][j]
                        if c_tot < cur[j]:
                            cur[j] = c_tot
                            bp[j] = i
                dp_v.append(cur)
                bp_v.append(bp)

            path = np.zeros(T, int)
            path[-1] = int(np.argmin(dp_v[-1]))
            for t in range(T - 2, -1, -1):
                path[t] = bp_v[t][path[t + 1]]
            for t in range(T):
                if path[t] == 1:
                    q_out[t, didx] = cands_q[t][1][didx]
                    info["arm_flips_fixed"] += 1

    return q_out, kp_out, info


# --------------------------------------------------------------------------- Sdílené proporce přes celý klip

PROP_GROUPS: list[tuple[str, tuple[str, ...], tuple[float, float]]] = [
    ("clavicle", ("clavicle",), (0.68, 1.22)),          # šířka ramen (modelky často 0,75–0,88× šablony)
    ("upperarm", ("upperarm",), (0.82, 1.18)),
    ("forearm", ("forearm",), (0.82, 1.18)),
    ("thigh", ("thigh",), (0.84, 1.16)),
    ("shank", ("shank",), (0.84, 1.16)),
    ("torso", ("spine_lower", "spine_upper"), (0.85, 1.15)),
]


def _scales_to_template_dict(x: np.ndarray) -> dict[str, float]:
    out = {}
    for val, (_name, segs, _b) in zip(x, PROP_GROUPS):
        for s in segs:
            out[s] = float(val)
    return out


def optimize_clip_proportions(
    template: Template,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    kp_target: np.ndarray,
    kp_weight: np.ndarray,
    person_h: np.ndarray,
    cams: list[Camera],
    height: float,
    huber_kp: float = 0.035,
    w_prior: float = 0.35,
) -> tuple[Template, dict[str, float]]:
    """Sdílená optimalizace 6 skupin délek kostí (šířka ramen, paže, nohy, trup) přes všechny snímky klipu.

    Všech T snímků hlasuje pro pouhých 6 skalárních poměrů (s Vitruviánským priorem kolem 1,0).
    Řeší příčinu torze trupu (příliš široká ramena obecné šablony) a zlepšuje 2D i 3D shodu.
    """
    from scipy.optimize import least_squares
    from avatar_one.sdk.core.species import with_proportions

    T = len(q)
    lo = np.array([g[2][0] for g in PROP_GROUPS], float)
    hi = np.array([g[2][1] for g in PROP_GROUPS], float)
    x0 = np.ones(len(PROP_GROUPS), float)

    # Podvzorkovat nejvýš 25 rovnoměrných snímků pro bleskový výpočet (< 0,15 s)
    sub = np.linspace(0, T - 1, min(T, 25)).astype(int)
    rp_s, rr_s, q_s = root_pos[sub], root_rot[sub], q[sub]
    kt_s, kw_s, ph_s = kp_target[sub], kp_weight[sub], person_h[sub]
    cams_s = [cams[i] for i in sub]

    def res(x):
        tpl_x = with_proportions(template, _scales_to_template_dict(x))
        km_x = KinematicModel(tpl_x)
        fk_x = km_x.fk_batch(rp_s, rr_s, q_s, height)
        K_x = fk_x["K"]
        parts = []
        for i in range(len(sub)):
            vis = kw_s[i] > 0
            if not vis.any():
                continue
            uv, _ = cams_s[i].project(K_x[i, vis])
            diff = (uv - kt_s[i, vis]) / ph_s[i]
            rn = np.linalg.norm(diff, axis=1)
            w = _huber_weights(rn, huber_kp) * kw_s[i, vis] * 12.0
            parts.append((diff * w[:, None]).ravel())
        # Vitruviánský prior kolem 1,0 (kalibrovaný vůči w_kp=12: 10% odchylka ~ 1px přes klip)
        prior_r = w_prior * np.sqrt(max(len(sub), 1)) * (x - 1.0)
        parts.append(prior_r)
        return np.concatenate(parts) if parts else prior_r

    r = least_squares(res, x0, bounds=(lo, hi), max_nfev=35)
    best_x = np.clip(r.x, lo, hi)
    scales_named = {g[0]: round(float(v), 4) for g, v in zip(PROP_GROUPS, best_x)}
    tpl_opt = with_proportions(template, _scales_to_template_dict(best_x))
    return tpl_opt, scales_named


# --------------------------------------------------------------------------- Stupeň 2: Řídký pásový LM řešič

def _huber_weights(r_norm: np.ndarray, delta: float) -> np.ndarray:
    """IRLS váhy pro Cauchyho robustní ztrátu (vektorizovaně): 1 pro malé chyby, ~delta/|r| pro odlehlé
    (klesající vliv extrémních teleportů detektoru)."""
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
    # Jen DOF, které v anatomii vůbec figurují (úspora)
    for j in range(n_dof):
        qp = q.copy()
        qp[:, j] += eps
        rp = np.stack([anat.residuals(qp[t]) for t in range(T)], axis=0)
        J[:, :, j] = (rp - r0) / eps
    return r0, J


def solve_spacetime(
    template: Template,
    root_pos_init: np.ndarray,
    root_rot_init: np.ndarray,
    q_init: np.ndarray,
    kp2d_list: list[dict],
    cams: list[Camera],
    height: float = 1.70,
    fps: float = 30.0,
    masks: list[np.ndarray | None] | None = None,
    grays: list[np.ndarray | None] | None = None,
    ground: tuple[np.ndarray, float] | None = None,
    contacts: np.ndarray | None = None,
    mocap_prior: MocapPrior | None = None,
    q_rest: np.ndarray | None = None,
    cfg: SpaceTimeConfig | None = None,
) -> dict:
    """Společná časoprostorová optimalizace celé trajektorie klipu (řídký pásový Levenberg-Marquardt).

    Vstupy:
      root_pos_init: (T, 3) počáteční poloha kořene v rámu kamery-světa
      root_rot_init: (T, 3) počáteční rotace kořene (rotvec) v rámu kamery-světa
      q_init:        (T, n_dof) počáteční úhly DOF
      kp2d_list:     seznam T slovníků {jméno_bodu: (u, v, jistota)} v pixelech kamery `cams[t]`
      cams:          seznam T kamer (podporuje i proměnné ohnisko / stabilizaci po snímcích)
      height:        výška postavy (m)
      fps:           snímková frekvence sekvence (po podvzorkování)
      masks:         volitelně seznam T binárních masek postavy (H, W) pro SDF siluetu
      grays:         volitelně seznam T šedotónových snímků (H, W) pro optický tok DIS
      ground:        volitelně (normal (3,), d) rovina podlahy v rámu kamery-světa (n·p + d = 0)
      contacts:      volitelně (T, 4) bool kontakty (heel_l, toe_l, heel_r, toe_r)
      mocap_prior:   volitelně MocapPrior (PCA z CMU mocapu)
      cfg:           SpaceTimeConfig

    Vrací slovník:
      root_pos, root_rot, q, cost_init, cost_final, iters, viterbi_info, history
    """
    cfg = cfg or SpaceTimeConfig()
    km = KinematicModel(template)
    T = len(q_init)
    D = km.D
    N = T * D
    dt = 1.0 / max(fps, 1.0)

    root_pos = np.asarray(root_pos_init, float).copy()
    root_rot = np.asarray(root_rot_init, float).copy()
    q = np.clip(np.asarray(q_init, float).copy(), km.lo[None, :], km.hi[None, :])

    # Předpočítat SDF siluet (jednou pro celý klip)
    sdfs: list[FrameSDF | None] = [None] * T
    if masks is not None:
        for t in range(T):
            if masks[t] is not None and np.asarray(masks[t]).sum() > 20:
                sdfs[t] = FrameSDF.from_mask(masks[t])

    # Předpočítat optický tok DIS (jednou pro celý klip)
    flows: list[np.ndarray] = []
    frame_flow_mag = np.full(T, 3.0, float)
    if grays is not None and all(g is not None for g in grays) and T >= 2:
        flows = compute_optical_flow(grays)
        for t in range(T - 1):
            mag = np.linalg.norm(flows[t], axis=-1)
            if masks is not None and masks[t] is not None and np.asarray(masks[t]).sum() > 20:
                frame_flow_mag[t] = float(np.percentile(mag[np.asarray(masks[t]) > 0], 80))
            else:
                frame_flow_mag[t] = float(np.percentile(mag, 80))
        frame_flow_mag[-1] = frame_flow_mag[-2]

    # Kolize a anatomie
    anat = anat_mod.Anatomy(template, q_rest=q_rest)
    col = col_mod.Collider(template, Pose(q=np.zeros(km.n_dof) if q_rest is None else q_rest, height=height))
    # Předpočítat seznam dvojic kapslí pro rychlý vektorizovaný výpočet kolizí
    col_pairs_caps = []
    cap_by_seg: dict[int, list[int]] = {}
    for ci, si in enumerate(km.cap_seg):
        cap_by_seg.setdefault(int(si), []).append(ci)
    for pi, (si, sj) in enumerate(col.P):
        for c1 in cap_by_seg.get(si, ()):
            for c2 in cap_by_seg.get(sj, ()):
                col_pairs_caps.append((pi, c1, c2))

    # Stupeň 1: Globální Viterbi (L/P záměna nohou + hloubkové zrcadlení paží)
    viterbi_info = {}
    kp_used = kp2d_list
    if cfg.use_viterbi and T >= 2:
        q, kp_used, viterbi_info = viterbi_disambiguate(
            km, root_pos, root_rot, q, kp2d_list, cams, height, sdfs=sdfs, collider=col, anat=anat
        )

    # Předpočítat 2D detekce do pevných polí (T, n_kp, 2) a vah (T, n_kp) + výšky postavy v obraze
    HEAD_KP_SET = {"nose", "eye_l", "eye_r", "ear_l", "ear_r", "head_top"}
    kp_target = np.zeros((T, km.n_kp, 2), float)
    kp_weight = np.zeros((T, km.n_kp), float)
    person_h = np.full(T, 200.0, float)
    for t in range(T):
        kd = kp_used[t] or {}
        ys = [v[1] for v in kd.values()]
        if len(ys) >= 2:
            person_h[t] = max(float(np.ptp(ys)) * 1.15, 50.0)
        for name, (u, v, sc) in kd.items():
            if name in km.kp_idx and sc > 0.25:
                ki = km.kp_idx[name]
                kp_target[t, ki] = (u, v)
                mult = cfg.head_kp_boost if name in HEAD_KP_SET else (0.5 if name == "neck" else 1.0)
                kp_weight[t, ki] = float(sc) * mult

    # Indexy DOF hlavy/krku pro silnější stabilizaci (bez kývání)
    head_dof_names = ("cervical_flexion", "cervical_bend", "cervical_twist", "atlanto_nod")
    head_dofs = [km.t.dof_index(n) for n in head_dof_names if n in [d.name for d in km.t.dofs]]
    head_top_ki = km.kp_idx.get("head_top")

    # Indexy chodidel a ramen/boků pro podlahu a torzi
    foot_names = ("heel_l", "toe_l", "heel_r", "toe_r")
    foot_ki = np.array([km.kp_idx[n] for n in foot_names], int)
    # Pokud nejsou kontakty dodány, ale máme podlahu, odvodíme je z aktuální trajektorie (a v půlce LM zpřesníme)
    auto_contacts = ground is not None and contacts is None

    def _detect_contacts(rp_c, rr_c, q_c):
        gn = np.asarray(ground[0], float)
        gn = gn / np.maximum(np.linalg.norm(gn), 1e-9)
        gd_ = float(ground[1])
        fk_c = km.fk_batch(rp_c, rr_c, q_c, height)
        Fc = fk_c["K"][:, foot_ki]  # (T, 4, 3)
        hc = Fc @ gn + gd_
        vc = np.zeros((T, 4), float)
        if T > 1:
            dv = np.linalg.norm(np.diff(Fc, axis=0), axis=2) / dt
            vc[1:-1] = np.minimum(dv[:-1], dv[1:])
            vc[0], vc[-1] = dv[0], dv[-1]
        return (hc < 0.045) & (vc < 0.40)

    if auto_contacts:
        contacts = _detect_contacts(root_pos, root_rot, q)

    # Indexy DOF pro torzi a vyhlazení trupu (lumbar + thoracic)
    all_dof_names = [d.name for d in km.t.dofs]
    tw_dofs = [km.t.dof_index(n) for n in ("lumbar_twist", "thoracic_twist") if n in all_dof_names]
    torso_dofs = [
        km.t.dof_index(n)
        for n in ("lumbar_flexion", "lumbar_bend", "lumbar_twist",
                  "thoracic_flexion", "thoracic_bend", "thoracic_twist")
        if n in all_dof_names
    ]
    # Pokud chybí optický tok (grays=None), odhadneme klidovost z 2D pohybu klíčových bodů
    if grays is None and T >= 2:
        kp_disp = np.zeros(T, float)
        for t in range(T - 1):
            valid_m = (kp_weight[t] > 0.25) & (kp_weight[t + 1] > 0.25)
            if valid_m.any():
                d_px = np.linalg.norm(kp_target[t + 1, valid_m] - kp_target[t, valid_m], axis=-1)
                kp_disp[t] = float(np.median(d_px))
        kp_disp[-1] = kp_disp[-2]
        frame_flow_mag = kp_disp
    # Adaptivní vyhlazovací váha podle optického toku / 2D pohybu (klid -> silnější vyhlazení)
    still_scale = 1.0 + (cfg.still_boost - 1.0) * np.exp(-frame_flow_mag / 1.5)  # (T,)
    # Dynamické přizpůsobení limitu rychlosti náklonu podle dynamiky pohybu/kontur videa
    eff_tilt_rate_deg_s = max(2.0, float(cfg.max_tilt_rate_deg_s))
    if cfg.auto_tilt_rate and T >= 2:
        med_h = float(np.median(person_h)) if np.isfinite(person_h).any() else 250.0
        dyn_ratio = float(np.percentile(frame_flow_mag, 90)) / max(med_h, 50.0)
        if dyn_ratio > 0.025:
            # Dynamické video (tanec, rychlá otočka) -> uvolníme limit plynule až do 3×
            dyn_mult = float(np.clip(1.0 + 25.0 * (dyn_ratio - 0.025), 1.0, 3.0))
            eff_tilt_rate_deg_s = eff_tilt_rate_deg_s * dyn_mult
        elif dyn_ratio < 0.004:
            # Statické stání -> ještě přísnější limit náklonu
            eff_tilt_rate_deg_s = max(8.0, eff_tilt_rate_deg_s * 0.65)
    max_tilt_rate_rad_s = float(np.radians(eff_tilt_rate_deg_s))

    # Indexy pro tečnou rovinu podlahy (CoM horizontální zrychlení)
    if ground is not None:
        g_n = np.asarray(ground[0], float)
        g_n = g_n / np.maximum(np.linalg.norm(g_n), 1e-9)
        g_d = float(ground[1])
        # Dvě ortogonální osy podlahy
        ref = np.array([1.0, 0.0, 0.0]) if abs(g_n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        g_u = np.cross(g_n, ref)
        g_u /= np.linalg.norm(g_u)
        g_v = np.cross(g_n, g_u)
        P_horiz = np.stack([g_u, g_v], axis=0)  # (2, 3)
    else:
        g_n, g_d = None, 0.0
        P_horiz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    # --- Funkce sestavení normálních rovnic (H, g, cost) pro stav (root_pos, root_rot, q) ---
    def assemble(rp: np.ndarray, rr: np.ndarray, q_: np.ndarray):
        fk = km.fk_batch(rp, rr, q_, height)
        K = fk["K"]          # (T, n_kp, 3)
        JK = km.point_jacobian(fk, K, km.kp_seg)  # (T, n_kp, 3, D)

        # H ukládáme po blocích (t1, t2) -> matice (D, D) pro maximální rychlost a čistotu
        H_diag = np.zeros((T, D, D), float)
        H_off1 = np.zeros((max(T - 1, 0), D, D), float)  # blok (t, t+1)
        H_off2 = np.zeros((max(T - 2, 0), D, D), float)  # blok (t, t+2)
        grad = np.zeros((T, D), float)
        cost = 0.0

        def add_local(t_idx: int, r: np.ndarray, J: np.ndarray, w: float):
            """Přidá lokální reziduum w * r (m,) a Jacobián w * J (m, D) do snímku t_idx."""
            nonlocal cost
            if len(r) == 0:
                return
            rw = r * w
            Jw = J * w
            cost += 0.5 * float(rw @ rw)
            H_diag[t_idx] += Jw.T @ Jw
            grad[t_idx] += Jw.T @ rw

        def add_pair(t0: int, t1: int, r: np.ndarray, J0: np.ndarray, J1: np.ndarray, w: float):
            """Přidá párové reziduum mezi snímky t0 a t1 (t1 == t0 + 1)."""
            nonlocal cost
            if len(r) == 0:
                return
            rw = r * w
            J0w, J1w = J0 * w, J1 * w
            cost += 0.5 * float(rw @ rw)
            H_diag[t0] += J0w.T @ J0w
            H_diag[t1] += J1w.T @ J1w
            H_off1[t0] += J0w.T @ J1w
            grad[t0] += J0w.T @ rw
            grad[t1] += J1w.T @ rw

        def add_triple(t0: int, r: np.ndarray, J0: np.ndarray, J1: np.ndarray, J2: np.ndarray, w: float):
            """Přidá trojicové reziduum (t0, t0+1, t0+2) pro 2. diference (zrychlení)."""
            nonlocal cost
            if len(r) == 0:
                return
            rw = r * w
            J0w, J1w, J2w = J0 * w, J1 * w, J2 * w
            cost += 0.5 * float(rw @ rw)
            H_diag[t0] += J0w.T @ J0w
            H_diag[t0 + 1] += J1w.T @ J1w
            H_diag[t0 + 2] += J2w.T @ J2w
            H_off1[t0] += J0w.T @ J1w
            H_off1[t0 + 1] += J1w.T @ J2w
            H_off2[t0] += J0w.T @ J2w
            grad[t0] += J0w.T @ rw
            grad[t0 + 1] += J1w.T @ rw
            grad[t0 + 2] += J2w.T @ rw

        # 1) 2D klíčové body (Huber) + uložení promítnutých bodů a Jacobiánů pro optický tok
        uv_all = np.zeros((T, km.n_kp, 2), float)
        J_uv_all = np.zeros((T, km.n_kp, 2, D), float)
        for t in range(T):
            uv, z, J_cam = project_with_jacobian(cams[t], K[t])  # (n_kp, 2), (n_kp,), (n_kp, 2, 3)
            J_uv = np.einsum("kij,kjd->kid", J_cam, JK[t])       # (n_kp, 2, D)
            uv_all[t] = uv
            J_uv_all[t] = J_uv

            vis = kp_weight[t] > 0
            if vis.any():
                diff = (uv[vis] - kp_target[t, vis]) / person_h[t]  # (nv, 2)
                rn = np.linalg.norm(diff, axis=1)
                hw = _huber_weights(rn, cfg.huber_kp) * kp_weight[t, vis]
                r_kp = (diff * hw[:, None]).ravel()
                J_kp = (J_uv[vis] * (hw / person_h[t])[:, None, None]).reshape(-1, D)
                add_local(t, r_kp, J_kp, cfg.w_kp)

            # Body za kamerou (z < 0.2 m)
            beh = z < 0.2
            if beh.any():
                r_b = 0.2 - z[beh]
                # dz/dp_w = cam.R[2]
                J_b = -np.einsum("j,kjd->kd", cams[t].R[2], JK[t, beh])
                add_local(t, r_b, J_b, 20.0)

        # 2) SDF siluety na obrysových bodech kapslí (vně masky -> tlačí dovnitř)
        if cfg.w_sdf_out > 0 and any(s is not None for s in sdfs):
            rim_pts, rim_segs = capsule_rim_points(km, fk, cams, height, n_axial=3)
            J_rim = km.point_jacobian(fk, rim_pts, rim_segs)  # (T, M, 3, D)
            M_rim = rim_pts.shape[1]
            w_norm = cfg.w_sdf_out / np.sqrt(max(M_rim, 1))
            for t in range(T):
                if sdfs[t] is None:
                    continue
                uv_r, z_r, Jc_r = project_with_jacobian(cams[t], rim_pts[t])
                val, g_uv = sdfs[t].sample(uv_r, "out")
                active = (val > 0.5) & (z_r > 0.2)
                if active.any():
                    # r = d_out / person_h; dr/dX = (g_uv @ Jc_r @ J_rim) / person_h
                    r_s = val[active] / person_h[t]
                    g_p = np.einsum("mi,mij->mj", g_uv[active], Jc_r[active])  # (ma, 3)
                    J_s = np.einsum("mj,mjd->md", g_p, J_rim[t, active]) / person_h[t]
                    add_local(t, r_s, J_s, w_norm)

        # 3) Optický tok (DIS) jako přímý cíl 2D rychlosti kloubů (t -> t+1)
        if cfg.w_flow > 0 and flows:
            for t in range(T - 1):
                vis = (kp_weight[t] > 0.4) & (kp_weight[t + 1] > 0.4)
                if not vis.any():
                    continue
                fl = _sample_flow(flows[t], uv_all[t, vis])  # (nv, 2)
                r_fl = ((uv_all[t + 1, vis] - uv_all[t, vis]) - fl) / person_h[t]
                rn = np.linalg.norm(r_fl, axis=1)
                hw = _huber_weights(rn, 0.04)
                r_vec = (r_fl * hw[:, None]).ravel()
                sc = (hw / person_h[t])[:, None, None]
                J0 = (-J_uv_all[t, vis] * sc).reshape(-1, D)
                J1 = (J_uv_all[t + 1, vis] * sc).reshape(-1, D)
                add_pair(t, t + 1, r_vec, J0, J1, cfg.w_flow / np.sqrt(max(int(vis.sum()), 1)))

        # 4) Kontakty chodidel a neprostupnost podlahy
        if g_n is not None:
            for t in range(T):
                Pf = K[t, foot_ki]  # (4, 3)
                hf = Pf @ g_n + g_d  # (4,)
                # Neprostupnost podlahy (h < 0)
                pen = hf < 0.0
                if pen.any():
                    r_flr = hf[pen] / height
                    J_flr = np.einsum("j,fjd->fd", g_n, JK[t, foot_ki[pen]]) / height
                    add_local(t, r_flr, J_flr, cfg.w_foot_floor)
                # Výška chodidla v kontaktu (h == 0)
                if contacts is not None and contacts[t].any():
                    c_idx = np.where(contacts[t])[0]
                    r_ch = hf[c_idx] / height
                    J_ch = np.einsum("j,fjd->fd", g_n, JK[t, foot_ki[c_idx]]) / height
                    add_local(t, r_ch, J_ch, cfg.w_foot_lock)
            # Nulový horizontální skluz opěrného chodidla mezi t a t+1
            if contacts is not None:
                for t in range(T - 1):
                    both = contacts[t] & contacts[t + 1]
                    if not both.any():
                        continue
                    c_idx = np.where(both)[0]
                    ki_c = foot_ki[c_idx]
                    diff_3d = K[t + 1, ki_c] - K[t, ki_c]  # (nc, 3)
                    r_sl = (diff_3d / height).ravel()
                    J0 = (-JK[t, ki_c] / height).reshape(-1, D)
                    J1 = (JK[t + 1, ki_c] / height).reshape(-1, D)
                    add_pair(t, t + 1, r_sl, J0, J1, cfg.w_foot_lock)

        # 5) Setrvačnost těžiště (zrychlení CoM v půdorysu -> nulové zuby) + stabilizace hlavy
        com = fk["com"]              # (T, 3)
        J_com = km.com_jacobian(fk)  # (T, 3, D)
        if cfg.w_com_acc > 0 and T >= 3:
            # Projekce do půdorysu: (T, 2) a (T, 2, D)
            com_h = com @ P_horiz.T
            J_com_h = np.einsum("ij,tjd->tid", P_horiz, J_com)
            for t in range(T - 2):
                acc_h = (com_h[t + 2] - 2.0 * com_h[t + 1] + com_h[t]) / (dt * dt)  # m/s²
                # Normování na m/s² (cílové zrychlení < 3 m/s²)
                w_c = cfg.w_com_acc * np.sqrt(still_scale[t + 1]) * 0.06
                inv_dt2 = 1.0 / (dt * dt)
                add_triple(t, acc_h, J_com_h[t] * inv_dt2, -2.0 * J_com_h[t + 1] * inv_dt2,
                           J_com_h[t + 2] * inv_dt2, w_c)

        # Stabilizace hlavy ve 3D (vestibulární tlumení kývání) + hlava nad těžištěm (head_com)
        if head_top_ki is not None:
            H_pts = K[:, head_top_ki]       # (T, 3)
            JH_pts = JK[:, head_top_ki]     # (T, 3, D)
            if cfg.w_head_acc > 0 and T >= 3:
                inv_dt2 = 1.0 / (dt * dt)
                for t in range(T - 2):
                    acc_hd = (H_pts[t + 2] - 2.0 * H_pts[t + 1] + H_pts[t]) * inv_dt2
                    w_ha = cfg.w_head_acc * np.sqrt(still_scale[t + 1]) * 0.045
                    add_triple(t, acc_hd, JH_pts[t] * inv_dt2, -2.0 * JH_pts[t + 1] * inv_dt2,
                               JH_pts[t + 2] * inv_dt2, w_ha)
            if cfg.w_head_com > 0:
                com_h = com @ P_horiz.T
                J_com_h = np.einsum("ij,tjd->tid", P_horiz, J_com)
                hd_h = H_pts @ P_horiz.T
                J_hd_h = np.einsum("ij,tjd->tid", P_horiz, JH_pts)
                for t in range(T):
                    diff_hc = hd_h[t] - com_h[t]
                    dist_hc = float(np.linalg.norm(diff_hc))
                    if dist_hc > 0.10:
                        ex = dist_hc - 0.10
                        n_hc = diff_hc / max(dist_hc, 1e-6)
                        J_hc = (n_hc @ (J_hd_h[t] - J_com_h[t]))[None, :]
                        add_local(t, np.array([ex]), J_hc, cfg.w_head_com)

        # Rovnováha CoM s dynamicky zesilovanými závažími na zápěstích + pádová/kolizní bariéra při náklonu
        wl_ki = km.kp_idx.get("wrist_l")
        wr_ki = km.kp_idx.get("wrist_r")
        shl_ki = km.kp_idx.get("shoulder_l")
        shr_ki = km.kp_idx.get("shoulder_r")
        weight_amp_t = np.ones(T, dtype=float)
        if cfg.w_com_balance > 0 and len(foot_ki) > 0:
            mw0 = max(0.0, float(cfg.wrist_weight_frac))
            feet_mid = K[:, foot_ki].mean(axis=1)        # (T, 3)
            J_feet_mid = JK[:, foot_ki].mean(axis=1)     # (T, 3, D)
            feet_h = feet_mid @ P_horiz.T
            J_feet_h = np.einsum("ij,tjd->tid", P_horiz, J_feet_mid)
            com_base_h = com @ P_horiz.T
            for t in range(T):
                dz = 0.045 if still_scale[t] > 2.2 else 0.11
                base_ex = max(0.0, float(np.linalg.norm(com_base_h[t] - feet_h[t])) - dz)
                # Každé vychýlení z rovnováhy dynamicky zesiluje váhu na zápěstích (až 8×)
                amp = float(np.clip(1.0 + 4.0 * (base_ex / 0.08) ** 2, 1.0, 8.0))
                weight_amp_t[t] = amp
                mw_t = mw0 * amp
                if mw_t > 0.0 and wl_ki is not None and wr_ki is not None:
                    inv_m = 1.0 / (1.0 + 2.0 * mw_t)
                    c_eff_t = (com[t] + mw_t * (K[t, wl_ki] + K[t, wr_ki])) * inv_m
                    Jc_eff_t = (J_com[t] + mw_t * (JK[t, wl_ki] + JK[t, wr_ki])) * inv_m
                else:
                    c_eff_t, Jc_eff_t = com[t], J_com[t]
                c_h = P_horiz @ c_eff_t
                Jc_h = P_horiz @ Jc_eff_t
                diff_cf = c_h - feet_h[t]
                dist_cf = float(np.linalg.norm(diff_cf))
                if dist_cf > dz:
                    ex = dist_cf - dz
                    # Super-lineární akcelerace + kolizní/pádová bariéra nad 11 cm vychýlení
                    accel_mult = float(np.sqrt(1.0 + 4.0 * (ex / 0.08) ** 2))
                    if dist_cf > 0.11:
                        accel_mult *= float(1.0 + 2.0 * np.sqrt(amp) * ((dist_cf - 0.11) / 0.06))
                    n_cf = diff_cf / max(dist_cf, 1e-6)
                    J_cf = (n_cf @ (Jc_h - J_feet_h[t]))[None, :]
                    add_local(t, np.array([ex]), J_cf, cfg.w_com_balance * accel_mult)

        # Moment dynamicky zesílených závaží na zápěstích kolem ramen (stahuje ruce dolů a brání náklonu)
        if cfg.w_wrist_instab > 0 and wl_ki is not None and wr_ki is not None and shl_ki is not None and shr_ki is not None:
            for w_ki, s_ki in ((wl_ki, shl_ki), (wr_ki, shr_ki)):
                lev_h = (K[:, w_ki] - K[:, s_ki]) @ P_horiz.T
                J_lev_h = np.einsum("ij,tjd->tid", P_horiz, JK[:, w_ki] - JK[:, s_ki])
                for t in range(T):
                    d_lev = float(np.linalg.norm(lev_h[t]))
                    w_dz = 0.09
                    if d_lev > w_dz:
                        ex_w = d_lev - w_dz
                        w_mult = float(np.sqrt(weight_amp_t[t] * (1.0 + 2.0 * (ex_w / 0.14) ** 2)))
                        n_lev = lev_h[t] / max(d_lev, 1e-6)
                        J_w = (n_lev @ J_lev_h[t])[None, :]
                        add_local(t, np.array([ex_w]), J_w, cfg.w_wrist_instab * w_mult)

        # Vzpřímená osa trupu (shoulder_mid nad hip_mid) + fyzikální limit rychlosti náklonu (max °/s)
        hl_ki = km.kp_idx.get("hip_l")
        hr_ki = km.kp_idx.get("hip_r")
        if shl_ki is not None and shr_ki is not None and hl_ki is not None and hr_ki is not None:
            torso_vec = 0.5 * (K[:, shl_ki] + K[:, shr_ki]) - 0.5 * (K[:, hl_ki] + K[:, hr_ki])       # (T, 3)
            J_torso = 0.5 * (JK[:, shl_ki] + JK[:, shr_ki]) - 0.5 * (JK[:, hl_ki] + JK[:, hr_ki])    # (T, 3, D)
            torso_h = torso_vec @ P_horiz.T                                                           # (T, 2)
            J_torso_h = np.einsum("ij,tjd->tid", P_horiz, J_torso)                                    # (T, 2, D)
            L_torso = max(0.30 * float(height), 0.35)
            # 1) Mírná vzpřímená kotva osy trupu (brání trvalému úklonu do strany při chůzi)
            if cfg.w_spine_upright > 0:
                sp_dz = 0.035 * (float(height) / 1.70)
                for t in range(T):
                    d_sp = float(np.linalg.norm(torso_h[t]))
                    if d_sp > sp_dz:
                        ex_sp = d_sp - sp_dz
                        sp_mult = float(np.sqrt(1.0 + 3.0 * (ex_sp / 0.08) ** 2))
                        n_sp = torso_h[t] / max(d_sp, 1e-6)
                        add_local(t, np.array([ex_sp]), (n_sp @ J_torso_h[t])[None, :], cfg.w_spine_upright * sp_mult)
            # 2) Omezovač rychlosti náklonu trupu (<= max_tilt_rate_deg_s °/s) + smooth tlumení kývání
            if cfg.w_tilt_rate > 0 and T >= 2:
                inv_l_dt = 1.0 / (L_torso * dt)
                for t in range(T - 1):
                    d_th = torso_h[t + 1] - torso_h[t]  # (2,)
                    rate_vec = d_th * inv_l_dt          # přibližná úhlová rychlost náklonu (rad/s)
                    rate_mag = float(np.linalg.norm(rate_vec))
                    J0_r = -J_torso_h[t] * inv_l_dt
                    J1_r = J_torso_h[t + 1] * inv_l_dt
                    # Hladké základní tlumení rychlosti náklonu (scaled by still_scale)
                    sc_t = float(np.sqrt(0.5 * (still_scale[t] + still_scale[t + 1])))
                    add_pair(t, t + 1, rate_vec, J0_r, J1_r, 0.25 * cfg.w_tilt_rate * sc_t)
                    # Tvrdá bariéra nad povoleným limitem max_tilt_rate_rad_s (např. 20 °/s)
                    if rate_mag > max_tilt_rate_rad_s:
                        ex_r = rate_mag - max_tilt_rate_rad_s
                        n_r = rate_vec / max(rate_mag, 1e-6)
                        add_pair(t, t + 1, np.array([ex_r]), (n_r @ J0_r)[None, :], (n_r @ J1_r)[None, :], cfg.w_tilt_rate)

        # 6) Časová plynulost úhlů q a kořene (1. a 2. diference; silnější pro krk/hlavu i trup)
        I_D = np.eye(D)
        w_vq = np.full(km.n_dof, cfg.w_vel_q)
        w_aq = np.full(km.n_dof, cfg.w_acc_q)
        for hdi in head_dofs:
            w_vq[hdi] *= cfg.head_dof_smooth
            w_aq[hdi] *= cfg.head_dof_smooth
        for tdi in torso_dofs:
            w_vq[tdi] *= cfg.torso_dof_smooth
            w_aq[tdi] *= cfg.torso_dof_smooth
        # Váhy pro jednotlivé bloky [pos(3), rot(3), q(n_dof)]
        w_v_vec = np.concatenate([
            np.full(3, cfg.w_vel_root / height),
            np.full(3, cfg.w_vel_root * 1.1),
            w_vq,
        ])
        w_a_vec = np.concatenate([
            np.full(3, cfg.w_acc_root / height),
            np.full(3, cfg.w_acc_root * 1.1),
            w_aq,
        ])
        # Připravíme matici rotací kořene pro log(R_{t+1} R_t^T)
        R_root = _rotvec_to_mat_batch(rr)
        for t in range(T - 1):
            dpos = rp[t + 1] - rp[t]
            drot = Rotation.from_matrix(R_root[t + 1] @ R_root[t].T).as_rotvec()
            dq = q_[t + 1] - q_[t]
            r_v = np.concatenate([dpos, drot, dq]) * w_v_vec
            sc = np.sqrt(0.5 * (still_scale[t] + still_scale[t + 1]))
            W_v = np.diag(w_v_vec)
            add_pair(t, t + 1, r_v, -W_v, W_v, sc)

        for t in range(T - 2):
            ddpos = rp[t + 2] - 2.0 * rp[t + 1] + rp[t]
            dr1 = Rotation.from_matrix(R_root[t + 1] @ R_root[t].T).as_rotvec()
            dr2 = Rotation.from_matrix(R_root[t + 2] @ R_root[t + 1].T).as_rotvec()
            ddrot = dr2 - dr1
            ddq = q_[t + 2] - 2.0 * q_[t + 1] + q_[t]
            r_a = np.concatenate([ddpos, ddrot, ddq]) * w_a_vec
            sc = np.sqrt(still_scale[t + 1])
            W_a = np.diag(w_a_vec)
            add_triple(t, r_a, W_a, -2.0 * W_a, W_a, sc)

        # 7) Anatomie + ROM + torze trupu + mocap prior (čistě v prostoru q)
        if cfg.w_anat > 0:
            r_an, J_an_q = _anatomy_residuals_and_jac(anat, q_)
            for t in range(T):
                J_full = np.zeros((r_an.shape[1], D), float)
                J_full[:, 6:] = J_an_q[t]
                add_local(t, r_an[t], J_full, cfg.w_anat)

        # ROM bariéra
        if cfg.w_rom > 0:
            for t in range(T):
                lo_v = np.maximum(km.lo - q_[t], 0.0)
                hi_v = np.maximum(q_[t] - km.hi, 0.0)
                act_lo = lo_v > 0
                act_hi = hi_v > 0
                if act_lo.any():
                    idx_l = np.where(act_lo)[0]
                    J_l = np.zeros((len(idx_l), D), float)
                    J_l[np.arange(len(idx_l)), 6 + idx_l] = -1.0
                    add_local(t, lo_v[idx_l], J_l, cfg.w_rom)
                if act_hi.any():
                    idx_h = np.where(act_hi)[0]
                    J_h = np.zeros((len(idx_h), D), float)
                    J_h[np.arange(len(idx_h)), 6 + idx_h] = 1.0
                    add_local(t, hi_v[idx_h], J_h, cfg.w_rom)

        # Torze trupu (lumbar_twist + thoracic_twist)
        if cfg.w_torso_tw > 0 and tw_dofs:
            free = np.radians(20.0)
            for t in range(T):
                tot = float(q_[t, tw_dofs].sum())
                if abs(tot) > free:
                    ex = (abs(tot) - free) * np.sign(tot)
                    J_tw = np.zeros((1, D), float)
                    for di in tw_dofs:
                        J_tw[0, 6 + di] = 1.0
                    add_local(t, np.array([ex]), J_tw, cfg.w_torso_tw)

        # Mocap prior (PCA/Mahalanobis)
        if cfg.w_prior > 0 and mocap_prior is not None:
            r_pr, W_pr = mocap_prior.residual_and_jac(q_)  # (T, k), (k, n_dof)
            J_pr = np.zeros((W_pr.shape[0], D), float)
            J_pr[:, 6:] = W_pr
            # Předpočítáme WtW jednou pro všechny snímky!
            w_p = cfg.w_prior / np.sqrt(W_pr.shape[0])
            H_pr = (J_pr * w_p).T @ (J_pr * w_p)
            for t in range(T):
                rw = r_pr[t] * w_p
                cost += 0.5 * float(rw @ rw)
                H_diag[t] += H_pr
                grad[t] += (J_pr * w_p).T @ rw

        # 8) Kolize kapslí s analytickým Jacobiánem
        if cfg.w_col > 0 and col_pairs_caps:
            R_c = fk["R"][:, km.cap_seg]
            O_c = fk["O"][:, km.cap_seg]
            Aw = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_a * height)
            Bw = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_b * height)
            R_rad = km.cap_r * height * col.k
            pi_arr = np.array([x[0] for x in col_pairs_caps], int)
            c1_arr = np.array([x[1] for x in col_pairs_caps], int)
            c2_arr = np.array([x[2] for x in col_pairs_caps], int)
            R_sum = R_rad[c1_arr] + R_rad[c2_arr]
            thr_arr = col.base[pi_arr] + col.tol_pairs[pi_arr]

            for t in range(T):
                c1p, c2p, _s, _tt, dist, diff = _seg_closest_points(
                    Aw[t, c1_arr], Bw[t, c1_arr], Aw[t, c2_arr], Bw[t, c2_arr]
                )
                pen = R_sum - dist - thr_arr
                act = pen > 0.0
                if not act.any():
                    continue
                idx_a = np.where(act)[0]
                # Normalizovaný směr od c2 k c1: d(pen)/d(c1) = -n, d(pen)/d(c2) = +n
                n_dir = diff[idx_a] / np.maximum(dist[idx_a, None], 1e-6)
                # Jacobiány nejbližších bodů c1, c2
                s1 = km.cap_seg[c1_arr[idx_a]]
                s2 = km.cap_seg[c2_arr[idx_a]]
                # Využijeme fk pro 1 snímek
                fk_t = {k: v[t:t + 1] for k, v in fk.items()}
                J1 = km.point_jacobian(fk_t, c1p[idx_a][None], s1)[0]  # (na, 3, D)
                J2 = km.point_jacobian(fk_t, c2p[idx_a][None], s2)[0]
                J_pen = -np.einsum("ai,aid->ad", n_dir, J1 - J2)
                add_local(t, pen[idx_a], J_pen, cfg.w_col)

        return H_diag, H_off1, H_off2, grad, cost

    def build_sparse_H(H_diag, H_off1, H_off2, lam: float) -> sparse.csc_matrix:
        """Sestaví řídkou symetrickou pásovou matici H + lam * diag(H) (velikost T*D × T*D)."""
        blocks = [[None] * T for _ in range(T)]
        for t in range(T):
            hd = H_diag[t].copy()
            diag_scale = np.maximum(np.diag(hd), 1e-3)
            hd[np.arange(D), np.arange(D)] += lam * diag_scale
            blocks[t][t] = sparse.csc_matrix(hd)
        for t in range(T - 1):
            b1 = sparse.csc_matrix(H_off1[t])
            blocks[t][t + 1] = b1
            blocks[t + 1][t] = b1.T
        for t in range(T - 2):
            b2 = sparse.csc_matrix(H_off2[t])
            blocks[t][t + 2] = b2
            blocks[t + 2][t] = b2.T
        return sparse.bmat(blocks, format="csc")

    # --- Hlavní smyčka Levenberg-Marquardt ---
    H_diag, H_off1, H_off2, grad, cost = assemble(root_pos, root_rot, q)
    cost_init = cost
    lam = cfg.lm_init
    history = [float(cost)]
    proportions_opt: dict[str, float] = {g[0]: 1.0 for g in PROP_GROUPS}
    mid_iter = max(4, cfg.max_iters // 2)

    for it in range(cfg.max_iters):
        # Brzký odhad sdílených proporcí (it == 0, než klouby zkroutí klíční kosti/trup) + zpřesnění v půlce běhu
        rebuilt = False
        if cfg.fit_proportions and T >= 4 and it in (0, mid_iter):
            tpl_new, proportions_opt = optimize_clip_proportions(
                template, root_pos, root_rot, q, kp_target, kp_weight, person_h, cams, height,
                huber_kp=cfg.huber_kp, w_prior=cfg.w_prop_prior,
            )
            km = KinematicModel(tpl_new)
            rebuilt = True
        if auto_contacts and it == mid_iter:
            contacts = _detect_contacts(root_pos, root_rot, q)
            rebuilt = True
        if rebuilt:
            H_diag, H_off1, H_off2, grad, cost = assemble(root_pos, root_rot, q)
        accepted = False
        for _ in range(6):  # adaptivní úprava tlumení lambda
            H_sp = build_sparse_H(H_diag, H_off1, H_off2, lam)
            dx = -spsolve(H_sp, grad.ravel())
            if not np.all(np.isfinite(dx)):
                lam = min(lam * 10.0, 1e6)
                continue
            dx = dx.reshape(T, D)
            # Bezpečnostní ořez maximálního kroku v jedné iteraci
            dx[:, :3] = np.clip(dx[:, :3], -0.25, 0.25)
            dx[:, 3:6] = np.clip(dx[:, 3:6], -0.35, 0.35)
            dx[:, 6:] = np.clip(dx[:, 6:], -0.5, 0.5)

            rp_new = root_pos + dx[:, :3]
            rr_new = _so3_left_update(root_rot, dx[:, 3:6])
            q_new = np.clip(q + dx[:, 6:], km.lo[None, :], km.hi[None, :])

            Hd2, Ho12, Ho22, g2, cost2 = assemble(rp_new, rr_new, q_new)
            if cost2 < cost:
                rel = (cost - cost2) / max(cost, 1e-12)
                root_pos, root_rot, q = rp_new, rr_new, q_new
                H_diag, H_off1, H_off2, grad, cost = Hd2, Ho12, Ho22, g2, cost2
                lam = max(lam * 0.3, 1e-6)
                history.append(float(cost))
                accepted = True
                if rel < cfg.tol:
                    return {
                        "root_pos": root_pos, "root_rot": root_rot, "q": q,
                        "cost_init": float(cost_init), "cost_final": float(cost),
                        "iters": it + 1, "viterbi_info": viterbi_info, "history": history,
                        "proportions": proportions_opt,
                    }
                break
            lam = min(lam * 5.0, 1e6)
        if not accepted:
            break

    return {
        "root_pos": root_pos, "root_rot": root_rot, "q": q,
        "cost_init": float(cost_init), "cost_final": float(cost),
        "iters": len(history) - 1, "viterbi_info": viterbi_info, "history": history,
        "proportions": proportions_opt,
    }
