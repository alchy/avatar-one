"""Předpočítaný kinematický strom v NumPy s exaktním analytickým geometrickým Jacobiánem."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.constants import BONE_SEG
from avatar_one.sdk.core.species import Template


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
        base_names = [s.name[:-2] if s.name.endswith(("_l", "_r")) else s.name for s in template.segments]
        self.seg_bone = np.array([BONE_SEG.index(n) if n in BONE_SEG else -1 for n in base_names], int)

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

    def fk_batch(
        self,
        root_pos: np.ndarray,
        root_rot: np.ndarray,
        q: np.ndarray,
        height: float,
        bone: np.ndarray | None = None,
    ) -> dict:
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
        sf = np.ones(self.n_seg, float)
        if bone is not None:
            b_arr = np.asarray(bone, float).reshape(-1)
            if len(b_arr) == len(BONE_SEG):
                sf = np.where(self.seg_bone >= 0, b_arr[np.maximum(self.seg_bone, 0)], 1.0)

        R_root = _rotvec_to_mat_batch(root_rot)  # (T, 3, 3)
        for i in range(self.n_seg):
            p = self.seg_parent[i]
            off = self.seg_offset[i] * height
            if p < 0:
                R_cur = R_root.copy()
                O[:, i] = root_pos + np.einsum("tij,j->ti", R_root, off)
            else:
                R_cur = R[:, p].copy()
                O[:, i] = O[:, p] + np.einsum("tij,j->ti", R[:, p], off * sf[p])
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
        kp_scale = sf[self.kp_seg][:, None]
        K = O_kp + np.einsum("tkij,kj->tki", R_kp, self.kp_off * height * kp_scale)

        # Těžiště (lokální posun těžiště se škáluje s délkou kosti `sf`, shodně s `Kin`)
        seg_coms = O + np.einsum("tsij,sj->tsi", R, self.seg_com_local * height * sf[:, None])  # (T, n_seg, 3)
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


__all__ = [
    "KinematicModel",
    "_mat_to_rotvec_batch",
    "_rodrigues_batch",
    "_rotvec_to_mat_batch",
    "_so3_left_update",
]
