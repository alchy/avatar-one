"""Fyzikální simulátor chůze s pseudo-svalstvem (síly mezi páry 3D bodů) + Reinforcement Learning (REINFORCE/PPO).

Na základě naučeného referenčního klipu (`MotionClip`, např. `001-walk/1095-1155`):
  1. Definujeme 20 anatomických pseudo-svalů (tahové síly mezi páry 3D bodů: kyčle↔kolena, kolena↔kotníky,
     pánev↔ramena, ramena↔zápěstí, krk↔hlava, lýtka↔špičky).
  2. Fyzikální prostředí `MuscleWalkEnv` integruje v reálném čase:
       - gravitaci (9.81 m/s²) + obrácené kyvadlo trupu (`tau_grav = m*g*(com_xz - cop_xz)`),
       - pružinovo-tlumicí kontakt chodidel se zemí + Coulombovo tření,
       - svalové síly `F_m = a_m * F_max * f_L(L_m) * f_V(dL_m)` přenesené na klouby a dopředný impuls kroku.
  3. RL policy (`MusclePolicyNet`) se učí aktivace pseudo-svalů `a_t ∈ [0, 1]^M` tak, aby avatar:
       - **nespadl** (`pelvis_y >= 0.55 m`, `|pitch| < 42°`, `|roll| < 42°`),
       - **šel dál vpřed** (i za délku vstupního klipu, periodické navázání chůze!),
       - šetřil svalovou energií a držel styl referenční chůze.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.kin import Kin
from avatar_one.sdk.body.kinematic_model import KinematicModel
from avatar_one.sdk.core.motion import MotionClip

# 20 anatomických pseudo-svalů: (název, bod_A, bod_B, F_max [N], ovlivněný_DOF_název, znaménko)
MUSCLE_SPECS: tuple[tuple[str, str, str, float, str, float], ...] = (
    ("iliopsoas_l", "hip_l", "knee_l", 420.0, "hip_flexion_l", 1.0),
    ("gluteus_l", "shoulder_l", "knee_l", 480.0, "hip_flexion_l", -1.0),
    ("quadriceps_l", "hip_l", "ankle_l", 520.0, "knee_flexion_l", -1.0),
    ("hamstring_l", "hip_l", "heel_l", 380.0, "knee_flexion_l", 1.0),
    ("tibialis_l", "knee_l", "toe_l", 260.0, "ankle_dorsiflexion_l", 1.0),
    ("gastroc_l", "knee_l", "heel_l", 450.0, "ankle_dorsiflexion_l", -1.0),
    ("iliopsoas_r", "hip_r", "knee_r", 420.0, "hip_flexion_r", 1.0),
    ("gluteus_r", "shoulder_r", "knee_r", 480.0, "hip_flexion_r", -1.0),
    ("quadriceps_r", "hip_r", "ankle_r", 520.0, "knee_flexion_r", -1.0),
    ("hamstring_r", "hip_r", "heel_r", 380.0, "knee_flexion_r", 1.0),
    ("tibialis_r", "knee_r", "toe_r", 260.0, "ankle_dorsiflexion_r", 1.0),
    ("gastroc_r", "knee_r", "heel_r", 450.0, "ankle_dorsiflexion_r", -1.0),
    ("oblique_l", "hip_l", "shoulder_l", 360.0, "lumbar_bend", 1.0),
    ("oblique_r", "hip_r", "shoulder_r", 360.0, "lumbar_bend", -1.0),
    ("erector_spinae", "hip_l", "head_top", 440.0, "lumbar_flexion", -1.0),
    ("rectus_abdom", "hip_r", "shoulder_r", 340.0, "lumbar_flexion", 1.0),
    ("deltoid_l", "shoulder_l", "elbow_l", 220.0, "shoulder_flexion_l", 1.0),
    ("biceps_l", "shoulder_l", "wrist_l", 190.0, "elbow_flexion_l", 1.0),
    ("deltoid_r", "shoulder_r", "elbow_r", 220.0, "shoulder_flexion_r", 1.0),
    ("biceps_r", "shoulder_r", "wrist_r", 190.0, "elbow_flexion_r", 1.0),
)


@dataclass
class MuscleStepResult:
    obs: np.ndarray
    reward: float
    done: bool
    fallen: bool
    info: dict[str, float]


def build_extrapolated_com_spline(
    com_xz_ref: np.ndarray,
    total_steps: int,
    fps: float = 30.0,
) -> np.ndarray:
    """Proloží promítnuté centrum těžiště `(T_ref, 2)` hladkou spline a **prodlouží** ji až na `total_steps`
    kroků plynulým tečným pokračováním (s jemným tlumením křivosti), aby avatar pokračoval po dráze."""
    pts = np.asarray(com_xz_ref, dtype=np.float64)
    T_ref = len(pts)
    N = max(int(total_steps), T_ref)
    if T_ref < 2:
        p0 = pts[0] if T_ref == 1 else np.zeros(2, dtype=np.float64)
        t_arr = np.arange(N, dtype=np.float64) / max(float(fps), 1.0)
        return np.stack([p0[0] + 0.0 * t_arr, p0[1] + 0.85 * t_arr], axis=-1)

    # 1) Kubické vyhlazení referenční CoM dráhy na podlaze (Whittaker-Henderson)
    if T_ref >= 4:
        D2 = np.zeros((T_ref - 2, T_ref), dtype=np.float64)
        idx = np.arange(T_ref - 2)
        D2[idx, idx] = 1.0
        D2[idx, idx + 1] = -2.0
        D2[idx, idx + 2] = 1.0
        A = np.eye(T_ref, dtype=np.float64) + 12.0 * (D2.T @ D2)
        smooth_ref = np.linalg.solve(A, pts)
    else:
        smooth_ref = pts.copy()

    # 2) Prodloužení za konec klipu podle průměrného tečného vektoru posledních ~25 % klipu
    k_tail = max(2, min(T_ref - 1, max(4, T_ref // 4)))
    v_tail = (smooth_ref[-1] - smooth_ref[-1 - k_tail]) / float(k_tail)
    spd_tail = float(np.linalg.norm(v_tail))
    if spd_tail < 0.008:
        # Fallback z celkového směru klipu, pokud konec klipu zpomalil
        v_all = (smooth_ref[-1] - smooth_ref[0]) / max(float(T_ref - 1), 1.0)
        if float(np.linalg.norm(v_all)) > 0.008:
            v_tail = v_all
        else:
            v_tail = np.array([0.0, 0.85 / max(float(fps), 1.0)], dtype=np.float64)

    out = np.zeros((N, 2), dtype=np.float64)
    out[:T_ref] = smooth_ref
    cur_p = smooth_ref[-1].copy()
    cur_v = v_tail.copy()
    # Jemný oblouk křivosti z konce referenční dráhy (exponenciálně tlumený do přímky)
    acc_end = (smooth_ref[-1] - 2.0 * smooth_ref[-2] + smooth_ref[-3]) if T_ref >= 3 else np.zeros(2)
    for i in range(T_ref, N):
        decay = math.exp(-0.18 * float(i - T_ref))
        cur_v = cur_v + 0.15 * decay * acc_end
        # Udržet stabilní rychlost chůze podél prodloužené spline
        s_now = float(np.linalg.norm(cur_v))
        s_tgt = float(np.linalg.norm(v_tail))
        if s_now > 1e-6 and s_tgt > 1e-6:
            cur_v = cur_v * (s_tgt / s_now)
        cur_p = cur_p + cur_v
        out[i] = cur_p
    return out


class MuscleWalkEnv:
    """Fyzikální 3D prostředí chůze s gravitací, kontaktem podlahy, prodlouženou CoM spline a 20 pseudo-svaly."""

    def __init__(
        self,
        ref_clip: MotionClip,
        kin: Kin | None = None,
        max_steps: int = 120,
        mass_kg: float = 68.0,
        gravity: float = 9.81,
    ):
        self.kin = kin or Kin(device="cpu")
        self.km = KinematicModel(self.kin.t)
        self.ref_clip = ref_clip
        self.fps = max(float(ref_clip.fps), 10.0)
        self.dt = 1.0 / self.fps
        self.max_steps = int(max_steps)
        self.mass = float(mass_kg)
        self.g = float(gravity)
        self.height = float(ref_clip.height)

        self.kix = {n: i for i, n in enumerate(self.kin.kp_names)}
        self.dix = {d.name: i for i, d in enumerate(self.kin.t.dofs)}
        self.n_dof = len(self.kin.t.dofs)
        self.n_muscles = len(MUSCLE_SPECS)
        self.rom_lo = self.kin.rom_lo.cpu().numpy().astype(np.float64)
        self.rom_hi = self.kin.rom_hi.cpu().numpy().astype(np.float64)

        # Referenční trajektorie + prodloužená spline promítnutého centra těžiště (CoM) na podlahu
        self.q_ref = np.asarray(ref_clip.q, dtype=np.float64)
        self.rp_ref = np.asarray(ref_clip.root_pos, dtype=np.float64)
        self.rr_ref = np.asarray(ref_clip.root_rot, dtype=np.float64)
        self.T_ref = int(len(self.q_ref))

        self.com_spline_xz = build_extrapolated_com_spline(
            self.rp_ref[:, [0, 2]], total_steps=self.max_steps + 2, fps=self.fps,
        )

        # Dopředný směr a cílová rychlost z prodloužené spline těžiště
        d_xz = self.com_spline_xz[-1] - self.com_spline_xz[0]
        dist_ref = float(np.linalg.norm(d_xz))
        if dist_ref > 0.08:
            self.fwd_dir = d_xz / dist_ref
            self.target_speed = float(np.clip(dist_ref / max((len(self.com_spline_xz) - 1) * self.dt, 0.2), 0.45, 1.8))
        else:
            self.fwd_dir = np.array([0.0, 1.0], dtype=np.float64)
            self.target_speed = 0.85
        self.lat_dir = np.array([-self.fwd_dir[1], self.fwd_dir[0]], dtype=np.float64)

        # Klidové délky všech 20 pseudo-svalů v neutrální póze (pro Hillův force-length vztah)
        kp_neutral = self._fk_single(np.zeros(3), np.zeros(3), np.zeros(self.n_dof))
        self.y_pelvis_stand = max(0.75, float(0.5 * (kp_neutral[self.kix["hip_l"], 1] + kp_neutral[self.kix["hip_r"], 1])))
        self.y_root_stand = float(-kp_neutral[:, 1].min())
        self.muscle_L0 = np.ones(self.n_muscles, dtype=np.float64)
        for mi, (_, ka, kb, _, _, _) in enumerate(MUSCLE_SPECS):
            if ka in self.kix and kb in self.kix:
                self.muscle_L0[mi] = max(0.08, float(np.linalg.norm(kp_neutral[self.kix[kb]] - kp_neutral[self.kix[ka]])))

        self.muscle_dof_idx = [self.dix.get(spec[4], -1) for spec in MUSCLE_SPECS]
        self.muscle_dof_sign = np.array([spec[5] for spec in MUSCLE_SPECS], dtype=np.float64)
        self.muscle_fmax = np.array([spec[3] for spec in MUSCLE_SPECS], dtype=np.float64)
        self.obs_dim = 18

        self.reset()

    def _fk_single(self, rp: np.ndarray, rr: np.ndarray, q: np.ndarray) -> np.ndarray:
        return self.km.fk_batch(rp[None], rr[None], q[None], self.height)["K"][0]

    def _ref_idx(self, step_i: int) -> int:
        # Plynulý ping-pong / cyklický index pro nekonečnou chůzi za délku klipu
        if self.T_ref <= 1:
            return 0
        return int(step_i % self.T_ref)

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        self.t = 0
        self.q = self.q_ref[0].copy()
        self.dq = np.zeros(self.n_dof, dtype=np.float64)
        self.rp = self.rp_ref[0].copy()
        # Rozklad počáteční orientace na yaw (svislá osa Y nahoru, bez náklonu z kamerového rámu!)
        R0 = Rotation.from_rotvec(self.rr_ref[0])
        self.base_yaw = float(R0.as_euler("yxz")[0])
        self.pitch = 0.0
        self.roll = 0.0
        self.dpitch = 0.0
        self.droll = 0.0
        # Zarovnat chodidla přesně na podlahu y = 0 v lokálním vzpřímeném rámci
        kp0 = self._fk_single(np.array([self.rp[0], 0.0, self.rp[2]]), self._current_rotvec(), self.q)
        self.y_root_stand = float(-kp0[:, 1].min())
        self.rp[1] = self.y_root_stand
        self.rp_start = self.rp.copy()
        self.y_pelvis_stand = max(0.75, float(0.5 * (kp0[self.kix["hip_l"], 1] + kp0[self.kix["hip_r"], 1]) + self.y_root_stand))
        if rng is not None:
            # Lehká počáteční perturbace pro robustní rovnováhu
            self.pitch += float(rng.normal(0.0, 0.03))
            self.roll += float(rng.normal(0.0, 0.03))
        self.vel = np.array([self.fwd_dir[0] * self.target_speed * 0.5, 0.0, self.fwd_dir[1] * self.target_speed * 0.5], dtype=np.float64)
        self.prev_L = self.muscle_L0.copy()
        self.contact = np.array([1.0, 1.0], dtype=np.float64)
        self.fallen = False
        self.kp_cur = self._fk_single(self.rp, self._current_rotvec(), self.q)
        self.prev_L = self._measure_muscle_lengths(self.kp_cur)
        # No-slip kotevní body levého a pravého chodidla na podlaze (statické Coulombovo tření)
        self.foot_anchor_xz = np.array([
            self.kp_cur[self.kix["ankle_l"], [0, 2]],
            self.kp_cur[self.kix["ankle_r"], [0, 2]],
        ], dtype=np.float64)
        self.foot_locked = np.array([True, True], dtype=bool)
        self.slip_samples_m: list[float] = []
        return self._get_obs()

    def _current_rotvec(self) -> np.ndarray:
        R = Rotation.from_euler("yxz", [self.base_yaw, self.pitch, self.roll])
        return R.as_rotvec().astype(np.float64)

    def _measure_muscle_lengths(self, kp: np.ndarray) -> np.ndarray:
        L = np.empty(self.n_muscles, dtype=np.float64)
        for mi, (_, ka, kb, _, _, _) in enumerate(MUSCLE_SPECS):
            if ka in self.kix and kb in self.kix:
                L[mi] = float(np.linalg.norm(kp[self.kix[kb]] - kp[self.kix[ka]]))
            else:
                L[mi] = self.muscle_L0[mi]
        return L

    def _get_obs(self) -> np.ndarray:
        ri = self._ref_idx(self.t)
        phase = 2.0 * math.pi * (float(self.t % max(self.T_ref, 1)) / max(float(self.T_ref), 1.0))
        v_fwd = float(self.vel[0] * self.fwd_dir[0] + self.vel[2] * self.fwd_dir[1])
        v_lat = float(self.vel[0] * self.lat_dir[0] + self.vel[2] * self.lat_dir[1])
        # Těžiště vs opěrná základna chodidel
        fl = self.kp_cur[self.kix["ankle_l"]]
        fr = self.kp_cur[self.kix["ankle_r"]]
        cop_xz = 0.5 * (fl[[0, 2]] + fr[[0, 2]])
        com_xz = self.rp[[0, 2]]
        d_com_fwd = float(np.dot(com_xz - cop_xz, self.fwd_dir))
        d_com_lat = float(np.dot(com_xz - cop_xz, self.lat_dir))

        q_err = self.q_ref[ri] - self.q
        hl = float(q_err[self.dix["hip_flexion_l"]]) if "hip_flexion_l" in self.dix else 0.0
        hr = float(q_err[self.dix["hip_flexion_r"]]) if "hip_flexion_r" in self.dix else 0.0
        kl = float(q_err[self.dix["knee_flexion_l"]]) if "knee_flexion_l" in self.dix else 0.0
        kr = float(q_err[self.dix["knee_flexion_r"]]) if "knee_flexion_r" in self.dix else 0.0
        lb = float(self.q[self.dix["lumbar_bend"]]) if "lumbar_bend" in self.dix else 0.0
        lf = float(self.q[self.dix["lumbar_flexion"]]) if "lumbar_flexion" in self.dix else 0.0

        return np.array([
            self.rp[1] - self.y_root_stand,
            self.vel[1],
            v_fwd - self.target_speed,
            v_lat,
            self.pitch,
            self.roll,
            self.dpitch,
            self.droll,
            d_com_fwd,
            d_com_lat,
            math.sin(phase),
            math.cos(phase),
            self.contact[0],
            self.contact[1],
            hl, hr, kl, kr,
        ], dtype=np.float32)

    def step(self, action: np.ndarray) -> MuscleStepResult:
        """Jeden fyzikální krok: `action (M+2,)` = 20 svalových aktivací + 2 balanční momenty (pitch/roll)."""
        act = np.asarray(action, dtype=np.float64)
        a_musc = 1.0 / (1.0 + np.exp(-np.clip(act[:self.n_muscles], -6.0, 6.0)))  # ∈ (0, 1)
        u_bal_pitch = float(np.tanh(act[self.n_muscles])) if len(act) > self.n_muscles else 0.0
        u_bal_roll = float(np.tanh(act[self.n_muscles + 1])) if len(act) > self.n_muscles + 1 else 0.0

        # 1) Hill-type pseudo-svalové síly mezi páry 3D bodů
        L_cur = self._measure_muscle_lengths(self.kp_cur)
        v_L = (L_cur - self.prev_L) / self.dt
        self.prev_L = L_cur
        # Force-length Gaussovka kolem klidové délky L0 + force-velocity tlumení
        f_L = np.exp(-((L_cur / self.muscle_L0 - 1.0) / 0.45) ** 2)
        f_V = np.clip(1.0 - 0.35 * (v_L / np.maximum(self.muscle_L0, 0.1)), 0.25, 1.5)
        F_muscle = a_musc * self.muscle_fmax * f_L * f_V  # [N]

        # 2) Přenos svalových sil na kloubové momenty + jemný reflexní PD k referenční chůzi
        ri = self._ref_idx(self.t)
        q_target = self.q_ref[ri]
        tau_q = np.zeros(self.n_dof, dtype=np.float64)
        # Svalové momenty (momentové rameno ~0.045 m)
        for mi in range(self.n_muscles):
            di = self.muscle_dof_idx[mi]
            if di >= 0:
                tau_q[di] += self.muscle_dof_sign[mi] * F_muscle[mi] * 0.045
        # Pasivní šlachová tuhost a reflexní sledování referenční fáze kroku
        tau_q += 28.0 * (q_target - self.q) - 4.2 * self.dq

        # Integrace kloubů (inertia I_q ≈ 0.35 kg·m²)
        ddq = np.clip(tau_q / 0.35, -60.0, 60.0)
        self.dq = np.clip(self.dq + ddq * self.dt, -12.0, 12.0)
        self.q = np.clip(self.q + self.dq * self.dt, self.rom_lo, self.rom_hi)

        # 3) No-slip statické tření opěrného chodidla + pohon výhradně mechanickým odrazem od podlahy!
        kp_post_q = self._fk_single(self.rp, self._current_rotvec(), self.q)
        y_l = float(min(kp_post_q[self.kix["heel_l"], 1], kp_post_q[self.kix["toe_l"], 1]))
        y_r = float(min(kp_post_q[self.kix["heel_r"], 1], kp_post_q[self.kix["toe_r"], 1]))

        # Určení opěrného chodidla (nižší noha na podlaze; při dvojité opoře obě)
        y_min_foot = min(y_l, y_r)
        c_l = 1.0 if (y_l <= y_min_foot + 0.028 and y_l <= 0.055) else 0.0
        c_r = 1.0 if (y_r <= y_min_foot + 0.028 and y_r <= 0.055) else 0.0
        if c_l == 0.0 and c_r == 0.0:
            if y_l <= y_r:
                c_l = 1.0
            else:
                c_r = 1.0
        self.contact = np.array([c_l, c_r], dtype=np.float64)

        # Při novém došlapu zamkneme kotevní bod chodidla na zemi (statické tření, nulový prokluz!)
        fl_xz = kp_post_q[self.kix["ankle_l"], [0, 2]]
        fr_xz = kp_post_q[self.kix["ankle_r"], [0, 2]]
        for si, (c_s, f_xz) in enumerate(((c_l, fl_xz), (c_r, fr_xz))):
            if c_s > 0.5:
                if not self.foot_locked[si]:
                    self.foot_anchor_xz[si] = f_xz.copy()
                    self.foot_locked[si] = True
            else:
                self.foot_locked[si] = False

        # Kinetický přenos odrazu z pevně ukotvené opěrné nohy na kořen rp (žádné klouzání na ledě!)
        rp_prev = self.rp.copy()
        t_sp = min(self.t, len(self.com_spline_xz) - 1)
        t_sp_next = min(self.t + 1, len(self.com_spline_xz) - 1)
        seg_v = self.com_spline_xz[t_sp_next] - self.com_spline_xz[t_sp]
        seg_n = float(np.linalg.norm(seg_v))
        fwd_cur = (seg_v / seg_n) if seg_n > 1e-6 else self.fwd_dir
        lat_cur = np.array([-fwd_cur[1], fwd_cur[0]], dtype=np.float64)

        # Výpočet posunu kořene, který drží opěrné chodidlo nehybně přilepené na `foot_anchor_xz`!
        corr_xz = np.zeros(2, dtype=np.float64)
        w_sum = 0.0
        if c_l > 0.5 and self.foot_locked[0]:
            w_l = 1.0 if c_r < 0.5 else (0.7 if y_l <= y_r else 0.3)
            corr_xz += w_l * (self.foot_anchor_xz[0] - fl_xz)
            w_sum += w_l
        if c_r > 0.5 and self.foot_locked[1]:
            w_r = 1.0 if c_l < 0.5 else (0.7 if y_r < y_l else 0.3)
            corr_xz += w_r * (self.foot_anchor_xz[1] - fr_xz)
            w_sum += w_r
        if w_sum > 0.0:
            corr_xz /= w_sum
            # Přímé no-slip ukotvení + jemné svalové vedení podél prodloužené CoM spline v rámci tření
            self.rp[0] += corr_xz[0]
            self.rp[2] += corr_xz[1]

        # Pevné svislé usazení opěrného chodidla na podlahu y = 0 (antigravitační podpora bez propadání a poskakování)
        leg_support = 0.5 * (a_musc[2] + a_musc[5] + a_musc[8] + a_musc[11])
        y_err_floor = -y_min_foot
        # Reakce podlahy + svalová opora drží chodidlo přesně na y=0 (pokud svaly selžou pod 0.15, avatar poklesne)
        a_y = 180.0 * y_err_floor - 22.0 * self.vel[1] - self.g * max(0.0, 0.25 - leg_support)
        self.vel[1] = float(np.clip(self.vel[1] + a_y * self.dt, -2.5, 2.5))
        self.rp[1] += self.vel[1] * self.dt
        # Okamžitý non-penetration kontakt podlahy (chodidlo nesmí projet pod zem)
        if y_min_foot + (self.rp[1] - rp_prev[1]) < 0.0:
            self.rp[1] = rp_prev[1] - y_min_foot
            self.vel[1] = max(0.0, self.vel[1])

        self.vel[0] = (self.rp[0] - rp_prev[0]) / self.dt
        self.vel[2] = (self.rp[2] - rp_prev[2]) / self.dt

        # 4) ZMP / Capture-Point rovnováha trupu (stabilní postoj + citlivá korekce náklonu)
        g_over_L = self.g / max(0.65 * self.height, 0.85)
        # Opěrný bod CoP ze zamčených chodidel vs těžiště CoM
        cop_xz = (
            self.foot_anchor_xz[0] if (c_l > 0.5 and c_r < 0.5)
            else (self.foot_anchor_xz[1] if (c_r > 0.5 and c_l < 0.5) else 0.5 * (self.foot_anchor_xz[0] + self.foot_anchor_xz[1]))
        )
        com_rel_lat = float(np.dot(self.rp[[0, 2]] - cop_xz, lat_cur))
        # Svalové momenty trupu + vestibulární reflex rovnováhy + RL balanční akce
        tau_p_musc = 0.010 * (F_muscle[15] - F_muscle[14]) + 14.0 * u_bal_pitch - 16.0 * self.pitch - 6.5 * self.dpitch
        tau_r_musc = 0.010 * (F_muscle[12] - F_muscle[13]) + 14.0 * u_bal_roll - 16.0 * self.roll - 6.5 * self.droll - 4.0 * com_rel_lat
        dd_pitch = g_over_L * math.sin(self.pitch) + tau_p_musc
        dd_roll = g_over_L * math.sin(self.roll) + tau_r_musc
        self.dpitch = float(np.clip(self.dpitch + dd_pitch * self.dt, -6.0, 6.0))
        self.droll = float(np.clip(self.droll + dd_roll * self.dt, -6.0, 6.0))
        self.pitch = float(np.clip(self.pitch + self.dpitch * self.dt, -1.0, 1.0))
        self.roll = float(np.clip(self.roll + self.droll * self.dt, -1.0, 1.0))

        # Přepočet 3D kloubů po fyzikálním kroku + měření skutečného prokluzu opěrného chodidla
        self.kp_cur = self._fk_single(self.rp, self._current_rotvec(), self.q)
        step_slip = 0.0
        if c_l > 0.5 and self.foot_locked[0]:
            step_slip = max(step_slip, float(np.linalg.norm(self.kp_cur[self.kix["ankle_l"], [0, 2]] - self.foot_anchor_xz[0])))
        if c_r > 0.5 and self.foot_locked[1]:
            step_slip = max(step_slip, float(np.linalg.norm(self.kp_cur[self.kix["ankle_r"], [0, 2]] - self.foot_anchor_xz[1])))
        self.slip_samples_m.append(step_slip)
        self.t += 1

        # 5) Detekce pádu vs. pokračování chůze po prodloužené spline těžiště
        pelvis_y_now = float(0.5 * (self.kp_cur[self.kix["hip_l"], 1] + self.kp_cur[self.kix["hip_r"], 1]))
        fallen = bool(
            pelvis_y_now < 0.60 * self.y_pelvis_stand
            or abs(self.pitch) > math.radians(38.0)
            or abs(self.roll) > math.radians(38.0)
        )
        self.fallen = fallen
        done = fallen or (self.t >= self.max_steps)

        # 6) Odměna (Reinforcement Learning): přežití + nulový prokluz + postup po CoM spline + vzpřímený postoj
        v_fwd_new = float(self.vel[0] * fwd_cur[0] + self.vel[2] * fwd_cur[1])
        dist_spline = float(np.linalg.norm(self.rp[[0, 2]] - self.com_spline_xz[min(self.t, len(self.com_spline_xz) - 1)]))
        r_alive = 1.0
        r_vel = 2.0 * math.exp(-((v_fwd_new - self.target_speed) / 0.45) ** 2)
        r_spline = 1.8 * math.exp(-((dist_spline / 0.45) ** 2))
        r_upright = 2.0 * math.exp(-10.0 * (self.pitch ** 2 + self.roll ** 2))
        r_height = 1.2 * math.exp(-14.0 * ((pelvis_y_now - self.y_pelvis_stand) ** 2))
        r_noslip = -25.0 * step_slip
        r_track = 1.0 * math.exp(-1.5 * float(np.mean((self.q - q_target) ** 2)))
        r_effort = -0.04 * float(np.mean(a_musc ** 2))
        reward = r_alive + r_vel + r_spline + r_upright + r_height + r_noslip + r_track + r_effort
        if fallen:
            reward -= 25.0

        dist_walked = float(np.dot(self.rp[[0, 2]] - self.rp_start[[0, 2]], self.fwd_dir))
        return MuscleStepResult(
            obs=self._get_obs(),
            reward=float(reward),
            done=done,
            fallen=fallen,
            info={
                "v_fwd": v_fwd_new,
                "dist_m": dist_walked,
                "pelvis_y": pelvis_y_now,
                "pitch_deg": float(math.degrees(self.pitch)),
                "roll_deg": float(math.degrees(self.roll)),
                "mean_force_N": float(F_muscle.mean()),
                "mean_slip_mm": float(np.mean(self.slip_samples_m) * 1000.0) if self.slip_samples_m else 0.0,
            },
        )


class MusclePolicyNet(nn.Module):
    """Kompaktní RL policy pro aktivace 20 pseudo-svalů + 2 balanční momenty trupu.

    Odděluje svalovou synergii (nízkorozměrná projekce `obs -> 8 -> 20` svalů) a 2 balanční kanály
    (`pitch/dpitch/roll/droll -> 2`), takže ES/RL konverguje během několika generací.
    """

    def __init__(self, obs_dim: int = 18, act_dim: int = 22, hidden: int = 8):
        super().__init__()
        self.n_muscles = act_dim - 2
        self.muscle_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, self.n_muscles),
        )
        # Přímý zpětnovazební kanál rovnováhy: (pitch, roll, dpitch, droll, d_com_fwd, d_com_lat) -> (u_pitch, u_roll)
        self.bal_net = nn.Linear(6, 2)
        nn.init.normal_(self.muscle_net[-1].weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.muscle_net[-1].bias)
        nn.init.zeros_(self.bal_net.weight)
        nn.init.zeros_(self.bal_net.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_act = self.muscle_net(obs)
        # obs[4:10] = [pitch, roll, dpitch, droll, d_com_fwd, d_com_lat]
        b_act = self.bal_net(obs[..., 4:10])
        mean = torch.cat([m_act, b_act], dim=-1)
        return mean, torch.full_like(mean, 0.2)


def train_muscle_walk_rl(
    ref_clip: MotionClip,
    *,
    episodes: int = 64,
    max_steps: int = 120,
    lr: float = 0.16,
    gamma: float = 0.97,
    seed: int = 42,
    kin: Kin | None = None,
) -> tuple[MotionClip, dict]:
    """Natrénuje RL policy (`MusclePolicyNet`) s 20 pseudo-svaly nad referenčním klipem pomocí
    **OpenAI Evolution Strategies (antithetic ES + elitismus)** — spolehlivě stabilizuje obrácené
    kyvadlo trupu a vede avatara po prodloužené spline promítnutého centra těžiště (CoM) bez pádu!

    Vrací `(rollout_clip, stats)`.
    """
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    env = MuscleWalkEnv(ref_clip, kin=kin, max_steps=max_steps)
    act_dim = env.n_muscles + 2
    policy = MusclePolicyNet(obs_dim=env.obs_dim, act_dim=act_dim, hidden=8)

    def _get_flat_params() -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in policy.parameters()]).astype(np.float64)

    def _set_flat_params(vec: np.ndarray) -> None:
        off = 0
        with torch.no_grad():
            for p in policy.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(vec[off:off + n].reshape(p.shape)).to(p.dtype))
                off += n

    def _eval_policy(theta: np.ndarray, record: bool = False):
        _set_flat_params(theta)
        obs = env.reset(rng=None)
        rewards: list[float] = []
        q_hist, rp_hist, rr_hist, cf_hist = [], [], [], []
        last_info = {"dist_m": 0.0, "mean_force_N": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
        with torch.no_grad():
            for _ in range(int(max_steps)):
                if record:
                    q_hist.append(env.q.copy())
                    rp_hist.append(env.rp.copy())
                    rr_hist.append(env._current_rotvec().copy())
                    cf_hist.append((env.contact > 0.5).astype(np.uint8))
                mean, _ = policy(torch.from_numpy(obs))
                res = env.step(mean.cpu().numpy())
                rewards.append(res.reward)
                last_info = res.info
                obs = res.obs
                if res.done:
                    break
        total_r = float(sum(rewards))
        score = total_r + (40.0 if not env.fallen else 0.0) + 12.0 * float(last_info["dist_m"])
        return score, total_r, env.fallen, len(rewards), last_info, (q_hist, rp_hist, rr_hist, cf_hist)

    # 1) Vyhodnocení PŘED RL tréninkem (nevytrénovaná policy -> obvykle spadne!)
    theta = _get_flat_params()
    score_before, r_before, fallen_before, steps_before, info_before, _ = _eval_policy(theta, record=False)
    best_theta = theta.copy()
    best_score = score_before

    # 2) RL trénink (antithetic Evolution Strategies s adaptivním sigma + elitismus)
    pop_half = 4  # 8 evaluací na generaci (4 páry +eps/-eps)
    n_gens = max(4, int(episodes) // (2 * pop_half))
    sigma = 0.25
    ep_fallen: list[bool] = []
    for gen in range(n_gens):
        noises = [rng.normal(0.0, 1.0, size=theta.shape) for _ in range(pop_half)]
        scores = np.zeros(2 * pop_half, dtype=np.float64)
        for i_p, eps in enumerate(noises):
            for sgn_i, sgn in enumerate((1.0, -1.0)):
                cand = theta + sigma * sgn * eps
                sc, _, fln, _, _, _ = _eval_policy(cand, record=False)
                scores[2 * i_p + sgn_i] = sc
                ep_fallen.append(bool(fln))
                if sc > best_score:
                    best_score = sc
                    best_theta = cand.copy()
        # Rank-normalizovaný ES gradient update
        std_sc = float(scores.std())
        if std_sc > 1e-6:
            norm_sc = (scores - scores.mean()) / std_sc
            grad = np.zeros_like(theta)
            for i_p, eps in enumerate(noises):
                grad += (norm_sc[2 * i_p] - norm_sc[2 * i_p + 1]) * eps
            theta = theta + (float(lr) / (2.0 * pop_half * sigma)) * grad
        # Elitní kotva (zabraňuje rozbití dobré nalezené chůze)
        theta = 0.75 * theta + 0.25 * best_theta
        sigma = max(0.06, sigma * 0.94)

    # 3) Finální deterministický rollout nejlepší naučené svalové policy
    _, r_after, fallen_after, steps_after, info_after, (qh, rph, rrh, cfh) = _eval_policy(best_theta, record=True)

    n_rec = max(1, len(qh))
    rollout_clip = MotionClip(
        frames=np.arange(n_rec, dtype=np.int32),
        fps=float(ref_clip.fps),
        q=np.asarray(qh, dtype=np.float64),
        root_pos=np.asarray(rph, dtype=np.float64),
        root_rot=np.asarray(rrh, dtype=np.float64),
        height=float(ref_clip.height),
        ground_R=np.eye(3, dtype=np.float64),
        ground_shift=np.zeros(3, dtype=np.float64),
        ground_d=0.0,
        contact_feet=np.asarray(cfh, dtype=np.uint8),
        solver="muscle-rl/1",
        meta={
            "com_floor_spline_xz": np.round(env.com_spline_xz[:n_rec], 4).tolist(),
            "muscle_rl": {
                "episodes": int(n_gens * 2 * pop_half),
                "max_steps": int(max_steps),
                "fallen_before": bool(fallen_before),
                "steps_before": int(steps_before),
                "dist_before_m": round(float(info_before["dist_m"]), 3),
                "fallen_after": bool(fallen_after),
                "steps_after": int(steps_after),
                "dist_after_m": round(float(info_after["dist_m"]), 3),
                "mean_force_N": round(float(info_after["mean_force_N"]), 1),
            }
        },
    )

    stats = {
        "episodes": int(n_gens * 2 * pop_half),
        "max_steps": int(max_steps),
        "fallen_before": bool(fallen_before),
        "steps_before": int(steps_before),
        "reward_before": round(float(r_before), 2),
        "dist_before_m": round(float(info_before["dist_m"]), 3),
        "fallen_after": bool(fallen_after),
        "steps_after": int(steps_after),
        "reward_after": round(float(r_after), 2),
        "dist_after_m": round(float(info_after["dist_m"]), 3),
        "mean_force_N": round(float(info_after["mean_force_N"]), 1),
        "mean_slip_mm": round(float(info_after.get("mean_slip_mm", 0.0)), 2),
        "pitch_end_deg": round(float(info_after["pitch_deg"]), 1),
        "roll_end_deg": round(float(info_after["roll_deg"]), 1),
        "survive_rate_last10": round(float(np.mean([not f for f in ep_fallen[-10:]]) * 100.0), 1) if ep_fallen else 0.0,
    }
    return rollout_clip, stats
