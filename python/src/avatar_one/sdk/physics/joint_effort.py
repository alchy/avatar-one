"""Clean-room inverse-dynamics joint torque and musculoskeletal effort estimator (L2 `sdk/physics`).

Textbook Newton-Euler biomechanics (Winter, *Biomechanics and Motor Control of Human Movement*):
capsule-volume anatomical mass/inertia distribution, smoothed CoM linear/angular kinematics,
stance vs. aerial GRF distribution, distal-to-proximal joint moments, and regional effort curves.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from avatar_one.sdk.core.kinematics import Pose, _rot_batch, capsules_world
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Segment, Template

REGIONS: tuple[str, ...] = ("legs", "core", "arms", "neck")

_SEGMENT_DENSITY: dict[str, float] = {
    "pelvis": 1.06, "spine_lower": 1.01, "abdomen": 1.01, "spine_upper": 0.94, "thorax": 0.94,
    "neck": 1.06, "head": 1.11, "clavicle": 0.90, "upperarm": 1.07, "forearm": 1.13,
    "hand": 1.16, "thigh": 1.05, "shank": 1.09, "foot": 1.10,
}
# Reference peak isometric joint torque capacities (N*m, 72 kg / 1.70 m adult)
_PEAK_TORQUE_NM: dict[str, float] = {
    "hip": 180.0, "knee": 200.0, "ankle": 125.0, "lumbar": 210.0, "abdomen": 210.0,
    "thoracic": 140.0, "thorax": 140.0, "cervical": 35.0, "neck": 35.0, "atlanto": 18.0,
    "head": 18.0, "sternoclavicular": 65.0, "clavicle": 65.0, "shoulder": 90.0,
    "elbow": 65.0, "wrist": 18.0, "pelvis": 250.0,
}
_REGION_BY_BASE: dict[str, str] = {
    "thigh": "legs", "shank": "legs", "foot": "legs",
    "spine_lower": "core", "spine_upper": "core", "abdomen": "core", "thorax": "core",
    "clavicle": "arms", "upperarm": "arms", "forearm": "arms", "hand": "arms",
    "neck": "neck", "head": "neck",
}


def _base(name: str) -> str:
    return name[:-2] if name.endswith(("_l", "_r")) else name


def _joint_label(seg: Segment) -> str:
    return f"{seg.joint}_{seg.name[-1]}" if seg.name.endswith(("_l", "_r")) and not seg.joint.endswith(("_l", "_r")) else seg.joint


def _segment_inertial_properties(template: Template, height: float, body_mass_kg: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute anatomical segment masses (kg) and capsule 3x3 inertia tensors from `capsules_world`."""
    n = len(template.segments)
    vols, lengths, radii = np.zeros(n), np.zeros(n), np.zeros(n)
    axes = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    for seg_i, a_w, b_w, r_w in capsules_world(template, Pose.neutral(template, height=height), bodies=False):
        dv = b_w - a_w
        length = float(np.linalg.norm(dv))
        vols[seg_i] += np.pi * (r_w ** 2) * length + (4.0 / 3.0) * np.pi * (r_w ** 3)
        lengths[seg_i], radii[seg_i] = max(lengths[seg_i], length), max(radii[seg_i], float(r_w))
        if length > 1e-8:
            axes[seg_i] = dv / length
    raw_w = np.array([vols[i] * _SEGMENT_DENSITY.get(_base(s.name), 1.0) for i, s in enumerate(template.segments)])
    if float(raw_w.sum()) <= 1e-12:
        raw_w = np.array([max(float(s.mass_frac), 1e-4) for s in template.segments])
    masses = raw_w * (float(body_mass_kg) / float(raw_w.sum()))
    I_local = np.zeros((n, 3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for i in range(n):
        L_i, r_i = max(lengths[i], 0.02), max(radii[i], 0.01)
        I_ax, I_tr = 0.5 * masses[i] * (r_i ** 2), masses[i] * ((L_i ** 2) / 12.0 + (r_i ** 2) / 4.0)
        I_local[i] = I_tr * eye3 + (I_ax - I_tr) * np.outer(axes[i], axes[i])
    return masses, I_local


def _batch_segment_kinematics(template: Template, clip: MotionClip):
    """Vectorized FK returning R_w (T,N,3,3), p_joint (T,N,3), p_com (T,N,3), and foot capsules."""
    T, n, H = clip.T, len(template.segments), float(clip.height)
    rp, rv, q = np.asarray(clip.root_pos, float), np.asarray(clip.root_rot, float), np.asarray(clip.q, float)
    ang = np.linalg.norm(rv, axis=1)
    axis = np.where((ang > 1e-12)[:, None], rv / np.where(ang > 1e-12, ang, 1.0)[:, None], [1.0, 0.0, 0.0])
    K = np.zeros((T, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -axis[:, 2], axis[:, 1], axis[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -axis[:, 0], -axis[:, 1], axis[:, 0]
    R_root = np.eye(3)[None] + np.sin(ang)[:, None, None] * K + (1.0 - np.cos(ang))[:, None, None] * (K @ K)

    R_w, p_j, p_c = np.empty((T, n, 3, 3)), np.empty((T, n, 3)), np.empty((T, n, 3))
    foot_caps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i, s in enumerate(template.segments):
        R_loc = None
        for di in s.dofs:
            Rd = _rot_batch(template.dofs[di].axis, q[:, di])
            R_loc = Rd if R_loc is None else R_loc @ Rd
        if s.parent < 0:
            R_w[:, i] = R_root if R_loc is None else R_root @ R_loc
            p_j[:, i] = rp + R_root @ (s.offset * H)
        else:
            Rp = R_w[:, s.parent]
            p_j[:, i] = p_j[:, s.parent] + Rp @ (s.offset * H)
            R_w[:, i] = Rp if R_loc is None else Rp @ R_loc
        if s.capsule is not None:
            a, b, _ = s.capsule
            p_c[:, i] = p_j[:, i] + R_w[:, i] @ ((a + (b - a) * s.com_frac) * H)
            if _base(s.name) == "foot":
                foot_caps[i] = (p_j[:, i] + R_w[:, i] @ (a * H), p_j[:, i] + R_w[:, i] @ (b * H))
        else:
            p_c[:, i] = p_j[:, i]
    return R_w, p_j, p_c, foot_caps


def _smooth(x: np.ndarray) -> np.ndarray:
    T = x.shape[0]
    if T >= 5:
        return savgol_filter(x, window_length=min(7, T if T % 2 == 1 else T - 1), polyorder=2, axis=0)
    if T >= 3:
        out = x.copy()
        out[1:-1] = 0.25 * x[:-2] + 0.50 * x[1:-1] + 0.25 * x[2:]
        return out
    return x


def _linear_and_angular_kinematics(p_c: np.ndarray, R_w: np.ndarray, dt: float):
    """Smoothed CoM linear acceleration `a_c` and world angular velocity/acceleration."""
    T, n = p_c.shape[:2]
    if T < 2:
        return np.zeros_like(p_c), np.zeros((T, n, 3)), np.zeros((T, n, 3))
    ps = _smooth(p_c)
    a_c = np.zeros_like(p_c) if T == 2 else np.gradient(np.gradient(ps, dt, axis=0, edge_order=2), dt, axis=0, edge_order=2)
    R_rel = np.einsum("tnij,tnkj->tnik", R_w[1:], R_w[:-1])
    ang = np.arccos(np.clip(0.5 * (R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0), -1.0, 1.0))
    vee = np.stack([R_rel[..., 2, 1] - R_rel[..., 1, 2], R_rel[..., 0, 2] - R_rel[..., 2, 0], R_rel[..., 1, 0] - R_rel[..., 0, 1]], axis=-1)
    w_step = (np.where(ang > 1e-5, ang / np.maximum(2.0 * np.sin(ang), 1e-9), 0.5)[..., None] * vee) / dt
    omega = np.zeros((T, n, 3))
    omega[:-1], omega[-1] = w_step, w_step[-1]
    if T >= 3:
        omega[1:-1] = 0.5 * (w_step[:-1] + w_step[1:])
        omega = _smooth(omega)
        return a_c, omega, np.gradient(omega, dt, axis=0, edge_order=2)
    return a_c, omega, np.zeros_like(omega)


def _compute_grf(clip: MotionClip, p_c: np.ndarray, a_c: np.ndarray, masses: np.ndarray,
                 foot_ids: list[int], foot_caps: dict, gravity_m_s2: float):
    """Distribute whole-body GRF across grounded support feet (zero in aerial flight) with CoP projection."""
    T, n = p_c.shape[:2]
    g_vec = np.array([0.0, -float(gravity_m_s2), 0.0])
    F_tot = np.einsum("n,tni->ti", masses, a_c - g_vec[None, None, :])
    M = max(float(masses.sum()), 1e-8)
    com_all, a_com_y = np.einsum("n,tni->ti", masses, p_c) / M, np.einsum("n,tn->t", masses, a_c[:, :, 1]) / M
    F_ext, p_ext, stance_w = np.zeros((T, n, 3)), p_c.copy(), np.zeros((T, 2))
    if len(foot_ids) != 2:
        return F_ext, p_ext, stance_w
    fl, fr = foot_ids
    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        c_l, c_r = np.asarray(clip.contact_feet[:, 0], bool), np.asarray(clip.contact_feet[:, 1], bool)
    else:
        yl = np.minimum(foot_caps[fl][0][:, 1], foot_caps[fl][1][:, 1]) if fl in foot_caps else p_c[:, fl, 1]
        yr = np.minimum(foot_caps[fr][0][:, 1], foot_caps[fr][1][:, 1]) if fr in foot_caps else p_c[:, fr, 1]
        y_fl = float(min(yl.min(), yr.min()))
        aerial = ((yl - y_fl > 0.08) & (yr - y_fl > 0.08)) | (a_com_y < -0.75 * gravity_m_s2)
        c_l, c_r = (~aerial) & ((yl - y_fl <= 0.06) | (yl <= yr + 0.02)), (~aerial) & ((yr - y_fl <= 0.06) | (yr <= yl + 0.02))

    dl = np.linalg.norm(com_all[:, [0, 2]] - p_c[:, fl, [0, 2]], axis=-1)
    dr = np.linalg.norm(com_all[:, [0, 2]] - p_c[:, fr, [0, 2]], axis=-1)
    wl_dbl, loaded = np.clip((dr + 1e-3) / (dl + dr + 2e-3), 0.05, 0.95), F_tot[:, 1] > 1e-4
    w_l = np.where(loaded, np.where(c_l & c_r, wl_dbl, np.where(c_l, 1.0, 0.0)), 0.0)
    w_r = np.where(loaded, np.where(c_l & c_r, 1.0 - wl_dbl, np.where(c_r, 1.0, 0.0)), 0.0)
    stance_w[:, 0], stance_w[:, 1] = w_l, w_r
    F_g = F_tot.copy()
    F_g[:, 1] = np.maximum(F_g[:, 1], 0.0)
    for fi, w_f in ((fl, w_l), (fr, w_r)):
        F_ext[:, fi] = F_g * w_f[:, None]
        if fi in foot_caps:
            a_w, b_w = foot_caps[fi]
            ab_xz = b_w[:, [0, 2]] - a_w[:, [0, 2]]
            s_proj = np.clip(np.sum((com_all[:, [0, 2]] - a_w[:, [0, 2]]) * ab_xz, axis=-1)
                             / np.maximum(np.sum(ab_xz * ab_xz, axis=-1), 1e-8), 0.0, 1.0)
            p_ext[:, fi] = a_w + s_proj[:, None] * (b_w - a_w)
    return F_ext, p_ext, stance_w


def compute_clip_joint_effort(
    template: Template, clip: MotionClip, *, body_mass_kg: float = 72.0, gravity_m_s2: float = 9.81
) -> dict:
    """Estimate quasi-dynamic Newton-Euler joint torques (N*m) and normalized regional effort."""
    T, n = clip.T, len(template.segments)
    if T == 0 or n == 0:
        return {
            "joint_torque_nm": np.zeros((T, n), dtype=np.float32),
            "region_effort": {r: np.zeros(T, dtype=np.float32) for r in REGIONS},
            "summary": {"mean_power_w": 0.0, "peak_torque_nm": 0.0, "peak_joint": "none",
                        "region_mean_effort": {r: 0.0 for r in REGIONS}},
        }

    fps = max(float(clip.fps), 1.0)
    step = float(np.median(np.diff(clip.frames))) if T > 1 and np.all(np.diff(clip.frames) > 0) else 1.0
    dt = max(step / fps, 1e-4)
    masses, I_local = _segment_inertial_properties(template, float(clip.height), float(body_mass_kg))
    R_w, p_j, p_c, foot_caps = _batch_segment_kinematics(template, clip)
    a_c, omega, alpha = _linear_and_angular_kinematics(p_c, R_w, dt)

    seg_idx = {s.name: i for i, s in enumerate(template.segments)}
    foot_ids = [seg_idx[k] for k in ("foot_l", "foot_r") if k in seg_idx]
    hip_ids = [seg_idx[k] for k in ("thigh_l", "thigh_r") if k in seg_idx]
    F_ext, p_ext, stance_w = _compute_grf(clip, p_c, a_c, masses, foot_ids, foot_caps, gravity_m_s2)

    children: list[list[int]] = [[] for _ in range(n)]
    for i, s in enumerate(template.segments):
        if s.parent >= 0:
            children[s.parent].append(i)
    g_vec = np.array([0.0, -float(gravity_m_s2), 0.0])
    F_j, tau = np.zeros((T, n, 3)), np.zeros((T, n, 3))
    for i in range(n - 1, -1, -1):
        I_w = np.einsum("tij,jk,tlk->til", R_w[:, i], I_local[i], R_w[:, i])
        rot_dyn = np.einsum("tij,tj->ti", I_w, alpha[:, i]) + np.cross(omega[:, i], np.einsum("tij,tj->ti", I_w, omega[:, i]))
        f_i, t_ch = masses[i] * (a_c[:, i] - g_vec[None, :]) - F_ext[:, i], np.zeros((T, 3))
        for k in children[i]:
            f_i, t_ch = f_i + F_j[:, k], t_ch + tau[:, k] + np.cross(p_j[:, k] - p_c[:, i], F_j[:, k])
        F_j[:, i] = f_i
        tau[:, i] = rot_dyn - np.cross(p_j[:, i] - p_c[:, i], f_i) - np.cross(p_ext[:, i] - p_c[:, i], F_ext[:, i]) + t_ch

    if len(hip_ids) == 2:
        M_res = tau[:, 0].copy()
        tau[:, hip_ids[0]] -= stance_w[:, 0:1] * M_res
        tau[:, hip_ids[1]] -= stance_w[:, 1:2] * M_res
    tau[:, 0] = 0.0

    torque_mag = np.linalg.norm(tau, axis=-1).astype(np.float32)
    actuated = [i for i, s in enumerate(template.segments) if s.parent >= 0 and len(s.dofs) > 0]
    power_t = sum((np.abs(np.einsum("ti,ti->t", tau[:, i], omega[:, i] - omega[:, template.segments[i].parent])) for i in actuated), np.zeros(T))

    scale_cap = max((float(body_mass_kg) / 72.0) * (float(clip.height) / 1.70), 0.2)
    region_effort: dict[str, np.ndarray] = {}
    for reg in REGIONS:
        idxs = [i for i, s in enumerate(template.segments) if _REGION_BY_BASE.get(_base(s.name)) == reg]
        if not idxs:
            region_effort[reg] = np.zeros(T, dtype=np.float32)
            continue
        caps = np.array([_PEAK_TORQUE_NM.get(_base(template.segments[i].joint), 80.0) * scale_cap for i in idxs])
        norm_e = np.clip(torque_mag[:, idxs].astype(np.float64) / caps[None, :], 0.0, 1.0)
        region_effort[reg] = np.clip(0.65 * np.max(norm_e, axis=1) + 0.35 * np.sqrt(np.mean(norm_e * norm_e, axis=1)), 0.0, 1.0).astype(np.float32)

    sub_peak = np.max(torque_mag[:, actuated], axis=0) if actuated else np.zeros(0)
    best = int(np.argmax(sub_peak)) if len(sub_peak) else -1
    peak_torque_nm = float(sub_peak[best]) if best >= 0 else 0.0
    peak_joint = _joint_label(template.segments[actuated[best]]) if best >= 0 else "none"
    return {
        "joint_torque_nm": torque_mag,
        "region_effort": region_effort,
        "summary": {
            "mean_power_w": round(float(np.mean(power_t)), 3),
            "peak_torque_nm": round(peak_torque_nm, 3),
            "peak_joint": peak_joint,
            "region_mean_effort": {r: round(float(np.mean(region_effort[r])), 4) for r in REGIONS},
        },
    }


__all__ = ["REGIONS", "compute_clip_joint_effort"]
