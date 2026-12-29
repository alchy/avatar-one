"""Kanonický datový kontrakt `MotionClip` (ithaca-motion-clip/1, společný pro avatar3 a avatar4).

Jednotky: m, rad, s.
Souřadný rámec: rám podlahy (y nahoru, x vlevo, z dopředu při pohledu kamery, podlaha y = 0),
rotace jako rotační vektor (rad), 40 DOF v pořadí kanonické šablony `human-rig.json` (1:1 s `human-ragdoll.json`).
Pořadí 4 kontaktních bodů chodidel (`contact_pts`): [heel_l, toe_l, heel_r, toe_r].
Pořadí 2 chodidel (`contact_feet`): [L, R] (0/1).
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from avatar_one.sdk.contracts import MOTION_CLIP_FORMAT

from .kinematics import Pose, keypoints_batch
from .species import Template

FORMAT = MOTION_CLIP_FORMAT
CONTACT_PTS = ("heel_l", "toe_l", "heel_r", "toe_r")


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


@dataclass
class MotionClip:
    """Kanonický pohybový klip v rámu podlahy."""

    frames: np.ndarray             # (T,) int – indexy snímků zdrojového videa
    fps: float                     # snímková frekvence sekvence
    q: np.ndarray                  # (T, n_dof) float – úhly DOF (rad)
    root_pos: np.ndarray           # (T, 3) float – poloha kořene v rámu podlahy (m)
    root_rot: np.ndarray           # (T, 3) float – orientace kořene v rámu podlahy (rotvec rad)
    height: float = 1.70
    ground_R: np.ndarray = field(default_factory=lambda: np.eye(3))
    ground_shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ground_d: float = 0.0
    contact_pts: np.ndarray | None = None   # (T, 4) uint8 [heel_l, toe_l, heel_r, toe_r]
    contact_feet: np.ndarray | None = None  # (T, 2) uint8 [L, R]
    solver: str = "track"
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(len(self.frames))

    def to_camera_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Převod kořene z rámu podlahy do rámu kamery-světa (inverze `to_ground_frame`)."""
        pc = np.asarray(self.root_pos, float) + self.ground_shift
        pc[:, 1] -= self.ground_d
        pc = pc @ self.ground_R
        rc = (Rotation.from_matrix(self.ground_R.T) * Rotation.from_rotvec(self.root_rot)).as_rotvec()
        return pc, rc

    def has_ground_transform(self) -> bool:
        """True, pokud klip nese netriviální transformaci podlahy (`ground_R`, `ground_shift`, `ground_d`)."""
        return (
            not np.allclose(self.ground_R, np.eye(3), atol=1e-5)
            or not np.allclose(self.ground_shift, 0.0, atol=1e-5)
            or abs(float(self.ground_d)) > 1e-5
        )

    def in_camera_or_world_frame(self, has_world_extrinsics: bool = False) -> "MotionClip":
        """Vrátí `MotionClip` v rámu odpovídajícím extrinzice kamery.

        Pokud kamera nemá plnou světovou extrinziku (`not has_world_extrinsics`) a klip má
        netriviální transformaci podlahy, převede kořen přes `to_camera_frame()` do SDK kamery-světa;
        jinak vrátí `self`.
        """
        if not has_world_extrinsics and self.has_ground_transform():
            pc, rc = self.to_camera_frame()
            return replace(
                self,
                root_pos=pc,
                root_rot=rc,
                ground_R=np.eye(3),
                ground_shift=np.zeros(3),
                ground_d=0.0,
            )
        return self

    def camera_ground_plane(self) -> tuple[np.ndarray, float]:
        """Rovina podlahy (normal, d) v rámu kamery-světa: n·p_c + d = 0."""
        g_n_c = self.ground_R.T @ np.array([0.0, 1.0, 0.0])
        g_d_c = float(self.ground_d) - float(self.ground_shift[1])
        return g_n_c, g_d_c

    def set_from_camera_frame(self, root_pos_cam: np.ndarray, root_rot_cam: np.ndarray, q: np.ndarray) -> None:
        """Nastaví pózy z rámu kamery-světa do rámu podlahy."""
        pg = np.asarray(root_pos_cam, float) @ self.ground_R.T
        pg[:, 1] += self.ground_d
        pg -= self.ground_shift
        rg = (Rotation.from_matrix(self.ground_R) * Rotation.from_rotvec(root_rot_cam)).as_rotvec()
        self.root_pos = pg
        self.root_rot = rg
        self.q = np.asarray(q, float)

    def compute_contacts(self, template: Template, h_thr: float = 0.05, v_thr: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
        """Spočítá kontakty chodidel z 3D poloh v rámu podlahy (y nahoru, podlaha y = 0).

        Vrací `(contact_pts (T, 4), contact_feet (T, 2))` jako uint8 (0/1).
        """
        X = np.concatenate([self.root_pos, self.root_rot, self.q], axis=1)
        K = keypoints_batch(template, X, self.height)
        f_idx = [template.keypoint_index(n) for n in CONTACT_PTS]
        F = K[:, f_idx]  # (T, 4, 3)
        y_min = F[:, :, 1].min(axis=0, keepdims=True)
        h = F[:, :, 1] - y_min
        v = np.zeros((self.T, 4), float)
        if self.T > 1:
            dt = np.maximum(np.diff(self.frames).astype(float), 1.0) / max(self.fps, 1.0)
            dv = np.linalg.norm(np.diff(F, axis=0), axis=2) / dt[:, None]
            v[1:-1] = np.minimum(dv[:-1], dv[1:])
            v[0], v[-1] = dv[0], dv[-1]
        c_pts = ((h < h_thr) & (v < v_thr)).astype(np.uint8)
        c_feet = np.stack([c_pts[:, 0] | c_pts[:, 1], c_pts[:, 2] | c_pts[:, 3]], axis=1).astype(np.uint8)
        self.contact_pts = c_pts
        self.contact_feet = c_feet
        return c_pts, c_feet

    @classmethod
    def from_clip_npz(cls, npz_path: pathlib.Path | str, prefer_fit: bool = False) -> "MotionClip":
        """Načte klip z `_cache/<hash>/clips/<start>-<end>.npz` nebo `segments/<start>-<end>.arrays.npz`."""
        with np.load(npz_path, allow_pickle=False) as d:
            files = set(d.files)
            use_fit = prefer_fit and "q_fit" in files and "root_pos_fit" in files and "root_rot_fit" in files
            if use_fit:
                q = np.asarray(d["q_fit"], float)
            elif "q" in files:
                q = np.asarray(d["q"], float)
            elif "q_track" in files:
                q = np.asarray(d["q_track"], float)
            elif "q_fit" in files:
                q = np.asarray(d["q_fit"], float)
            else:
                if "frames" in files:
                    n_t = int(len(d["frames"]))
                elif "frame" in files:
                    n_t = int(len(d["frame"]))
                elif "kp2d_det" in files:
                    n_t = int(len(d["kp2d_det"]))
                else:
                    raise KeyError(f"Missing 'q'/'q_fit'/'q_track' and frame keys in {npz_path}")
                q = np.zeros((n_t, 40), dtype=float)

            if use_fit:
                rp = np.asarray(d["root_pos_fit"], float)
            elif "root_pos" in files:
                rp = np.asarray(d["root_pos"], float)
            elif "root_pos_fit" in files:
                rp = np.asarray(d["root_pos_fit"], float)
            else:
                rp = np.tile(np.array([0.0, 0.0, 2.8], dtype=float), (len(q), 1))

            if use_fit:
                rr = np.asarray(d["root_rot_fit"], float)
            elif "root_rot" in files:
                rr = np.asarray(d["root_rot"], float)
            elif "root_rot_fit" in files:
                rr = np.asarray(d["root_rot_fit"], float)
            else:
                rr = np.zeros((len(q), 3), dtype=float)

            if "frames" in files:
                fr = np.asarray(d["frames"], int)
            elif "frame" in files:
                fr = np.asarray(d["frame"], int)
            else:
                fr = np.arange(len(q), dtype=int)

            fps = float(np.asarray(d["fps"], float).reshape(-1)[0]) if "fps" in files else 30.0

            height = 1.70
            if "height" in files:
                h_arr = np.asarray(d["height"], float).reshape(-1)
                if len(h_arr) > 0 and np.isfinite(h_arr[0]) and float(h_arr[0]) > 0.3:
                    height = float(h_arr[0])

            if "ground_R" in files:
                Rg = np.asarray(d["ground_R"], float)
            elif "ground_n" in files:
                n = np.asarray(d["ground_n"], float)
                Rg = _align(n / np.maximum(np.linalg.norm(n), 1e-9), np.array([0.0, 1.0, 0.0]))
            else:
                Rg = np.eye(3)
            sh = np.asarray(d["ground_shift"], float).reshape(3) if "ground_shift" in files else np.zeros(3)
            gd = float(np.asarray(d["ground_d"], float).reshape(-1)[0]) if "ground_d" in files else 0.0

            if use_fit:
                solver = str(np.asarray(d["fit_solver"]).reshape(-1)[0]) if "fit_solver" in files else "old_fit"
            elif "solver" in files:
                solver = str(np.asarray(d["solver"]).reshape(-1)[0])
            else:
                solver = "track"

            if use_fit and "contact_pts_fit" in files:
                c_pts = np.asarray(d["contact_pts_fit"], np.uint8)
            elif "contact_pts" in files:
                c_pts = np.asarray(d["contact_pts"], np.uint8)
            else:
                c_pts = None

            if use_fit and "contact_feet_fit" in files:
                c_feet = np.asarray(d["contact_feet_fit"], np.uint8)
            elif "contact_feet" in files:
                c_feet = np.asarray(d["contact_feet"], np.uint8)
            else:
                c_feet = None

        return cls(
            frames=fr,
            fps=fps,
            q=q, root_pos=rp, root_rot=rr,
            height=height,
            ground_R=Rg, ground_shift=sh, ground_d=gd,
            contact_pts=c_pts, contact_feet=c_feet, solver=solver,
        )

    def write_fit_to_clip_npz(self, npz_path: pathlib.Path | str, template: Template | None = None) -> None:
        """Atomicky zapíše fitnuté pózy (`q_fit`, `root_pos_fit`, `root_rot_fit`, kontakty, `fit_solver`)
        zpět do existujícího klipu `.npz` (s interpolací mezer, pokud byl klip podvzorkovaný)."""
        p = pathlib.Path(npz_path)
        with np.load(p, allow_pickle=False) as d:
            clip = {k: d[k] for k in d.files}
        fr_all = np.asarray(clip["frames"], int)
        # Interpolace z `self.frames` na všechny snímky `fr_all`
        if len(self.frames) == len(fr_all) and np.array_equal(self.frames, fr_all):
            qf, pg, rg = self.q, self.root_pos, self.root_rot
        else:
            qf = np.stack([np.interp(fr_all, self.frames, self.q[:, j]) for j in range(self.q.shape[1])], axis=1)
            pg = np.stack([np.interp(fr_all, self.frames, self.root_pos[:, j]) for j in range(3)], axis=1)
            slerp = Slerp(self.frames, Rotation.from_rotvec(self.root_rot))
            rg = slerp(np.clip(fr_all, self.frames[0], self.frames[-1])).as_rotvec()

        clip["q_fit"] = qf.astype(np.float32)
        clip["root_pos_fit"] = pg.astype(np.float32)
        clip["root_rot_fit"] = rg.astype(np.float32)
        clip["fit_solver"] = np.array(self.solver)
        if template is not None:
            full_clip = MotionClip(
                frames=fr_all, fps=float(clip.get("fps", self.fps)),
                q=qf, root_pos=pg, root_rot=rg, height=self.height,
                ground_R=self.ground_R, ground_shift=self.ground_shift, ground_d=self.ground_d,
                solver=self.solver,
            )
            c_pts, c_feet = full_clip.compute_contacts(template)
            clip["contact_pts_fit"] = c_pts
            clip["contact_feet_fit"] = c_feet
            clip["prior_applied"] = np.array(False)

        tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
        np.savez_compressed(tmp, **clip)
        tmp.replace(p)


def load_a4_warm_start(
    nn_npz_path: pathlib.Path | str,
    target_frames: np.ndarray,
    ground_R: np.ndarray,
    ground_shift: np.ndarray,
    ground_d: float,
) -> dict | None:
    """Načte warm-start z `avatar4` (`.nn.npz` dle `sdk_motionclip_v1` / `export_a3.py`).

    Upřednostní `q_ref`, `root_pos_ref`, `root_rot_ref` (výstup z `refine.py`, 0-jump + 3×3 kořen),
    jinak vybere hypotézu dle `vyber` z `(K, T, ...)`. Převede do rámu kamery-světa pro `spacetime.py`.
    """
    p = pathlib.Path(nn_npz_path)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as d:
        files = set(d.files)
        if "frame" not in files:
            return None
        fr_src = np.asarray(d["frame"], int)
        if len(fr_src) < 2:
            return None

        if "q_ref" in files and "root_pos_ref" in files and "root_rot_ref" in files:
            q_src = np.asarray(d["q_ref"], float)
            rp_src = np.asarray(d["root_pos_ref"], float)
            rr_src = np.asarray(d["root_rot_ref"], float)
            source_tag = "a4_refined"
        elif "q" in files and "root_pos" in files and "root_rot" in files:
            q_all = np.asarray(d["q"], float)
            rp_all = np.asarray(d["root_pos"], float)
            rr_all = np.asarray(d["root_rot"], float)
            if q_all.ndim == 3:
                vyb = np.asarray(d["vyber"], int) if "vyber" in files else np.zeros(len(fr_src), int)
                t_idx = np.arange(len(fr_src))
                q_src = q_all[vyb, t_idx]
                rp_src = rp_all[vyb, t_idx]
                rr_src = rr_all[vyb, t_idx]
            else:
                q_src, rp_src, rr_src = q_all, rp_all, rr_all
            source_tag = "a4_viterbi"
        else:
            return None

    # Interpolace na požadované `target_frames`
    tf = np.asarray(target_frames, int)
    q_t = np.stack([np.interp(tf, fr_src, q_src[:, j]) for j in range(q_src.shape[1])], axis=1)
    rp_g = np.stack([np.interp(tf, fr_src, rp_src[:, j]) for j in range(3)], axis=1)
    slerp = Slerp(fr_src, Rotation.from_rotvec(rr_src))
    rr_g = slerp(np.clip(tf, fr_src[0], fr_src[-1])).as_rotvec()

    # Převod z rámu podlahy do rámu kamery-světa
    clip = MotionClip(
        frames=tf, fps=30.0, q=q_t, root_pos=rp_g, root_rot=rr_g,
        ground_R=ground_R, ground_shift=ground_shift, ground_d=ground_d,
    )
    rp_c, rr_c = clip.to_camera_frame()
    return {"root_pos_cam": rp_c, "root_rot_cam": rr_c, "q": q_t, "source": source_tag}
