"""Real-time animační a záměrový ovladač avatara (`avatar_one.sdk.runtime`).

Spojuje všechny 4 vrstvy `avatar-one` v jedné 90-fps smyčce:
  1. Lokomoce a opora z kanonického `MotionClip/1` (plynulá interpolace + měkký zámek opěrných chodidel).
  2. Horní vrstva záměrů z `AvatarIntent/1` (`avatar-brain` / `cb11`):
     - pohled (`gaze_hint` / `gaze_yaw_rad` / `gaze_pitch_rad`) -> oči + zpožděný řetězec krk/hlava,
     - gesta a polarita (`nod`, `shake`, `shrug`, `tilt`, `open_hands`, `yes`/`no`) -> tlumený aditivní překryv,
     - mimika a řeč (`visemes` + `mood` -> `FaceState` pro `HeadBank/1` a C++ `avatar-one-gui`).
  3. Zpětná vazba `AvatarPerception/1` (`speaking_started` / `speaking_done`, `head_pos_m`, `gaze_dir`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.events import AvatarIntent, AvatarPerception

# Mapování visemů z `cb11.sdk.avatar_bridge` na základní 3D kanály úst (`HeadBank/1`)
VISEME_TO_MOUTH: dict[str, tuple[float, float, float]] = {
    # viseme: (jaw_open, lip_pucker, smile)
    "AA": (0.78, 0.05, 0.10),
    "EE": (0.28, 0.00, 0.65),
    "IH": (0.35, 0.00, 0.35),
    "OH": (0.62, 0.55, 0.00),
    "OO": (0.32, 0.85, 0.00),
    "MBP": (0.00, 0.15, 0.00),
    "FV": (0.12, 0.10, 0.05),
    "L": (0.35, 0.00, 0.10),
    "R": (0.28, 0.30, 0.00),
    "SZ": (0.15, 0.00, 0.25),
    "TD": (0.25, 0.00, 0.10),
    "KG": (0.40, 0.05, 0.05),
    "REST": (0.00, 0.00, 0.00),
}

GAZE_HINT_RAD: dict[str, tuple[float, float]] = {
    "user": (0.0, 0.0),
    "left": (-0.22, 0.0),
    "right": (0.22, 0.0),
    "up_think": (0.12, 0.22),
    "side_recall": (-0.28, 0.06),
    "down_check": (0.0, -0.22),
}


@dataclass
class FaceState:
    """Real-time kanály mimiky pro `HeadBank/1` a C++ `avatar-one-gui` (vše [0..1] nebo rad)."""

    jaw_open: float = 0.0
    lip_pucker: float = 0.0
    smile_l: float = 0.0
    smile_r: float = 0.0
    brow_raise_l: float = 0.0
    brow_raise_r: float = 0.0
    brow_furrow: float = 0.0
    blink: float = 0.0
    gaze_yaw_rad: float = 0.0
    gaze_pitch_rad: float = 0.0
    active_viseme: str = "REST"


@dataclass
class RuntimeFrame:
    """Výstup jednoho kroku `AvatarRuntime.step(dt)` (připraveno pro 90 fps VR / C++ viewport)."""

    t_s: float
    pose: Pose
    face: FaceState
    perception: AvatarPerception
    events: list[AvatarPerception] = field(default_factory=list)


class AvatarRuntime:
    """Real-time řídicí smyčka avatara (tělo + hlava/mimika + mozek `AvatarIntent/1`)."""

    def __init__(
        self,
        template: Template,
        clip: MotionClip | None = None,
        height: float | None = None,
        foot_lock: bool = True,
    ):
        self.t = template
        self.height = float(template.default_height if height is None else height)
        self.lo, self.hi = template.rom
        self.dix = {d.name: i for i, d in enumerate(template.dofs)}
        self.clip = clip
        self.t_s = 0.0
        self._clip_t = 0.0
        self.foot_lock = bool(foot_lock)
        self._loco_state = "walk" if (clip is not None and clip.T > 1) else "idle"
        self._foot_anchors: list[np.ndarray | None] = [None, None]
        self._ankle_kix = [
            template.keypoint_index("ankle_l") if "ankle_l" in [k.name for k in template.keypoints] else -1,
            template.keypoint_index("ankle_r") if "ankle_r" in [k.name for k in template.keypoints] else -1,
        ]
        self._leg_dofs = [
            [self.dix[n] for n in (f"hip_flexion_{s}", f"hip_abduction_{s}", f"knee_flexion_{s}") if n in self.dix]
            for s in ("l", "r")
        ]

        # Stav aktivního záměru z mozku
        self._intent: AvatarIntent | None = None
        self._intent_t0 = 0.0
        self._speaking = False

        # Hladké expo-tlumené stavy pro hlavu/oči a mrknutí
        self._head_yaw = 0.0
        self._head_pitch = 0.0
        self._eye_yaw = 0.0
        self._eye_pitch = 0.0
        self._jaw_open = 0.0
        self._lip_pucker = 0.0
        self._smile = 0.0
        self._blink_timer = 0.0
        self._blink_phase = 0.0  # >0 = probíhá mrknutí (0..0.18 s)
        # Stav plynulého přechodu (Motion Blending) mezi klipy
        self._blend_from_pose: Pose | None = None
        self._blend_elapsed: float = 0.0
        self._blend_duration: float = 0.0

    def set_clip(self, clip: MotionClip) -> None:
        self.clip = clip
        self._clip_t = 0.0
        self._blend_from_pose = None
        self._blend_duration = 0.0
        self._foot_anchors = [None, None]
        self._loco_state = "walk" if (clip is not None and clip.T > 1) else "idle"

    def set_state(self, state: str, blend_s: float = 0.35) -> None:
        """Plynulý přechod stavového automatu (`idle` <-> `walk` <-> `gesture`)."""
        st = str(state).lower().strip()
        if st == self._loco_state:
            return
        self._blend_from_pose = self._sample_base_pose()
        self._blend_elapsed = 0.0
        self._blend_duration = max(float(blend_s), 0.0)
        self._loco_state = st
        self._foot_anchors = [None, None]

    def transition_to_clip(self, new_clip: MotionClip, blend_s: float = 0.45) -> None:
        """Plynule přejde z aktuální pózy avatara do pohybu z nového klipu (`blend_s` sekund smoothstep)."""
        self._blend_from_pose = self._sample_base_pose()
        self._blend_elapsed = 0.0
        self._blend_duration = max(float(blend_s), 0.0)
        self.clip = new_clip
        self._clip_t = 0.0
        self._foot_anchors = [None, None]
        self._loco_state = "walk" if (new_clip is not None and new_clip.T > 1) else "idle"

    def apply_intent(self, intent: AvatarIntent) -> None:
        """Přijme nový záměr `AvatarIntent/1` (z `cb11` / NDJSON)."""
        self._intent = intent
        self._intent_t0 = self.t_s
        if intent.mood.get("blink_trigger", 0.0) > 0.5:
            self._blink_phase = 1e-4

    def _sample_base_pose(self) -> Pose:
        if self._loco_state == "idle" or self.clip is None or self.clip.T == 0:
            return Pose.neutral(self.t, self.height)
        c = self.clip
        dur = max((c.T - 1) / max(c.fps, 1.0), 1e-3)
        u = (self._clip_t % dur) * c.fps
        i0 = int(np.floor(u))
        i1 = min(i0 + 1, c.T - 1)
        a = u - i0
        q = (1.0 - a) * c.q[i0] + a * c.q[i1]
        rp = (1.0 - a) * c.root_pos[i0] + a * c.root_pos[i1]
        if i0 == i1:
            rr = c.root_rot[i0].copy()
        else:
            rr = Slerp([0.0, 1.0], Rotation.from_rotvec([c.root_rot[i0], c.root_rot[i1]]))([a])[0].as_rotvec()
        return Pose(rp, rr, q, self.height)

    def _eval_viseme(self, intent: AvatarIntent, elapsed: float) -> tuple[str, float, float, float]:
        vis = intent.visemes
        if not vis:
            # Fallback: pokud mluví bez časové osy visemů, jemný rytmický pohyb čelisti
            if intent.phase == "speaking" and elapsed < 2.5:
                jaw = 0.35 * max(0.0, np.sin(2.0 * np.pi * 4.5 * elapsed))
                return "AA", float(jaw), 0.05, 0.10
            return "REST", 0.0, 0.0, 0.0
        # Najít aktivní visem v čase `elapsed`
        cur_v, cur_w = "REST", 0.0
        for item in vis:
            t_item = float(item.get("t", item.get("t_s", 0.0)))
            if t_item <= elapsed:
                cur_v = str(item.get("viseme", "REST")).upper()
                cur_w = float(item.get("weight", 1.0))
            else:
                break
        # Pokud jsme za koncem fráze, zavřít ústa
        t_end = float(intent.mood.get("phrase_end_t_s", 0.0))
        if t_end <= 0.0 and vis:
            t_end = float(vis[-1].get("t", vis[-1].get("t_s", 0.0))) + 0.18
        if elapsed > t_end:
            return "REST", 0.0, 0.0, 0.0
        j, p, s = VISEME_TO_MOUTH.get(cur_v, (0.2, 0.0, 0.0))
        return cur_v, j * cur_w, p * cur_w, s * cur_w

    def step(self, dt: float = 1.0 / 30.0) -> RuntimeFrame:
        """Posune simulaci o `dt` sekund a vrátí pózu kostry + RT mimiku + `AvatarPerception/1`."""
        dt = max(float(dt), 1e-4)
        self.t_s += dt
        self._clip_t += dt
        pose = self._sample_base_pose()
        if self._blend_from_pose is not None and self._blend_duration > 1e-4:
            self._blend_elapsed += dt
            u = min(1.0, self._blend_elapsed / self._blend_duration)
            w = u * u * (3.0 - 2.0 * u)  # C1 smoothstep
            p0 = self._blend_from_pose
            q_b = (1.0 - w) * p0.q + w * pose.q
            rp_b = (1.0 - w) * p0.root_pos + w * pose.root_pos
            rr_b = Slerp([0.0, 1.0], Rotation.from_rotvec([p0.root_rot, pose.root_rot]))([w])[0].as_rotvec()
            pose = Pose(rp_b, rr_b, q_b, self.height)
            if u >= 1.0:
                self._blend_from_pose = None
                self._blend_duration = 0.0
        q = pose.q.copy()
        events: list[AvatarPerception] = []

        # Výchozí cíle pohledu a mimiky
        tgt_yaw, tgt_pitch = 0.0, 0.0
        brow_l, brow_r, brow_f = 0.0, 0.0, 0.0
        vis_name, tgt_jaw, tgt_puck, tgt_smile = "REST", 0.0, 0.0, 0.0
        active_action = "walk" if (self.clip is not None and self.clip.T > 1) else "idle"
        turn_id = 0
        now_speaking = False

        if self._intent is not None:
            it = self._intent
            turn_id = it.turn_id
            el = max(0.0, self.t_s - self._intent_t0)
            mood = it.mood or {}

            # 1) Pohled očí a hlavy
            gh_y, gh_p = GAZE_HINT_RAD.get(it.gaze_hint, (0.0, 0.0))
            tgt_yaw = float(mood.get("gaze_yaw_rad", gh_y))
            tgt_pitch = float(mood.get("gaze_pitch_rad", gh_p))

            # 2) Řeč a visemy
            vis_name, tgt_jaw, tgt_puck, tgt_smile = self._eval_viseme(it, el)
            now_speaking = (it.phase == "speaking" and (vis_name != "REST" or tgt_jaw > 0.02))
            if "smile" in mood:
                tgt_smile = max(tgt_smile, float(mood["smile"]))
            elif "valence" in mood:
                tgt_smile = max(tgt_smile, max(0.0, float(mood["valence"])) * 0.5)

            # 3) Obočí a QUD doptání
            qud = float(mood.get("qud_question", 0.0))
            brow_l = float(np.clip(mood.get("brow_raise_l", 0.45 * qud), 0.0, 1.0))
            brow_r = float(np.clip(mood.get("brow_raise_r", 0.45 * qud), 0.0, 1.0))
            brow_f = float(np.clip(mood.get("brow_furrow", 0.0), -1.0, 1.0))

            # 4) Aditivní gesta horního těla a hlavy (tlumený sinus, odezní za ~1,2 s)
            gest = it.gesture_hint
            if gest == "none":
                if it.polarity == "yes":
                    gest = "nod"
                elif it.polarity == "no":
                    gest = "shake"
            if el < 1.3 and gest != "none":
                env = float(np.exp(-2.2 * el) * np.sin(2.0 * np.pi * 1.4 * el))
                if gest == "nod" and "atlanto_nod" in self.dix:
                    q[self.dix["atlanto_nod"]] += 0.22 * env
                elif gest == "shake" and "cervical_twist" in self.dix:
                    q[self.dix["cervical_twist"]] += 0.30 * env
                elif gest == "tilt" and "cervical_bend" in self.dix:
                    q[self.dix["cervical_bend"]] += 0.18 * float(np.exp(-1.5 * el))
                elif gest == "shrug":
                    for s in ("l", "r"):
                        k = f"sternoclavicular_elevation_{s}"
                        if k in self.dix:
                            q[self.dix[k]] += 0.20 * max(0.0, env)
                elif gest == "open_hands":
                    for s in ("l", "r"):
                        k = f"shoulder_abduction_{s}"
                        if k in self.dix:
                            q[self.dix[k]] += 0.18 * max(0.0, env)
                active_action = f"gesture:{gest}"

        # Hladký Look-At řetězec: oči rychle (tau=0.04 s), hlava pomaleji (tau=0.14 s)
        a_eye = 1.0 - np.exp(-dt / 0.04)
        a_head = 1.0 - np.exp(-dt / 0.14)
        self._eye_yaw += a_eye * (tgt_yaw - self._eye_yaw)
        self._eye_pitch += a_eye * (tgt_pitch - self._eye_pitch)
        self._head_yaw += a_head * (0.65 * tgt_yaw - self._head_yaw)
        self._head_pitch += a_head * (0.60 * tgt_pitch - self._head_pitch)

        if "cervical_twist" in self.dix:
            q[self.dix["cervical_twist"]] += self._head_yaw
        if "cervical_flexion" in self.dix:
            q[self.dix["cervical_flexion"]] -= 0.5 * self._head_pitch
        if "atlanto_nod" in self.dix:
            q[self.dix["atlanto_nod"]] -= 0.5 * self._head_pitch

        # Hladké ústa (tau=0.045 s)
        a_m = 1.0 - np.exp(-dt / 0.045)
        self._jaw_open += a_m * (tgt_jaw - self._jaw_open)
        self._lip_pucker += a_m * (tgt_puck - self._lip_pucker)
        self._smile += a_m * (tgt_smile - self._smile)

        # Přirozené mrkání (perioda ~3,6 s, hladká C2 křivka 0,18 s)
        self._blink_timer += dt
        if self._blink_phase <= 0.0 and self._blink_timer >= 3.6:
            self._blink_timer = 0.0
            self._blink_phase = 1e-4
        blink_val = 0.0
        if self._blink_phase > 0.0:
            self._blink_phase += dt
            if self._blink_phase >= 0.18:
                self._blink_phase = 0.0
            else:
                u = self._blink_phase / 0.18
                blink_val = float(np.sin(np.pi * u) ** 2)

        q = np.clip(q, self.lo, self.hi)
        pose_out = Pose(pose.root_pos, pose.root_rot, q, self.height)

        # Real-time IK Foot-Locking proti prokluzu opěrného chodidla (damped Gauss-Newton, 2 iterace)
        if self.foot_lock and self.clip is not None and self.clip.contact_feet is not None and self.clip.T > 0:
            dur = max((self.clip.T - 1) / max(self.clip.fps, 1.0), 1e-3)
            ci = min(int(round(((self._clip_t % dur) * self.clip.fps))), self.clip.T - 1)
            cf = self.clip.contact_feet[ci]
            K_cur = keypoint_positions(self.t, pose_out)
            q_ik = pose_out.q.copy()
            for side in (0, 1):
                ki = self._ankle_kix[side]
                dofs = self._leg_dofs[side]
                if ki < 0 or not dofs:
                    continue
                if bool(cf[side]):
                    if self._foot_anchors[side] is None:
                        self._foot_anchors[side] = K_cur[ki].copy()
                    else:
                        q_ik = _solve_leg_ik_step(
                            self.t, pose_out.root_pos, pose_out.root_rot, q_ik, self.height,
                            ki, dofs, self._foot_anchors[side], self.lo, self.hi, iters=2,
                        )
                else:
                    self._foot_anchors[side] = None
            pose_out = Pose(pose_out.root_pos, pose_out.root_rot, q_ik, self.height)

        # Zpětná vazba pro mozek (`AvatarPerception/1`)
        K = keypoint_positions(self.t, pose_out)
        head_pos = K[self.t.keypoint_index("head_top")].tolist()
        gaze_dir = [float(np.sin(self._eye_yaw)), float(np.sin(self._eye_pitch)), float(np.cos(self._eye_yaw))]

        if now_speaking and not self._speaking:
            events.append(AvatarPerception(
                ts_s=round(self.t_s, 3), playback_event="speaking_started", turn_id=turn_id,
                root_pos_m=pose_out.root_pos.tolist(), head_pos_m=head_pos, gaze_dir=gaze_dir,
                active_action=active_action, speaking=True,
            ))
        elif not now_speaking and self._speaking:
            events.append(AvatarPerception(
                ts_s=round(self.t_s, 3), playback_event="speaking_done", turn_id=turn_id,
                root_pos_m=pose_out.root_pos.tolist(), head_pos_m=head_pos, gaze_dir=gaze_dir,
                active_action=active_action, speaking=False,
            ))
        self._speaking = now_speaking

        face = FaceState(
            jaw_open=round(float(self._jaw_open), 4),
            lip_pucker=round(float(self._lip_pucker), 4),
            smile_l=round(float(self._smile), 4),
            smile_r=round(float(self._smile), 4),
            brow_raise_l=round(brow_l, 4),
            brow_raise_r=round(brow_r, 4),
            brow_furrow=round(brow_f, 4),
            blink=round(blink_val, 4),
            gaze_yaw_rad=round(float(self._eye_yaw - self._head_yaw), 4),
            gaze_pitch_rad=round(float(self._eye_pitch - self._head_pitch), 4),
            active_viseme=vis_name,
        )
        perc = AvatarPerception(
            ts_s=round(self.t_s, 3), turn_id=turn_id,
            root_pos_m=pose_out.root_pos.tolist(), head_pos_m=head_pos, gaze_dir=gaze_dir,
            active_action=active_action, speaking=now_speaking,
        )
        return RuntimeFrame(t_s=round(self.t_s, 4), pose=pose_out, face=face, perception=perc, events=events)


def _solve_leg_ik_step(
    template: Template,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    height: float,
    ankle_kix: int,
    leg_dofs: list[int],
    target_pos: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    iters: int = 3,
    damping: float = 0.04,
) -> np.ndarray:
    """Tlumený Gauss-Newton IK krok pro přitažení opěrného kotníku na cílovou kotvu bez prokluzu."""
    q_cur = q.copy()
    eps = 1e-3
    m = len(leg_dofs)
    eye = np.eye(m, dtype=float)
    for _ in range(iters):
        p0 = keypoint_positions(template, Pose(root_pos, root_rot, q_cur, height))[ankle_kix]
        err = target_pos - p0
        if float(np.linalg.norm(err)) < 1e-4:
            break
        J = np.zeros((3, m), dtype=float)
        for j, di in enumerate(leg_dofs):
            q_p = q_cur.copy()
            q_p[di] = np.clip(q_p[di] + eps, lo[di], hi[di])
            dp = q_p[di] - q_cur[di]
            if abs(dp) < 1e-6:
                continue
            p_p = keypoint_positions(template, Pose(root_pos, root_rot, q_p, height))[ankle_kix]
            J[:, j] = (p_p - p0) / dp
        dq = np.linalg.solve(J.T @ J + (damping ** 2) * eye, J.T @ err)
        dq = np.clip(dq, -0.25, 0.25)
        for j, di in enumerate(leg_dofs):
            q_cur[di] = float(np.clip(q_cur[di] + dq[j], lo[di], hi[di]))
    return q_cur


def apply_foot_locking(
    template: Template,
    clip: MotionClip,
    strength: float = 0.9,
    iters: int = 3,
) -> tuple[MotionClip, dict]:
    """Post-pass IK Foot-Locking nad `MotionClip`: odstraní prokluz ukotvených chodidel v `contact_feet`.

    Vrací `(nový_clip, stats)` s `slip_before_mm` a `slip_after_mm`.
    """
    T = clip.T
    if T < 2:
        return clip, {"slip_before_mm": 0.0, "slip_after_mm": 0.0}
    lo, hi = template.rom
    dix = {d.name: i for i, d in enumerate(template.dofs)}
    knames = [k.name for k in template.keypoints]
    ankle_kix = [
        template.keypoint_index("ankle_l") if "ankle_l" in knames else -1,
        template.keypoint_index("ankle_r") if "ankle_r" in knames else -1,
    ]
    leg_dofs = [
        [dix[n] for n in (f"hip_flexion_{s}", f"hip_abduction_{s}", f"knee_flexion_{s}") if n in dix]
        for s in ("l", "r")
    ]
    c_feet = np.asarray(clip.contact_feet, dtype=bool) if clip.contact_feet is not None else np.zeros((T, 2), dtype=bool)
    q_new = clip.q.copy()
    slips_before: list[float] = []
    slips_after: list[float] = []

    for side in (0, 1):
        ki = ankle_kix[side]
        dofs = leg_dofs[side]
        if ki < 0 or not dofs:
            continue
        anchor: np.ndarray | None = None
        for t in range(T):
            p_orig = keypoint_positions(template, Pose(clip.root_pos[t], clip.root_rot[t], clip.q[t], clip.height))[ki]
            if bool(c_feet[t, side]):
                if anchor is None:
                    anchor = p_orig.copy()
                else:
                    slips_before.append(float(np.linalg.norm(p_orig - anchor)))
                    tgt = (1.0 - strength) * p_orig + strength * anchor
                    q_new[t] = _solve_leg_ik_step(
                        template, clip.root_pos[t], clip.root_rot[t], q_new[t], clip.height,
                        ki, dofs, tgt, lo, hi, iters=iters,
                    )
                    p_after = keypoint_positions(template, Pose(clip.root_pos[t], clip.root_rot[t], q_new[t], clip.height))[ki]
                    slips_after.append(float(np.linalg.norm(p_after - anchor)))
            else:
                anchor = None

    out_clip = MotionClip(
        frames=clip.frames.copy(),
        fps=clip.fps,
        q=q_new,
        root_pos=clip.root_pos.copy(),
        root_rot=clip.root_rot.copy(),
        height=clip.height,
        solver=clip.solver,
        contact_feet=clip.contact_feet.copy() if clip.contact_feet is not None else None,
        meta=dict(clip.meta),
    )
    stats = {
        "slip_before_mm": round(1000.0 * float(np.mean(slips_before)), 2) if slips_before else 0.0,
        "slip_after_mm": round(1000.0 * float(np.mean(slips_after)), 2) if slips_after else 0.0,
    }
    return out_clip, stats
