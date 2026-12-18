"""Živý průběžný náhled iterací `infer-nn` (`live_iter.png` + `live_iter.json`).

Renderuje 1 reprezentativní klíčový snímek na každou reportovanou iteraci/fázi
(FitNet raw → Refine Phase 1 → Refine Phase 2 → Kolo 2a → Kolo 2b) s atomickým
zápisem na disk, aby jej C++ editor `avatar-one-gui` mohl plynule přenačítat.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import numpy as np
import torch


_PHASE_PROGRESS: dict[str, tuple[float, float]] = {
    "fitnet_raw": (0.12, 0.15),
    "refine_1": (0.15, 0.45),
    "refine_2": (0.45, 0.65),
    "sil_shape": (0.65, 0.80),
    "sil_pose": (0.80, 0.95),
}

_SKEL_PAIRS: tuple[tuple[str, str], ...] = (
    ("head_top", "neck"),
    ("neck", "shoulder_l"),
    ("neck", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("shoulder_l", "hip_l"),
    ("shoulder_r", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "heel_l"),
    ("ankle_l", "toe_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "heel_r"),
    ("ankle_r", "toe_r"),
)


def _atomic_write_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_png(path: pathlib.Path, img_bgr: np.ndarray) -> bool:
    import cv2

    tmp = path.with_name(path.stem + ".tmp.png")
    ok = bool(cv2.imwrite(str(tmp), img_bgr))
    if ok:
        os.replace(tmp, path)
    return ok


class LiveIterVisualizer:
    """Lehký renderér průběžných iterací `infer-nn` pro živé sledování v editoru."""

    def __init__(
        self,
        live_dir: str | os.PathLike,
        *,
        clip_label: str,
        frames: np.ndarray,
        kp2d: np.ndarray,
        score: np.ndarray,
        f_t: np.ndarray,
        cx_t: np.ndarray,
        cy_t: np.ndarray,
        kin,
        height_m: float = 1.70,
        video_path: str | os.PathLike | None = None,
        masks: dict[int, np.ndarray] | None = None,
        mask_scale: float = 1.0,
        mesh=None,
        max_width: int = 640,
    ) -> None:
        import cv2

        self.live_dir = pathlib.Path(live_dir)
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.png_path = self.live_dir / "live_iter.png"
        self.json_path = self.live_dir / "live_iter.json"
        self.clip_label = str(clip_label or "clip")
        self.frames = np.asarray(frames, dtype=np.int32)
        self.kp2d = np.asarray(kp2d, dtype=np.float32)
        self.score = np.asarray(score, dtype=np.float32)
        self.f_t = np.asarray(f_t, dtype=np.float32)
        self.cx_t = np.asarray(cx_t, dtype=np.float32)
        self.cy_t = np.asarray(cy_t, dtype=np.float32)
        self.kin = kin
        self.height_m = float(height_m)
        self.mesh = mesh
        self.seq = 0
        self.first_iou_pct: float | None = None
        self.first_kp_err_px: float | None = None
        self.history_iou: list[float] = []
        self.history_kp: list[float] = []

        self.key_idx = self._pick_keyframe(masks)
        self.key_frame = int(self.frames[self.key_idx]) if len(self.frames) > 0 else 0

        # Načíst 1 pozadí z videa (jednou na celý klip)
        src_w = max(64.0, float(np.median(self.cx_t)) * 2.0)
        src_h = max(64.0, float(np.median(self.cy_t)) * 2.0)
        raw_bgr = self._read_video_frame(video_path, self.key_frame)
        if raw_bgr is not None:
            src_h, src_w = float(raw_bgr.shape[0]), float(raw_bgr.shape[1])

        scale = min(1.0, float(max_width) / max(src_w, 1.0))
        self.W = max(160, int(round(src_w * scale)))
        self.H = max(120, int(round(src_h * scale)))
        self.scale = float(self.W) / max(src_w, 1.0)

        if raw_bgr is not None:
            resized = cv2.resize(raw_bgr, (self.W, self.H), interpolation=cv2.INTER_AREA)
            self.base_bg = np.clip(resized.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
        else:
            self.base_bg = np.full((self.H, self.W, 3), (24, 28, 36), dtype=np.uint8)

        # Předpočítat modrou GT konturu masky (včetně děr RETR_CCOMP)
        self.gt_mask: np.ndarray | None = None
        self.gt_contours: list[np.ndarray] = []
        if masks and self.key_frame in masks:
            m = np.asarray(masks[self.key_frame]) > 0
            if m.any():
                m_u8 = (m.astype(np.uint8) * 255)
                if m_u8.shape[0] != self.H or m_u8.shape[1] != self.W:
                    m_u8 = cv2.resize(m_u8, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
                self.gt_mask = m_u8 > 0
                cnts, _ = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                self.gt_contours = list(cnts)

        ix = {nm: i for i, nm in enumerate(self.kin.kp_names)}
        self.edges = [(ix[a], ix[b]) for a, b in _SKEL_PAIRS if a in ix and b in ix]

    def _pick_keyframe(self, masks: dict[int, np.ndarray] | None) -> int:
        T = len(self.frames)
        if T <= 1:
            return 0
        mid = T // 2
        best_i = mid
        best_score = -1.0
        lo = max(0, int(round(T * 0.2)))
        hi = min(T, int(round(T * 0.8)) + 1)
        for i in range(lo, max(lo + 1, hi)):
            vis = float((self.score[i] > 0.3).sum())
            has_m = bool(masks and int(self.frames[i]) in masks and np.asarray(masks[int(self.frames[i])]).any())
            dist_pen = abs(i - mid) / max(float(T), 1.0)
            sc = (100.0 if has_m else 0.0) + vis - 5.0 * dist_pen
            if sc > best_score:
                best_score = sc
                best_i = i
        return best_i

    @staticmethod
    def _read_video_frame(video_path: str | os.PathLike | None, frame_idx: int) -> np.ndarray | None:
        if not video_path:
            return None
        vp = pathlib.Path(video_path)
        if not vp.is_file():
            return None
        try:
            import cv2

            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
            ok, bgr = cap.read()
            cap.release()
            return bgr if ok and bgr is not None else None
        except Exception:
            return None

    def update(self, ev: dict[str, Any]) -> dict[str, Any]:
        """Vykreslí průběžný stav klíčového snímku a atomicky uloží PNG + JSON."""
        import cv2
        from avatar_one.sdk.runtime.preview import _rasterize_dqs_mesh

        phase = str(ev.get("phase", "Infer"))
        phase_id = str(ev.get("phase_id", "refine_1"))
        step = max(1, int(ev.get("step", 1)))
        total_steps = max(1, int(ev.get("total_steps", 1)))
        loss = float(ev.get("loss", 0.0))

        p0, p1 = _PHASE_PROGRESS.get(phase_id, (0.15, 0.95))
        frac = min(1.0, max(0.0, float(step) / float(total_steps)))
        progress = float(p0 + (p1 - p0) * frac)

        k = self.key_idx
        q_arr = np.asarray(ev["q"], dtype=np.float32)
        R_arr = np.asarray(ev["R"], dtype=np.float32)
        pel_arr = np.asarray(ev["pel"], dtype=np.float32)
        bone_arr = np.asarray(ev.get("bone", np.ones(len(self.kin.bone_names) if hasattr(self.kin, "bone_names") else 12, np.float32)), dtype=np.float32)
        girth_arr = ev.get("girth")

        q_k = q_arr[k:k + 1] if q_arr.ndim == 2 else q_arr[None]
        R_k = R_arr[k:k + 1] if R_arr.ndim == 3 else R_arr[None]
        pel_k = pel_arr[k:k + 1] if pel_arr.ndim == 2 else pel_arr[None]

        dev = self.kin.offset.device
        with torch.no_grad():
            qt = torch.as_tensor(q_k, dtype=torch.float32, device=dev)
            Rt = torch.as_tensor(R_k, dtype=torch.float32, device=dev)
            pt = torch.as_tensor(pel_k, dtype=torch.float32, device=dev)
            bt = torch.as_tensor(bone_arr, dtype=torch.float32, device=dev)[None]
            Hh = torch.full((1,), self.height_m, dtype=torch.float32, device=dev)
            off0 = self.kin.offset[0] * self.height_m
            rp = pt - (Rt @ off0)
            Rw, Pw, sf = self.kin.fk(Rt, rp, qt, Hh, bt)
            kp3 = self.kin.keypoints(Rw, Pw, sf, Hh)[0].cpu().numpy()

            V_k = None
            if self.mesh is not None:
                from avatar_one.sdk.nn import model as FN

                gt = (
                    torch.as_tensor(np.asarray(girth_arr, dtype=np.float32), dtype=torch.float32, device=dev)[None]
                    if girth_arr is not None
                    else torch.ones((1, len(FN.BODY)), dtype=torch.float32, device=dev)
                )
                try:
                    V_k = self.mesh.vertices(Rt, rp, qt, Hh, bone=bt, girth=gt)[0].cpu().numpy()
                except Exception:
                    V_k = None

        fx = float(self.f_t[k])
        cx = float(self.cx_t[k])
        cy = float(self.cy_t[k])

        # Projekce 3D klíčových bodů do 2D zdroje a na plátno
        z_c = np.maximum(kp3[:, 2], 0.1)
        uv_src = np.stack([fx * kp3[:, 0] / z_c + cx, fx * kp3[:, 1] / z_c + cy], axis=-1)
        uv_obs = self.kp2d[k]
        w_obs = self.score[k]
        valid_kp = (w_obs > 0.3) & np.isfinite(uv_obs).all(-1)
        kp_err_px = float(np.mean(np.linalg.norm(uv_src[valid_kp] - uv_obs[valid_kp], axis=-1))) if valid_kp.any() else 0.0

        canvas = self.base_bg.copy()
        iou_pct = 0.0

        # Zelená silueta 3D DQS meshe (pokud máme mesh)
        faces_attr = getattr(self.mesh, "T", getattr(self.mesh, "faces", None)) if self.mesh is not None else None
        if V_k is not None and faces_attr is not None:
            faces_np = faces_attr.cpu().numpy() if hasattr(faces_attr, "cpu") else np.asarray(faces_attr)
            mesh_mask, _, _ = _rasterize_dqs_mesh(
                V_k, faces_np, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32),
                fx, fx, cx, cy, self.scale, self.W, self.H,
            )
            mm_bool = mesh_mask > 0
            if mm_bool.any():
                # Průsvitná smaragdová výplň + ostrý zelený obrys (včetně RETR_CCOMP děr)
                green_fill = np.array([65.0, 210.0, 105.0], dtype=np.float32)
                canvas[mm_bool] = np.clip(canvas[mm_bool].astype(np.float32) * 0.62 + green_fill * 0.38, 0, 255).astype(np.uint8)
                mcnts, _ = cv2.findContours(mesh_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, mcnts, -1, (85, 250, 130), 2, lineType=cv2.LINE_AA)

            if self.gt_mask is not None:
                inter = int(np.logical_and(mm_bool, self.gt_mask).sum())
                union = int(np.logical_or(mm_bool, self.gt_mask).sum())
                iou_pct = (100.0 * inter / union) if union > 0 else 0.0

        # Modrá pravdivá kontura masky videa
        if self.gt_contours:
            cv2.drawContours(canvas, self.gt_contours, -1, (255, 175, 55), 2, lineType=cv2.LINE_AA)

        # 2D kostra z aktuální iterace (tyrkysová) + pozorované 2D detekce (oranžové body)
        uv_draw = uv_src * self.scale
        obs_draw = uv_obs * self.scale
        for a, b in self.edges:
            if np.isfinite(uv_draw[a]).all() and np.isfinite(uv_draw[b]).all():
                pa = (int(round(uv_draw[a, 0])), int(round(uv_draw[a, 1])))
                pb = (int(round(uv_draw[b, 0])), int(round(uv_draw[b, 1])))
                cv2.line(canvas, pa, pb, (230, 220, 70), 2, lineType=cv2.LINE_AA)
        for j in range(len(uv_draw)):
            if valid_kp[j]:
                po = (int(round(obs_draw[j, 0])), int(round(obs_draw[j, 1])))
                cv2.circle(canvas, po, 3, (40, 145, 255), -1, lineType=cv2.LINE_AA)
            if np.isfinite(uv_draw[j]).all():
                pp = (int(round(uv_draw[j, 0])), int(round(uv_draw[j, 1])))
                cv2.circle(canvas, pp, 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        if self.first_iou_pct is None and iou_pct > 0.0:
            self.first_iou_pct = iou_pct
        if self.first_kp_err_px is None and kp_err_px > 0.0:
            self.first_kp_err_px = kp_err_px
        self.history_iou.append(round(iou_pct, 2))
        self.history_kp.append(round(kp_err_px, 2))

        # Kompaktní HUD lišta v horní části snímku
        hud_h = 34
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.W, hud_h), (16, 20, 28), -1)
        canvas = cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0)
        iou_txt = f"IoU {iou_pct:.1f}%"
        if self.first_iou_pct is not None and len(self.history_iou) > 1:
            d_iou = iou_pct - self.first_iou_pct
            iou_txt += f" ({d_iou:+.1f}%)"
        hud_line = f"{phase} [{step}/{total_steps}]  |  {iou_txt}  |  kp {kp_err_px:.1f}px"
        cv2.putText(canvas, hud_line, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        # Spodní tenký progress bar v HUD
        bar_w = int(round((self.W - 20) * progress))
        cv2.rectangle(canvas, (10, hud_h - 5), (self.W - 10, hud_h - 2), (55, 62, 74), -1)
        cv2.rectangle(canvas, (10, hud_h - 5), (10 + max(2, bar_w), hud_h - 2), (85, 235, 145), -1)

        self.seq += 1
        _atomic_write_png(self.png_path, canvas)
        meta = {
            "format": "ithaca-live-iter/1",
            "seq": self.seq,
            "clip_label": self.clip_label,
            "phase": phase,
            "phase_id": phase_id,
            "step": step,
            "total_steps": total_steps,
            "progress": round(progress, 4),
            "iou_pct": round(iou_pct, 2),
            "kp_err_px": round(kp_err_px, 2),
            "loss": round(loss, 5),
            "frame_idx": self.key_frame,
            "image_path": str(self.png_path),
        }
        _atomic_write_json(self.json_path, meta)
        return meta
