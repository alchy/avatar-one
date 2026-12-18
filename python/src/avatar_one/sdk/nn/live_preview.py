"""Živý průběžný náhled iterací `infer-nn` (`live_iter.png` + `live_iter.json`).

Renderuje 2×2 mřížku 4 reprezentativních klíčových snímků napříč klipem (15 %, 40 %, 65 %, 85 %)
+ živý konvergenční graf (IoU + kp_err) v reálném čase na každou fázi/iteraci
(FitNet raw → Refine Phase 1 → Refine Phase 2 → Kolo 2a → Kolo 2b → Export).
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch


_PHASE_PROGRESS: dict[str, tuple[float, float]] = {
    "fitnet_raw": (0.10, 0.12),
    "balloon_init": (0.12, 0.14),
    "anchor_prop": (0.14, 0.17),
    "refine_1": (0.17, 0.44),
    "refine_2": (0.44, 0.58),
    "lr_disambig": (0.58, 0.62),
    "sil_shape": (0.62, 0.78),
    "sil_pose": (0.78, 0.92),
    "export": (0.92, 0.99),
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
    """Lehký renderér průběžných iterací `infer-nn` (2×2 mřížka + konvergenční graf)."""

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
        min_interval_s: float = 0.20,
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
        self.min_interval_s = float(min_interval_s)
        self._last_write_t = 0.0
        self.seq = 0
        self.first_iou_pct: float | None = None
        self.first_kp_err_px: float | None = None
        self.history_iou: list[float] = []
        self.history_kp: list[float] = []
        self._last_coll_mm: float = 0.0
        self._last_pel_z_m: float = 0.0

        self.key_indices = self._pick_keyframes(masks, n_tiles=4)
        self.key_idx = self.key_indices[len(self.key_indices) // 2]
        self.key_frame = int(self.frames[self.key_idx]) if len(self.frames) > 0 else 0

        # Načíst pozadí vybraných snímků z videa jednou na celý klip
        src_w = max(64.0, float(np.median(self.cx_t)) * 2.0)
        src_h = max(64.0, float(np.median(self.cy_t)) * 2.0)
        raw_frames = self._read_video_frames(video_path, [int(self.frames[i]) for i in self.key_indices])
        for rf in raw_frames.values():
            if rf is not None:
                src_h, src_w = float(rf.shape[0]), float(rf.shape[1])
                break

        if src_h > src_w and len(self.key_indices) >= 3:
            self.grid_cols = len(self.key_indices)
            self.grid_rows = 1
            eff_max_width = max(int(max_width), 880)
        else:
            self.grid_cols = 2 if len(self.key_indices) > 1 else 1
            self.grid_rows = 2 if len(self.key_indices) > 2 else 1
            eff_max_width = int(max_width)

        tile_max_w = max(160, eff_max_width // self.grid_cols)
        scale = min(1.0, float(tile_max_w) / max(src_w, 1.0))
        self.tile_W = max(160, int(round(src_w * scale)))
        self.tile_H = max(100, int(round(src_h * scale)))
        self.scale = float(self.tile_W) / max(src_w, 1.0)
        self.W = self.tile_W * self.grid_cols
        self.H = self.tile_H * self.grid_rows

        from avatar_one.sdk.nn.masks import complete_mask_missing_limbs

        ix = {nm: i for i, nm in enumerate(self.kin.kp_names)}
        self.edges = [(ix[a], ix[b]) for a, b in _SKEL_PAIRS if a in ix and b in ix]

        self.tile_bgs: list[np.ndarray] = []
        self.tile_gt_masks: list[np.ndarray | None] = []
        self.tile_gt_contours: list[list[np.ndarray]] = []
        self.tile_gt_comp_contours: list[list[np.ndarray]] = []
        for idx in self.key_indices:
            fnum = int(self.frames[idx])
            raw_bgr = raw_frames.get(fnum)
            if raw_bgr is not None:
                resized = cv2.resize(raw_bgr, (self.tile_W, self.tile_H), interpolation=cv2.INTER_AREA)
                bg = np.clip(resized.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
            else:
                bg = np.full((self.tile_H, self.tile_W, 3), (24, 28, 36), dtype=np.uint8)
            self.tile_bgs.append(bg)

            gt_m = None
            gt_c: list[np.ndarray] = []
            gt_comp_c: list[np.ndarray] = []
            if masks and fnum in masks:
                m = np.asarray(masks[fnum]) > 0
                if m.any():
                    m_comp = complete_mask_missing_limbs(
                        m, self.kp2d[idx], self.score[idx], ix, scale=float(mask_scale),
                    )
                    m_u8 = (m.astype(np.uint8) * 255)
                    if m_u8.shape[0] != self.tile_H or m_u8.shape[1] != self.tile_W:
                        m_u8 = cv2.resize(m_u8, (self.tile_W, self.tile_H), interpolation=cv2.INTER_NEAREST)
                    cnts, _ = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    gt_c = list(cnts)

                    added = m_comp & (~m)
                    if added.any():
                        mc_u8 = (m_comp.astype(np.uint8) * 255)
                        if mc_u8.shape[0] != self.tile_H or mc_u8.shape[1] != self.tile_W:
                            mc_u8 = cv2.resize(mc_u8, (self.tile_W, self.tile_H), interpolation=cv2.INTER_NEAREST)
                        gt_m = mc_u8 > 0
                        add_u8 = (added.astype(np.uint8) * 255)
                        if add_u8.shape[0] != self.tile_H or add_u8.shape[1] != self.tile_W:
                            add_u8 = cv2.resize(add_u8, (self.tile_W, self.tile_H), interpolation=cv2.INTER_NEAREST)
                        acnts, _ = cv2.findContours(add_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                        gt_comp_c = list(acnts)
                    else:
                        gt_m = m_u8 > 0
            self.tile_gt_masks.append(gt_m)
            self.tile_gt_contours.append(gt_c)
            self.tile_gt_comp_contours.append(gt_comp_c)

    def _pick_keyframes(self, masks: dict[int, np.ndarray] | None, n_tiles: int = 4) -> list[int]:
        T = len(self.frames)
        if T <= 1:
            return [0]
        if T < 4:
            return [T // 2]
        anchors = [0.15, 0.40, 0.65, 0.85][:n_tiles]
        chosen: list[int] = []
        used: set[int] = set()
        win = max(1, T // 10)
        for frac in anchors:
            center = int(round(frac * (T - 1)))
            lo = max(0, center - win)
            hi = min(T - 1, center + win)
            best_i = center
            best_sc = -1e9
            for i in range(lo, hi + 1):
                if i in used:
                    continue
                vis = float((self.score[i] > 0.3).sum())
                has_m = bool(masks and int(self.frames[i]) in masks and np.asarray(masks[int(self.frames[i])]).any())
                sc = (100.0 if has_m else 0.0) + vis - 0.5 * abs(i - center)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            used.add(best_i)
            chosen.append(best_i)
        return sorted(chosen)

    @staticmethod
    def _read_video_frames(video_path: str | os.PathLike | None, frame_indices: list[int]) -> dict[int, np.ndarray | None]:
        out: dict[int, np.ndarray | None] = {}
        if not video_path:
            return out
        vp = pathlib.Path(video_path)
        if not vp.is_file():
            return out
        try:
            import cv2

            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                return out
            for fidx in sorted(set(frame_indices)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(fidx)))
                ok, bgr = cap.read()
                out[int(fidx)] = bgr if ok and bgr is not None else None
            cap.release()
        except Exception:
            pass
        return out

    def _draw_sparkline(self, width: int, height: int) -> np.ndarray:
        """Spodní panel s živou křivkou IoU (zelená) a kp_err (oranžová)."""
        import cv2

        panel = np.full((height, width, 3), (18, 22, 30), dtype=np.uint8)
        cv2.line(panel, (0, 0), (width - 1, 0), (50, 58, 72), 1)
        pad_x = 10
        pad_y = 6
        gw = max(40, width - 2 * pad_x)
        gh = max(12, height - 2 * pad_y)

        # Mřížka
        cv2.rectangle(panel, (pad_x, pad_y), (pad_x + gw, pad_y + gh), (34, 40, 52), 1)

        n_pts = len(self.history_iou)
        if n_pts >= 2:
            # Zelená křivka IoU (0..100%)
            xs = np.linspace(pad_x + 2, pad_x + gw - 2, n_pts)
            iou_arr = np.clip(np.asarray(self.history_iou, dtype=np.float32), 0.0, 100.0)
            ys_iou = pad_y + gh - 2 - (iou_arr / 100.0) * (gh - 4)
            pts_iou = np.stack([xs, ys_iou], axis=-1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [pts_iou], False, (85, 240, 135), 2, lineType=cv2.LINE_AA)

            # Oranžová křivka kp_err (od 3. bodu ignorujeme extrémní 1. bod z fitnet_raw)
            kp_arr = np.asarray(self.history_kp, dtype=np.float32)
            if len(self.history_kp) >= 3:
                kp_max = max(float(np.max(kp_arr[1:])), 15.0)
            else:
                kp_max = max(float(kp_arr.max()), 20.0)
            ys_kp = pad_y + gh - 2 - np.clip(kp_arr / kp_max, 0.0, 1.0) * (gh - 4)
            pts_kp = np.stack([xs, ys_kp], axis=-1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [pts_kp], False, (55, 165, 255), 1, lineType=cv2.LINE_AA)

        cv2.putText(
            panel,
            f"Convergence ({n_pts} updates): Green=IoU%  Orange=kp_err",
            (pad_x + 6, pad_y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (175, 185, 200),
            1,
            cv2.LINE_AA,
        )
        return panel

    def update(self, ev: dict[str, Any], force: bool = False) -> dict[str, Any]:
        """Vykreslí průběžný stav 2×2 klíčových snímků + konvergenční graf a atomicky uloží PNG + JSON."""
        import cv2
        from avatar_one.sdk.core.dqs_raster import _rasterize_dqs_mesh
        from avatar_one.sdk.fit.physics_geometry import capsule_self_collision_np

        phase = str(ev.get("phase", "Infer"))
        phase_id = str(ev.get("phase_id", "refine_1"))
        step = max(1, int(ev.get("step", 1)))
        total_steps = max(1, int(ev.get("total_steps", 1)))
        loss = float(ev.get("loss", 0.0))

        p0, p1 = _PHASE_PROGRESS.get(phase_id, (0.14, 0.92))
        frac = min(1.0, max(0.0, float(step) / float(total_steps)))
        progress = float(p0 + (p1 - p0) * frac)

        now = time.monotonic()
        is_boundary = (step == 1 or step >= total_steps or phase_id == "fitnet_raw")
        if not force and not is_boundary and (now - self._last_write_t) < self.min_interval_s:
            return {
                "format": "ithaca-live-iter/1",
                "seq": self.seq,
                "clip_label": self.clip_label,
                "phase": phase,
                "phase_id": phase_id,
                "step": step,
                "total_steps": total_steps,
                "progress": round(progress, 4),
                "iou_pct": self.history_iou[-1] if self.history_iou else 0.0,
                "kp_err_px": self.history_kp[-1] if self.history_kp else 0.0,
                "collision_mm": self._last_coll_mm,
                "pel_z_m": self._last_pel_z_m,
                "loss": round(loss, 5),
                "frame_idx": self.key_frame,
                "image_path": str(self.png_path),
                "skipped": True,
            }

        q_arr = np.asarray(ev["q"], dtype=np.float32)
        R_arr = np.asarray(ev["R"], dtype=np.float32)
        pel_arr = np.asarray(ev["pel"], dtype=np.float32)
        bone_arr = np.asarray(
            ev.get("bone", np.ones(len(self.kin.bone_names) if hasattr(self.kin, "bone_names") else 12, np.float32)),
            dtype=np.float32,
        )
        girth_arr = ev.get("girth")

        idxs = self.key_indices
        n_t = len(idxs)
        q_sub = q_arr[idxs] if q_arr.ndim == 2 else np.repeat(q_arr[None], n_t, axis=0)
        R_sub = R_arr[idxs] if R_arr.ndim == 3 else np.repeat(R_arr[None], n_t, axis=0)
        pel_sub = pel_arr[idxs] if pel_arr.ndim == 2 else np.repeat(pel_arr[None], n_t, axis=0)

        dev = self.kin.offset.device
        with torch.no_grad():
            qt = torch.as_tensor(q_sub, dtype=torch.float32, device=dev)
            Rt = torch.as_tensor(R_sub, dtype=torch.float32, device=dev)
            pt = torch.as_tensor(pel_sub, dtype=torch.float32, device=dev)
            bt = torch.as_tensor(bone_arr, dtype=torch.float32, device=dev)[None].expand(n_t, -1)
            Hh = torch.full((n_t,), self.height_m, dtype=torch.float32, device=dev)
            off0 = self.kin.offset[0] * self.height_m
            rp = pt - (Rt @ off0)
            Rw, Pw, sf = self.kin.fk(Rt, rp, qt, Hh, bt)
            kp3_all = self.kin.keypoints(Rw, Pw, sf, Hh).cpu().numpy()

            V_all = None
            if self.mesh is not None:
                from avatar_one.sdk.nn import model as FN

                gt = (
                    torch.as_tensor(np.asarray(girth_arr, dtype=np.float32), dtype=torch.float32, device=dev)[None].expand(n_t, -1)
                    if girth_arr is not None
                    else torch.ones((n_t, len(FN.BODY)), dtype=torch.float32, device=dev)
                )
                try:
                    V_all = self.mesh.vertices(Rt, rp, qt, Hh, bone=bt, girth=gt).cpu().numpy()
                except Exception:
                    V_all = None

        faces_attr = getattr(self.mesh, "T", getattr(self.mesh, "faces", None)) if self.mesh is not None else None
        faces_np = (faces_attr.cpu().numpy() if hasattr(faces_attr, "cpu") else np.asarray(faces_attr)) if faces_attr is not None else None

        grid_img = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        ious: list[float] = []
        kp_errs: list[float] = []

        for ti, k in enumerate(idxs):
            fx = float(self.f_t[k])
            cx = float(self.cx_t[k])
            cy = float(self.cy_t[k])
            kp3 = kp3_all[ti]

            z_c = np.maximum(kp3[:, 2], 0.1)
            uv_src = np.stack([fx * kp3[:, 0] / z_c + cx, fx * kp3[:, 1] / z_c + cy], axis=-1)
            uv_obs = self.kp2d[k]
            w_obs = self.score[k]
            valid_kp = (w_obs > 0.3) & np.isfinite(uv_obs).all(-1)
            if valid_kp.any():
                kp_errs.append(float(np.mean(np.linalg.norm(uv_src[valid_kp] - uv_obs[valid_kp], axis=-1))))

            tile = self.tile_bgs[ti].copy()
            tile_iou = 0.0
            if V_all is not None and faces_np is not None:
                mesh_mask, _, _ = _rasterize_dqs_mesh(
                    V_all[ti], faces_np, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32),
                    fx, fx, cx, cy, self.scale, self.tile_W, self.tile_H,
                )
                mm_bool = mesh_mask > 0
                if mm_bool.any():
                    green_fill = np.array([65.0, 210.0, 105.0], dtype=np.float32)
                    tile[mm_bool] = np.clip(tile[mm_bool].astype(np.float32) * 0.62 + green_fill * 0.38, 0, 255).astype(np.uint8)
                    mcnts, _ = cv2.findContours(mesh_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(tile, mcnts, -1, (85, 250, 130), 2, lineType=cv2.LINE_AA)

                gt_m = self.tile_gt_masks[ti]
                if gt_m is not None:
                    inter = int(np.logical_and(mm_bool, gt_m).sum())
                    union = int(np.logical_or(mm_bool, gt_m).sum())
                    tile_iou = (100.0 * inter / union) if union > 0 else 0.0
                    ious.append(tile_iou)

            if self.tile_gt_comp_contours[ti]:
                cv2.drawContours(tile, self.tile_gt_comp_contours[ti], -1, (255, 225, 155), 1, lineType=cv2.LINE_AA)
            if self.tile_gt_contours[ti]:
                cv2.drawContours(tile, self.tile_gt_contours[ti], -1, (255, 175, 55), 2, lineType=cv2.LINE_AA)

            uv_draw = uv_src * self.scale
            obs_draw = uv_obs * self.scale
            for a, b in self.edges:
                if np.isfinite(uv_draw[a]).all() and np.isfinite(uv_draw[b]).all():
                    pa = (int(round(uv_draw[a, 0])), int(round(uv_draw[a, 1])))
                    pb = (int(round(uv_draw[b, 0])), int(round(uv_draw[b, 1])))
                    cv2.line(tile, pa, pb, (230, 220, 70), 1, lineType=cv2.LINE_AA)
            for j in range(len(uv_draw)):
                if valid_kp[j]:
                    po = (int(round(obs_draw[j, 0])), int(round(obs_draw[j, 1])))
                    cv2.circle(tile, po, 2, (40, 145, 255), -1, lineType=cv2.LINE_AA)

            # Štítek snímku v rohu dlaždice
            lbl = f"fr {int(self.frames[k])}" + (f" · {tile_iou:.0f}%" if tile_iou > 0 else "")
            cv2.rectangle(tile, (4, 4), (4 + max(68, len(lbl) * 7), 20), (16, 20, 28), -1)
            cv2.putText(tile, lbl, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 240), 1, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (self.tile_W - 1, self.tile_H - 1), (42, 48, 60), 1)

            r = ti // self.grid_cols
            c = ti % self.grid_cols
            grid_img[r * self.tile_H:(r + 1) * self.tile_H, c * self.tile_W:(c + 1) * self.tile_W] = tile

        iou_pct = float(np.mean(ious)) if ious else 0.0
        kp_err_px = float(np.mean(kp_errs)) if kp_errs else 0.0
        _, coll_stats = capsule_self_collision_np(kp3_all, self.kin.kp_names, height=self.height_m)
        coll_mm = float(coll_stats.get("max_pen_mm", 0.0))
        pel_z_m = float(np.median(pel_sub[:, 2])) if len(pel_sub) > 0 else 0.0
        self._last_coll_mm = round(coll_mm, 2)
        self._last_pel_z_m = round(pel_z_m, 3)

        if self.first_iou_pct is None and iou_pct > 0.0:
            self.first_iou_pct = iou_pct
        if self.first_kp_err_px is None and kp_err_px > 0.0:
            self.first_kp_err_px = kp_err_px
        self.history_iou.append(round(iou_pct, 2))
        self.history_kp.append(round(kp_err_px, 2))

        # Sestavit výsledný obraz: horní HUD (32px) + mřížka + spodní sparkline (42px)
        hud_h = 32
        spark_h = 42
        hud = np.full((hud_h, self.W, 3), (16, 20, 28), dtype=np.uint8)
        iou_txt = f"IoU {iou_pct:.1f}%"
        if self.first_iou_pct is not None and len(self.history_iou) > 1:
            iou_txt += f" ({iou_pct - self.first_iou_pct:+.1f}%)"
        hud_line = f"{phase} [{step}/{total_steps}] | {iou_txt} | kp {kp_err_px:.1f}px | coll {coll_mm:.0f}mm | z {pel_z_m:.1f}m"
        hud_scale = 0.46 if self.W >= 760 else 0.41
        cv2.putText(hud, hud_line, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (240, 244, 248), 1, cv2.LINE_AA)
        bar_w = int(round((self.W - 20) * progress))
        cv2.rectangle(hud, (10, hud_h - 5), (self.W - 10, hud_h - 2), (55, 62, 74), -1)
        cv2.rectangle(hud, (10, hud_h - 5), (10 + max(2, bar_w), hud_h - 2), (85, 235, 145), -1)

        spark = self._draw_sparkline(self.W, spark_h)
        full_img = np.vstack([hud, grid_img, spark])

        self.seq += 1
        self._last_write_t = now
        _atomic_write_png(self.png_path, full_img)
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
            "collision_mm": round(coll_mm, 2),
            "pel_z_m": round(pel_z_m, 3),
            "loss": round(loss, 5),
            "frame_idx": self.key_frame,
            "image_path": str(self.png_path),
        }
        _atomic_write_json(self.json_path, meta)
        return meta
