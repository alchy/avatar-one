"""Background workflow job runner for the avatar-one presentation web studio."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import uuid

VALID_STEPS: tuple[str, ...] = (
    "extract",
    "fit-motion",
    "infer-nn",
    "motion-metrics",
    "fit-body",
    "bake-body",
    "fit-head",
    "export-glb",
)

_MAX_JOB_HISTORY = 50


@dataclass
class WorkflowJob:
    id: str
    video_path: str
    arrays_path: str
    meta_dir: str
    steps: list[str]
    status: str = "queued"          # queued | running | done | error | cancelled
    current_step: str = ""
    progress: float = 0.0
    detail: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    step_states: dict[str, str] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "video_path": self.video_path, "arrays_path": self.arrays_path,
            "meta_dir": self.meta_dir, "steps": list(self.steps), "status": self.status,
            "current_step": self.current_step, "progress": round(float(self.progress), 3),
            "detail": self.detail, "started_at": round(self.started_at, 2),
            "finished_at": round(self.finished_at, 2) if self.finished_at else None,
            "step_states": dict(self.step_states), "logs": list(self.logs[-80:]),
            "outputs": dict(self.outputs),
        }


def _meta_has_calibrated_head_pose(meta_dir: str) -> bool:
    seg_dir = (pathlib.Path(meta_dir) / "segments") if meta_dir else None
    if seg_dir is None or not seg_dir.is_dir():
        return False
    import numpy as np

    for npz_p in sorted(seg_dir.glob("*.arrays.npz")):
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                if "head_pos_cam" in z.files and "head_rot_cam" in z.files:
                    return True
        except Exception:
            continue
    return False


class JobManager:
    """Single-worker thread-safe job manager for web-triggered SDK pipelines."""

    def __init__(self, repo_root: pathlib.Path):
        self.repo_root = repo_root.resolve()
        self.ed_dir = self.repo_root / "data" / "derived" / "editor"
        self.raw_dir = self.repo_root / "data" / "raw" / "video"
        self.lock = threading.Lock()
        self.jobs: list[WorkflowJob] = []
        self._active_proc: subprocess.Popen | None = None
        self._cancel_flag = False

    def _prune_history_locked(self) -> None:
        if len(self.jobs) <= _MAX_JOB_HISTORY:
            return
        active = [j for j in self.jobs if j.status in ("queued", "running")]
        finished = [j for j in self.jobs if j.status not in ("queued", "running")]
        self.jobs = finished[-max(0, _MAX_JOB_HISTORY - len(active)):] + active

    def list_uploaded_videos(self) -> list[dict]:
        out: list[dict] = []
        if self.raw_dir.is_dir():
            exts = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
            for fp in sorted(self.raw_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if fp.is_file() and not fp.name.startswith(".") and fp.suffix.lower() in exts:
                    st = fp.stat()
                    out.append({
                        "name": fp.name, "stem": fp.stem, "path": str(fp.resolve()),
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2), "mtime": int(st.st_mtime),
                    })
        return out

    @property
    def active_job(self) -> WorkflowJob | None:
        with self.lock:
            return next((j for j in reversed(self.jobs) if j.status in ("queued", "running")), None)

    def snapshot(self) -> dict:
        with self.lock:
            active = next((j for j in reversed(self.jobs) if j.status in ("queued", "running")), None)
            active_dict = active.to_dict() if active else None
            recent = [j.to_dict() for j in reversed(self.jobs[-10:])]
        return {"active": active_dict, "jobs": recent, "uploaded_videos": self.list_uploaded_videos()}

    def cancel_active(self) -> bool:
        with self.lock:
            self._cancel_flag = True
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            except OSError:
                pass
            return True
        return False

    def _is_cancelled(self) -> bool:
        with self.lock:
            return self._cancel_flag

    def start_pipeline(
        self,
        steps: list[str],
        video_path: str = "",
        arrays_path: str = "",
        meta_dir: str = "",
        max_frames: int = 90,
        avatar: str = "",
    ) -> WorkflowJob:
        clean_steps = [s for s in steps if s in VALID_STEPS]
        if not clean_steps:
            raise ValueError(f"Žádný platný krok workflow (povolené: {', '.join(VALID_STEPS)})")
        if not meta_dir and arrays_path:
            ap = pathlib.Path(arrays_path)
            cand_md = ap.parent.parent if ap.parent.name == "segments" else ap.parent
            if cand_md.is_dir():
                meta_dir = str(cand_md)

        arr_steps = ("fit-motion", "infer-nn", "motion-metrics", "fit-body", "bake-body")
        for idx, step in enumerate(clean_steps):
            has_ex = "extract" in clean_steps[:idx]
            if step == "extract" and not video_path:
                raise ValueError("Krok 'extract' vyžaduje vybrané nebo nahrané video.")
            if step in arr_steps and not arrays_path and not has_ex:
                raise ValueError(f"Krok '{step}' vyžaduje extrahovaný klip (arrays_path) — nejdříve spusť 'extract'.")
            if step == "fit-head" and (not meta_dir or not video_path) and not has_ex:
                raise ValueError("Krok 'fit-head' vyžaduje extrahovaný klip (meta_dir a video_path).")

        with self.lock:
            if any(j.status in ("queued", "running") for j in self.jobs):
                raise RuntimeError("Jiná úloha workflow už běží — počkej na dokončení nebo ji zruš.")
            self._cancel_flag = False
            job = WorkflowJob(
                id=uuid.uuid4().hex[:8], video_path=video_path, arrays_path=arrays_path,
                meta_dir=meta_dir, steps=clean_steps, status="running",
                detail="spouštím workflow…", step_states={s: "pending" for s in clean_steps},
            )
            self.jobs.append(job)
            self._prune_history_locked()

        threading.Thread(target=self._run_job, args=(job, int(max_frames), str(avatar)), daemon=True).start()
        return job

    def _append_log(self, job: WorkflowJob, line: str) -> None:
        with self.lock:
            job.logs.append(line.rstrip())
            if len(job.logs) > 200:
                job.logs = job.logs[-200:]

    def _run_step_cmd(self, job: WorkflowJob, step: str, step_idx: int, n_steps: int, cmd: list[str]) -> tuple[int, list[dict]]:
        env = os.environ.copy()
        py_src = str(self.repo_root / "python" / "src")
        env["PYTHONPATH"] = f"{py_src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_src
        env["ITHACA_THREADS"] = env.get("ITHACA_THREADS", "4")
        self._append_log(job, f"$ {' '.join(cmd[2:])}")

        proc = subprocess.Popen(
            cmd, cwd=str(self.repo_root), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        with self.lock:
            self._active_proc = proc

        events: list[dict] = []
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    if isinstance(ev, dict) and ev.get("schema") == "ithaca-job-events/1":
                        events.append(ev)
                        sub_p = float(ev.get("progress") or 0.0)
                        detail = str(ev.get("detail") or "")
                        with self.lock:
                            job.progress = (step_idx + min(max(sub_p, 0.0), 1.0)) / max(n_steps, 1)
                            if detail:
                                job.detail = f"[{step}] {detail}"
                        self._append_log(job, f"[{ev.get('stage', step)}] {detail}")
                        continue
                except ValueError:
                    pass
                self._append_log(job, line)
            rc = proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            with self.lock:
                if self._active_proc is proc:
                    self._active_proc = None
        return rc, events

    def _build_step_cmd(self, job: WorkflowJob, step: str, max_frames: int, avatar: str) -> list[str]:
        base = [sys.executable, "-m", "avatar_one.sdk.workflow"]
        with self.lock:
            v_path, a_path, m_dir = job.video_path, job.arrays_path, job.meta_dir
        safe_av = re.sub(r"[^a-zA-Z0-9_-]", "", avatar or "")
        if step == "extract":
            if not v_path:
                raise ValueError("Krok 'extract' vyžaduje vybrané nebo nahrané video.")
            return base + ["import-video", "--video", v_path, "--extract", "--max-frames", str(max(10, min(max_frames, 300)))]
        if step in ("fit-motion", "infer-nn", "motion-metrics", "fit-body", "bake-body") and not a_path:
            raise ValueError(f"Krok '{step}' vyžaduje extrahovaný klip (arrays_path).")
        if step == "fit-motion":
            return base + ["fit-motion", "--max-iters", "12", "--arrays", a_path, "--in-place"]
        if step == "infer-nn":
            cmd = base + ["infer-nn", "--arrays", a_path, "--refine", "25"]
            return cmd + (["--video", v_path] if v_path else []) + (["--avatar", safe_av] if safe_av else [])
        if step == "motion-metrics":
            cmd = base + ["motion-metrics", "--arrays", a_path, "--out", str(self.ed_dir / "motion_metrics.json")]
            return cmd + (["--video", v_path] if v_path else [])
        if step == "fit-body":
            return base + ["fit-body", "--arrays", a_path]
        if step == "bake-body":
            cmd = base + ["bake-body", "--resolution", "1024", "--views", "12", "--arrays", a_path]
            return cmd + (["--video", v_path] if v_path else [])
        if step == "fit-head":
            if not m_dir or not v_path:
                raise ValueError("Krok 'fit-head' vyžaduje extrahovaný klip (meta_dir a video_path).")
            cmd = base + ["fit-head", "--bake-res", "512", "--max-views", "8", "--out-dir", str(self.ed_dir), "--meta-dir", m_dir, "--video", v_path]
            tpl = self.ed_dir / "head_template.npz"
            return cmd + (["--template-mesh", str(tpl)] if tpl.is_file() else [])
        if step == "export-glb":
            preset = safe_av in ("100", "101", "102", "avatar_100", "avatar_101", "avatar_102")
            stem = pathlib.Path(v_path).stem if v_path else f"avatar_{safe_av or '101'}"
            body_uv = self.ed_dir / "body_texture_uv.png"
            av_arg = str(body_uv) if (body_uv.is_file() and not preset) else (safe_av or "101")
            return base + ["export-glb", "--graft-head", "--out", str(self.ed_dir / "exports" / f"{stem}_grafted.glb"), "--avatar", av_arg]
        raise ValueError(f"Neznámý krok: {step}")

    def _run_job(self, job: WorkflowJob, max_frames: int, avatar: str) -> None:
        n_steps = len(job.steps)
        try:
            for idx, step in enumerate(job.steps):
                if self._is_cancelled():
                    with self.lock:
                        job.status, job.detail, job.finished_at = "cancelled", "zrušeno uživatelem", time.time()
                        self._prune_history_locked()
                    return
                with self.lock:
                    job.current_step, job.step_states[step] = step, "running"
                    job.progress, job.detail, cur_md = idx / max(n_steps, 1), f"spouštím krok {step}…", job.meta_dir

                if step == "fit-head" and not _meta_has_calibrated_head_pose(cur_md):
                    self._append_log(job, "[fit-head] klip má odvozenou pózu hlavy — použije se bezpečný fallback šablony.")

                rc, events = self._run_step_cmd(job, step, idx, n_steps, self._build_step_cmd(job, step, max_frames, avatar))
                if self._is_cancelled():
                    with self.lock:
                        job.step_states[step], job.status = "cancelled", "cancelled"
                        job.detail, job.finished_at = "zrušeno uživatelem", time.time()
                        self._prune_history_locked()
                    return
                if rc != 0:
                    if step == "fit-head" and (n_steps > 1 or not _meta_has_calibrated_head_pose(cur_md)):
                        self._append_log(job, f"[fit-head] fallback po chybě (kód {rc}) — pokračuji s výchozí hlavou.")
                        with self.lock:
                            job.step_states[step] = "done"
                        continue
                    with self.lock:
                        job.step_states[step], job.status = "error", "error"
                        job.detail, job.finished_at = f"krok '{step}' selhal (kód {rc})", time.time()
                        self._prune_history_locked()
                    return

                with self.lock:
                    for ev in events:
                        m = ev.get("metrics") or {}
                        ex = m.get("extracted") if (step == "extract" and isinstance(m.get("extracted"), dict)) else None
                        if ex:
                            if ex.get("arrays_path"):
                                job.arrays_path = job.outputs["arrays_path"] = str(ex["arrays_path"])
                            if ex.get("meta_dir"):
                                job.meta_dir = job.outputs["meta_dir"] = str(ex["meta_dir"])
                        for mk, ok in (("glb_path", "glb_path"), ("render_image", "head_render"), ("preview_file", "preview_file")):
                            if m.get(mk):
                                job.outputs[ok] = str(m[mk])
                    if step == "motion-metrics" and (self.ed_dir / "motion_metrics.json").is_file():
                        job.outputs["motion_metrics"] = str(self.ed_dir / "motion_metrics.json")
                    job.step_states[step] = "done"

            with self.lock:
                job.status, job.current_step, job.progress = "done", "", 1.0
                job.detail, job.finished_at = f"workflow hotov ({n_steps}/{n_steps} kroků)", time.time()
                self._prune_history_locked()
        except Exception as exc:
            self._append_log(job, f"ERROR: {exc}")
            with self.lock:
                if job.current_step:
                    job.step_states[job.current_step] = "error"
                job.status, job.detail, job.finished_at = "error", str(exc), time.time()
                self._prune_history_locked()
