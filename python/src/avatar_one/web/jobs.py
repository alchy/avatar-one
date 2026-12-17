"""Background workflow job runner for the avatar-one presentation web studio.

Executes end-to-end video -> extraction -> motion fit -> body shape -> UV bake ->
head fit -> GLB export steps sequentially in a background thread, streaming live
`ithaca-job-events/1` progress and logs to `/api/jobs`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import uuid

VALID_STEPS: tuple[str, ...] = (
    "extract",
    "fit-motion",
    "fit-body",
    "bake-body",
    "fit-head",
    "export-glb",
)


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
            "id": self.id,
            "video_path": self.video_path,
            "arrays_path": self.arrays_path,
            "meta_dir": self.meta_dir,
            "steps": list(self.steps),
            "status": self.status,
            "current_step": self.current_step,
            "progress": round(float(self.progress), 3),
            "detail": self.detail,
            "started_at": round(self.started_at, 2),
            "finished_at": round(self.finished_at, 2) if self.finished_at else None,
            "step_states": dict(self.step_states),
            "logs": self.logs[-80:],
            "outputs": dict(self.outputs),
        }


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

    def list_uploaded_videos(self) -> list[dict]:
        out: list[dict] = []
        if self.raw_dir.is_dir():
            for fp in sorted(self.raw_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if fp.is_file() and fp.suffix.lower() in (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"):
                    st = fp.stat()
                    out.append({
                        "name": fp.name,
                        "stem": fp.stem,
                        "path": str(fp.resolve()),
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                        "mtime": int(st.st_mtime),
                    })
        return out

    @property
    def active_job(self) -> WorkflowJob | None:
        with self.lock:
            return next((j for j in reversed(self.jobs) if j.status in ("queued", "running")), None)

    def snapshot(self) -> dict:
        with self.lock:
            active = next((j for j in reversed(self.jobs) if j.status in ("queued", "running")), None)
            recent = [j.to_dict() for j in reversed(self.jobs[-10:])]
        return {
            "active": active.to_dict() if active else None,
            "jobs": recent,
            "uploaded_videos": self.list_uploaded_videos(),
        }

    def cancel_active(self) -> bool:
        with self.lock:
            self._cancel_flag = True
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            return True
        return False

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

        for idx, step in enumerate(clean_steps):
            has_extract_before = "extract" in clean_steps[:idx]
            if step == "extract" and not video_path:
                raise ValueError("Krok 'extract' vyžaduje vybrané nebo nahrané video.")
            if step in ("fit-motion", "fit-body", "bake-body") and not arrays_path and not has_extract_before:
                raise ValueError(
                    f"Krok '{step}' vyžaduje extrahovaný klip (arrays_path) — nejdříve spusť 'extract' nebo vyber klip s daty."
                )
            if step == "fit-head" and (not meta_dir or not video_path) and not has_extract_before:
                raise ValueError(
                    "Krok 'fit-head' vyžaduje extrahovaný klip (meta_dir a video_path) — nejdříve spusť 'extract' nebo vyber klip."
                )

        with self.lock:
            if any(j.status in ("queued", "running") for j in self.jobs):
                raise RuntimeError("Jiná úloha workflow už běží — počkej na dokončení nebo ji zruš.")
            self._cancel_flag = False
            job = WorkflowJob(
                id=uuid.uuid4().hex[:8],
                video_path=video_path,
                arrays_path=arrays_path,
                meta_dir=meta_dir,
                steps=clean_steps,
                status="running",
                detail="spouštím workflow…",
                step_states={s: "pending" for s in clean_steps},
            )
            self.jobs.append(job)

        t = threading.Thread(
            target=self._run_job,
            args=(job, int(max_frames), str(avatar)),
            daemon=True,
        )
        t.start()
        return job

    def _append_log(self, job: WorkflowJob, line: str) -> None:
        with self.lock:
            job.logs.append(line.rstrip())
            if len(job.logs) > 200:
                job.logs = job.logs[-200:]

    def _run_step_cmd(self, job: WorkflowJob, step: str, step_idx: int, n_steps: int, cmd: list[str]) -> tuple[int, list[dict]]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.repo_root / "python" / "src")
        env["ITHACA_THREADS"] = env.get("ITHACA_THREADS", "4")
        self._append_log(job, f"$ {' '.join(cmd[2:])}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self.lock:
            self._active_proc = proc

        events: list[dict] = []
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

        rc = proc.wait()
        with self.lock:
            self._active_proc = None
        return rc, events

    def _build_step_cmd(self, job: WorkflowJob, step: str, max_frames: int, avatar: str) -> list[str]:
        py = sys.executable
        base = [py, "-m", "avatar_one.sdk.workflow"]
        if step == "extract":
            if not job.video_path:
                raise ValueError("Krok 'extract' vyžaduje vybrané nebo nahrané video.")
            return base + [
                "import-video", "--video", job.video_path, "--extract",
                "--max-frames", str(max(10, min(max_frames, 300))),
            ]
        if step == "fit-motion":
            if not job.arrays_path:
                raise ValueError("Krok 'fit-motion' vyžaduje extrahovaný klip (arrays_path).")
            return base + ["fit-motion", "--max-iters", "12", "--arrays", job.arrays_path, "--in-place"]
        if step == "fit-body":
            if not job.arrays_path:
                raise ValueError("Krok 'fit-body' vyžaduje extrahovaný klip (arrays_path).")
            return base + ["fit-body", "--arrays", job.arrays_path]
        if step == "bake-body":
            if not job.arrays_path:
                raise ValueError("Krok 'bake-body' vyžaduje extrahovaný klip (arrays_path).")
            cmd = base + ["bake-body", "--resolution", "1024", "--views", "12", "--arrays", job.arrays_path]
            if job.video_path:
                cmd += ["--video", job.video_path]
            return cmd
        if step == "fit-head":
            if not job.meta_dir or not job.video_path:
                raise ValueError("Krok 'fit-head' vyžaduje extrahovaný klip (meta_dir a video_path).")
            cmd = base + [
                "fit-head", "--bake-res", "512", "--max-views", "8",
                "--out-dir", str(self.ed_dir),
                "--meta-dir", job.meta_dir,
                "--video", job.video_path,
            ]
            tpl = self.ed_dir / "head_template.npz"
            if tpl.is_file():
                cmd += ["--template-mesh", str(tpl)]
            return cmd
        if step == "export-glb":
            preset_selected = avatar in ("100", "101", "102", "avatar_100", "avatar_101", "avatar_102")
            stem = pathlib.Path(job.video_path).stem if job.video_path else f"avatar_{avatar or '101'}"
            out_glb = self.ed_dir / "exports" / f"{stem}_grafted.glb"
            cmd = base + ["export-glb", "--graft-head", "--out", str(out_glb)]
            body_uv = self.ed_dir / "body_texture_uv.png"
            if body_uv.is_file() and not preset_selected:
                cmd += ["--avatar", str(body_uv)]
            else:
                cmd += ["--avatar", avatar or "101"]
            return cmd
        raise ValueError(f"Neznámý krok: {step}")

    def _run_job(self, job: WorkflowJob, max_frames: int, avatar: str) -> None:
        n_steps = len(job.steps)
        try:
            for idx, step in enumerate(job.steps):
                if self._cancel_flag:
                    with self.lock:
                        job.status = "cancelled"
                        job.detail = "zrušeno uživatelem"
                        job.finished_at = time.time()
                    return
                with self.lock:
                    job.current_step = step
                    job.step_states[step] = "running"
                    job.progress = idx / max(n_steps, 1)
                    job.detail = f"spouštím krok {step}…"

                cmd = self._build_step_cmd(job, step, max_frames=max_frames, avatar=avatar)
                rc, events = self._run_step_cmd(job, step, idx, n_steps, cmd)
                if self._cancel_flag:
                    with self.lock:
                        job.step_states[step] = "cancelled"
                        job.status = "cancelled"
                        job.detail = "zrušeno uživatelem"
                        job.finished_at = time.time()
                    return
                if rc != 0:
                    with self.lock:
                        job.step_states[step] = "error"
                        job.status = "error"
                        job.detail = f"krok '{step}' selhal (kód {rc})"
                        job.finished_at = time.time()
                    return

                # Propagate artifacts produced by this step into subsequent steps
                for ev in events:
                    m = ev.get("metrics") or {}
                    if step == "extract" and isinstance(m.get("extracted"), dict):
                        ex = m["extracted"]
                        if ex.get("arrays_path"):
                            job.arrays_path = str(ex["arrays_path"])
                            job.outputs["arrays_path"] = job.arrays_path
                        if ex.get("meta_dir"):
                            job.meta_dir = str(ex["meta_dir"])
                            job.outputs["meta_dir"] = job.meta_dir
                    if m.get("glb_path"):
                        job.outputs["glb_path"] = str(m["glb_path"])
                    if m.get("render_image"):
                        job.outputs["head_render"] = str(m["render_image"])

                with self.lock:
                    job.step_states[step] = "done"

            with self.lock:
                job.status = "done"
                job.current_step = ""
                job.progress = 1.0
                job.detail = f"workflow hotov ({n_steps}/{n_steps} kroků)"
                job.finished_at = time.time()
        except Exception as exc:
            self._append_log(job, f"ERROR: {exc}")
            with self.lock:
                if job.current_step:
                    job.step_states[job.current_step] = "error"
                job.status = "error"
                job.detail = str(exc)
                job.finished_at = time.time()
