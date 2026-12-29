"""Tenký CLI adaptér L5 pro skenování klipů, export náhledu, scénáře chování, RT demo a registr akcí."""

from __future__ import annotations

import json
import pathlib
import sys

from avatar_one.sdk import VERSION
from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import get_workflow_repo

REPO = REPO_ROOT

EDITOR_ACTIONS: list[dict] = [
    {"id": "list-avatars", "label": "Seznam projektů avatarů", "tab": "video",
     "description": "Vypíše JSON seznam izolovaných per-subject projektů v data/avatars/.", "args": ["--root"]},
    {"id": "scan-clips", "label": "Najít reálné klipy a videa", "tab": "video",
     "description": "Prohledá pracovní složky a uloží katalog reálných .arrays.npz klipů a videí.", "args": ["--root", "--out"]},
    {"id": "import-video", "label": "Import a extrakce videa", "tab": "video",
     "description": "Zaregistruje video (.mp4/.mov) a volitelně extrahuje 2D klouby a kameru.", "args": ["--video", "--extract", "--max-frames", "--out"]},
    {"id": "export-preview", "label": "Export 3D náhledu", "tab": "motion",
     "description": "Vyexportuje 3D klouby, kapsle, DQS mesh a video overlay (ithaca-preview/1).", "args": ["--arrays", "--video", "--avatar", "--head-bank", "--with-mirror", "--out"]},
    {"id": "fit-motion", "label": "Fit pohybu (spacetime/1)", "tab": "motion",
     "description": "Časoprostorový fit pohybu nad .arrays.npz s fyzikálním post-refinerem.", "args": ["--arrays", "--warm-start", "--max-iters", "--in-place", "--out"]},
    {"id": "fit-body", "label": "Fit škály těla a extrakce gest", "tab": "contours",
     "description": "Optimalizuje uniformní škálu / tvar těla proti siluetě a extrahuje knihovnu gest.", "args": ["--arrays", "--avatar-id", "--out-dir"]},
    {"id": "bake-body", "label": "360° UV bake těla", "tab": "head",
     "description": "Zapeče 1K/2K UV texturu a bump mapu 3D těla z turnaround videa.", "args": ["--arrays", "--video", "--resolution", "--views", "--avatar-id", "--out"]},
    {"id": "motion-metrics", "label": "Metriky kvality pohybu a siluety", "tab": "motion",
     "description": "Spočítá objektivní metriky pohybu (spin, kroky, skluz, ryv) a 2D siluety (IoU).", "args": ["--arrays", "--refine-steps", "--silhouette-steps", "--existing", "--out"]},
    {"id": "train-nn", "label": "Kumulativní učení FitNet", "tab": "train",
     "description": "Destilace a kumulativní učení FitNet z kanonických klipů (teacher + replay).", "args": ["--arrays", "--all", "--steps", "--lr", "--ckpt-in", "--out"]},
    {"id": "infer-nn", "label": "Predikce FitNet + 3D náhled", "tab": "motion",
     "description": "Rychlá predikce FitNet + refine nad .arrays.npz a export preview_frames.json.", "args": ["--arrays", "--video", "--ckpt", "--refine", "--avatar", "--head-bank", "--out"]},
    {"id": "gen-motion", "label": "Neurální generátor pohybu", "tab": "train",
     "description": "Generuje bezkolizní řízený 3D pohyb přes MotionControlNet.", "args": ["--ckpt", "--walk-speed", "--turn-rate", "--frames", "--polish", "--out"]},
    {"id": "train-muscle-rl", "label": "RL chůze s pseudo-svalstvem", "tab": "train",
     "description": "Fyzikální simulace chůze s 20 pseudo-svaly a Reinforcement Learning.", "args": ["--arrays", "--episodes", "--steps", "--lr", "--out"]},
    {"id": "fit-head", "label": "Multi-view fit 3D hlavy a UV", "tab": "head",
     "description": "Multi-view C2 fit 3D tvaru hlavy + přímý UV bake z videa.", "args": ["--meta-dir", "--video", "--template-mesh", "--max-views", "--bake-res", "--avatar-id", "--out-dir"]},
    {"id": "render-head", "label": "Render 3D hlavy a mimiky", "tab": "head",
     "description": "Aplikuje C2 mimiku a pohled na 3D hlavu a vyrenderuje přehledový arch.", "args": ["--mesh", "--texture", "--jaw-open", "--smile", "--brow-raise", "--blink", "--out"]},
    {"id": "fit-head-stitch", "label": "C1 přišití banky hlavy na krk", "tab": "head",
     "description": "Přišije banku hlavy na tělový rig (Hermite C1 + meridian spline) pro 60fps náhled.", "args": ["--bank-dir", "--out-dir", "--params-json", "--scale-override", "--neck-y-offset-mm", "--save-fitted"]},
    {"id": "export-glb", "label": "Export glTF 2.0 (.glb)", "tab": "studio",
     "description": "Exportuje 3D avatara (tělo + přišitá hlava + UV textury) do binárního .glb.", "args": ["--avatar", "--shape", "--head-npz", "--graft-head", "--no-graft", "--avatar-id", "--out"]},
    {"id": "export-video", "label": "Export MP4 videa 3D avatara", "tab": "studio",
     "description": "Vyrenderuje MP4 sekvenci otexturovaného 3D avatara (studio nebo 1:1 split).", "args": ["--arrays", "--avatar", "--mode", "--yaw", "--out"]},
    {"id": "run-behavior", "label": "Spustit scénář chování", "tab": "studio",
     "description": "Provede programovatelný scénář chování a výrazů (ithaca-behavior/1).", "args": ["--program", "--clip", "--fps", "--out"]},
    {"id": "runtime-demo", "label": "RT náhled (AvatarIntent/1)", "tab": "studio",
     "description": "Vertikální průřez: MotionClip + AvatarIntent/1 -> RT tělo, visemy a vnímání.", "args": ["--clip", "--intent", "--frames", "--fps"]},
    {"id": "demo-tour", "label": "Živá demonstrace 6 záložek GUI", "tab": "studio",
     "description": "Automatická demonstrace běžícího avatar-one-gui přes Control API.", "args": ["--pause"]},
]


def _cmd_list_actions(_args) -> int:
    payload = {"format": "ithaca-actions/1", "version": VERSION, "actions": EDITOR_ACTIONS}
    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


def _cmd_list_avatars(args) -> int:
    from avatar_one.sdk.workflow.project import list_projects

    repo = get_workflow_repo(REPO)
    root = pathlib.Path(args.root) if getattr(args, "root", "") else repo
    projects = list_projects(root)
    print(json.dumps({"format": "ithaca-avatars/1", "count": len(projects), "avatars": projects}, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


def _cmd_scan_clips(args) -> int:
    from avatar_one.sdk.workflow.services.runtime_service import ScanClipsConfig, run_scan_clips

    return run_scan_clips(ScanClipsConfig(
        root=getattr(args, "root", "") or None,
        out=getattr(args, "out", "") or None,
        repo=get_workflow_repo(REPO),
    )).exit_code


def _cmd_export_preview(args) -> int:
    from avatar_one.sdk.workflow.services.runtime_service import ExportPreviewConfig, run_export_preview

    return run_export_preview(ExportPreviewConfig(
        arrays=getattr(args, "arrays", "") or None,
        video=getattr(args, "video", "") or None,
        avatar=getattr(args, "avatar", "") or "",
        program=getattr(args, "program", "") or None,
        avatar_id=getattr(args, "avatar_id", "") or "",
        head_bank=getattr(args, "head_bank", "") or None,
        with_mirror=bool(getattr(args, "with_mirror", False)),
        out=getattr(args, "out", "") or None,
        repo=get_workflow_repo(REPO),
    )).exit_code


def _cmd_run_behavior(args) -> int:
    from avatar_one.sdk.workflow.services.runtime_service import RunBehaviorConfig, run_behavior_program

    return run_behavior_program(RunBehaviorConfig(
        program=getattr(args, "program", "") or None,
        clip=getattr(args, "clip", "") or None,
        fps=float(getattr(args, "fps", 30.0)),
        out=getattr(args, "out", "") or None,
        repo=get_workflow_repo(REPO),
    )).exit_code


def _cmd_runtime_demo(args) -> int:
    from avatar_one.sdk.workflow.services.runtime_service import RuntimeDemoConfig, run_runtime_demo

    return run_runtime_demo(RuntimeDemoConfig(
        clip=getattr(args, "clip", "") or None,
        intent=getattr(args, "intent", "") or None,
        frames=int(getattr(args, "frames", 45)),
        fps=float(getattr(args, "fps", 30.0)),
        repo=get_workflow_repo(REPO),
    )).exit_code


def _cmd_demo_tour(args) -> int:
    from avatar_one.sdk.workflow.editor_api import EditorController

    ctl = EditorController()
    emit_event("demo.init", "running", 0.05, f"spouštím živou demonstraci editoru (pause={args.pause}s)")
    steps = ctl.run_demo_tour(pause_s=float(args.pause))
    emit_event("demo.done", "ok", 1.0, f"demonstrace dokončena ({len(steps)} kroků)", {"steps": len(steps)})
    return 0
