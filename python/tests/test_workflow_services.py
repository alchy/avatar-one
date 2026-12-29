"""Unit testy pro typované aplikační služby L5 (`sdk.workflow.services`) a modulární limity L5."""

from __future__ import annotations

import ast
import json
import pathlib

import cv2
import numpy as np
import pytest

import avatar_one.sdk.workflow.services as wf_services
from avatar_one.sdk.workflow.project import get_project
from avatar_one.sdk.workflow.services import (
    BakeBodyConfig,
    ExportGlbConfig,
    ExportPreviewConfig,
    FitBodyConfig,
    FitHeadConfig,
    FitHeadStitchConfig,
    FitMotionConfig,
    GenMotionConfig,
    ImportVideoConfig,
    InferNnConfig,
    MotionMetricsConfig,
    RenderHeadConfig,
    RunBehaviorConfig,
    RuntimeDemoConfig,
    ScanClipsConfig,
    ServiceResult,
    TrainNnConfig,
    run_bake_body,
    run_behavior_program,
    run_export_glb,
    run_export_preview,
    run_fit_body,
    run_fit_head,
    run_fit_head_stitch,
    run_fit_motion,
    run_gen_motion,
    run_import_video,
    run_infer_nn,
    run_motion_metrics,
    run_render_head,
    run_runtime_demo,
    run_scan_clips,
    run_train_nn,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO / "python" / "src" / "avatar_one"


def test_l5_workflow_and_web_file_line_limits_and_no_argparse_in_services() -> None:
    """Každý `.py` v `sdk/workflow/` a `web/` má `<= 380` řádků a `services/` vůbec neimportuje `argparse`."""
    wf_root = PKG_ROOT / "sdk" / "workflow"
    svc_root = wf_root / "services"
    web_root = PKG_ROOT / "web"

    violations: list[str] = []
    for root in (wf_root, web_root):
        for fp in sorted(root.rglob("*.py")):
            rel = fp.relative_to(PKG_ROOT).as_posix()
            n_lines = len(fp.read_text(encoding="utf-8").splitlines())
            if n_lines > 380:
                violations.append(f"{rel}: {n_lines} > 380")
            if fp.is_relative_to(svc_root) and n_lines > 350:
                violations.append(f"{rel}: {n_lines} > 350 (services limit)")
            if fp.is_relative_to(web_root) and n_lines > 350:
                violations.append(f"{rel}: {n_lines} > 350 (web limit)")

    for thin_cli in (
        "cli_fit.py",
        "cli_export.py",
        "cli_nn.py",
        "cli_head.py",
        "cli_runtime.py",
        "cli_metrics.py",
    ):
        cli_fp = wf_root / thin_cli
        assert cli_fp.is_file(), f"Chybí CLI adaptér sdk/workflow/{thin_cli}"
        n_cli = len(cli_fp.read_text(encoding="utf-8").splitlines())
        if n_cli > 220:
            violations.append(f"sdk/workflow/{thin_cli}: {n_cli} > 220 (CLI adapter limit)")

    for svc_mod in (
        "head_service.py",
        "head_stitch_service.py",
        "runtime_service.py",
        "metrics_service.py",
    ):
        svc_fp = svc_root / svc_mod
        assert svc_fp.is_file(), f"Chybí služba sdk/workflow/services/{svc_mod}"
        n_svc = len(svc_fp.read_text(encoding="utf-8").splitlines())
        if n_svc > 350:
            violations.append(f"sdk/workflow/services/{svc_mod}: {n_svc} > 350 (services limit)")

    n_ui = len((web_root / "ui.py").read_text(encoding="utf-8").splitlines())
    if n_ui > 280:
        violations.append(f"web/ui.py: {n_ui} > 280")

    for fp in sorted(svc_root.glob("*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name == "argparse" for a in node.names):
                violations.append(f"{fp.name} importuje argparse")
            elif isinstance(node, ast.ImportFrom) and node.module == "argparse":
                violations.append(f"{fp.name} importuje z argparse")

    assert not violations, f"Porušení limitů L5 services/web: {violations}"


def test_fit_and_body_services_typed_api(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`run_fit_motion`, `run_fit_body` a `run_bake_body` fungují přímo přes typované konfigurace."""
    fit_out = tmp_path / "fit_motion_service.npz"
    res_fit = run_fit_motion(
        FitMotionConfig(
            max_iters=3,
            enable_physics=False,
            enable_preview=False,
            out=fit_out,
            repo=tmp_path,
        )
    )
    assert isinstance(res_fit, ServiceResult)
    assert res_fit.ok and res_fit.exit_code == 0
    assert res_fit.stage == "fit.done"
    assert res_fit.out_path == fit_out and fit_out.is_file()
    assert res_fit.metrics["frames"] == 16

    res_body = run_fit_body(
        FitBodyConfig(
            arrays=fit_out,
            avatar_id="svc_alpha",
            repo=tmp_path,
        )
    )
    assert res_body.ok
    proj = get_project(tmp_path, "svc_alpha")
    assert (proj.body_dir / "proportions.json").is_file()
    assert (proj.body_dir / "gestures.json").is_file()
    assert proj.load_meta()["stage_status"]["fit_body"] == "ok"

    # Chybějící arrays.npz vrátí čistý ServiceResult(exit_code=1) bez výjimky
    res_bake_err = run_bake_body(BakeBodyConfig(arrays=tmp_path / "nonexistent.arrays.npz", repo=tmp_path))
    assert not res_bake_err.ok and res_bake_err.exit_code == 1
    assert res_bake_err.stage == "bake.error"

    stdout_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    stages = {ev["stage"] for ev in stdout_lines}
    assert {"fit.done", "body.done", "bake.error"} <= stages


def test_export_and_import_services_typed_api(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_import_video` a `run_export_glb` fungují přes typované API bez `argparse.Namespace`."""
    res_missing = run_import_video(ImportVideoConfig(video=tmp_path / "missing.mp4", repo=tmp_path))
    assert not res_missing.ok and res_missing.exit_code == 1

    vid_p = tmp_path / "tiny.mp4"
    vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for i in range(4):
        vw.write(np.full((48, 64, 3), 40 + i * 20, dtype=np.uint8))
    vw.release()
    assert vid_p.is_file()

    idx_out = tmp_path / "clips_index.json"
    res_imp = run_import_video(video=vid_p, out=idx_out, repo=tmp_path)
    assert res_imp.ok and idx_out.is_file()
    idx_data = json.loads(idx_out.read_text(encoding="utf-8"))
    assert idx_data["count"] >= 1
    assert idx_data["clips"][0]["video"] == "tiny"

    proj = get_project(tmp_path, "svc_glb")
    proj.body_texture_path.parent.mkdir(parents=True, exist_ok=True)
    proj.body_texture_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    captured: list[dict] = []

    def _fake_export(rig, out_path, **kwargs):
        captured.append({"rig": rig, "out_path": pathlib.Path(out_path), **kwargs})
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out_path).write_bytes(b"glTF")
        return {"n_verts": 42, "n_tris": 64, "bytes": 1024}

    monkeypatch.setattr("avatar_one.sdk.export.glb.export_avatar_glb", _fake_export)
    monkeypatch.setattr("avatar_one.sdk.runtime.preview._find_body_rig", lambda: tmp_path / "rig.npz")

    res_glb = run_export_glb(ExportGlbConfig(avatar_id="svc_glb", repo=tmp_path))
    assert res_glb.ok
    assert res_glb.out_path == proj.glb_path and proj.glb_path.is_file()
    assert len(captured) == 1 and captured[0]["texture_path"] == proj.body_texture_path
    assert proj.load_meta()["stage_status"]["export_glb"] == "ok"


def test_nn_services_typed_api(tmp_path: pathlib.Path) -> None:
    """`run_train_nn`, `run_infer_nn` a `run_gen_motion` fungují přímo přes typované konfigurace."""
    ckpt_out = tmp_path / "fitnet_svc.pt"
    res_tr = run_train_nn(
        TrainNnConfig(
            steps=2,
            scratch=True,
            threads=1,
            out=ckpt_out,
            repo=tmp_path,
        )
    )
    assert res_tr.ok and ckpt_out.is_file()
    assert res_tr.metrics["total_steps"] == 2

    infer_out = tmp_path / "preview_infer.json"
    res_inf = run_infer_nn(
        InferNnConfig(
            ckpt=ckpt_out,
            refine=0,
            live_preview=False,
            threads=1,
            out=infer_out,
            repo=tmp_path,
        )
    )
    assert res_inf.ok and infer_out.is_file()
    inf_json = json.loads(infer_out.read_text(encoding="utf-8"))
    assert inf_json["format"] == "ithaca-preview/1"

    gen_out = tmp_path / "preview_gen.json"
    res_gen = run_gen_motion(
        GenMotionConfig(
            frames=12,
            polish=2,
            walk_speed=0.7,
            threads=1,
            out=gen_out,
            repo=tmp_path,
        )
    )
    assert res_gen.ok and gen_out.is_file()
    gen_json = json.loads(gen_out.read_text(encoding="utf-8"))
    assert gen_json["format"] == "ithaca-preview/1"
    assert gen_json["n_frames"] == 12


def test_head_runtime_and_metrics_services_exports_and_typed_api(tmp_path: pathlib.Path) -> None:
    """Ověří re-exporty a typované volání `head_service`, `head_stitch_service`, `runtime_service`, `metrics_service`."""
    from avatar_one.sdk.workflow.services import (
        head_service,
        head_stitch_service,
        metrics_service,
        runtime_service,
    )

    expected_exports = {
        "FitHeadConfig": head_service.FitHeadConfig,
        "RenderHeadConfig": head_service.RenderHeadConfig,
        "FitHeadStitchConfig": head_stitch_service.FitHeadStitchConfig,
        "ScanClipsConfig": runtime_service.ScanClipsConfig,
        "ExportPreviewConfig": runtime_service.ExportPreviewConfig,
        "RunBehaviorConfig": runtime_service.RunBehaviorConfig,
        "RuntimeDemoConfig": runtime_service.RuntimeDemoConfig,
        "MotionMetricsConfig": metrics_service.MotionMetricsConfig,
        "run_fit_head": head_service.run_fit_head,
        "run_render_head": head_service.run_render_head,
        "run_fit_head_stitch": head_stitch_service.run_fit_head_stitch,
        "run_scan_clips": runtime_service.run_scan_clips,
        "run_export_preview": runtime_service.run_export_preview,
        "run_behavior_program": runtime_service.run_behavior_program,
        "run_runtime_demo": runtime_service.run_runtime_demo,
        "run_motion_metrics": metrics_service.run_motion_metrics,
    }
    for sym, target in expected_exports.items():
        assert sym in wf_services.__all__, f"{sym} chybí v sdk.workflow.services.__all__"
        assert getattr(wf_services, sym) is target

    # Rychlý běh typovaných služeb v izolovaném tmp_path
    scan_out = tmp_path / "clips_index.json"
    res_scan = run_scan_clips(ScanClipsConfig(root=tmp_path, out=scan_out, repo=tmp_path))
    assert res_scan.ok and scan_out.is_file()

    res_rt = run_runtime_demo(RuntimeDemoConfig(frames=6, fps=30.0))
    assert res_rt.ok and res_rt.metrics["frames"] == 6

    mm_out = tmp_path / "metrics.json"
    res_mm = run_motion_metrics(MotionMetricsConfig(existing=True, no_masks=True, out=mm_out, repo=tmp_path))
    assert res_mm.ok and mm_out.is_file()
    assert callable(run_fit_head) and callable(run_render_head) and callable(run_fit_head_stitch)
    assert callable(run_export_preview) and callable(run_behavior_program)
    assert ExportPreviewConfig is runtime_service.ExportPreviewConfig
    assert RunBehaviorConfig is runtime_service.RunBehaviorConfig
    assert FitHeadConfig is head_service.FitHeadConfig
    assert RenderHeadConfig is head_service.RenderHeadConfig
    assert FitHeadStitchConfig is head_stitch_service.FitHeadStitchConfig
