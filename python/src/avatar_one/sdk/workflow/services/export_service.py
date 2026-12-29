"""Typované služby L5 pro import videa, export glTF 2.0 `.glb` a export MP4 videa."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass
from typing import Any

from avatar_one.sdk.core.paths import REPO_ROOT, clip_meta_search_roots
from avatar_one.sdk.workflow import emit_event
from avatar_one.sdk.workflow.cli_helpers import (
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.services import ServiceResult, _opt_path


@dataclass(frozen=True)
class ImportVideoConfig:
    """Konfigurace importu (a volitelné 2D/kamerové extrakce) zdrojového videa."""

    video: pathlib.Path | str = ""
    extract: bool = False
    start_frame: int = 0
    max_frames: int = 90
    stride: int = 1
    fov_deg: float = 0.0
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class ExportGlbConfig:
    """Konfigurace exportu otexturovaného DQS avatara (tělo + hlava) do `.glb`."""

    avatar: str = ""
    shape: pathlib.Path | str | None = None
    head_npz: pathlib.Path | str | None = None
    head_texture: pathlib.Path | str | None = None
    graft_head: bool = False
    no_graft: bool = False
    avatar_id: str = ""
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


@dataclass(frozen=True)
class ExportVideoConfig:
    """Konfigurace renderu a exportu MP4 videa 3D UV avatara (`studio` nebo `split`)."""

    arrays: pathlib.Path | str | None = None
    avatar: str = ""
    mode: str = "studio"
    yaw: float = 0.0
    out: pathlib.Path | str | None = None
    repo: pathlib.Path = REPO_ROOT


def run_import_video(cfg: ImportVideoConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Zaregistruje zdrojové video do `clips_index.json` a volitelně extrahuje `.arrays.npz`."""
    import cv2
    from avatar_one.sdk.runtime.preview import scan_available_clips

    c = dataclasses.replace(cfg or ImportVideoConfig(), **overrides) if overrides else (cfg or ImportVideoConfig())
    repo = pathlib.Path(c.repo)
    vp = pathlib.Path(c.video)
    if not str(c.video).strip() or not vp.is_file():
        msg = f"video neexistuje: {vp}"
        emit_event("import.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="import.error", detail=msg)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        msg = f"nelze otevřít video: {vp}"
        emit_event("import.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="import.error", detail=msg)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    explicit_out = _opt_path(c.out)
    idx_path = explicit_out if explicit_out is not None else (repo / "data" / "derived" / "editor" / "clips_index.json")
    idx = scan_available_clips(clip_meta_search_roots(repo))
    v_abs = str(vp.resolve())
    extracted: dict[str, Any] | None = None
    if c.extract:
        from avatar_one.sdk.perception.video import extract_video_segment

        emit_event("import.extract", "running", 0.3, f"extrakce 2D bodů a kamery z {vp.name}…")
        extracted = extract_video_segment(
            vp, repo / "data" / "derived" / "meta",
            start_frame=int(c.start_frame), max_frames=int(c.max_frames),
            stride=int(c.stride), fov_deg=(float(c.fov_deg) if float(c.fov_deg) > 0.0 else None),
        )

    new_entry = {
        "id": f"{vp.stem}/{extracted['segment']}" if extracted else f"{vp.stem}/full",
        "video": vp.stem,
        "segment": extracted["segment"] if extracted else f"0-{n_frames}",
        "frames": extracted["n_frames"] if extracted else n_frames,
        "category": "body_motion",
        "quality_score": 80,
        "locomotion_m": 0.0,
        "head_yaw_span_deg": 0.0,
        "recommended_for": ["fit-motion", "fit-body"],
        "has_head_pose": False,
        "arrays_path": extracted["arrays_path"] if extracted else "",
        "meta_dir": extracted["meta_dir"] if extracted else "",
        "video_path": v_abs,
    }
    existing_idx = next((i for i, cl in enumerate(idx["clips"]) if cl.get("video_path") == v_abs), None)
    if existing_idx is not None:
        idx["clips"][existing_idx].update(new_entry)
    else:
        idx["clips"].insert(0, new_entry)
    idx["count"] = len(idx["clips"])
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
    detail = f"importováno {vp.name} ({w}x{h}, {fps:.1f} fps, {n_frames} snímků)"
    metrics: dict[str, Any] = {
        "video": v_abs, "width": w, "height": h, "fps": round(fps, 2), "frames": n_frames, "extracted": extracted,
    }
    emit_event("import.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="import.done", detail=detail, out_path=idx_path, metrics=metrics)


def run_export_glb(cfg: ExportGlbConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vyexportuje 3D avatara (tělo + volitelná přišitá hlava + UV textury) do `.glb`."""
    from avatar_one.sdk.export.glb import export_avatar_glb
    from avatar_one.sdk.runtime.preview import _find_body_rig, resolve_body_shape

    c = dataclasses.replace(cfg or ExportGlbConfig(), **overrides) if overrides else (cfg or ExportGlbConfig())
    repo = pathlib.Path(c.repo)
    rig = _find_body_rig()
    if rig is None:
        msg = "nenalezen rig těla (default_body_rig.npz / base_rig.npz)"
        emit_event("export.glb.error", "error", 1.0, msg)
        return ServiceResult(exit_code=1, stage="export.glb.error", detail=msg)

    avatar_id = (c.avatar_id or "").strip()
    explicit_shape = _opt_path(c.shape)
    explicit_head_npz = _opt_path(c.head_npz)
    explicit_head_tex = _opt_path(c.head_texture)
    explicit_out = _opt_path(c.out)
    project = None
    if avatar_id:
        from avatar_one.sdk.workflow.project import get_project

        project = get_project(repo, avatar_id)
        av = (c.avatar or "").strip()
        tex = pathlib.Path(av) if (av and pathlib.Path(av).is_file()) else (
            project.body_texture_path if project.body_texture_path.is_file() else None
        )
        if explicit_shape is not None and explicit_shape.is_file():
            import numpy as np

            bs = json.loads(explicit_shape.read_text(encoding="utf-8"))
            bv, gv = bs.get("bone_vec"), bs.get("girth_vec")
            bone = np.asarray(bv, dtype=np.float32) if bv is not None else None
            girth = np.asarray(gv, dtype=np.float32) if gv is not None else None
        else:
            bone, girth = project.load_body_shape()

        head_npz = explicit_head_npz or (project.head_deformed_path if project.head_deformed_path.is_file() else None)
        head_tex = explicit_head_tex or (
            project.head_texture_path if (head_npz is not None and project.head_texture_path.is_file()) else None
        )
        out_p = explicit_out if explicit_out is not None else project.glb_path
    else:
        ed_dir = repo / "data" / "derived" / "editor"
        tex = None
        av = (c.avatar or "").strip()
        if av:
            for cand in (pathlib.Path(av), ed_dir / "avatars" / f"{av}.png", ed_dir / "avatars" / f"avatar_{av}.png"):
                if cand.is_file():
                    tex = cand
                    break
        if tex is None and (ed_dir / "body_texture_uv.png").is_file():
            tex = ed_dir / "body_texture_uv.png"

        if explicit_shape is not None and explicit_shape.is_file():
            bone, girth, _ = resolve_body_shape(
                base_dir=ed_dir, explicit_path=str(explicit_shape), strict_video=False,
            )
        else:
            # Výchozí GLB export nedeformuje mesh avatara po kostech/obvodech (pouze celková uniformní škála)
            bone, girth = None, None
        head_npz, head_tex = explicit_head_npz, explicit_head_tex
        if head_npz is None and c.graft_head and (ed_dir / "head_deformed.npz").is_file():
            head_npz = ed_dir / "head_deformed.npz"
            if head_tex is None and (ed_dir / "head_texture.png").is_file():
                head_tex = ed_dir / "head_texture.png"
        out_p = explicit_out if explicit_out is not None else (ed_dir / "exports" / "avatar_one.glb")

    emit_event("export.glb.start", "running", 0.2, f"exportuji .glb -> {out_p.name}")
    info = export_avatar_glb(
        rig, out_p, texture_path=tex, bone=bone, girth=girth,
        head_npz=head_npz, head_texture_path=head_tex, graft_head=not bool(c.no_graft),
    )
    ev_info = dict(info)
    if project is not None:
        project.update_stage(
            "export_glb", "ok",
            metrics={
                "glb_path": str(out_p), "n_verts": int(info["n_verts"]), "n_tris": int(info["n_tris"]),
                "bytes": int(info["bytes"]), "has_head": head_npz is not None,
                "has_body_texture": tex is not None, "has_head_texture": head_tex is not None,
            },
        )
        ev_info["avatar_id"] = project.avatar_id
    detail = f"GLB hotov: {out_p.name} ({info['n_verts']}v, {info['n_tris']}t, {info['bytes'] // 1024} KB)"
    emit_event("export.glb.done", "ok", 1.0, detail, ev_info)
    return ServiceResult(exit_code=0, stage="export.glb.done", detail=detail, out_path=out_p, metrics=ev_info)


def run_export_video(cfg: ExportVideoConfig | None = None, /, **overrides: Any) -> ServiceResult:
    """Vyrenderuje a uloží MP4 sekvenci otexturovaného 3D DQS avatara (`studio` nebo `split`)."""
    import tempfile
    import cv2
    import numpy as np
    from avatar_one.sdk.fit.texture.body_bake import render_textured_dqs_sequence
    from avatar_one.sdk.runtime.preview import _find_body_rig, _yaw_only_view_matrix, export_clip_preview

    c = dataclasses.replace(cfg or ExportVideoConfig(), **overrides) if overrides else (cfg or ExportVideoConfig())
    repo = pathlib.Path(c.repo)
    tpl = _default_template(repo)
    ed_dir = repo / "data" / "derived" / "editor"
    ed_dir.mkdir(parents=True, exist_ok=True)
    npz_path = _opt_path(c.arrays)
    mode, yaw, av = str(c.mode or "studio"), float(c.yaw or 0.0), str(c.avatar or "")

    tex_path = ed_dir / "body_texture_uv.png"
    if av:
        av_p = pathlib.Path(av)
        if not av_p.is_file():
            for nm in (av if av.endswith(".png") else f"{av}.png", f"avatar_{av}.png"):
                cand = ed_dir / "avatars" / nm
                if cand.is_file():
                    av_p = cand
                    break
        if av_p.is_file():
            tex_path = av_p

    emit_event("video.init", "running", 0.1, f"exportuji MP4 ({mode}, avatar={tex_path.stem}, yaw={yaw:.0f}°)")
    clip = _load_clip_from_arrays_npz(npz_path) if (npz_path and npz_path.is_file()) else _make_demo_clip(tpl, n_frames=24)
    rig_p = _find_body_rig()

    tex_bgr = cv2.imread(str(tex_path), cv2.IMREAD_COLOR) if tex_path.is_file() else None
    if tex_bgr is None:
        tex_bgr = np.full((256, 256, 3), (125, 160, 205), dtype=np.uint8)

    with tempfile.TemporaryDirectory(dir=ed_dir, prefix="_export_tmp_") as tmp_raw:
        tmp_dir = pathlib.Path(tmp_raw)
        studio_paths: list[str] = []
        if rig_p is not None:
            from scipy.spatial.transform import Rotation as _Rot
            M_view = _yaw_only_view_matrix(None)
            if npz_path and npz_path.is_file():
                with np.load(npz_path, allow_pickle=True) as d:
                    files = set(d.files)
                    if {"head_rot_world", "head_rot_cam"} <= files:
                        R_hw = _Rot.from_rotvec(np.asarray(d["head_rot_world"], float)[0]).as_matrix()
                        R_hc = _Rot.from_rotvec(np.asarray(d["head_rot_cam"], float)[0]).as_matrix()
                        M_view = _yaw_only_view_matrix(R_hc @ R_hw.T)
                    elif "R_cw" in files:
                        r_cw = np.asarray(d["R_cw"], float)
                        M_view = _yaw_only_view_matrix(r_cw[0] if r_cw.ndim == 3 else r_cw)
            studio_paths = render_textured_dqs_sequence(
                rig_p, tex_bgr, clip, out_dir=tmp_dir / "studio", cam_yaw_deg=yaw, M_view=M_view,
                label=f"{npz_path.stem if npz_path else 'demo'} | {tex_path.stem}",
            )

        overlay_paths: list[str] = []
        if mode == "split" and npz_path and npz_path.is_file():
            pl = export_clip_preview(tpl, clip, tmp_dir / "prev.json", label=npz_path.stem, arrays_npz=npz_path)
            overlay_paths = [f.get("overlay_image", "") for f in pl.get("frames", [])]

        first_img = cv2.imread(studio_paths[0]) if studio_paths else None
        if not studio_paths or first_img is None:
            msg = "nelze vyrenderovat 3D UV snímky (chybí rig těla default_body_rig.npz / base_rig.npz)"
            emit_event("video.error", "error", 1.0, msg)
            return ServiceResult(exit_code=1, stage="video.error", detail=msg)

        H_s, W_s = first_img.shape[:2]
        use_split = (
            mode == "split" and len(overlay_paths) == len(studio_paths)
            and bool(overlay_paths[0]) and pathlib.Path(overlay_paths[0]).is_file()
        )
        out_W, out_H = (W_s * 2 if use_split else W_s), H_s
        stem = (npz_path.parent.parent.name + "_" + npz_path.stem) if (npz_path and npz_path.parent.name == "segments") else (npz_path.stem if npz_path else "demo")
        explicit_out = _opt_path(c.out)
        out_p = explicit_out if explicit_out is not None else (ed_dir / "exports" / f"{stem}_{tex_path.stem}_{mode}.mp4")
        out_p.parent.mkdir(parents=True, exist_ok=True)

        fps = float(clip.fps) if clip.fps > 1.0 else 30.0
        vw = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_W, out_H))
        written = 0
        for i, sp in enumerate(studio_paths):
            im_s = cv2.imread(sp)
            if im_s is None:
                continue
            if im_s.shape[:2] != (H_s, W_s):
                im_s = cv2.resize(im_s, (W_s, H_s), interpolation=cv2.INTER_AREA)
            if use_split:
                im_o = cv2.imread(overlay_paths[i])
                if im_o is not None:
                    ho, wo = im_o.shape[:2]
                    sc = min(W_s / max(wo, 1), H_s / max(ho, 1))
                    nw, nh = max(1, int(round(wo * sc))), max(1, int(round(ho * sc)))
                    left = np.full((H_s, W_s, 3), (26, 20, 16), dtype=np.uint8)
                    ox, oy = (W_s - nw) // 2, (H_s - nh) // 2
                    left[oy:oy + nh, ox:ox + nw] = cv2.resize(im_o, (nw, nh), interpolation=cv2.INTER_AREA)
                    frame = np.hstack([left, im_s])
                else:
                    frame = np.hstack([im_s, im_s])
            else:
                frame = im_s
            vw.write(frame)
            written += 1
        vw.release()

    size_kb = round(out_p.stat().st_size / 1024.0, 1) if out_p.is_file() else 0.0
    detail = f"uloženo MP4 ({written} snímků, {out_W}x{out_H}, {size_kb:.0f} KB) -> {out_p.name}"
    metrics = {
        "video_file": str(out_p.resolve()), "frames": written, "fps": fps,
        "width": out_W, "height": out_H, "size_kb": size_kb, "mode": mode,
    }
    emit_event("video.done", "ok", 1.0, detail, metrics)
    return ServiceResult(exit_code=0, stage="video.done", detail=detail, out_path=out_p, metrics=metrics)
