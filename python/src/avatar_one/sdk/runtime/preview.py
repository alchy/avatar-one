"""Export reálných 3D trajektorií kostry, objemových kapslí těla, kontury (outline) a video overlay (`ithaca-preview/1`)."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.kinematics import Pose, keypoint_positions
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.species import Template
from avatar_one.sdk.fit.spacetime import KinematicModel

PREVIEW_FORMAT = "ithaca-preview/1"
CLIP_INDEX_FORMAT = "ithaca-clips/1"

# Kanonické páry jmen klíčových bodů pro vykreslení 3D kostry v C++ náhledu
SKELETON_EDGE_NAMES: list[tuple[str, str]] = [
    ("head_top", "nose"),
    ("nose", "neck"),
    ("neck", "shoulder_l"),
    ("neck", "shoulder_r"),
    ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("neck", "hip_l"),
    ("neck", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "heel_l"),
    ("ankle_l", "toe_l"),
    ("heel_l", "toe_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "heel_r"),
    ("ankle_r", "toe_r"),
    ("heel_r", "toe_r"),
]


def skeleton_edges(tpl: Template) -> list[list[int]]:
    """Vrátí seznam hran `[i, j]` mezi klíčovými body šablony `tpl`."""
    idx = {k.name: i for i, k in enumerate(tpl.keypoints)}
    return [[idx[a], idx[b]] for a, b in SKELETON_EDGE_NAMES if a in idx and b in idx]


def _find_video_for_meta(meta_dir: pathlib.Path, video_name: str, extra_root: pathlib.Path | None = None) -> str:
    """Najde odpovídající video (.mp4/.mov) pro dané `video_name` v okolních složkách `raw`, `raw/video`, `input`."""
    cands: list[pathlib.Path] = []
    for p in list(meta_dir.parents)[:5]:
        cands.extend([p / "raw", p / "raw" / "video", p / "input"])
    if extra_root is not None:
        cands.extend([extra_root / "raw", extra_root / "raw" / "video", extra_root / "input"])
    for cand_dir in cands:
        if not cand_dir.is_dir():
            continue
        for ext in (".mp4", ".mov", ".MP4", ".MOV", ".mkv"):
            vp = cand_dir / f"{video_name}{ext}"
            if vp.is_file():
                return str(vp.resolve())
    return ""


def _yaw_only_view_matrix(R_cw: np.ndarray | None) -> np.ndarray:
    """Build a pure Y-axis (yaw-only) view rotation matrix from world-to-OpenCV-camera `R_cw`.

    Projects the camera's forward axis (`R_cw[2, :]`) onto the world horizontal XZ plane
    (`y = 0`) so that world `+Y` maps strictly to `+Y` (vertical), horizontal camera-right
    maps to `+X`, and horizontal camera-back maps to `+Z`. Tilted/pitched cameras never
    tilt the 3D floor or avatar.
    """
    if R_cw is None:
        return np.diag([-1.0, 1.0, -1.0])
    R = np.asarray(R_cw, dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        return np.diag([-1.0, 1.0, -1.0])
    fwd = R[2, :]
    fwd_xz = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
    n = float(np.linalg.norm(fwd_xz))
    if n < 1e-6:
        fwd_xz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd_xz /= n
    z_axis = -fwd_xz
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    return np.vstack([x_axis, y_axis, z_axis])


def resolve_body_shape(
    base_dir: pathlib.Path | None = None,
    video_stem: str | None = None,
    explicit_path: pathlib.Path | str | None = None,
    extra_dirs: list[pathlib.Path] | None = None,
    strict_video: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, pathlib.Path | None]:
    """Unified lookup for `body_shape.json` across preview, export-glb, bake-body, and infer-nn.

    Search order:
      1. `explicit_path` (if provided and exists; not rejected by `strict_video`)
      2. Per-video shape: `<dir>/body/shapes/<video_stem>.json`
      3. Canonical path: `<dir>/body/body_shape.json`
      4. Fallbacks: `<dir>/body_shape.json` and `<repo>/out/body_shape.json`
    """
    repo = pathlib.Path(__file__).resolve().parents[5]
    ed_default = repo / "data" / "derived" / "editor"

    def _try_load(p: pathlib.Path, check_video: bool) -> tuple[np.ndarray | None, np.ndarray | None, pathlib.Path | None]:
        if not p.is_file():
            return None, None, None
        try:
            bs = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None, None, None
        if check_video and video_stem:
            is_per_video = (p.parent.name == "shapes" and p.stem == video_stem)
            if not is_per_video and bs.get("video") != video_stem:
                return None, None, None
        bv = bs.get("bone_vec")
        gv = bs.get("girth_vec")
        if bv is not None and gv is not None:
            return np.asarray(bv, dtype=np.float32), np.asarray(gv, dtype=np.float32), p
        return None, None, None

    if explicit_path:
        ep = pathlib.Path(explicit_path)
        if ep.is_file():
            b, g, p = _try_load(ep, check_video=False)
            if b is not None:
                return b, g, p

    roots: list[pathlib.Path] = []
    if base_dir is not None:
        roots.append(pathlib.Path(base_dir))
    if ed_default not in roots:
        roots.append(ed_default)
    for d in (extra_dirs or []):
        dp = pathlib.Path(d)
        if dp not in roots:
            roots.append(dp)

    cands: list[pathlib.Path] = []
    if video_stem:
        for r in roots:
            cands.append(r / "body" / "shapes" / f"{video_stem}.json")
            cands.append(r / "shapes" / f"{video_stem}.json")
    for r in roots:
        cands.append(r / "body" / "body_shape.json")
    for r in roots:
        cands.append(r / "body_shape.json")
    cands.append(repo / "out" / "body_shape.json")

    seen: set[str] = set()
    for c in cands:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        b, g, p = _try_load(c, check_video=strict_video)
        if b is not None:
            return b, g, p
    return None, None, None


def _find_base_rig() -> pathlib.Path | None:
    """Najde sdílený 5061-vrcholový DQS rig (`base_rig.npz`) pro skutečný 3D mesh render."""
    repo = pathlib.Path(__file__).resolve().parents[5]
    cands = [
        repo / "data" / "models" / "base_rig.npz",
        repo.parent / "ithaca-avatar3" / "data" / "derived" / "avatar" / "_base" / "base_rig.npz",
        repo.parent / "ithaca-avatar4" / "data" / "ext" / "avatar" / "_base" / "base_rig.npz",
    ]
    for p in cands:
        if p.is_file():
            return p
    return None


def _compute_dqs_mesh(
    clip: MotionClip,
    bone: np.ndarray | None = None,
    girth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Vypočte 3D vrcholy `(T, N_v, 3)` a trojúhelníky `(N_f, 3)` lidského DQS meshe pro celý klip."""
    rig_p = _find_base_rig()
    if rig_p is None:
        return None, None
    try:
        import torch
        from scipy.spatial.transform import Rotation
        from avatar_one.sdk.nn.mesh import Mesh

        torch.set_num_threads(4)
        mesh = Mesh.from_rig(rig_p, coarse=True, device="cpu")
        T = clip.T
        q_t = torch.tensor(clip.q, dtype=torch.float32)
        rp_t = torch.tensor(clip.root_pos, dtype=torch.float32)
        rr_t = torch.tensor(Rotation.from_rotvec(clip.root_rot).as_matrix(), dtype=torch.float32)
        H_t = torch.full((T,), float(clip.height), dtype=torch.float32)
        b_t = torch.tensor(np.asarray(bone, np.float32))[None].expand(T, -1) if bone is not None else None
        g_t = torch.tensor(np.asarray(girth, np.float32))[None].expand(T, -1) if girth is not None else None
        with torch.no_grad():
            V = mesh.vertices(rr_t, rp_t, q_t, H_t, bone=b_t, girth=g_t).cpu().numpy()
        F = mesh.T.cpu().numpy()
        return V, F
    except Exception:
        return None, None


_PIPELINE_HASH_FILES: tuple[str, ...] = (
    "python/src/avatar_one/sdk/nn/refine.py",
    "python/src/avatar_one/sdk/nn/infer.py",
    "python/src/avatar_one/sdk/nn/masks.py",
    "python/src/avatar_one/sdk/fit/contour_slices.py",
    "python/src/avatar_one/sdk/runtime/preview.py",
)


def compute_pipeline_fingerprint(repo_root: str | os.PathLike | None = None) -> str:
    """Deterministický 64bit FNV-1a otisk klíčových souborů fit/preview pipeline (shodný s C++ editorem)."""
    root = pathlib.Path(repo_root) if repo_root else pathlib.Path(__file__).resolve().parents[5]
    h = 14695981039346656037
    prime = 1099511628211
    mask64 = (1 << 64) - 1
    for rel in _PIPELINE_HASH_FILES:
        fp = root / rel
        if fp.is_file():
            data = fp.read_bytes()
            for b in data:
                h ^= b
                h = (h * prime) & mask64
        h ^= 0xFF
        h = (h * prime) & mask64
    ckpt = root / "data/derived/editor/fitnet_teacher.pt"
    if ckpt.is_file():
        sz_bytes = str(ckpt.stat().st_size).encode("ascii")
        for b in sz_bytes:
            h ^= b
            h = (h * prime) & mask64
    return f"{h:016x}"


def _clip_poly_to_viewport(poly: np.ndarray, W: int, H: int) -> np.ndarray:
    """Sutherland-Hodgman oříznutí 2D konvexního polygonu na viditelný viewport `[0, W-1] × [0, H-1]`."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.int32)
    x_min, x_max = 0.0, float(max(W - 1, 0))
    y_min, y_max = 0.0, float(max(H - 1, 0))

    def _clip_edge(inp: list[tuple[float, float]], inside_fn, intersect_fn) -> list[tuple[float, float]]:
        if not inp:
            return []
        out: list[tuple[float, float]] = []
        s = inp[-1]
        s_in = inside_fn(s)
        for e in inp:
            e_in = inside_fn(e)
            if e_in:
                if not s_in:
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect_fn(s, e))
            s, s_in = e, e_in
        return out

    def _ix(a, b, x_val):
        dx = b[0] - a[0]
        t = 0.0 if abs(dx) < 1e-9 else (x_val - a[0]) / dx
        return (x_val, a[1] + t * (b[1] - a[1]))

    def _iy(a, b, y_val):
        dy = b[1] - a[1]
        t = 0.0 if abs(dy) < 1e-9 else (y_val - a[1]) / dy
        return (a[0] + t * (b[0] - a[0]), y_val)

    pts = _clip_edge(pts, lambda p: p[0] >= x_min, lambda a, b: _ix(a, b, x_min))
    pts = _clip_edge(pts, lambda p: p[0] <= x_max, lambda a, b: _ix(a, b, x_max))
    pts = _clip_edge(pts, lambda p: p[1] >= y_min, lambda a, b: _iy(a, b, y_min))
    pts = _clip_edge(pts, lambda p: p[1] <= y_max, lambda a, b: _iy(a, b, y_max))
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.int32)
    return np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)


def _rasterize_dqs_mesh(
    V_t: np.ndarray,
    faces: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    scale: float,
    W: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rychlý 3D z-sorted rasterizér DQS meshe: vrací `(mesh_mask, shaded_clay, smooth_shade_map)`."""
    import cv2

    pc = V_t @ R_cw.T + t_cw
    z = np.maximum(pc[:, 2], 1e-4)
    u = (fx * pc[:, 0] / z + cx) * scale
    v = (fy * pc[:, 1] / z + cy) * scale

    v0 = pc[faces[:, 0]]
    v1 = pc[faces[:, 1]]
    v2 = pc[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    n_u = n / np.maximum(n_len, 1e-8)

    z_tri = (pc[faces[:, 0], 2] + pc[faces[:, 1], 2] + pc[faces[:, 2], 2]) / 3.0
    z_min_tri = np.minimum(np.minimum(pc[faces[:, 0], 2], pc[faces[:, 1], 2]), pc[faces[:, 2], 2])
    u_f = u[faces]
    v_f = v[faces]
    in_vp = (
        (u_f.max(axis=1) >= 0.0) & (u_f.min(axis=1) < float(W))
        & (v_f.max(axis=1) >= 0.0) & (v_f.min(axis=1) < float(H))
    )
    # Do `mesh_mask` rasterizujeme bez back-face cullingu -> zadní stěna hlavy geometricky zavře oční důlky,
    # nosní dírky i ústa, zatímco skutečné mezery mezi pažemi/trupem a nohama zůstanou zachovány.
    all_vis = (z_min_tri > 0.15) & in_vp
    front = (n_u[:, 2] < 0.0) & all_vis
    f_idx = np.where(front)[0]
    order = f_idx[np.argsort(-z_tri[f_idx])]
    back_idx = np.where(all_vis & (~front))[0]

    light = np.array([-0.22, -0.42, -0.88], dtype=np.float32)
    light /= np.linalg.norm(light)
    ndotl = np.clip(np.einsum("fi,i->f", n_u[order], light), 0.0, 1.0)
    shade = (0.30 + 0.70 * ndotl).astype(np.float32)

    pts2d = np.stack([u, v], axis=-1)
    tri_pts_f = pts2d[faces[order]]

    clay_base = np.array([150.0, 185.0, 225.0], dtype=np.float32)
    clay_shaded = np.clip(clay_base[None, :] * shade[:, None], 0, 255).astype(np.uint8)
    shade_u8 = np.clip(shade * 255.0, 0, 255).astype(np.uint8)

    mesh_mask = np.zeros((H, W), dtype=np.uint8)
    clay_img = np.zeros((H, W, 3), dtype=np.uint8)
    shade_img = np.zeros((H, W), dtype=np.uint8)

    x_hi, y_hi = float(W - 1), float(H - 1)
    for pf in pts2d[faces[back_idx]]:
        if (pf[:, 0].min() < 0.0) or (pf[:, 0].max() > x_hi) or (pf[:, 1].min() < 0.0) or (pf[:, 1].max() > y_hi):
            pts = _clip_poly_to_viewport(pf, W, H)
            if len(pts) < 3:
                continue
        else:
            pts = np.round(pf).astype(np.int32)
        cv2.fillConvexPoly(mesh_mask, pts, 255)

    for k in range(len(order)):
        pf = tri_pts_f[k]
        if (pf[:, 0].min() < 0.0) or (pf[:, 0].max() > x_hi) or (pf[:, 1].min() < 0.0) or (pf[:, 1].max() > y_hi):
            pts = _clip_poly_to_viewport(pf, W, H)
            if len(pts) < 3:
                continue
        else:
            pts = np.round(pf).astype(np.int32)
        cv2.fillConvexPoly(mesh_mask, pts, 255)
        c_cl = clay_shaded[k]
        cv2.fillConvexPoly(clay_img, pts, (int(c_cl[0]), int(c_cl[1]), int(c_cl[2])))
        cv2.fillConvexPoly(shade_img, pts, int(shade_u8[k]))

    # Vyhlazení 3D Lambertovy mapy uvnitř meshe -> nulové flat fazetky!
    smooth_shade = cv2.GaussianBlur(shade_img.astype(np.float32) / 255.0, (9, 9), 0)
    return mesh_mask, clay_img, smooth_shade


def _render_video_overlays(
    video_path: pathlib.Path,
    clip: MotionClip,
    Aw_world: np.ndarray,
    Bw_world: np.ndarray,
    R_cap: np.ndarray,
    pts_world: np.ndarray,
    edges: list[list[int]],
    cam_fx: np.ndarray,
    cam_fy: np.ndarray,
    cam_cx: np.ndarray,
    cam_cy: np.ndarray,
    R_cw_seq: np.ndarray | None,
    t_cw_seq: np.ndarray | None,
    kp2d_det: np.ndarray | None,
    kp2d_score: np.ndarray | None,
    overlay_dir: pathlib.Path,
    textured_dir: pathlib.Path | None = None,
    aligned_dir: pathlib.Path | None = None,
    dqs_V: np.ndarray | None = None,
    dqs_F: np.ndarray | None = None,
    max_width: int = 640,
) -> tuple[list[str], list[str], list[str], list[list[list[float]]], dict]:
    """Vyrenderuje srovnávací snímky videa (outline + kostra) a 1:1 zarovnaný náhled avatara ve stejné pozici/velikosti."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [], [], [[] for _ in range(clip.T)], {"iou": 0.0, "kp_err_px": 0.0, "frame_iou": [], "frame_kp_err": []}

    overlay_dir.mkdir(parents=True, exist_ok=True)
    for old in overlay_dir.glob("f_*.jpg"):
        old.unlink(missing_ok=True)
    if textured_dir is not None:
        textured_dir.mkdir(parents=True, exist_ok=True)
        for old in textured_dir.glob("t_*.jpg"):
            old.unlink(missing_ok=True)
    if aligned_dir is not None:
        aligned_dir.mkdir(parents=True, exist_ok=True)
        for old in aligned_dir.glob("a_*.jpg"):
            old.unlink(missing_ok=True)

    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    aligned_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = []
    iou_vals: list[float] = []
    kp_err_vals: list[float] = []
    frame_iou_list: list[float] = []
    frame_kp_list: list[float] = []
    gt_masks_list: list[np.ndarray] = []
    uv_kp_scaled_list: list[np.ndarray] = []
    grays_list: list[np.ndarray] = []
    # 0) Načtení přesných GT masek: priorita 1 = cache (`data/masks/<video>` nebo `ithaca-avatar4`), priorita 2 = ONNX `u2net_human_seg`
    a4_gt_map: dict[int, np.ndarray] = {}
    gt_src_map: dict[int, str] = {}
    try:
        from avatar_one.sdk.nn.masks import extract_foreground_masks, extract_mask_contours, filter_disconnected_by_pose

        v_stem_a4 = pathlib.Path(video_path).stem
        want_fr = sorted({int(f) for f in clip.frames})
        kp2d_map: dict[int, np.ndarray] | None = None
        if kp2d_det is not None:
            kp2d_map = {int(clip.frames[ti]): kp2d_det[ti] for ti in range(min(clip.T, len(kp2d_det)))}
        fg = extract_foreground_masks(
            video_path, want_fr, max_width=max_width, prefer_outline=True,
            kp2d_by_frame=kp2d_map, threads=4, video_stem=v_stem_a4,
        )
        src_lbl = "masks.npz" if fg.source == "cache" else ("ONNX-GT" if fg.source == "onnx" else "GrabCut-GT")
        for fi_k, mf_k in fg.masks.items():
            a4_gt_map[int(fi_k)] = mf_k
            gt_src_map[int(fi_k)] = src_lbl
    except Exception:
        extract_mask_contours = None  # type: ignore[assignment]
        a4_gt_map = {}
        gt_src_map = {}

    try:
        for t in range(clip.T):
            f_num = int(clip.frames[t])
            is_mir = bool(clip.meta.get("orig_and_mirror", False)) and (t >= int(clip.meta.get("orig_frames", clip.T)))
            t_src = (t - int(clip.meta.get("orig_frames", 0))) if is_mir else t
            t_cam = min(t_src, len(cam_fx) - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                overlay_paths.append("")
                textured_paths.append("")
                aligned_paths.append("")
                outlines_2d.append([])
                frame_iou_list.append(0.0)
                frame_kp_list.append(0.0)
                continue

            if is_mir:
                bgr = cv2.flip(bgr, 1)
            H0, W0 = bgr.shape[:2]
            scale = min(1.0, float(max_width) / max(W0, 1))
            W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
            src_img = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
            grays_list.append(cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY))
            img = src_img.copy()

            if R_cw_seq is not None and t_cw_seq is not None:
                R_cw = R_cw_seq[t_cam]
                t_cw = t_cw_seq[t_cam]
                if is_mir:
                    Mx = np.diag([-1.0, 1.0, 1.0])
                    R_cw = Mx @ R_cw @ Mx
                    t_cw = Mx @ t_cw
                    # Kompenzace posunu středu (X, Z) z concat_orig_and_mirror_clip
                    dx_m = float(clip.meta.get("mirror_shift_x", 0.0))
                    dz_m = float(clip.meta.get("mirror_shift_z", 0.0))
                    t_cw = t_cw - R_cw @ np.array([dx_m, 0.0, dz_m], dtype=float)
            else:
                R_cw = np.diag([-1.0, -1.0, 1.0])
                t_cw = np.zeros(3)
            fx, fy = float(cam_fx[t_cam]), float(cam_fy[t_cam])
            cx = (float(W0) - float(cam_cx[t_cam])) if is_mir else float(cam_cx[t_cam])
            cy = float(cam_cy[t_cam])

            def _proj(pw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pc = np.asarray(pw, float) @ R_cw.T + t_cw
                z = np.maximum(pc[:, 2], 1e-4)
                uv = np.stack([fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], axis=-1)
                return uv, pc[:, 2]

            # 1) Skutecny 3D DQS lidsky mesh (5061 vrcholu) pokud je dostupny, jinak fallback na kapsle
            try:
                from avatar_one.sdk.fit.body_shape import extract_clean_silhouette
            except ImportError:
                extract_clean_silhouette = None

            clay_img = None
            smooth_shade = None
            if dqs_V is not None and dqs_F is not None:
                mask, clay_img, smooth_shade = _rasterize_dqs_mesh(
                    dqs_V[t], dqs_F, R_cw, t_cw, fx, fy, cx, cy, scale, W, H,
                )
            else:
                mask = np.zeros((H, W), dtype=np.uint8)
                uv_a, z_a = _proj(Aw_world[t])
                uv_b, z_b = _proj(Bw_world[t])
                for c_i in range(len(R_cap)):
                    z_m = 0.5 * (float(z_a[c_i]) + float(z_b[c_i]))
                    if min(float(z_a[c_i]), float(z_b[c_i])) <= 0.15 or z_m <= 0.2 or not (np.isfinite(uv_a[c_i]).all() and np.isfinite(uv_b[c_i]).all()):
                        continue
                    rad_px = max(2, min(max(W, H), int(round(float(R_cap[c_i]) * fx / z_m * scale))))
                    pa = (int(round(uv_a[c_i, 0] * scale)), int(round(uv_a[c_i, 1] * scale)))
                    pb = (int(round(uv_b[c_i, 0] * scale)), int(round(uv_b[c_i, 1] * scale)))
                    ok_l, pa_c, pb_c = cv2.clipLine((-rad_px, -rad_px, W + 2 * rad_px, H + 2 * rad_px), pa, pb)
                    if not ok_l:
                        continue
                    cv2.line(mask, pa_c, pb_c, 255, thickness=max(2, 2 * rad_px), lineType=cv2.LINE_AA)
                    if -rad_px <= pa[0] <= W + rad_px and -rad_px <= pa[1] <= H + rad_px:
                        cv2.circle(mask, pa, rad_px, 255, -1, lineType=cv2.LINE_AA)
                    if -rad_px <= pb[0] <= W + rad_px and -rad_px <= pb[1] <= H + rad_px:
                        cv2.circle(mask, pb, rad_px, 255, -1, lineType=cv2.LINE_AA)

            # Presny obrys postavy z videa (ground truth):
            # priorita 1 = cache (`masks.npz` / `outline.npz`), priorita 2 = ONNX `u2net_human_seg`, priorita 3 = GrabCut fallback
            gt_contours_list: list[np.ndarray] = []
            src_tag = gt_src_map.get(f_num, "GrabCut-GT")
            if f_num in a4_gt_map:
                gm_raw = a4_gt_map[f_num]
                gt_mask = (cv2.resize(gm_raw.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
                if is_mir:
                    gt_mask = cv2.flip(gt_mask, 1)
                if extract_mask_contours is not None:
                    gt_contours_list = extract_mask_contours(gt_mask, min_hole_area=20.0, smooth_win=2)
                else:
                    cs_gt, _ = cv2.findContours(gt_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    gt_contours_list = [c.reshape(-1, 2).astype(np.float32) for c in cs_gt if cv2.contourArea(c) >= 20.0]
                inter = float(np.logical_and(mask > 0, gt_mask > 0).sum())
                union = float(np.logical_or(mask > 0, gt_mask > 0).sum())
                iou_pct = (100.0 * inter / union) if union > 50.0 else 0.0
            elif extract_clean_silhouette is not None:
                gt_mask, gt_spline = extract_clean_silhouette(src_img, hint_mask=None)
                if len(gt_spline) >= 8:
                    gt_contours_list = [gt_spline.astype(np.float32)]
                inter = float(np.logical_and(mask > 0, gt_mask > 0).sum())
                union = float(np.logical_or(mask > 0, gt_mask > 0).sum())
                iou_pct = (100.0 * inter / union) if union > 50.0 else 0.0
            else:
                gt_mask = mask
                iou_pct = 0.0
            gt_masks_list.append((gt_mask > 0).astype(np.uint8))

            # Průhledný stínovaný 3D mesh přes video + MODRÝ přesný obrys videa (vč. vnitřních děr) + ZELENÝ obrys DQS meshe
            tint = img.copy()
            if clay_img is not None:
                m_on = mask > 0
                tint[m_on] = (tint[m_on].astype(np.float32) * 0.64 + clay_img[m_on].astype(np.float32) * 0.36).astype(np.uint8)
            else:
                tint[mask > 0] = (tint[mask > 0].astype(np.float32) * 0.76 + np.array([220, 180, 30], np.float32) * 0.24).astype(np.uint8)
            img = tint

            if gt_contours_list:
                polys_gt = [np.round(c).astype(np.int32).reshape(-1, 1, 2) for c in gt_contours_list if len(c) >= 3]
                if polys_gt:
                    cv2.polylines(img, polys_gt, True, (255, 145, 40), 2, lineType=cv2.LINE_AA)

            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (60, 235, 130), 2, lineType=cv2.LINE_AA)

            # Zjednodušená normalizovaná kontura pro vektorový 2D/3D náhled
            best_poly: list[list[float]] = []
            if contours:
                big = max(contours, key=cv2.contourArea)
                eps = 0.006 * cv2.arcLength(big, True)
                approx = cv2.approxPolyDP(big, eps, True).reshape(-1, 2)
                best_poly = [[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in approx]
            outlines_2d.append(best_poly)

            # 2) Projekce 3D kostry
            uv_kp, z_kp = _proj(pts_world[t])
            uv_kp_scaled_list.append((uv_kp * scale).astype(np.float32))
            for i, j in edges:
                if z_kp[i] > 0.2 and z_kp[j] > 0.2 and np.isfinite(uv_kp[i]).all() and np.isfinite(uv_kp[j]).all():
                    p1 = (int(round(uv_kp[i, 0] * scale)), int(round(uv_kp[i, 1] * scale)))
                    p2 = (int(round(uv_kp[j, 0] * scale)), int(round(uv_kp[j, 1] * scale)))
                    cv2.line(img, p1, p2, (40, 210, 70), 2, lineType=cv2.LINE_AA)

            # 3) 2D detekce z videa (červené tečky) pro přímé srovnání
            err_px_list = []
            if kp2d_det is not None and kp2d_score is not None and t < len(kp2d_det):
                for ki in range(min(kp2d_det.shape[1], len(uv_kp))):
                    if kp2d_score[t, ki] > 0.35 and np.isfinite(kp2d_det[t, ki]).all():
                        du, dv = float(kp2d_det[t, ki, 0]), float(kp2d_det[t, ki, 1])
                        if not (0.0 <= du <= float(W0) and 0.0 <= dv <= float(H0)):
                            continue
                        cv2.circle(img, (int(round(du * scale)), int(round(dv * scale))), 3, (50, 60, 255), -1, lineType=cv2.LINE_AA)
                        if np.isfinite(uv_kp[ki]).all():
                            err_px_list.append(float(np.hypot(du - uv_kp[ki, 0], dv - uv_kp[ki, 1])))

            med_err = float(np.median(err_px_list)) if err_px_list else 0.0
            err_txt = f" | kp {med_err:.1f}px" if err_px_list else ""
            if err_px_list:
                kp_err_vals.append(med_err)
            if iou_pct > 0:
                iou_vals.append(float(iou_pct) / 100.0)
            frame_iou_list.append(round(float(iou_pct), 1))
            frame_kp_list.append(round(med_err, 2))
            iou_txt = f" | IoU {iou_pct:.1f}%" if iou_pct > 0 else ""
            cv2.rectangle(img, (0, 0), (W, 28), (22, 26, 34), -1)
            cv2.putText(img, f"VIDEO fr {f_num} ({clip.solver}, {src_tag}){iou_txt}{err_txt}", (10, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 246, 255), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, H - 22), (W, H), (22, 26, 34), -1)
            cv2.putText(img, "blue=GT spline  green=3D avatar  red=2D det", (10, H - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

            out_jpg = overlay_dir / f"f_{t:04d}.jpg"
            cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            overlay_paths.append(str(out_jpg.resolve()))

            # 3b) Tříbarevný obrys (Contour) přesně podle ithaca-avatar4/video_eval.py:
            #     C_MATCH=(110,110,110) šedě | C_GT=(230,120,40) modře | C_ERR=(40,40,230) červeně
            if aligned_dir is not None:
                al_full = np.zeros((H, W, 3), dtype=np.uint8)
                m_fit = mask > 0
                m_gt = gt_mask > 0
                al_full[m_gt & (~m_fit)] = (230, 120, 40)    # C_GT: modře ground truth bez modelu
                al_full[m_fit & (~m_gt)] = (40, 40, 230)     # C_ERR: červeně error (model mimo postavu)
                al_full[m_fit & m_gt] = (110, 110, 110)      # C_MATCH: šedě shoda model = ground truth

                # Tight-crop kolem postavy (stejně čitelný jako rozdil_m2y_obrys.mp4) se zachováním poměru stran
                union_m = m_fit | m_gt
                ys_u, xs_u = np.where(union_m)
                if len(ys_u) >= 20:
                    y0 = max(0, int(ys_u.min()) - int(0.08 * H))
                    y1 = min(H, int(ys_u.max()) + int(0.08 * H))
                    bh = max(32, y1 - y0)
                    cx_u = 0.5 * (float(xs_u.min()) + float(xs_u.max()))
                    bw = max(int(xs_u.max() - xs_u.min() + 0.16 * W), int(bh * 0.72))
                    x0 = max(0, int(round(cx_u - 0.5 * bw)))
                    x1 = min(W, x0 + bw)
                    x0 = max(0, x1 - bw)
                    al_img = al_full[y0:y1, x0:x1].copy()
                    # Přiměřená šířka pro čitelnou legendu
                    if al_img.shape[1] < 320:
                        pad_l = (320 - al_img.shape[1]) // 2
                        pad_r = 320 - al_img.shape[1] - pad_l
                        al_img = cv2.copyMakeBorder(al_img, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                else:
                    al_img = al_full

                aH, aW = al_img.shape[:2]
                # Pravý doplňkový panel: 32 vodorovných řezů zarovnaných 1:1 s [y0, y1] siluety vlevo!
                # Vlevo modře = chybějící GT (FN), vpravo červeně = přečnívající model (FP) — horizontální posun se nevyruší.
                sl_w = 116
                sl_panel = np.full((aH, sl_w, 3), 14, dtype=np.uint8)
                y0_sl = y0 if len(ys_u) >= 20 else 0
                y1_sl = y1 if len(ys_u) >= 20 else H
                span_sl = max(1, y1_sl - y0_sl)
                cx_bar = sl_w // 2
                cv2.line(sl_panel, (cx_bar, 0), (cx_bar, aH - 1), (65, 70, 80), 1)
                hp_ref = max(float(span_sl), 24.0)
                for k_s in range(32):
                    ry0 = int(y0_sl + k_s * span_sl / 32)
                    ry1 = max(ry0 + 1, int(y0_sl + (k_s + 1) * span_sl / 32))
                    mf_s = m_fit[ry0:ry1]
                    mg_s = m_gt[ry0:ry1]
                    if not (mf_s.any() or mg_s.any()):
                        continue
                    sh_s = max(1.0, float(ry1 - ry0))
                    fn_pct = 100.0 * float((mg_s & (~mf_s)).sum()) / (sh_s * hp_ref)
                    fp_pct = 100.0 * float((mf_s & (~mg_s)).sum()) / (sh_s * hp_ref)
                    by0 = int(k_s * aH / 32)
                    by1 = max(by0 + 1, int((k_s + 1) * aH / 32) - 1)
                    if fn_pct <= 1.2 and fp_pct <= 1.2:
                        cv2.rectangle(sl_panel, (cx_bar - 3, by0), (cx_bar + 3, by1), (110, 110, 110), -1)
                    else:
                        if fn_pct > 1.2:
                            bw_fn = int(round(np.clip(fn_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                            if bw_fn >= 1:
                                cv2.rectangle(sl_panel, (cx_bar - bw_fn, by0), (cx_bar, by1), (230, 120, 40), -1)
                        if fp_pct > 1.2:
                            bw_fp = int(round(np.clip(fp_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                            if bw_fp >= 1:
                                cv2.rectangle(sl_panel, (cx_bar, by0), (cx_bar + bw_fp, by1), (40, 40, 230), -1)
                cv2.putText(sl_panel, "32 rezu", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 195, 210), 1, cv2.LINE_AA)
                body_comb = np.hstack([al_img, sl_panel])
                cW = body_comb.shape[1]
                hdr_bar = np.full((24, cW, 3), 18, dtype=np.uint8)
                cv2.putText(hdr_bar, f"OBRYS fr {f_num} ({clip.solver}, {src_tag}){iou_txt}{err_txt}", (6, 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
                leg_bar = np.full((24, cW, 3), 25, dtype=np.uint8)
                lx = 6
                for col_b, txt_b in (((110, 110, 110), "shoda=GT"), ((230, 120, 40), "GT bez modelu"), ((40, 40, 230), "error: mimo")):
                    cv2.rectangle(leg_bar, (lx, 7), (lx + 10, 17), col_b, -1)
                    cv2.putText(leg_bar, txt_b, (lx + 14, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
                    lx += 14 + int(len(txt_b) * 6.8) + 10
                al_out = np.vstack([hdr_bar, body_comb, leg_bar])
                al_jpg = aligned_dir / f"a_{t:04d}.jpg"
                cv2.imwrite(str(al_jpg), al_out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                aligned_paths.append(str(al_jpg.resolve()))

            # 4) Fotorealistický 3D DQS pohled s HLADKÝM pixelovým texturováním a 3D stínováním (0 fazetek, 0 bílých okrajů!)
            if textured_dir is not None:
                studio = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
                gy0 = int(H * 0.80)
                for gy in range(gy0, H, 18):
                    cv2.line(studio, (0, gy), (W, gy), (40, 48, 62), 1, cv2.LINE_AA)
                for gx in range(0, W, 36):
                    cv2.line(studio, (gx, gy0), (gx, H), (40, 48, 62), 1, cv2.LINE_AA)

                # Průnik přesné masky postavy z videa a DQS meshe -> ostrý fotorealistický okraj bez bílého pozadí
                fg_clean = (gt_mask > 0).astype(np.uint8) if (gt_mask > 0).sum() > 200 else (mask > 0).astype(np.uint8)
                if smooth_shade is not None:
                    # Kde je DQS mesh, aplikuj hladké 3D Lambertovo stínování; jinde neutrální 0.92
                    sh = np.where(mask > 0, 0.72 + 0.36 * smooth_shade, 0.92)[..., None]
                else:
                    sh = np.ones((H, W, 1), dtype=np.float32)
                fg_lit = np.clip(src_img.astype(np.float32) * sh, 0, 255).astype(np.uint8)
                alpha = cv2.GaussianBlur(fg_clean.astype(np.float32), (3, 3), 0)[..., None]
                studio = np.clip(studio.astype(np.float32) * (1.0 - alpha) + fg_lit.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

                cv2.rectangle(studio, (0, 0), (W, 28), (18, 22, 30), -1)
                cv2.putText(studio, f"Photoreal DQS 3D | frame {f_num}{iou_txt}", (10, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
                out_tex = textured_dir / f"t_{t:04d}.jpg"
                cv2.imwrite(str(out_tex), studio, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                textured_paths.append(str(out_tex.resolve()))
            else:
                textured_paths.append("")
    finally:
        cap.release()
    stats = {
        "iou": round(float(np.mean(iou_vals)), 4) if iou_vals else 0.0,
        "kp_err_px": round(float(np.median(kp_err_vals)), 2) if kp_err_vals else 0.0,
        "frame_iou": frame_iou_list,
        "frame_kp_err": frame_kp_list,
        "gt_masks": gt_masks_list,
        "uv_kp_scaled": uv_kp_scaled_list,
        "grays": grays_list,
    }
    return overlay_paths, textured_paths, aligned_paths, outlines_2d, stats


def export_clip_preview(
    tpl: Template,
    clip: MotionClip,
    out_path: pathlib.Path | str,
    face_seq: list[dict] | None = None,
    gestures: list[dict] | None = None,
    label: str = "",
    arrays_npz: pathlib.Path | None = None,
    video_path: pathlib.Path | str | None = None,
    bone_shape: np.ndarray | None = None,
    girth_shape: np.ndarray | None = None,
    head_bank_dir: pathlib.Path | str | None = None,
) -> dict:
    """Vyexportuje 3D klouby, objemové kapsle těla, 2D konturu a volitelně video overlay do `ithaca-preview/1`."""
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T = clip.T
    kp_names = [k.name for k in tpl.keypoints]
    edges = skeleton_edges(tpl)

    # 1) Přesné 3D klouby + 3D kapsle těla (trup, hrudník, hlava, končetiny) ve světovém rámu
    km = KinematicModel(tpl)
    fk = km.fk_batch(clip.root_pos, clip.root_rot, clip.q, clip.height)
    pts_world = fk["K"]  # (T, N_kp, 3)

    R_c = fk["R"][:, km.cap_seg]
    O_c = fk["O"][:, km.cap_seg]
    Aw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_a * clip.height)
    Bw_world = O_c + np.einsum("tcij,cj->tci", R_c, km.cap_b * clip.height)
    R_cap = km.cap_r * clip.height  # (n_cap,)

    # 2) Volitelný render srovnání s reálným videem + 1:1 zarovnaný avatar + kontura (outline)
    overlay_paths: list[str] = []
    textured_paths: list[str] = []
    aligned_paths: list[str] = []
    outlines_2d: list[list[list[float]]] = [[] for _ in range(T)]
    render_stats: dict = {"iou": 0.0, "kp_err_px": 0.0, "frame_iou": [], "frame_kp_err": []}
    R_cw_seq: np.ndarray | None = None
    t_cw_seq: np.ndarray | None = None
    vp_resolved = pathlib.Path(video_path) if video_path else None
    if vp_resolved is None and arrays_npz is not None and arrays_npz.is_file():
        meta_dir = arrays_npz.parent.parent if arrays_npz.parent.name == "segments" else arrays_npz.parent
        v_found = _find_video_for_meta(meta_dir, meta_dir.name)
        if v_found:
            vp_resolved = pathlib.Path(v_found)

    if vp_resolved is not None and vp_resolved.is_file() and arrays_npz is not None and arrays_npz.is_file():
        from scipy.spatial.transform import Rotation

        with np.load(arrays_npz, allow_pickle=False) as d:
            files = set(d.files)
            if "cam_fx" in files and "cam_cx" in files and "cam_cy" in files:
                if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
                    R_hw = Rotation.from_rotvec(np.asarray(d["head_rot_world"], float)).as_matrix()
                    R_hc = Rotation.from_rotvec(np.asarray(d["head_rot_cam"], float)).as_matrix()
                    R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)  # R_hc @ R_hw.T
                    t_hw = np.asarray(d["head_pos_world"], float)
                    t_hc = np.asarray(d["head_pos_cam"], float)
                    t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
                elif {"R_cw", "t_cw"} <= files:
                    R_cw_seq = np.asarray(d["R_cw"], float)
                    t_cw_seq = np.asarray(d["t_cw"], float)
                # Načtení uloženého tvaru těla (per-video `body/shapes/<video>.json` nebo `body/body_shape.json`)
                if bone_shape is None and girth_shape is None:
                    v_stem = vp_resolved.stem
                    bone_shape, girth_shape, _ = resolve_body_shape(
                        base_dir=pathlib.Path(out_path).parent,
                        video_stem=v_stem,
                        strict_video=True,
                    )
                from avatar_one.sdk.fit.body_shape import sanitize_body_shape
                bone_shape, girth_shape = sanitize_body_shape(bone_shape, girth_shape)
                dqs_V, dqs_F = _compute_dqs_mesh(clip, bone=bone_shape, girth=girth_shape)
                overlay_dir = pathlib.Path(out_path).parent / "overlay_frames"
                textured_dir = pathlib.Path(out_path).parent / "textured_frames"
                aligned_dir = pathlib.Path(out_path).parent / "aligned_frames"
                overlay_paths, textured_paths, aligned_paths, outlines_2d, render_stats = _render_video_overlays(
                    video_path=vp_resolved,
                    clip=clip,
                    Aw_world=Aw_world,
                    Bw_world=Bw_world,
                    R_cap=R_cap,
                    pts_world=pts_world,
                    edges=edges,
                    cam_fx=np.asarray(d["cam_fx"], float),
                    cam_fy=np.asarray(d["cam_fy"], float) if "cam_fy" in files else np.asarray(d["cam_fx"], float),
                    cam_cx=np.asarray(d["cam_cx"], float),
                    cam_cy=np.asarray(d["cam_cy"], float),
                    R_cw_seq=R_cw_seq,
                    t_cw_seq=t_cw_seq,
                    kp2d_det=np.asarray(d["kp2d_det"], float) if "kp2d_det" in files else None,
                    kp2d_score=np.asarray(d["kp2d_det_score"], float) if "kp2d_det_score" in files else None,
                    overlay_dir=overlay_dir,
                    textured_dir=textured_dir,
                    aligned_dir=aligned_dir,
                    dqs_V=dqs_V,
                    dqs_F=dqs_F,
                )

    # 3) Zarovnání 3D pohledu 1:1 se směrem kamery videa (čistá Y-rotace -> podlaha zůstává vždy vodorovná!)
    if R_cw_seq is not None and len(R_cw_seq) > 0:
        M_view = _yaw_only_view_matrix(R_cw_seq[0])
    else:
        M_view = _yaw_only_view_matrix(None)

    # 3b) VŽDY vyexportujeme binární 3D mesh `preview_mesh.bin` (`ITHM` v1) pro real-time OpenGL
    #     (Wireframe, Textured Avatar, Contour, Just Meshes — nikdy nezůstane jen kapslový panák!).
    #     Pokud v cílovém adresáři chybí `body_texture_uv.png`, použijeme fallback z editor/ nebo avatars/.
    out_dir_p = pathlib.Path(out_path).parent
    body_uv_path = out_dir_p / "body_texture_uv.png"
    if not body_uv_path.is_file():
        editor_root = out_dir_p.parent.parent if out_dir_p.parent.name == "cache" else out_dir_p
        for cand_uv in (
            editor_root / "body_texture_uv.png",
            editor_root / "avatars" / "avatar_101.png",
            editor_root / "avatars" / "avatar_100.png",
        ):
            if cand_uv.is_file():
                body_uv_path = cand_uv
                break
    rig_p_uv = _find_base_rig()
    mesh_meta_file = ""
    if rig_p_uv is not None:
        try:
            import cv2
            from avatar_one.sdk.fit.texture.body_bake import (
                export_preview_mesh_bin,
                render_textured_dqs_sequence,
            )
            # Načteme uložený tvar těla (s ověřením `video == v_stem`, aby nedošlo k přenosu tvaru jiné osoby!)
            b_sh, g_sh = bone_shape, girth_shape
            if b_sh is None and g_sh is None:
                v_stem_uv = vp_resolved.stem if vp_resolved is not None else (
                    (arrays_npz.parent.parent.name if arrays_npz.parent.name == "segments" else arrays_npz.parent.name)
                    if arrays_npz is not None else None
                )
                b_sh, g_sh, _ = resolve_body_shape(
                    base_dir=out_dir_p,
                    video_stem=v_stem_uv,
                    strict_video=bool(v_stem_uv),
                )
            from avatar_one.sdk.fit.body_shape import sanitize_body_shape
            b_sh, g_sh = sanitize_body_shape(b_sh, g_sh)
            if body_uv_path.is_file():
                tex_bgr = cv2.imread(str(body_uv_path), cv2.IMREAD_COLOR)
                if tex_bgr is not None:
                    textured_paths = render_textured_dqs_sequence(
                        rig_p_uv, tex_bgr, clip,
                        out_dir=out_dir_p / "textured_frames",
                        bone=b_sh, girth=g_sh, M_view=M_view,
                        label=label or clip.solver,
                    )
            target_head_ratio = None
            try:
                from avatar_one.sdk.head_bridge import estimate_head_ratio_from_masks
                target_head_ratio = estimate_head_ratio_from_masks(render_stats.get("gt_masks"))
            except Exception:
                target_head_ratio = None

            mesh_bin_p = out_dir_p / "preview_mesh.bin"
            export_preview_mesh_bin(
                rig_p_uv, clip, mesh_bin_p,
                texture_path=body_uv_path if body_uv_path.is_file() else None,
                bone=b_sh, girth=g_sh, M_view=M_view,
                head_bank_dir=head_bank_dir,
                target_head_to_stature=target_head_ratio,
                arrays_path=arrays_npz,
            )
            mesh_meta_file = str(mesh_bin_p.with_suffix(".json").resolve())
        except Exception:
            pass

    pts_v = np.einsum("ij,tkj->tki", M_view, pts_world)
    Aw_v = np.einsum("ij,tcj->tci", M_view, Aw_world)
    Bw_v = np.einsum("ij,tcj->tci", M_view, Bw_world)

    # Vycentrování na střed klipu v (X, Z) a podlahu Y = 0 (zachová přesný směr a rozsah pohybu!)
    center_xz = pts_v[:, :, [0, 2]].mean(axis=(0, 1))
    min_y = float(np.nanmin(pts_v[:, :, 1]))
    offset = np.array([center_xz[0], min_y, center_xz[1]], dtype=float)
    pts = pts_v - offset[None, None, :]
    Aw = Aw_v - offset[None, None, :]
    Bw = Bw_v - offset[None, None, :]

    # 4) Kontakty chodidel (ukotvení na pásu) + horizontální rychlost kořene v pohledovém rámu (pro nekonečný pás!)
    dt = 1.0 / max(float(clip.fps), 1.0)
    root_v = np.einsum("ij,tj->ti", M_view, clip.root_pos)
    root_xz = root_v[:, [0, 2]]
    root_vel_xz = np.zeros((T, 2), dtype=float)
    if T > 1:
        root_vel_xz[:-1] = np.diff(root_xz, axis=0) / dt
        root_vel_xz[-1] = root_vel_xz[-2]

    if clip.contact_feet is not None and len(clip.contact_feet) == T:
        c_feet = np.asarray(clip.contact_feet, dtype=bool)
    else:
        # Automatická detekce ukotvení levé/pravé nohy z výšky a rychlosti kotníků
        c_feet = np.zeros((T, 2), dtype=bool)
        for side_i, kname in enumerate(("ankle_l", "ankle_r")):
            if kname in kp_names:
                ki = kp_names.index(kname)
                foot_y = pts[:, ki, 1]
                y_low = foot_y < (float(np.percentile(foot_y, 20)) + 0.06)
                v_f = np.zeros(T, dtype=float)
                if T > 1:
                    v_f[:-1] = np.linalg.norm(np.diff(pts[:, ki, :], axis=0), axis=-1) / dt
                    v_f[-1] = v_f[-2]
                c_feet[:, side_i] = y_low & (v_f < 0.35)

    # 4b) Fyzikální diagnostika kvality fitu: Self-Collision Loss (kapsle) + Mapa chůze (stopy L/R na podlaze)
    from avatar_one.sdk.fit.physics_losses import (
        capsule_self_collision_np,
        extract_footprints_and_loss_np,
    )
    _, coll_stats = capsule_self_collision_np(pts, kp_names, height=float(clip.height))
    _, fp_list, foot_stats = extract_footprints_and_loss_np(
        pts, kp_names, contact_feet=c_feet, fps=float(clip.fps), horiz_axes=(0, 2), up_axis=1,
    )
    footprints_out = [
        {
            "frame": int(round(fp["t_mid"])),
            "foot": fp["side"],
            "side": fp["side"],
            "x": fp["x"],
            "z": fp["z"],
            "xz": [fp["x"], fp["z"]],
            "t_start": fp["t_start"],
            "t_end": fp["t_end"],
            "slip_mm": fp["slip_mm"],
        }
        for fp in fp_list
    ]
    footprint_err_mm = round(float(foot_stats["slip_mm"]) + float(foot_stats["linearity_mm"]), 1)

    frames_out = []
    for t in range(T):
        f_face = face_seq[t] if (face_seq is not None and t < len(face_seq)) else {
            "jaw_open": 0.0, "smile": 0.1, "brow_raise": 0.0, "blink": 0.0,
            "gaze_yaw": 0.0, "gaze_pitch": 0.0,
        }
        caps_t = [
            [
                round(float(Aw[t, c, 0]), 4), round(float(Aw[t, c, 1]), 4), round(float(Aw[t, c, 2]), 4),
                round(float(Bw[t, c, 0]), 4), round(float(Bw[t, c, 1]), 4), round(float(Bw[t, c, 2]), 4),
                round(float(R_cap[c]), 4),
            ]
            for c in range(len(R_cap))
        ]
        frame_obj: dict = {
            "frame": int(clip.frames[t]),
            "kp": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pts[t]],
            "capsules": caps_t,
            "contact_feet": [int(bool(c_feet[t, 0])), int(bool(c_feet[t, 1]))],
            "root_vel_xz": [round(float(root_vel_xz[t, 0]), 4), round(float(root_vel_xz[t, 1]), 4)],
            "face": {k: round(float(v), 4) for k, v in f_face.items()},
        }
        if t < len(overlay_paths) and overlay_paths[t]:
            frame_obj["overlay_image"] = overlay_paths[t]
        if t < len(aligned_paths) and aligned_paths[t]:
            frame_obj["aligned_avatar_image"] = aligned_paths[t]
        if t < len(textured_paths) and textured_paths[t]:
            frame_obj["textured_image"] = textured_paths[t]
        if t < len(render_stats.get("frame_iou", [])):
            frame_obj["iou_pct"] = render_stats["frame_iou"][t]
        if t < len(render_stats.get("frame_kp_err", [])):
            frame_obj["kp_err_px"] = render_stats["frame_kp_err"][t]
        if t < len(outlines_2d) and outlines_2d[t]:
            frame_obj["outline_2d"] = outlines_2d[t]
        frames_out.append(frame_obj)

    # 4c) 3D adaptivní vyhlazovací spline křivky kloubů — každý bod má vlastní sílu vyhlazení
    #     odvozenou REVERZNĚ z odečtené plochy konturové siluety mezi sousedními snímky videa!
    joint_splines_out: list[dict] = []
    w_still_fl_diag: np.ndarray | None = None
    if T >= 4:
        try:
            from avatar_one.sdk.fit.physics_losses import (
                compute_grid_pixel_flow_stillness,
                compute_joint_silhouette_dynamics,
                fit_adaptive_3d_joint_splines,
            )
            gt_masks = render_stats.get("gt_masks") or []
            uv_kp_s = render_stats.get("uv_kp_scaled") or []
            vid_grays = render_stats.get("grays") or []
            w_still_fl = np.zeros((T, len(kp_names)), dtype=np.float32)
            if len(gt_masks) == T and len(uv_kp_s) == T:
                uv_arr = np.stack(uv_kp_s, axis=0)  # (T, K, 2) v rozlišení gt_masks
                sil_change, smooth_strength, lam_tk, a_max_tk = compute_joint_silhouette_dynamics(
                    gt_masks,
                    uv_arr,
                    grays=vid_grays if len(vid_grays) == T else None,
                    ref_change=0.12,
                    lam_min=0.04,
                    lam_max=22.0,
                )
                if len(vid_grays) == T:
                    _, w_still_fl = compute_grid_pixel_flow_stillness(
                        vid_grays, uv_arr, silhouette_masks=gt_masks,
                    )
                    w_still_fl_diag = w_still_fl
                    smooth_strength = np.maximum(smooth_strength, w_still_fl)
                    lam_tk = np.maximum(lam_tk, 0.5 + 65.0 * (w_still_fl ** 2)).astype(np.float32)
                    a_max_tk = np.minimum(a_max_tk, 0.15 + 14.0 * (1.0 - w_still_fl)).astype(np.float32)
            else:
                vel = np.zeros((T, len(kp_names)), dtype=np.float32)
                dv = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * float(clip.fps)
                vel[0], vel[-1] = dv[0], dv[-1]
                vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
                sil_change = np.clip(vel / 1.5, 0.0, 1.0).astype(np.float32)
                smooth_strength = (1.0 / (1.0 + (vel / 0.45) ** 2)).astype(np.float32)
                lam_tk = (0.04 * np.power(22.0 / 0.04, smooth_strength)).astype(np.float32)
                a_max_tk = (0.65 + 18.0 * sil_change).astype(np.float32)

            spline_joint_names = (
                "head_top", "wrist_l", "wrist_r", "elbow_l", "elbow_r",
                "ankle_l", "ankle_r", "knee_l", "knee_r", "hip_l", "hip_r",
            )
            t_split = int(clip.meta.get("orig_frames", T)) if clip.meta.get("orig_and_mirror") else T
            segs = [(0, t_split, ""), (t_split, T, "_mirror")] if (0 < t_split < T) else [(0, T, "")]
            for s0, s1, suf in segs:
                if (s1 - s0) < 2:
                    continue
                P_seg_sm = fit_adaptive_3d_joint_splines(
                    pts[s0:s1], lam_tk[s0:s1], a_max_tk=a_max_tk[s0:s1], fps=float(clip.fps), irls_iters=3,
                )
                for jn in spline_joint_names:
                    if jn not in kp_names:
                        continue
                    ji = kp_names.index(jn)
                    P_sm = P_seg_sm[:, ji, :]
                    n_seg = len(P_sm)
                    vc = np.zeros(n_seg, dtype=np.float32)
                    if n_seg >= 3:
                        # Prudká změna rychlosti (zrychlení [m/s²]) na 3D křivce:
                        # tam, kde NENÍ DIS pixel-flow (w_still_fl -> 1), červená svítí už od 1.2 m/s² (falešný pohyb = loss!),
                        # tam, kde pixel-flow JE (skutečný pohyb), jen u extrémních špiček > 4.5 m/s².
                        acc_mps2 = np.linalg.norm(P_sm[2:] - 2.0 * P_sm[1:-1] + P_sm[:-2], axis=-1) * (float(clip.fps) ** 2)
                        ws_seg = w_still_fl[s0:s1, ji][1:-1]
                        thr_seg = 4.5 - 3.3 * ws_seg  # 1.2 m/s² bez pixel-flow vs 4.5 m/s² s pixel-flow
                        vc[1:-1] = np.clip((acc_mps2 - thr_seg) / (6.5 - 3.5 * ws_seg), 0.0, 1.0)
                        vc[0] = vc[1] * 0.5
                        vc[-1] = vc[-2] * 0.5
                    joint_splines_out.append({
                        "name": jn + suf,
                        "mean_smooth": round(float(smooth_strength[s0:s1, ji].mean()), 3),
                        "mean_sil_change": round(float(sil_change[s0:s1, ji].mean()), 3),
                        "smooth_strength": [round(float(s), 3) for s in smooth_strength[s0:s1, ji]],
                        "vel_change": [round(float(v), 3) for v in vc],
                        "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in P_sm],
                    })
            # Pokud má klip prodlouženou spline promítnutého centra těžiště (CoM) na podlaze, vykreslit ji také!
            com_sp_raw = clip.meta.get("com_floor_spline_xz") if isinstance(clip.meta, dict) else None
            if com_sp_raw is not None and len(com_sp_raw) >= 2:
                com_xz_arr = np.asarray(com_sp_raw, dtype=np.float64)
                com_w = np.stack([com_xz_arr[:, 0], np.zeros(len(com_xz_arr)), com_xz_arr[:, 1]], axis=-1)
                com_v = np.einsum("ij,tj->ti", M_view, com_w)
                com_v[:, 0] -= offset[0]
                com_v[:, 1] = 0.015
                com_v[:, 2] -= offset[2]
                joint_splines_out.append({
                    "name": "com_floor_spline",
                    "mean_smooth": 1.0,
                    "mean_sil_change": 0.0,
                    "smooth_strength": [1.0] * len(com_v),
                    "vel_change": [0.0] * len(com_v),
                    "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in com_v],
                })
        except Exception:
            joint_splines_out = []

    # 4d) 7 klíčových 3D diagnostických metrik postoje (Tabulka B) + jednoznačné deterministické fit_id
    import hashlib
    from avatar_one.sdk.fit.physics_losses import compute_3d_posture_diagnostics
    diagnostics_3d = compute_3d_posture_diagnostics(
        pts, clip.q, kp_names, [d.name for d in tpl.dofs],
        w_still_fl=w_still_fl_diag, fps=float(clip.fps),
    )
    h_obj = hashlib.sha1()
    h_obj.update(np.asarray(clip.q, dtype=np.float32).tobytes())
    h_obj.update(np.asarray(clip.root_pos, dtype=np.float32).tobytes())
    h_obj.update(f"{T}:{clip.solver}".encode("utf-8"))
    fit_hash = h_obj.hexdigest()[:6]
    vid_tag = vp_resolved.stem if vp_resolved is not None else (
        (arrays_npz.parent.parent.name if arrays_npz.parent.name == "segments" else arrays_npz.parent.name)
        if arrays_npz is not None else "clip"
    )
    seg_tag = (arrays_npz.name.replace(".arrays.npz", "") if arrays_npz is not None else (label or "demo"))
    solver_tag = str(clip.solver).replace("/", "")
    fit_id = f"{vid_tag}/{seg_tag}@{solver_tag}#{fit_hash}"

    payload = {
        "format": PREVIEW_FORMAT,
        "fit_id": fit_id,
        "label": label or clip.solver,
        "solver": clip.solver,
        "fps": float(clip.fps),
        "n_frames": int(T),
        "iou": render_stats.get("iou", 0.0),
        "iou_pct": round(100.0 * float(render_stats.get("iou", 0.0)), 1),
        "kp_err_px": render_stats.get("kp_err_px", 0.0),
        "collision_mm": round(float(coll_stats["max_pen_mm"]), 1),
        "collision_mean_mm": round(float(coll_stats["mean_pen_mm"]), 1),
        "worst_collision_pair": coll_stats["worst_pair"],
        "footprint_err_mm": footprint_err_mm,
        "foot_slip_mm": foot_stats["slip_mm"],
        "foot_linearity_mm": foot_stats["linearity_mm"],
        "walk_map_score": foot_stats["walk_map_score"],
        "diagnostics_3d": diagnostics_3d,
        "footprints": footprints_out,
        "joint_splines": joint_splines_out,
        "has_video_overlay": bool(any(overlay_paths)),
        "has_textured_preview": bool(any(textured_paths)),
        "mesh_meta_file": mesh_meta_file,
        "pipeline_hash": compute_pipeline_fingerprint(),
        "video_path": str(vp_resolved.resolve()) if (vp_resolved and vp_resolved.is_file()) else "",
        "keypoint_names": kp_names,
        "edges": edges,
        "frames": frames_out,
        "gestures": list(gestures or []),
    }
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Atomický zápis až po zapsání preview_mesh.bin a overlay_frames/ -> GUI nikdy neuvidí napůl zapsaný fit!
    tmp_p = p.with_suffix(p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(p)

    # Registrace do stálého indexu uložených fitů (data/derived/editor/fits_index.json)
    try:
        editor_root = p.parent.parent.parent if p.parent.parent.name == "cache" else p.parent
        idx_p = editor_root / "fits_index.json"
        if idx_p.is_file():
            reg = json.loads(idx_p.read_text(encoding="utf-8"))
        else:
            reg = {"format": "ithaca-fits-index/1", "fits": []}
        fits_list = [f for f in reg.get("fits", []) if isinstance(f, dict) and f.get("preview_path") != str(p.resolve())]
        fits_list.insert(0, {
            "fit_id": fit_id,
            "label": str(label or clip.solver),
            "solver": str(clip.solver),
            "frames": int(T),
            "iou_pct": payload["iou_pct"],
            "kp_err_px": payload["kp_err_px"],
            "has_video_overlay": payload["has_video_overlay"],
            "preview_path": str(p.resolve()),
            "mesh_meta_file": mesh_meta_file,
        })
        reg["fits"] = fits_list[:64]
        tmp_idx = idx_p.with_suffix(".json.tmp")
        tmp_idx.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_idx.replace(idx_p)
    except Exception:
        pass
    return payload


def scan_available_clips(search_roots: list[pathlib.Path]) -> dict:
    """Najde dostupné reálné `.arrays.npz` klipy a odpovídající videa pro výběr v editoru."""
    seen: set[str] = set()
    clips: list[dict] = []

    for root in search_roots:
        if not root.exists():
            continue
        for npz_p in sorted(root.rglob("*.arrays.npz")):
            rp = str(npz_p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            seg_name = npz_p.name.replace(".arrays.npz", "")
            video_name = npz_p.parent.parent.name if npz_p.parent.name == "segments" else npz_p.parent.name
            meta_dir = npz_p.parent.parent if npz_p.parent.name == "segments" else npz_p.parent
            video_path = _find_video_for_meta(meta_dir, video_name, extra_root=root)

            n_frames = 0
            has_head = False
            locomotion_m = 0.0
            head_yaw_span_deg = 0.0
            has_q_fit = False
            try:
                with np.load(npz_p, allow_pickle=False) as d:
                    files = set(d.files)
                    has_q_fit = "q_fit" in files
                    key = next((k for k in ("q_fit", "q_track", "q", "frame", "frames") if k in files), None)
                    if key:
                        n_frames = int(d[key].shape[0])
                    has_head = "head_pos_cam" in files
                    rp_k = "root_pos_fit" if "root_pos_fit" in files else ("root_pos" if "root_pos" in files else None)
                    if rp_k and len(d[rp_k]) > 1:
                        rp_arr = np.asarray(d[rp_k], float)
                        locomotion_m = float(np.linalg.norm(rp_arr[-1, [0, 2]] - rp_arr[0, [0, 2]]))
                    if "head_rot_cam" in files and len(d["head_rot_cam"]) > 1:
                        hrc = np.asarray(d["head_rot_cam"], float)
                        head_yaw_span_deg = float(np.degrees(np.ptp(hrc[:, 1])))
            except Exception:
                continue

            # Automatická klasifikace segmentu podle povahy pro 5-krokový editor
            if has_head and head_yaw_span_deg >= 35.0 and locomotion_m < 0.75:
                category = "face_head"
                rec = ["fit-head", "face-mimic"]
            elif locomotion_m >= 0.35 or n_frames >= 70:
                category = "body_motion"
                rec = ["fit-motion", "train-nn", "treadmill"]
            else:
                category = "gesture"
                rec = ["fit-body", "gestures"]

            score = 35
            if n_frames >= 30:
                score += 20
            if has_q_fit:
                score += 20
            if has_head:
                score += 15
            if video_path:
                score += 10

            clips.append({
                "id": f"{video_name}/{seg_name}",
                "video": video_name,
                "segment": seg_name,
                "frames": n_frames,
                "category": category,
                "quality_score": min(100, score),
                "locomotion_m": round(locomotion_m, 3),
                "head_yaw_span_deg": round(head_yaw_span_deg, 1),
                "recommended_for": rec,
                "has_head_pose": has_head,
                "arrays_path": rp,
                "meta_dir": str(meta_dir.resolve()),
                "video_path": video_path,
            })

    return {
        "format": CLIP_INDEX_FORMAT,
        "count": len(clips),
        "clips": clips,
    }
