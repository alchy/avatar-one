"""Samostatné testy modulu `avatar_one.sdk.nn` (FitNet, torch FK, refine, predict_clip -> MotionClip)."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.core import MotionClip, Pose, keypoint_positions, load_template
from avatar_one.sdk.nn import (
    Kin, Mesh, build_model, clean_detections, predict_clip, prepare_clip_inputs,
    refine_segment, rotvec_to_R, solve_root_ls, teacher_loss, train_step_teacher, viterbi,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
TPL = load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def test_torch_kin_matches_sdk_core():
    kin = Kin(TPL)
    rng = np.random.default_rng(11)
    lo, hi = TPL.rom
    for _ in range(5):
        q = rng.uniform(lo * 0.5, hi * 0.5)
        rv = rng.normal(scale=0.5, size=3)
        rp = rng.normal(scale=0.5, size=3)
        H = 1.72
        ref = keypoint_positions(TPL, Pose(rp, rv, q, H))
        qt = torch.tensor(q, dtype=torch.float32)[None]
        Rt = rotvec_to_R(torch.tensor(rv, dtype=torch.float32)[None])
        pt = torch.tensor(rp, dtype=torch.float32)[None]
        Ht = torch.tensor([H], dtype=torch.float32)
        Rw, Pw, sf = kin.fk(Rt, pt, qt, Ht)
        kp = kin.keypoints(Rw, Pw, sf, Ht)[0].numpy()
        assert np.allclose(kp, ref, atol=1e-5)


def test_viterbi_blocks_180_flip():
    T, K = 6, 2
    cost = np.zeros((T, K), dtype=np.float32)
    cost[:3, 0] = 0.0
    cost[:3, 1] = 2.0
    cost[3:, 0] = 0.5  # mírně dražší emise, ale bez skoku R
    cost[3:, 1] = 0.0
    q = np.zeros((T, K, 40), dtype=np.float32)
    order = np.zeros((T, K, 6), dtype=bool)
    R = np.zeros((T, K, 3, 3), dtype=np.float32)
    R[:, 0] = np.eye(3)
    R[:, 1] = np.diag([-1.0, 1.0, -1.0])  # otočeno o 180° kolem Y
    path = viterbi(cost, q, order, w_q=1.0, w_o=2.0, R_hyp=R, w_r=2.0)
    assert np.all(path == 0)


def test_clean_detections_and_telephoto_root_ls():
    kin = Kin(TPL)
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = 12
    q = np.zeros((T, 40), dtype=np.float32)
    R = np.tile(np.diag([1.0, -1.0, -1.0]).astype(np.float32), (T, 1, 1))
    pel_gt = np.tile(np.array([0.8, -0.1, 20.0], dtype=np.float32), (T, 1))
    f_t = np.full(T, 4000.0, dtype=np.float32)
    cx_t = np.full(T, 960.0, dtype=np.float32)
    cy_t = np.full(T, 540.0, dtype=np.float32)
    Rw, Pw, sf = kin.fk(torch.tensor(R), torch.zeros(T, 3), torch.tensor(q), torch.full((T,), 1.70))
    kp_loc = (kin.keypoints(Rw, Pw, sf, torch.full((T,), 1.70)) - Pw[:, :1]).numpy()
    X = kp_loc + pel_gt[:, None, :]
    uv = np.stack([f_t[:, None] * X[..., 0] / X[..., 2] + cx_t[:, None],
                   f_t[:, None] * X[..., 1] / X[..., 2] + cy_t[:, None]], -1)
    sc = np.ones((T, 25), dtype=np.float32)
    # vložit 1snímkový výkyv
    uv_noisy = uv.copy()
    uv_noisy[5, ix["wrist_l"]] += np.array([250.0, -200.0], dtype=np.float32)
    uv_c, w_c = clean_detections(uv_noisy, sc, ix)
    assert w_c[5, ix["wrist_l"]] == 0.0
    pel_est = solve_root_ls(kp_loc, uv_c, w_c, f_t, cx_t, cy_t, lam_smooth=0.0)
    assert np.allclose(pel_est, pel_gt, atol=1e-2)


def test_refine_and_predict_clip_returns_motion_clip():
    torch.set_num_threads(1)
    kin = Kin(TPL)
    m = build_model("gru", "vec").eval()
    T = 16
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-200, 200, 25)[None, :]
    sc = np.ones((T, 25), dtype=np.float32)
    mc = predict_clip(
        kp2d, sc, np.full(T, 1200.0), np.full(T, 960.0), np.full(T, 540.0),
        m, kin=kin, fps=30.0, refine_steps=5,
        ground_R=Rotation.from_euler("x", 0.05).as_matrix(),
    )
    assert mc.q.shape == (T, 40)
    assert mc.root_pos.shape == (T, 3)
    assert mc.root_rot.shape == (T, 3)
    assert mc.contact_pts.shape == (T, 4)
    assert mc.contact_feet.shape == (T, 2)
    assert mc.solver == "fitnet/1+refine"


def test_mesh_dqs_and_reshape_standalone():
    kin = Kin(TPL)
    n_v, n_s = 12, kin.nseg
    rng = np.random.default_rng(3)
    V0 = rng.normal(scale=0.2, size=(n_v, 3)).astype(np.float32)
    W = np.zeros((n_v, n_s), dtype=np.float32)
    W[np.arange(n_v), np.arange(n_v) % n_s] = 1.0
    F = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int64)
    me = Mesh.from_arrays(V0, W, F, np.zeros(40, np.float32), 1.70, kin)
    R = torch.eye(3)[None]
    p = torch.zeros(1, 3)
    q = torch.zeros(1, 40)
    H = torch.tensor([1.70])
    V_rest = me.vertices(R, p, q, H)
    assert V_rest.shape == (1, n_v, 3)
    assert torch.allclose(V_rest[0], torch.tensor(V0), atol=1e-5)
    # translace kořene posune celý mesh o přesně t
    t_shift = torch.tensor([[0.3, -0.2, 1.5]])
    V_shifted = me.vertices(R, t_shift, q, H)
    assert torch.allclose(V_shifted - V_rest, t_shift[:, None, :], atol=1e-5)
    N = me.normals(V_rest)
    assert N.shape == (1, n_v, 3) and torch.isfinite(N).all()


def test_teacher_loss_and_train_step():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    kin = Kin(TPL)
    m = build_model("gru", "vec")
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    T = 10
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-150, 150, 25)[None, :]
    sc = np.ones((T, 25), dtype=np.float32)
    inp = prepare_clip_inputs(kp2d, sc, np.full(T, 1200.0), np.full(T, 960.0), np.full(T, 540.0), kin)
    mc = MotionClip(
        frames=np.arange(T), fps=30.0, q=np.zeros((T, 40)),
        root_pos=np.zeros((T, 3)), root_rot=np.zeros((T, 3)),
        contact_pts=np.ones((T, 4), dtype=np.uint8),
        contact_feet=np.ones((T, 2), dtype=np.uint8),
        solver="spacetime/1",
    )
    l1 = train_step_teacher(m, opt, inp, mc, kin)
    for _ in range(4):
        l2 = train_step_teacher(m, opt, inp, mc, kin)
    assert np.isfinite(l1["total"]) and np.isfinite(l2["total"])
    assert l2["total"] < l1["total"]


def test_head_helper_matches_head_deform_basis():
    from avatar_one.sdk.fit.head import build_default_head_basis
    from avatar_one.sdk.nn.head_helper import HeadHelperNet, estimate_head_scale_from_iod, head_helper_loss

    torch.set_num_threads(1)
    rng = np.random.default_rng(5)
    verts = rng.uniform(-0.1, 0.1, (64, 3))
    tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    basis = build_default_head_basis(verts, tris)
    net = HeadHelperNet.from_basis(basis)
    crops = torch.zeros(2, 4, 4, 128, 128)
    pose = torch.zeros(2, 4, 6)
    cam = torch.tensor([[[1500.0, 1500.0, 960.0, 540.0]] * 4] * 2)
    out = net(crops, pose, cam)
    assert out["theta"].shape == (2, len(basis.param_names))
    assert out["delta_pose"].shape == (2, 4, 6)
    assert (out["theta"] >= torch.tensor(basis.bounds_lo) - 1e-6).all()
    assert (out["theta"] <= torch.tensor(basis.bounds_hi) + 1e-6).all()
    ld = head_helper_loss(out, torch.zeros_like(out["theta"]), torch.zeros_like(out["delta_pose"]))
    assert torch.isfinite(ld["total"])
    sc, h_real = estimate_head_scale_from_iod(0.0618)
    assert 0.95 < sc < 0.97 and 1.75 < h_real < 1.79


def test_train_on_clips_saves_checkpoint_and_callbacks(tmp_path):
    from avatar_one.sdk.nn import load_checkpoint, train_on_clips

    T = 10
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-150, 150, 25)[None, :]
    arr_p = tmp_path / "seg.arrays.npz"
    np.savez_compressed(
        arr_p, frame=np.arange(T), q_fit=np.zeros((T, 40), np.float32),
        root_pos_fit=np.zeros((T, 3), np.float32), root_rot_fit=np.zeros((T, 3), np.float32),
        contact_pts=np.ones((T, 4), np.uint8), contact_feet=np.ones((T, 2), np.uint8),
        kp2d_det=kp2d, kp2d_det_score=np.ones((T, 25), np.float32),
        cam_fx=np.full(T, 1200.0, np.float32), cam_cx=np.full(T, 960.0, np.float32), cam_cy=np.full(T, 540.0, np.float32),
    )
    ckpt_p = tmp_path / "m2_test.pt"
    seen = []
    res = train_on_clips(
        [arr_p], steps=4, lr=1e-3, ckpt_out=ckpt_p, threads=1,
        on_step=lambda st, tot, m: seen.append((st, tot, m["total"])),
    )
    assert len(seen) == 4 and seen[-1][0] == 4
    assert res["loss_end"] < res["loss_start"]
    assert ckpt_p.exists()
    ck = torch.load(ckpt_p, weights_only=False, map_location="cpu")
    m_loaded = load_checkpoint(ck, "cpu")
    assert m_loaded is not None


def test_infer_nn_cli_exports_preview_json(tmp_path):
    import json
    import subprocess
    import sys

    T = 10
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-150, 150, 25)[None, :]
    arr_p = tmp_path / "seg.arrays.npz"
    np.savez_compressed(
        arr_p, frame=np.arange(T), kp2d_det=kp2d, kp2d_det_score=np.ones((T, 25), np.float32),
        cam_fx=np.full(T, 1200.0, np.float32), cam_cx=np.full(T, 960.0, np.float32), cam_cy=np.full(T, 540.0, np.float32),
    )
    out_p = tmp_path / "preview_fitnet.json"
    env = {"PYTHONPATH": str(REPO / "python" / "src"), "OMP_NUM_THREADS": "1"}
    cp = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "infer-nn",
         "--arrays", str(arr_p), "--refine", "5", "--out", str(out_p)],
        capture_output=True, text=True, check=True, env=env,
    )
    assert out_p.is_file()
    prev = json.loads(out_p.read_text(encoding="utf-8"))
    assert prev["format"] == "ithaca-preview/1"
    assert prev["n_frames"] == T and len(prev["frames"]) == T
    assert "FitNet" in prev["label"]
    assert '"infer.done"' in cp.stdout


def test_find_default_checkpoint_env(tmp_path, monkeypatch=None):
    import os
    from avatar_one.sdk.nn import find_default_checkpoint

    fake = tmp_path / "m2s.pt"
    fake.write_bytes(b"ok")
    assert find_default_checkpoint(fake) == fake
    old = os.environ.get("AVATAR_ONE_FITNET_CKPT")
    try:
        os.environ["AVATAR_ONE_FITNET_CKPT"] = str(fake)
        assert find_default_checkpoint(None) == fake
    finally:
        if old is None:
            os.environ.pop("AVATAR_ONE_FITNET_CKPT", None)
        else:
            os.environ["AVATAR_ONE_FITNET_CKPT"] = old


def test_load_body_shape_and_infer_nn_uses_shape(tmp_path):
    import json
    import subprocess
    import sys
    from avatar_one.sdk.nn import BODY, BONES, load_body_shape

    bs_dir = tmp_path / "body"
    bs_dir.mkdir()
    bs_file = bs_dir / "body_shape.json"
    bs_file.write_text(json.dumps({
        "format": "ithaca-body-shape/1",
        "video": "clip_test",
        "bone_vec": [1.02] * len(BONES),
        "girth_vec": [0.95] * len(BODY),
    }), encoding="utf-8")

    b, g, p = load_body_shape(tmp_path, video_stem="clip_test", strict_video=True)
    assert p == bs_file and b is not None and g is not None
    assert np.allclose(b, 1.02) and np.allclose(g, 0.95)
    # Nesouhlasící video při strict_video=True vrátí None
    b2, g2, p2 = load_body_shape(tmp_path, video_stem="other_video", strict_video=True)
    assert b2 is None and g2 is None and p2 is None

    T = 8
    kp2d = np.full((T, 25, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 1] += np.linspace(-150, 150, 25)[None, :]
    arr_p = tmp_path / "seg.arrays.npz"
    np.savez_compressed(
        arr_p, frame=np.arange(T), kp2d_det=kp2d, kp2d_det_score=np.ones((T, 25), np.float32),
        cam_fx=np.full(T, 1200.0, np.float32), cam_cx=np.full(T, 960.0, np.float32), cam_cy=np.full(T, 540.0, np.float32),
    )
    out_p = tmp_path / "preview_fitnet_bs.json"
    env = {"PYTHONPATH": str(REPO / "python" / "src"), "OMP_NUM_THREADS": "1"}
    cp = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "infer-nn",
         "--arrays", str(arr_p), "--body-shape", str(bs_file), "--refine", "3", "--out", str(out_p)],
        capture_output=True, text=True, check=True, env=env,
    )
    assert out_p.is_file()
    assert '"shape_source": "body_shape.json"' in cp.stdout


def test_fit_body_shape_to_silhouette_mask_and_spline():
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn import BODY, BONES, Kin, Mesh, fit_body_shape_to_silhouette

    kin = Kin()
    S = len(kin.seg_names)
    # Syntetický 3D mesh válce trupu + nohou kolem klidové kostry
    eye = torch.eye(3)[None]
    zero = torch.zeros(1, 3)
    q0 = torch.zeros(1, 40)
    H = torch.tensor([1.70])
    _, P0, _ = kin.fk(eye, zero, q0, H)
    P0_np = P0[0].numpy()

    verts, weights, faces = [], [], []
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    for si in range(S):
        base_idx = len(verts)
        c = P0_np[si]
        r = 0.08 if "spine" in kin.seg_names[si] or "pelvis" in kin.seg_names[si] else 0.045
        for dy in (-0.05, 0.05):
            for a in ang:
                verts.append([c[0] + r * np.cos(a), c[1] + dy, c[2] + r * np.sin(a)])
                w = np.zeros(S, dtype=np.float32)
                w[si] = 1.0
                weights.append(w)
        n_ring = len(ang)
        for k in range(n_ring):
            k2 = (k + 1) % n_ring
            i0, i1 = base_idx + k, base_idx + k2
            j0, j1 = base_idx + n_ring + k, base_idx + n_ring + k2
            faces.append([i0, i1, j1])
            faces.append([i0, j1, j0])

    mesh = Mesh.from_arrays(
        np.asarray(verts, np.float32),
        np.asarray(weights, np.float32),
        np.asarray(faces, np.int64),
        np.zeros(40, np.float32),
        1.70,
        kin,
    )

    T = 4
    clip = MotionClip(
        frames=np.arange(T, dtype=int),
        fps=30.0,
        q=np.zeros((T, 40), dtype=np.float32),
        root_pos=np.tile(np.array([0.0, 0.95, 3.0], np.float32), (T, 1)),
        root_rot=np.zeros((T, 3), dtype=np.float32),
        height=1.70,
    )

    fx, fy, cx, cy = 400.0, 400.0, 128.0, 128.0
    W_im, H_im = 256, 256
    # Cílová maska z reálného širšího těla (girth = 1.22 na trupu/nohách)
    g_true = np.ones(len(BODY), dtype=np.float32)
    for i, nm in enumerate(BODY):
        if nm in ("pánev", "trup", "ramena", "stehno", "lýtko"):
            g_true[i] = 1.24
    b_true = np.ones(len(BONES), dtype=np.float32)
    b_true[0] = 1.06

    with torch.no_grad():
        V_tgt = mesh.vertices(
            torch.eye(3)[None].expand(T, 3, 3),
            torch.tensor(clip.root_pos),
            torch.zeros(T, 40),
            torch.full((T,), 1.70),
            torch.tensor(b_true)[None].expand(T, -1),
            torch.tensor(g_true)[None].expand(T, -1),
        ).numpy()

    R_cw = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    t_cw = np.zeros(3, dtype=np.float32)
    masks = {}
    splines = {}
    from scipy.spatial import ConvexHull
    for t in range(T):
        pc = V_tgt[t] @ R_cw.T + t_cw
        u = fx * pc[:, 0] / pc[:, 2] + cx
        v = fy * pc[:, 1] / pc[:, 2] + cy
        m = np.zeros((H_im, W_im), dtype=bool)
        for ui, vi in zip(u, v):
            ix, iy = int(round(ui)), int(round(vi))
            if 2 <= ix < W_im - 2 and 2 <= iy < H_im - 2:
                m[iy - 2:iy + 3, ix - 2:ix + 3] = True
        masks[t] = m
        uv_pts = np.stack([u, v], axis=-1)
        hull = ConvexHull(uv_pts)
        splines[t] = uv_pts[hull.vertices].astype(np.float32)

    fit = fit_body_shape_to_silhouette(
        mesh=mesh,
        clip=clip,
        cam_fx=fx,
        cam_fy=fy,
        cam_cx=cx,
        cam_cy=cy,
        masks=masks,
        splines=splines,
        steps=20,
        n_frames=2,
    )
    assert fit.n_frames_used == 2
    assert fit.bone.shape == (len(BONES),)
    assert fit.girth.shape == (len(BODY),)
    assert fit.loss_after < fit.loss_before
    assert "body_shape" in clip.meta
    assert np.all((fit.bone >= 0.879) & (fit.bone <= 1.121))
    assert np.all((fit.girth >= 0.719) & (fit.girth <= 1.321))


def test_masks_cache_spline_iou_and_opencv_fallback(tmp_path):
    from avatar_one.sdk.nn import (
        compute_mask_iou, extract_foreground_masks, extract_mask_spline, segment_person_opencv,
    )

    # 1) Cache load z masks.npz
    H, W = 120, 160
    m0 = np.zeros((H, W), dtype=bool)
    m0[20:100, 50:110] = True
    m1 = np.zeros((H, W), dtype=bool)
    m1[25:105, 55:115] = True
    cdir = tmp_path / "demo_vid"
    cdir.mkdir()
    np.savez_compressed(
        cdir / "masks.npz",
        mask=np.stack([m0, m1], axis=0),
        frame=np.array([10, 20], dtype=int),
        scale=0.5, W=320, H=240,
    )
    fm = extract_foreground_masks(tmp_path / "demo_vid.mp4", [10, 20], cache_dir=tmp_path)
    assert fm.source == "cache" and fm.scale == 0.5 and fm.src_size == (320, 240)
    assert set(fm.masks.keys()) == {10, 20}
    assert compute_mask_iou(fm.masks[10], m0) == 1.0
    assert 0.5 < compute_mask_iou(m0, m1) < 0.95

    # 2) Vyhlazený spline obrys
    sp = extract_mask_spline(m0)
    assert sp.ndim == 2 and sp.shape[1] == 2 and len(sp) > 50

    # 3) OpenCV studio fallback (bílé pozadí + tmavá postava)
    bgr = np.full((H, W, 3), 245, dtype=np.uint8)
    bgr[20:100, 50:110] = (40, 60, 80)
    m_cv, src = segment_person_opencv(bgr)
    assert src == "studio"
    assert compute_mask_iou(m_cv, m0) > 0.92


def test_motion_control_net_train_generate_and_physics(tmp_path):
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn import (
        Kin,
        generate_controlled_clip,
        load_motion_control_net,
        train_motion_control_net,
    )

    kin = Kin()
    T = 24
    t = np.linspace(0.0, 0.8, T, dtype=np.float32)
    q = np.zeros((T, 40), dtype=np.float32)
    q[:, 0] = 0.05 * np.sin(2.0 * np.pi * t)
    rp = np.stack([np.zeros(T), np.full(T, 0.94), 0.9 * t], axis=-1).astype(np.float32)
    rr = np.zeros((T, 3), dtype=np.float32)
    cf = np.stack([(np.sin(2.0 * np.pi * t) >= 0), (np.sin(2.0 * np.pi * t) < 0)], axis=-1).astype(np.uint8)
    mc_in = MotionClip(frames=np.arange(T), fps=30.0, q=q, root_pos=rp, root_rot=rr, contact_feet=cf)

    ckpt_p = tmp_path / "motion_gen.pt"
    net, stats = train_motion_control_net(
        [mc_in], kin=kin, steps=15, lr=5e-3, hidden=64, ckpt_out=ckpt_p, threads=1,
    )
    assert ckpt_p.is_file()
    assert stats["loss_end"] < stats["loss_start"]

    net2 = load_motion_control_net(ckpt_p)
    gen = generate_controlled_clip(
        net2, kin=kin, n_frames=30, fps=30.0,
        walk_speed=0.9, turn_rate=0.25, arm_l=0.4, arm_r=-0.2, polish_steps=10,
    )
    assert gen.T == 30 and gen.q.shape == (30, 40)
    assert gen.solver == "motion_gen/1"
    assert gen.meta["collision_mm"] < 5.0
    assert 0.0 <= gen.meta["walk_map_score"] <= 100.0

    # Při stání (walk_speed=0) musí být nulová kolize i vysoké skóre mapy stop
    gen_idle = generate_controlled_clip(
        net2, kin=kin, n_frames=24, fps=30.0,
        walk_speed=0.0, turn_rate=0.0, arm_l=0.5, arm_r=0.5, polish_steps=10,
    )
    assert gen_idle.meta["collision_mm"] < 5.0
    assert gen_idle.meta["walk_map_score"] >= 85.0


def test_gen_motion_cli_exports_preview_json(tmp_path):
    import json
    import subprocess
    import sys

    out_p = tmp_path / "preview_gen.json"
    env = {"PYTHONPATH": str(REPO / "python" / "src"), "OMP_NUM_THREADS": "1"}
    cp = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "gen-motion",
         "--walk-speed", "0.8", "--turn-rate", "0.15", "--arm-l", "0.3",
         "--frames", "20", "--polish", "5", "--out", str(out_p)],
        capture_output=True, text=True, check=True, env=env,
    )
    assert out_p.is_file()
    prev = json.loads(out_p.read_text(encoding="utf-8"))
    assert prev["format"] == "ithaca-preview/1"
    assert prev["n_frames"] == 20
    assert '"motion_gen.done"' in cp.stdout


def test_cumulative_training_fitnet_and_motion_gen(tmp_path):
    import json
    from avatar_one.sdk.core.motion import MotionClip
    from avatar_one.sdk.nn import (
        Kin,
        discover_corpus_clips,
        train_motion_control_net,
        train_on_clips,
    )

    kin = Kin()
    T = 16
    paths = []
    for i in range(2):
        p = tmp_path / f"clip_{i}.arrays.npz"
        kp2d = np.full((T, 25, 2), [960.0 + 10 * i, 540.0], dtype=np.float32)
        kp2d[:, :, 1] += np.linspace(-150, 150, 25)[None, :]
        np.savez_compressed(
            p,
            frame=np.arange(T, dtype=np.int32),
            fps=np.float32(30.0),
            q_fit=np.zeros((T, 40), dtype=np.float32),
            root_pos_fit=np.stack([np.zeros(T), np.full(T, 0.95), np.linspace(0.0, 0.4, T)], axis=-1).astype(np.float32),
            root_rot_fit=np.zeros((T, 3), dtype=np.float32),
            kp2d_det=kp2d,
            kp2d_det_score=np.ones((T, 25), dtype=np.float32),
            cam_fx=np.full(T, 1200.0, dtype=np.float32),
            cam_cx=np.full(T, 960.0, dtype=np.float32),
            cam_cy=np.full(T, 540.0, dtype=np.float32),
        )
        paths.append(p)

    idx_p = tmp_path / "clips_index.json"
    idx_p.write_text(json.dumps({
        "clips": [
            {"id": "v0/seg0", "arrays_path": str(paths[0]), "frames": T, "quality_score": 80},
            {"id": "v1/seg0", "arrays_path": str(paths[1]), "frames": T, "quality_score": 40},
        ]
    }), encoding="utf-8")
    d_paths, d_weights, d_ids = discover_corpus_clips(idx_p, extra_clips=[paths[1]], extra_boost=3.0)
    assert len(d_paths) == 2 and d_weights[1] > d_weights[0] and d_ids == ["v0/seg0", "v1/seg0"]

    # 1) Kumulativní FitNet přes 2 běhy (ověřuje navázání + součet kroků + sjednocení clip_ids)
    ck_fn = tmp_path / "fitnet_cumul.pt"
    r1 = train_on_clips([paths[0]], steps=2, lr=1e-3, ckpt_out=ck_fn, kin=kin, clip_ids=["v0/seg0"], threads=1)
    assert r1["runs"] == 1 and r1["total_steps"] == 2 and r1["n_unique_clips"] == 1
    r2 = train_on_clips(d_paths, steps=3, lr=1e-3, ckpt_in=ck_fn, ckpt_out=ck_fn, kin=kin,
                        clip_weights=d_weights, clip_ids=d_ids, threads=1)
    assert r2["runs"] == 2 and r2["total_steps"] == 5 and r2["n_unique_clips"] == 2 and r2["resumed_from"]

    # 2) Kumulativní MotionControlNet přes 2 běhy
    ck_mg = tmp_path / "motion_gen_cumul.pt"
    _, m1 = train_motion_control_net([paths[0]], kin=kin, steps=4, ckpt_out=ck_mg, clip_ids=["v0/seg0"], threads=1)
    assert m1["runs"] == 1 and m1["total_steps"] == 4 and m1["n_unique_clips"] == 1
    _, m2 = train_motion_control_net(d_paths, kin=kin, steps=5, ckpt_in=ck_mg, ckpt_out=ck_mg,
                                     clip_weights=d_weights, clip_ids=d_ids, threads=1)
    assert m2["runs"] == 2 and m2["total_steps"] == 9 and m2["n_unique_clips"] == 2 and m2["resumed_from"]

