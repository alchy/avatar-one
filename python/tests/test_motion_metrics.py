"""Unit testy pro objektivní metriky kvality pohybu a siluety (`sdk.fit.metrics`), CLI `motion-metrics` a mask/flow hygienu."""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess

import cv2
import numpy as np

from avatar_one.sdk.core import MotionClip, Pose, keypoint_positions, load_template
from avatar_one.sdk.fit.metrics import (
    compute_frame_silhouette_metrics,
    evaluate_motion_clip,
    evaluate_silhouette_sequence,
)

REPO = pathlib.Path(__file__).resolve().parents[2]


def _tpl():
    return load_template(REPO / "templates" / "species" / "human-ragdoll.json")


def _make_in_place_spin_clip(tpl, n_frames: int = 90, fps: float = 30.0) -> MotionClip:
    """Syntetický klip čistého otáčení na místě (150° za 3 s = 50 °/s) se stojícími chodidly bez kroku."""
    t = np.arange(n_frames, dtype=np.float64) / fps
    yaw = np.radians(50.0) * t  # v_foot ≈ 0.095 * 0.873 ≈ 0.083 m/s < 0.12 m/s, Δyaw(0.5s) = 25° > 15°
    q = np.zeros((n_frames, len(tpl.dofs)), dtype=np.float64)
    rp = np.zeros((n_frames, 3), dtype=np.float64)
    rr = np.zeros((n_frames, 3), dtype=np.float64)
    rr[:, 1] = yaw
    return MotionClip(frames=np.arange(n_frames, dtype=int), fps=fps, q=q, root_pos=rp, root_rot=rr)


def _make_straight_walk_clip(tpl, n_frames: int = 90, fps: float = 30.0) -> MotionClip:
    """Syntetický klip rovné chůze vpřed (+Z) se střídavou oporou bez prokluzu a zdvihem švihové nohy."""
    q = np.zeros((n_frames, len(tpl.dofs)), dtype=np.float64)
    rr = np.zeros((n_frames, 3), dtype=np.float64)
    rp = np.zeros((n_frames, 3), dtype=np.float64)

    ih_l = tpl.dof_index("hip_flexion_l")
    ih_r = tpl.dof_index("hip_flexion_r")
    ik_l = tpl.dof_index("knee_flexion_l")
    ik_r = tpl.dof_index("knee_flexion_r")
    ia_l = tpl.dof_index("ankle_dorsiflexion_l")
    ia_r = tpl.dof_index("ankle_dorsiflexion_r")
    heel_l_i = tpl.keypoint_index("heel_l")
    heel_r_i = tpl.keypoint_index("heel_r")

    freq = 1.0  # 1 Hz -> 6 kroků za 3 s
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    phase = 2.0 * np.pi * freq * t_arr
    # Pozitivní hip_flexion = noha vpřed, knee_flexion = pokrčení kolene ve švihu (zvedne chodidlo > 7 cm)
    q[:, ih_l] = 0.28 * np.cos(phase)
    q[:, ih_r] = -0.28 * np.cos(phase)
    # Levá noha švihá vpřed pro sin(phase) < 0 (cos roste z -1 na +1), pravá pro sin(phase) > 0
    sw_l = np.clip(-np.sin(phase), 0.0, 1.0)
    sw_r = np.clip(np.sin(phase), 0.0, 1.0)
    q[:, ik_l] = 0.65 * (sw_l ** 1.2)
    q[:, ik_r] = 0.65 * (sw_r ** 1.2)
    # Vyrovnání kotníku v opoře (chodidlo leží naplocho na podlaze bez zvedání špičky)
    q[:, ia_l] = -q[:, ih_l] + q[:, ik_l]
    q[:, ia_r] = -q[:, ih_r] + q[:, ik_r]

    # Ukotvení kořene od aktivní opěrné paty -> nulový skluz v opoře a přirozený postup vpřed
    kp0 = keypoint_positions(tpl, Pose(np.zeros(3), rr[0], q[0], 1.70))
    anchor_side = 0 if sw_l[0] <= sw_r[0] else 1
    anchor_idx = heel_l_i if anchor_side == 0 else heel_r_i
    anchor_world = np.array([kp0[anchor_idx, 0], 0.0, kp0[anchor_idx, 2]], dtype=np.float64)

    for ti in range(n_frames):
        cur_side = 0 if sw_l[ti] <= sw_r[ti] else 1
        kp_rel = keypoint_positions(tpl, Pose(np.zeros(3), rr[ti], q[ti], 1.70))
        if cur_side != anchor_side:
            # Převzetí opory druhou nohou v jejím aktuálním bodě došlapu na podlaze y=0
            prev_world = rp[ti - 1] + kp_rel[heel_l_i if cur_side == 0 else heel_r_i]
            anchor_world = np.array([prev_world[0], 0.0, prev_world[2]], dtype=np.float64)
            anchor_side = cur_side
        a_i = heel_l_i if anchor_side == 0 else heel_r_i
        rp[ti] = anchor_world - kp_rel[a_i]
        rp[ti, 1] = max(rp[ti, 1], -min(kp_rel[heel_l_i, 1], kp_rel[heel_r_i, 1]))

    return MotionClip(frames=np.arange(n_frames, dtype=int), fps=fps, q=q, root_pos=rp, root_rot=rr)


def test_in_place_spin_vs_straight_walk_metrics():
    tpl = _tpl()
    spin_clip = _make_in_place_spin_clip(tpl)
    walk_clip = _make_straight_walk_clip(tpl)

    m_spin = evaluate_motion_clip(spin_clip, template=tpl)
    m_walk = evaluate_motion_clip(walk_clip, template=tpl)

    # Všechny výstupní hodnoty musí být konečné JSON-safe int/float
    for d in (m_spin, m_walk):
        for k, v in d.items():
            assert isinstance(v, (int, float)), f"{k}: neočekávaný typ {type(v)}"
            assert math.isfinite(float(v)), f"{k}: neplatná hodnota {v}"

    # Čistá pirueta na místě: vysoký spin_stoj_100 a otoc_bez_kroku_100, žádné kroky, nenulové počty snímků/oken
    assert isinstance(m_spin["spin_stoj_frames"], int) and m_spin["spin_stoj_frames"] == 89
    assert isinstance(m_spin["otoc_bez_kroku_windows"], int) and m_spin["otoc_bez_kroku_windows"] > 0
    assert m_spin["spin_stoj_100"] > 120.0
    assert m_spin["otoc_bez_kroku_100"] > 8.0
    assert m_spin["kroky_n"] == 0

    # Rovná chůze: kroky_n >= 2, stojné snímky prošly hradlem (`spin_stoj_frames > 0`), ale nízký spin na místě
    assert isinstance(m_walk["spin_stoj_frames"], int) and m_walk["spin_stoj_frames"] > 30
    assert isinstance(m_walk["otoc_bez_kroku_windows"], int) and m_walk["otoc_bez_kroku_windows"] > 0
    assert m_walk["kroky_n"] >= 2
    assert m_walk["spin_stoj_100"] < 5.0
    assert m_walk["otoc_bez_kroku_100"] == 0.0
    assert m_walk["opora_pct"] > 40.0
    assert m_walk["skluz_ms"] < 0.08
    assert m_walk["zdvih_pomer"] > 0.5


def test_silhouette_overhang_and_underfill_metrics():
    H, W = 160, 120
    gt = np.zeros((H, W), dtype=bool)
    gt[30:130, 40:80] = True  # plocha = 100 * 40 = 4000 px

    # 1) Přesná shoda
    m_exact = compute_frame_silhouette_metrics(gt, gt)
    assert math.isclose(m_exact["iou"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_exact["precniva_pct"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_exact["nedoplni_pct"], 0.0, abs_tol=1e-6)

    # 2) Čisté přečnívání (projekce 2x širší než GT: 100 * 80 = 8000 px, z toho 4000 px mimo GT -> 50 %)
    proj_over = np.zeros((H, W), dtype=bool)
    proj_over[30:130, 20:100] = True
    m_over = compute_frame_silhouette_metrics(proj_over, gt)
    assert math.isclose(m_over["iou"], 0.5, abs_tol=1e-6)
    assert math.isclose(m_over["precniva_pct"], 50.0, abs_tol=1e-5)
    assert math.isclose(m_over["nedoplni_pct"], 0.0, abs_tol=1e-6)

    # 3) Čisté nedoplnění (projekce poloviční uvnitř GT: 100 * 20 = 2000 px -> 50 % nedoplnění, 0 % přečnívání)
    proj_under = np.zeros((H, W), dtype=bool)
    proj_under[30:130, 50:70] = True
    m_under = compute_frame_silhouette_metrics(proj_under, gt)
    assert math.isclose(m_under["iou"], 0.5, abs_tol=1e-6)
    assert math.isclose(m_under["precniva_pct"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_under["nedoplni_pct"], 50.0, abs_tol=1e-5)

    # 4) Integrace přes evaluate_motion_clip s předanými masks + proj_masks i s fallbackem na kapsle
    tpl = _tpl()
    clip = _make_straight_walk_clip(tpl, n_frames=6)
    seq_res = evaluate_motion_clip(
        clip,
        template=tpl,
        masks={i: gt for i in range(6)},
        proj_masks={i: proj_over for i in range(6)},
    )
    assert seq_res["masks_n"] == 6
    assert math.isclose(seq_res["iou"], 0.5, abs_tol=1e-4)
    assert math.isclose(seq_res["precniva_pct"], 50.0, abs_tol=1e-4)
    assert math.isclose(seq_res["nedoplni_pct"], 0.0, abs_tol=1e-4)

    # Automatická rasterizace kapslí ze sdk.core (proj_masks=None)
    cap_clip = MotionClip(
        frames=np.arange(4, dtype=int),
        fps=30.0,
        q=np.zeros((4, len(tpl.dofs))),
        root_pos=np.tile([0.0, 0.0, 2.6], (4, 1)),
        root_rot=np.tile([0.0, np.pi, 0.0], (4, 1)),
    )
    seq_cap = evaluate_motion_clip(cap_clip, template=tpl, masks={i: gt for i in range(4)})
    assert seq_cap["masks_n"] == 4
    assert 0.0 <= seq_cap["iou"] <= 1.0
    assert len(evaluate_silhouette_sequence([proj_under], [gt])) >= 8


def test_cli_motion_metrics_subcommand(tmp_path: pathlib.Path):
    tpl = _tpl()
    walk = _make_straight_walk_clip(tpl, n_frames=36)
    npz_p = tmp_path / "0-35.arrays.npz"
    np.savez_compressed(
        npz_p,
        frame=walk.frames.astype(np.int32),
        fps=np.float32(walk.fps),
        q_fit=walk.q.astype(np.float32),
        root_pos_fit=walk.root_pos.astype(np.float32),
        root_rot_fit=walk.root_rot.astype(np.float32),
    )
    out_json = tmp_path / "metrics.json"
    env = {**os.environ, "PYTHONPATH": str(REPO / "python" / "src"), "OMP_NUM_THREADS": "2"}
    proc = subprocess.run(
        [
            str(REPO / ".venv" / "bin" / "python"),
            "-m",
            "avatar_one.sdk.workflow",
            "motion-metrics",
            "--arrays",
            str(npz_p),
            "--existing",
            "--out",
            str(out_json),
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert any(d.get("format") == "ithaca-motion-metrics/1" for d in lines)
    done_evs = [d for d in lines if d.get("schema") == "ithaca-job-events/1" and d.get("stage") == "metrics.done"]
    assert len(done_evs) == 1 and done_evs[0]["status"] == "ok"
    assert done_evs[0]["metrics"]["kroky_n"] >= 1
    assert isinstance(done_evs[0]["metrics"]["spin_stoj_frames"], int)
    assert done_evs[0]["metrics"]["spin_stoj_frames"] > 0
    assert isinstance(done_evs[0]["metrics"]["otoc_bez_kroku_windows"], int)
    assert done_evs[0]["metrics"]["otoc_bez_kroku_windows"] > 0


def test_floor_gate_camera_pitch_invariance(tmp_path: pathlib.Path):
    """P6: Společné naklopení souřadného rámce i `floor_n` musí dát identické `spin_stoj_100`, `spin_stoj_frames` a `otoc_bez_kroku_100`."""
    from scipy.spatial.transform import Rotation
    from avatar_one.sdk.workflow.cli_metrics import _resolve_clip_floor_normal

    tpl = _tpl()
    spin_clip = _make_in_place_spin_clip(tpl, n_frames=90)
    walk_clip = _make_straight_walk_clip(tpl, n_frames=90)

    def _tilt_clip(clip: MotionClip, R_tilt: np.ndarray) -> MotionClip:
        rp_t = clip.root_pos @ R_tilt.T
        R_orig = Rotation.from_rotvec(clip.root_rot).as_matrix()
        rr_t = Rotation.from_matrix(np.einsum("ij,tjk->tik", R_tilt, R_orig)).as_rotvec()
        return MotionClip(
            frames=clip.frames.copy(),
            fps=clip.fps,
            q=clip.q.copy(),
            root_pos=rp_t,
            root_rot=rr_t,
            height=clip.height,
        )

    m_spin_ref = evaluate_motion_clip(spin_clip, template=tpl)
    m_walk_ref = evaluate_motion_clip(walk_clip, template=tpl)

    for pitch_deg, roll_deg, yaw_deg in [(18.5, 0.0, 0.0), (-24.0, 9.5, 33.0), (32.0, -14.0, -75.0)]:
        R_tilt = Rotation.from_euler("xyz", [pitch_deg, yaw_deg, roll_deg], degrees=True).as_matrix()
        u_up = R_tilt @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

        m_spin_t = evaluate_motion_clip(_tilt_clip(spin_clip, R_tilt), template=tpl, floor_n=u_up)
        m_walk_t = evaluate_motion_clip(_tilt_clip(walk_clip, R_tilt), template=tpl, floor_n=u_up)

        for k in ("spin_stoj_frames", "otoc_bez_kroku_windows", "kroky_n"):
            assert m_spin_t[k] == m_spin_ref[k], f"spin {k} mismatch at ({pitch_deg}, {roll_deg})"
            assert m_walk_t[k] == m_walk_ref[k], f"walk {k} mismatch at ({pitch_deg}, {roll_deg})"
        for k in ("spin_stoj_100", "otoc_bez_kroku_100", "skluz_ms", "opora_pct"):
            assert math.isclose(float(m_spin_t[k]), float(m_spin_ref[k]), abs_tol=1e-3), f"spin {k} mismatch"
            assert math.isclose(float(m_walk_t[k]), float(m_walk_ref[k]), abs_tol=1e-3), f"walk {k} mismatch"

    # Bez `floor_n` na sklopené chůzi vpřed (+25° pitch -> Δy ≈ 0.55 m podél chůze) hradlo kamery selže,
    # zatímco s pravou normálou podlahy (vč. dohledání z `R_cw` v `.arrays.npz`) obnoví plný počet stojných snímků!
    R_pitch = Rotation.from_euler("x", 25.0, degrees=True).as_matrix()
    walk_tilted = _tilt_clip(walk_clip, R_pitch)
    m_wrong_cam = evaluate_motion_clip(walk_tilted, template=tpl, floor_n=None)
    assert m_wrong_cam["spin_stoj_frames"] < m_walk_ref["spin_stoj_frames"] // 2

    # Uložíme `R_cw` (world->OpenCV cam) pro klip v SDK kameře: F @ R_cw @ [0,1,0] == R_pitch @ [0,1,0]
    F = np.diag([-1.0, -1.0, 1.0])
    R_cw_cam = F @ R_pitch
    cam_npz = tmp_path / "cam_pitched.arrays.npz"
    np.savez_compressed(cam_npz, frame=walk_tilted.frames, R_cw=np.broadcast_to(R_cw_cam[None], (walk_tilted.T, 3, 3)))
    fn_resolved = _resolve_clip_floor_normal(walk_tilted, cam_npz)
    m_fixed = evaluate_motion_clip(walk_tilted, template=tpl, floor_n=fn_resolved)
    assert m_fixed["spin_stoj_frames"] == m_walk_ref["spin_stoj_frames"]
    assert math.isclose(float(m_fixed["spin_stoj_100"]), float(m_walk_ref["spin_stoj_100"]), abs_tol=1e-3)


def test_mask_cache_ver_auto_rebuild_and_flow_hygiene(tmp_path: pathlib.Path, monkeypatch):
    from avatar_one.sdk.nn import Kin, prepare_clip_inputs
    from avatar_one.sdk.perception import masks as masks_mod
    from avatar_one.sdk.perception.masks import (
        MASK_CACHE_VER,
        extract_foreground_masks,
        filter_disconnected_by_pose,
        mask_cache_is_fresh,
        mask_cache_version,
    )
    from avatar_one.sdk.physics.flow import compute_dis_flow_at_joints

    # Vynutit deterministický OpenCV studio segmenter pro syntetický obdélník bez načítání U2Net ONNX
    monkeypatch.setattr(masks_mod, "find_u2net_onnx", lambda *_: None)

    # 1) Stale masks.npz bez ver (ver=0 < MASK_CACHE_VER) se při existujícím videu automaticky přepočítá
    H, W = 120, 160
    vid_p = tmp_path / "stale_demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(vid_p), fourcc, 30.0, (W, H))
    for _ in range(3):
        bgr = np.full((H, W, 3), 245, dtype=np.uint8)
        bgr[20:100, 55:105] = (30, 45, 60)
        vw.write(bgr)
    vw.release()
    assert vid_p.is_file()

    cdir = tmp_path / "cache"
    cdir.mkdir()
    stale_mask = np.zeros((2, H, W), dtype=bool)
    stale_mask[:, 5:15, 5:15] = True  # úmyslně špatný roh ze staré keše
    stale_npz = cdir / "masks.npz"
    np.savez_compressed(stale_npz, mask=stale_mask, frame=np.array([0, 1], dtype=np.int32), scale=1.0, W=W, H=H)
    assert mask_cache_version(stale_npz) == 0
    assert not mask_cache_is_fresh(stale_npz)

    fg = extract_foreground_masks(vid_p, [0, 1], max_width=160, cache_dir=cdir, onnx_path=tmp_path / "no.onnx")
    assert fg.source != "cache"
    assert mask_cache_is_fresh(stale_npz)
    assert mask_cache_version(stale_npz) == MASK_CACHE_VER
    # Přepočítaná maska pokrývá skutečnou postavu uprostřed, nikoli starý roh (5:15, 5:15)
    assert fg.masks[0][50, 80] and not fg.masks[0][8, 8]

    # Druhé volání nad čerstvou keší s ver=MASK_CACHE_VER už čte přímo z keše
    fg2 = extract_foreground_masks(vid_p, [0, 1], max_width=160, cache_dir=cdir)
    assert fg2.source == "cache"

    # 2) filter_disconnected_by_pose ignoruje nízko-jistotní (score < 0.30) kloub na cizím objektu v pozadí
    mask_two = np.zeros((H, W), dtype=bool)
    mask_two[20:100, 55:105] = True  # postava
    mask_two[10:40, 10:30] = True    # stativ v pozadí
    kp = np.full((6, 2), [80.0, 60.0], dtype=np.float32)
    kp[5] = [20.0, 25.0]  # falešná detekce na stativu
    sc = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.10], dtype=np.float32)
    cleaned = filter_disconnected_by_pose(mask_two, kp, scale=1.0, score=sc, min_score=0.30)
    assert cleaned[60, 80] and not cleaned[25, 20]

    # 3) Nulování 2D toku přes detekční díry (t+1 score=0) a časové mezery ve snímcích
    kin = Kin(_tpl())
    T, K = 5, len(kin.kp_names)
    kp_seq = np.tile(np.linspace(100.0, 180.0, T, dtype=np.float32)[:, None, None], (1, K, 2))
    sc_seq = np.ones((T, K), dtype=np.float32) * 0.9
    sc_seq[2, 0] = 0.0  # detekční díra v t=2 na kloubu 0
    frames_gap = np.array([0, 1, 2, 10, 11], dtype=np.int32)  # časová mezera mezi t=2 a t=3 (2 -> 10)
    inp = prepare_clip_inputs(
        kp_seq, sc_seq, np.full(T, 1000.0), np.full(T, 960.0), np.full(T, 540.0), kin, frames=frames_gap
    )
    kp_in = inp["kp_in"][0].numpy().reshape(T, K, 5)
    fl = kp_in[..., 3:5]
    assert np.allclose(fl[1, 0], 0.0)   # tok t=1 -> t=2 (do díry) musí být 0
    assert np.allclose(fl[2, 0], 0.0)   # tok t=2 -> t=3 (z díry + přes mezeru) musí být 0
    assert np.allclose(fl[2], 0.0)      # tok t=2 -> t=3 přes časovou mezeru snímků 2->10 musí být 0 pro všechny klouby
    assert np.linalg.norm(fl[0, 1]) > 0.0  # platný přechod t=0 -> t=1 mimo díru zůstává nenulový

    # 4) Nulování DIS optického toku v physics_flow přes časové mezery a díry
    grays = [np.roll(np.eye(64, dtype=np.uint8) * 200, shift=t * 2, axis=1) for t in range(4)]
    uv_j = np.full((4, 3, 2), 32.0, dtype=np.float32)
    sc_j = np.ones((4, 3), dtype=np.float32)
    sc_j[2, 1] = 0.0
    dis_fl = compute_dis_flow_at_joints(
        grays, uv_j, frames=np.array([0, 1, 5, 6]), kp_score=sc_j, min_score=0.25
    )
    assert np.allclose(dis_fl[1], 0.0)     # t=1 -> t=2 má mezeru snímků 1 -> 5
    assert np.allclose(dis_fl[2, 1], 0.0)  # kloub 1 měl díru v t=2 (t=2 -> t=3)
