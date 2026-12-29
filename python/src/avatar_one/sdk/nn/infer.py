"""Jednotné inferenční API `sdk.nn.infer`: z 2D detekcí a kamery vrací kanonický `MotionClip/1`."""

from __future__ import annotations

import json
import logging
import os
import pathlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from avatar_one.sdk.body.constants import allow_nonuniform_body_shape, sanitize_body_shape
from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.nn import model as FN
from avatar_one.sdk.nn.refine import refine_segment, refine_shape_silhouette
from avatar_one.sdk.nn.train import prepare_clip_inputs

_LOG = logging.getLogger(__name__)


def _load_clip_masks_from_cache(
    stem: str,
    fr: np.ndarray,
    kp2d: np.ndarray,
    sc: np.ndarray,
    cache_dir: str | os.PathLike | None = None,
    src_size: tuple[float, float] | None = None,
) -> tuple[dict[int, np.ndarray] | None, float]:
    """Načte kešované masky klipu přes `sdk.perception.masks.load_cached_clip_masks` (s fallbackem pro stuby)."""
    try:
        from avatar_one.sdk.perception import masks as masks_mod
    except Exception as exc:
        _LOG.warning("Failed to import sdk.perception.masks: %s", exc)
        return None, 1.0

    helper = getattr(masks_mod, "load_cached_clip_masks", None)
    if callable(helper):
        try:
            try:
                res = helper(stem, fr, kp2d_det=kp2d, kp2d_score=sc, cache_dir=cache_dir, src_size=src_size)
            except TypeError:
                res = helper(stem, fr, kp2d_det=kp2d, kp2d_score=sc, cache_dir=cache_dir)
            if res is not None:
                if hasattr(res, "masks") and hasattr(res, "scale"):
                    return (res.masks or None), float(res.scale)
                if isinstance(res, tuple) and len(res) >= 2:
                    return (res[0] or None), float(res[1])
                if isinstance(res, dict):
                    return (res or None), 1.0
        except Exception as exc:
            _LOG.warning("load_cached_clip_masks fallback for %s: %s", stem, exc)

    find_cache = getattr(masks_mod, "find_mask_cache", None)
    mp = find_cache(stem, cache_dir=cache_dir) if callable(find_cache) else None
    if mp is None:
        return None, 1.0
    try:
        with np.load(mp, allow_pickle=False) as mz:
            if "mask" not in mz.files:
                return None, 1.0
            m_arr = np.asarray(mz["mask"])
            fr_m = mz["frame"].astype(int) if "frame" in mz.files else np.arange(len(m_arr), dtype=int)
            sil_scale = float(mz["scale"]) if "scale" in mz.files else 1.0
        filt = getattr(masks_mod, "filter_disconnected_by_pose", None)
        ix_m = {int(f): i for i, f in enumerate(fr_m)}
        sil_masks: dict[int, np.ndarray] = {}
        for ti, fi in enumerate(fr):
            fi_i = int(fi)
            if fi_i in ix_m:
                mf = np.asarray(m_arr[ix_m[fi_i]]) > 0
                if callable(filt):
                    mf = filt(mf, kp2d[ti], scale=sil_scale, score=sc[ti])
                sil_masks[fi_i] = mf
        return (sil_masks or None), sil_scale
    except Exception as exc:
        _LOG.warning("Failed to read cached masks from %s: %s", mp, exc)
        return None, 1.0


def _pin_stance_feet_guarded(
    mc: MotionClip, kp2d: np.ndarray, score: np.ndarray, kp_c: np.ndarray, w_c: np.ndarray,
    f_t: np.ndarray, cx_t: np.ndarray, cy_t: np.ndarray, bone: np.ndarray, kin: Kin, ix: dict[str, int],
    *, width: float, height: float, R_cw: np.ndarray | None = None, t_cw: np.ndarray | None = None,
) -> bool:
    """2D-guarded post-refine stance pin cutting foot skate & standing yaw spin with <=0.75 px 2D gate."""
    req = ("ankle_l", "heel_l", "toe_l", "ankle_r", "heel_r", "toe_r")
    T, cf = mc.T, mc.contact_feet
    if T < 4 or cf is None or len(cf) != T or not all(n in ix for n in req):
        return False
    y_lim, w_lim = (0.965 * float(height) if float(height) > 0.0 else float("inf")), (float(width) if float(width) > 0.0 else float("inf"))
    vk = {n: np.isfinite(kp2d[:, ix[n]]).all(-1) & (score[:, ix[n]] > 0.35) & (w_c[:, ix[n]] > 0.20)
          & (kp2d[:, ix[n], 0] >= 0.0) & (kp2d[:, ix[n], 0] <= w_lim) & (kp2d[:, ix[n], 1] >= 0.0) & (kp2d[:, ix[n], 1] < y_lim) for n in req}
    vis_side = (vk["ankle_l"] & (vk["heel_l"] | vk["toe_l"]), vk["ankle_r"] & (vk["heel_r"] | vk["toe_r"]))
    fr, dev = np.asarray(mc.frames, dtype=np.int64), kin.offset.device
    dfr = np.diff(fr)
    cont = dfr <= max(2, 2 * (max(1, int(round(float(np.median(dfr[dfr > 0]))))) if (dfr > 0).any() else 1))
    rr_t = rotvec_to_R(torch.as_tensor(mc.root_rot, dtype=torch.float32, device=dev))
    Ht, bt = torch.full((T,), float(mc.height), dtype=torch.float32, device=dev), torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
    R_cw_a, t_cw_a = (np.asarray(R_cw, float), np.asarray(t_cw, float)) if (R_cw is not None and t_cw is not None) else (None, None)
    Rg, sh_off = np.asarray(mc.ground_R, float), np.asarray(mc.ground_shift, float) - np.array([0.0, float(mc.ground_d), 0.0])
    v2_hi = (w_c > 0.35) & (score > 0.35) & np.isfinite(kp_c).all(-1)
    vis_2d = v2_hi if v2_hi.any() else ((w_c > 0.0) & np.isfinite(kp_c).all(-1))
    def _fk_err(q_a: np.ndarray, rp_a: np.ndarray) -> tuple[np.ndarray, float]:
        with torch.no_grad():
            km = kin.keypoints(*kin.fk(rr_t, torch.as_tensor(rp_a, dtype=torch.float32, device=dev), torch.as_tensor(q_a, dtype=torch.float32, device=dev), Ht, bt), Ht).cpu().numpy().astype(np.float64)
        kc = (np.einsum("tij,tkj->tki", R_cw_a, km) + t_cw_a[:, None, :]) if R_cw_a is not None else (((km + sh_off) @ Rg) * np.array([-1.0, -1.0, 1.0]))
        z, m2 = kc[..., 2], vis_2d & (kc[..., 2] > 0.1)
        if not m2.any():
            return km, float("nan")
        uv = np.stack([f_t[:, None] * kc[..., 0] / np.maximum(z, 1e-3) + cx_t[:, None], f_t[:, None] * kc[..., 1] / np.maximum(z, 1e-3) + cy_t[:, None]], -1)
        return km, float(np.median(np.linalg.norm(uv[m2] - kp_c[m2], axis=-1)))
    kp0, err0 = _fk_err(mc.q, mc.root_pos)
    if not np.isfinite(err0):
        return False
    from avatar_one.sdk.nn.motion_constraints import FootPinSpan, KinematicConstraintSet, project_kinematic_constraints
    fp, spans, sidx = ((ix["heel_l"], ix["toe_l"]), (ix["heel_r"], ix["toe_r"])), [], []
    for side, fname in ((0, "left"), (1, "right")):
        m, (hi, ti) = (np.asarray(cf[:, side], bool) & vis_side[side]), fp[side]
        link = m[:-1] & m[1:] & cont
        for s, e in zip(np.flatnonzero(m & np.concatenate(([True], ~link))), np.flatnonzero(m & np.concatenate((~link, [True])))):
            if int(e - s) + 1 >= 3:
                spans.append(FootPinSpan(fname, int(fr[s]), int(fr[e]), floor_y=float(np.median(0.5 * (kp0[s:e + 1, hi, 1] + kp0[s:e + 1, ti, 1])))))
                sidx.append((side, int(s), int(e)))
    if not spans:
        return False
    fps_u = max(float(mc.fps), 1.0)
    _slip = lambda km: float(np.mean(np.concatenate([0.5 * (np.linalg.norm(np.diff(km[s:e + 1, fp[sd][0]][:, [0, 2]], axis=0), axis=-1) + np.linalg.norm(np.diff(km[s:e + 1, fp[sd][1]][:, [0, 2]], axis=0), axis=-1)) / (np.maximum(np.diff(fr[s:e + 1]).astype(np.float64), 1.0) / fps_u) for sd, s, e in sidx])))
    slip0, pin = _slip(kp0), project_kinematic_constraints(mc, KinematicConstraintSet(foot_pins=spans, auto_pin_contacts=False), kin=kin, ik_steps=12, lr=0.025)
    for alpha, use_rp in ((1.0, True), (1.0, False), (0.5, True), (0.5, False)):
        q_c, rp_c = (1.0 - alpha) * mc.q + alpha * pin.q, (((1.0 - alpha) * mc.root_pos + alpha * pin.root_pos) if use_rp else mc.root_pos)
        kp1, err1 = _fk_err(q_c, rp_c)
        if np.isfinite(err1) and (err1 <= err0 + 0.75) and (_slip(kp1) < slip0 - 1e-4):
            mc.q, mc.root_pos = q_c, rp_c
            return True
    return False


def predict_clip(
    kp2d: np.ndarray,
    score: np.ndarray,
    f_t: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    model,
    kin: Kin | None = None,
    frames: np.ndarray | None = None,
    fps: float = 30.0,
    width: float = 1920.0,
    height: float = 1080.0,
    height_m: float = 1.70,
    viterbi_r: float = FN.VITERBI_WR,
    refine_steps: int = 50,
    ground_R: np.ndarray | None = None,
    ground_shift: np.ndarray | None = None,
    ground_d: float = 0.0,
    R_cw: np.ndarray | None = None,
    t_cw: np.ndarray | None = None,
    masks: dict[int, np.ndarray] | None = None,
    mask_scale: float = 1.0,
    mesh=None,
    silhouette_steps: int = 18,
    lock_shape: bool = True,
    on_progress=None,
    progress_every: int = 10,
    video_path: str | os.PathLike | None = None,
    disambig_lr_flow: bool = True,
    balloon_init: bool = True,
    kind: str = "",
    pin_stance_feet: bool = True,
) -> MotionClip:
    """Spustí FitNet + Viterbi (w_r) + volitelné `refine_segment` a vrátí kanonický `MotionClip/1`.

    `kp2d` (T, 25, 2), `score` (T, 25), `f_t/cx_t/cy_t` (T,) v px zdroje.
    Výstupní `MotionClip` má `root_pos`/`root_rot` v rámu podlahy (`ground_R/shift/d`) a kanonické
    `contact_pts` (T, 4) v pořadí `[heel_l, toe_l, heel_r, toe_r]` + `contact_feet` (T, 2) `[L, R]`.
    """
    kin = kin or Kin()
    dev = kin.offset.device
    ix = {n: i for i, n in enumerate(kin.kp_names)}
    T = len(kp2d)
    fr = np.arange(T, dtype=np.int32) if frames is None else np.asarray(frames, dtype=np.int32)
    f_t = np.broadcast_to(np.asarray(f_t, dtype=np.float32), (T,)).copy()
    cx_t = np.broadcast_to(np.asarray(cx_t, dtype=np.float32), (T,)).copy()
    cy_t = np.broadcast_to(np.asarray(cy_t, dtype=np.float32), (T,)).copy()

    variant = getattr(model, "variant", {})
    is_cnn = str(variant.get("img", "vec")) == "cnn"
    is_adaptive = bool(getattr(model, "adaptive_pool", False)) or str(variant.get("core", "")) == "sttr"
    prep = prepare_clip_inputs(
        kp2d, score, f_t, cx_t, cy_t, kin,
        width=width, height=height, is_cnn=is_cnn, device=dev,
        frames=fr, masks=masks, mask_scale=mask_scale, is_adaptive=is_adaptive,
    )
    kp_in = prep["kp_in"]
    im_in = prep["im_in"]
    cam_in = prep["cam_in"]
    shape_in = prep["shape_in"]
    kp_c = prep["kp_c"]
    w_c = prep["w_c"]
    f_nn = prep["f_nn"]

    model.eval()
    with torch.no_grad():
        out = model(kp_in, im_in, cam_in, shape_in)
        q, R, logz, ray, cl = FN.unpack(out["hyp"])
        conf = torch.softmax(cl, -1)[0].cpu().numpy()
        q_all = q[0].cpu().numpy()
        R_all = R[0].cpu().numpy()
        order_all = (out["order"][0] > 0).cpu().numpy()
        path = FN.viterbi(-np.log(conf + 1e-9), q_all, order_all, R_hyp=R_all, w_r=viterbi_r)
        ar = np.arange(T)
        q_sel = q_all[ar, path]
        R_sel = R_all[ar, path]
        z_nn = np.exp(logz[0].cpu().numpy()[ar, path])
        ray_nn = ray[0].cpu().numpy()[ar, path]
        z_sel = z_nn * (f_t / np.maximum(f_nn, 1.0))
        pel_sel = np.concatenate([ray_nn * z_nn[:, None], z_sel[:, None]], -1)
        if bool(lock_shape) and not allow_nonuniform_body_shape():
            # Kanonický mesh avatara se nedeformuje po jednotlivých kostech ani obvodech (pouze celková uniformní škála)
            bone = np.ones(len(FN.BONES), dtype=np.float32)
            girth = np.ones(len(FN.BODY), dtype=np.float32)
        else:
            bone_raw = np.clip(np.exp(out["bones"][0, :len(FN.BONES)].cpu().numpy()), 0.88, 1.12).astype(np.float32)
            girth_raw = (
                np.clip(np.exp(out["body"][0, :len(FN.BODY)].cpu().numpy()), 0.75, 1.30).astype(np.float32)
                if "body" in out else np.ones(len(FN.BODY), np.float32)
            )
            b_san, g_san = sanitize_body_shape(bone_raw, girth_raw)
            bone = b_san if b_san is not None else bone_raw
            girth = g_san if g_san is not None else girth_raw
        cp_model = torch.sigmoid(out["contact"][0]).cpu().numpy() if "contact" in out else np.full((T, 4), 0.5, np.float32)

    if on_progress is not None:
        on_progress({
            "phase": "FitNet raw",
            "phase_id": "fitnet_raw",
            "step": 1,
            "total_steps": 1,
            "loss": 0.0,
            "q": q_sel,
            "R": R_sel,
            "pel": pel_sel,
            "bone": bone,
            "girth": girth,
        })

    balloon_info: dict = {"triggered": 0, "accepted": 0}
    anchor_init_fn = None
    if balloon_init and refine_steps > 0:
        from avatar_one.sdk.nn.balloon_fit import balloon_warmstart_sequence

        def _anchor_balloon(q_a, R_a, pel_a, anchor_i):
            nonlocal balloon_info
            q_b, R_b, pel_b, binfo = balloon_warmstart_sequence(
                q_a, R_a, pel_a, bone, girth, fr, kp_c, w_c, f_t, cx_t, cy_t, kin,
                masks=masks, mask_scale=float(mask_scale), mesh=mesh, H=height_m,
                anchor_idx=anchor_i, on_progress=on_progress,
            )
            balloon_info = binfo
            return q_b, R_b, pel_b

        anchor_init_fn = _anchor_balloon

    Rg = np.eye(3) if ground_R is None else np.asarray(ground_R, dtype=np.float64)
    g_up_world = Rg.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    g_up_world /= max(float(np.linalg.norm(g_up_world)), 1e-9)
    fn_cv: np.ndarray | None = None
    if R_cw is not None:
        R_cw_f = np.asarray(R_cw, dtype=np.float64)
        cand_cv = np.median(np.einsum("tij,j->ti", R_cw_f, g_up_world), axis=0) if R_cw_f.ndim == 3 else (R_cw_f @ g_up_world)
        c_nrm = float(np.linalg.norm(cand_cv))
        if np.isfinite(c_nrm) and c_nrm > 1e-6:
            cand_u = cand_cv / c_nrm
            if float(cand_u[1]) < -0.2:
                fn_cv = cand_u.astype(np.float32)
    elif ground_R is not None:
        cand_cv = np.diag([-1.0, -1.0, 1.0]) @ g_up_world
        c_nrm = float(np.linalg.norm(cand_cv))
        if np.isfinite(c_nrm) and c_nrm > 1e-6:
            fn_cv = (cand_cv / c_nrm).astype(np.float32)

    # Vždy zarovnáme 3D kořen přes přesnou 3x3 IRLS soustavu (i pro refine_steps=0 / FitNet Fast!)
    q_sel, R_sel, pel_sel = refine_segment(
        q_sel, R_sel, pel_sel, bone, kp_c, w_c, f_t, cx_t, cy_t,
        kin, fps=fps, contact_prob=cp_model if "contact" in out else None, steps=max(0, int(refine_steps)), H=height_m,
        floor_n=fn_cv,
        kind=kind,
        img_w=width, img_h=height,
        on_progress=on_progress,
        progress_every=int(progress_every),
        anchor_init_fn=anchor_init_fn,
    )

    lr_info: dict = {"status": "skipped", "reason": "disabled_or_no_video"}
    if disambig_lr_flow and refine_steps > 0 and video_path and mesh is not None:
        from avatar_one.sdk.nn.lr_flow_disambig import disambiguate_lr_by_flow

        q_sel, kp_c, w_c, cp_sw, lr_info = disambiguate_lr_by_flow(
            q_sel, R_sel, pel_sel, bone, girth, fr, f_t, cx_t, cy_t,
            kp_c, w_c, kin, mesh,
            video_path=video_path, masks=masks, cp_model=cp_model, fps=fps, H=height_m,
        )
        if cp_sw is not None:
            cp_model = cp_sw
        if lr_info.get("status") != "skipped" and on_progress is not None:
            tag_sw = []
            if lr_info.get("swapped_legs"):
                tag_sw.append("legs")
            if lr_info.get("swapped_arms"):
                tag_sw.append("arms")
            ph_lbl = f"L/R Flow (swap {'+'.join(tag_sw)})" if tag_sw else "L/R Flow (verified)"
            on_progress({
                "phase": ph_lbl,
                "phase_id": "lr_disambig",
                "step": 1,
                "total_steps": 1,
                "loss": 0.0,
                "q": q_sel,
                "R": R_sel,
                "pel": pel_sel,
                "bone": bone,
                "girth": girth,
            })

    sil_done = False
    if refine_steps > 0 and silhouette_steps > 0 and masks and mesh is not None:
        q_sel, R_sel, pel_sel, bone, girth = refine_shape_silhouette(
            q_sel, R_sel, pel_sel, bone, girth, fr, f_t, cx_t, cy_t,
            masks=masks, mask_scale=float(mask_scale), mesh=mesh, H=height_m,
            uv_obs=kp_c, w_obs=w_c,
            floor_n=fn_cv,
            kind=kind,
            steps_shape=int(silhouette_steps),
            steps_pose=int(silhouette_steps),
            lock_shape=bool(lock_shape),
            on_progress=on_progress,
            progress_every=max(1, min(6, int(progress_every))),
        )
        sil_done = True

    # OpenCV kamera → buď přesně do world rámu přes (R_cw, t_cw), nebo SDK kamera (×(-1,-1,1)) → rám podlahy
    p_cv = kin.pelvis_to_root(R_sel, pel_sel, height_m)
    sh = np.zeros(3) if ground_shift is None else np.asarray(ground_shift, dtype=np.float64)
    mc = MotionClip(
        frames=fr, fps=fps, q=np.zeros_like(q_sel, dtype=np.float64),
        root_pos=np.zeros((T, 3), dtype=np.float64), root_rot=np.zeros((T, 3), dtype=np.float64),
        height=height_m, ground_R=Rg, ground_shift=sh, ground_d=ground_d,
        solver="fitnet/1+refine" if refine_steps > 0 else "fitnet/1",
    )
    if R_cw is not None and t_cw is not None:
        R_cw_arr = np.asarray(R_cw, dtype=np.float64)
        t_cw_arr = np.asarray(t_cw, dtype=np.float64)
        R_world = np.einsum("nji,njk->nik", R_cw_arr, R_sel.astype(np.float64))
        p_world = np.einsum("nji,nj->ni", R_cw_arr, p_cv.astype(np.float64) - t_cw_arr)
        mc.root_pos = p_world
        mc.root_rot = Rotation.from_matrix(R_world).as_rotvec()
        mc.q = np.asarray(q_sel, dtype=np.float64)
    else:
        F = np.diag([-1.0, -1.0, 1.0])
        p_sdk = p_cv @ F
        R_sdk = np.einsum("ij,njk->nik", F, R_sel)
        rv_sdk = Rotation.from_matrix(R_sdk).as_rotvec()
        mc.set_from_camera_frame(p_sdk, rv_sdk, q_sel)
    # Kanonické kontakty: [heel_l, toe_l, heel_r, toe_r] a [L, R]
    cp_prob = cp_model[:, list(FN.CONTACT_TO_CANONICAL)]
    can_foot_names = ("heel_l", "toe_l", "heel_r", "toe_r")
    if refine_steps > 0 and T >= 2 and all(n in ix for n in can_foot_names):
        with torch.no_grad():
            qt_f = torch.as_tensor(q_sel, dtype=torch.float32, device=dev)
            Rt_f = torch.as_tensor(R_sel, dtype=torch.float32, device=dev)
            pt_f = torch.as_tensor(pel_sel, dtype=torch.float32, device=dev)
            bt_f = torch.as_tensor(bone, dtype=torch.float32, device=dev)[None].expand(T, -1)
            Hh_f = torch.full((T,), float(height_m), dtype=torch.float32, device=dev)
            Rw_f, Pw_f, sf_f = kin.fk(Rt_f, kin.pelvis_to_root(Rt_f, pt_f, Hh_f), qt_f, Hh_f, bt_f)
            kp3_final = kin.keypoints(Rw_f, Pw_f, sf_f, Hh_f).cpu().numpy()
        foot_xyz = kp3_final[:, [ix[n] for n in can_foot_names]]  # (T, 4, 3) v OpenCV kameře (+y dolů)
        fn_use = fn_cv.astype(np.float64) if fn_cv is not None else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        foot_h = np.einsum("tfi,i->tf", foot_xyz.astype(np.float64), fn_use)
        h_floor = float(np.percentile(foot_h.min(axis=1), 5))
        above_floor = foot_h - h_floor
        foot_horiz = foot_xyz.astype(np.float64) - foot_h[..., None] * fn_use[None, None, :]
        v_h = np.zeros((T, 4), dtype=np.float32)
        v_h[1:] = np.linalg.norm(np.diff(foot_horiz, axis=0), axis=-1) * float(fps)
        v_h[0] = v_h[1]
        if T >= 3:
            for j in range(4):
                v_h[:, j] = np.convolve(v_h[:, j], np.ones(3) / 3.0, mode="same")
        kin_c = (above_floor < 0.08) & (v_h < 0.35)
        cp_can = (kin_c & ((cp_prob > 0.25) | ((above_floor < 0.05) & (v_h < 0.25)))).astype(np.uint8)
    else:
        cp_can = (cp_prob > 0.5).astype(np.uint8)
    mc.contact_pts = cp_can
    mc.contact_feet = np.stack([cp_can[:, 0] | cp_can[:, 1], cp_can[:, 2] | cp_can[:, 3]], -1).astype(np.uint8)
    mc.meta["stance_pinned"] = bool(
        pin_stance_feet and refine_steps > 0 and T >= 4
        and _pin_stance_feet_guarded(mc, kp2d, score, kp_c, w_c, f_t, cx_t, cy_t, bone, kin, ix, width=width, height=height, R_cw=R_cw, t_cw=t_cw)
    )
    mc.meta["fitnet_shape"] = {
        "bone_vec": [round(float(x), 4) for x in bone],
        "girth_vec": [round(float(x), 4) for x in girth],
    }
    mc.meta["silhouette_refined"] = bool(sil_done)
    mc.meta["lr_flow_disambig"] = lr_info
    mc.meta["balloon_fit"] = balloon_info
    return mc


def load_body_shape(
    path_or_dir: str | os.PathLike | None = None,
    video_stem: str | None = None,
    strict_video: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, pathlib.Path | None]:
    """Načte uložený tvar těla (`ithaca-body-shape/1`: `bone_vec`, `girth_vec`) z `body_shape.json`.

    Pokud je předán adresář, hledá v něm `body_shape.json` i `body/body_shape.json`.
    Při `strict_video=True` a zadaném `video_stem` vyžaduje shodu `data.get('video') == video_stem`.
    """
    if not path_or_dir:
        return None, None, None
    p = pathlib.Path(path_or_dir)
    cands = [p] if p.is_file() else [p / "body_shape.json", p / "body" / "body_shape.json"]
    for c in cands:
        if not c.is_file():
            continue
        try:
            data = json.loads(c.read_text(encoding="utf-8"))
        except Exception as exc:
            _LOG.warning("Failed to parse body_shape JSON %s: %s", c, exc)
            continue
        if strict_video and video_stem and data.get("video") and data.get("video") != video_stem:
            continue
        bv = data.get("bone_vec")
        gv = data.get("girth_vec")
        if bv is not None and gv is not None and len(bv) == len(FN.BONES) and len(gv) == len(FN.BODY):
            return np.asarray(bv, dtype=np.float32), np.asarray(gv, dtype=np.float32), c
    return None, None, None


def find_default_checkpoint(ckpt_path: str | os.PathLike | None = None) -> pathlib.Path | None:
    """Dohledá checkpoint FitNet přes jednotný resolver `avatar_one.sdk.core.paths.find_fitnet_checkpoint`."""
    from avatar_one.sdk.core.paths import find_fitnet_checkpoint

    return find_fitnet_checkpoint(ckpt_path)


def _find_coarse_rig() -> pathlib.Path | None:
    """Výchozí rig pro diferencovatelný DQS `Mesh`: finální tělo, jinak `base_rig.npz` (`core.body_assets`)."""
    from avatar_one.sdk.core.body_assets import find_body_rig

    return find_body_rig()


def infer_on_arrays(
    arrays_path: str | os.PathLike,
    ckpt_path: str | os.PathLike | None = None,
    refine_steps: int = 50,
    viterbi_r: float = FN.VITERBI_WR,
    threads: int = 2,
    template=None,
    device: str = "cpu",
    auto_ckpt: bool = True,
    silhouette_steps: int = 18,
    lock_shape: bool = True,
    video_stem: str | None = None,
    cache_dir: str | os.PathLike | None = None,
    video_path: str | os.PathLike | None = None,
    on_progress=None,
    progress_every: int = 10,
    live_dir: str | os.PathLike | None = None,
    live_label: str = "",
    pin_stance_feet: bool = True,
) -> MotionClip:
    """Načte `.arrays.npz`, spustí FitNet + `refine_segment` a vrátí kanonický `MotionClip/1`."""
    torch.set_num_threads(max(1, min(int(threads), 7)))
    p = pathlib.Path(arrays_path)
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)
        kp2d = np.asarray(z["kp2d_det"][..., :2] if "kp2d_det" in files else z["kp2d"][..., :2])
        T = len(kp2d)
        sc = np.asarray(z["kp2d_det_score"]) if "kp2d_det_score" in files else np.isfinite(kp2d).all(-1).astype(np.float32)
        fr = np.asarray(z["frame"]) if "frame" in files else np.arange(T, dtype=np.int32)
        fps_in = float(z["fps"]) if "fps" in files else None
        cx_raw = np.asarray(z["cam_cx"]) if "cam_cx" in files else None
        cy_raw = np.asarray(z["cam_cy"]) if "cam_cy" in files else None
        fx_raw = np.asarray(z["cam_fx"]) if "cam_fx" in files else None

        R_cw_seq, t_cw_seq = None, None
        if {"head_pos_world", "head_rot_world", "head_pos_cam", "head_rot_cam"} <= files:
            R_hw = Rotation.from_rotvec(np.asarray(z["head_rot_world"], float)).as_matrix()
            R_hc = Rotation.from_rotvec(np.asarray(z["head_rot_cam"], float)).as_matrix()
            R_cw_seq = np.einsum("tij,tkj->tik", R_hc, R_hw)[:T]
            t_hw = np.asarray(z["head_pos_world"], float)[:T]
            t_hc = np.asarray(z["head_pos_cam"], float)[:T]
            t_cw_seq = t_hc - np.einsum("tij,tj->ti", R_cw_seq, t_hw)
        elif {"R_cw", "t_cw"} <= files:
            R_cw_seq = np.asarray(z["R_cw"], float)[:T]
            t_cw_seq = np.asarray(z["t_cw"], float)[:T]

        src_ground: dict | None = None
        if any(k in files for k in ("ground_R", "ground_shift", "ground_d")):
            src_ground = {
                "ground_R": (np.asarray(z["ground_R"], float) if "ground_R" in files else np.eye(3)).tolist(),
                "ground_shift": (np.asarray(z["ground_shift"], float) if "ground_shift" in files else np.zeros(3)).tolist(),
                "ground_d": float(np.asarray(z["ground_d"]).reshape(-1)[0]) if "ground_d" in files else 0.0,
            }

    stem = video_stem or (
        pathlib.Path(video_path).stem if video_path
        else (p.parent.parent.name if p.parent.name == "segments" else p.parent.name)
    )

    # Skutečné rozlišení a fps z video_path, video.json, masks.npz nebo rozsahu kp2d
    from avatar_one.sdk.core.camera import extract_video_meta_dimensions, reconcile_source_dimensions

    W_vid, H_vid, fps_vid, f_meta = 0.0, 0.0, 0.0, 0.0
    if video_path and pathlib.Path(video_path).is_file():
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                W_vid = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
                H_vid = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
                fps_vid = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cap.release()
        except Exception as exc:
            _LOG.warning("Failed to probe video %s: %s", video_path, exc)
    meta_dir = p.parent.parent if p.parent.name == "segments" else p.parent
    vid_json = meta_dir / "video.json"
    if vid_json.is_file():
        try:
            vmeta = json.loads(vid_json.read_text(encoding="utf-8"))
            if W_vid <= 0.0 or H_vid <= 0.0:
                W_vid, H_vid = extract_video_meta_dimensions(vmeta)
            if fps_vid <= 0.0:
                fps_vid = float((vmeta.get("source") or {}).get("fps") or 0.0)
            f_meta = float(((vmeta.get("camera") or {}).get("intrinsics") or {}).get("f_px") or 0.0)
        except Exception as exc:
            _LOG.warning("Failed to parse video.json %s: %s", vid_json, exc)
    if W_vid <= 0.0 or H_vid <= 0.0:
        try:
            from avatar_one.sdk.perception.masks import find_mask_cache
            mp_dim = find_mask_cache(stem, cache_dir=cache_dir)
            if mp_dim is not None:
                with np.load(mp_dim, allow_pickle=False) as mz:
                    if "W" in mz.files and "H" in mz.files:
                        W_vid = float(mz["W"])
                        H_vid = float(mz["H"])
                    elif "mask" in mz.files and len(mz["mask"]) > 0:
                        sc_m = float(mz["scale"]) if "scale" in mz.files else 1.0
                        H_vid = float(mz["mask"].shape[1]) / max(sc_m, 1e-3)
                        W_vid = float(mz["mask"].shape[2]) / max(sc_m, 1e-3)
        except Exception as exc:
            _LOG.warning("Failed to probe mask cache dimensions for %s: %s", stem, exc)
    W_cam, H_cam = reconcile_source_dimensions(W_vid, H_vid, kp2d=kp2d, score=sc)
    if W_cam <= 0.0 or H_cam <= 0.0:
        W_cam, H_cam = 1920.0, 1080.0
    if W_vid > 0.0 and W_cam > 1.15 * W_vid:
        f_meta = 0.0

    if fps_in is not None:
        fps = fps_in
    else:
        raw_fps = fps_vid if fps_vid > 1.0 else 30.0
        pos_d = np.diff(np.asarray(fr, dtype=np.int64))
        pos_d = pos_d[pos_d > 0]
        f_step = max(1, int(round(float(np.median(pos_d))))) if len(pos_d) else 1
        fps = raw_fps / float(f_step)
    cx_t = cx_raw.astype(np.float32) if cx_raw is not None else np.full(T, 0.5 * W_cam, np.float32)
    cy_t = cy_raw.astype(np.float32) if cy_raw is not None else np.full(T, 0.5 * H_cam, np.float32)
    f_def = f_meta if f_meta > 10.0 else 0.85 * max(W_cam, H_cam)
    f_t = fx_raw.astype(np.float32) if fx_raw is not None else np.full(T, f_def, np.float32)
    if cx_raw is not None and cy_raw is not None:
        w0, h0 = 2.0 * float(np.median(cx_t)), 2.0 * float(np.median(cy_t))
        if w0 >= 32.0 and h0 >= 32.0 and W_cam > 1.15 * w0 and H_cam > 1.15 * h0:
            sx, sy = W_cam / w0, H_cam / h0
            if abs(sx - sy) / max(sx, sy) < 0.05:
                s_up = np.float32(0.5 * (sx + sy))
                cx_t, cy_t, f_t = cx_t * s_up, cy_t * s_up, f_t * s_up

    resolved = find_default_checkpoint(ckpt_path) if auto_ckpt else (
        pathlib.Path(ckpt_path) if ckpt_path and pathlib.Path(ckpt_path).is_file() else None
    )
    if resolved is not None:
        ck = torch.load(resolved, weights_only=False, map_location=device)
        model = FN.load_checkpoint(ck, device=device).eval()
    else:
        model = FN.build_model(FN.DEFAULT["core"], FN.DEFAULT["img"]).to(device).eval()

    kin = Kin(template=template, device=device)
    if W_vid > 0.0 and H_vid > 0.0:
        est_w, est_h = max(64.0, W_cam), max(64.0, H_cam)
    else:
        est_w, est_h = reconcile_source_dimensions(
            max(64.0, float(np.median(cx_t)) * 2.0),
            max(64.0, float(np.median(cy_t)) * 2.0),
            kp2d=kp2d,
            score=sc,
        )

    is_cnn_model = str(getattr(model, "variant", {}).get("img", "vec")) == "cnn"
    want_sil_refine = refine_steps > 0 and silhouette_steps > 0
    sil_masks: dict[int, np.ndarray] | None = None
    sil_scale = 1.0
    sil_mesh = None
    if want_sil_refine or is_cnn_model:
        sil_masks, sil_scale = _load_clip_masks_from_cache(
            stem, fr, kp2d, sc, cache_dir=cache_dir, src_size=(est_w, est_h)
        )
    if want_sil_refine:
        try:
            from avatar_one.sdk.body.mesh import Mesh
            from avatar_one.sdk.perception.masks import extract_foreground_masks

            rig_p = _find_coarse_rig()
            if rig_p is not None:
                if (sil_masks is None or len(sil_masks) < max(2, min(8, T // 2))) and video_path and pathlib.Path(video_path).is_file():
                    n_samp = min(T, 18)
                    samp_idx = sorted({int(x) for x in np.linspace(0, T - 1, n_samp)})
                    samp_fr = [int(fr[i]) for i in samp_idx]
                    kp_map = {int(fr[i]): np.concatenate([kp2d[i], sc[i, :, None]], axis=-1) for i in samp_idx}
                    fg = extract_foreground_masks(
                        video_path, samp_fr, max_width=480, prefer_outline=True,
                        cache_dir=cache_dir, kp2d_by_frame=kp_map, threads=max(1, int(threads)), video_stem=stem,
                    )
                    if fg.masks and len(fg.masks) >= 2:
                        sil_masks = fg.masks
                        sil_scale = float(fg.scale)
                if sil_masks and len(sil_masks) >= 2:
                    sil_mesh = Mesh.from_rig(rig_p, coarse=True, device=device)
        except Exception as exc:
            _LOG.warning("Failed to prepare silhouette refinement for %s: %s", stem, exc)
            sil_mesh = None

    progress_cb = on_progress
    if live_dir is not None:
        try:
            from avatar_one.sdk.nn.live_preview import LiveIterVisualizer

            viz_mesh = sil_mesh
            if viz_mesh is None:
                rig_p = _find_coarse_rig()
                if rig_p is not None:
                    from avatar_one.sdk.body.mesh import Mesh

                    viz_mesh = Mesh.from_rig(rig_p, coarse=True, device=device)
            viz = LiveIterVisualizer(
                live_dir,
                clip_label=live_label or p.stem,
                frames=fr,
                kp2d=kp2d,
                score=sc,
                f_t=f_t,
                cx_t=cx_t,
                cy_t=cy_t,
                kin=kin,
                video_path=video_path,
                masks=sil_masks,
                mask_scale=sil_scale,
                mesh=viz_mesh,
            )

            def _combined_progress(ev: dict) -> None:
                meta = viz.update(ev)
                if on_progress is not None:
                    on_progress(meta)

            progress_cb = _combined_progress
        except Exception as exc:
            _LOG.warning("Failed to initialize LiveIterVisualizer in %s: %s", live_dir, exc)
            progress_cb = on_progress

    mc = predict_clip(
        kp2d, sc, f_t, cx_t, cy_t, model, kin=kin, frames=fr, fps=fps,
        width=est_w, height=est_h,
        viterbi_r=viterbi_r, refine_steps=refine_steps, R_cw=R_cw_seq, t_cw=t_cw_seq,
        masks=sil_masks, mask_scale=sil_scale, mesh=sil_mesh,
        silhouette_steps=int(silhouette_steps),
        lock_shape=bool(lock_shape),
        on_progress=progress_cb,
        progress_every=int(progress_every),
        video_path=video_path,
        kind=stem,
        pin_stance_feet=bool(pin_stance_feet),
    )
    if src_ground is not None:
        mc.meta["source_ground"] = src_ground
    if resolved is not None:
        tag = "+sil" if mc.meta.get("silhouette_refined") else ""
        mc.solver = f"fitnet/{resolved.stem}+refine{tag}" if refine_steps > 0 else f"fitnet/{resolved.stem}"
    return mc
