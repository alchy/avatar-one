"""Unit testy sjednocení kanonické kostry rigu (Fáze 3: P1 + P2 + P5)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from avatar_one.sdk.core.body_assets import find_base_rig, find_body_rig
from avatar_one.sdk.body.kin import Kin, rotvec_to_R
from avatar_one.sdk.body.mesh import Mesh
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.core.paths import (
    DEFAULT_SPECIES_TEMPLATE,
    RAGDOLL_SPECIES_TEMPLATE,
    REPO_ROOT,
    RIG_SPECIES_TEMPLATE,
    default_species_template,
)
from avatar_one.sdk.core.species import load_template, template_sha8
from avatar_one.sdk.fit.metrics import evaluate_motion_clip, motion_metrics_provenance
from avatar_one.sdk.runtime.preview import compute_pipeline_fingerprint


def test_p1_kin_and_mesh_skeleton_match_within_0_1_mm() -> None:
    """P1 invariant: `Kin()` a `Mesh.default().k` mají shodných všech 25 kloubů <= 0.1 mm (1e-4 m)."""
    assert RIG_SPECIES_TEMPLATE.is_file()
    assert RAGDOLL_SPECIES_TEMPLATE.is_file()
    assert DEFAULT_SPECIES_TEMPLATE == RIG_SPECIES_TEMPLATE

    rig_p = find_body_rig()
    if rig_p is None:
        pytest.skip("Chybí výchozí rig těla (default_body_rig.npz / base_rig.npz)")
    mesh = Mesh.default(coarse=True, device="cpu")
    assert mesh is not None
    kin = Kin(device="cpu")

    # Identický posun pánve (< 1e-7) -> žádný 4cm skok mezi refine a DQS meshem
    off_diff = float((kin.offset[0] - mesh.k.offset[0]).abs().max().item())
    assert off_diff < 1e-7, f"Rozdíl offset[0]: {off_diff}"

    # 1) Klidová póza (H = 1.70 m)
    H_rest = torch.tensor([1.70], dtype=torch.float32)
    R_rest = torch.eye(3, dtype=torch.float32)[None]
    p_rest = torch.zeros((1, 3), dtype=torch.float32)
    q_rest = torch.zeros((1, kin.ndof), dtype=torch.float32)

    kp_kin_rest = kin.keypoints(*kin.fk(R_rest, p_rest, q_rest, H_rest), H_rest)
    kp_mesh_rest = mesh.k.keypoints(*mesh.k.fk(R_rest, p_rest, q_rest, H_rest), H_rest)
    max_err_rest = float((kp_kin_rest - kp_mesh_rest).norm(dim=-1).max().item())
    assert max_err_rest <= 1e-4, f"Odchylka klidové pózy {max_err_rest * 1000:.4f} mm > 0.1 mm"

    # 2) Nenulová testovací póza (dávka T=8, nenulové q, rotace i posun kořene a škály kostí)
    rng = np.random.default_rng(20261223)
    T = 8
    lo = kin.rom_lo.numpy()
    hi = kin.rom_hi.numpy()
    q_np = rng.uniform(0.35 * lo, 0.35 * hi, size=(T, kin.ndof)).astype(np.float32)
    rv_np = rng.normal(scale=0.45, size=(T, 3)).astype(np.float32)
    pel_np = rng.normal(loc=[0.05, -0.10, 3.10], scale=0.25, size=(T, 3)).astype(np.float32)
    H_np = rng.uniform(1.58, 1.86, size=(T,)).astype(np.float32)
    bone_np = rng.uniform(0.93, 1.07, size=(T, 12)).astype(np.float32)

    qt = torch.as_tensor(q_np)
    Rt = rotvec_to_R(torch.as_tensor(rv_np))
    pt = torch.as_tensor(pel_np)
    Ht = torch.as_tensor(H_np)
    bt = torch.as_tensor(bone_np)

    rp_kin = kin.pelvis_to_root(Rt, pt, Ht)
    rp_mesh = mesh.k.pelvis_to_root(Rt, pt, Ht)
    assert float((rp_kin - rp_mesh).norm(dim=-1).max().item()) <= 1e-6

    kp_kin = kin.keypoints(*kin.fk(Rt, rp_kin, qt, Ht, bt), Ht)
    kp_mesh = mesh.k.keypoints(*mesh.k.fk(Rt, rp_mesh, qt, Ht, bt), Ht)
    max_err_pose = float((kp_kin - kp_mesh).norm(dim=-1).max().item())
    assert max_err_pose <= 1e-4, f"Odchylka nenulové pózy {max_err_pose * 1000:.4f} mm > 0.1 mm"

    # Také base_rig.npz (pokud je přítomen) nese shodnou kanonickou šablonu
    base_rp = find_base_rig()
    if base_rp is not None:
        base_mesh = Mesh.from_rig(base_rp, coarse=True, device="cpu")
        kp_base = base_mesh.k.keypoints(*base_mesh.k.fk(Rt, rp_kin, qt, Ht, bt), Ht)
        assert float((kp_kin - kp_base).norm(dim=-1).max().item()) <= 1e-4


def test_p2_pelvis_root_roundtrip_torch_and_numpy() -> None:
    """P2: `pelvis_to_root` a `root_to_pelvis` jsou přesné inverze v PyTorch i NumPy (skalár i `(T,)` `H`)."""
    kin = Kin(device="cpu")
    rng = np.random.default_rng(42)
    T = 6
    R_np = rotvec_to_R(torch.tensor(rng.normal(scale=0.6, size=(T, 3)), dtype=torch.float32)).numpy()
    pel_np = rng.normal(scale=1.2, size=(T, 3)).astype(np.float32)
    H_scalar = 1.74
    H_vec_np = rng.uniform(1.55, 1.90, size=(T,)).astype(np.float32)

    # 1) NumPy: skalární H, vektorové (T,) H i 1-snímkový tvar (3,3)/(3,)
    for H_arg in (H_scalar, H_vec_np):
        root_np = kin.pelvis_to_root(R_np, pel_np, H_arg)
        assert isinstance(root_np, np.ndarray) and root_np.shape == (T, 3)
        pel_back = kin.root_to_pelvis(R_np, root_np, H_arg)
        assert isinstance(pel_back, np.ndarray) and np.allclose(pel_back, pel_np, atol=1e-6)

    root_single = kin.pelvis_to_root(R_np[0], pel_np[0], H_scalar)
    assert isinstance(root_single, np.ndarray) and root_single.shape == (3,)
    assert np.allclose(kin.root_to_pelvis(R_np[0], root_single, H_scalar), pel_np[0], atol=1e-6)

    # 2) PyTorch + autograd + FK konzistence (Pw[:, 0] == pel)
    Rt = torch.tensor(R_np, dtype=torch.float32, requires_grad=True)
    pt = torch.tensor(pel_np, dtype=torch.float32, requires_grad=True)
    Ht_vec = torch.tensor(H_vec_np, dtype=torch.float32)

    for H_t in (H_scalar, Ht_vec):
        rp_t = kin.pelvis_to_root(Rt, pt, H_t)
        assert torch.is_tensor(rp_t) and rp_t.shape == (T, 3)
        pel_rt = kin.root_to_pelvis(Rt, rp_t, H_t)
        assert torch.allclose(pel_rt, pt, atol=1e-6)

        # Shoda Torch vs NumPy
        H_np_ref = H_t.numpy() if torch.is_tensor(H_t) else H_t
        assert np.allclose(rp_t.detach().numpy(), kin.pelvis_to_root(R_np, pel_np, H_np_ref), atol=1e-6)

        # Ověření, že FK s `root_p = pelvis_to_root(R, pel, H)` umístí segment 0 přesně do `pel`
        Hh = H_t if torch.is_tensor(H_t) else torch.full((T,), float(H_t), dtype=torch.float32)
        _, Pw, _ = kin.fk(Rt, rp_t, torch.zeros((T, kin.ndof), dtype=torch.float32), Hh)
        assert torch.allclose(Pw[:, 0], pt, atol=1e-6)

    loss = kin.pelvis_to_root(Rt, pt, Ht_vec).pow(2).sum()
    loss.backward()
    assert Rt.grad is not None and torch.isfinite(Rt.grad).all() and float(Rt.grad.abs().sum()) > 0.0
    assert pt.grad is not None and torch.allclose(pt.grad, 2.0 * kin.pelvis_to_root(Rt.detach(), pt.detach(), Ht_vec))


def test_p2_no_raw_offset0_outside_kin_py() -> None:
    """P2 architektonické pravidlo: mimo `sdk/body/kin.py` žádný modul v SDK nečte `.offset[0`."""
    pkg_root = REPO_ROOT / "python" / "src" / "avatar_one"
    allowed = pkg_root / "sdk" / "body" / "kin.py"
    offenders: list[str] = []
    for fp in sorted(pkg_root.rglob("*.py")):
        if fp == allowed:
            continue
        for lineno, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            if ".offset[0" in line:
                offenders.append(f"{fp.relative_to(pkg_root)}:{lineno}: {line.strip()}")
    assert not offenders, f"Nalezen přímý přístup k .offset[0 mimo sdk/body/kin.py: {offenders}"


def test_skeleton_env_switch_and_p5_provenance(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Ověří přepínač `AVATAR_ONE_SKELETON=rig|ragdoll` a P5 provenienci v metrikách i `pipeline_hash`."""
    monkeypatch.delenv("AVATAR_ONE_SKELETON", raising=False)
    assert default_species_template() == RIG_SPECIES_TEMPLATE
    kin_rig = Kin()
    assert kin_rig.t.id == "human-ragdoll-avatar"
    hash_rig = compute_pipeline_fingerprint()
    prov_rig = motion_metrics_provenance()
    assert prov_rig["skeleton_id"] == "human-ragdoll-avatar"
    assert re.fullmatch(r"[0-9a-f]{8}", prov_rig["skeleton_sha8"])
    assert prov_rig["skeleton_sha8"] == template_sha8(load_template(RIG_SPECIES_TEMPLATE))
    if find_body_rig() is not None:
        assert prov_rig["body_rig"] in ("default_body_rig.npz", "base_rig.npz")

    monkeypatch.setenv("AVATAR_ONE_SKELETON", "ragdoll")
    assert default_species_template() == RAGDOLL_SPECIES_TEMPLATE
    kin_rag = Kin()
    assert kin_rag.t.id == "human-ragdoll"
    # Ramena se mezi rig a ragdoll liší o ~9.7 cm při H=1.70 m
    H = torch.tensor([1.70], dtype=torch.float32)
    R = torch.eye(3, dtype=torch.float32)[None]
    p = torch.zeros((1, 3), dtype=torch.float32)
    q = torch.zeros((1, kin_rig.ndof), dtype=torch.float32)
    kp_rig = kin_rig.keypoints(*kin_rig.fk(R, kin_rig.pelvis_to_root(R, p, H), q, H), H)
    kp_rag = kin_rag.keypoints(*kin_rag.fk(R, kin_rag.pelvis_to_root(R, p, H), q, H), H)
    sh_idx = kin_rig.kp_names.index("shoulder_l")
    sh_diff_cm = float((kp_rig[0, sh_idx] - kp_rag[0, sh_idx]).norm().item()) * 100.0
    assert sh_diff_cm > 8.0

    hash_rag = compute_pipeline_fingerprint()
    assert hash_rag != hash_rig, "Změna AVATAR_ONE_SKELETON musí změnit pipeline_hash"
    prov_rag = motion_metrics_provenance()
    assert prov_rag["skeleton_id"] == "human-ragdoll"
    assert prov_rag["skeleton_sha8"] != prov_rig["skeleton_sha8"]

    # evaluate_motion_clip(..., include_provenance=True) + CLI `motion-metrics`
    monkeypatch.setenv("AVATAR_ONE_SKELETON", "rig")
    clip = MotionClip(
        frames=np.arange(12, dtype=int),
        fps=30.0,
        q=np.zeros((12, kin_rig.ndof), dtype=float),
        root_pos=np.zeros((12, 3), dtype=float),
        root_rot=np.zeros((12, 3), dtype=float),
    )
    m_with_prov = evaluate_motion_clip(clip, include_provenance=True)
    assert m_with_prov["skeleton_id"] == "human-ragdoll-avatar"
    assert m_with_prov["skeleton_sha8"] == prov_rig["skeleton_sha8"]

    npz_p = tmp_path / "0-11.arrays.npz"
    np.savez_compressed(
        npz_p,
        frame=clip.frames.astype(np.int32),
        fps=np.float32(30.0),
        q_fit=clip.q.astype(np.float32),
        root_pos_fit=clip.root_pos.astype(np.float32),
        root_rot_fit=clip.root_rot.astype(np.float32),
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python" / "src"), "AVATAR_ONE_SKELETON": "rig"}
    proc = subprocess.run(
        [sys.executable, "-m", "avatar_one.sdk.workflow", "motion-metrics", "--arrays", str(npz_p), "--existing"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    payloads = [
        json.loads(ln)
        for ln in proc.stdout.splitlines()
        if ln.strip().startswith("{") and '"ithaca-motion-metrics/1"' in ln
    ]
    assert len(payloads) == 1
    assert payloads[0]["skeleton_id"] == "human-ragdoll-avatar"
    assert payloads[0]["skeleton_sha8"] == prov_rig["skeleton_sha8"]
    assert "body_rig" in payloads[0]


def test_p3_legacy_ragdoll_pelvis_alignment_and_bones_grad(tmp_path: pathlib.Path) -> None:
    """P3: `_load_clip_sample` zachová 3D světovou polohu pánve (< 1e-5 m) a `train_step_teacher` učí `model.bones`."""
    from avatar_one.sdk.nn import build_model, train_step_teacher
    from avatar_one.sdk.nn.train import _load_clip_sample

    kin_rig = Kin(RIG_SPECIES_TEMPLATE, device="cpu")
    kin_rag = Kin(RAGDOLL_SPECIES_TEMPLATE, device="cpu")
    assert kin_rig.t.id == "human-ragdoll-avatar"
    assert kin_rag.t.id == "human-ragdoll"

    rng = np.random.default_rng(20261228)
    T = 10
    q_fit = rng.normal(scale=0.1, size=(T, kin_rig.ndof)).astype(np.float32)
    rp_rag = rng.normal(loc=[0.1, 0.0, 2.8], scale=0.2, size=(T, 3)).astype(np.float32)
    rr_fit = rng.normal(scale=0.5, size=(T, 3)).astype(np.float32)
    kp2d = np.full((T, kin_rig.nkp, 2), [960.0, 540.0], dtype=np.float32)
    kp2d[:, :, 0] += np.linspace(-80.0, 80.0, kin_rig.nkp)[None, :]
    kp2d[:, :, 1] += np.linspace(-180.0, 180.0, kin_rig.nkp)[None, :]
    sc = np.ones((T, kin_rig.nkp), dtype=np.float32)
    R_cw = np.tile(np.diag([-1.0, -1.0, 1.0]).astype(np.float32), (T, 1, 1))
    t_cw = np.tile(np.array([0.0, 0.9, 3.2], dtype=np.float32), (T, 1))

    legacy_npz = tmp_path / "legacy.arrays.npz"
    np.savez_compressed(
        legacy_npz,
        frame=np.arange(T, dtype=np.int32),
        fps=np.float32(30.0),
        q_fit=q_fit,
        root_pos_fit=rp_rag,
        root_rot_fit=rr_fit,
        kp2d_det=kp2d,
        kp2d_det_score=sc,
        cam_fx=np.full(T, 1200.0, dtype=np.float32),
        cam_cx=np.full(T, 960.0, dtype=np.float32),
        cam_cy=np.full(T, 540.0, dtype=np.float32),
        R_cw=R_cw,
        t_cw=t_cw,
    )

    inp, mc_rig = _load_clip_sample(legacy_npz, kin_rig, is_cnn=False, device="cpu")
    # `root_pos` muselo být přepočteno z ragdoll na rig, ale 3D pozice pánve `Pw[:, 0]` musí sedět < 1e-5 m
    assert not np.allclose(mc_rig.root_pos, rp_rag, atol=1e-3)
    Rt = rotvec_to_R(torch.tensor(rr_fit, dtype=torch.float32))
    Ht = torch.full((T,), float(mc_rig.height), dtype=torch.float32)
    qt = torch.tensor(q_fit, dtype=torch.float32)
    _, Pw_rag, _ = kin_rag.fk(Rt, torch.tensor(rp_rag, dtype=torch.float32), qt, Ht)
    _, Pw_rig, _ = kin_rig.fk(Rt, torch.tensor(mc_rig.root_pos, dtype=torch.float32), qt, Ht)
    pel_err_m = float((Pw_rig[:, 0] - Pw_rag[:, 0]).norm(dim=-1).max().item())
    assert pel_err_m < 1e-5, f"Chyba 3D pánve {pel_err_m:.2e} m >= 1e-5 m"

    # Pokud `.arrays.npz` explicitně deklaruje `skeleton_id == "human-ragdoll-avatar"`, `root_pos_fit` se nemění
    native_npz = tmp_path / "native_rig.arrays.npz"
    np.savez_compressed(
        native_npz,
        skeleton_id=np.array("human-ragdoll-avatar"),
        frame=np.arange(T, dtype=np.int32),
        q_fit=q_fit,
        root_pos_fit=rp_rag,
        root_rot_fit=rr_fit,
        kp2d_det=kp2d,
        kp2d_det_score=sc,
    )
    _, mc_native = _load_clip_sample(native_npz, kin_rig, is_cnn=False, device="cpu")
    assert np.allclose(mc_native.root_pos, rp_rag, atol=1e-6)

    # Gap B: `train_step_teacher` musí šířit nenulové gradienty do `model.bones` (i při nulovém počátku L2 prioru přes FK)
    torch.manual_seed(7)
    model = build_model("gru", "vec")
    with torch.no_grad():
        last_lin = model.bones.mlp[-1]
        last_lin.weight.zero_()
        last_lin.bias.zero_()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = train_step_teacher(model, opt, inp, mc_rig, kin_rig, w_q=0.35, w_reproj=6.0)
    assert "bones_prior" in metrics and "reproj_2d" in metrics
    bones_grad_norm = sum(
        float(p.grad.detach().abs().sum().item())
        for p in model.bones.parameters()
        if p.grad is not None
    )
    assert bones_grad_norm > 1e-7, f"Očekáván nenulový gradient v model.bones přes FK, ale norm={bones_grad_norm}"

