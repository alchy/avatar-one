"""Unit & integration tests for intrinsic UV albedo delighting and multi-scale detail synthesis."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from avatar_one.sdk.core.camera import Camera
from avatar_one.sdk.core.motion import MotionClip
from avatar_one.sdk.fit.texture import (
    delight_baked_albedo,
    generate_body_normal_map,
    synthesize_multiscale_detail_maps,
)
from avatar_one.sdk.fit.texture.body_bake import bake_body_texture, generate_body_bump_map
from avatar_one.sdk.fit.texture.delight import specular_despike


def _sphere_uv_normals(h: int = 128, w: int = 128) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1)) * 2.0 - 1.0
    ny = 1.0 - (yy / max(h - 1, 1)) * 2.0
    r2 = nx * nx + ny * ny
    cov = r2 <= 0.82
    nz = np.sqrt(np.maximum(1.0 - np.minimum(r2, 1.0), 0.0))
    normals = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    normals[~cov] = 0.0
    return normals, cov


def _lit_bgr_from_albedo(albedo_bgr: tuple[int, int, int], shade: np.ndarray, cov: np.ndarray) -> np.ndarray:
    base = np.asarray(albedo_bgr, dtype=np.float32) / 255.0
    lin = np.power(base, 2.2)[None, None, :] * np.clip(shade, 0.12, 2.5)[..., None]
    srgb = np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)
    img = np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)
    img[~cov] = (15, 25, 35)
    return img


def test_sh1_delighting_removes_directional_lighting_and_preserves_chroma() -> None:
    normals, cov = _sphere_uv_normals(128, 128)
    shade = np.clip(0.85 + 0.36 * normals[..., 0] + 0.30 * normals[..., 1], 0.25, 1.65)
    lit = _lit_bgr_from_albedo((130, 165, 205), shade, cov)

    delit = delight_baked_albedo(lit, cov, uv_normals=normals, strength=0.85)
    assert delit.shape == lit.shape and delit.dtype == np.uint8
    # Uncovered texels must remain strictly untouched
    assert np.array_equal(delit[~cov], lit[~cov])

    lab_in = cv2.cvtColor(lit.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab_out = cv2.cvtColor(delit.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    std_in = float(np.std(lab_in[cov, 0]))
    std_out = float(np.std(lab_out[cov, 0]))
    assert std_out < std_in * 0.42, f"Expected strong shading reduction: {std_out:.2f} vs {std_in:.2f}"

    # Left vs right key-light asymmetry and top vs bottom studio shadow asymmetry must both drop sharply
    left = cov & (normals[..., 0] < -0.35)
    right = cov & (normals[..., 0] > 0.35)
    top = cov & (normals[..., 1] > 0.35)
    bot = cov & (normals[..., 1] < -0.35)
    assert abs(float(lab_out[right, 0].mean() - lab_out[left, 0].mean())) < 0.35 * abs(
        float(lab_in[right, 0].mean() - lab_in[left, 0].mean())
    )
    assert abs(float(lab_out[top, 0].mean() - lab_out[bot, 0].mean())) < 0.35 * abs(
        float(lab_in[top, 0].mean() - lab_in[bot, 0].mean())
    )

    # Strict preservation of mean lightness and mean Lab chromaticity (a*, b*)
    assert abs(float(lab_out[cov, 0].mean() - lab_in[cov, 0].mean())) < 1.5
    assert abs(float(lab_out[cov, 1].mean() - lab_in[cov, 1].mean())) < 1.5
    assert abs(float(lab_out[cov, 2].mean() - lab_in[cov, 2].mean())) < 1.5


def test_sh1_delighting_huber_rejects_saturation_outliers() -> None:
    normals, cov = _sphere_uv_normals(128, 128)
    shade = np.clip(0.85 + 0.34 * normals[..., 0] + 0.28 * normals[..., 1], 0.28, 1.6)
    lit = _lit_bgr_from_albedo((125, 160, 200), shade, cov)

    # Inject extreme dark and clipped bright clothing/logo outliers on opposite sides
    dark_out = cov & (normals[..., 0] > 0.45) & (normals[..., 1] > 0.1)
    bright_out = cov & (normals[..., 0] < -0.45) & (normals[..., 1] < -0.1)
    lit[dark_out] = (4, 4, 4)
    lit[bright_out] = (254, 254, 254)
    clean = cov & (~dark_out) & (~bright_out)

    delit = delight_baked_albedo(lit, cov, uv_normals=normals, strength=0.80)
    lab_in = cv2.cvtColor(lit.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab_out = cv2.cvtColor(delit.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    assert float(np.std(lab_out[clean, 0])) < float(np.std(lab_in[clean, 0])) * 0.55


def test_delighting_preserves_white_clothing_brightness() -> None:
    normals, cov = _sphere_uv_normals(128, 128)
    # 1) Uniform white clothing
    white_u = np.zeros((128, 128, 3), dtype=np.uint8)
    white_u[cov] = (235, 235, 235)
    out_u = delight_baked_albedo(white_u, cov, uv_normals=normals, strength=0.55)
    assert float(out_u[cov].mean()) > 230.0
    assert float(np.abs(out_u[cov].astype(np.float32) - out_u[cov].mean(axis=1, keepdims=True)).max()) < 3.0

    # 2) Shaded white clothing (still bright overall, must remain > 195 with neutral chroma)
    shade = np.clip(0.92 + 0.18 * normals[..., 1], 0.65, 1.15)
    white_s = _lit_bgr_from_albedo((225, 225, 225), shade, cov)
    out_s = delight_baked_albedo(white_s, cov, uv_normals=normals, strength=0.55)
    assert float(out_s[cov].mean()) > 195.0
    assert float(np.std(out_s[cov].astype(np.float32))) < float(np.std(white_s[cov].astype(np.float32)))


def test_specular_despike_suppresses_isolated_glare_and_restores_chroma() -> None:
    _, cov = _sphere_uv_normals(128, 128)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[cov] = (128, 162, 204)
    cv2.circle(img, (64, 64), 7, (252, 252, 252), -1)

    despiked = specular_despike(img, coverage_mask=cov, strength=0.80)
    delit = delight_baked_albedo(img, cov, uv_normals=None, strength=0.65)

    for res in (despiked, delit):
        peak_before = float(img[64, 64].mean())
        peak_after = float(res[64, 64].mean())
        assert peak_after < peak_before - 20.0, f"Specular hotspot not suppressed: {peak_after:.1f} vs {peak_before:.1f}"
        # Warm skin chroma (R > B) partially restored inside desaturated glare spot
        assert int(res[64, 64, 2]) > int(res[64, 64, 0]) + 10
        # Non-glare skin ring remains stable
        ring = cov.copy()
        cv2.circle(ring.view(np.uint8), (64, 64), 14, 0, -1)
        assert float(np.abs(res[ring].astype(np.float32) - img[ring].astype(np.float32)).mean()) < 2.5


def test_delighting_without_normals_and_edge_cases() -> None:
    h, w = 96, 96
    cov = np.ones((h, w), dtype=bool)
    grad = np.linspace(0.68, 1.28, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    lit = _lit_bgr_from_albedo((130, 160, 195), grad, cov)

    out = delight_baked_albedo(lit, cov, uv_normals=None, strength=0.65)
    lab_in = cv2.cvtColor(lit.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab_out = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    assert float(np.std(lab_out[..., 0])) < float(np.std(lab_in[..., 0])) * 0.72
    assert abs(float(lab_out[..., 0].mean() - lab_in[..., 0].mean())) < 1.5

    # Edge cases: strength=0 and empty mask must return exact copy
    assert np.array_equal(delight_baked_albedo(lit, cov, strength=0.0), lit)
    empty = np.zeros((h, w), dtype=bool)
    assert np.array_equal(delight_baked_albedo(lit, empty, strength=0.6), lit)


def test_multiscale_detail_maps_bump_and_opengl_normal_contract() -> None:
    h, w = 128, 128
    # 1) Flat texture with micro_skin_strength=0 -> exact neutral bump=128 and BGR=(255, 128, 128)
    flat = np.full((h, w, 3), (120, 120, 120), dtype=np.uint8)
    dm_flat = synthesize_multiscale_detail_maps(flat, micro_skin_strength=0.0)
    assert dm_flat["bump_u8"].shape == (h, w) and dm_flat["bump_u8"].dtype == np.uint8
    assert dm_flat["normal_bgr"].shape == (h, w, 3) and dm_flat["normal_bgr"].dtype == np.uint8
    assert np.all(dm_flat["bump_u8"] == 128)
    assert np.all(dm_flat["normal_bgr"] == np.array([255, 128, 128], dtype=np.uint8))

    # 2) Raised Gaussian bump at center -> verify OpenGL tangent-space normal signs (+X right, +Y up, +Z out)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gauss = np.exp(-((xx - 64.0) ** 2 + (yy - 64.0) ** 2) / (2.0 * 4.5**2))
    val = np.clip(np.round(110.0 + 110.0 * gauss), 0.0, 255.0).astype(np.uint8)
    bump_tex = np.stack([val, val, val], axis=-1)
    cov = np.zeros((h, w), dtype=bool)
    cov[12:-12, 12:-12] = True

    dm = synthesize_multiscale_detail_maps(bump_tex, coverage_mask=cov, micro_skin_strength=0.0)
    n_bgr = dm["normal_bgr"]
    # BGR = (B_z, G_y, R_x) -> left slope tilts -X (R_x < 128), right slope tilts +X (R_x > 128)
    assert int(n_bgr[64, 60, 2]) < 120 and int(n_bgr[64, 68, 2]) > 136
    # Top slope (y < 64) tilts +Y up (G_y > 128), bottom slope (y > 64) tilts -Y down (G_y < 128)
    assert int(n_bgr[60, 64, 1]) > 136 and int(n_bgr[68, 64, 1]) < 120
    # Z outward and unit-length encoded everywhere
    n_xyz = (n_bgr[..., ::-1].astype(np.float32) / 255.0) * 2.0 - 1.0
    norms = np.linalg.norm(n_xyz, axis=-1)
    assert float(np.abs(norms - 1.0).max()) < 0.03
    assert int(n_bgr[..., 0].min()) > 128
    # Uncovered border stays flat neutral
    assert np.all(dm["bump_u8"][~cov] == 128)
    assert np.all(n_bgr[~cov] == np.array([255, 128, 128], dtype=np.uint8))


def test_multiscale_skin_selective_micro_grain_and_multiband_energy() -> None:
    skin_tex = np.full((128, 128, 3), (135, 165, 210), dtype=np.uint8)
    fabric_tex = np.full((128, 128, 3), (185, 95, 50), dtype=np.uint8)

    dm_skin = synthesize_multiscale_detail_maps(skin_tex, micro_skin_strength=0.25)
    dm_fab = synthesize_multiscale_detail_maps(fabric_tex, micro_skin_strength=0.25)
    std_skin = float(np.std(dm_skin["bump_u8"].astype(np.float32)))
    std_fab = float(np.std(dm_fab["bump_u8"].astype(np.float32)))
    assert std_skin > 2.5 * std_fab and std_fab > 0.3

    # Deterministic across repeated calls
    dm_skin_2 = synthesize_multiscale_detail_maps(skin_tex, micro_skin_strength=0.25)
    assert np.array_equal(dm_skin["bump_u8"], dm_skin_2["bump_u8"])
    assert np.array_equal(dm_skin["normal_bgr"], dm_skin_2["normal_bgr"])

    # Macro folds (sigma=6) & meso contours (sigma=2) both yield clear bump energy
    xx = np.arange(128, dtype=np.float32)[None, :].repeat(128, axis=0)
    folds = np.clip(np.round(130.0 + 45.0 * np.sin(2.0 * np.pi * xx / 32.0)), 0, 255).astype(np.uint8)
    dm_folds = synthesize_multiscale_detail_maps(np.stack([folds] * 3, axis=-1), micro_skin_strength=0.0)
    assert float(np.std(dm_folds["bump_u8"].astype(np.float32))) > 12.0


def test_public_reexports_and_bake_body_texture_delight_flag(monkeypatch) -> None:
    tex = np.full((64, 64, 3), (135, 165, 210), dtype=np.uint8)
    bump = generate_body_bump_map(tex)
    nrm = generate_body_normal_map(tex)
    dm = synthesize_multiscale_detail_maps(tex)
    assert bump.shape == (64, 64) and bump.dtype == np.uint8 and np.array_equal(bump, dm["bump_u8"])
    assert nrm.shape == (64, 64, 3) and nrm.dtype == np.uint8 and np.array_equal(nrm, dm["normal_bgr"])

    # Synthetic 2-view front/back curved strip verifying delight=True harmonizes front/back bias vs delight=False
    v_cyl = np.array(
        [
            [-0.22, 0.2, -0.08], [0.00, 0.2, -0.18], [0.22, 0.2, -0.08],
            [-0.22, 1.2, -0.08], [0.00, 1.2, -0.18], [0.22, 1.2, -0.08],
            [-0.22, 0.2, 0.08], [0.00, 0.2, 0.18], [0.22, 0.2, 0.08],
            [-0.22, 1.2, 0.08], [0.00, 1.2, 0.18], [0.22, 1.2, 0.08],
        ],
        dtype=np.float32,
    )
    t_v = np.array(
        [
            [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
            [6, 10, 7], [6, 9, 10], [7, 11, 8], [7, 10, 11],
        ],
        dtype=np.int32,
    )
    t_uv = np.array(
        [
            [[0.05, 0.10], [0.25, 0.10], [0.25, 0.90]],
            [[0.05, 0.10], [0.25, 0.90], [0.05, 0.90]],
            [[0.25, 0.10], [0.45, 0.10], [0.45, 0.90]],
            [[0.25, 0.10], [0.45, 0.90], [0.25, 0.90]],
            [[0.55, 0.10], [0.75, 0.90], [0.75, 0.10]],
            [[0.55, 0.10], [0.55, 0.90], [0.75, 0.90]],
            [[0.75, 0.10], [0.95, 0.90], [0.95, 0.10]],
            [[0.75, 0.10], [0.75, 0.90], [0.95, 0.90]],
        ],
        dtype=np.float32,
    )

    class _MockMesh:
        def vertices(self, rr, rp, q, H, bone=None, girth=None):
            v_b = torch.tensor(v_cyl, dtype=torch.float32)[None].expand(len(q), -1, -1)
            return torch.bmm(v_b, rr.transpose(1, 2)) + rp[:, None, :]

    monkeypatch.setattr("avatar_one.sdk.fit.texture.body_bake._load_full_rig_and_uv", lambda _p: (_MockMesh(), t_v, t_uv))
    clip = MotionClip(
        frames=np.array([0, 1], dtype=np.int32),
        fps=30.0,
        q=np.zeros((2, 40), dtype=np.float32),
        root_pos=np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 2.5]], dtype=np.float32),
        root_rot=np.array([[0.0, 0.0, 0.0], [0.0, np.pi, 0.0]], dtype=np.float32),
    )
    cam = Camera(width=128, height=128, f=160.0, cx=64.0, cy=92.0)
    f_front = np.full((128, 128, 3), (140, 175, 215), dtype=np.uint8)
    f_back = np.full((128, 128, 3), (85, 110, 140), dtype=np.uint8)

    res_raw = bake_body_texture("mock.npz", clip, [cam, cam], [f_front, f_back], resolution=64, n_views=2, delight=False)
    res_dl = bake_body_texture(
        "mock.npz", clip, [cam, cam], [f_front, f_back], resolution=64, n_views=2, delight=True, delight_strength=0.65
    )
    assert res_dl.coverage_pct > 20.0
    front_m = res_raw.coverage.copy()
    front_m[:, 32:] = False
    back_m = res_raw.coverage.copy()
    back_m[:, :32] = False
    assert front_m.any() and back_m.any()
    gap_raw = abs(float(res_raw.texture_bgr[front_m].mean() - res_raw.texture_bgr[back_m].mean()))
    gap_dl = abs(float(res_dl.texture_bgr[front_m].mean() - res_dl.texture_bgr[back_m].mean()))
    assert gap_dl < gap_raw * 0.72, f"Expected front/back lighting gap reduction: {gap_dl:.1f} vs {gap_raw:.1f}"
