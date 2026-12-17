"""Mini interaktivní Neck Fit Editor pro ladění spline hladkosti, hustoty sítě a tolerance vrcholových normál.

Spuštění:
    PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.head_bridge.neck_fit_editor --port 8788

Zůstává 100 % izolovaný uvnitř `sdk/head_bridge/` (žádná vazba do tělového/pohybového jádra).
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

from .graft import NeckFitParams, stitch_head_pack_to_body
from .loader import default_head_bank_dir, discover_head_banks, load_head_pack

REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
PRESET_PATH = REPO_ROOT / "data" / "derived" / "editor" / "neck_fit_params.json"


def _find_base_rig() -> pathlib.Path:
    for cand in (
        REPO_ROOT / "data" / "derived" / "avatar" / "_base" / "base_rig.npz",
        pathlib.Path("/Users/j/Projects/ithaca-avatar3/data/derived/avatar/_base/base_rig.npz"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Nenalezen base_rig.npz pro Neck Fit Editor.")


def _compute_normals_and_deviation(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vrátí hladké vrcholové normály `(Nv, 3)` a lokální úhlovou odchylku normály od sousedů `(Nv,)` ve stupních."""
    i0, i1, i2 = T[:, 0], T[:, 1], T[:, 2]
    fn = np.cross(V[i1] - V[i0], V[i2] - V[i0])
    N = np.zeros_like(V, dtype=np.float64)
    np.add.at(N, i0, fn)
    np.add.at(N, i1, fn)
    np.add.at(N, i2, fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.vstack([E, E[:, [1, 0]]])
    E = np.unique(E, axis=0)
    eu, ev = E[:, 0], E[:, 1]
    nb = np.zeros_like(N)
    np.add.at(nb, eu, N[ev])
    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
    ang = np.degrees(np.arccos(np.clip((N * nb).sum(axis=1), -1.0, 1.0)))
    return N.astype(np.float32), ang.astype(np.float32)


class _EditorState:
    def __init__(self) -> None:
        import torch
        from avatar_one.sdk.fit.texture.body_bake import _load_full_rig_and_uv

        self.lock = threading.Lock()
        rig_p = _find_base_rig()
        mesh, T_v, T_uv = _load_full_rig_and_uv(rig_p)
        self.h_seg = mesh.seg_names.index("head")
        self.n_seg = mesh.seg_names.index("neck")
        eye1, z1, H1 = torch.eye(3)[None], torch.zeros((1, 3)), torch.tensor([1.70])
        with torch.no_grad():
            self.V_rest = mesh.vertices(eye1, z1, mesh.q_rest[None], H1)[0].cpu().numpy().astype(np.float64)
            _, P0, _ = mesh.k.fk(eye1, z1, mesh.q_rest[None], H1)
            self.P_n0 = P0[0, self.n_seg].cpu().numpy().astype(np.float64)
            self.P_h0 = P0[0, self.h_seg].cpu().numpy().astype(np.float64)
        self.W_rig = mesh.W.cpu().numpy().astype(np.float64)
        self.T_v = T_v.astype(np.int64)
        self.T_uv = T_uv.astype(np.float32)

        self.banks = discover_head_banks(repo_root=REPO_ROOT)
        self.bank_map = {b.id: b.bank_dir for b in self.banks}
        self.current_bank = "default_head"
        self.params = self._load_preset()
        self.cached_key: tuple | None = None
        self.V: np.ndarray | None = None
        self.T: np.ndarray | None = None
        self.part: np.ndarray | None = None
        self.N: np.ndarray | None = None
        self.ang_nb: np.ndarray | None = None
        self.center: np.ndarray = self.P_n0.copy()
        self.metrics: dict = {}
        self.ensure_stitched(self.current_bank, self.params)

    def _load_preset(self) -> NeckFitParams:
        if PRESET_PATH.is_file():
            try:
                d = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
                return NeckFitParams(**{k: d[k] for k in NeckFitParams.__dataclass_fields__ if k in d})
            except Exception:
                pass
        return NeckFitParams()

    def save_preset(self, params: NeckFitParams) -> str:
        PRESET_PATH.parent.mkdir(parents=True, exist_ok=True)
        PRESET_PATH.write_text(json.dumps(params.__dict__, indent=2), encoding="utf-8")
        return str(PRESET_PATH)

    def ensure_stitched(self, bank_id: str, params: NeckFitParams) -> dict:
        key = (bank_id, params)
        with self.lock:
            if self.cached_key == key and self.V is not None:
                return self.metrics
            t0 = time.perf_counter()
            bank_dir = self.bank_map.get(bank_id, default_head_bank_dir(REPO_ROOT))
            pack = load_head_pack(bank_dir, repo_root=REPO_ROOT)
            st = stitch_head_pack_to_body(
                self.V_rest,
                self.T_v,
                self.T_uv,
                pack,
                neck_joint_pos=self.P_n0,
                head_joint_pos=self.P_h0,
                body_skin_weights=self.W_rig,
                head_bone_index=self.h_seg,
                fit_params=params,
            )
            att = st.attached
            V = att.V.astype(np.float32)
            T = att.T.astype(np.int32)
            N, ang_nb = _compute_normals_and_deviation(att.V, att.T)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            self.V, self.T, self.part, self.N, self.ang_nb = V, T, att.part.copy(), N, ang_nb
            self.center = st.frame.o.astype(np.float32) + np.array([0.0, 0.025, 0.0], dtype=np.float32)
            self.current_bank = bank_id
            self.params = params
            self.cached_key = key

            mer = att.info.get("meridian_spline", {}) or {}
            nf = mer.get("normal_fairing", {}) or {}
            self.metrics = {
                "bank_id": bank_id,
                "elapsed_ms": dt_ms,
                "n_verts": int(len(V)),
                "n_tris": int(len(T)),
                "remeshed_dense": bool(mer.get("remeshed_dense", False)),
                "seam_open_edges": int(st.seam_open_edges),
                "seam_dihedral_mean_deg": float(st.seam_dihedral_mean_deg),
                "seam_dihedral_max_deg": float(st.seam_dihedral_max_deg),
                "head_scale": float(st.report.scale_applied),
                "head_height_to_stature": float(st.report.head_height_to_stature),
                "neck_dev_mean_mm": float(mer.get("neck_dev_mean_mm", 0.0)),
                "neck_curv_p95_before": float(mer.get("neck_curv_p95_before", 0.0)),
                "neck_curv_p95_after": float(mer.get("neck_curv_p95_after", 0.0)),
                "normal_diff_mean_before": float(nf.get("normal_diff_mean_deg_before", 0.0)),
                "normal_diff_mean_after": float(nf.get("normal_diff_mean_deg_after", 0.0)),
                "normal_diff_p95_before": float(nf.get("normal_diff_p95_deg_before", 0.0)),
                "normal_diff_p95_after": float(nf.get("normal_diff_p95_deg_after", 0.0)),
                "normal_spine_outward_p95_after": float(nf.get("normal_spine_outward_p95_deg_after", 0.0)),
            }
            return self.metrics

    def render_strip_png(self, mode: str = "clay", yaw_offset: float = 0.0, pitch: float = 5.0) -> bytes:
        with self.lock:
            V, T, part, N, ang_nb, center = self.V, self.T, self.part, self.N, self.ang_nb, self.center
        assert V is not None and T is not None and N is not None and ang_nb is not None and part is not None

        def _render_one(yaw_deg: float, pitch_deg: float, W: int = 380, H: int = 420) -> np.ndarray:
            span = 0.24 if mode == "wire" else 0.30
            yaw, pit = np.radians(yaw_deg), np.radians(pitch_deg)
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pit), np.sin(pit)
            R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32) @ np.array(
                [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]], np.float32
            )
            P = (V - center[None, :]) @ R.T
            Nr = N @ R.T
            v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            tc = (v0 + v1 + v2) / 3.0
            keep = (np.abs(tc[:, 0]) < span * 0.72) & (np.abs(tc[:, 1]) < span * 0.72)
            tk, pk, v0, v1, v2 = T[keep], part[keep], v0[keep], v1[keep], v2[keep]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_n = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            front = fn_n[:, 2] > -0.02
            tk, pk, v0, v1, v2, fn_n = tk[front], pk[front], v0[front], v1[front], v2[front], fn_n[front]

            scale, cx_i, cy_i = H / span, W * 0.5, H * 0.52
            l1 = np.array([0.35, 0.55, 0.76], np.float32); l1 /= np.linalg.norm(l1)
            l2 = np.array([-0.5, 0.2, 0.4], np.float32); l2 /= np.linalg.norm(l2)

            if mode == "wire":
                order = np.argsort((v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0)
                tk, pk, v0, v1, v2, fn_n = tk[order], pk[order], v0[order], v1[order], v2[order], fn_n[order]
                im = Image.new("RGB", (W, H), (18, 20, 26))
                draw = ImageDraw.Draw(im)
                fcols = {0: np.array([65, 92, 128]), 1: np.array([210, 130, 42]), 2: np.array([82, 132, 98])}
                ecols = {0: (125, 180, 255), 1: (255, 222, 85), 2: (145, 235, 165)}
                for i in range(len(tk)):
                    pid = int(pk[i])
                    pts = [
                        (float(v0[i, 0] * scale + cx_i), float(cy_i - v0[i, 1] * scale)),
                        (float(v1[i, 0] * scale + cx_i), float(cy_i - v1[i, 1] * scale)),
                        (float(v2[i, 0] * scale + cx_i), float(cy_i - v2[i, 1] * scale)),
                    ]
                    sh = float(0.28 + 0.72 * max(0.0, float(fn_n[i] @ l1)))
                    fc = tuple(int(np.clip(c * sh, 0, 255)) for c in fcols[pid])
                    draw.polygon(pts, fill=fc, outline=ecols[pid])
                return np.asarray(im)

            img = np.full((H, W, 3), 0.10, dtype=np.float32)
            zbuf = np.full((H, W), -1e9, dtype=np.float32)
            x0, y0 = v0[:, 0] * scale + cx_i, cy_i - v0[:, 1] * scale
            x1, y1 = v1[:, 0] * scale + cx_i, cy_i - v1[:, 1] * scale
            x2, y2 = v2[:, 0] * scale + cx_i, cy_i - v2[:, 1] * scale
            z0, z1, z2 = v0[:, 2], v1[:, 2], v2[:, 2]
            n0, n1, n2 = Nr[tk[:, 0]], Nr[tk[:, 1]], Nr[tk[:, 2]]
            a0, a1, a2 = ang_nb[tk[:, 0]], ang_nb[tk[:, 1]], ang_nb[tk[:, 2]]
            clay_col = np.array([0.80, 0.78, 0.76], dtype=np.float32)

            for i in range(len(tk)):
                minx = max(0, int(np.floor(min(x0[i], x1[i], x2[i]))))
                maxx = min(W - 1, int(np.ceil(max(x0[i], x1[i], x2[i]))))
                miny = max(0, int(np.floor(min(y0[i], y1[i], y2[i]))))
                maxy = min(H - 1, int(np.ceil(max(y0[i], y1[i], y2[i]))))
                if minx > maxx or miny > maxy:
                    continue
                denom = (y1[i] - y2[i]) * (x0[i] - x2[i]) + (x2[i] - x1[i]) * (y0[i] - y2[i])
                if abs(denom) < 1e-6:
                    continue
                XX, YY = np.meshgrid(
                    np.arange(minx, maxx + 1, dtype=np.float32) + 0.5,
                    np.arange(miny, maxy + 1, dtype=np.float32) + 0.5,
                )
                w0 = ((y1[i] - y2[i]) * (XX - x2[i]) + (x2[i] - x1[i]) * (YY - y2[i])) / denom
                w1 = ((y2[i] - y0[i]) * (XX - x2[i]) + (x0[i] - x2[i]) * (YY - y2[i])) / denom
                w2 = 1.0 - w0 - w1
                m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not m.any():
                    continue
                zz = w0 * z0[i] + w1 * z1[i] + w2 * z2[i]
                sub_z = zbuf[miny : maxy + 1, minx : maxx + 1]
                vis = m & (zz > sub_z)
                if not vis.any():
                    continue
                sub_z[vis] = zz[vis]
                nn = w0[vis, None] * n0[i] + w1[vis, None] * n1[i] + w2[vis, None] * n2[i]
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
                diff = 0.24 + 0.66 * np.maximum(0.0, nn @ l1) + 0.20 * np.maximum(0.0, nn @ l2)
                if mode == "normal":
                    # Mapa odchylky vrcholové normály: 0° zelená -> 10° žlutá -> 22°+ červená
                    aa = w0[vis] * a0[i] + w1[vis] * a1[i] + w2[vis] * a2[i]
                    t = np.clip(aa / 22.0, 0.0, 1.0)
                    col = np.stack([
                        np.clip(2.0 * t, 0.0, 1.0),
                        np.clip(2.0 * (1.0 - t), 0.0, 1.0),
                        np.full_like(t, 0.20),
                    ], axis=-1) * diff[:, None]
                else:
                    col = clay_col[None, :] * diff[:, None]
                img[miny : maxy + 1, minx : maxx + 1][vis] = np.clip(col, 0.0, 1.0)
            return (img * 255).astype(np.uint8)

        angles = [
            ("3/4 Front", 32.0 + yaw_offset),
            ("Side Profile (bok krku)", 90.0 + yaw_offset),
            ("Back 3/4", 145.0 + yaw_offset),
        ]
        tiles = []
        for label, yw in angles:
            arr = _render_one(yw, pitch)
            im = Image.fromarray(arr)
            ImageDraw.Draw(im).text((10, 10), f"{label} ({mode})", fill=(245, 248, 255))
            tiles.append(np.asarray(im))
        out = Image.fromarray(np.concatenate(tiles, axis=1))
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()


HTML_PAGE = """<!doctype html>
<html lang="cs">
<head>
<meta charset="utf-8" />
<title>Avatar One — Neck Fit Editor (Spline & Normal Tolerance)</title>
<style>
  :root { --bg:#12151c; --panel:#1a1f2b; --border:#2b3345; --fg:#e8edf7; --muted:#93a0b8; --acc:#4ea1ff; --ok:#4ade80; --warn:#fbbf24; }
  * { box-sizing:border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin:0; background:var(--bg); color:var(--fg); display:flex; height:100vh; overflow:hidden; }
  .sidebar { width:340px; background:var(--panel); border-right:1px solid var(--border); padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; }
  .main { flex:1; display:flex; flex-direction:column; padding:16px; gap:12px; overflow:auto; }
  h1 { font-size:16px; margin:0 0 2px; color:#fff; }
  .sub { font-size:12px; color:var(--muted); margin:0 0 6px; }
  .card { background:#141923; border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:9px; }
  .card h2 { font-size:12px; text-transform:uppercase; letter-spacing:0.06em; color:var(--acc); margin:0; }
  label { display:flex; justify-content:space-between; font-size:12px; color:var(--fg); }
  label span.val { color:var(--acc); font-variant-numeric:tabular-nums; font-weight:600; }
  input[type=range] { width:100%; accent-color:var(--acc); }
  select, button { background:#202736; color:var(--fg); border:1px solid var(--border); border-radius:7px; padding:7px 10px; font-size:12px; cursor:pointer; }
  button.primary { background:var(--acc); color:#0b111c; font-weight:600; border:none; }
  button.active { background:var(--acc); color:#0b111c; font-weight:600; border-color:var(--acc); }
  .row { display:flex; gap:8px; }
  .row > * { flex:1; }
  .metrics { display:grid; grid-template-columns:repeat(4, 1fr); gap:8px; }
  .m { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .m .k { font-size:11px; color:var(--muted); }
  .m .v { font-size:15px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }
  .m .v.ok { color:var(--ok); }
  .viewer { background:#0c0f15; border:1px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:440px; position:relative; }
  .viewer img { max-width:100%; border-radius:6px; display:block; }
  .busy { position:absolute; top:12px; right:14px; background:rgba(78,161,255,0.2); border:1px solid var(--acc); color:#cfe6ff; padding:4px 10px; border-radius:999px; font-size:12px; display:none; }
  .legend { font-size:11px; color:var(--muted); margin-top:6px; }
</style>
</head>
<body>
<div class="sidebar">
  <div>
    <h1>Neck Fit Editor</h1>
    <p class="sub">Spline hladkost, hustota sítě &amp; tolerance vrcholových normál</p>
  </div>

  <div class="card">
    <h2>1. Hlava &amp; Pohled</h2>
    <select id="bank"></select>
    <div class="row">
      <button id="m_clay" class="active" onclick="setMode('clay')">Clay</button>
      <button id="m_wire" onclick="setMode('wire')">Wireframe</button>
      <button id="m_normal" onclick="setMode('normal')">Normály (Δ°)</button>
    </div>
    <label>Natočení (Yaw) <span class="val" id="v_yaw">0°</span></label>
    <input type="range" id="yaw" min="-180" max="180" step="5" value="0" />
    <label>Náklon kamery (Pitch) <span class="val" id="v_pitch">5°</span></label>
    <input type="range" id="pitch" min="-25" max="30" step="1" value="5" />
  </div>

  <div class="card">
    <h2>2. Spline Smoothness &amp; Hustota</h2>
    <label>Spline smoothness (mm) <span class="val" id="v_spline_smooth_mm">0.8</span></label>
    <input type="range" id="spline_smooth_mm" min="0.1" max="3.0" step="0.1" value="0.8" />
    <label>Obvodové vyhlazení σ_θ (mm) <span class="val" id="v_sigma_theta_mm">5.5</span></label>
    <input type="range" id="sigma_theta_mm" min="0.0" max="12.0" step="0.5" value="5.5" />
    <label>Hustota sítě hrana (mm) <span class="val" id="v_target_edge_mm">3.0</span></label>
    <input type="range" id="target_edge_mm" min="2.2" max="6.0" step="0.2" value="3.0" />
    <label>Horní zóna boků (mm) <span class="val" id="v_z_neck_hi_side_mm">30</span></label>
    <input type="range" id="z_neck_hi_side_mm" min="18" max="42" step="2" value="30" />
  </div>

  <div class="card">
    <h2>3. Tolerance vrcholových normál</h2>
    <label>Tolerance od osy páteře (°) <span class="val" id="v_max_spine_tilt_deg">38°</span></label>
    <input type="range" id="max_spine_tilt_deg" min="15" max="60" step="1" value="38" />
    <label>Iterace normal-fairing <span class="val" id="v_normal_iters">16</span></label>
    <input type="range" id="normal_iters" min="0" max="32" step="1" value="16" />
    <label>Síla kroku normál <span class="val" id="v_normal_step">0.45</span></label>
    <input type="range" id="normal_step" min="0.10" max="0.70" step="0.05" value="0.45" />
  </div>

  <div class="row">
    <button class="primary" onclick="applyFit()">Přepočítat fit</button>
    <button onclick="savePreset()">Uložit preset</button>
  </div>
  <div id="status" class="sub"></div>
</div>

<div class="main">
  <div class="metrics">
    <div class="m"><div class="k">Otevřené hrany / Dihedral</div><div class="v ok" id="m_dih">—</div></div>
    <div class="m"><div class="k">Rozdíl normál (před → po)</div><div class="v" id="m_norm">—</div></div>
    <div class="m"><div class="k">Křivost p95 (před → po)</div><div class="v" id="m_curv">—</div></div>
    <div class="m"><div class="k">Síť / Čas přepočtu</div><div class="v" id="m_mesh">—</div></div>
  </div>
  <div class="viewer">
    <div class="busy" id="busy">Počítám spline + normály…</div>
    <img id="preview" alt="Neck Fit Preview" />
    <div class="legend" id="legend">Režim Normály (Δ°): Zelená = hladký krk (&lt;5°), Žlutá = přechod (10°), Červená = lokální deformace (&gt;20°).</div>
  </div>
</div>

<script>
let mode = 'clay';
const paramIds = ['spline_smooth_mm','sigma_theta_mm','target_edge_mm','z_neck_hi_side_mm','max_spine_tilt_deg','normal_iters','normal_step'];

function readParams() {
  const p = { bank: document.getElementById('bank').value };
  for (const id of paramIds) p[id] = parseFloat(document.getElementById(id).value);
  return p;
}
function syncLabels() {
  document.getElementById('v_yaw').textContent = document.getElementById('yaw').value + '°';
  document.getElementById('v_pitch').textContent = document.getElementById('pitch').value + '°';
  document.getElementById('v_spline_smooth_mm').textContent = document.getElementById('spline_smooth_mm').value;
  document.getElementById('v_sigma_theta_mm').textContent = document.getElementById('sigma_theta_mm').value;
  document.getElementById('v_target_edge_mm').textContent = document.getElementById('target_edge_mm').value;
  document.getElementById('v_z_neck_hi_side_mm').textContent = document.getElementById('z_neck_hi_side_mm').value;
  document.getElementById('v_max_spine_tilt_deg').textContent = document.getElementById('max_spine_tilt_deg').value + '°';
  document.getElementById('v_normal_iters').textContent = document.getElementById('normal_iters').value;
  document.getElementById('v_normal_step').textContent = document.getElementById('normal_step').value;
}
function setMode(m) {
  mode = m;
  for (const k of ['clay','wire','normal']) document.getElementById('m_'+k).classList.toggle('active', k===m);
  refreshImage();
}
function refreshImage() {
  const yaw = document.getElementById('yaw').value;
  const pitch = document.getElementById('pitch').value;
  document.getElementById('preview').src = `/render.png?mode=${mode}&yaw=${yaw}&pitch=${pitch}&t=${Date.now()}`;
}
async function applyFit() {
  document.getElementById('busy').style.display = 'block';
  try {
    const res = await fetch('/api/fit', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(readParams()) });
    const m = await res.json();
    document.getElementById('m_dih').textContent = `${m.seam_open_edges} hran | ${m.seam_dihedral_mean_deg}° (max ${m.seam_dihedral_max_deg}°)`;
    document.getElementById('m_norm').textContent = `${m.normal_diff_mean_before}° → ${m.normal_diff_mean_after}° (p95 ${m.normal_diff_p95_after}°)`;
    document.getElementById('m_curv').textContent = `${m.neck_curv_p95_before} → ${m.neck_curv_p95_after}`;
    document.getElementById('m_mesh').textContent = `${m.n_tris} tris | ${m.elapsed_ms} ms`;
    refreshImage();
  } finally {
    document.getElementById('busy').style.display = 'none';
  }
}
async function savePreset() {
  const res = await fetch('/api/save', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(readParams()) });
  const j = await res.json();
  document.getElementById('status').textContent = 'Uloženo: ' + j.saved;
}
async function init() {
  const res = await fetch('/api/state');
  const st = await res.json();
  const sel = document.getElementById('bank');
  for (const b of st.banks) {
    const opt = document.createElement('option');
    opt.value = b; opt.textContent = b;
    if (b === st.bank) opt.selected = true;
    sel.appendChild(opt);
  }
  for (const id of paramIds) {
    if (st.params[id] !== undefined) document.getElementById(id).value = st.params[id];
    document.getElementById(id).addEventListener('input', syncLabels);
    document.getElementById(id).addEventListener('change', applyFit);
  }
  document.getElementById('bank').addEventListener('change', applyFit);
  document.getElementById('yaw').addEventListener('input', () => { syncLabels(); refreshImage(); });
  document.getElementById('pitch').addEventListener('input', () => { syncLabels(); refreshImage(); });
  syncLabels();
  applyFit();
}
init();
</script>
</body>
</html>
"""


def run_server(port: int = 8788) -> None:
    state = _EditorState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/state":
                self._send_json({
                    "bank": state.current_bank,
                    "banks": [b.id for b in state.banks],
                    "params": state.params.__dict__,
                    "metrics": state.metrics,
                })
                return
            if parsed.path == "/render.png":
                qs = urllib.parse.parse_qs(parsed.query)
                mode = qs.get("mode", ["clay"])[0]
                yaw = float(qs.get("yaw", ["0"])[0])
                pitch = float(qs.get("pitch", ["5"])[0])
                png = state.render_strip_png(mode=mode, yaw_offset=yaw, pitch=pitch)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            bank = str(body.get("bank", state.current_bank))
            fields = {k: body[k] for k in NeckFitParams.__dataclass_fields__ if k in body}
            if "normal_iters" in fields:
                fields["normal_iters"] = int(fields["normal_iters"])
            params = NeckFitParams(**fields)
            if self.path == "/api/fit":
                self._send_json(state.ensure_stitched(bank, params))
                return
            if self.path == "/api/save":
                state.ensure_stitched(bank, params)
                saved = state.save_preset(params)
                self._send_json({"saved": saved, "metrics": state.metrics})
                return
            self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    print(f"Neck Fit Editor běží na http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mini Neck Fit Editor (Spline Smoothness & Vertex Normal Tolerance)")
    ap.add_argument("--port", type=int, default=8788)
    args = ap.parse_args()
    run_server(args.port)
