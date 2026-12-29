"""Interactive offline 3D Avatar, Capsule/Skeleton, Eye-Gaze & Effort Viewport."""

from __future__ import annotations

import json
import math
import pathlib

_SKELETON_PAIRS: tuple[tuple[str, str], ...] = (
    ("head_top", "nose"), ("nose", "neck"), ("neck", "shoulder_l"), ("neck", "shoulder_r"), ("shoulder_l", "shoulder_r"), ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"), ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"), ("neck", "hip_l"), ("neck", "hip_r"), ("hip_l", "hip_r"), ("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("ankle_l", "heel_l"), ("ankle_l", "toe_l"),
    ("heel_l", "toe_l"), ("hip_r", "knee_r"), ("knee_r", "ankle_r"), ("ankle_r", "heel_r"), ("ankle_r", "toe_r"), ("heel_r", "toe_r"),
)
_DEFAULT_FACE: dict[str, float] = {"jaw_open": 0.0, "smile": 0.15, "brow_raise": 0.0, "blink": 0.0, "gaze_yaw": 0.0, "gaze_pitch": 0.0}
_BIO_REGIONS: tuple[tuple[str, tuple[str, ...], float, float], ...] = (
    ("legs", ("hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "heel_l", "heel_r", "toe_l", "toe_r"), 2.2, 14.0),
    ("core", ("hip_l", "hip_r", "shoulder_l", "shoulder_r", "neck"), 1.6, 10.0),
    ("arms", ("shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r", "hand_tip_l", "hand_tip_r"), 2.4, 16.0),
    ("neck", ("neck", "nose", "head_top", "eye_l", "eye_r", "ear_l", "ear_r"), 1.4, 10.0),
)


def _read_json(path: pathlib.Path) -> dict:
    try:
        return data if path.is_file() and isinstance(data := json.loads(path.read_text(encoding="utf-8")), dict) else {}
    except Exception:
        return {}


def find_latest_glb(repo_root: pathlib.Path) -> pathlib.Path | None:
    """Return the newest exported `.glb` under `data/derived/editor/` if present."""
    ed = repo_root / "data" / "derived" / "editor"
    cands = [p for p in (*ed.glob("exports/*.glb"), *ed.glob("*.glb")) if p.is_file()] if ed.is_dir() else []
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _mirror(v: list[float], side: str | None) -> list[float]:
    return [-float(v[0]), float(v[1]), float(v[2])] if side == "r" else [float(v[0]), float(v[1]), float(v[2])]


def _compute_preview_biomechanics(frames: list[dict], kp_names: list[str], fps: float, raw: dict | None = None, step: int = 1) -> dict:
    """Compute `{legs, core, arms, neck}` relative effort `[0..1]` from preview metadata or per-frame KP kinematics."""
    bio = (raw or {}).get("biomechanics")
    src = bio.get("region_mean_effort") if isinstance(bio, dict) and isinstance(bio.get("region_mean_effort"), dict) else bio
    if isinstance(src, dict) and all(isinstance(src.get(r), (int, float)) and math.isfinite(float(src[r])) for r in ("legs", "core", "arms", "neck")):
        regs = {r: round(min(1.0, max(0.0, float(src[r]))), 4) for r in ("legs", "core", "arms", "neck")}
        extra = {k: bio[k] for k in ("mean_power_w", "peak_torque_nm", "peak_joint") if isinstance(bio, dict) and k in bio}
        return {**regs, "overall": round(sum(regs.values()) / 4.0, 4), "peak_region": max(regs, key=regs.__getitem__), **extra}
    regs, T, kix, fps_v = {"legs": 0.0, "core": 0.0, "arms": 0.0, "neck": 0.0}, len(frames), {str(n): i for i, n in enumerate(kp_names)}, max(float(fps), 1.0)
    if T >= 2 and kix:
        dts = [(max(frames[t]["frame"] - frames[t - 1]["frame"], step) if frames[t]["frame"] > frames[t - 1]["frame"] else step) / fps_v for t in range(1, T)]
        r_spd = sum(math.hypot(float(f["root_vel_xz"][0]), float(f["root_vel_xz"][1])) for f in frames if len(f.get("root_vel_xz") or ()) >= 2) / T
        vel = [{i: ((k1[i][0] - k0[i][0]) / dt, (k1[i][1] - k0[i][1]) / dt, (k1[i][2] - k0[i][2]) / dt) for i in range(min(len(k0), len(k1)))} for k0, k1, dt in ((frames[t - 1].get("kp") or [], frames[t].get("kp") or [], dts[t - 1]) for t in range(1, T))]
        for reg, names, v_ref, a_ref in _BIO_REGIONS:
            idxs = [kix[n] for n in names if n in kix]
            vs = [vm for vt in vel for i in idxs if i in vt and math.isfinite(vm := math.hypot(*vt[i]))]
            accs = [am for t in range(1, len(vel)) for i in idxs if i in vel[t] and i in vel[t - 1] and math.isfinite(am := math.hypot(vel[t][i][0] - vel[t - 1][i][0], vel[t][i][1] - vel[t - 1][i][1], vel[t][i][2] - vel[t - 1][i][2]) / dts[t])]
            v_m = max((sum(vs) / len(vs)) if vs else 0.0, 0.55 * r_spd if reg == "legs" else 0.0)
            raw_e = (0.55 * (v_m / v_ref) + 0.45 * ((sum(accs) / len(accs)) / a_ref)) if accs else (v_m / v_ref)
            regs[reg] = round(min(1.0, max(0.0, raw_e)), 4) if math.isfinite(raw_e) else 0.0
    return {**regs, "overall": round(sum(regs.values()) / 4.0, 4), "peak_region": max(regs, key=regs.__getitem__)}


def _build_rig_fallback(repo_root: pathlib.Path, glb_path: pathlib.Path | None) -> dict:
    """Build a compact 19-capsule rest-pose payload from `templates/species/human-rig.json`."""
    rig_p = repo_root / "templates" / "species" / "human-rig.json"
    if not rig_p.is_file():
        rig_p = pathlib.Path(__file__).resolve().parents[4] / "templates" / "species" / "human-rig.json"
    rig = _read_json(rig_p)
    h, origins, capsules = float(rig.get("default_height") or 1.68), {}, []
    for seg in rig.get("segments") or []:
        for side in (("l", "r") if seg.get("side") == "l" else (None,)):
            par = seg.get("parent")
            p_orig = [0.0, 0.0, 0.0] if not par else origins.get(f"{par}_{side}" if side and f"{par}_{side}" in origins else str(par), [0.0, 0.0, 0.0])
            off = _mirror(seg.get("offset") or [0.0, 0.0, 0.0], side)
            orig = [p_orig[i] + off[i] * h for i in range(3)]
            origins[f"{seg['name']}_{side}" if side else str(seg["name"])] = orig
            if isinstance(cap := seg.get("capsule"), dict):
                ca, cb = _mirror(cap.get("a") or [0.0, 0.0, 0.0], side), _mirror(cap.get("b") or [0.0, 0.0, 0.0], side)
                capsules.append([*[round(orig[i] + ca[i] * h, 4) for i in range(3)], *[round(orig[i] + cb[i] * h, 4) for i in range(3)], round(float(cap.get("r") or 0.03) * h, 4)])
    kp_names, kp_pts = [], []
    for kbase, spec in (rig.get("keypoints") or {}).items():
        for side in (("l", "r") if spec.get("side") == "l" else (None,)):
            sref = str(spec.get("segment") or "pelvis")
            orig = origins.get(f"{sref}_{side}" if side else sref) or origins.get(sref, [0.0, 0.0, 0.0])
            off = _mirror(spec.get("offset") or [0.0, 0.0, 0.0], side)
            kp_names.append(f"{kbase}_{side}" if side else str(kbase))
            kp_pts.append([round(orig[i] + off[i] * h, 4) for i in range(3)])
    idx = {n: i for i, n in enumerate(kp_names)}
    frames = [{"frame": 0, "kp": kp_pts, "capsules": capsules, "contact_feet": [1, 1], "root_vel_xz": [0.0, 0.0], "face": dict(_DEFAULT_FACE)}]
    return {
        "ok": True, "source": "fallback", "fit_id": "rest-pose/human-rig", "label": "Klidová póza (human-rig.json)",
        "solver": "rig-rest/1", "fps": 30.0, "n_frames": 1, "footprints": [], "frames": frames,
        "metrics": {"iou_pct": None, "kp_err_px": None, "foot_slip_mm": 0.0, "collision_mm": 0.0},
        "biomechanics": _compute_preview_biomechanics(frames, kp_names, 30.0),
        "edges": [[idx[a], idx[b]] for a, b in _SKELETON_PAIRS if a in idx and b in idx], "keypoint_names": kp_names,
        "has_glb": glb_path is not None, "glb_url": "/api/avatar.glb" if glb_path else "", "glb_name": glb_path.name if glb_path else "", "available_fits": [],
    }


def _iter_preview_candidates(repo_root: pathlib.Path) -> list[tuple[float, pathlib.Path, dict]]:
    ed = repo_root / "data" / "derived" / "editor"
    if not ed.is_dir():
        return []
    seen, out = set(), []
    for cand in (ed / "preview.json", ed / "preview_frames.json", *ed.glob("preview*.json"), *ed.glob("cache/*/preview.json")):
        if not cand.is_file() or (rp := cand.resolve()) in seen:
            continue
        seen.add(rp)
        data = _read_json(rp)
        if data.get("format") == "ithaca-preview/1" and isinstance(data.get("frames"), list) and data["frames"]:
            out.append((rp.stat().st_mtime, rp, data))
    return sorted(out, key=lambda item: item[0], reverse=True)


def _compact_frame(raw: dict, idx: int) -> dict:
    rf, cf, rv = raw.get("face") if isinstance(raw.get("face"), dict) else {}, raw.get("contact_feet"), raw.get("root_vel_xz")
    return {
        "frame": int(raw.get("frame", idx)), "kp": raw.get("kp") or [], "capsules": raw.get("capsules") or [],
        "contact_feet": [int(bool(cf[0])), int(bool(cf[1]))] if isinstance(cf, list) and len(cf) >= 2 else [0, 0],
        "root_vel_xz": [round(float(rv[0]), 4), round(float(rv[1]), 4)] if isinstance(rv, list) and len(rv) >= 2 else [0.0, 0.0],
        "face": {k: round(float(rf[k]), 4) if rf.get(k) is not None else v for k, v in _DEFAULT_FACE.items()},
    }


def load_latest_preview_3d(repo_root: pathlib.Path, fit_id: str = "") -> dict:
    """Load requested or newest `ithaca-preview/1` preview payload, or rest-pose fallback."""
    glb_path, cands = find_latest_glb(repo_root), _iter_preview_candidates(repo_root)
    if not cands:
        return _build_rig_fallback(repo_root, glb_path)
    req, chosen = fit_id.strip(), None
    if req:
        chosen = next((it for it in cands if req in (str(it[2].get("fit_id") or ""), it[1].parent.name, it[1].stem)), None) or next(
            (it for it in cands if req in str(it[2].get("fit_id") or "") or req in str(it[2].get("label") or "")), None
        )
    _, fp, data = chosen or cands[0]
    raw_frames = data.get("frames") or []
    step, fps = max(1, (len(raw_frames) + 299) // 300), round(float(data.get("fps") or 30.0), 2)
    frames, kp_names = [_compact_frame(f, i) for i, f in enumerate(raw_frames[::step]) if isinstance(f, dict)], data.get("keypoint_names") or []
    return {
        "ok": True, "source": "preview", "fit_id": str(data.get("fit_id") or fp.parent.name),
        "label": str(data.get("label") or fp.stem), "solver": str(data.get("solver") or "spacetime/1"), "fps": fps, "n_frames": len(frames),
        "metrics": {k: data.get(k) for k in ("iou_pct", "kp_err_px", "foot_slip_mm", "collision_mm")},
        "biomechanics": _compute_preview_biomechanics(frames, kp_names, fps, data, step),
        "edges": data.get("edges") or [], "keypoint_names": kp_names, "frames": frames,
        "footprints": [{"side": str(f.get("side") or f.get("foot") or ""), "x": round(float(f["x"]), 4), "z": round(float(f["z"]), 4)} for f in (data.get("footprints") or [])[:48] if isinstance(f, dict) and "x" in f and "z" in f],
        "has_glb": glb_path is not None, "glb_url": "/api/avatar.glb" if glb_path else "", "glb_name": glb_path.name if glb_path else "",
        "available_fits": [{"fit_id": str(d.get("fit_id") or p.parent.name), "label": str(d.get("label") or p.stem), "n_frames": len(d.get("frames") or [])} for _, p, d in cands[:12]],
    }


def render_viewer3d_section() -> str:
    """Render the self-contained HTML card for the interactive 3D avatar & eye-gaze viewport."""
    return (
        '      <div class="card v3d-card" id="viewer-3d-card">\n'
        '        <div class="card-title"><span>Interaktivní 3D Avatar · Kapsle · Pohled očí &amp; Úsilí (Humanoit 3D)</span>'
        '<div class="v3d-head-tools"><select class="search v3d-fit-sel" id="v3d-fit-select" title="Vybrat uložený 3D fit"></select>'
        '<a class="pill pill-link" id="v3d-glb-link" href="/api/avatar.glb" download style="display:none">GLB</a><span class="pill" id="v3d-fps-pill">30 fps</span></div></div>\n'
        '        <div class="v3d-stage" id="v3d-stage"><canvas id="v3d-canvas" class="v3d-canvas"></canvas>'
        '<div class="v3d-hud-tl" id="v3d-hud-meta">Načítám 3D náhled…</div><div class="v3d-hud-tr" id="v3d-hud-gaze">Pohled: yaw 0° · pitch 0°</div>'
        '<div class="v3d-hud-bl"><span class="v3d-effort-lbl">Úsilí</span><div class="v3d-effort-bar"><div class="v3d-effort-fill" id="v3d-effort-fill"></div></div>'
        '<span class="v3d-effort-val" id="v3d-effort-val">0 %</span><span class="v3d-effort-lbl" id="v3d-bio-val" title="Biomechanika (legs / core / arms / neck)"></span></div>'
        '<div class="v3d-hud-br">Táhni = rotace · Kolečko = zoom · Pohyb myši = oční kontakt</div></div>\n'
        '        <div class="v3d-controls"><button class="btn primary" id="v3d-play-btn" type="button">Pauza</button>'
        '<input type="range" id="v3d-scrub" class="v3d-scrub" min="0" max="0" value="0" step="1"><span class="v3d-frame-lbl" id="v3d-frame-lbl">0 / 0</span>'
        '<button class="btn" id="v3d-reset-btn" type="button">Reset kamery</button></div>\n'
        '        <div class="v3d-toggles"><label class="v3d-chk"><input type="checkbox" id="v3d-gaze-mouse" checked> Sledování pohledu očí myší</label>'
        '<label class="v3d-chk"><input type="checkbox" id="v3d-layer-capsules" checked> Kapsle těla</label>'
        '<label class="v3d-chk"><input type="checkbox" id="v3d-layer-skeleton" checked> Kostra (25 KP)</label>'
        '<label class="v3d-chk"><input type="checkbox" id="v3d-layer-feet" checked> Stopy &amp; kontakty chodidel</label></div>\n      </div>'
    )


def render_viewer3d_script() -> str:
    """Return offline Canvas-3D perspective orbit, volumetric capsule & live gaze-tracking JS."""
    return r"""(function initViewer3D() {
  const $ = id => document.getElementById(id), cv = $('v3d-canvas');
  if (!cv) return;
  const ctx = cv.getContext('2d'), elScrub = $('v3d-scrub'), elPlay = $('v3d-play-btn'), elFrame = $('v3d-frame-lbl'), elFps = $('v3d-fps-pill');
  const elMeta = $('v3d-hud-meta'), elGaze = $('v3d-hud-gaze'), elEffF = $('v3d-effort-fill'), elEffV = $('v3d-effort-val'), elBio = $('v3d-bio-val');
  const elFit = $('v3d-fit-select'), elGlb = $('v3d-glb-link'), cbGaze = $('v3d-gaze-mouse'), cbCap = $('v3d-layer-capsules'), cbSkel = $('v3d-layer-skeleton'), cbFeet = $('v3d-layer-feet');
  const esc = typeof escHtml === 'function' ? escHtml : (v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])));
  const S = {data:null, idx:0, playing:true, acc:0, lastTs:0, yaw:0.35, pitch:0.16, dist:2.75, defYaw:0.35, drag:false, px:0, py:0, ptrX:null, ptrY:null, ptrIn:false, gYaw:0, gPitch:0, hScr:[0,0], eff:0, km:{}};
  const sub = (a,b) => [a[0]-b[0],a[1]-b[1],a[2]-b[2]], add = (a,b) => [a[0]+b[0],a[1]+b[1],a[2]+b[2]], mul = (a,s) => [a[0]*s,a[1]*s,a[2]*s];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2], cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm = a => { const l = Math.hypot(a[0],a[1],a[2]) || 1e-6; return [a[0]/l,a[1]/l,a[2]/l]; }, clamp = (x,lo,hi) => Math.max(lo, Math.min(hi, x));
  const line = (a, b) => { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); };
  const dot2 = (x, y, r, col) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill(); };
  const resize = () => {
    const r = cv.parentElement.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.max(320, Math.floor(r.width)), h = Math.max(320, Math.floor(r.height));
    if (cv.width !== w*dpr || cv.height !== h*dpr) { cv.width = w*dpr; cv.height = h*dpr; ctx.setTransform(dpr,0,0,dpr,0,0); }
  };
  const resetCam = () => { S.yaw = S.defYaw; S.pitch = 0.16; S.dist = 2.75; };
  window.addEventListener('resize', resize);
  cv.addEventListener('pointerdown', e => { S.drag = true; S.px = e.clientX; S.py = e.clientY; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => {
    const r = cv.getBoundingClientRect(); S.ptrX = e.clientX - r.left; S.ptrY = e.clientY - r.top; S.ptrIn = true;
    if (S.drag) { S.yaw -= (e.clientX - S.px) * 0.0085; S.pitch = clamp(S.pitch + (e.clientY - S.py) * 0.007, -0.95, 1.18); S.px = e.clientX; S.py = e.clientY; }
  });
  cv.addEventListener('pointerup', () => { S.drag = false; }); cv.addEventListener('pointerleave', () => { S.drag = false; S.ptrIn = false; });
  cv.addEventListener('wheel', e => { e.preventDefault(); S.dist = clamp(S.dist * (1 + e.deltaY * 0.0011), 1.15, 6.2); }, {passive:false});
  cv.addEventListener('dblclick', resetCam); $('v3d-reset-btn').addEventListener('click', resetCam);
  elPlay.addEventListener('click', () => { S.playing = !S.playing; elPlay.textContent = S.playing ? 'Pauza' : 'Přehrát'; });
  elScrub.addEventListener('input', () => { S.idx = Number(elScrub.value) || 0; S.playing = false; elPlay.textContent = 'Přehrát'; });
  elFit.addEventListener('change', () => loadPreview3D(elFit.value));
  function headBasis(kp) {
    const m = S.km, nose = kp[m.nose], eL = kp[m.eye_l], eR = kp[m.eye_r], earL = kp[m.ear_l], earR = kp[m.ear_r], top = kp[m.head_top], neck = kp[m.neck];
    if (!nose || !eL || !eR || !neck) return null;
    const midEar = (earL && earR) ? mul(add(earL, earR), 0.5) : add(neck, [0, 0.16, 0]), up = top ? norm(sub(top, neck)) : [0, 1, 0], rawF = sub(nose, midEar);
    return {nose, eL, eR, neck, midEye: mul(add(eL, eR), 0.5), up, fwd: norm(sub(rawF, mul(up, dot(rawF, up)))), left: norm(sub(eL, eR))};
  }
  function rotHeadPt(pt, neck, b, hy, hp) {
    const d = sub(pt, neck), x = dot(d, b.left), y = dot(d, b.up), z = dot(d, b.fwd), cp = Math.cos(hp), sp = Math.sin(hp), cy = Math.cos(hy), sy = Math.sin(hy), y1 = y*cp + z*sp, z1 = -y*sp + z*cp;
    return add(neck, add(add(mul(b.left, x*cy + z1*sy), mul(b.up, y1)), mul(b.fwd, -x*sy + z1*cy)));
  }
  function drawCapsule(p1, p2, base, hi, rim) {
    const dx = p2[0]-p1[0], dy = p2[1]-p1[1], L = Math.hypot(dx, dy), r1 = Math.max(2, p1[3]), r2 = Math.max(2, p2[3]);
    const cap = (cx, cy, cr) => { const g = ctx.createRadialGradient(cx-cr*0.3, cy-cr*0.3, cr*0.08, cx, cy, cr); g.addColorStop(0, hi); g.addColorStop(0.72, base); g.addColorStop(1, '#090e16'); dot2(cx, cy, cr, g); };
    if (L < 1.2) { cap(p1[0], p1[1], Math.max(r1, r2)); return; }
    const [farP, nearP] = p1[2] >= p2[2] ? [[p1[0],p1[1],r1], [p2[0],p2[1],r2]] : [[p2[0],p2[1],r2], [p1[0],p1[1],r1]];
    cap(farP[0], farP[1], farP[2]);
    const nx = -dy/L, ny = dx/L, rm = 0.5*(r1+r2), mx = 0.5*(p1[0]+p2[0]), my = 0.5*(p1[1]+p2[1]), gr = ctx.createLinearGradient(mx-nx*rm, my-ny*rm, mx+nx*rm, my+ny*rm);
    gr.addColorStop(0, '#0a1019'); gr.addColorStop(0.28, base); gr.addColorStop(0.56, hi); gr.addColorStop(0.88, base); gr.addColorStop(1, rim);
    ctx.fillStyle = gr; ctx.beginPath(); ctx.moveTo(p1[0]+nx*r1, p1[1]+ny*r1); ctx.lineTo(p2[0]+nx*r2, p2[1]+ny*r2); ctx.lineTo(p2[0]-nx*r2, p2[1]-ny*r2); ctx.lineTo(p1[0]-nx*r1, p1[1]-ny*r1); ctx.closePath(); ctx.fill();
    cap(nearP[0], nearP[1], nearP[2]);
  }
  async function loadPreview3D(fitId = '') {
    try {
      const d = await fetch('/api/preview-3d' + (fitId ? '?fit_id=' + encodeURIComponent(fitId) : '')).then(r => r.json());
      if (!d || !d.ok || !d.frames || !d.frames.length) return;
      S.data = d; S.idx = 0; S.acc = 0; S.km = {}; (d.keypoint_names || []).forEach((n, i) => { S.km[n] = i; });
      elScrub.max = String(Math.max(0, d.frames.length - 1)); elScrub.value = '0'; elFps.textContent = `${d.fps} fps · ${d.n_frames} fr`;
      const m = d.metrics || {}, mt = [m.iou_pct!=null?`IoU ${m.iou_pct}%`:null, m.kp_err_px!=null?`KP ${m.kp_err_px}px`:null, m.foot_slip_mm!=null?`Slip ${m.foot_slip_mm}mm`:null, m.collision_mm!=null?`Coll ${m.collision_mm}mm`:null].filter(Boolean).join(' · ');
      elMeta.textContent = `${d.label} (${d.solver})${mt ? ' · ' + mt : ''}`;
      const b = d.biomechanics; if (elBio) elBio.textContent = b ? `· Nohy ${Math.round((b.legs||0)*100)}% Trup ${Math.round((b.core||0)*100)}% Paže ${Math.round((b.arms||0)*100)}% Krk ${Math.round((b.neck||0)*100)}%` : '';
      if (d.has_glb && d.glb_url) { elGlb.style.display = ''; elGlb.href = d.glb_url; elGlb.download = d.glb_name || 'avatar.glb'; elGlb.textContent = `GLB: ${d.glb_name || 'avatar.glb'}`; } else elGlb.style.display = 'none';
      if (d.available_fits && d.available_fits.length) { elFit.style.display = ''; elFit.innerHTML = d.available_fits.map(f => `<option value="${esc(f.fit_id)}" ${f.fit_id===d.fit_id?'selected':''}>${esc(f.label)} (${f.n_frames} fr)</option>`).join(''); } else elFit.style.display = 'none';
      const hb = headBasis(d.frames[0].kp || []); S.defYaw = hb ? (Math.atan2(hb.fwd[0], hb.fwd[2]) + 0.28) : 0.35; S.yaw = S.defYaw;
    } catch (err) { elMeta.textContent = '3D náhled nedostupný: ' + err; }
  }
  function render(ts) {
    requestAnimationFrame(render); resize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.width / dpr, H = cv.height / dpr, bg = ctx.createRadialGradient(W*0.5, H*0.42, 30, W*0.5, H*0.52, Math.max(W, H)*0.72);
    bg.addColorStop(0, '#162030'); bg.addColorStop(1, '#080b10'); ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
    const d = S.data; if (!d || !d.frames.length) return;
    const dt = S.lastTs ? Math.min(0.1, (ts - S.lastTs) / 1000) : 0.016; S.lastTs = ts;
    if (S.playing && d.frames.length > 1) { S.acc += dt * (d.fps || 30); if (S.acc >= 1) { S.idx = (S.idx + Math.floor(S.acc)) % d.frames.length; S.acc %= 1; } elScrub.value = String(S.idx); }
    elFrame.textContent = `${S.idx + 1} / ${d.frames.length}`;
    const fr = d.frames[S.idx], prev = d.frames[(S.idx - 1 + d.frames.length) % d.frames.length], rawKp = fr.kp || [], km = S.km;
    const hipL = rawKp[km.hip_l], hipR = rawKp[km.hip_r], rX = (hipL && hipR) ? 0.5*(hipL[0]+hipR[0]) : 0, rZ = (hipL && hipR) ? 0.5*(hipL[2]+hipR[2]) : 0;
    const target = [rX, 0.94, rZ], cp = Math.cos(S.pitch), sp = Math.sin(S.pitch), cy = Math.cos(S.yaw), sy = Math.sin(S.yaw), cam = [target[0] + S.dist*sy*cp, target[1] + S.dist*sp, target[2] + S.dist*cy*cp];
    const cFwd = norm(sub(target, cam)), cRight = norm(cross(cFwd, [0, 1, 0])), cUp = cross(cRight, cFwd), focal = Math.min(W, H) * 1.18;
    const proj = p => { const rel = sub(p, cam), z = dot(rel, cFwd); return z < 0.12 ? null : [W*0.5 + dot(rel, cRight)*focal/z, H*0.52 - dot(rel, cUp)*focal/z, z]; };
    ctx.lineWidth = 1; const gx0 = Math.round(rX * 2) * 0.5, gz0 = Math.round(rZ * 2) * 0.5;
    for (let i = -4; i <= 4; i++) {
      ctx.strokeStyle = i === 0 ? 'rgba(56,211,159,0.28)' : 'rgba(139,152,171,0.13)';
      for (const [a, b] of [[[gx0+i*0.4,0,gz0-1.6],[gx0+i*0.4,0,gz0+1.6]], [[gx0-1.6,0,gz0+i*0.4],[gx0+1.6,0,gz0+i*0.4]]]) { const pa = proj(a), pb = proj(b); if (pa && pb) line(pa, pb); }
    }
    let spd = Math.hypot((fr.root_vel_xz||[0,0])[0], (fr.root_vel_xz||[0,0])[1]);
    if (d.frames.length > 1 && prev.kp && prev.kp.length === rawKp.length) {
      let ds = 0; for (let i = 0; i < rawKp.length; i++) ds += Math.hypot(rawKp[i][0]-prev.kp[i][0], rawKp[i][1]-prev.kp[i][1], rawKp[i][2]-prev.kp[i][2]);
      spd += (ds / Math.max(1, rawKp.length)) * (d.fps || 30);
    }
    S.eff += (clamp(spd / 1.85, 0, 1) - S.eff) * 0.16; const ep = Math.round(S.eff * 100); elEffF.style.width = ep + '%'; elEffV.textContent = ep + ' %';
    const hb = headBasis(rawKp); let tYaw = Number((fr.face || {}).gaze_yaw || 0), tPitch = Number((fr.face || {}).gaze_pitch || 0);
    if (hb) {
      const hs = proj(hb.midEye); if (hs) S.hScr = [hs[0], hs[1]];
      if (cbGaze.checked && S.ptrIn && S.ptrX != null) {
        const nx = clamp((S.ptrX - S.hScr[0]) / (W * 0.42), -1, 1), ny = clamp((S.ptrY - S.hScr[1]) / (H * 0.42), -1, 1);
        const dir = norm(sub(add(add(hb.midEye, sub(mul(cRight, nx*0.85), mul(cUp, ny*0.65))), mul(cFwd, -0.95)), hb.midEye));
        tYaw = clamp(Math.atan2(dot(dir, hb.left), Math.max(0.25, dot(dir, hb.fwd))), -0.66, 0.66);
        tPitch = clamp(Math.asin(clamp(dot(dir, hb.up), -0.9, 0.9)), -0.45, 0.45);
      }
    }
    S.gYaw += (tYaw - S.gYaw) * 0.22; S.gPitch += (tPitch - S.gPitch) * 0.22;
    elGaze.textContent = `Pohled: yaw ${Math.round(S.gYaw*57.3)}° · pitch ${Math.round(S.gPitch*57.3)}°`;
    const kp = rawKp.map(p => [p[0], p[1], p[2]]), hy = cbGaze.checked ? S.gYaw * 0.36 : 0, hp = cbGaze.checked ? S.gPitch * 0.32 : 0;
    if (hb && (Math.abs(hy) > 0.002 || Math.abs(hp) > 0.002)) for (const k of ['nose','eye_l','eye_r','ear_l','ear_r','head_top']) if (km[k] != null && kp[km[k]]) kp[km[k]] = rotHeadPt(kp[km[k]], hb.neck, hb, hy, hp);
    if (cbFeet.checked) {
      for (const fpt of (d.footprints || [])) { const p = proj([fpt.x, 0.005, fpt.z]); if (p) { ctx.fillStyle = fpt.side === 'L' ? 'rgba(56,211,159,0.22)' : 'rgba(90,169,255,0.22)'; ctx.beginPath(); ctx.ellipse(p[0], p[1], 11*focal/(p[2]*90), 5*focal/(p[2]*90), 0, 0, 6.2832); ctx.fill(); } }
      const cf = fr.contact_feet || [0, 0];
      [['ankle_l','toe_l',cf[0],'#38d39f'], ['ankle_r','toe_r',cf[1],'#5aa9ff']].forEach(([ak, tk, on, col]) => {
        if (!on || km[ak] == null) return;
        const fp = kp[km[tk]] ? mul(add(kp[km[ak]], kp[km[tk]]), 0.5) : kp[km[ak]], c = proj([fp[0], 0.008, fp[2]]); if (!c) return;
        const rx = clamp(0.11 * focal / c[2], 7, 46); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.fillStyle = col + '2b'; ctx.beginPath(); ctx.ellipse(c[0], c[1], rx, rx*0.42, 0, 0, 6.2832); ctx.fill(); ctx.stroke();
      });
    }
    if (cbCap.checked && fr.capsules) {
      const items = [], hRef = hb ? hb.midEye : [0, 1.6, 0];
      for (const cap of fr.capsules) {
        let a = [cap[0],cap[1],cap[2]], b = [cap[3],cap[4],cap[5]], r = cap[6], mid = mul(add(a, b), 0.5);
        const isHead = Math.hypot(mid[0]-hRef[0], mid[1]-hRef[1], mid[2]-hRef[2]) < 0.14;
        if (isHead && hb && (Math.abs(hy) > 0.002 || Math.abs(hp) > 0.002)) { a = rotHeadPt(a, hb.neck, hb, hy, hp); b = rotHeadPt(b, hb.neck, hb, hy, hp); }
        const pa = proj(a), pb = proj(b); if (pa && pb) items.push({z:0.5*(pa[2]+pb[2]), isHead, r, p1:[pa[0],pa[1],pa[2],r*focal/pa[2]], p2:[pb[0],pb[1],pb[2],r*focal/pb[2]]});
      }
      items.sort((u, v) => v.z - u.z); const warm = S.eff > 0.35;
      for (const it of items) drawCapsule(it.p1, it.p2, it.isHead ? '#5a6b82' : it.r > 0.08 ? '#2d4766' : warm ? '#4f5a44' : '#264d57', it.isHead ? '#9fb4ce' : it.r > 0.08 ? '#5680ad' : warm ? '#e0a952' : '#4cc6a8', it.r > 0.08 && !it.isHead ? '#5aa9ff55' : '#38d39f66');
    }
    if (cbSkel.checked && kp.length) {
      const pkp = kp.map(proj); ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(230,237,245,0.68)';
      for (const [i, j] of (d.edges || [])) if (pkp[i] && pkp[j]) line(pkp[i], pkp[j]);
      for (let i = 0; i < pkp.length; i++) if (pkp[i]) dot2(pkp[i][0], pkp[i][1], i <= 5 ? 3.2 : 2.8, i <= 5 ? '#f5b951' : '#38d39f');
    }
    const hb2 = headBasis(kp);
    if (hb2) {
      const fc = fr.face || {}, blink = clamp(Number(fc.blink || 0), 0, 0.92), cpG = Math.cos(S.gPitch), spG = Math.sin(S.gPitch), cyG = Math.cos(S.gYaw), syG = Math.sin(S.gYaw);
      const gDir = norm(add(add(mul(hb2.fwd, cpG*cyG), mul(hb2.left, cpG*syG)), mul(hb2.up, spG))), eSurf = mul(hb2.fwd, 0.022), pTgt = proj(add(hb2.midEye, mul(gDir, 0.62)));
      for (const ep3 of [hb2.eL, hb2.eR]) {
        const eW = add(ep3, eSurf), pE = proj(eW); if (!pE) continue;
        const rad = clamp(0.017 * focal / pE[2], 3.5, 13), pP = proj(add(eW, mul(gDir, 0.012)));
        ctx.fillStyle = '#eef6ff'; ctx.beginPath(); ctx.ellipse(pE[0], pE[1], rad, rad*(1-blink*0.85), 0, 0, 6.2832); ctx.fill();
        if (pP && blink < 0.7) { dot2(pP[0], pP[1], rad*0.52, '#0c1824'); dot2(pP[0]-rad*0.14, pP[1]-rad*0.14, rad*0.2, '#38d39f'); }
        if (pTgt) { ctx.strokeStyle = 'rgba(56,211,159,0.52)'; ctx.lineWidth = 1.3; line(pE, pTgt); }
      }
      const pM = proj(add(hb2.nose, add(mul(hb2.up, -0.042), mul(hb2.fwd, 0.01))));
      if (pM) { const mw = clamp(0.022 * focal / pM[2], 4, 16), cvM = (Number(fc.smile || 0) - 0.15) * mw * 0.65; ctx.strokeStyle = '#d9e7f5'; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(pM[0]-mw, pM[1]); ctx.quadraticCurveTo(pM[0], pM[1]+cvM+Number(fc.jaw_open||0)*mw*0.5, pM[0]+mw, pM[1]); ctx.stroke(); }
      if (pTgt) { ctx.strokeStyle = '#38d39f'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(pTgt[0], pTgt[1], 5, 0, 6.2832); ctx.stroke(); }
    }
  }
  window.refreshViewer3D = () => loadPreview3D(elFit ? elFit.value : '');
  loadPreview3D(); requestAnimationFrame(render);
})();"""


__all__ = ["find_latest_glb", "load_latest_preview_3d", "render_viewer3d_script", "render_viewer3d_section"]
