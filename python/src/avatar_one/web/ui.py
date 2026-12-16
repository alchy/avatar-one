"""Single-page dark Studio UI for avatar-one (modeled on avatar-4 Lab :8775)."""

from __future__ import annotations


def render_studio_html() -> str:
    return """<!doctype html>
<html lang="cs">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Avatar One Studio · Web (Tělo · Pohyb · Hlava · GLB · Klipy)</title>
<style>
  :root {
    --bg: #0c0f14;
    --bg-elev: #131820;
    --bg-card: #171d27;
    --bg-hover: #1e2634;
    --border: #252f3f;
    --border-strong: #334157;
    --text: #e6edf5;
    --muted: #8b98ab;
    --dim: #5d6a7e;
    --accent: #38d39f;
    --accent-dim: rgba(56, 211, 159, 0.14);
    --blue: #5aa9ff;
    --blue-dim: rgba(90, 169, 255, 0.14);
    --amber: #f5b951;
    --amber-dim: rgba(245, 185, 81, 0.15);
    --red: #ff6b6b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 13px; line-height: 1.45;
  }
  a { color: var(--blue); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .app { display: grid; grid-template-rows: 52px 1fr 26px; height: 100vh; }

  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: var(--bg-elev);
    border-bottom: 1px solid var(--border); gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; white-space: nowrap; }
  .brand-badge {
    width: 28px; height: 28px; border-radius: 7px;
    background: linear-gradient(135deg, #1d5d8f, #38d39f);
    display: grid; place-items: center; font-weight: 800; color: #07140d; font-size: 12px;
    box-shadow: 0 0 14px rgba(56,211,159,0.28);
  }
  .brand-title { font-weight: 700; font-size: 14px; }
  .brand-sub { font-size: 11px; color: var(--muted); }

  .stepper {
    display: flex; align-items: center; gap: 4px;
    background: var(--bg); padding: 4px; border-radius: 9px;
    border: 1px solid var(--border); overflow-x: auto;
  }
  .step-btn {
    border: 0; background: transparent; color: var(--muted);
    padding: 6px 11px; border-radius: 6px; cursor: pointer;
    font-size: 12px; font-weight: 600; display: flex; align-items: center; gap: 6px;
    white-space: nowrap; transition: all 0.15s ease;
  }
  .step-btn:hover { color: var(--text); background: var(--bg-hover); }
  .step-btn.active {
    background: var(--accent-dim); color: var(--accent);
    box-shadow: inset 0 0 0 1px rgba(56,211,159,0.35);
  }
  .step-num {
    width: 17px; height: 17px; border-radius: 50%;
    background: rgba(255,255,255,0.08); display: grid; place-items: center;
    font-size: 10px; font-family: var(--mono);
  }
  .step-btn.active .step-num { background: var(--accent); color: #08150f; }

  .top-right { display: flex; align-items: center; gap: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 9px; border-radius: 999px; font-size: 11px; font-family: var(--mono);
    background: var(--bg); border: 1px solid var(--border); color: var(--muted);
    white-space: nowrap;
  }
  .pill-link { color: var(--blue); border-color: rgba(90,169,255,0.35); }
  .pill-link:hover { background: var(--blue-dim); text-decoration: none; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 8px var(--accent); }

  .main { overflow-y: auto; padding: 16px 20px 28px; }
  .view { display: none; max-width: 1440px; margin: 0 auto; }
  .view.active { display: block; }

  .kpi-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  .card-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); font-weight: 600; margin-bottom: 6px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .kpi-val { font-size: 22px; font-weight: 700; font-family: var(--mono); color: var(--text); }
  .kpi-val.ok { color: var(--accent); }
  .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 4px; }

  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-bottom: 14px; }
  .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; margin-bottom: 14px; }

  .media-box img {
    width: 100%; border-radius: 7px; border: 1px solid var(--border);
    background: #090b0f; display: block; margin-top: 8px;
  }
  .btn {
    border: 1px solid var(--border-strong); background: var(--bg-hover); color: var(--text);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.primary { background: var(--accent-dim); border-color: rgba(56,211,159,0.5); color: var(--accent); }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; align-items: center; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .tag {
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 10px; font-family: var(--mono); background: var(--blue-dim); color: var(--blue);
  }
  .tag.ok { background: var(--accent-dim); color: var(--accent); }
  .tag.warn { background: var(--amber-dim); color: var(--amber); }

  .filter-bar { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; }
  .search {
    background: var(--bg); border: 1px solid var(--border); color: var(--text);
    padding: 6px 10px; border-radius: 6px; font-size: 12px; min-width: 240px;
  }

  .statusbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: var(--bg-elev); border-top: 1px solid var(--border);
    font-size: 11px; font-family: var(--mono); color: var(--muted);
  }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="brand-badge">A1</div>
      <div>
        <div class="brand-title">Avatar One Studio</div>
        <div class="brand-sub">Sjednocené SDK · 3D Tělo · Hlava · Pohyb · GLB</div>
      </div>
    </div>

    <nav class="stepper" id="stepper">
      <button class="step-btn active" data-tab="overview"><span class="step-num">1</span>Přehled</button>
      <button class="step-btn" data-tab="motion"><span class="step-num">2</span>Tělo &amp; Pohyb</button>
      <button class="step-btn" data-tab="head"><span class="step-num">3</span>Hlava &amp; Mimika</button>
      <button class="step-btn" data-tab="avatars"><span class="step-num">4</span>Avataři &amp; GLB</button>
      <button class="step-btn" data-tab="clips"><span class="step-num">5</span>Klipy &amp; Data</button>
    </nav>

    <div class="top-right">
      <a class="pill pill-link" id="link-a4" href="http://127.0.0.1:8775/" target="_blank">avatar-4 Lab :8775</a>
      <a class="pill pill-link" id="link-a3" href="http://127.0.0.1:8765/" target="_blank">Legacy :8765</a>
      <span class="pill" id="git-pill"><span class="dot"></span>main</span>
    </div>
  </header>

  <main class="main">
    <section class="view active" id="view-overview">
      <div class="kpi-row" id="kpi-row"></div>
      <div class="card" style="margin-bottom:14px">
        <div class="card-title">Rychlé akce studia <span id="action-msg" style="color:var(--accent);text-transform:none"></span></div>
        <div class="actions">
          <button class="btn primary" onclick="runAction('export-glb', {avatar:'101', graft_head:true})">Export GLB (101 + přišitá hlava)</button>
          <button class="btn" onclick="runAction('export-glb', {avatar:'100', graft_head:true})">Export GLB (100)</button>
          <button class="btn" onclick="runAction('export-glb', {avatar:'102', graft_head:true})">Export GLB (102)</button>
          <button class="btn" onclick="refreshAll()">Obnovit přehled</button>
        </div>
      </div>
      <div class="grid-2" id="overview-gallery"></div>
    </section>

    <section class="view" id="view-motion">
      <div class="kpi-row" id="motion-kpis"></div>
      <div class="grid-2" id="motion-gallery"></div>
    </section>

    <section class="view" id="view-head">
      <div class="kpi-row" id="head-kpis"></div>
      <div class="grid-2" id="head-gallery"></div>
    </section>

    <section class="view" id="view-avatars">
      <div class="card" style="margin-bottom:14px">
        <div class="card-title">Exportované soubory (.glb / .mp4)</div>
        <div id="exports-table"></div>
      </div>
      <div class="grid-3" id="avatars-gallery"></div>
    </section>

    <section class="view" id="view-clips">
      <div class="card">
        <div class="card-title">Katalog reálných klipů <span id="clips-count"></span></div>
        <div class="filter-bar">
          <input class="search" id="clip-search" placeholder="Hledat video nebo segment…" oninput="renderClipsTable()">
          <button class="btn" onclick="setClipCat('all')">Vše</button>
          <button class="btn" onclick="setClipCat('body_motion')">Body</button>
          <button class="btn" onclick="setClipCat('head_turnaround')">Head</button>
          <button class="btn" onclick="setClipCat('gesture')">Gesture</button>
        </div>
        <div id="clips-table"></div>
      </div>
    </section>
  </main>

  <footer class="statusbar">
    <span id="status-left">Avatar One Studio · načítám…</span>
    <span id="status-right">127.0.0.1:8766</span>
  </footer>
</div>

<script>
let STATE = null;
let CLIPS = [];
let CLIP_CAT = 'all';

document.querySelectorAll('.step-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.step-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('view-' + btn.dataset.tab).classList.add('active');
  });
});

function kpi(title, val, sub, ok=false) {
  return `<div class="card"><div class="card-title">${title}</div><div class="kpi-val ${ok?'ok':''}">${val}</div><div class="kpi-sub">${sub}</div></div>`;
}

function mediaCard(m) {
  if (!m) return '';
  return `<div class="card media-box"><div class="card-title">${m.title}<span>${m.size_kb} KB</span></div><img src="${m.url}" alt="${m.title}" loading="lazy"></div>`;
}

function renderStatus(s) {
  STATE = s;
  document.getElementById('git-pill').innerHTML = `<span class="dot"></span>${s.git.branch}@${s.git.sha}`;
  document.getElementById('link-a4').href = s.peers.avatar4_url;
  document.getElementById('link-a3').href = s.peers.legacy_a3_url;

  const m = s.motion, h = s.head;
  document.getElementById('kpi-row').innerHTML = [
    kpi('3D Hlava (holdout)', h.holdout_lm_px != null ? `${h.holdout_lm_px} px` : '—', `${h.subject} · flips=${h.flips} · UV ${h.bake_coverage_pct ?? '—'} %`, h.holdout_lm_px != null && h.holdout_lm_px < 6),
    kpi('3D Pohyb (spacetime/1)', m.iou_pct != null ? `IoU ${m.iou_pct} %` : '—', `${m.label} · kp=${m.kp_err_px ?? '—'} px · coll=${m.collision_mm ?? '—'} mm`, m.collision_mm === 0),
    kpi('3D Avataři & GLB', `${s.avatars.length} UV / ${s.exports.filter(e=>e.ext==='glb').length} GLB`, `2K textury 100/101/102 + binární glTF 2.0`, true),
    kpi('Katalog klipů', `${s.clips_summary.count}`, Object.entries(s.clips_summary.categories || {}).map(([k,v])=>`${k}:${v}`).join(' · ')),
  ].join('');

  document.getElementById('overview-gallery').innerHTML =
    mediaCard(s.media.studio_gl) + mediaCard(s.media.head_render);

  document.getElementById('motion-kpis').innerHTML = [
    kpi('Aktivní klip', m.label, `solver: ${m.solver} · ${m.n_frames} snímků`),
    kpi('Kolize (Self-Collision)', m.collision_mm != null ? `${m.collision_mm} mm` : '—', 'cíl: 0.0 mm', m.collision_mm === 0),
    kpi('Skluz chodidel', m.foot_slip_mm != null ? `${m.foot_slip_mm} mm` : '—', `mapa stop: ${m.footprint_err_mm ?? '—'} mm`),
    kpi('2D chyba kloubů', m.kp_err_px != null ? `${m.kp_err_px} px` : '—', `IoU: ${m.iou_pct ?? '—'} %`, true),
  ].join('');
  document.getElementById('motion-gallery').innerHTML =
    [s.media.studio_gl, s.media.studio_compare, s.media.walkmap, s.media.neural_gl].map(mediaCard).join('');

  document.getElementById('head-kpis').innerHTML = [
    kpi('Holdout chyba bodů', h.holdout_lm_px != null ? `${h.holdout_lm_px} px` : '—', `fit: ${h.fit_lm_px ?? '—'} px`, h.holdout_lm_px != null && h.holdout_lm_px < 6),
    kpi('Převrácené trojúhelníky', `${h.flips}`, 'C2 Wendland + 0 flips brána', h.flips === 0),
    kpi('UV pokrytí hlavy', h.bake_coverage_pct != null ? `${h.bake_coverage_pct} %` : '—', `${h.n_views} pohledů · yaw ${(h.yaw_range_deg||[]).join('..')}°`, true),
    kpi('Subjekt', h.subject, 'Direct multi-view UV bake'),
  ].join('');
  document.getElementById('head-gallery').innerHTML =
    [s.media.head_render, s.media.head_uv, s.media.head_studio].map(mediaCard).join('');

  document.getElementById('exports-table').innerHTML = s.exports.length ? `<table>
    <thead><tr><th>Soubor</th><th>Typ</th><th>Velikost</th><th>Akce</th></tr></thead>
    <tbody>${s.exports.map(e => `<tr>
      <td style="font-family:var(--mono)">${e.name}</td>
      <td><span class="tag ${e.ext==='glb'?'ok':''}">${e.ext.toUpperCase()}</span></td>
      <td>${e.size_kb} KB</td>
      <td><a href="${e.url}" download="${e.name}">Stáhnout</a></td>
    </tr>`).join('')}</tbody></table>` : '<div class="kpi-sub">Zatím žádné exporty — klikni na Export GLB v Přehledu.</div>';

  document.getElementById('avatars-gallery').innerHTML = s.avatars.map(a =>
    `<div class="card media-box"><div class="card-title">Avatar ${a.id} (360° 2K UV)<span>${a.size_kb} KB</span></div><img src="${a.url}" alt="${a.name}" loading="lazy"></div>`
  ).join('');

  document.getElementById('status-left').textContent = `Avatar One SDK v${s.version} · ${s.git.branch}@${s.git.sha} · ${s.git.subject}`;
}

function setClipCat(cat) { CLIP_CAT = cat; renderClipsTable(); }

function renderClipsTable() {
  const q = (document.getElementById('clip-search').value || '').toLowerCase();
  const rows = CLIPS.filter(c => {
    if (CLIP_CAT !== 'all' && c.category !== CLIP_CAT) return false;
    if (q && !(c.id || '').toLowerCase().includes(q) && !(c.video || '').toLowerCase().includes(q)) return false;
    return true;
  });
  document.getElementById('clips-count').textContent = `${rows.length} / ${CLIPS.length}`;
  document.getElementById('clips-table').innerHTML = `<table>
    <thead><tr><th>Klip</th><th>Kategorie</th><th>Snímky</th><th>Skóre</th><th>Lokomoce</th><th>Head Yaw</th></tr></thead>
    <tbody>${rows.slice(0, 120).map(c => `<tr>
      <td style="font-family:var(--mono)">${c.id || c.video}</td>
      <td><span class="tag">${c.category || '—'}</span></td>
      <td>${c.frames ?? '—'}</td>
      <td><span class="tag ${(c.quality_score||0)>=80?'ok':'warn'}">${c.quality_score ?? '—'}</span></td>
      <td>${c.locomotion_m != null ? Number(c.locomotion_m).toFixed(2) + ' m' : '—'}</td>
      <td>${c.head_yaw_span_deg != null ? Number(c.head_yaw_span_deg).toFixed(0) + '°' : '—'}</td>
    </tr>`).join('')}</tbody></table>`;
}

async function runAction(action, params={}) {
  const msg = document.getElementById('action-msg');
  msg.textContent = `spouštím ${action}…`;
  try {
    const r = await fetch('/api/action', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action, params}),
    });
    const d = await r.json();
    msg.textContent = d.ok ? `hotovo: ${d.detail}` : `chyba: ${d.detail}`;
    await refreshAll();
  } catch (err) {
    msg.textContent = 'chyba: ' + err;
  }
}

async function refreshAll() {
  const [st, cl] = await Promise.all([
    fetch('/api/status').then(r => r.json()),
    fetch('/api/clips').then(r => r.json()),
  ]);
  CLIPS = cl.clips || [];
  renderStatus(st);
  renderClipsTable();
}

refreshAll();
</script>
</body>
</html>
"""
