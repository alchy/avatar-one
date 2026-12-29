"""Klientská JavaScript logika pro Web Studio (`avatar_one.web.ui`)."""

from __future__ import annotations

STUDIO_JS = """let STATE = null;
let CLIPS = [];
let UPLOADED = [];
let CLIP_CAT = 'all';
let WF_SOURCES = [];
let POLL_TIMER = null;

(function syncHostFooter() {
  const el = document.getElementById('status-right');
  if (el && window.location && window.location.host) {
    el.textContent = window.location.host;
  }
})();

document.querySelectorAll('.step-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.step-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('view-' + btn.dataset.tab).classList.add('active');
  });
});

function escHtml(v) {
  return String(v ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function kpi(title, val, sub, ok=false) {
  return `<div class="card"><div class="card-title">${escHtml(title)}</div><div class="kpi-val ${ok?'ok':''}">${escHtml(val)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`;
}

function mediaCard(m) {
  if (!m) return '';
  return `<div class="card media-box"><div class="card-title">${escHtml(m.title)}<span>${escHtml(m.size_kb)} KB</span></div><img src="${escHtml(m.url)}" alt="${escHtml(m.title)}" loading="lazy"></div>`;
}

function renderStatus(s) {
  STATE = s;
  document.getElementById('git-pill').innerHTML = `<span class="dot"></span>${escHtml(s.git.branch)}@${escHtml(s.git.sha)}`;
  const hostEl = document.getElementById('status-right');
  if (hostEl && window.location && window.location.host) {
    hostEl.textContent = window.location.host;
  }

  const m = s.motion, h = s.head;
  document.getElementById('kpi-row').innerHTML = [
    kpi('3D Hlava (holdout)', h.holdout_lm_px != null ? `${h.holdout_lm_px} px` : '—', `${h.subject} · flips=${h.flips} · UV ${h.bake_coverage_pct ?? '—'} %`, h.holdout_lm_px != null && h.holdout_lm_px < 6),
    kpi('3D Pohyb & Silueta', m.iou_pct != null ? `IoU ${m.iou_pct} %` : '—', `${m.label} · kp=${m.kp_err_px ?? '—'} px · coll=${m.collision_mm ?? '—'} mm`, m.collision_mm === 0),
    kpi('3D Avataři & GLB', `${s.avatars.length} UV / ${s.exports.filter(e=>e.ext==='glb').length} GLB`, `2K textury 100/101/102 + binární glTF 2.0`, true),
    kpi('Katalog klipů', `${s.clips_summary.count}`, Object.entries(s.clips_summary.categories || {}).map(([k,v])=>`${k}:${v}`).join(' · ')),
  ].join('');

  document.getElementById('overview-gallery').innerHTML =
    mediaCard(s.media.studio_gl) + mediaCard(s.media.head_render);

  document.getElementById('motion-kpis').innerHTML = [
    kpi('Aktivní klip', m.label, `solver: ${m.solver} · ${m.n_frames} snímků`),
    kpi('Kolize (Self-Collision)', m.collision_mm != null ? `${m.collision_mm} mm` : '—', 'cíl: 0.0 mm', m.collision_mm === 0),
    kpi('Skluz chodidel', m.foot_slip_mm != null ? `${m.foot_slip_mm} mm` : '—', `mapa stop: ${m.footprint_err_mm ?? '—'} mm · kroky: ${m.kroky_n ?? '—'}`),
    kpi('2D chyba kloubů', m.kp_err_px != null ? `${m.kp_err_px} px` : '—', `IoU: ${m.iou_pct ?? '—'} % · ryv: ${m.ryv_ms3 ?? '—'}`, true),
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
      <td style="font-family:var(--mono)">${escHtml(e.name)}</td>
      <td><span class="tag ${e.ext==='glb'?'ok':''}">${escHtml((e.ext || '').toUpperCase())}</span></td>
      <td>${escHtml(e.size_kb)} KB</td>
      <td><a href="${escHtml(e.url)}" download="${escHtml(e.name)}">Stáhnout</a></td>
    </tr>`).join('')}</tbody></table>` : '<div class="kpi-sub">Zatím žádné exporty — klikni na Export GLB v Přehledu.</div>';

  document.getElementById('avatars-gallery').innerHTML = s.avatars.map(a =>
    `<div class="card media-box"><div class="card-title">Avatar ${escHtml(a.id)} (360° 2K UV)<span>${escHtml(a.size_kb)} KB</span></div><img src="${escHtml(a.url)}" alt="${escHtml(a.name)}" loading="lazy"></div>`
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
      <td style="font-family:var(--mono)">${escHtml(c.id || c.video)}</td>
      <td><span class="tag">${escHtml(c.category || '—')}</span></td>
      <td>${escHtml(c.frames ?? '—')}</td>
      <td><span class="tag ${(c.quality_score||0)>=80?'ok':'warn'}">${escHtml(c.quality_score ?? '—')}</span></td>
      <td>${c.locomotion_m != null ? escHtml(Number(c.locomotion_m).toFixed(2) + ' m') : '—'}</td>
      <td>${c.head_yaw_span_deg != null ? escHtml(Number(c.head_yaw_span_deg).toFixed(0) + '°') : '—'}</td>
    </tr>`).join('')}</tbody></table>`;
}

async function runAction(action, params={}) {
  const msg = document.getElementById('action-msg');
  msg.textContent = `spouštím ${action}…`;
  const src = getSelectedWorkflowSource();
  const merged = Object.assign({}, src.arrays_path ? {arrays: src.arrays_path} : {}, params);
  try {
    const r = await fetch('/api/action', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action, params: merged}),
    });
    const d = await r.json();
    msg.textContent = d.ok ? `hotovo: ${d.detail}` : `chyba: ${d.detail}`;
    await refreshAll();
  } catch (err) {
    msg.textContent = 'chyba: ' + err;
  }
}

async function refreshAll() {
  const [st, cl, jb] = await Promise.all([
    fetch('/api/status').then(r => r.json()),
    fetch('/api/clips').then(r => r.json()),
    fetch('/api/jobs').then(r => r.json()),
  ]);
  CLIPS = cl.clips || [];
  UPLOADED = jb.uploaded_videos || [];
  renderStatus(st);
  renderClipsTable();
  populateWorkflowSources();
  renderJobsState(jb);
}

function populateWorkflowSources(selectPath='') {
  const sel = document.getElementById('wf-source');
  if (!sel) return;
  const prev = selectPath || sel.value;
  WF_SOURCES = [];
  UPLOADED.forEach(v => WF_SOURCES.push({
    key: 'up:' + v.path,
    label: `[Nahrané] ${v.name} (${v.size_mb} MB)`,
    video_path: v.path, arrays_path: '', meta_dir: '',
  }));
  CLIPS.forEach(c => WF_SOURCES.push({
    key: 'cl:' + (c.arrays_path || c.video_path || c.id),
    label: `[Klip] ${c.id || c.video} (${c.frames || '?'} fr · ${c.category || ''})`,
    video_path: c.video_path || '', arrays_path: c.arrays_path || '', meta_dir: c.meta_dir || '',
  }));
  sel.innerHTML = WF_SOURCES.map(s => `<option value="${escHtml(s.key)}">${escHtml(s.label)}</option>`).join('');
  if (prev && WF_SOURCES.some(s => s.key === prev)) sel.value = prev;
  onWorkflowSourceChange();
}

function getSelectedWorkflowSource() {
  const sel = document.getElementById('wf-source');
  return WF_SOURCES.find(s => s.key === (sel ? sel.value : '')) || {video_path:'', arrays_path:'', meta_dir:''};
}

function onWorkflowSourceChange() {
  const s = getSelectedWorkflowSource();
  const info = document.getElementById('wf-source-info');
  if (info) info.textContent = `video=${s.video_path || '—'} | arrays=${s.arrays_path ? 'ano' : 'extrahuje se'}`;
  const exCb = document.querySelector('#sc-extract input');
  if (exCb) exCb.checked = !s.arrays_path;
}

const dz = document.getElementById('dropzone');
if (dz) {
  ['dragenter','dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave','drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('drag'); }));
  dz.addEventListener('drop', e => { if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadSelectedFile(e.dataTransfer.files[0]); });
}

async function uploadSelectedFile(file) {
  if (!file) return;
  const st = document.getElementById('upload-status');
  st.textContent = `nahrávám ${file.name} (${(file.size/1048576).toFixed(1)} MB)…`;
  try {
    const r = await fetch('/api/upload', {
      method: 'POST',
      headers: {'X-Filename': encodeURIComponent(file.name)},
      body: file,
    });
    const d = await r.json();
    if (!d.ok) { st.textContent = 'chyba: ' + d.detail; return; }
    st.textContent = `nahráno: ${d.name} (${d.size_mb} MB)`;
    const jb = await fetch('/api/jobs').then(x => x.json());
    UPLOADED = jb.uploaded_videos || [];
    populateWorkflowSources('up:' + d.path);
  } catch (err) {
    st.textContent = 'chyba nahrávání: ' + err;
  }
}

async function startWorkflow(overrideSteps=null) {
  const src = getSelectedWorkflowSource();
  const steps = overrideSteps || Array.from(document.querySelectorAll('#wf-steps input:checked')).map(i => i.value);
  const maxFrames = Number(document.getElementById('wf-max-frames').value || 90);
  const badge = document.getElementById('wf-job-badge');
  badge.textContent = 'spouštím…';
  try {
    const r = await fetch('/api/workflow/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        steps, video_path: src.video_path, arrays_path: src.arrays_path,
        meta_dir: src.meta_dir, max_frames: maxFrames, avatar: '',
      }),
    });
    const d = await r.json();
    if (!d.ok) { badge.textContent = 'chyba: ' + d.detail; return; }
    startJobPolling();
  } catch (err) {
    badge.textContent = 'chyba: ' + err;
  }
}

function startSingleStep(step) { startWorkflow([step]); }

async function cancelWorkflow() {
  await fetch('/api/jobs/cancel', {method: 'POST'});
  await pollJobsOnce();
}

function startJobPolling() {
  if (POLL_TIMER) clearInterval(POLL_TIMER);
  pollJobsOnce();
  POLL_TIMER = setInterval(pollJobsOnce, 1000);
}

async function pollJobsOnce() {
  const jb = await fetch('/api/jobs').then(r => r.json());
  renderJobsState(jb);
  if (!jb.active && POLL_TIMER) {
    clearInterval(POLL_TIMER);
    POLL_TIMER = null;
    await refreshAll();
  }
}

function toMediaUrl(p) {
  const s = String(p || '').replace(/\\\\/g, '/');
  const marker = '/data/derived/editor/';
  const idx = s.indexOf(marker);
  if (idx >= 0) return '/media/' + s.slice(idx + marker.length).split('/').map(encodeURIComponent).join('/');
  const relMarker = 'data/derived/editor/';
  if (s.startsWith(relMarker)) return '/media/' + s.slice(relMarker.length).split('/').map(encodeURIComponent).join('/');
  return '';
}

function renderJobsState(jb) {
  const job = jb.active || (jb.jobs && jb.jobs[0]) || null;
  const badge = document.getElementById('wf-job-badge');
  const pbar = document.getElementById('wf-pbar');
  const det = document.getElementById('wf-detail');
  const outs = document.getElementById('wf-outputs');
  const logs = document.getElementById('wf-logs');
  const btn = document.getElementById('btn-run-wf');
  if (!job) return;
  if (btn) btn.disabled = (job.status === 'running');
  badge.textContent = `${job.status.toUpperCase()} · ${Math.round((job.progress || 0) * 100)} %`;
  pbar.style.width = `${Math.round((job.progress || 0) * 100)}%`;
  det.textContent = job.detail || '—';
  if (outs) {
    const entries = Object.entries(job.outputs || {});
    outs.innerHTML = entries.map(([k, val]) => {
      const url = toMediaUrl(val);
      const fname = String(val || '').split('/').pop() || k;
      if (url && fname.toLowerCase().endsWith('.glb')) {
        return `<a class="btn primary" href="${escHtml(url)}" download="${escHtml(fname)}">Stáhnout ${escHtml(fname)}</a>`;
      }
      if (url) {
        return `<a class="btn" href="${escHtml(url)}" target="_blank">Náhled ${escHtml(k)} (${escHtml(fname)})</a>`;
      }
      return `<span class="pill">${escHtml(k)}: ${escHtml(fname)}</span>`;
    }).join('');
  }
  logs.textContent = (job.logs && job.logs.length) ? job.logs.join('\\n') : 'Čekám na výstup…';
  logs.scrollTop = logs.scrollHeight;
  document.querySelectorAll('#wf-steps .step-card').forEach(el => {
    el.classList.remove('running', 'done', 'error');
  });
  Object.entries(job.step_states || {}).forEach(([k, st]) => {
    const el = document.getElementById('sc-' + k);
    if (el && st !== 'pending' && st !== 'cancelled') el.classList.add(st);
  });
  if (jb.active && !POLL_TIMER) startJobPolling();
}

refreshAll();"""
