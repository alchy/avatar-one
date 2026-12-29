"""Single-page dark Studio UI for avatar-one."""

from __future__ import annotations

import html

from avatar_one.web.ui_scripts import STUDIO_JS
from avatar_one.web.ui_styles import STUDIO_CSS
from avatar_one.web.viewer3d import render_viewer3d_script, render_viewer3d_section

STUDIO_BODY_HTML = """<div class="app">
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
      <button class="step-btn" data-tab="workflow"><span class="step-num">2</span>Workflow (Video → GLB)</button>
      <button class="step-btn" data-tab="motion"><span class="step-num">3</span>Tělo &amp; Pohyb</button>
      <button class="step-btn" data-tab="head"><span class="step-num">4</span>Hlava &amp; Mimika</button>
      <button class="step-btn" data-tab="avatars"><span class="step-num">5</span>Avataři &amp; GLB</button>
      <button class="step-btn" data-tab="clips"><span class="step-num">6</span>Klipy &amp; Data</button>
    </nav>

    <div class="top-right">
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
          <button class="btn" onclick="runAction('infer-nn', {avatar:'101', refine:10})">FitNet 3D náhled (infer-nn)</button>
          <button class="btn" onclick="runAction('motion-metrics', {refine_steps:10})">Metriky pohybu &amp; IoU (motion-metrics)</button>
          <button class="btn" onclick="refreshAll()">Obnovit přehled</button>
        </div>
      </div>
__VIEWER_3D__
      <div class="grid-2" id="overview-gallery"></div>
    </section>

    <section class="view" id="view-workflow">
      <div class="grid-2">
        <div class="card">
          <div class="card-title">1. Vložit nové video (.mp4 / .mov / .webm) <span id="upload-status" style="color:var(--accent);text-transform:none"></span></div>
          <div class="dropzone" id="dropzone" onclick="document.getElementById('video-file').click()">
            <div style="font-weight:700;font-size:14px;margin-bottom:4px">Přetáhni video sem nebo klikni pro výběr souboru</div>
            <div class="kpi-sub">Uloží se do <code>data/raw/video/</code> a ihned je připraveno pro celý workflow fitu</div>
            <input type="file" id="video-file" accept=".mp4,.mov,.m4v,.webm,.mkv,.avi" style="display:none" onchange="uploadSelectedFile(this.files[0])">
          </div>
          <div class="card-title">Vybrat zdroj pro workflow</div>
          <div class="filter-bar">
            <select class="search" id="wf-source" onchange="onWorkflowSourceChange()" style="flex:1"></select>
            <select class="search" id="wf-max-frames" style="min-width:120px">
              <option value="60">60 snímků</option>
              <option value="90" selected>90 snímků</option>
              <option value="150">150 snímků</option>
            </select>
          </div>
          <div class="kpi-sub" id="wf-source-info" style="font-family:var(--mono)">—</div>
        </div>

        <div class="card">
          <div class="card-title">2. Kroky workflow (Video → Fit → UV → Hlava → GLB)</div>
          <div class="step-grid" id="wf-steps">
            <label class="step-card" id="sc-extract"><input type="checkbox" value="extract" checked> <span>1. Extrakce 2D+kamera</span></label>
            <label class="step-card" id="sc-fit-motion"><input type="checkbox" value="fit-motion" checked> <span>2. Fit pohybu (spacetime)</span></label>
            <label class="step-card" id="sc-infer-nn"><input type="checkbox" value="infer-nn"> <span>2b. FitNet infer-nn</span></label>
            <label class="step-card" id="sc-motion-metrics"><input type="checkbox" value="motion-metrics"> <span>2c. Metriky &amp; IoU</span></label>
            <label class="step-card" id="sc-fit-body"><input type="checkbox" value="fit-body" checked> <span>3. Fit 3D tvaru těla</span></label>
            <label class="step-card" id="sc-bake-body"><input type="checkbox" value="bake-body" checked> <span>4. Bake 3D UV těla</span></label>
            <label class="step-card" id="sc-fit-head"><input type="checkbox" value="fit-head" checked> <span>5. Fit 3D hlavy + UV</span></label>
            <label class="step-card" id="sc-export-glb"><input type="checkbox" value="export-glb" checked> <span>6. Export .glb (hlava+tělo)</span></label>
          </div>
          <div class="actions">
            <button class="btn primary" id="btn-run-wf" onclick="startWorkflow()">Spustit vybraný workflow</button>
            <button class="btn" onclick="startSingleStep('extract')">Jen extrakce</button>
            <button class="btn" onclick="startSingleStep('fit-motion')">Jen fit pohybu</button>
            <button class="btn" onclick="startSingleStep('infer-nn')">Jen infer-nn</button>
            <button class="btn" onclick="startSingleStep('motion-metrics')">Jen metriky</button>
            <button class="btn" onclick="startSingleStep('fit-head')">Jen fit hlavy</button>
            <button class="btn" onclick="startSingleStep('export-glb')">Jen GLB</button>
            <button class="btn" style="border-color:rgba(255,107,107,0.5);color:var(--red)" onclick="cancelWorkflow()">Zrušit</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Průběh workflow <span id="wf-job-badge" style="color:var(--accent);text-transform:none">připraveno</span></div>
        <div class="pbar-wrap"><div class="pbar-fill" id="wf-pbar"></div></div>
        <div class="kpi-sub" id="wf-detail" style="margin-bottom:8px">Nahraj video nebo vyber klip výše a spusť celý pipeline jedním klikem.</div>
        <div class="actions" id="wf-outputs" style="margin-bottom:8px"></div>
        <div class="logbox" id="wf-logs">Žádný aktivní běh.</div>
      </div>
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
          <button class="btn" onclick="setClipCat('face_head')">Head</button>
          <button class="btn" onclick="setClipCat('gesture')">Gesture</button>
        </div>
        <div id="clips-table"></div>
      </div>
    </section>
  </main>

  <footer class="statusbar">
    <span id="status-left">Avatar One Studio · načítám…</span>
    <span id="status-right">__HOST_LABEL__</span>
  </footer>
</div>"""


def render_studio_html(host_label: str = "") -> str:
    safe_host = html.escape(host_label.strip() or "local")
    body = STUDIO_BODY_HTML.replace("__HOST_LABEL__", safe_host).replace("__VIEWER_3D__", render_viewer3d_section())
    return (
        "<!doctype html>\n"
        '<html lang="cs">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>Avatar One Studio · Web (Tělo · Pohyb · Hlava · GLB · Klipy)</title>\n"
        "<style>\n"
        f"{STUDIO_CSS}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"{body}\n"
        "\n"
        "<script>\n"
        f"{STUDIO_JS}\n"
        f"{render_viewer3d_script()}\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


__all__ = ["STUDIO_BODY_HTML", "STUDIO_CSS", "STUDIO_JS", "render_studio_html"]
