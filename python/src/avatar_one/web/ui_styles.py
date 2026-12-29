"""CSS styly pro tmavé Web Studio (`avatar_one.web.ui`)."""

from __future__ import annotations

STUDIO_CSS = """  :root {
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
  select.search { min-width: 280px; }

  .dropzone {
    border: 2px dashed var(--border-strong); border-radius: 10px; padding: 22px 16px;
    text-align: center; background: rgba(255,255,255,0.015); cursor: pointer;
    transition: all 0.15s ease; margin-bottom: 12px;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: var(--accent-dim); }
  .step-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 8px; margin: 10px 0 12px; }
  .step-card {
    display: flex; align-items: center; gap: 8px; padding: 8px 10px;
    border-radius: 8px; background: var(--bg); border: 1px solid var(--border);
    font-size: 12px; cursor: pointer;
  }
  .step-card.running { border-color: var(--amber); background: var(--amber-dim); }
  .step-card.done { border-color: rgba(56,211,159,0.55); background: var(--accent-dim); }
  .step-card.error { border-color: var(--red); background: rgba(255,107,107,0.12); }
  .pbar-wrap { height: 8px; background: var(--bg); border: 1px solid var(--border); border-radius: 999px; overflow: hidden; margin: 8px 0; }
  .pbar-fill { height: 100%; background: linear-gradient(90deg, var(--blue), var(--accent)); width: 0%; transition: width 0.25s ease; }
  .logbox {
    background: #080a0e; border: 1px solid var(--border); border-radius: 7px;
    padding: 10px 12px; font-family: var(--mono); font-size: 11px; color: #b9c6d8;
    max-height: 240px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }

  .statusbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: var(--bg-elev); border-top: 1px solid var(--border);
    font-size: 11px; font-family: var(--mono); color: var(--muted);
  }

  .v3d-card { margin-bottom: 14px; }
  .v3d-head-tools { display: flex; align-items: center; gap: 8px; text-transform: none; }
  .v3d-fit-sel { min-width: 190px; padding: 3px 8px; font-size: 11px; }
  .v3d-stage {
    position: relative; width: 100%; height: 420px; margin-top: 8px;
    border-radius: 9px; overflow: hidden; border: 1px solid var(--border);
    background: #080b10; user-select: none; cursor: grab;
  }
  .v3d-stage:active { cursor: grabbing; }
  .v3d-canvas { width: 100%; height: 100%; display: block; }
  .v3d-hud-tl, .v3d-hud-tr, .v3d-hud-bl, .v3d-hud-br {
    position: absolute; pointer-events: none; font-family: var(--mono); font-size: 11px;
    background: rgba(12, 15, 20, 0.72); border: 1px solid rgba(51, 65, 87, 0.7);
    border-radius: 6px; padding: 4px 8px; color: var(--text); backdrop-filter: blur(4px);
  }
  .v3d-hud-tl { top: 10px; left: 10px; max-width: 62%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .v3d-hud-tr { top: 10px; right: 10px; color: var(--accent); }
  .v3d-hud-bl { bottom: 10px; left: 10px; display: flex; align-items: center; gap: 7px; }
  .v3d-hud-br { bottom: 10px; right: 10px; color: var(--muted); font-size: 10px; }
  .v3d-effort-lbl { color: var(--muted); }
  .v3d-effort-bar { width: 78px; height: 6px; border-radius: 999px; background: #1a2230; overflow: hidden; }
  .v3d-effort-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--amber)); transition: width 0.08s linear; }
  .v3d-effort-val { min-width: 34px; text-align: right; color: var(--amber); }
  .v3d-controls { display: flex; align-items: center; gap: 10px; margin-top: 10px; flex-wrap: wrap; }
  .v3d-scrub { flex: 1; min-width: 140px; accent-color: var(--accent); cursor: pointer; }
  .v3d-frame-lbl { font-family: var(--mono); font-size: 11px; color: var(--muted); min-width: 64px; text-align: right; }
  .v3d-toggles { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border); }
  .v3d-chk { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text); cursor: pointer; }
  .v3d-chk input { accent-color: var(--accent); cursor: pointer; }"""
