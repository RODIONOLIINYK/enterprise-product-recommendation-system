"""Unified 3-tab HTML/JS dashboard for Live Inference, Buy Now Radar, and Historical Validation."""

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>B2B Product Demand &amp; Replenishment Engine</title>
<style>
  :root {
    color-scheme: light;
    --bg: #f7f8fa;
    --surface: #ffffff;
    --surface-sub: #f1f3f5;
    --border: #d5dbe2;
    --border-light: #e6eaef;
    --text: #111827;
    --text-2: #374151;
    --muted: #6b7280;
    --accent: #1e293b;
    --accent-hover: #0f172a;
    --ok-ink: #166534;
    --ok-bg: #eef5f0;
    --ok-bar: #15803d;
    --warn-ink: #9a3412;
    --warn-bg: #faf2ed;
    --warn-bar: #b45309;
    --neutral-bg: #f3f4f6;
    --radius: 6px;
    --radius-sm: 4px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1440px; margin: 0 auto; padding: 16px 20px 36px; display: flex; flex-direction: column; gap: 14px; }

  /* Header & Tabs */
  .topbar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px 0;
  }
  .topbar-row {
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 12px;
    padding-bottom: 12px;
  }
  .brand-title { font-size: 16px; font-weight: 700; letter-spacing: -0.015em; color: var(--text); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sys-tag {
    font-family: var(--mono); font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 2px 7px; border-radius: 3px; background: var(--surface-sub); color: var(--text-2); border: 1px solid var(--border);
  }
  .brand-sub { font-size: 12px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
  .tabs { display: flex; gap: 20px; border-top: 1px solid var(--border-light); }
  .tab-btn {
    background: none; border: none; border-bottom: 2px solid transparent; padding: 10px 2px 9px;
    font-family: var(--sans); font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer;
    margin-bottom: -1px;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { color: var(--text); border-bottom-color: var(--accent); }

  /* Toolbar */
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 14px;
  }
  .field-group { display: flex; align-items: center; gap: 6px; }
  .field-lbl { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); white-space: nowrap; }
  select, input[type="text"], input[type="date"], input[type="number"], button.btn {
    font-family: var(--sans); font-size: 12.5px; height: 32px;
    border-radius: var(--radius-sm); border: 1px solid var(--border);
    background: var(--surface); color: var(--text); padding: 0 10px;
  }
  select:focus, input:focus { outline: none; border-color: var(--accent); }
  input[type="date"], input[type="number"] { font-family: var(--mono); font-size: 12px; }
  input[type="number"] { width: 88px; }
  button.btn, a.btn { cursor: pointer; font-weight: 600; background: var(--surface); white-space: nowrap; font-family: var(--sans); font-size: 12.5px; height: 32px; border-radius: var(--radius-sm); border: 1px solid var(--border); color: var(--text); padding: 0 10px; }
  button.btn:hover:not(:disabled), a.btn:hover { border-color: var(--accent); background: var(--surface-sub); }
  button.btn:disabled { opacity: 0.5; cursor: wait; }
  button.btn.primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
  button.btn.primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }
  button.btn.danger { color: var(--warn-ink); border-color: #e9cfc0; background: var(--warn-bg); }
  button.btn.danger:hover:not(:disabled) { background: #f5e2d7; border-color: var(--warn-ink); }
  .topbar-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

  .seg-toggle { display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: hidden; height: 32px; }
  .seg-toggle button {
    border: none; background: var(--surface); color: var(--muted); font-family: var(--sans); font-size: 12px; font-weight: 600;
    padding: 0 10px; cursor: pointer;
  }
  .seg-toggle button + button { border-left: 1px solid var(--border); }
  .seg-toggle button.active { background: var(--accent); color: #ffffff; }

  /* Company Autocomplete */
  .combo-wrap { position: relative; min-width: 280px; flex: 1 1 280px; }
  .combo-wrap input { width: 100%; }
  .combo-list {
    display: none; position: absolute; top: 35px; left: 0; right: 0; z-index: 40;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm);
    max-height: 360px; overflow-y: auto; box-shadow: 0 6px 18px rgba(17, 24, 39, 0.08);
  }
  .combo-list.open { display: block; }
  .combo-hdr {
    position: sticky; top: 0; z-index: 2; padding: 6px 10px;
    background: var(--surface-sub); border-bottom: 1px solid var(--border);
    font-size: 11px; color: var(--muted); font-family: var(--mono);
  }
  .combo-item {
    padding: 7px 10px; border-bottom: 1px solid var(--border-light); cursor: pointer;
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  }
  .combo-item:last-child { border-bottom: none; }
  .combo-item:hover { background: var(--surface-sub); }
  .combo-nm { font-weight: 600; color: var(--text); font-size: 12.5px; }
  .combo-meta { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .combo-cnt { font-family: var(--mono); font-size: 11px; color: var(--text-2); white-space: nowrap; }

  .notice {
    display: none; background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
    border-radius: var(--radius-sm); padding: 9px 12px; font-size: 12px; color: var(--text-2);
  }

  /* KPI Strip */
  .kpi-strip { display: grid; gap: 10px; }
  .kpi-strip.cols-6 { grid-template-columns: 1.55fr repeat(5, 1fr); }
  .kpi-strip.cols-5 { grid-template-columns: repeat(5, 1fr); }
  .kpi-strip.cols-4 { grid-template-columns: repeat(4, 1fr); }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 11px 14px;
  }
  .kpi .lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }
  .kpi .num { font-size: 20px; font-weight: 700; font-family: var(--mono); font-variant-numeric: tabular-nums; margin-top: 4px; color: var(--text); }
  .kpi .sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi.status-due { border-left: 3px solid var(--ok-bar); }
  .kpi.status-overdue { border-left: 3px solid var(--warn-bar); }

  /* Cards & Grid */
  .grid-main { display: grid; grid-template-columns: 1.75fr 1fr; gap: 14px; align-items: start; }
  .col-stack { display: flex; flex-direction: column; gap: 14px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    overflow: hidden;
  }
  .card-hdr {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    padding: 10px 14px; background: var(--surface-sub); border-bottom: 1px solid var(--border);
  }
  .card-title { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text); }
  .card-body { padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }

  .tag {
    display: inline-block; font-size: 10.5px; font-weight: 600; letter-spacing: 0.02em;
    padding: 2px 6px; border-radius: 3px; border: 1px solid var(--border);
    background: var(--neutral-bg); color: var(--text-2); white-space: nowrap;
  }
  .tag.ok { background: var(--ok-bg); border-color: #c6dfc9; color: var(--ok-ink); }
  .tag.warn { background: var(--warn-bg); border-color: #e9cfc0; color: var(--warn-ink); }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* Tables */
  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th {
    text-align: left; font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); padding: 8px 10px; background: var(--surface-sub); border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th.num-col, td.num-col { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  th.sort-active { color: var(--text); border-bottom: 2px solid var(--accent); }
  td { padding: 8px 10px; border-bottom: 1px solid var(--border-light); vertical-align: top; }
  tbody tr:hover { background: #fafbfc; }
  tbody tr.row-clickable { cursor: pointer; }
  tbody tr.row-clickable:hover { background: #f3f5f8; }
  tbody tr:last-child td { border-bottom: none; }
  tr.row-hit td:first-child { border-left: 3px solid var(--ok-bar); }
  tr.row-newhit td:first-child { border-left: 3px solid var(--warn-bar); }

  .rank-col { font-family: var(--mono); font-weight: 600; color: var(--muted); width: 34px; }
  .prod-nm { font-weight: 600; color: var(--text); }
  .prod-sub { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .drivers { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
  .drv {
    font-size: 10.5px; font-family: var(--mono); padding: 1px 5px; border-radius: 3px;
    background: var(--surface-sub); border: 1px solid var(--border-light); color: var(--text-2);
  }
  .prob-cell { font-weight: 600; color: var(--text); white-space: nowrap; }
  .prob-muted { color: var(--muted); font-weight: 400; }
  .prob-bar { height: 3px; width: 46px; background: var(--border-light); margin-left: auto; margin-top: 3px; }
  .prob-fill { height: 100%; background: var(--accent); }
  .wait-sub { font-size: 10.5px; color: var(--muted); font-family: var(--mono); margin-top: 2px; white-space: nowrap; }

  .gt-list { display: flex; flex-direction: column; }
  .gt-row {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    padding: 8px 14px; border-bottom: 1px solid var(--border-light);
  }
  .gt-row:last-child { border-bottom: none; }
  .gt-row.hit { border-left: 3px solid var(--ok-bar); }
  .gt-row.newhit { border-left: 3px solid var(--warn-bar); }

  .stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .stat-box { background: var(--bg); border: 1px solid var(--border-light); border-radius: var(--radius-sm); padding: 8px 10px; }
  .stat-box .k { font-size: 10.5px; color: var(--muted); }
  .stat-box .v { font-size: 13px; font-weight: 700; font-family: var(--mono); margin-top: 2px; color: var(--text); }
  .desc-box {
    font-size: 12px; color: var(--text-2); background: var(--bg);
    border: 1px solid var(--border-light); border-radius: var(--radius-sm); padding: 8px 10px;
  }
  .hist-scroll { max-height: 290px; overflow-y: auto; }

  .pane { display: none; flex-direction: column; gap: 14px; }
  .pane.active { display: flex; }

  .footer {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 11.5px;
    color: var(--muted); padding: 10px 14px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  }
  @media (max-width: 1100px) {
    .grid-main, .kpi-strip.cols-6, .kpi-strip.cols-5, .kpi-strip.cols-4 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="topbar-row">
      <div>
        <div class="brand-title">
          <span id="page-title">B2B Product Demand &amp; Replenishment Engine</span>
          <span class="sys-tag" id="sys-badge">LOADING</span>
        </div>
        <div class="brand-sub" id="model-subtitle">Initializing model configuration...</div>
      </div>
      <div class="topbar-actions">
        <a class="btn" id="btn-arch-3d" href="/docs/architecture_3d.html" target="_blank" rel="noopener" style="display:none;align-items:center;text-decoration:none;">3D Architecture</a>
        <select id="prod-selection-select" style="display:none;" title="Switch production checkpoint"></select>
        <button class="btn danger" id="btn-shutdown-server" type="button" style="display:none;">Shut Down Server</button>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="tab-live" type="button">Live Inference</button>
      <button class="tab-btn" id="tab-radar" type="button" style="display:none;">Buy Now Radar (All Users)</button>
      <button class="tab-btn" id="tab-hist" type="button">Historical Validation (Train → Val Split)</button>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 1: LIVE INFERENCE                                             -->
  <!-- ================================================================== -->
  <div class="pane active" id="pane-live">
    <div class="toolbar">
      <div class="combo-wrap">
        <input type="text" id="live-company-input" autocomplete="off" placeholder="Search company by name, ID, city, or industry..." />
        <div class="combo-list" id="live-company-list"></div>
      </div>
      <div class="field-group">
        <span class="field-lbl">As-of Date</span>
        <input type="date" id="live-as-of" />
      </div>
      <select id="live-mode">
        <option value="blended">All Products (Repeat + New)</option>
        <option value="repeat_only">Repeat Products Only</option>
        <option value="pure_unseen">New Products Only (Cross-Sell)</option>
        <option value="main_only">Main Head Only</option>
      </select>
      <select id="live-sort">
        <option value="1d">Sort: 1d (Today)</option>
        <option value="1_7d">Sort: 1-7d</option>
        <option value="8_16d">Sort: 8-16d</option>
        <option value="17_30d">Sort: 17-30d</option>
        <option value="31_60d">Sort: 31-60d</option>
      </select>
      <div class="seg-toggle" id="live-prob-toggle">
        <button type="button" class="active" data-view="disjoint">Per-window</button>
        <button type="button" data-view="cumulative">Cumulative</button>
      </div>
      <button class="btn primary" id="btn-live-compute" type="button">Compute</button>
    </div>

    <div class="notice" id="live-single-horizon-note">
      Single-horizon checkpoint loaded (1d head only). Future spans (1-7d through 31-60d) display as «—» until a multi-horizon checkpoint is loaded.
    </div>

    <div class="kpi-strip cols-6">
      <div class="kpi" id="live-kpi-wait">
        <div class="lbl">Customer Replenishment Status</div>
        <div class="num" id="live-wait-main" style="font-size:17px;">—</div>
        <div class="sub" id="live-wait-sub">—</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-0">Any-Buy 1d</div>
        <div class="num" id="lh-val-0">—</div>
        <div class="sub">Smooth continuous curve</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-1">Window 1-7d</div>
        <div class="num" id="lh-val-1">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-2">Window 8-16d</div>
        <div class="num" id="lh-val-2">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-3">Window 17-30d</div>
        <div class="num" id="lh-val-3">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-4">Window 31-60d</div>
        <div class="num" id="lh-val-4">—</div>
        <div class="sub" id="live-ms-sub">—</div>
      </div>
    </div>

    <div class="grid-main">
      <div class="card">
        <div class="card-hdr">
          <div class="card-title">Product Purchase Probability Matrix (Top-20)</div>
          <span class="tag mono" id="live-meta-tag">—</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Product &amp; Drivers</th>
                <th>Pack SKU</th>
                <th>Wait / Cycle</th>
                <th class="num-col" id="th-h-0">1d</th>
                <th class="num-col" id="th-h-1">1-7d</th>
                <th class="num-col" id="th-h-2">8-16d</th>
                <th class="num-col" id="th-h-3">17-30d</th>
                <th class="num-col" id="th-h-4">31-60d</th>
              </tr>
            </thead>
            <tbody id="live-pred-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Company Profile</div>
            <span class="tag mono" id="live-cid-tag">—</span>
          </div>
          <div class="card-body">
            <div>
              <div style="font-size:14.5px;font-weight:700;" id="live-cust-name">—</div>
              <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="live-cust-loc">—</div>
            </div>
            <div class="desc-box" id="live-cust-desc">—</div>
            <div class="drivers" id="live-cust-equip"></div>
            <div class="stat-grid">
              <div class="stat-box"><div class="k">Prior Orders</div><div class="v" id="live-s-orders">—</div></div>
              <div class="stat-box"><div class="k">Distinct Formulations</div><div class="v" id="live-s-bns">—</div></div>
              <div class="stat-box"><div class="k">Median Cycle</div><div class="v" id="live-s-gap">—</div></div>
              <div class="stat-box"><div class="k">Days Since Last</div><div class="v" id="live-s-last">—</div></div>
              <div class="stat-box"><div class="k">Prepaid / Cash</div><div class="v" id="live-s-prep">—</div></div>
              <div class="stat-box"><div class="k">Deferral / Overdue</div><div class="v" id="live-s-fin">—</div></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Purchase History (&lt; As-of Date)</div>
            <span class="tag mono" id="live-hist-count">—</span>
          </div>
          <div class="hist-scroll">
            <table>
              <thead><tr><th>Date</th><th>Formulation</th><th class="num-col">Qty</th></tr></thead>
              <tbody id="live-hist-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 1B: BUY NOW RADAR (SEPARATED P_PURCHASE GATE ACROSS ALL USERS)-->
  <!-- ================================================================== -->
  <div class="pane" id="pane-radar">
    <div class="toolbar">
      <div class="field-group">
        <span class="field-lbl">As-of Date</span>
        <input type="date" id="radar-as-of" />
      </div>
      <select id="radar-active-days">
        <option value="30">Active 30d</option>
        <option value="90" selected>Active 90d</option>
        <option value="180">Active 180d</option>
        <option value="365">Active 365d</option>
        <option value="0">All Buyers (Full ERP)</option>
      </select>
      <select id="radar-sort">
        <option value="1d">Sort: 1d (Today)</option>
        <option value="platt_1d">Sort: Platt Cal 1d</option>
        <option value="1_7d">Sort: 1-7d</option>
        <option value="8_16d">Sort: 8-16d</option>
        <option value="17_30d">Sort: 17-30d</option>
        <option value="31_60d">Sort: 31-60d</option>
      </select>
      <select id="radar-limit">
        <option value="50">Top 50</option>
        <option value="100" selected>Top 100</option>
        <option value="250">Top 250</option>
      </select>
      <input type="text" id="radar-query" placeholder="Filter company, ID, city, or industry..." style="flex:1 1 200px;min-width:180px;" />
      <div class="seg-toggle" id="radar-prob-toggle">
        <button type="button" class="active" data-view="disjoint">Per-window</button>
        <button type="button" data-view="cumulative">Cumulative</button>
      </div>
      <button class="btn primary" id="btn-radar-scan" type="button">Scan Buyers</button>
    </div>

    <div class="notice" style="display:block;">
      <strong>Separated Order Gate (<code>esmm_order_gate_head</code>):</strong> runs only each buyer&apos;s seen formulations (median 4 vs 1,231 catalogue) with &lt;1e-5 exact parity to the full model, skipping all unseen cross-sell heads. Click any buyer row to open their full 1,231-product Live Inference.
    </div>

    <div class="kpi-strip cols-5">
      <div class="kpi">
        <div class="lbl">Scored Buyers</div>
        <div class="num" id="rk-total">—</div>
        <div class="sub" id="rk-total-sub">—</div>
      </div>
      <div class="kpi status-due">
        <div class="lbl">High Intent 1d (&gt;=20%)</div>
        <div class="num" id="rk-hi1d">—</div>
        <div class="sub" id="rk-hi1d-sub">Likely ordering today</div>
      </div>
      <div class="kpi">
        <div class="lbl">High Intent 1-7d (&gt;=50%)</div>
        <div class="num" id="rk-hi7d">—</div>
        <div class="sub" id="rk-hi7d-sub">Likely ordering this week</div>
      </div>
      <div class="kpi">
        <div class="lbl">Due / Overdue Cycle</div>
        <div class="num" id="rk-due">—</div>
        <div class="sub">Replenishment timing</div>
      </div>
      <div class="kpi">
        <div class="lbl">Separated Gate Speed</div>
        <div class="num" id="rk-ms">—</div>
        <div class="sub" id="rk-ms-sub">—</div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">All-Users Purchase Likelihood Ranking (p_purchase)</div>
        <span class="tag mono" id="radar-meta-tag">—</span>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Company &amp; Location</th>
              <th>History</th>
              <th>Wait / Cycle</th>
              <th class="num-col" id="rth-platt">Platt 1d</th>
              <th class="num-col" id="rth-h-0">1d</th>
              <th class="num-col" id="rth-h-1">1-7d</th>
              <th class="num-col" id="rth-h-2">8-16d</th>
              <th class="num-col" id="rth-h-3">17-30d</th>
              <th class="num-col" id="rth-h-4">31-60d</th>
              <th>Inspect</th>
            </tr>
          </thead>
          <tbody id="radar-tbody">
            <tr><td colspan="11" style="color:var(--muted);padding:16px;">Click &ldquo;Scan Buyers&rdquo; to rank buyers by purchase probability.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 2: HISTORICAL VALIDATION (TRAIN-SPLIT MODEL -> VAL SPLIT)     -->
  <!-- ================================================================== -->
  <div class="pane" id="pane-hist">
    <div class="notice" id="val-model-banner" style="display:none;"></div>

    <div class="kpi-strip cols-5" id="val-summary-strip" style="display:none;">
      <div class="kpi status-due">
        <div class="lbl">Val Split Recall@10</div>
        <div class="num" id="vs-r10">—</div>
        <div class="sub" id="vs-ndcg">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val New &amp; Pure Unseen@10</div>
        <div class="num" id="vs-new">—</div>
        <div class="sub" id="vs-pure">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Order Gate ROC-AUC</div>
        <div class="num" id="vs-gate-auc">—</div>
        <div class="sub" id="vs-gate-sub">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Multi-Horizon Recall@10</div>
        <div class="num" id="vs-mh-r10">—</div>
        <div class="sub" id="vs-mh-r10-sub">1-7d / 8-16d / 17-30d / 31-60d</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Multi-Horizon Any-Buy AUC</div>
        <div class="num" id="vs-mh-auc">—</div>
        <div class="sub" id="vs-mh-auc-sub">Strictly out-of-time Val split</div>
      </div>
    </div>

    <div class="toolbar" id="hist-subview-bar" style="display:none;justify-content:space-between;">
      <div class="seg-toggle" id="hist-subview-toggle">
        <button type="button" class="active" data-subview="baskets">Basket Ranking Validation (16,623 Val Baskets)</button>
        <button type="button" data-subview="backtest">p_purchase Buy-Now Backtest (Val Dates)</button>
      </div>
      <span class="tag mono" id="val-split-badge">Train &lt; 2026-02-01 → Val 2026-02-02..2026-06-30 · Held-out Test Untouched</span>
    </div>

    <div id="hist-sub-baskets" style="display:flex;flex-direction:column;gap:14px;">
      <div class="toolbar">
        <select id="cohort-filter">
          <option value="any">Any Basket</option>
          <option value="returning">Returning Customers</option>
          <option value="first_observed">First-Observed / Cold-Start</option>
          <option value="has_new">Returning w/ True New Product</option>
          <option value="multi_item">Multi-Product Baskets (&gt;=2)</option>
        </select>
        <select id="ranking-mode" style="display:none;"></select>
        <div class="field-group">
          <span class="field-lbl">Case #</span>
          <input type="number" id="case-idx-input" min="0" placeholder="Index" />
          <button class="btn" id="btn-go" type="button">Load</button>
        </div>
        <button class="btn primary" id="btn-random" type="button">Random Case</button>
        <span class="tag mono" id="hist-timing-tag">—</span>
      </div>

      <div class="kpi-strip cols-4">
        <div class="kpi">
          <div class="lbl" id="lbl-r10">Case Recall@10</div>
          <div class="num" id="m-r10">—</div>
          <div class="sub" id="m-hits">—</div>
        </div>
        <div class="kpi">
          <div class="lbl" id="lbl-ndcg">Case NDCG@10</div>
          <div class="num" id="m-ndcg">—</div>
          <div class="sub" id="m-new-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Customer Cohort</div>
          <div class="num" id="m-cohort" style="font-size:15px;">—</div>
          <div class="sub" id="m-prior-summary">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Session Running Recall@10</div>
          <div class="num" id="m-sess-r10">—</div>
          <div class="sub" id="m-sess-cnt">0 sampled</div>
        </div>
      </div>

      <div class="grid-main">
        <div class="col-stack">
          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Top-10 Predictions on Order Date</div>
              <div style="display:flex;gap:6px;">
                <span class="tag ok">HIT · REPEAT</span>
                <span class="tag warn">HIT · NEW</span>
              </div>
            </div>
            <div class="tbl-wrap">
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Formulation &amp; Drivers</th>
                    <th>Pack SKU</th>
                    <th>Wait / Cycle</th>
                    <th class="num-col">Prob 1d</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody id="pred-tbody"></tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Actual Ground-Truth Basket (<span class="mono" id="gt-date">—</span>)</div>
              <span class="tag mono" id="gt-count">—</span>
            </div>
            <div class="gt-list" id="gt-list"></div>
          </div>
        </div>

        <div class="col-stack">
          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Customer Profile (&lt; Order Date)</div>
              <span class="tag mono" id="cust-id-pill">—</span>
            </div>
            <div class="card-body">
              <div>
                <div style="font-size:14.5px;font-weight:700;" id="cust-name">—</div>
                <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="cust-loc">—</div>
              </div>
              <div class="desc-box" id="cust-desc">—</div>
              <div class="drivers" id="cust-equip"></div>
              <div class="stat-grid">
                <div class="stat-box"><div class="k">Prior Order Days</div><div class="v" id="s-orders">—</div></div>
                <div class="stat-box"><div class="k">Distinct Formulations</div><div class="v" id="s-bns">—</div></div>
                <div class="stat-box"><div class="k">Median Cadence</div><div class="v" id="s-gap">—</div></div>
                <div class="stat-box"><div class="k">Days Since Last</div><div class="v" id="s-last">—</div></div>
                <div class="stat-box"><div class="k">Prepaid / Cash</div><div class="v" id="s-prep">—</div></div>
                <div class="stat-box"><div class="k">Deferral / Overdue</div><div class="v" id="s-fin">—</div></div>
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Strictly-Prior History (&lt; Order Date)</div>
              <span class="tag mono" id="hist-count">—</span>
            </div>
            <div class="hist-scroll">
              <table>
                <thead><tr><th>Date</th><th>Formulation</th><th class="num-col">Qty</th></tr></thead>
                <tbody id="hist-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div id="hist-sub-backtest" style="display:none;flex-direction:column;gap:14px;">
      <div class="toolbar">
        <div class="field-group">
          <span class="field-lbl">Val Date</span>
          <input type="date" id="vbt-as-of" min="2026-02-02" max="2026-06-30" value="2026-05-14" />
        </div>
        <select id="vbt-active-days">
          <option value="30">Active 30d</option>
          <option value="90" selected>Active 90d</option>
          <option value="180">Active 180d</option>
          <option value="0">All Prior Buyers</option>
        </select>
        <select id="vbt-sort">
          <option value="1d">Sort: 1d (Order Day)</option>
          <option value="platt_1d">Sort: Platt Cal 1d</option>
          <option value="1_7d">Sort: 1-7d</option>
          <option value="8_16d">Sort: 8-16d</option>
          <option value="17_30d">Sort: 17-30d</option>
          <option value="31_60d">Sort: 31-60d</option>
        </select>
        <select id="vbt-limit">
          <option value="50">Top 50</option>
          <option value="100" selected>Top 100</option>
          <option value="250">Top 250</option>
        </select>
        <input type="text" id="vbt-query" placeholder="Filter company, ID, city, or industry..." style="flex:1 1 200px;min-width:180px;" />
        <button class="btn primary" id="btn-vbt-run" type="button">Backtest Val Date</button>
      </div>

      <div class="kpi-strip cols-5">
        <div class="kpi status-due">
          <div class="lbl">Val-Date ROC-AUC (1d)</div>
          <div class="num" id="vbt-auc1d">—</div>
          <div class="sub" id="vbt-auc7d">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual 1d Hits (Top-20)</div>
          <div class="num" id="vbt-h20-1d">—</div>
          <div class="sub" id="vbt-h-1d-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual 1-7d Hits (Top-20)</div>
          <div class="num" id="vbt-h20-7d">—</div>
          <div class="sub" id="vbt-h-7d-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual Val-Day Buyers</div>
          <div class="num" id="vbt-pos">—</div>
          <div class="sub" id="vbt-pos-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Backtest Speed</div>
          <div class="num" id="vbt-ms">—</div>
          <div class="sub" id="vbt-ms-sub">—</div>
        </div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <div class="card-title">Train-Split p_purchase Predictions vs Actual Val-Split Purchases</div>
          <span class="tag mono" id="vbt-meta-tag">—</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Company &amp; Location</th>
                <th>History</th>
                <th>Wait / Cycle</th>
                <th class="num-col">Platt 1d</th>
                <th class="num-col">Pred 1d</th>
                <th class="num-col">Pred 1-7d</th>
                <th>Actual 1d</th>
                <th>Actual 1-7d</th>
                <th>Basket</th>
              </tr>
            </thead>
            <tbody id="vbt-tbody">
              <tr><td colspan="10" style="color:var(--muted);padding:16px;">Click &ldquo;Backtest Val Date&rdquo; to evaluate train-split p_purchase against actual validation orders.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    <div id="benchmark-footer">Loading validation summary...</div>
    <div>Strict temporal causality: all features, history tokens, and replenishment stats are computed strictly &lt; query date.</div>
  </div>
</div>

<script>
const session = { count: 0, sumR10: 0, sumNdcg: 0, hits: 0, targets: 0, newHits: 0, newTargets: 0 };
let activeMeta = null;
let currentCaseIdx = null;
let liveProbView = 'disjoint';
let liveLastPayload = null;
let radarProbView = 'disjoint';
let radarLastPayload = null;
let radarInitialized = false;
let radarQueryTimer = null;
let selectedCustomerId = null;
let selectedCustomerLabel = '';
let companyTimer = null;
let histInitialized = false;
let histSubview = 'baskets';
let vbtInitialized = false;
let vbtQueryTimer = null;

const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmtPct = v => (v === null || v === undefined) ? '—' : `${(100 * v).toFixed(1)}%`;

function waitTagHtml(w) {
  if (!w) return '<span class="tag">—</span>';
  const cls = w.status === 'due' ? 'ok' : (w.status === 'overdue' ? 'warn' : '');
  const sub = w.expected_next_date
    ? `<div class="wait-sub">Cycle ${w.expected_cycle_days}d · ${esc(w.expected_next_date)}</div>`
    : (w.last_date ? `<div class="wait-sub">Last: ${esc(w.last_date)}</div>` : '');
  return `<span class="tag ${cls}">${esc(w.label)}</span>${sub}`;
}

function switchHistSubview(view) {
  histSubview = view;
  document.querySelectorAll('#hist-subview-toggle button').forEach(b =>
    b.classList.toggle('active', b.getAttribute('data-subview') === view)
  );
  document.getElementById('hist-sub-baskets').style.display = view === 'baskets' ? 'flex' : 'none';
  document.getElementById('hist-sub-backtest').style.display = view === 'backtest' ? 'flex' : 'none';
  if (view === 'backtest' && !vbtInitialized) {
    vbtInitialized = true;
    runValBacktest();
  }
}

function switchTab(tab) {
  document.getElementById('tab-live').classList.toggle('active', tab === 'live');
  document.getElementById('tab-radar').classList.toggle('active', tab === 'radar');
  document.getElementById('tab-hist').classList.toggle('active', tab === 'hist');
  document.getElementById('pane-live').classList.toggle('active', tab === 'live');
  document.getElementById('pane-radar').classList.toggle('active', tab === 'radar');
  document.getElementById('pane-hist').classList.toggle('active', tab === 'hist');
  if (tab === 'radar' && !radarInitialized) {
    radarInitialized = true;
    runRadarScan();
  }
  if (tab === 'hist' && !histInitialized) {
    histInitialized = true;
    loadRandomCase();
  }
}

function activeMode() {
  const sel = document.getElementById('ranking-mode');
  return (sel && sel.style.display !== 'none' && sel.value) ? sel.value : 'blended';
}

async function loadMeta() {
  const res = await fetch('/api/meta');
  const m = await res.json();
  activeMeta = m;

  if (m.title) {
    document.title = m.title;
    document.getElementById('page-title').textContent = m.title;
  }
  const mhTag = m.has_multi_horizon ? '5-HORIZON (1D..60D)' : '1D HEAD';
  document.getElementById('sys-badge').textContent = `${String(m.device || 'CPU').toUpperCase()} · ${mhTag}`;

  const paramStr = m.per_request_params
    ? `${(m.per_request_params / 1e3).toFixed(0)}K per-req / ${(m.trainable_params / 1e6).toFixed(2)}M total`
    : `${(m.trainable_params / 1e3).toFixed(0)}K params`;
  const splitNote = m.split_window_note || `${m.test_date_range[0]} to ${m.test_date_range[1]}`;
  document.getElementById('model-subtitle').textContent =
    `${m.active_variant} (ep ${m.active_epoch}, ${paramStr}) · ${m.num_base_names.toLocaleString()} formulations · ${splitNote}`;

  const selBox = document.getElementById('prod-selection-select');
  if (m.available_selections && m.available_selections.length > 1) {
    selBox.innerHTML = m.available_selections
      .map(s => `<option value="${esc(s.value)}">Prod Ckpt: ${esc(s.value.toUpperCase())} (ep ${s.epoch})</option>`)
      .join('');
    if (m.active_selection) selBox.value = m.active_selection;
    selBox.style.display = '';
  } else {
    selBox.style.display = 'none';
  }
  document.getElementById('btn-shutdown-server').style.display = m.supports_web_shutdown ? '' : 'none';
  document.getElementById('btn-arch-3d').style.display = m.has_architecture_3d ? 'inline-flex' : 'none';

  const modeSel = document.getElementById('ranking-mode');
  if (m.supports_ranking_modes && m.ranking_modes && m.ranking_modes.length) {
    modeSel.innerHTML = m.ranking_modes.map(o => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');
    modeSel.style.display = '';
  } else {
    modeSel.style.display = 'none';
  }

  const sel = document.getElementById('cohort-filter');
  const splitPrefix = (m.model_family === 'v2_full' || Boolean(m.validation_model_info)) ? 'Validation' : 'Test';
  sel.options[0].text = `Any ${splitPrefix} Basket (${m.filter_counts.any.toLocaleString()})`;
  sel.options[1].text = `Returning Customers (${m.filter_counts.returning.toLocaleString()})`;
  sel.options[2].text = `First-Observed / Cold-Start (${m.filter_counts.first_observed.toLocaleString()})`;
  sel.options[3].text = `Returning w/ True New Product (${m.filter_counts.has_new.toLocaleString()})`;
  sel.options[4].text = `Multi-Product Baskets >=2 (${m.filter_counts.multi_item.toLocaleString()})`;
  document.getElementById('case-idx-input').max = String(Math.max(0, m.test_baskets_total - 1));

  if (m.test_baskets_total === 0) {
    document.getElementById('tab-hist').style.display = 'none';
    switchTab('live');
  } else {
    const vinfo = m.validation_model_info;
    const bannerEl = document.getElementById('val-model-banner');
    if (vinfo) {
      bannerEl.innerHTML =
        `<strong>Train-Split Validation Model:</strong> <code>${esc(vinfo.variant)}</code> (ep ${vinfo.epoch}, ${vinfo.checkpoint_kind}) trained strictly on <strong>Train (&lt; ${esc(vinfo.train_cutoff)})</strong>, evaluated strictly out-of-time on <strong>Val Split (${esc(vinfo.val_date_range[0])} .. ${esc(vinfo.val_date_range[1])} · ${vinfo.n_cases.toLocaleString()} baskets · ${vinfo.num_base_names.toLocaleString()} formulations)</strong>. Held-out Test (&gt;= ${esc(vinfo.heldout_test_start)}) is untouched.`;
      bannerEl.style.display = 'block';
    } else if (m.model_family === 'v2_full') {
      bannerEl.innerHTML =
        `<strong>Train-Split Validation Model:</strong> <code>${esc(m.active_variant)}</code> (ep ${m.active_epoch}) trained strictly on <strong>Train (&lt; 2026-02-01)</strong>, evaluated out-of-time on <strong>Val Split (${esc(m.test_date_range[0])} .. ${esc(m.test_date_range[1])} · ${m.test_baskets_total.toLocaleString()} baskets)</strong>.`;
      bannerEl.style.display = 'block';
    }
    const supportsVbt = Boolean((vinfo && vinfo.supports_val_buy_now_backtest) || (m.model_family === 'v2_full' && m.esmm_order_gate));
    if (supportsVbt) {
      document.getElementById('hist-subview-bar').style.display = 'flex';
      const bBtn = document.querySelector('#hist-subview-toggle button[data-subview="baskets"]');
      if (bBtn) bBtn.textContent = `Basket Ranking Validation (${m.test_baskets_total.toLocaleString()} Val Baskets)`;
    }
  }

  const vm = m.val_metrics || {};
  if (vm['bn_recall@10'] !== undefined) {
    const pureTxt = vm['pure_unseen_hits@10'] !== undefined
      ? ` · Pure Unseen@10 ${vm['pure_unseen_hits@10'].toLocaleString()}/${vm['true_new_bn_targets'].toLocaleString()} (${(100 * vm['pure_unseen_recall@10']).toFixed(1)}%)`
      : '';
    const gateTxt = vm['cal_gate_roc_auc'] ? ` · Cal GateROC ${vm['cal_gate_roc_auc'].toFixed(4)}` : '';
    const nValStr = m.test_baskets_total > 0
      ? m.test_baskets_total.toLocaleString()
      : (m.model_family === 'v2_full_deployment' ? 'Carried-over Val 16,623' : '6,480');
    document.getElementById('benchmark-footer').textContent =
      `Validation (${nValStr} baskets): Recall@10 ${(100 * vm['bn_recall@10']).toFixed(2)}% · NDCG@10 ${vm['bn_ndcg@10'].toFixed(5)} · New@10 ${vm['true_new_bn_hits@10'].toLocaleString()}/${vm['true_new_bn_targets'].toLocaleString()}${pureTxt}${gateTxt}`;

    if (m.test_baskets_total > 0) {
      document.getElementById('val-summary-strip').style.display = 'grid';
      document.getElementById('vs-r10').textContent = `${(100 * vm['bn_recall@10']).toFixed(2)}%`;
      document.getElementById('vs-ndcg').textContent = `NDCG@10 ${vm['bn_ndcg@10'].toFixed(5)} (${m.test_baskets_total.toLocaleString()} baskets)`;
      document.getElementById('vs-new').textContent = `${vm['true_new_bn_hits@10'].toLocaleString()} / ${vm['true_new_bn_targets'].toLocaleString()}`;
      document.getElementById('vs-pure').textContent = vm['pure_unseen_hits@10'] !== undefined
        ? `Pure Unseen@10: ${vm['pure_unseen_hits@10'].toLocaleString()} (${(100 * vm['pure_unseen_recall@10']).toFixed(1)}%)`
        : 'Returning + Cold-start new items';
      document.getElementById('vs-gate-auc').textContent = vm['cal_gate_roc_auc'] ? vm['cal_gate_roc_auc'].toFixed(4) : '—';
      const eceStr = vm['oof_platt_ece15'] !== undefined ? `OOF Platt ECE ${vm['oof_platt_ece15'].toFixed(4)}` : 'Returning calendar';
      const brierStr = vm['oof_platt_brier'] !== undefined ? ` · Brier ${vm['oof_platt_brier'].toFixed(4)}` : '';
      document.getElementById('vs-gate-sub').textContent = `${eceStr}${brierStr}`;
      const ih = vm['item_horizons'] || {};
      const hOrder = ['1_7d', '8_16d', '17_30d', '31_60d'].filter(k => ih[k]);
      if (hOrder.length) {
        const rVals = hOrder.map(k => (100 * ih[k]['recall@10']).toFixed(1) + '%');
        const aVals = hOrder.map(k => ih[k]['any_buy_roc_auc'].toFixed(3));
        document.getElementById('vs-mh-r10').textContent = `${rVals[0]} – ${rVals[rVals.length - 1]}`;
        document.getElementById('vs-mh-r10-sub').textContent = hOrder.map((k, i) => `${k.replace('_', '-')}: ${rVals[i]}`).join(' · ');
        document.getElementById('vs-mh-auc').textContent = `${aVals[0]} – ${aVals[aVals.length - 1]}`;
        document.getElementById('vs-mh-auc-sub').textContent = hOrder.map((k, i) => `${k.replace('_', '-')}: ${aVals[i]}`).join(' · ');
      }
    }
  }

  if (m.supports_live_inference) {
    const defAsOf = m.default_as_of_date || new Date().toISOString().slice(0, 10);
    document.getElementById('live-as-of').value = defAsOf;
    document.getElementById('radar-as-of').value = defAsOf;
    if (m.supports_buy_now_radar) {
      document.getElementById('tab-radar').style.display = '';
      if (m.active_buyers_total) {
        const allOpt = document.querySelector('#radar-active-days option[value="0"]');
        if (allOpt) allOpt.textContent = `All Buyers (${m.active_buyers_total.toLocaleString()})`;
      }
    }
    document.getElementById('live-single-horizon-note').style.display = m.has_multi_horizon ? 'none' : 'block';
    if (!m.has_multi_horizon) {
      Array.from(document.getElementById('live-sort').options).forEach(o => { if (o.value !== '1d') o.disabled = true; });
    }
    const compRes = await fetch('/api/companies?limit=50');
    const compData = await compRes.json();
    if (compData.companies && compData.companies.length) {
      const first = compData.companies[0];
      selectedCustomerId = first.customer_id;
      selectedCustomerLabel = `${first.company_name} (${first.customer_id})`;
      document.getElementById('live-company-input').value = selectedCustomerLabel;
      const totalStr = compData.total ? compData.total.toLocaleString() : 'all';
      const buyersStr = compData.active_buyers ? ` · ${compData.active_buyers.toLocaleString()} buyers` : '';
      document.getElementById('live-company-input').placeholder =
        `Search ${totalStr} companies${buyersStr} by name, ID, city, or industry...`;
      await runLiveCompute();
    }
  } else {
    document.getElementById('tab-live').style.display = 'none';
    switchTab('hist');
  }
}

async function fetchCompanySuggestions(q) {
  const res = await fetch(`/api/companies?q=${encodeURIComponent(q)}&limit=100`);
  const d = await res.json();
  const listEl = document.getElementById('live-company-list');
  const shown = (d.companies || []).length;
  const total = d.total || 0;
  const buyersTxt = d.active_buyers ? ` (${d.active_buyers.toLocaleString()} buyers)` : '';
  const hdrTxt = q
    ? `Showing ${shown} of ${total.toLocaleString()} matches for "${q}"`
    : `Top ${shown} of ${total.toLocaleString()} companies${buyersTxt} — type name, ID, city, or industry to search all`;
  if (!d.companies || !d.companies.length) {
    listEl.innerHTML = `<div class="combo-hdr">${esc(hdrTxt)}</div><div class="combo-item"><span class="combo-meta">No matching companies</span></div>`;
    listEl.classList.add('open');
    return;
  }
  listEl.innerHTML = `<div class="combo-hdr">${esc(hdrTxt)}</div>` + d.companies.map(c => `
    <div class="combo-item" data-cid="${esc(c.customer_id)}" data-label="${esc(c.company_name)} (${esc(c.customer_id)})">
      <div>
        <div class="combo-nm">${esc(c.company_name)}</div>
        <div class="combo-meta">${esc(c.customer_id)} · ${esc(c.city)} · ${esc(c.industry)}</div>
      </div>
      <div class="combo-cnt">${c.total_orders} ord</div>
    </div>
  `).join('');
  listEl.classList.add('open');
  listEl.querySelectorAll('.combo-item[data-cid]').forEach(el => {
    el.addEventListener('mousedown', (ev) => {
      ev.preventDefault();
      selectedCustomerId = el.getAttribute('data-cid');
      selectedCustomerLabel = el.getAttribute('data-label');
      document.getElementById('live-company-input').value = selectedCustomerLabel;
      listEl.classList.remove('open');
      runLiveCompute();
    });
  });
}

async function runRadarScan() {
  const btn = document.getElementById('btn-radar-scan');
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  try {
    const asOf = document.getElementById('radar-as-of').value;
    const activeDays = document.getElementById('radar-active-days').value;
    const sortBy = document.getElementById('radar-sort').value;
    const limit = document.getElementById('radar-limit').value;
    const q = document.getElementById('radar-query').value.trim();
    const url = `/api/buy_now?as_of=${encodeURIComponent(asOf)}&active_days=${encodeURIComponent(activeDays)}&sort_by=${encodeURIComponent(sortBy)}&limit=${encodeURIComponent(limit)}&q=${encodeURIComponent(q)}`;
    const res = await fetch(url);
    radarLastPayload = await res.json();
    renderRadarResult(radarLastPayload);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Scan Buyers';
  }
}

function openBuyerInLive(cid, label, asOf) {
  selectedCustomerId = cid;
  selectedCustomerLabel = label;
  document.getElementById('live-company-input').value = label;
  if (asOf) document.getElementById('live-as-of').value = asOf;
  switchTab('live');
  runLiveCompute();
}

function renderRadarResult(d) {
  if (!d || d.error) {
    document.getElementById('radar-tbody').innerHTML =
      `<tr><td colspan="11" style="color:var(--warn-ink);padding:14px;">${esc((d && d.error) || 'Failed to scan buyers')}</td></tr>`;
    return;
  }
  const isCum = radarProbView === 'cumulative';
  const keys = isCum ? ['1d', '7d', '16d', '30d', '60d'] : ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
  const lbls = isCum ? ['1d', '<=7d', '<=16d', '<=30d', '<=60d'] : ['1d', '1-7d', '8-16d', '17-30d', '31-60d'];
  const sortMap = ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];

  const s = d.summary || {};
  const scored = s.scored_buyers || 0;
  const scopeTxt = d.active_within_days > 0 ? `Active ${d.active_within_days}d` : 'All ERP Buyers';
  document.getElementById('rk-total').textContent = scored.toLocaleString();
  document.getElementById('rk-total-sub').textContent = `${scopeTxt} · ${d.total_matched.toLocaleString()} matched`;
  document.getElementById('rk-hi1d').textContent = (s.high_intent_1d_ge_20pct || 0).toLocaleString();
  document.getElementById('rk-hi1d-sub').textContent = scored > 0
    ? `${(100 * (s.high_intent_1d_ge_20pct || 0) / scored).toFixed(1)}% of scored buyers` : '—';
  document.getElementById('rk-hi7d').textContent = (s.high_intent_7d_ge_50pct || 0).toLocaleString();
  document.getElementById('rk-hi7d-sub').textContent = scored > 0
    ? `${(100 * (s.high_intent_7d_ge_50pct || 0) / scored).toFixed(1)}% of scored buyers` : '—';
  document.getElementById('rk-due').textContent = (s.due_or_overdue || 0).toLocaleString();

  const tm = d.timings_ms || {};
  document.getElementById('rk-ms').textContent = d.cache_hit
    ? `${(tm.filter_and_sort || 0).toFixed(1)} ms`
    : `${((tm.total || 0) / 1000).toFixed(2)} s`;
  document.getElementById('rk-ms-sub').textContent = d.cache_hit
    ? `Cached scan (${(tm.order_gate_model || 0).toFixed(0)} ms model)`
    : `Gate ${(tm.order_gate_model || 0).toFixed(0)} ms · Feat ${(tm.features_seen_only || 0).toFixed(0)} ms`;

  document.getElementById('radar-meta-tag').textContent =
    `As-of ${d.as_of_date} · Showing ${(d.buyers || []).length} of ${d.total_matched.toLocaleString()} · ${d.cache_hit ? 'CACHED' : 'FRESH'}`;

  document.getElementById('rth-platt').classList.toggle('sort-active', d.sort_by === 'platt_1d');
  keys.forEach((k, idx) => {
    const th = document.getElementById(`rth-h-${idx}`);
    th.textContent = lbls[idx];
    th.classList.toggle('sort-active', sortMap[idx] === d.sort_by);
  });

  const tbody = document.getElementById('radar-tbody');
  if (!d.buyers || !d.buyers.length) {
    tbody.innerHTML = '<tr><td colspan="11" style="color:var(--muted);padding:14px;">No matching buyers for the selected window and filter.</td></tr>';
    return;
  }
  tbody.innerHTML = d.buyers.map(b => {
    const pMap = isCum ? b.probs_cumulative : b.probs_disjoint;
    const label = `${b.company_name} (${b.customer_id})`;
    const plattCell = b.platt_1d_prob !== null && b.platt_1d_prob !== undefined
      ? `<td class="num-col prob-cell">${(100 * b.platt_1d_prob).toFixed(1)}%</td>`
      : '<td class="num-col prob-muted">—</td>';
    const cells = keys.map((k, idx) => {
      const v = pMap ? pMap[k] : null;
      if (v === null || v === undefined) return '<td class="num-col prob-muted">—</td>';
      const pct = Math.min(100, Math.round(100 * v));
      const bar = idx === 0 ? `<div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>` : '';
      return `<td class="num-col prob-cell">${(100 * v).toFixed(1)}%${bar}</td>`;
    }).join('');
    return `<tr class="row-clickable" data-cid="${esc(b.customer_id)}" data-label="${esc(label)}">
      <td class="rank-col">${b.rank}</td>
      <td>
        <div class="prod-nm">${esc(b.company_name)}</div>
        <div class="prod-sub">${esc(b.customer_id)} · ${esc(b.city)} (${esc(b.region)}) · ${esc(b.industry)}</div>
      </td>
      <td class="mono" style="font-size:11.5px;white-space:nowrap;">
        ${b.prior_order_days} ord · ${b.seen_formulations} SKUs
        <div style="color:var(--muted);font-size:10.5px;">Last: ${esc(b.last_order_date)} (-${b.days_since_last}d)</div>
      </td>
      <td>${waitTagHtml(b.wait)}</td>
      ${plattCell}
      ${cells}
      <td><button class="btn" type="button" style="height:26px;font-size:11.5px;padding:0 8px;">Products</button></td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-cid]').forEach(tr => {
    tr.addEventListener('click', () => {
      openBuyerInLive(tr.getAttribute('data-cid'), tr.getAttribute('data-label'), d.as_of_date);
    });
  });
}

async function runLiveCompute() {
  if (!selectedCustomerId) return;
  const btn = document.getElementById('btn-live-compute');
  btn.disabled = true;
  btn.textContent = 'Computing...';
  try {
    const asOf = document.getElementById('live-as-of').value;
    const mode = document.getElementById('live-mode').value;
    const sortBy = document.getElementById('live-sort').value;
    const url = `/api/live_infer?customer_id=${encodeURIComponent(selectedCustomerId)}&as_of=${encodeURIComponent(asOf)}&mode=${encodeURIComponent(mode)}&sort_by=${encodeURIComponent(sortBy)}&top_k=20`;
    const res = await fetch(url);
    liveLastPayload = await res.json();
    renderLiveResult(liveLastPayload);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Compute';
  }
}

function renderLiveResult(d) {
  if (!d || d.error) return;
  const isCum = liveProbView === 'cumulative';
  const keys = isCum ? ['1d', '7d', '16d', '30d', '60d'] : ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
  const lbls = isCum ? ['1d', '<=7d', '<=16d', '<=30d', '<=60d'] : ['1d', '1-7d', '8-16d', '17-30d', '31-60d'];
  const kpiLbls = isCum
    ? ['Any-Buy 1d', 'Within 7d', 'Within 16d', 'Within 30d', 'Within 60d']
    : ['Any-Buy 1d', 'Window 1-7d', 'Window 8-16d', 'Window 17-30d', 'Window 31-60d'];
  const sortMap = ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];

  const cr = d.customer_readiness || {};
  const w = cr.wait || {};
  const waitCard = document.getElementById('live-kpi-wait');
  waitCard.className = 'kpi' + (w.status === 'due' ? ' status-due' : (w.status === 'overdue' ? ' status-overdue' : ''));
  document.getElementById('live-wait-main').textContent = w.label || '—';
  document.getElementById('live-wait-sub').textContent = w.expected_next_date
    ? `Last: ${w.last_date} · Cycle ${w.expected_cycle_days}d · Next: ${w.expected_next_date}`
    : (w.last_date ? `Last order: ${w.last_date}` : 'No prior orders before selected date');

  const rProbs = isCum ? (cr.probs_cumulative || {}) : (cr.probs_disjoint || {});
  keys.forEach((k, idx) => {
    document.getElementById(`lh-lbl-${idx}`).textContent = kpiLbls[idx];
    document.getElementById(`lh-val-${idx}`).textContent = fmtPct(rProbs[k]);
    const th = document.getElementById(`th-h-${idx}`);
    th.textContent = lbls[idx];
    th.classList.toggle('sort-active', sortMap[idx] === d.sort_by);
  });
  document.getElementById('live-ms-sub').textContent =
    `Model ${d.timings_ms.fullpool_ups_canr.toFixed(1)} ms · Total ${d.timings_ms.total.toFixed(1)} ms`;
  document.getElementById('live-meta-tag').textContent =
    `As-of ${d.as_of_date} · ${d.eligible_formulations.toLocaleString()} active`;

  document.getElementById('live-pred-tbody').innerHTML = (d.predictions || []).map(p => {
    const pMap = isCum ? p.probs_cumulative : p.probs_disjoint;
    const drvs = (p.drivers || []).map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const typeTag = p.is_repeat_candidate ? '<span class="tag">REPEAT</span>' : '<span class="tag warn">NEW</span>';
    const cells = keys.map((k, idx) => {
      const v = pMap ? pMap[k] : null;
      if (v === null || v === undefined) return '<td class="num-col prob-muted">—</td>';
      const pct = Math.min(100, Math.round(100 * v));
      const bar = idx === 0 ? `<div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>` : '';
      return `<td class="num-col prob-cell">${(100 * v).toFixed(1)}%${bar}</td>`;
    }).join('');
    return `<tr>
      <td class="rank-col">${p.rank}</td>
      <td>
        <div class="prod-nm">${esc(p.base_name)} ${typeTag}</div>
        <div class="prod-sub">${esc(p.brand)} · ${esc(p.category)}</div>
        ${drvs ? `<div class="drivers">${drvs}</div>` : ''}
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.resolved_sku)}</td>
      <td>${waitTagHtml(p.wait)}</td>
      ${cells}
    </tr>`;
  }).join('');

  const c = d.customer;
  document.getElementById('live-cid-tag').textContent = c.customer_id;
  document.getElementById('live-cust-name').textContent = c.company_name;
  document.getElementById('live-cust-loc').textContent = `${c.city} (${c.region}) · ${c.industry} · Branch: ${c.sales_branch}`;
  document.getElementById('live-cust-desc').textContent = c.description_snippet;
  document.getElementById('live-cust-equip').innerHTML = (c.equipment_domains && c.equipment_domains.length)
    ? c.equipment_domains.map(e => `<span class="drv">equip:${esc(e)}</span>`).join('')
    : '<span class="drv">No parsed equipment tags</span>';
  document.getElementById('live-s-orders').textContent = c.prior_order_days;
  document.getElementById('live-s-bns').textContent = c.prior_distinct_formulations;
  document.getElementById('live-s-gap').textContent = c.median_order_gap_days !== null ? `${c.median_order_gap_days}d` : '—';
  document.getElementById('live-s-last').textContent = c.days_since_last_order !== null ? `${c.days_since_last_order}d` : 'Cold';
  document.getElementById('live-s-prep').textContent = `${c.financial.prepaid_or_cash_pct}%`;
  document.getElementById('live-s-fin').textContent = `${c.financial.avg_deferral_days}d / ${c.financial.overdue_unpaid_pct}%`;

  document.getElementById('live-hist-count').textContent = `${d.prior_history.length} recent`;
  document.getElementById('live-hist-tbody').innerHTML = d.prior_history.length
    ? d.prior_history.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.date)}<div style="color:var(--muted);font-size:10.5px;">-${h.days_ago}d</div></td>
        <td><div style="font-weight:600;">${esc(h.base_name)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.brand)} · ${esc(h.category)}</div></td>
        <td class="num-col">${h.quantity}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">No prior orders before selected date.</td></tr>';
}

/* Val-Split p_purchase Buy-Now Backtest */
async function runValBacktest() {
  const btn = document.getElementById('btn-vbt-run');
  btn.disabled = true;
  btn.textContent = 'Backtesting...';
  try {
    const asOf = document.getElementById('vbt-as-of').value;
    const activeDays = document.getElementById('vbt-active-days').value;
    const sortBy = document.getElementById('vbt-sort').value;
    const limit = document.getElementById('vbt-limit').value;
    const q = document.getElementById('vbt-query').value.trim();
    const url = `/api/val_buy_now?as_of=${encodeURIComponent(asOf)}&active_days=${encodeURIComponent(activeDays)}&sort_by=${encodeURIComponent(sortBy)}&limit=${encodeURIComponent(limit)}&q=${encodeURIComponent(q)}`;
    const res = await fetch(url);
    const d = await res.json();
    renderValBacktest(d);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Backtest Val Date';
  }
}

function renderValBacktest(d) {
  const tbody = document.getElementById('vbt-tbody');
  if (!d || d.error) {
    tbody.innerHTML = `<tr><td colspan="10" style="color:var(--warn-ink);padding:14px;">${esc((d && d.error) || 'Backtest failed')}</td></tr>`;
    return;
  }
  const bm = d.backtest_metrics || {};
  document.getElementById('vbt-auc1d').textContent = bm.roc_auc_1d !== null && bm.roc_auc_1d !== undefined ? bm.roc_auc_1d.toFixed(4) : '—';
  document.getElementById('vbt-auc7d').textContent = bm.roc_auc_1_7d !== null && bm.roc_auc_1_7d !== undefined
    ? `1-7d ROC-AUC: ${bm.roc_auc_1_7d.toFixed(4)}` : '1-7d window crosses Test cutoff';
  document.getElementById('vbt-h20-1d').textContent = `${bm.hits_1d_top20 ?? 0} / 20 (${(5 * (bm.hits_1d_top20 ?? 0)).toFixed(0)}%)`;
  document.getElementById('vbt-h-1d-sub').textContent = `Top-50: ${bm.hits_1d_top50 ?? 0} · Top-100: ${bm.hits_1d_top100 ?? 0}`;
  if (bm.has_full_7d_gt) {
    document.getElementById('vbt-h20-7d').textContent = `${bm.hits_1_7d_top20 ?? 0} / 20 (${(5 * (bm.hits_1_7d_top20 ?? 0)).toFixed(0)}%)`;
    document.getElementById('vbt-h-7d-sub').textContent = `Top-50: ${bm.hits_1_7d_top50 ?? 0} · Top-100: ${bm.hits_1_7d_top100 ?? 0}`;
  } else {
    document.getElementById('vbt-h20-7d').textContent = 'N/A';
    document.getElementById('vbt-h-7d-sub').textContent = 'Pick <= 2026-06-23 for full 7d Val GT';
  }
  document.getElementById('vbt-pos').textContent = `${(bm.actual_1d_buyers ?? 0).toLocaleString()} / ${(bm.scored_buyers ?? 0).toLocaleString()}`;
  const r7Txt = bm.actual_1_7d_rate !== null && bm.actual_1_7d_rate !== undefined
    ? ` · 1-7d: ${(100 * bm.actual_1_7d_rate).toFixed(1)}%` : '';
  document.getElementById('vbt-pos-sub').textContent = `Base 1d: ${(100 * (bm.actual_1d_rate || 0)).toFixed(2)}%${r7Txt}`;

  const tm = d.timings_ms || {};
  document.getElementById('vbt-ms').textContent = d.cache_hit
    ? `${(tm.filter_and_sort || 0).toFixed(1)} ms`
    : `${((tm.total || 0) / 1000).toFixed(2)} s`;
  document.getElementById('vbt-ms-sub').textContent = d.cache_hit
    ? `Cached (${(tm.order_gate_model || 0).toFixed(0)} ms gate)`
    : `Gate ${(tm.order_gate_model || 0).toFixed(0)} ms · Feat ${(tm.features_seen_only || 0).toFixed(0)} ms`;
  document.getElementById('vbt-meta-tag').textContent =
    `Val ${d.as_of_date} · Showing ${(d.buyers || []).length} of ${d.total_matched.toLocaleString()} · ${d.cache_hit ? 'CACHED' : 'FRESH'}`;

  if (!d.buyers || !d.buyers.length) {
    tbody.innerHTML = '<tr><td colspan="10" style="color:var(--muted);padding:14px;">No matching buyers for this Val date and filter.</td></tr>';
    return;
  }
  tbody.innerHTML = d.buyers.map(b => {
    const cls = b.actual_bought_1d ? 'row-hit' : '';
    const gt1dBadge = b.actual_bought_1d ? '<span class="tag ok">BOUGHT 1D</span>' : '<span class="tag">—</span>';
    const gt7dBadge = b.actual_bought_1_7d === true
      ? '<span class="tag ok">BOUGHT 1-7D</span>'
      : (b.actual_bought_1_7d === false ? '<span class="tag">—</span>' : '<span class="tag">N/A</span>');
    const plattCell = b.platt_1d_prob !== null && b.platt_1d_prob !== undefined
      ? `<td class="num-col prob-cell">${(100 * b.platt_1d_prob).toFixed(1)}%</td>`
      : '<td class="num-col prob-muted">—</td>';
    const p1 = b.probs_disjoint ? b.probs_disjoint['1d'] : null;
    const p7 = b.probs_disjoint ? b.probs_disjoint['1_7d'] : null;
    const actBtn = b.val_case_idx >= 0
      ? `<button class="btn vbt-open-case" type="button" data-cidx="${b.val_case_idx}" style="height:26px;font-size:11.5px;padding:0 8px;">Case #${b.val_case_idx}</button>`
      : '<span class="prob-muted" style="font-size:11px;">No order</span>';
    return `<tr class="${cls}">
      <td class="rank-col">${b.rank}</td>
      <td>
        <div class="prod-nm">${esc(b.company_name)}</div>
        <div class="prod-sub">${esc(b.customer_id)} · ${esc(b.city)} (${esc(b.region)}) · ${esc(b.industry)}</div>
      </td>
      <td class="mono" style="font-size:11.5px;white-space:nowrap;">
        ${b.prior_order_days} ord · ${b.seen_formulations} SKUs
        <div style="color:var(--muted);font-size:10.5px;">Last: ${esc(b.last_order_date)} (-${b.days_since_last}d)</div>
      </td>
      <td>${waitTagHtml(b.wait)}</td>
      ${plattCell}
      <td class="num-col prob-cell">${fmtPct(p1)}</td>
      <td class="num-col prob-cell">${fmtPct(p7)}</td>
      <td>${gt1dBadge}</td>
      <td>${gt7dBadge}</td>
      <td>${actBtn}</td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('.vbt-open-case').forEach(btn => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const cidx = parseInt(btn.getAttribute('data-cidx'), 10);
      if (!Number.isNaN(cidx)) {
        switchHistSubview('baskets');
        loadCaseByIdx(cidx, { countSession: true });
      }
    });
  });
}

/* Historical Validation Pane */
async function fetchCase(url, { countSession = true } = {}) {
  const btn = document.getElementById('btn-random');
  btn.disabled = true;
  btn.textContent = 'Computing...';
  try {
    const res = await fetch(url);
    const d = await res.json();
    renderCase(d, { countSession });
  } finally {
    btn.disabled = false;
    btn.textContent = 'Random Case';
  }
}

async function loadRandomCase() {
  const flt = document.getElementById('cohort-filter').value;
  const mode = activeMode();
  await fetchCase(`/api/case?filter=${encodeURIComponent(flt)}&mode=${encodeURIComponent(mode)}`, { countSession: true });
}

async function loadCaseByIdx(idx, { countSession = true } = {}) {
  const mode = activeMode();
  await fetchCase(`/api/case?idx=${encodeURIComponent(idx)}&mode=${encodeURIComponent(mode)}`, { countSession });
}

function renderCase(d, { countSession = true } = {}) {
  currentCaseIdx = d.case_idx;
  document.getElementById('case-idx-input').value = String(d.case_idx);

  const isPureUnseen = d.ranking_mode === 'pure_unseen';
  if (countSession) {
    session.count += 1;
    session.sumR10 += d.case_metrics.recall_at_10;
    session.sumNdcg += d.case_metrics.ndcg_at_10;
    session.hits += d.case_metrics.hits_at_10;
    session.targets += d.case_metrics.total_targets;
    session.newHits += d.case_metrics.new_hits_at_10;
    session.newTargets += d.case_metrics.total_new_targets;
  }

  document.getElementById('hist-timing-tag').textContent =
    `${d.prediction_date} · #${d.case_idx} · Model ${d.timings_ms.fullpool_ups_canr.toFixed(1)} ms`;

  const cm = d.case_metrics;
  document.getElementById('lbl-r10').textContent = isPureUnseen ? 'Pure Unseen Recall@10' : 'Case Recall@10';
  document.getElementById('lbl-ndcg').textContent = isPureUnseen ? 'Pure Unseen NDCG@10' : 'Case NDCG@10';
  document.getElementById('m-r10').textContent = cm.total_targets > 0 ? `${(100 * cm.recall_at_10).toFixed(1)}%` : 'N/A';
  document.getElementById('m-hits').textContent = `${cm.hits_at_10} of ${cm.total_targets} bought formulations in Top-10`;
  document.getElementById('m-ndcg').textContent = cm.total_targets > 0 ? cm.ndcg_at_10.toFixed(3) : 'N/A';
  document.getElementById('m-new-sub').textContent = `New hits@10: ${cm.new_hits_at_10} / ${cm.total_new_targets}`;

  const c = d.customer;
  document.getElementById('m-cohort').textContent = c.is_first_observed ? 'First-Observed' : 'Returning';
  document.getElementById('m-prior-summary').textContent = c.is_first_observed
    ? '0 prior orders — profile & market signals'
    : `${c.prior_order_days} prior orders · ${c.prior_distinct_formulations} formulations`;

  document.getElementById('m-sess-r10').textContent = session.count > 0
    ? `${(100 * session.sumR10 / session.count).toFixed(1)}%`
    : '—';
  document.getElementById('m-sess-cnt').textContent =
    `${session.count} sampled · ${session.hits}/${session.targets} hits · ${session.newHits}/${session.newTargets} new`;

  document.getElementById('pred-tbody').innerHTML = d.predictions_top10.map(p => {
    const cls = p.is_new_hit ? 'row-newhit' : (p.is_hit ? 'row-hit' : '');
    const badge = p.is_new_hit
      ? '<span class="tag warn">HIT · NEW</span>'
      : (p.is_hit
          ? '<span class="tag ok">HIT · REPEAT</span>'
          : (p.is_repeat_candidate ? '<span class="tag">REPEAT</span>' : '<span class="tag">NEW</span>'));
    const drvHtml = (p.drivers || []).map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const skuMark = p.resolved_sku_hit ? ' <span class="tag ok" style="padding:0 4px;">SKU</span>' : '';
    const pct = Math.min(100, Math.round(100 * p.probability));
    return `<tr class="${cls}">
      <td class="rank-col">${p.rank}</td>
      <td>
        <div class="prod-nm">${esc(p.base_name)}</div>
        <div class="prod-sub">${esc(p.brand)} · ${esc(p.category)}</div>
        <div class="drivers">${drvHtml}</div>
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.resolved_sku)}${skuMark}</td>
      <td>${waitTagHtml(p.wait)}</td>
      <td class="num-col prob-cell">
        ${(100 * p.probability).toFixed(1)}%
        <div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>
      </td>
      <td>${badge}</td>
    </tr>`;
  }).join('');

  const basketTotal = cm.basket_total_targets !== undefined ? cm.basket_total_targets : cm.total_targets;
  document.getElementById('gt-date').textContent = d.prediction_date;
  document.getElementById('gt-count').textContent = `${basketTotal} formulations (${cm.total_new_targets} new)`;
  document.getElementById('gt-list').innerHTML = d.ground_truth_basket.map(g => {
    const cls = g.hit_top10 ? (g.is_new ? 'newhit' : 'hit') : '';
    const rkTxt = g.predicted_rank !== null
      ? `#${g.predicted_rank}`
      : (isPureUnseen && !g.is_new ? 'Masked' : (g.is_modeled ? 'Ineligible' : 'Unmodeled'));
    const rkTag = g.hit_top10 ? (g.is_new ? 'warn' : 'ok') : '';
    const typeTag = g.is_new ? '<span class="tag">NEW</span>' : '<span class="tag">REPEAT</span>';
    return `<div class="gt-row ${cls}">
      <div>
        <div class="prod-nm">${esc(g.base_name)}</div>
        <div class="prod-sub">${esc(g.brand)} · ${esc(g.category)}</div>
      </div>
      <div style="display:flex;align-items:center;gap:6px;">
        ${typeTag}
        <span class="tag mono ${rkTag}">${esc(rkTxt)}</span>
      </div>
    </div>`;
  }).join('');

  document.getElementById('cust-id-pill').textContent = c.customer_id;
  document.getElementById('cust-name').textContent = c.company_name;
  document.getElementById('cust-loc').textContent = `${c.city} (${c.region}) · ${c.industry} · Branch: ${c.sales_branch}`;
  document.getElementById('cust-desc').textContent = c.description_snippet;
  document.getElementById('cust-equip').innerHTML = c.equipment_domains.length
    ? c.equipment_domains.map(e => `<span class="drv">equip:${esc(e)}</span>`).join('')
    : '<span class="drv">No parsed equipment tags</span>';

  document.getElementById('s-orders').textContent = c.prior_order_days;
  document.getElementById('s-bns').textContent = c.prior_distinct_formulations;
  document.getElementById('s-gap').textContent = c.median_order_gap_days !== null ? `${c.median_order_gap_days}d` : '—';
  document.getElementById('s-last').textContent = c.days_since_last_order !== null ? `${c.days_since_last_order}d` : 'Cold';
  document.getElementById('s-prep').textContent = `${c.financial.prepaid_or_cash_pct}%`;
  document.getElementById('s-fin').textContent = `${c.financial.avg_deferral_days}d / ${c.financial.overdue_unpaid_pct}%`;

  document.getElementById('hist-count').textContent =
    c.is_first_observed ? '0 prior orders' : `${d.prior_history.length} of ${c.prior_line_items}`;
  const hbody = document.getElementById('hist-tbody');
  hbody.innerHTML = d.prior_history.length
    ? d.prior_history.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.date)}<div style="color:var(--muted);font-size:10.5px;">-${h.days_ago}d</div></td>
        <td><div style="font-weight:600;">${esc(h.base_name)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.brand)} · ${esc(h.category)}</div></td>
        <td class="num-col">${h.quantity}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">First observed order — zero prior history.</td></tr>';
}

document.getElementById('tab-live').addEventListener('click', () => switchTab('live'));
document.getElementById('tab-radar').addEventListener('click', () => switchTab('radar'));
document.getElementById('tab-hist').addEventListener('click', () => switchTab('hist'));

const compInput = document.getElementById('live-company-input');
const compList = document.getElementById('live-company-list');
compInput.addEventListener('focus', () => {
  compInput.select();
  const cur = compInput.value.trim();
  fetchCompanySuggestions(cur === selectedCustomerLabel ? '' : cur);
});
compInput.addEventListener('input', () => {
  clearTimeout(companyTimer);
  companyTimer = setTimeout(() => fetchCompanySuggestions(compInput.value.trim()), 140);
});
compInput.addEventListener('blur', () => setTimeout(() => {
  compList.classList.remove('open');
  if (!compInput.value.trim() && selectedCustomerLabel) {
    compInput.value = selectedCustomerLabel;
  }
}, 150));

document.getElementById('btn-radar-scan').addEventListener('click', runRadarScan);
document.getElementById('radar-as-of').addEventListener('change', runRadarScan);
document.getElementById('radar-active-days').addEventListener('change', runRadarScan);
document.getElementById('radar-sort').addEventListener('change', runRadarScan);
document.getElementById('radar-limit').addEventListener('change', runRadarScan);
document.getElementById('radar-query').addEventListener('input', () => {
  clearTimeout(radarQueryTimer);
  radarQueryTimer = setTimeout(runRadarScan, 160);
});
document.querySelectorAll('#radar-prob-toggle button').forEach(btn => {
  btn.addEventListener('click', () => {
    radarProbView = btn.getAttribute('data-view');
    document.querySelectorAll('#radar-prob-toggle button').forEach(b => b.classList.toggle('active', b === btn));
    if (radarLastPayload) renderRadarResult(radarLastPayload);
  });
});

document.getElementById('btn-live-compute').addEventListener('click', runLiveCompute);
document.getElementById('live-mode').addEventListener('change', runLiveCompute);
document.getElementById('live-sort').addEventListener('change', runLiveCompute);
document.getElementById('live-as-of').addEventListener('change', runLiveCompute);
document.querySelectorAll('#live-prob-toggle button').forEach(btn => {
  btn.addEventListener('click', () => {
    liveProbView = btn.getAttribute('data-view');
    document.querySelectorAll('#live-prob-toggle button').forEach(b => b.classList.toggle('active', b === btn));
    if (liveLastPayload) renderLiveResult(liveLastPayload);
  });
});

document.querySelectorAll('#hist-subview-toggle button').forEach(btn => {
  btn.addEventListener('click', () => switchHistSubview(btn.getAttribute('data-subview')));
});
document.getElementById('btn-vbt-run').addEventListener('click', runValBacktest);
document.getElementById('vbt-as-of').addEventListener('change', runValBacktest);
document.getElementById('vbt-active-days').addEventListener('change', runValBacktest);
document.getElementById('vbt-sort').addEventListener('change', runValBacktest);
document.getElementById('vbt-limit').addEventListener('change', runValBacktest);
document.getElementById('vbt-query').addEventListener('input', () => {
  clearTimeout(vbtQueryTimer);
  vbtQueryTimer = setTimeout(runValBacktest, 160);
});

document.getElementById('btn-random').addEventListener('click', loadRandomCase);
document.getElementById('cohort-filter').addEventListener('change', loadRandomCase);
document.getElementById('ranking-mode').addEventListener('change', () => {
  if (currentCaseIdx !== null) {
    loadCaseByIdx(currentCaseIdx, { countSession: false });
  } else {
    loadRandomCase();
  }
});
document.getElementById('btn-go').addEventListener('click', () => {
  const val = parseInt(document.getElementById('case-idx-input').value, 10);
  if (!Number.isNaN(val)) loadCaseByIdx(val, { countSession: true });
});
document.getElementById('case-idx-input').addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    const val = parseInt(ev.target.value, 10);
    if (!Number.isNaN(val)) loadCaseByIdx(val, { countSession: true });
  }
});

document.getElementById('prod-selection-select').addEventListener('change', async (ev) => {
  const sel = ev.target.value;
  if (!sel) return;
  ev.target.disabled = true;
  try {
    const res = await fetch('/api/selection', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ selection: sel }),
    });
    const d = await res.json();
    if (!d.error) {
      await loadMeta();
      if (radarInitialized) runRadarScan();
    }
  } finally {
    ev.target.disabled = false;
  }
});

document.getElementById('btn-shutdown-server').addEventListener('click', async () => {
  if (!window.confirm('Shut down the local B2B Recommendation Demo server?')) return;
  const btn = document.getElementById('btn-shutdown-server');
  btn.disabled = true;
  btn.textContent = 'Shutting down...';
  try {
    await fetch('/api/shutdown', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  } catch (_e) {
    // Connection may close as server stops
  }
  document.body.innerHTML = `
    <div style="max-width:520px;margin:96px auto;padding:28px;background:#fff;border:1px solid #d5dbe3;border-radius:8px;font-family:-apple-system,BlinkMacSystemFont,Inter,sans-serif;text-align:center;">
      <div style="font-size:18px;font-weight:700;color:#111827;margin-bottom:8px;">Demo Server Stopped</div>
      <div style="font-size:13px;color:#636b78;line-height:1.5;">
        The local B2B Product Demand &amp; Replenishment server has shut down cleanly.<br/>
        You can close this browser tab, or relaunch anytime via <code>start_demo</code>.
      </div>
    </div>`;
});

loadMeta();
</script>
</body>
</html>
"""

__all__ = ["HTML_PAGE"]
