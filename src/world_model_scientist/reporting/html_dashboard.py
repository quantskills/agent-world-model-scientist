"""Zero-dependency offline interactive HTML dashboard for Causal World Model RSI Evolution.

Features:
- Interactive SVG Causal Graph with Version Time-Slider (v1 -> vN) + Play/Pause evolution animation
- Color-coded edges: Positive Active (emerald), Negative Active (cyan), Probation (amber dashed), Falsified (red struck dashed)
- Multi-curve Equity & Drawdown SVG chart (RSI Scientist vs Static Prior vs Equal-Weight Benchmark) with Evolution Markers
- Dual Surprise Pulse & Epistemic Humility Throttle timeline
- Searchable/Filterable Truth Court Reconstruction Ledger
"""

from __future__ import annotations

import json
from pathlib import Path

from world_model_scientist.data.feature_builder import FEATURE_METADATA
from world_model_scientist.pipeline.replay_runner import ReplayResult


def write_html_dashboard(result: ReplayResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log = result.daily_log

    # Downsample chart points slightly only if extremely long; 1000 points renders effortlessly in SVG
    chart_series = {
        "dates": log["date"].tolist(),
        "rsi_equity": [round(float(x), 5) for x in log["rsi_equity"]],
        "static_equity": [round(float(x), 5) for x in log["static_equity"]],
        "bench_equity": [round(float(x), 5) for x in log["bench_equity"]],
        "rsi_surprise": [round(float(x), 4) for x in log["rsi_ema_surprise"]],
        "static_surprise": [round(float(x), 4) for x in log["static_surprise"].rolling(10, min_periods=1).mean()],
        "humility": [round(float(x), 4) for x in log["mean_humility"]],
        "gross": [round(float(x), 4) for x in log["rsi_gross"]],
        "versions": [int(x) for x in log["model_version"]],
        "evolved_dates": [ev.date for ev in result.evolution_events],
    }

    payload = {
        "meta": {
            "source": result.source_name,
            "start_date": result.start_date,
            "end_date": result.end_date,
            "targets": result.targets,
            "final_version": result.final_model.version,
        },
        "metrics": {
            "rsi": result.rsi_metrics.to_dict(),
            "static": result.static_metrics.to_dict(),
            "bench": result.benchmark_metrics.to_dict(),
            "surprise": result.surprise_summary,
        },
        "feature_meta": FEATURE_METADATA,
        "snapshots": result.version_snapshots,
        "events": [ev.to_dict() for ev in result.evolution_events],
        "series": chart_series,
    }

    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Agent World Model Scientist — Causal RSI Evolution Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #121826;
    --panel2: #182135;
    --border: #26324d;
    --text: #e6edf7;
    --muted: #8ea0c0;
    --emerald: #22c55e;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1420px; margin: 0 auto; padding: 22px 24px 48px; }}
  .hero {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
  }}
  .hero h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.3px; }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
    background: rgba(56,189,248,0.14); color: var(--cyan); border: 1px solid rgba(56,189,248,0.35);
    margin-right: 8px;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px; margin-bottom: 20px;
  }}
  .panel-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 12px;
  }}
  .panel-head h2 {{ margin: 0; font-size: 16px; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 13px; }}
  button {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12px;
  }}
  button:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  input[type="range"] {{ width: 240px; accent-color: var(--cyan); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .line-swatch {{ width: 18px; height: 3px; display: inline-block; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 1050px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  svg {{ width: 100%; height: auto; display: block; }}
  .edge-inspector {{
    margin-top: 10px; padding: 10px 14px; border-radius: 10px;
    background: var(--panel2); border: 1px solid var(--border); font-size: 13px; color: var(--muted);
  }}
  .edge-inspector strong {{ color: var(--text); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }}
  tr:hover td {{ background: rgba(56,189,248,0.05); }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600;
  }}
  .pill-add {{ background: rgba(34,197,94,0.16); color: var(--emerald); }}
  .pill-prune {{ background: rgba(239,68,68,0.16); color: var(--red); }}
  .pill-replace {{ background: rgba(168,85,247,0.18); color: var(--purple); }}
  .pill-split {{ background: rgba(245,158,11,0.18); color: var(--amber); }}
  .footer {{ font-size: 12px; color: var(--muted); text-align: center; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>Agent World Model Scientist · 自进化市场因果世界模型看板</h1>
      <div style="margin-top:8px;">
        <span class="badge" id="meta-source"></span>
        <span class="badge" id="meta-window"></span>
        <span class="badge" id="meta-version"></span>
      </div>
    </div>
    <div style="font-size:12px;color:var(--muted);text-align:right;">
      US Equities × Commodities × China A-Shares<br/>
      Falsifiable Forecasts · Surprise Attribution · MDL Truth Court
    </div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="panel">
    <div class="panel-head">
      <h2>1. 动态市场因果世界模型图谱（支持版本时间回放）</h2>
      <div class="controls">
        <button id="btn-play">▶ 自动播放进化</button>
        <button id="btn-prev">◀ 上一代</button>
        <input type="range" id="ver-slider" min="0" max="0" value="0" />
        <button id="btn-next">下一代 ▶</button>
        <label><input type="checkbox" id="chk-falsified" checked /> 显示已被证伪淘汰的旧边</label>
        <span id="ver-label" style="color:var(--cyan);font-weight:700;"></span>
      </div>
    </div>
    <div class="legend" style="margin-bottom:10px;">
      <span><i class="line-swatch" style="background:var(--emerald);"></i> 正向活跃因果边</span>
      <span><i class="line-swatch" style="background:var(--cyan);"></i> 负向活跃因果边</span>
      <span><i class="line-swatch" style="border-top:2px dashed var(--amber);"></i> 新发现观察期边 (probation)</span>
      <span><i class="line-swatch" style="border-top:2px dashed var(--red);"></i> 已被市场证伪淘汰 (falsified)</span>
    </div>
    <div id="graph-container"></div>
    <div class="edge-inspector" id="edge-inspector">
      点击或悬停任意因果边，查看结构机制、滞后阶数、体制门控、后验权重与累计反事实贡献。
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-head">
        <h2>2. 影子实盘净值对照（含单边成本）</h2>
        <div class="legend">
          <span><i class="dot" style="background:var(--emerald);"></i> RSI Scientist</span>
          <span><i class="dot" style="background:var(--amber);"></i> Static Prior (不进化)</span>
          <span><i class="dot" style="background:var(--muted);"></i> 等权跨市场基准</span>
          <span><i class="line-swatch" style="border-top:1px dashed var(--purple);"></i> 理论重构触发点</span>
        </div>
      </div>
      <div id="equity-chart"></div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2>3. 惊奇度脉冲 × 认知谦逊仓位节流</h2>
        <div class="legend">
          <span><i class="dot" style="background:var(--red);"></i> RSI EMA 惊奇度</span>
          <span><i class="dot" style="background:var(--cyan);"></i> 认知谦逊系数 (Humility)</span>
          <span><i class="dot" style="background:var(--purple);"></i> 总仓位敞口 (Gross)</span>
        </div>
      </div>
      <div id="surprise-chart"></div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>4. 真理法院（Truth Court）理论重构谱系日志</h2>
      <div class="controls">
        <label>按目标资产筛选:
          <select id="target-filter" style="background:var(--panel2);color:var(--text);border:1px solid var(--border);padding:4px 8px;border-radius:6px;">
            <option value="ALL">全部资产</option>
          </select>
        </label>
      </div>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>日期</th><th>版本跃迁</th><th>目标资产</th><th>结构突变类型</th>
            <th>触发惊奇度</th><th>样本外惊奇度 (前→后)</th><th>样本外夏普 (前→后)</th><th>科学重构说明</th>
          </tr>
        </thead>
        <tbody id="events-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="footer">
    Generated by QuantSkills · agent-world-model-scientist · Strictly point-in-time research artifact, not investment advice.
  </div>
</div>

<script>
const DATA = {data_json};

function pct(x) {{ return (x * 100).toFixed(2) + "%"; }}
function signedPct(x) {{ return (x >= 0 ? "+" : "") + (x * 100).toFixed(2) + "%"; }}

// Meta badges
document.getElementById("meta-source").textContent = "Source: " + DATA.meta.source;
document.getElementById("meta-window").textContent = DATA.meta.start_date + " → " + DATA.meta.end_date;
document.getElementById("meta-version").textContent = "Final Theory: v" + DATA.meta.final_version + " (" + DATA.events.length + " Evolutions)";

// KPI Cards
const rm = DATA.metrics.rsi, sm = DATA.metrics.static, bm = DATA.metrics.bench, ss = DATA.metrics.surprise;
const kpis = [
  {{ label: "RSI Scientist 夏普比率", val: rm.sharpe.toFixed(2), color: rm.sharpe >= sm.sharpe ? "var(--emerald)" : "var(--amber)", sub: "Static 基线: " + sm.sharpe.toFixed(2) + " | 基准: " + bm.sharpe.toFixed(2) }},
  {{ label: "RSI 累计收益 / 年化", val: signedPct(rm.total_return), color: rm.total_return >= 0 ? "var(--emerald)" : "var(--red)", sub: "CAGR " + signedPct(rm.cagr) + " vs Static " + signedPct(sm.total_return) }},
  {{ label: "最大回撤控制", val: pct(rm.max_drawdown), color: "var(--cyan)", sub: "Static 回撤: " + pct(sm.max_drawdown) + " | 基准: " + pct(bm.max_drawdown) }},
  {{ label: "预测惊奇度变化", val: (ss.surprise_reduction_pct >= 0 ? "-" : "+") + Math.abs(ss.surprise_reduction_pct).toFixed(2) + "%", color: ss.surprise_reduction_pct >= 0 ? "var(--emerald)" : "var(--amber)", sub: "RSI " + ss.rsi_mean_surprise.toFixed(4) + " vs Static " + ss.static_mean_surprise.toFixed(4) }},
  {{ label: "方向预测胜率 / Brier", val: pct(ss.rsi_hit_rate), color: "var(--text)", sub: "Brier: " + ss.rsi_mean_brier.toFixed(4) + " (Static " + ss.static_mean_brier.toFixed(4) + ")" }},
  {{ label: "平均仓位 / 理论重构", val: pct(rm.avg_gross_exposure), color: "var(--purple)", sub: "通过真理法院重构: " + DATA.events.length + " 次" }},
];
const kpiGrid = document.getElementById("kpi-grid");
kpis.forEach(k => {{
  const el = document.createElement("div");
  el.className = "kpi";
  el.innerHTML = `<div class="label">${{k.label}}</div><div class="val" style="color:${{k.color}}">${{k.val}}</div><div class="sub">${{k.sub}}</div>`;
  kpiGrid.appendChild(el);
}});

// --- 1. Interactive Causal World Model Graph ---
const slider = document.getElementById("ver-slider");
slider.max = Math.max(0, DATA.snapshots.length - 1);
slider.value = slider.max;
const showFalsifiedChk = document.getElementById("chk-falsified");
const inspector = document.getElementById("edge-inspector");

const domainColor = {{ "US": "#38bdf8", "Commodity": "#f59e0b", "CN": "#a855f7" }};
const allSourcesOrdered = Object.keys(DATA.feature_meta);

function renderGraph(snapIdx) {{
  const snap = DATA.snapshots[snapIdx];
  const showFalsified = showFalsifiedChk.checked;
  const activeCount = snap.edges.filter(e => e.status !== "falsified").length;
  const falsCount = snap.edges.filter(e => e.status === "falsified").length;
  document.getElementById("ver-label").textContent =
    `v${{snap.version}} (${{snap.created_date}}) · 活跃边 ${{activeCount}} · 证伪归档 ${{falsCount}}`;

  const W = 1320, H = 580;
  const leftX = 240, rightX = 1090;
  const usedSourcesSet = new Set(snap.edges.filter(e => showFalsified || e.status !== "falsified").map(e => e.source));
  const sources = allSourcesOrdered.filter(s => usedSourcesSet.has(s));
  const targets = snap.targets;

  const srcY = {{}}, tgtY = {{}};
  const sStep = sources.length > 1 ? (H - 80) / (sources.length - 1) : 0;
  sources.forEach((s, i) => srcY[s] = sources.length === 1 ? H / 2 : 44 + i * sStep);

  const tStep = targets.length > 1 ? (H - 120) / (targets.length - 1) : 0;
  targets.forEach((t, i) => tgtY[t] = targets.length === 1 ? H / 2 : 64 + i * tStep);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  svg += `<text x="20" y="22" fill="#8ea0c0" font-size="12" font-weight="600">CROSS-MARKET CAUSAL NODES (US / COMMODITY / CN)</text>`;
  svg += `<text x="${{rightX - 10}}" y="22" fill="#8ea0c0" font-size="12" font-weight="600">TARGET TRADEABLE ASSETS</text>`;

  // Draw edges
  snap.edges.forEach((e, idx) => {{
    if (!showFalsified && e.status === "falsified") return;
    if (!(e.source in srcY) || !(e.target in tgtY)) return;
    const x1 = leftX + 10, y1 = srcY[e.source];
    const x2 = rightX - 10, y2 = tgtY[e.target];
    const cx1 = x1 + 290, cx2 = x2 - 290;

    let stroke = e.weight >= 0 ? "#22c55e" : "#38bdf8";
    let dash = "";
    let opacity = 0.82;
    let width = Math.max(1.5, Math.min(5.2, 1.4 + Math.abs(e.weight) * 320));
    if (e.status === "probation") {{
      stroke = "#f59e0b";
      dash = "7,4";
      opacity = 0.85;
    }} else if (e.status === "falsified") {{
      stroke = "#ef4444";
      dash = "4,5";
      opacity = 0.38;
      width = 1.6;
    }}
    svg += `<path d="M ${{x1}} ${{y1}} C ${{cx1}} ${{y1}}, ${{cx2}} ${{y2}}, ${{x2}} ${{y2}}"
      fill="none" stroke="${{stroke}}" stroke-width="${{width.toFixed(2)}}" stroke-opacity="${{opacity}}"
      ${{dash ? `stroke-dasharray="${{dash}}"` : ""}}
      style="cursor:pointer" data-eidx="${{idx}}" class="causal-edge" />`;
  }});

  // Source nodes
  sources.forEach(s => {{
    const y = srcY[s];
    const meta = DATA.feature_meta[s] || {{ domain: "Macro", label_zh: s }};
    const col = domainColor[meta.domain] || "#94a3b8";
    svg += `<rect x="14" y="${{y - 13}}" width="${{leftX - 8}}" height="26" rx="7" fill="#182135" stroke="${{col}}" stroke-opacity="0.65" />`;
    svg += `<circle cx="${{leftX + 6}}" cy="${{y}}" r="4.5" fill="${{col}}" />`;
    svg += `<text x="24" y="${{y + 4}}" fill="#e6edf7" font-size="11.5" font-weight="600">[${{meta.domain}}] ${{s}}</text>`;
    svg += `<text x="${{leftX - 10}}" y="${{y + 4}}" text-anchor="end" fill="#8ea0c0" font-size="10.5">${{meta.label_zh}}</text>`;
  }});

  // Target nodes
  targets.forEach(t => {{
    const y = tgtY[t];
    svg += `<rect x="${{rightX}}" y="${{y - 18}}" width="205" height="36" rx="9" fill="#182135" stroke="#22c55e" stroke-opacity="0.7" />`;
    svg += `<circle cx="${{rightX - 6}}" cy="${{y}}" r="5" fill="#22c55e" />`;
    svg += `<text x="${{rightX + 14}}" y="${{y + 5}}" fill="#e6edf7" font-size="14" font-weight="700">${{t}}</text>`;
  }});

  svg += `</svg>`;
  const container = document.getElementById("graph-container");
  container.innerHTML = svg;

  container.querySelectorAll(".causal-edge").forEach(el => {{
    const handler = () => {{
      const e = snap.edges[Number(el.dataset.eidx)];
      inspector.innerHTML = `<strong>${{e.source}} → ${{e.target}}</strong> ` +
        `| 状态: <strong>${{e.status}}</strong> | 后验权重: <strong>${{(e.weight * 100).toFixed(3)}}%</strong> ` +
        `| 滞后 lag=${{e.lag}} | 体制门控: <strong>${{e.gate}}</strong> ` +
        `| 累计反事实贡献: <strong>${{e.cumulative_credit >= 0 ? "+" : ""}}${{e.cumulative_credit.toFixed(2)}}</strong> ` +
        `| 诞生: v${{e.born_version}} (${{e.born_date}})` +
        (e.falsified_version ? ` | 证伪淘汰: v${{e.falsified_version}} (${{e.falsified_date}})` : "") +
        `<br/>机制说明: ${{e.rationale}}`;
    }};
    el.addEventListener("mouseenter", handler);
    el.addEventListener("click", handler);
  }});
}}

slider.addEventListener("input", () => renderGraph(Number(slider.value)));
showFalsifiedChk.addEventListener("change", () => renderGraph(Number(slider.value)));
document.getElementById("btn-prev").onclick = () => {{ slider.value = Math.max(0, Number(slider.value) - 1); renderGraph(Number(slider.value)); }};
document.getElementById("btn-next").onclick = () => {{ slider.value = Math.min(Number(slider.max), Number(slider.value) + 1); renderGraph(Number(slider.value)); }};

let playTimer = null;
document.getElementById("btn-play").onclick = () => {{
  const btn = document.getElementById("btn-play");
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; btn.textContent = "▶ 自动播放进化"; return; }}
  btn.textContent = "⏸ 暂停播放";
  if (Number(slider.value) >= Number(slider.max)) slider.value = 0;
  playTimer = setInterval(() => {{
    let v = Number(slider.value) + 1;
    if (v > Number(slider.max)) {{ clearInterval(playTimer); playTimer = null; btn.textContent = "▶ 自动播放进化"; return; }}
    slider.value = v;
    renderGraph(v);
  }}, 700);
}};
renderGraph(Number(slider.value));

// --- Helper for multi-line SVG chart ---
function renderLineChart(containerId, dates, lines, vMarkers, yFmt) {{
  const W = 660, H = 280, padL = 52, padR = 16, padT = 16, padB = 30;
  const n = dates.length;
  let ymin = Infinity, ymax = -Infinity;
  lines.forEach(l => l.values.forEach(v => {{ if (v < ymin) ymin = v; if (v > ymax) ymax = v; }}));
  if (ymax - ymin < 1e-6) {{ ymin -= 0.1; ymax += 0.1; }}
  const yPad = (ymax - ymin) * 0.08;
  ymin -= yPad; ymax += yPad;

  const xOf = i => padL + (i / Math.max(n - 1, 1)) * (W - padL - padR);
  const yOf = v => padT + (1 - (v - ymin) / (ymax - ymin)) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  // Gridlines
  for (let g = 0; g <= 4; g++) {{
    const val = ymin + (g / 4) * (ymax - ymin);
    const y = yOf(val);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#26324d" stroke-width="1" />`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" text-anchor="end" fill="#8ea0c0" font-size="10.5">${{yFmt(val)}}</text>`;
  }}
  // Vertical evolution markers
  const dateIdx = {{}};
  dates.forEach((d, i) => dateIdx[d] = i);
  (vMarkers || []).forEach(d => {{
    if (d in dateIdx) {{
      const x = xOf(dateIdx[d]);
      svg += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H - padB}}" stroke="#a855f7" stroke-opacity="0.35" stroke-dasharray="3,3" />`;
    }}
  }});
  // Lines
  lines.forEach(l => {{
    const pts = l.values.map((v, i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{l.color}}" stroke-width="${{l.width || 2}}" stroke-opacity="${{l.opacity || 0.95}}" points="${{pts}}" />`;
  }});
  // X-axis ticks
  [0, Math.floor(n * 0.25), Math.floor(n * 0.5), Math.floor(n * 0.75), n - 1].forEach(i => {{
    if (i >= 0 && i < n) {{
      svg += `<text x="${{xOf(i)}}" y="${{H - 8}}" text-anchor="middle" fill="#8ea0c0" font-size="10.5">${{dates[i]}}</text>`;
    }}
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

renderLineChart(
  "equity-chart",
  DATA.series.dates,
  [
    {{ values: DATA.series.bench_equity, color: "#8ea0c0", width: 1.5, opacity: 0.75 }},
    {{ values: DATA.series.static_equity, color: "#f59e0b", width: 1.8, opacity: 0.9 }},
    {{ values: DATA.series.rsi_equity, color: "#22c55e", width: 2.4, opacity: 1.0 }},
  ],
  DATA.series.evolved_dates,
  v => v.toFixed(2)
);

renderLineChart(
  "surprise-chart",
  DATA.series.dates,
  [
    {{ values: DATA.series.gross, color: "#a855f7", width: 1.5, opacity: 0.65 }},
    {{ values: DATA.series.humility, color: "#38bdf8", width: 1.8, opacity: 0.9 }},
    {{ values: DATA.series.rsi_surprise, color: "#ef4444", width: 2.0, opacity: 0.95 }},
  ],
  DATA.series.evolved_dates,
  v => v.toFixed(2)
);

// --- 4. Evolution Ledger Table ---
const filterSel = document.getElementById("target-filter");
DATA.meta.targets.forEach(t => {{
  const opt = document.createElement("option");
  opt.value = t; opt.textContent = t;
  filterSel.appendChild(opt);
}});

function pillClass(m) {{
  if (m.includes("ADD")) return "pill-add";
  if (m.includes("PRUNE")) return "pill-prune";
  if (m.includes("REPLACE")) return "pill-replace";
  return "pill-split";
}}

function renderTable() {{
  const sel = filterSel.value;
  const tbody = document.getElementById("events-tbody");
  const rows = DATA.events.filter(e => sel === "ALL" || e.target === sel);
  if (!rows.length) {{
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--muted);text-align:center;">暂无符合筛选条件的重构记录</td></tr>`;
    return;
  }}
  tbody.innerHTML = rows.map(e => `
    <tr>
      <td>${{e.date}}</td>
      <td><strong>v${{e.from_version}} → v${{e.to_version}}</strong></td>
      <td><strong>${{e.target}}</strong></td>
      <td><span class="pill ${{pillClass(e.mutation_type)}}">${{e.mutation_type}}</span></td>
      <td>${{e.trigger_surprise.toFixed(3)}}</td>
      <td>${{e.oos_surprise_before.toFixed(3)}} → <strong style="color:var(--emerald)">${{e.oos_surprise_after.toFixed(3)}}</strong></td>
      <td>${{e.oos_sharpe_before.toFixed(2)}} → <strong style="color:var(--cyan)">${{e.oos_sharpe_after.toFixed(2)}}</strong></td>
      <td>${{e.summary}}</td>
    </tr>
  `).join("");
}}
filterSel.addEventListener("change", renderTable);
renderTable();
</script>
</body>
</html>
"""
    out_path = output_dir / "causal_evolution_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
