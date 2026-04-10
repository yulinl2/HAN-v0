"""Interactive HTML Dashboard Generator.

Generates a self-contained HTML file with Plotly charts for visualizing
HAN ICL experiment results. Features:

1. Method comparison bar charts (pass rate, tokens, steps)
2. Per-task heatmap across methods
3. Interactive trajectory viewer (step-by-step replay)
4. Difficulty breakdown
5. Token efficiency scatter plot
6. Orchestrator decision flow (Sankey diagram)
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_dashboard(
    results_path: str,
    trajectory_dirs: dict[str, str] | None = None,
    output_path: str = "results/dashboard.html",
) -> str:
    """Generate an interactive HTML dashboard from experiment results."""
    with open(results_path) as f:
        results = json.load(f)

    # Load trajectories if available
    trajectories: dict[str, dict[str, Any]] = {}
    if trajectory_dirs:
        for method, tdir in trajectory_dirs.items():
            if os.path.isdir(tdir):
                trajectories[method] = {}
                for fname in os.listdir(tdir):
                    if fname.endswith(".json"):
                        with open(os.path.join(tdir, fname)) as f:
                            trajectories[method][fname.replace(".json", "")] = json.load(f)

    html = _build_html(results, trajectories)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(html)

    print(f"Dashboard saved to: {output_path}")
    return output_path


def _build_html(results: dict[str, Any], trajectories: dict[str, dict[str, Any]]) -> str:
    """Build the complete HTML dashboard."""
    methods = results.get("methods", {})
    config = results.get("config", {})

    # Prepare data for JavaScript
    methods_json = json.dumps(methods, default=str)
    trajectories_json = json.dumps(trajectories, default=str)
    config_json = json.dumps(config, default=str)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HAN ICL Experiment Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  :root {{
    --bg: #0d1117; --surface: #161b22; --border: #30363d;
    --text: #c9d1d9; --text-muted: #8b949e; --accent: #58a6ff;
    --green: #3fb950; --red: #f85149; --yellow: #d29922; --purple: #bc8cff;
    --orange: #f0883e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px; line-height: 1.6;
  }}
  .header {{
    text-align: center; padding: 30px 0 20px; border-bottom: 1px solid var(--border); margin-bottom: 30px;
  }}
  .header h1 {{ font-size: 2em; color: var(--accent); margin-bottom: 8px; }}
  .header .subtitle {{ color: var(--text-muted); font-size: 1.1em; }}
  .config-badge {{
    display: inline-block; background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 4px 14px; margin: 4px; font-size: 0.85em; color: var(--text-muted);
  }}
  .config-badge strong {{ color: var(--accent); }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  .grid.full {{ grid-template-columns: 1fr; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 20px; overflow: hidden;
  }}
  .card h2 {{ font-size: 1.2em; color: var(--accent); margin-bottom: 15px; }}
  .chart {{ width: 100%; min-height: 350px; }}
  .chart-wide {{ min-height: 450px; }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 0.9em;
  }}
  th, td {{
    padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--border);
  }}
  th {{ color: var(--accent); font-weight: 600; }}
  .pass {{ color: var(--green); font-weight: 600; }}
  .partial {{ color: var(--yellow); }}
  .fail {{ color: var(--red); }}
  .trajectory-viewer {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 15px; margin-top: 10px; max-height: 500px; overflow-y: auto;
  }}
  .step {{
    border-left: 3px solid var(--border); padding: 8px 12px; margin-bottom: 8px;
    transition: all 0.2s; cursor: pointer; border-radius: 0 4px 4px 0;
  }}
  .step:hover {{ background: rgba(88,166,255,0.08); border-left-color: var(--accent); }}
  .step.active {{ background: rgba(88,166,255,0.12); border-left-color: var(--accent); }}
  .step-header {{ display: flex; justify-content: space-between; align-items: center; }}
  .step-actor {{
    font-weight: 600; padding: 2px 8px; border-radius: 10px; font-size: 0.8em;
  }}
  .actor-orchestrator {{ background: rgba(188,140,255,0.2); color: var(--purple); }}
  .actor-planner {{ background: rgba(88,166,255,0.2); color: var(--accent); }}
  .actor-coder {{ background: rgba(63,185,80,0.2); color: var(--green); }}
  .actor-critic {{ background: rgba(240,136,62,0.2); color: var(--orange); }}
  .actor-tester {{ background: rgba(210,153,34,0.2); color: var(--yellow); }}
  .actor-retriever {{ background: rgba(248,81,73,0.15); color: var(--red); }}
  .step-meta {{ color: var(--text-muted); font-size: 0.8em; }}
  .step-content {{
    margin-top: 6px; font-size: 0.85em; color: var(--text-muted);
    white-space: pre-wrap; max-height: 150px; overflow-y: auto;
  }}
  .step-content.expanded {{ max-height: none; }}
  select, button {{
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.9em;
  }}
  select:hover, button:hover {{ border-color: var(--accent); }}
  .controls {{ display: flex; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; align-items: center; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; }}
  .stat-box {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 12px; text-align: center;
  }}
  .stat-value {{ font-size: 1.5em; font-weight: 700; color: var(--accent); }}
  .stat-label {{ font-size: 0.8em; color: var(--text-muted); }}
</style>
</head>
<body>
<div class="header">
  <h1>HAN ICL Experiment Dashboard</h1>
  <div class="subtitle">Hierarchical Agentic Network — In-Context Learning Results</div>
  <div style="margin-top: 10px;">
    <span class="config-badge"><strong>Model:</strong> {config.get('atom_model', 'N/A')}</span>
    <span class="config-badge"><strong>Tasks:</strong> {config.get('num_tasks', 'N/A')}</span>
    <span class="config-badge"><strong>Max Steps:</strong> {config.get('max_steps', 'N/A')}</span>
    <span class="config-badge"><strong>Token Budget:</strong> {config.get('token_budget', 'N/A'):,}</span>
  </div>
</div>

<div id="stats-overview" class="card" style="margin-bottom: 20px;">
  <h2>Overview</h2>
  <div id="stat-grid" class="stat-grid"></div>
</div>

<div class="grid">
  <div class="card">
    <h2>Success Rate by Method</h2>
    <div id="chart-success" class="chart"></div>
  </div>
  <div class="card">
    <h2>Mean Pass Rate by Difficulty</h2>
    <div id="chart-difficulty" class="chart"></div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Token Efficiency (Pass Rate vs Tokens Used)</h2>
    <div id="chart-efficiency" class="chart"></div>
  </div>
  <div class="card">
    <h2>Steps Distribution</h2>
    <div id="chart-steps" class="chart"></div>
  </div>
</div>

<div class="grid full">
  <div class="card">
    <h2>Per-Task Results Heatmap</h2>
    <div id="chart-heatmap" class="chart chart-wide"></div>
  </div>
</div>

<div class="grid full">
  <div class="card">
    <h2>Interactive Trajectory Viewer</h2>
    <div class="controls">
      <label>Method: <select id="traj-method" onchange="updateTrajectory()"></select></label>
      <label>Task: <select id="traj-task" onchange="updateTrajectory()"></select></label>
      <button onclick="expandAll()">Expand All</button>
      <button onclick="collapseAll()">Collapse All</button>
    </div>
    <div id="traj-stats" class="stat-grid" style="margin-bottom: 15px;"></div>
    <div id="traj-flow-chart" class="chart" style="min-height: 200px;"></div>
    <div id="trajectory-viewer" class="trajectory-viewer">
      <p style="color: var(--text-muted);">Select a method and task to view the trajectory.</p>
    </div>
  </div>
</div>

<script>
const METHODS = {methods_json};
const TRAJECTORIES = {trajectories_json};
const CONFIG = {config_json};

const COLORS = {{
  'han_icl': '#58a6ff',
  'single_pass': '#f85149',
  'fixed_pipeline': '#d29922',
}};
const LABELS = {{
  'han_icl': 'HAN-ICL',
  'single_pass': 'SinglePass',
  'fixed_pipeline': 'FixedPipeline',
}};
const ACTOR_COLORS = {{
  'orchestrator': '#bc8cff', 'planner': '#58a6ff', 'coder': '#3fb950',
  'critic': '#f0883e', 'tester': '#d29922', 'retriever': '#f85149',
  'single_llm': '#8b949e',
}};

const plotLayout = {{
  paper_bgcolor: '#161b22', plot_bgcolor: '#161b22',
  font: {{ color: '#c9d1d9', size: 12 }},
  margin: {{ t: 30, b: 40, l: 50, r: 20 }},
  xaxis: {{ gridcolor: '#30363d' }}, yaxis: {{ gridcolor: '#30363d' }},
}};

// --- Overview Stats ---
function renderOverview() {{
  const grid = document.getElementById('stat-grid');
  const hanData = METHODS['han_icl'];
  if (!hanData) return;
  const stats = [
    {{ label: 'HAN Success Rate', value: (hanData.success_rate * 100).toFixed(0) + '%', color: hanData.success_rate >= 0.7 ? '#3fb950' : '#d29922' }},
    {{ label: 'Mean Pass Rate', value: (hanData.mean_pass_rate * 100).toFixed(1) + '%', color: '#58a6ff' }},
    {{ label: 'Total Tasks', value: hanData.total_tasks, color: '#bc8cff' }},
    {{ label: 'Avg Tokens/Task', value: Math.round(hanData.mean_tokens).toLocaleString(), color: '#d29922' }},
    {{ label: 'Avg Steps/Task', value: hanData.mean_steps.toFixed(1), color: '#f0883e' }},
    {{ label: 'Total Tokens', value: hanData.total_tokens.toLocaleString(), color: '#8b949e' }},
  ];
  grid.innerHTML = stats.map(s => `
    <div class="stat-box">
      <div class="stat-value" style="color:${{s.color}}">${{s.value}}</div>
      <div class="stat-label">${{s.label}}</div>
    </div>
  `).join('');
}}

// --- Success Rate Chart ---
function renderSuccessChart() {{
  const names = [], rates = [], colors = [];
  for (const [method, data] of Object.entries(METHODS)) {{
    names.push(LABELS[method] || method);
    rates.push(data.success_rate * 100);
    colors.push(COLORS[method] || '#8b949e');
  }}
  Plotly.newPlot('chart-success', [{{
    x: names, y: rates, type: 'bar', marker: {{ color: colors }},
    text: rates.map(r => r.toFixed(0) + '%'), textposition: 'outside',
  }}], {{ ...plotLayout, yaxis: {{ ...plotLayout.yaxis, title: 'Success Rate (%)', range: [0, 110] }} }},
  {{ responsive: true }});
}}

// --- Difficulty Chart ---
function renderDifficultyChart() {{
  const difficulties = ['easy', 'medium', 'hard', 'challenge'];
  const traces = [];
  for (const [method, data] of Object.entries(METHODS)) {{
    const rates = difficulties.map(d => {{
      const bd = data.by_difficulty?.[d];
      return bd ? bd.mean_pass_rate * 100 : 0;
    }});
    traces.push({{
      x: difficulties, y: rates, name: LABELS[method] || method,
      type: 'bar', marker: {{ color: COLORS[method] || '#8b949e' }},
    }});
  }}
  Plotly.newPlot('chart-difficulty', traces,
    {{ ...plotLayout, barmode: 'group', yaxis: {{ ...plotLayout.yaxis, title: 'Mean Pass Rate (%)', range: [0, 110] }} }},
    {{ responsive: true }});
}}

// --- Efficiency Scatter ---
function renderEfficiencyChart() {{
  const traces = [];
  for (const [method, data] of Object.entries(METHODS)) {{
    const tasks = data.per_task || [];
    traces.push({{
      x: tasks.map(t => t.total_tokens),
      y: tasks.map(t => t.pass_rate * 100),
      text: tasks.map(t => t.task_id),
      mode: 'markers+text', textposition: 'top center',
      name: LABELS[method] || method,
      marker: {{ color: COLORS[method] || '#8b949e', size: 10 }},
      textfont: {{ size: 9 }},
    }});
  }}
  Plotly.newPlot('chart-efficiency', traces,
    {{ ...plotLayout, xaxis: {{ ...plotLayout.xaxis, title: 'Tokens Used' }}, yaxis: {{ ...plotLayout.yaxis, title: 'Pass Rate (%)', range: [-5, 110] }} }},
    {{ responsive: true }});
}}

// --- Steps Chart ---
function renderStepsChart() {{
  const traces = [];
  for (const [method, data] of Object.entries(METHODS)) {{
    const tasks = data.per_task || [];
    traces.push({{
      y: tasks.map(t => t.task_id),
      x: tasks.map(t => t.num_steps),
      name: LABELS[method] || method,
      type: 'bar', orientation: 'h',
      marker: {{ color: COLORS[method] || '#8b949e' }},
    }});
  }}
  Plotly.newPlot('chart-steps', traces,
    {{ ...plotLayout, barmode: 'group', xaxis: {{ ...plotLayout.xaxis, title: 'Steps' }},
       margin: {{ ...plotLayout.margin, l: 150 }} }},
    {{ responsive: true }});
}}

// --- Heatmap ---
function renderHeatmap() {{
  const methodNames = Object.keys(METHODS);
  const taskIds = (METHODS[methodNames[0]]?.per_task || []).map(t => t.task_id);
  const z = methodNames.map(m => {{
    const tasks = METHODS[m]?.per_task || [];
    return taskIds.map(tid => {{
      const t = tasks.find(x => x.task_id === tid);
      return t ? t.pass_rate * 100 : 0;
    }});
  }});
  Plotly.newPlot('chart-heatmap', [{{
    z: z, x: taskIds, y: methodNames.map(m => LABELS[m] || m),
    type: 'heatmap',
    colorscale: [[0,'#f85149'],[0.5,'#d29922'],[1,'#3fb950']],
    text: z.map(row => row.map(v => v.toFixed(0) + '%')),
    texttemplate: '%{{text}}', showscale: true,
    colorbar: {{ title: 'Pass %', titlefont: {{ color: '#c9d1d9' }}, tickfont: {{ color: '#c9d1d9' }} }},
  }}], {{
    ...plotLayout,
    margin: {{ ...plotLayout.margin, b: 120, l: 120 }},
    xaxis: {{ ...plotLayout.xaxis, tickangle: -45 }},
  }}, {{ responsive: true }});
}}

// --- Trajectory Viewer ---
function populateTrajectorySelectors() {{
  const methodSel = document.getElementById('traj-method');
  const taskSel = document.getElementById('traj-task');
  for (const method of Object.keys(TRAJECTORIES)) {{
    const opt = document.createElement('option');
    opt.value = method; opt.text = LABELS[method] || method;
    methodSel.add(opt);
  }}
  // Also add a placeholder if no trajectories
  if (Object.keys(TRAJECTORIES).length === 0) {{
    methodSel.innerHTML = '<option>No trajectories loaded</option>';
  }}
  updateTaskSelector();
}}

function updateTaskSelector() {{
  const method = document.getElementById('traj-method').value;
  const taskSel = document.getElementById('traj-task');
  taskSel.innerHTML = '';
  const tasks = TRAJECTORIES[method] || {{}};
  for (const taskId of Object.keys(tasks)) {{
    const opt = document.createElement('option');
    opt.value = taskId; opt.text = taskId;
    taskSel.add(opt);
  }}
  updateTrajectory();
}}

document.getElementById('traj-method')?.addEventListener('change', updateTaskSelector);

function updateTrajectory() {{
  const method = document.getElementById('traj-method').value;
  const taskId = document.getElementById('traj-task').value;
  const traj = TRAJECTORIES[method]?.[taskId];
  const viewer = document.getElementById('trajectory-viewer');
  const statsDiv = document.getElementById('traj-stats');
  const flowChart = document.getElementById('traj-flow-chart');

  if (!traj) {{
    viewer.innerHTML = '<p style="color: var(--text-muted);">No trajectory available.</p>';
    statsDiv.innerHTML = '';
    return;
  }}

  // Stats
  statsDiv.innerHTML = `
    <div class="stat-box"><div class="stat-value" style="color:${{traj.final_pass_rate >= 1 ? '#3fb950' : '#d29922'}}">${{(traj.final_pass_rate*100).toFixed(0)}}%</div><div class="stat-label">Pass Rate</div></div>
    <div class="stat-box"><div class="stat-value" style="color:#bc8cff">${{traj.num_steps}}</div><div class="stat-label">Steps</div></div>
    <div class="stat-box"><div class="stat-value" style="color:#d29922">${{(traj.total_tokens || 0).toLocaleString()}}</div><div class="stat-label">Tokens</div></div>
    <div class="stat-box"><div class="stat-value" style="color:#58a6ff">${{traj.outcome || 'N/A'}}</div><div class="stat-label">Outcome</div></div>
  `;

  // Steps
  const steps = traj.steps || [];
  viewer.innerHTML = steps.map((s, i) => {{
    const actorClass = 'actor-' + (s.actor || 'unknown');
    const tokens = (s.prompt_tokens || 0) + (s.completion_tokens || 0);
    let passRateHtml = '';
    if (s.test_pass_rate !== null && s.test_pass_rate !== undefined) {{
      const cls = s.test_pass_rate >= 1 ? 'pass' : s.test_pass_rate > 0 ? 'partial' : 'fail';
      passRateHtml = `<span class="${{cls}}">${{(s.test_pass_rate*100).toFixed(0)}}%</span>`;
    }}
    return `
      <div class="step" onclick="toggleStep(this)">
        <div class="step-header">
          <span><span class="step-actor ${{actorClass}}">${{s.actor}}</span> Step ${{s.step}}</span>
          <span class="step-meta">${{tokens}} tok | ${{(s.wall_ms||0).toFixed(0)}}ms ${{passRateHtml}}</span>
        </div>
        <div class="step-content">${{escapeHtml((s.output_summary || s.input_summary || '').substring(0, 800))}}</div>
      </div>
    `;
  }}).join('');

  // Flow chart: actor sequence
  renderFlowChart(steps, flowChart);
}}

function renderFlowChart(steps, container) {{
  if (!steps.length) return;
  const actors = steps.map(s => s.actor);
  const actorSet = [...new Set(actors)];

  // Build a timeline
  const x = steps.map((_, i) => i);
  const y = steps.map(s => actorSet.indexOf(s.actor));
  const colors = steps.map(s => ACTOR_COLORS[s.actor] || '#8b949e');
  const texts = steps.map(s => {{
    if (s.test_pass_rate !== null && s.test_pass_rate !== undefined)
      return (s.test_pass_rate * 100).toFixed(0) + '%';
    return s.action_type || '';
  }});

  // Line connecting steps
  const trace1 = {{
    x: x, y: y, mode: 'lines',
    line: {{ color: '#30363d', width: 1 }}, showlegend: false,
  }};
  // Points for each step
  const trace2 = {{
    x: x, y: y, mode: 'markers+text', text: texts,
    textposition: 'top center', textfont: {{ size: 9, color: '#c9d1d9' }},
    marker: {{ color: colors, size: 14, line: {{ color: '#0d1117', width: 2 }} }},
    showlegend: false,
  }};

  Plotly.newPlot(container, [trace1, trace2], {{
    ...plotLayout, height: 200,
    yaxis: {{ ...plotLayout.yaxis, tickvals: actorSet.map((_, i) => i), ticktext: actorSet, fixedrange: true }},
    xaxis: {{ ...plotLayout.xaxis, title: 'Step', fixedrange: true }},
    margin: {{ t: 20, b: 40, l: 90, r: 20 }},
  }}, {{ responsive: true, staticPlot: false }});
}}

function toggleStep(el) {{
  const content = el.querySelector('.step-content');
  content.classList.toggle('expanded');
  el.classList.toggle('active');
}}
function expandAll() {{
  document.querySelectorAll('.step-content').forEach(c => c.classList.add('expanded'));
  document.querySelectorAll('.step').forEach(s => s.classList.add('active'));
}}
function collapseAll() {{
  document.querySelectorAll('.step-content').forEach(c => c.classList.remove('expanded'));
  document.querySelectorAll('.step').forEach(s => s.classList.remove('active'));
}}
function escapeHtml(text) {{
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}}

// --- Init ---
renderOverview();
renderSuccessChart();
renderDifficultyChart();
renderEfficiencyChart();
renderStepsChart();
renderHeatmap();
populateTrajectorySelectors();
</script>
</body>
</html>"""


def find_latest_results(results_dir: str = "results") -> tuple[str, dict[str, str]] | None:
    """Find the most recent experiment results."""
    if not os.path.isdir(results_dir):
        return None

    runs = sorted(
        [d for d in os.listdir(results_dir) if d.startswith("run_") and os.path.isdir(os.path.join(results_dir, d))],
        reverse=True,
    )
    if not runs:
        return None

    run_dir = os.path.join(results_dir, runs[0])
    results_path = os.path.join(run_dir, "results.json")
    if not os.path.exists(results_path):
        return None

    traj_dirs = {}
    for entry in os.listdir(run_dir):
        if entry.startswith("trajectories_"):
            method = entry.replace("trajectories_", "")
            traj_dirs[method] = os.path.join(run_dir, entry)

    return results_path, traj_dirs


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate HAN ICL Dashboard")
    parser.add_argument("--results", default=None, help="Path to results.json")
    parser.add_argument("--output", default="results/dashboard.html")
    parser.add_argument("--results-dir", default="results", help="Auto-find latest results")
    args = parser.parse_args()

    if args.results:
        results_path = args.results
        traj_dirs = {}
        # Try to find trajectory dirs near the results file
        run_dir = os.path.dirname(results_path)
        for entry in os.listdir(run_dir):
            if entry.startswith("trajectories_"):
                method = entry.replace("trajectories_", "")
                traj_dirs[method] = os.path.join(run_dir, entry)
    else:
        found = find_latest_results(args.results_dir)
        if not found:
            print("No experiment results found. Run an experiment first.")
            sys.exit(1)
        results_path, traj_dirs = found

    generate_dashboard(results_path, traj_dirs, args.output)


if __name__ == "__main__":
    main()
