/**
 * Interactive System Architecture & Algorithm Execution Pipeline Controller
 */

const ARCH_MODULES = [
  { key: 'traffic_gen', layer: 'Simulation', title: '1. Traffic Generator', files: 'simulator/traffic_generator.py', purpose: 'Generates deterministic/reproducible demand rates for normal, surge, hotspot (12×60 Mbps), bursty, and distributed flows.', inputs: 'Flow specs, tick index, RNG seed', outputs: 'Per-flow Mbps demand vector', tech: 'NumPy / Python TrafficGenerator' },
  { key: 'simulator', layer: 'Simulation', title: '2. Network Simulator', files: 'simulator/network.py, topology.py', purpose: 'Maintains NetworkX graph, router positions, finite 10 Mbit link queues, bit conservation, and base latencies.', inputs: 'Topology edits, link failures, flow loads', outputs: 'Queue occupancy, transmitted/dropped Mbps, effective latency', tech: 'NetworkX + Finite Queue Physics' },
  { key: 'telemetry', layer: 'Simulation', title: '3. Telemetry Collector', files: 'simulator/event_engine.py', purpose: 'Collects rolling 20-tick link utilization histories and structural edge betweenness centrality.', inputs: 'Per-tick link loads & active graph', outputs: 'U_t history deque, normalized centrality C', tech: 'NetworkX edge_betweenness_centrality' },
  { key: 'features', layer: 'ML Pipeline', title: '4. Feature Engineering', files: 'ml/data_preprocessing.py', purpose: 'Extracts leakage-free lag and rolling statistical features from observed historical utilization.', inputs: 'Past link utilization window', outputs: '8-D feature vector [U, lag1, lag2, mean3, mean5, std5, slope, sin(t)]', tech: 'Chronological Time-Series Windowing' },
  { key: 'ml_engine', layer: 'ML Pipeline', title: '5. ML Traffic Predictor', files: 'ml/traffic_prediction.py, train_model.py', purpose: 'Forecasts next-step link utilization Û using trained Random Forest / Linear Regression / EMA / SMA.', inputs: '8-D feature vector', outputs: 'Predicted future utilization Û ∈ [0, 1]', tech: 'Scikit-learn + Joblib models' },
  { key: 'potential', layer: 'Optimization', title: '6. Dynamic Potential Engine', files: 'algorithms/potential.py', purpose: 'Combines U, Û, C, and burst slope B with adaptive weights [α, β, γ, δ] into scalar congestion potential φ.', inputs: 'U, Û, C, B & active weights', outputs: 'φ(u,v) and strictly positive edge cost w_GPAR', tech: 'Linear Potential + Positivity Guard' },
  { key: 'router', layer: 'Routing Engine', title: '7. Routing Engine', files: 'algorithms/gpar.py, dijkstra.py, bellman_ford.py', purpose: 'Selects minimum-cost path avoiding failed links, with deterministic equal-cost tie-breaking and hysteresis.', inputs: 'Weighted NetworkX graph + flow pairs', outputs: 'Loop-free path per flow', tech: 'Potential-Weighted Dijkstra & Baselines' },
  { key: 'forwarding', layer: 'Simulation', title: '8. Forwarding & Queues', files: 'simulator/network.py', purpose: 'Aggregates routed flow demands onto traversed links, advances FIFO queues, and drops overflow bits cleanly.', inputs: 'Flow paths & offered Mbps', outputs: 'Delivered throughput & conserved loss ratios', tech: 'FIFO Tail-Drop Queue Model' },
  { key: 'metrics', layer: 'Evaluation', title: '9. Metrics Engine', files: 'simulator/metrics.py', purpose: 'Computes latency, P95 latency, conservation-consistent loss, Jain fairness, congestion ratio, and Objective L.', inputs: 'Link states & flow deliveries', outputs: 'Step & session summary KPIs', tech: 'NumPy & Jain Fairness Formula' },
  { key: 'gradient', layer: 'Optimization', title: '10. Online Gradient Optimizer', files: 'algorithms/gradient_optimizer.py', purpose: 'Adapts α, β, γ, δ weights after observing L and enforces w_i ∈ [0.05, 0.70], Σw_i = 1 via exact bisection simplex projection.', inputs: 'Observed latency, loss, congestion, fairness', outputs: 'Updated bounded weights + loss delta', tech: 'Surrogate Sensitivity + SPSA + Simplex Projection' },
  { key: 'api', layer: 'Platform', title: '11. Flask REST API', files: 'backend/routes.py, simulation_manager.py, live_lab.py', purpose: 'Exposes synchronized 4-way stepping, AI ON/OFF switches, ablation, queues, and twin endpoints.', inputs: 'JSON HTTP requests', outputs: 'Live simulation telemetry JSON', tech: 'Flask Blueprint REST + SSE' },
  { key: 'db', layer: 'Platform', title: '12. SQLite Database', files: 'backend/database.py, research_db.py', purpose: 'Persists single sessions, Live Lab 4-way runs, ablation trials, decision logs, and Digital Twin validations.', inputs: 'Buffered run metrics & events', outputs: 'Historical tables & CSV bundles', tech: 'SQLite3 + Schema Migrations' },
  { key: 'twin', layer: 'Intelligence', title: '13. Digital Twin Engine', files: 'backend/digital_twin.py', purpose: 'Deep-clones engine state for multi-horizon recursive rollouts, What-If testing, and forecast accuracy tracking.', inputs: 'Engine snapshot + horizon ticks', outputs: 'Congestion warnings & candidate route ranking', tech: 'Isolated State Cloning + Recursive Prediction' },
  { key: 'frontend', layer: 'Platform', title: '14. Interactive Dashboard', files: 'frontend/templates/*, frontend/static/js/*', purpose: 'Renders NOC cockpit, topology designer, 2×2 Live Lab, Queue Inspector, Twin, and Architecture pages.', inputs: 'REST telemetry JSON', outputs: 'Canvas graphs & Chart.js series', tech: 'HTML5 Canvas + Bootstrap 5 + Chart.js' },
];

const PIPELINE_STEPS = [
  '1. Demand & State Snapshot: TrafficGenerator produces step demands across active flows on the live topology.',
  '2. Utilization History: Each active Link exposes its rolling 20-tick utilization deque (strictly past values, zero future leakage).',
  '3. Feature Extraction: Data preprocessing builds the 8-D feature vector [u, lag1, lag2, mean3, mean5, std5, slope, sin(t)].',
  '4. ML Prediction: Random Forest / selected predictor infers next-step utilization Û ∈ [0, 1] per link.',
  '5. Dynamic Potential φ: PotentialCalculator evaluates φ = αU + βÛ + γC + δB over enabled AI components.',
  '6. Positive Edge Cost: Computes w_GPAR(u,v) = base_latency(u,v) × (1 + 4φ(u,v)), excluding failed links.',
  '7. Route Selection: Potential-weighted Dijkstra selects loop-free minimum cumulative cost path (with hysteresis check).',
  '8. Traffic Forwarding: Routed flow Mbps demands are accumulated onto traversed link objects.',
  '9. Finite Queue Physics: Links advance 10 Mbit FIFO buffers, compute queueing delay, transmit capacity, and drop overflow.',
  '10. Network Metrics: MetricsCollector aggregates Avg Latency, P95, Throughput, Congestion Ratio, Jain Fairness, Objective L.',
  '11. Weight Adaptation: OnlineGradientOptimizer updates α, β, γ, δ using Surrogate Sensitivity + SPSA and projects onto [0.05, 0.70] simplex.',
  '12. Next-Tick Feedback: Updated queue state, utilization, and adapted weights feed into tick t+1 and Digital Twin validation.'
];

const ArchitectureController = {
  pipeIdx: 0,
  pipeTimer: null,

  async init() {
    this.renderModules();
    this.selectModule(ARCH_MODULES[0]);
    this.renderPipeline();

    document.getElementById('btnArchRefresh')?.addEventListener('click', () => this.fetchTelemetry());
    document.getElementById('archSourceSelect')?.addEventListener('change', () => this.fetchTelemetry());
    document.getElementById('archLinkSelect')?.addEventListener('change', () => this.fetchTelemetry());

    document.getElementById('btnPipePlay')?.addEventListener('click', () => this.playPipeline());
    document.getElementById('btnPipePause')?.addEventListener('click', () => this.pausePipeline());
    document.getElementById('btnPipeNext')?.addEventListener('click', () => { this.pausePipeline(); this.pipeIdx = (this.pipeIdx + 1) % PIPELINE_STEPS.length; this.renderPipeline(); });
    document.getElementById('btnPipePrev')?.addEventListener('click', () => { this.pausePipeline(); this.pipeIdx = (this.pipeIdx - 1 + PIPELINE_STEPS.length) % PIPELINE_STEPS.length; this.renderPipeline(); });
    document.getElementById('btnPipeReset')?.addEventListener('click', () => { this.pausePipeline(); this.pipeIdx = 0; this.renderPipeline(); });

    await this.fetchTelemetry();
  },

  renderModules() {
    const grid = document.getElementById('archComponentsGrid');
    if (!grid) return;
    grid.innerHTML = ARCH_MODULES.map((m, i) => `
      <div class="col-6 col-md-4 col-xl-3">
        <div class="arch-node-card h-100" data-mod-idx="${i}">
          <div class="text-cyan font-monospace mb-1" style="font-size:0.68rem;">${m.layer.toUpperCase()}</div>
          <div class="fw-bold text-white">${m.title}</div>
        </div>
      </div>
    `).join('');
    grid.querySelectorAll('.arch-node-card').forEach(el => {
      el.addEventListener('click', () => {
        grid.querySelectorAll('.arch-node-card').forEach(c => c.classList.remove('active'));
        el.classList.add('active');
        this.selectModule(ARCH_MODULES[parseInt(el.dataset.modIdx, 10)]);
      });
    });
  },

  selectModule(m) {
    const box = document.getElementById('archComponentDetail');
    if (!box) return;
    box.innerHTML = `
      <span class="badge bg-info text-dark font-monospace mb-2">${m.layer}</span>
      <h6 class="text-white fw-bold">${m.title}</h6>
      <p class="text-light">${m.purpose}</p>
      <div class="mb-1"><strong class="text-cyan">Inputs:</strong> ${m.inputs}</div>
      <div class="mb-1"><strong class="text-success">Outputs:</strong> ${m.outputs}</div>
      <div class="mb-1"><strong class="text-warning">Algorithm / Tech:</strong> ${m.tech}</div>
      <div class="mt-2 p-2 rounded bg-dark border border-secondary font-monospace text-info">${m.files}</div>
    `;
  },

  renderPipeline() {
    const container = document.getElementById('archPipelineStages');
    const exp = document.getElementById('archPipelineExplain');
    if (!container) return;
    container.innerHTML = PIPELINE_STEPS.map((txt, idx) => {
      const cls = idx === this.pipeIdx ? 'stage-active' : (idx < this.pipeIdx ? 'stage-done' : '');
      const shortTitle = txt.split(':')[0];
      return `<div class="col-6 col-md-4 col-lg-2"><div class="pipeline-stage-pill h-100 ${cls}">${shortTitle}</div></div>`;
    }).join('');
    if (exp) exp.innerHTML = `<strong class="text-cyan">Active Stage:</strong> ${PIPELINE_STEPS[this.pipeIdx]}`;
  },

  playPipeline() {
    this.pausePipeline();
    this.pipeTimer = setInterval(() => {
      this.pipeIdx = (this.pipeIdx + 1) % PIPELINE_STEPS.length;
      this.renderPipeline();
    }, 1200);
  },

  pausePipeline() {
    if (this.pipeTimer) clearInterval(this.pipeTimer);
    this.pipeTimer = null;
  },

  async fetchTelemetry() {
    const src = document.getElementById('archSourceSelect').value;
    const lid = document.getElementById('archLinkSelect').value;
    const params = new URLSearchParams({ source: src });
    if (lid) params.set('link_id', lid);
    const res = await fetch('/api/architecture/telemetry?' + params.toString());
    const data = await res.json();
    if (data.status !== 'success') return;

    const sel = document.getElementById('archLinkSelect');
    if (sel && Array.isArray(data.available_links)) {
      const cur = data.phi_breakdown?.link_id || sel.value;
      sel.innerHTML = data.available_links.map(l => `<option value="${l}" ${l === cur ? 'selected' : ''}>${l}</option>`).join('');
    }

    const feats = data.features || {};
    const fBox = document.getElementById('archMlFeaturesBox');
    if (fBox) {
      fBox.innerHTML = Object.entries(feats).map(([k, v]) => `
        <div class="d-flex justify-content-between py-1 border-bottom border-secondary">
          <span class="text-muted">${k}</span>
          <strong class="text-cyan">${v}</strong>
        </div>
      `).join('');
    }

    const p = data.phi_breakdown || {};
    document.getElementById('archFormulaText').innerText = data.effective_formula || 'φ(u,v) = αU + βÛ + γC + δB';
    document.getElementById('archWeightCostText').innerText =
      `Link ${p.link_id || '--'}: w_GPAR = ${p.base_latency_ms || 0}·(1 + 4·${p.phi || 0}) = ${p.edge_cost_w_gpar || 0}`;

    GPARCharts.createBarChart('archPhiContribChart', ['α·U', 'β·Û', 'γ·C', 'δ·B', 'Total φ'], [{
      label: 'Potential Contribution',
      data: [p.alpha_U || 0, p.beta_U_hat || 0, p.gamma_C || 0, p.delta_B || 0, p.phi || 0],
      backgroundColor: ['#38bdf8', '#f59e0b', '#a855f7', '#ef4444', '#10b981']
    }], { yTitle: 'Term Value' });

    const g = data.gradient || {};
    const w = data.weights || {};
    const d = g.weight_deltas || {};
    const gBox = document.getElementById('archGradientBox');
    if (gBox) {
      gBox.innerHTML = `
        <div class="mb-2">Method: <strong class="text-white">${g.method}</strong></div>
        <div class="mb-1">Current Loss: <strong class="text-cyan">${(g.current_loss || 0).toFixed(4)}</strong> (Prev: ${(g.prev_loss || 0).toFixed(4)})</div>
        <div class="mb-2">Learning Rate η: <strong class="text-warning">${g.learning_rate}</strong> | Bounds: [0.05, 0.70]</div>
        <table class="table-noc small">
          <thead><tr><th>Weight</th><th>Value</th><th>Last Δ</th></tr></thead>
          <tbody>
            <tr><td>α (U)</td><td>${(w.alpha || 0).toFixed(4)}</td><td>${(d.alpha || 0).toFixed(4)}</td></tr>
            <tr><td>β (Û)</td><td>${(w.beta || 0).toFixed(4)}</td><td>${(d.beta || 0).toFixed(4)}</td></tr>
            <tr><td>γ (C)</td><td>${(w.gamma || 0).toFixed(4)}</td><td>${(d.gamma || 0).toFixed(4)}</td></tr>
            <tr><td>δ (B)</td><td>${(w.delta || 0).toFixed(4)}</td><td>${(d.delta || 0).toFixed(4)}</td></tr>
          </tbody>
        </table>
      `;
    }
  }
};

document.addEventListener('DOMContentLoaded', () => ArchitectureController.init());
