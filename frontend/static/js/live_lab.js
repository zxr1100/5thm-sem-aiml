/**
 * GPAR NET-AI Live Routing Lab Controller
 * Coordinates 4 independent synchronized NetworkVisualizer instances, Queue Comparison,
 * Explainable AI Feed, Controlled AI ON/OFF + Ablation experiments,
 * Synchronized 8-chart telemetry, and the 9-Stage Live Demonstration sequence.
 */

const ALGO_LIST = ['dijkstra', 'bellman_ford', 'gpar_prediction', 'gpar_gradient'];
const ALGO_META = {
  dijkstra: { label: 'Dijkstra', color: '#94a3b8' },
  bellman_ford: { label: 'Bellman-Ford', color: '#64748b' },
  gpar_prediction: { label: 'GPAR-Prediction', color: '#38bdf8' },
  gpar_gradient: { label: 'GPAR-Gradient', color: '#10b981' },
};

const DEMO_STAGES = [
  {
    title: 'Stage 1 — Normal Network Baseline',
    note: 'Initializing the 8-router GPAR Demo Network (100 Mbps low-latency core path R1-R2-R3 vs 160 Mbps bypasses via R4/R5) under balanced baseline traffic.',
    run: async (ctrl) => {
      await ctrl.resetLab('gpar_demo', 'normal', 'normal', 100);
      await ctrl.stepTicks(6);
    }
  },
  {
    title: 'Stage 2 — Synchronized Traffic Surge',
    note: 'Escalating offered load identically across all 4 engines into Heavy congestion territory. Watch core queues rise while static shortest paths remain pinned on R1-R2-R3.',
    run: async (ctrl) => {
      await ctrl.postJson('/api/live_lab/traffic/configure', { scenario: 'bursty', intensity: 'heavy' });
      await ctrl.stepTicks(8);
    }
  },
  {
    title: 'Stage 3 — Predictive Intelligence & GPAR Rerouting',
    note: 'GPAR predicts core utilization surge (Û) and dynamically shifts flows onto spare capacity bypasses (magenta dashed = previous route, yellow = active route).',
    run: async (ctrl) => {
      await ctrl.stepTicks(8);
    }
  },
  {
    title: 'Stage 4 — Four-Algorithm Queue Comparison',
    note: 'Inspecting core bottleneck link queues side-by-side: observe buffer occupancy, drops, and queueing delay across Dijkstra, Bellman-Ford, GPAR-Prediction, and GPAR-Gradient.',
    run: async (ctrl) => {
      await ctrl.refreshQueues('L_R1_R2');
      document.getElementById('labQueueFourWayGrid')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  },
  {
    title: 'Stage 5 — Controlled AI ON vs AI OFF Experiment',
    note: 'Running an isolated identical-trace experiment comparing static base-latency routing (AI OFF) against adaptive ML predictive routing (AI ON).',
    run: async (ctrl) => {
      await ctrl.runAiOnOffExperiment();
    }
  },
  {
    title: 'Stage 6 — Predictive Network Digital Twin Verification',
    note: 'Capturing a cloned Digital Twin snapshot (via /api/digital_twin/forecast) and forecasting 10 ticks ahead without mutating live traffic.',
    run: async (ctrl) => {
      const res = await fetch('/api/digital_twin/forecast', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: 'live_lab', horizon_ticks: 10 })
      });
      const data = await res.json();
      const warnings = data.forecast?.warning_cards?.length || 0;
      const box = document.getElementById('labWhyRouteBox');
      if (box && data.forecast) {
        box.innerHTML = `<div class="p-2 border border-info rounded bg-dark">
          <div class="text-info fw-bold mb-1">Digital Twin 10-Tick Forecast Ready</div>
          <div>Horizon: +10 ticks (+1.0s) &bull; Warnings: <strong class="text-warning">${warnings}</strong></div>
          <div>Forecasted Twin Latency: <strong>${(data.forecast.twin?.metrics?.avg_latency_ms || 0).toFixed(2)} ms</strong> &bull;
          Twin Loss: <strong>${(data.forecast.twin?.metrics?.packet_loss_pct || 0).toFixed(2)}%</strong></div>
          <a href="/digital-twin" class="btn btn-sm btn-outline-info mt-2">Inspect Full Digital Twin →</a>
        </div>`;
      }
    }
  },
  {
    title: 'Stage 7 — Simultaneous Link Failure Injection',
    note: 'Failing bottleneck link L_R1_R2 simultaneously across all 4 networks and monitoring automatic rerouting and loss recovery.',
    run: async (ctrl) => {
      await ctrl.postJson('/api/live_lab/event/fail_link', { link_id: 'L_R1_R2' });
      await ctrl.stepTicks(6);
    }
  },
  {
    title: 'Stage 8 — Network Link Recovery',
    note: 'Restoring the failed link across all 4 engines and letting online gradient weights stabilize.',
    run: async (ctrl) => {
      await ctrl.postJson('/api/live_lab/event/restore', {});
      await ctrl.stepTicks(6);
    }
  },
  {
    title: 'Stage 9 — Final Measured Ranking & Objective Evaluation',
    note: 'Simulation complete! Review the honest measured ranking under shared trace conditions using Objective L.',
    run: async (ctrl) => {
      document.getElementById('labComparisonTableBody')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }
];

const LiveLabController = {
  visualizers: {},
  isPlaying: false,
  playTimer: null,
  zoomLevel: 1.0,
  lastState: null,
  selectedQueueLink: null,
  prevFlowPaths: {},
  demoActive: false,
  demoPaused: false,
  demoStageIdx: 0,
  demoTimer: null,

  async init() {
    ALGO_LIST.forEach(algo => {
      this.visualizers[algo] = new NetworkVisualizer(`canvas-${algo}`, `tip-${algo}`, {
        instanceId: algo,
        emitWindowEvents: false,
        readOnly: true,
        onSelect: (type, obj) => {
          if (type === 'link' && obj?.id) {
            this.refreshQueues(obj.id);
          }
        }
      });
    });

    this.bindControls();
    const res = await fetch('/api/live_lab/state');
    const state = await res.json();
    this.renderState(state);
    await this.refreshQueues();
  },

  bindControls() {
    document.getElementById('btnLabPlayPause')?.addEventListener('click', () => {
      this.isPlaying ? this.pause() : this.play();
    });
    document.getElementById('btnLabStep')?.addEventListener('click', async () => {
      this.pause();
      await this.stepTicks(1);
    });
    document.getElementById('btnLabReset')?.addEventListener('click', async () => {
      this.pause();
      const topo = document.getElementById('labTopologySelect').value;
      const scen = document.getElementById('labScenarioSelect').value;
      const inten = document.getElementById('labIntensitySelect').value;
      const dur = parseInt(document.getElementById('labDurationSelect').value, 10);
      await this.resetLab(topo, scen, inten, dur);
    });

    document.getElementById('labTopologySelect')?.addEventListener('change', async (e) => {
      this.pause();
      await this.resetLab(
        e.target.value,
        document.getElementById('labScenarioSelect').value,
        document.getElementById('labIntensitySelect').value,
        parseInt(document.getElementById('labDurationSelect').value, 10)
      );
    });

    document.getElementById('labScenarioSelect')?.addEventListener('change', async (e) => {
      if (this.lastState?.completed) {
        this.pause();
        await this.resetLab(
          document.getElementById('labTopologySelect').value,
          e.target.value,
          document.getElementById('labIntensitySelect').value,
          parseInt(document.getElementById('labDurationSelect').value, 10)
        );
      } else {
        await this.postJson('/api/live_lab/traffic/configure', {
          scenario: e.target.value,
          intensity: document.getElementById('labIntensitySelect').value
        });
      }
    });

    document.getElementById('labIntensitySelect')?.addEventListener('change', async (e) => {
      if (this.lastState?.completed) {
        this.pause();
        await this.resetLab(
          document.getElementById('labTopologySelect').value,
          document.getElementById('labScenarioSelect').value,
          e.target.value,
          parseInt(document.getElementById('labDurationSelect').value, 10)
        );
      } else {
        await this.postJson('/api/live_lab/traffic/intensity', { intensity: e.target.value });
      }
    });

    document.getElementById('labDurationSelect')?.addEventListener('change', async (e) => {
      await this.postJson('/api/live_lab/set_duration', { max_steps: parseInt(e.target.value, 10) });
    });

    document.getElementById('labSpeedSlider')?.addEventListener('input', () => {
      if (this.isPlaying) { this.pause(); this.play(); }
    });

    // Shared Events
    document.getElementById('btnEvtSurge')?.addEventListener('click', () => {
      this.postJson('/api/live_lab/traffic/configure', { scenario: 'surge', intensity: 'congestion' });
    });
    document.getElementById('btnEvtFailLink')?.addEventListener('click', () => {
      const lid = document.getElementById('labEventLinkSelect').value;
      if (lid) this.postJson('/api/live_lab/event/fail_link', { link_id: lid });
    });
    document.getElementById('btnEvtReduceBw')?.addEventListener('click', () => {
      const lid = document.getElementById('labEventLinkSelect').value;
      if (lid) this.postJson('/api/live_lab/event/reduce_bandwidth', { link_id: lid, factor: 0.45 });
    });
    document.getElementById('btnEvtRestore')?.addEventListener('click', () => {
      this.postJson('/api/live_lab/event/restore', {});
    });

    document.getElementById('labQueueLinkSelect')?.addEventListener('change', (e) => {
      this.refreshQueues(e.target.value);
    });

    // Zoom & Fullscreen
    document.getElementById('btnZoomIn')?.addEventListener('click', () => this.applyZoom(this.zoomLevel + 0.15));
    document.getElementById('btnZoomOut')?.addEventListener('click', () => this.applyZoom(this.zoomLevel - 0.15));
    document.getElementById('btnZoomReset')?.addEventListener('click', () => this.applyZoom(1.0));
    document.getElementById('btnLabFullscreen')?.addEventListener('click', () => {
      document.getElementById('liveLabRoot')?.classList.toggle('live-lab-fullscreen');
      setTimeout(() => ALGO_LIST.forEach(a => this.visualizers[a]?.initCanvasSize()), 120);
    });

    // AI Control Centre Experiments
    document.getElementById('btnRunAiOnOff')?.addEventListener('click', () => this.runAiOnOffExperiment());
    document.getElementById('btnRunAblation')?.addEventListener('click', () => this.runAblationStudy());

    // 9-Stage Presentation Mode
    document.getElementById('btnStartLiveDemo')?.addEventListener('click', () => this.startDemo());
    document.getElementById('btnDemoPauseResume')?.addEventListener('click', () => this.toggleDemoPause());
    document.getElementById('btnDemoSkip')?.addEventListener('click', () => this.advanceDemoStage(1));
    document.getElementById('btnDemoRepeat')?.addEventListener('click', () => this.executeDemoStage(this.demoStageIdx));
    document.getElementById('btnDemoRestart')?.addEventListener('click', () => this.startDemo());
    document.getElementById('btnDemoManual')?.addEventListener('click', () => this.stopDemo());
  },

  applyZoom(z) {
    this.zoomLevel = Math.max(0.7, Math.min(1.8, z));
    document.getElementById('btnZoomReset').innerText = Math.round(this.zoomLevel * 100) + '%';
    ALGO_LIST.forEach(a => this.visualizers[a]?.setViewport(this.zoomLevel, 0, 0));
  },

  async postJson(url, body) {
    const res = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    });
    const state = await res.json();
    if (state.panels) this.renderState(state);
    await this.refreshQueues(this.selectedQueueLink);
    return state;
  },

  async resetLab(topology, scenario, intensity, maxSteps) {
    this.prevFlowPaths = {};
    return this.postJson('/api/live_lab/reset', { topology, scenario, intensity, max_steps: maxSteps });
  },

  async stepTicks(n = 1) {
    ALGO_LIST.forEach(a => this.visualizers[a]?.setAnimationActive(true, false));
    const state = await this.postJson('/api/live_lab/step', { steps: n });
    if (state.completed) this.pause();
    if (!this.isPlaying) {
      setTimeout(() => {
        if (!this.isPlaying) {
          ALGO_LIST.forEach(a => this.visualizers[a]?.setAnimationActive(false, false));
        }
      }, 650);
    }
    return state;
  },

  play() {
    if (this.isPlaying) return;
    if (this.lastState?.completed) return;
    this.isPlaying = true;
    ALGO_LIST.forEach(a => this.visualizers[a]?.setAnimationActive(true, false));
    const btn = document.getElementById('btnLabPlayPause');
    if (btn) btn.innerHTML = '<i class="bi bi-pause-fill me-1"></i>Pause';

    const loop = async () => {
      if (!this.isPlaying) return;
      await this.stepTicks(1);
      if (!this.isPlaying || this.lastState?.completed) return;
      const sliderVal = parseInt(document.getElementById('labSpeedSlider')?.value || 650, 10);
      const delay = Math.max(120, 1150 - sliderVal);
      this.playTimer = setTimeout(loop, delay);
    };
    loop();
  },

  pause() {
    this.isPlaying = false;
    if (this.playTimer) clearTimeout(this.playTimer);
    ALGO_LIST.forEach(a => this.visualizers[a]?.setAnimationActive(false, false));
    const btn = document.getElementById('btnLabPlayPause');
    if (btn) btn.innerHTML = '<i class="bi bi-play-fill me-1"></i>Play';
  },

  renderState(state) {
    this.lastState = state;
    const isZero = (state.step || 0) === 0;
    if (isZero) {
      this.prevFlowPaths = {};
    }
    document.getElementById('labSeedBadge').innerText = state.seed ?? 42;
    document.getElementById('labBottleneckCap').innerText = (state.reference_bottleneck_mbps || 0).toFixed(0) + ' Mbps';
    document.getElementById('labOfferedTotal').innerText = (state.total_offered_mbps || 0).toFixed(1) + ' Mbps';

    const cur = state.step || 0;
    const max = state.max_steps || 100;
    const pct = max > 0 ? Math.min(100, Math.round((cur / max) * 100)) : 0;
    document.getElementById('labClockBadge').innerText = `Tick ${cur} / ${max} (${(cur * 0.1).toFixed(1)}s)`;
    document.getElementById('labProgressBar').style.width = `${pct}%`;

    // Sync event link dropdown
    const refLinks = state.panels?.dijkstra?.topology?.links || [];
    const evtSel = document.getElementById('labEventLinkSelect');
    if (evtSel && refLinks.length) {
      const prev = evtSel.value;
      evtSel.innerHTML = refLinks.map(l => `<option value="${l.id}" ${l.id === prev ? 'selected' : ''}>${l.id}</option>`).join('');
    }

    // Update all 4 panels
    ALGO_LIST.forEach(algo => {
      const panel = state.panels?.[algo];
      if (!panel) return;
      const vis = this.visualizers[algo];
      if (vis) {
        vis.setAnimationActive(this.isPlaying, isZero);
        const primaryFlow = panel.flows?.[0];
        if (primaryFlow && !isZero) {
          const prev = this.prevFlowPaths[algo];
          if (prev && JSON.stringify(prev) !== JSON.stringify(primaryFlow.path)) {
            vis.setPreviousPath(prev);
          }
          vis.setHighlightedPath(primaryFlow.path || []);
          this.prevFlowPaths[algo] = [...(primaryFlow.path || [])];
        } else {
          vis.setPreviousPath([]);
          vis.setHighlightedPath(primaryFlow?.path || []);
        }
        vis.updateData(panel.topology, panel.topology.links, panel.flows);
      }

      const panelEl = document.getElementById(`panel-${algo}`);
      const badgeEl = document.getElementById(`best-${algo}`);
      if (panelEl && badgeEl) {
        const isBest = !!panel.is_best_performer;
        panelEl.classList.toggle('best-performer-panel', isBest);
        badgeEl.style.display = isBest ? 'inline-block' : 'none';
      }

      const m = panel.latest_metrics || {};
      const sm = panel.summary || {};
      document.getElementById(`meta-${algo}`).innerText =
        `Session Mean Obj: ${(panel.objective_score || 0).toFixed(3)} | Warn: ${panel.predicted_warnings?.length || 0}`;

      const grid = document.getElementById(`metrics-${algo}`);
      if (grid) {
        grid.innerHTML = `
          <div class="col-3"><div class="text-dim">Tick Lat <span class="text-muted">(Mean)</span></div><strong class="text-cyan">${(m.avg_latency_ms || 0).toFixed(1)}ms</strong> <span class="text-muted" style="font-size:0.7rem;">(${(sm.mean_avg_latency_ms || 0).toFixed(1)})</span></div>
          <div class="col-3"><div class="text-dim">P95 Lat <span class="text-muted">(Mean)</span></div><strong class="text-white">${(m.p95_latency_ms || 0).toFixed(1)}ms</strong> <span class="text-muted" style="font-size:0.7rem;">(${(sm.mean_p95_latency_ms || 0).toFixed(1)})</span></div>
          <div class="col-3"><div class="text-dim">Tick Loss <span class="text-muted">(Mean)</span></div><strong class="text-danger">${(m.packet_loss_pct || 0).toFixed(2)}%</strong> <span class="text-muted" style="font-size:0.7rem;">(${(sm.mean_loss_pct || 0).toFixed(2)}%)</span></div>
          <div class="col-3"><div class="text-dim">Thruput</div><strong class="text-success">${(m.total_throughput_mbps || 0).toFixed(0)}M</strong> <span class="text-muted" style="font-size:0.7rem;">(${(sm.mean_throughput_mbps || 0).toFixed(0)}M)</span></div>
          <div class="col-3"><div class="text-dim">Cong</div><strong class="text-warning">${(m.congestion_pct || 0).toFixed(1)}%</strong></div>
          <div class="col-3"><div class="text-dim">Jain JFI</div><strong class="text-info">${(m.jains_fairness ?? 1).toFixed(3)}</strong></div>
          <div class="col-3"><div class="text-dim">Cong Lnk</div><strong class="text-white">${m.congested_links_count || 0}</strong></div>
          <div class="col-3"><div class="text-dim">Reroutes</div><strong class="text-white">${panel.total_route_changes || 0}</strong></div>
        `;
      }
    });

    this.renderDecisionFeed(state);
    this.renderComparisonTable(state);
    this.renderEventTimeline(state.event_timeline || []);
    this.renderTimeSeriesCharts(state.time_series || {});
  },

  renderDecisionFeed(state) {
    const tbody = document.getElementById('labDecisionFeedBody');
    const feed = state.panels?.gpar_gradient?.decision_feed || [];
    if (tbody) {
      tbody.innerHTML = feed.slice(0, 15).map(d => `
        <tr>
          <td class="font-monospace text-info">T${d.tick}</td>
          <td><span class="badge bg-dark border border-secondary text-cyan">${d.event_type}</span></td>
          <td class="font-monospace text-white">${d.target}</td>
          <td class="font-monospace small">${d.prev_state} → <span class="text-info">${d.new_state}</span></td>
          <td class="small text-muted">${d.reason}</td>
        </tr>
      `).join('') || '<tr><td colspan="5" class="text-center text-muted">No routing transitions recorded yet. Step forward to observe AI decisions.</td></tr>';
    }

    const exp = state.gpar_route_explanations;
    const whyBox = document.getElementById('labWhyRouteBox');
    if (whyBox && exp && !exp.error) {
      whyBox.innerHTML = `
        <div class="mb-1">Flow <strong class="text-cyan">${exp.flow_id}</strong> (${exp.source} → ${exp.destination})</div>
        <div class="mb-1 text-muted">Selected Route: <span class="text-white">${(exp.current_path || []).join(' → ')}</span></div>
        <div class="mb-2 text-muted">Cumulative GPAR Cost: <strong class="text-info">${exp.cumulative_cost}</strong> (Σφ=${exp.cumulative_potential}) | Dijkstra: ${(exp.dijkstra_baseline_route || []).join(' → ')}</div>
        <div class="table-responsive" style="max-height:140px;overflow-y:auto;">
          <table class="table-noc small">
            <thead><tr><th>Hop</th><th>U</th><th>Û</th><th>C</th><th>B</th><th>φ</th></tr></thead>
            <tbody>
              ${(exp.hops || []).map(h => `
                <tr>
                  <td>${h.link_id}</td>
                  <td>${(h.utilization * 100).toFixed(0)}%</td>
                  <td class="text-warning">${(h.predicted_utilization * 100).toFixed(0)}%</td>
                  <td>${h.centrality.toFixed(2)}</td>
                  <td>${h.burst_trend.toFixed(2)}</td>
                  <td class="text-cyan fw-bold">${h.potential.toFixed(3)}</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      `;
    }
  },

  renderComparisonTable(state) {
    const tbody = document.getElementById('labComparisonTableBody');
    if (!tbody) return;
    const rankings = state.rankings || [];
    const dijkstraSummary = state.panels?.dijkstra?.summary || {};
    const baseLat = dijkstraSummary.mean_avg_latency_ms || 0;

    // Determine best/worst across metrics cleanly
    const lats = rankings.map(r => r.summary.mean_avg_latency_ms ?? 0);
    const losses = rankings.map(r => r.summary.mean_loss_pct ?? 0);
    const minLat = Math.min(...lats);
    const minLoss = Math.min(...losses);

    tbody.innerHTML = rankings.map(r => {
      const s = r.summary || {};
      const lat = s.mean_avg_latency_ms ?? 0;
      const loss = s.mean_loss_pct ?? 0;
      let deltaTxt = 'Baseline';
      if (r.algorithm !== 'dijkstra') {
        deltaTxt = baseLat > 1e-6
          ? `${(((baseLat - lat) / baseLat) * 100).toFixed(1)}% lat gain`
          : 'N/A (0 baseline)';
      }
      const rowCls = r.rank === 1 && (state.step || 0) > 0 ? 'table-success' : '';
      return `
        <tr class="${rowCls}">
          <td class="fw-bold">#${r.rank}</td>
          <td class="fw-bold" style="color:${ALGO_META[r.algorithm]?.color || '#fff'}">${ALGO_META[r.algorithm]?.label || r.algorithm}</td>
          <td class="font-monospace ${lat === minLat && state.step > 0 ? 'text-success fw-bold' : ''}">${lat.toFixed(2)} ms</td>
          <td class="font-monospace">${(s.mean_p95_latency_ms ?? 0).toFixed(2)} ms</td>
          <td class="font-monospace ${loss === minLoss && state.step > 0 ? 'text-success fw-bold' : ''}">${loss.toFixed(2)}%</td>
          <td class="font-monospace">${(s.mean_throughput_mbps ?? 0).toFixed(1)} Mbps</td>
          <td class="font-monospace">${(s.mean_congestion_pct ?? 0).toFixed(1)}%</td>
          <td class="font-monospace">${(s.mean_jains_fairness ?? 1).toFixed(4)}</td>
          <td class="font-monospace">${s.total_route_changes ?? 0}</td>
          <td class="font-monospace fw-bold text-cyan">${(r.objective_score ?? 0).toFixed(4)}</td>
          <td class="font-monospace small">${deltaTxt}</td>
        </tr>
      `;
    }).join('');

    const best = rankings[0];
    const banner = document.getElementById('labRankingBanner');
    if (banner && best && (state.step || 0) > 0) {
      banner.innerText = best.algorithm === 'gpar_gradient'
        ? `GPAR-Gradient achieves best overall score (L = ${best.objective_score.toFixed(4)})`
        : `Current Leader: ${ALGO_META[best.algorithm]?.label} (L = ${best.objective_score.toFixed(4)})`;
    }
  },

  renderEventTimeline(events) {
    const el = document.getElementById('labEventTimeline');
    if (!el) return;
    el.innerHTML = [...events].reverse().map(ev =>
      `<div class="py-1 border-bottom border-secondary"><span class="text-info">[T${ev.tick}]</span> <strong class="text-white">${ev.event_type}</strong>: ${ev.description}</div>`
    ).join('');
  },

  renderTimeSeriesCharts(ts) {
    const labels = (ts.dijkstra?.latency || []).map((_, i) => `T${i + 1}`);
    const mkDs = (field) => ALGO_LIST.map(a => ({
      label: ALGO_META[a].label,
      data: ts[a]?.[field] || [],
      color: ALGO_META[a].color
    }));

    GPARCharts.createLineChart('labChartLatency', labels, mkDs('latency'), { yTitle: 'ms', animate: false });
    GPARCharts.createLineChart('labChartP95', labels, mkDs('p95_latency'), { yTitle: 'ms', animate: false });
    GPARCharts.createLineChart('labChartLoss', labels, mkDs('loss'), { yTitle: '%', animate: false });
    GPARCharts.createLineChart('labChartThroughput', labels, mkDs('throughput'), { yTitle: 'Mbps', animate: false });
    GPARCharts.createLineChart('labChartCongestion', labels, mkDs('congestion'), { yTitle: '%', animate: false });
    GPARCharts.createLineChart('labChartFairness', labels, mkDs('fairness'), { yTitle: 'JFI', animate: false });
    GPARCharts.createLineChart('labChartObjective', labels, mkDs('objective'), { yTitle: 'Objective L', animate: false });
    GPARCharts.createLineChart('labChartRouteChanges', labels, mkDs('route_changes'), { yTitle: 'Switches', animate: false });
  },

  async refreshQueues(linkId = null) {
    try {
      const params = new URLSearchParams({ source: 'live_lab' });
      if (linkId || this.selectedQueueLink) params.set('link_id', linkId || this.selectedQueueLink);
      const res = await fetch('/api/queue/inspect?' + params.toString());
      const payload = await res.json();
      if (payload.status !== 'success') return;
      const d = payload.data;
      this.selectedQueueLink = d.selected_link_id;

      const sel = document.getElementById('labQueueLinkSelect');
      if (sel && Array.isArray(d.available_links)) {
        sel.innerHTML = d.available_links.map(l =>
          `<option value="${l}" ${l === d.selected_link_id ? 'selected' : ''}>${l}</option>`
        ).join('');
      }

      const grid = document.getElementById('labQueueFourWayGrid');
      const perAlgo = d.per_algorithm || {};
      if (grid) {
        grid.innerHTML = ALGO_LIST.map(algo => {
          const item = perAlgo[algo];
          if (!item) return '';
          const lnk = item.link;
          const pct = lnk.buffer_occupancy_pct || 0;
          const cid = `qstrip-${algo}`;
          setTimeout(() => window.renderQueueCellStrip?.(cid, pct), 0);
          return `
            <div class="col-12 col-md-6 col-xl-3">
              <div class="p-2 rounded border border-secondary h-100" style="background: rgba(15,23,42,0.7);">
                <div class="d-flex justify-content-between align-items-center mb-1">
                  <strong style="color:${ALGO_META[algo].color}">${ALGO_META[algo].label}</strong>
                  <span class="font-monospace small text-cyan">${pct.toFixed(1)}%</span>
                </div>
                <div class="queue-cell-strip mb-2" id="${cid}"></div>
                <div class="small font-monospace text-muted">
                  In: <strong class="text-white">${lnk.current_load_mbps.toFixed(1)}</strong> /
                  Out: <strong class="text-success">${lnk.outgoing_mbps.toFixed(1)}</strong> Mbps<br>
                  Buf: <strong class="text-warning">${lnk.queue_occupancy_mbits.toFixed(2)}/${(lnk.buffer_mbits || 10).toFixed(0)}Mb</strong> &bull;
                  Drop: <strong class="text-danger">${lnk.dropped_mbps.toFixed(2)}M</strong><br>
                  Q-Delay: <strong>${lnk.queueing_delay_ms.toFixed(2)}ms</strong> &bull; Û: <strong>${(lnk.predicted_utilization * 100).toFixed(0)}%</strong>
                </div>
              </div>
            </div>
          `;
        }).join('');
      }

      // Build queue occupancy time-series chart for selected link
      const sampleHist = perAlgo.dijkstra?.queue_history || [];
      const labels = sampleHist.map(h => 'T' + h.step);
      const qDatasets = ALGO_LIST.map(a => ({
        label: `${ALGO_META[a].label} Buffer (%)`,
        data: (perAlgo[a]?.queue_history || []).map(h => h.buffer_occupancy_pct),
        color: ALGO_META[a].color
      }));
      GPARCharts.createLineChart('labQueueCompareChart', labels, qDatasets, { yTitle: 'Buffer Occupancy (%)', animate: false });
    } catch (err) {
      console.error('Queue comparison error:', err);
    }
  },

  async runAiOnOffExperiment() {
    const box = document.getElementById('labAiOnOffResult');
    if (box) box.innerHTML = '<span class="text-info">Running controlled AI ON vs AI OFF experiment...</span>';
    const res = await fetch('/api/live_lab/ai_experiment', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: 35 })
    });
    const payload = await res.json();
    const exp = payload.experiment;
    if (!exp || !box) return;
    const offS = exp.outcomes.ai_off.summary;
    const onS = exp.outcomes.ai_on.summary;
    box.innerHTML = `
      <table class="table-noc small">
        <thead><tr><th>Mode</th><th>Avg Lat</th><th>Loss</th><th>Cong</th><th>Obj L</th></tr></thead>
        <tbody>
          <tr><td>AI OFF (Static)</td><td>${offS.mean_avg_latency_ms.toFixed(2)}ms</td><td>${offS.mean_loss_pct.toFixed(2)}%</td><td>${offS.mean_congestion_pct.toFixed(1)}%</td><td>${offS.mean_objective_score.toFixed(4)}</td></tr>
          <tr class="table-success"><td>AI ON (GPAR)</td><td>${onS.mean_avg_latency_ms.toFixed(2)}ms</td><td>${onS.mean_loss_pct.toFixed(2)}%</td><td>${onS.mean_congestion_pct.toFixed(1)}%</td><td>${onS.mean_objective_score.toFixed(4)}</td></tr>
        </tbody>
      </table>
    `;
  },

  async runAblationStudy() {
    const container = document.getElementById('labAblationContainer');
    if (container) container.innerHTML = '<div class="small text-info">Running 7-configuration ablation experiment on identical trace...</div>';
    const res = await fetch('/api/ai/ablation', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topology: document.getElementById('labTopologySelect').value,
        scenario: document.getElementById('labScenarioSelect').value,
        intensity: document.getElementById('labIntensitySelect').value,
        steps: 35,
        seed: 42
      })
    });
    const payload = await res.json();
    const abl = payload.ablation;
    if (!abl || !container) return;
    container.innerHTML = `
      <table class="table-noc small">
        <thead><tr><th>Rank</th><th>Configuration</th><th>Lat (ms)</th><th>Loss</th><th>Cong</th><th>Obj L</th><th>ΔObj vs Static</th></tr></thead>
        <tbody>
          ${abl.configurations.map(c => `
            <tr class="${c.rank === 1 ? 'table-success' : ''}">
              <td>#${c.rank}</td>
              <td>${c.label}</td>
              <td class="font-monospace">${c.summary.mean_avg_latency_ms.toFixed(2)}</td>
              <td class="font-monospace">${c.summary.mean_loss_pct.toFixed(2)}%</td>
              <td class="font-monospace">${c.summary.mean_congestion_pct.toFixed(1)}%</td>
              <td class="font-monospace text-cyan">${c.objective_score.toFixed(4)}</td>
              <td class="font-monospace">${(c.delta_vs_static?.objective || 0).toFixed(4)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
  },

  // ---- 9-Stage Live Presentation Sequence ----
  async startDemo() {
    this.pause();
    this.demoActive = true;
    this.demoPaused = false;
    this.demoStageIdx = 0;
    document.getElementById('demoPresBar').style.display = 'block';
    await this.executeDemoStage(0);
  },

  async executeDemoStage(idx) {
    if (!this.demoActive || idx >= DEMO_STAGES.length) {
      this.demoActive = false;
      return;
    }
    this.demoStageIdx = idx;
    const st = DEMO_STAGES[idx];
    document.getElementById('demoStageBadge').innerText = `STAGE ${idx + 1} / ${DEMO_STAGES.length}`;
    document.getElementById('demoStageTitle').innerText = st.title;
    document.getElementById('demoTeacherNote').innerText = st.note;
    document.getElementById('demoStageProgress').style.width = `${Math.round(((idx + 1) / DEMO_STAGES.length) * 100)}%`;

    await st.run(this);
    if (this.demoTimer) clearTimeout(this.demoTimer);
    if (this.demoActive && !this.demoPaused && idx < DEMO_STAGES.length - 1) {
      this.demoTimer = setTimeout(() => this.executeDemoStage(idx + 1), 12000);
    }
  },

  toggleDemoPause() {
    this.demoPaused = !this.demoPaused;
    const btn = document.getElementById('btnDemoPauseResume');
    if (btn) btn.innerHTML = this.demoPaused ? '<i class="bi bi-play-fill"></i> Resume' : '<i class="bi bi-pause-fill"></i> Pause';
    if (!this.demoPaused && this.demoActive && this.demoStageIdx < DEMO_STAGES.length - 1) {
      this.demoTimer = setTimeout(() => this.executeDemoStage(this.demoStageIdx + 1), 8000);
    } else if (this.demoTimer) {
      clearTimeout(this.demoTimer);
    }
  },

  advanceDemoStage(delta) {
    if (this.demoTimer) clearTimeout(this.demoTimer);
    const nextIdx = Math.max(0, Math.min(DEMO_STAGES.length - 1, this.demoStageIdx + delta));
    this.executeDemoStage(nextIdx);
  },

  stopDemo() {
    this.demoActive = false;
    if (this.demoTimer) clearTimeout(this.demoTimer);
    document.getElementById('demoPresBar').style.display = 'none';
  }
};

document.addEventListener('DOMContentLoaded', () => LiveLabController.init());
