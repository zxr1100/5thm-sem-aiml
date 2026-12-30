/**
 * Master Application Coordinator for GPAR Network AI Platform.
 * Communicates with Flask REST APIs, coordinates real-time stepping,
 * and updates UI components across all 7 dashboard views.
 */

const GPARApp = {
  activePage: 'overview',
  isRunning: false,
  isStepping: false,
  isCompleted: false,
  maxSteps: 100,
  stepTimer: null,
  speedMs: 400,
  networkViz: null,
  nextClickSetsSource: true,

  // Rolling metrics for live overview chart
  historySeries: {
    steps: [],
    latency: [],
    throughput: [],
    loss: [],
    congestion: []
  },

  async init(pageName) {
    this.activePage = pageName;
    this.bindGlobalEvents();
    const statusData = await this.fetchStatus();

    if (this.activePage === 'overview') {
      await this.initOverviewPage();
    } else if (this.activePage === 'simulator') {
      await this.initSimulatorPage();
    } else if (this.activePage === 'prediction') {
      await this.initPredictionPage();
    } else if (this.activePage === 'gpar') {
      await this.initGparPage();
    } else if (this.activePage === 'comparison') {
      await this.initComparisonPage();
    } else if (this.activePage === 'failure') {
      await this.initFailurePage();
    } else if (this.activePage === 'reports') {
      await this.initReportsPage();
    }

    // Auto-start live simulation on simulator unless paused or already completed
    const autoplayPref = sessionStorage.getItem('gpar_autoplay');
    const alreadyDone = statusData && statusData.completed;
    if (!alreadyDone && ((this.activePage === 'simulator' && autoplayPref !== 'false') || autoplayPref === 'true')) {
      this.startLive();
    } else {
      this.syncLiveUI();
    }
  },

  bindGlobalEvents() {
    // Topology switcher
    const topSelect = document.getElementById('globalTopologySelect');
    if (topSelect) {
      topSelect.addEventListener('change', (e) => {
        this.resetSimulation({ topology: e.target.value });
      });
    }

    // Algorithm switcher
    const algoSelect = document.getElementById('globalAlgorithmSelect');
    if (algoSelect) {
      algoSelect.addEventListener('change', (e) => {
        this.setAlgorithm(e.target.value);
      });
    }

    // Global Play / Pause / Step / Reset controls
    const btnPlay = document.getElementById('btnPlay');
    const btnStep = document.getElementById('btnStep');
    const btnReset = document.getElementById('btnReset');

    if (btnPlay) {
      btnPlay.addEventListener('click', () => this.togglePlayPause());
    }
    if (btnStep) {
      btnStep.addEventListener('click', () => this.stepOnce());
    }
    if (btnReset) {
      btnReset.addEventListener('click', () => this.resetSimulation());
    }

    // Duration selector (Stop At)
    const durationSelect = document.getElementById('simDurationSelect');
    if (durationSelect) {
      durationSelect.addEventListener('change', (e) => {
        this.setDuration(parseInt(e.target.value, 10));
      });
    }

    // Speed slider
    const speedSlider = document.getElementById('speedSlider');
    if (speedSlider) {
      this.speedMs = 1100 - parseInt(speedSlider.value);
      speedSlider.addEventListener('input', (e) => {
        this.speedMs = Math.max(120, 1100 - parseInt(e.target.value));
      });
    }
  },

  async setDuration(maxStepsVal) {
    try {
      const res = await fetch('/api/simulation/set_duration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ max_steps: maxStepsVal })
      });
      const data = await res.json();
      if (data.status === 'success') {
        this.maxSteps = data.max_steps;
        this.isCompleted = !!data.completed;
        this.updateDurationProgressUI(data.step, data.max_steps, this.isCompleted);
        if (this.isCompleted && this.isRunning) {
          this.pauseLive();
        } else {
          this.syncLiveUI();
        }
      }
    } catch (err) {
      console.error("Error setting duration:", err);
    }
  },

  async fetchStatus() {
    try {
      const res = await fetch('/api/status');
      const data = await res.json();
      this.maxSteps = data.max_steps;
      this.isCompleted = !!data.completed;
      this.updateNavbarMetrics(data);

      // Hydrate rolling telemetry chart history from backend
      if (Array.isArray(data.recent_history) && data.recent_history.length > 0) {
        this.historySeries = {
          steps: data.recent_history.map(m => m.step),
          latency: data.recent_history.map(m => m.avg_latency_ms),
          throughput: data.recent_history.map(m => m.total_throughput_mbps),
          loss: data.recent_history.map(m => m.packet_loss_pct),
          congestion: data.recent_history.map(m => m.congestion_pct)
        };
      }
      return data;
    } catch (err) {
      console.error("Error fetching status:", err);
      return null;
    }
  },

  updateNavbarMetrics(data) {
    const elStep = document.getElementById('navStepCount');
    const elAlgo = document.getElementById('navCurrentAlgo');
    const elLatency = document.getElementById('navAvgLatency');
    const elLoss = document.getElementById('navPacketLoss');

    if (elStep) elStep.innerText = data.step || 0;
    if (elAlgo) elAlgo.innerText = (data.algorithm || 'GPAR-Gradient').toUpperCase();

    this.updateDurationProgressUI(data.step || 0, data.max_steps, !!data.completed);

    const simAlgoLabel = document.getElementById('simAlgoLabel');
    if (simAlgoLabel) simAlgoLabel.innerText = (data.algorithm || 'GPAR-Gradient').toUpperCase();

    const topSelect = document.getElementById('globalTopologySelect');
    if (topSelect && data.topology) topSelect.value = data.topology;

    const algoSelect = document.getElementById('globalAlgorithmSelect');
    if (algoSelect && data.algorithm) algoSelect.value = data.algorithm;

    const durationSelect = document.getElementById('simDurationSelect');
    if (durationSelect) {
      durationSelect.value = data.max_steps ? String(data.max_steps) : '0';
    }

    const sum = data.summary_metrics || {};
    if (elLatency) elLatency.innerText = (sum.mean_avg_latency_ms || 0).toFixed(1) + ' ms';
    if (elLoss) elLoss.innerText = (sum.mean_loss_pct || 0).toFixed(1) + '%';
  },

  updateDurationProgressUI(step, maxSteps, completed) {
    const elMax = document.getElementById('navMaxSteps');
    if (elMax) {
      elMax.innerText = (maxSteps && maxSteps > 0) ? `/ ${maxSteps}` : '/ ∞';
    }

    const label = document.getElementById('simProgressLabel');
    const pctEl = document.getElementById('simProgressPct');
    const bar = document.getElementById('simProgressBar');
    if (label && pctEl && bar) {
      if (maxSteps && maxSteps > 0) {
        const pct = Math.min(100, Math.round((step / maxSteps) * 100));
        label.innerText = completed
          ? `Completed: ${step} / ${maxSteps} ticks (Saved to Reports)`
          : `Progress: ${step} / ${maxSteps} ticks`;
        pctEl.innerText = `${pct}%`;
        bar.style.width = `${pct}%`;
        bar.classList.toggle('bg-success', completed);
        bar.classList.toggle('bg-info', !completed);
      } else {
        label.innerText = `Continuous Mode: ${step} ticks (Unlimited)`;
        pctEl.innerText = '∞';
        bar.style.width = '100%';
        bar.classList.remove('bg-success');
        bar.classList.add('bg-info');
      }
    }
  },

  syncLiveUI() {
    const btn = document.getElementById('btnPlay');
    if (btn) {
      btn.innerHTML = this.isRunning
        ? '<i class="bi bi-pause-fill"></i> Pause'
        : '<i class="bi bi-play-fill"></i> Play';
      btn.classList.toggle('btn-cyan', !this.isRunning);
      btn.classList.toggle('btn-warning', this.isRunning);
    }

    const btnSimRun = document.getElementById('btnSimRunPause');
    if (btnSimRun) {
      btnSimRun.innerHTML = this.isRunning
        ? '<i class="bi bi-pause-fill me-1"></i>Pause Simulation'
        : '<i class="bi bi-play-fill me-1"></i>Run Simulation';
      btnSimRun.classList.toggle('btn-success', !this.isRunning);
      btnSimRun.classList.toggle('btn-warning', this.isRunning);
    }

    const liveBadge = document.getElementById('simLiveBadge');
    const liveSpinner = document.getElementById('simLiveSpinner');
    const liveText = document.getElementById('simLiveText');
    if (liveBadge && liveText) {
      liveBadge.classList.remove('bg-success', 'bg-secondary', 'bg-info');
      if (this.isRunning) {
        liveBadge.classList.add('bg-success');
        liveText.innerText = 'LIVE';
      } else if (this.isCompleted) {
        liveBadge.classList.add('bg-info');
        liveText.innerText = 'COMPLETED';
      } else {
        liveBadge.classList.add('bg-secondary');
        liveText.innerText = 'PAUSED';
      }
      if (liveSpinner) liveSpinner.style.display = this.isRunning ? 'inline-block' : 'none';
    }
  },

  startLive() {
    if (this.isRunning) return;
    if (this.isCompleted) {
      // Restart fresh from tick 0 if already completed
      this.resetSimulation({ max_steps: this.maxSteps || 0 }, true);
      return;
    }
    this.isRunning = true;
    sessionStorage.setItem('gpar_autoplay', 'true');
    this.syncLiveUI();
    this._scheduleNextStep(true);
  },

  pauseLive() {
    this.isRunning = false;
    sessionStorage.setItem('gpar_autoplay', 'false');
    if (this.stepTimer) {
      clearTimeout(this.stepTimer);
      this.stepTimer = null;
    }
    this.syncLiveUI();
  },

  togglePlayPause() {
    if (this.isRunning) {
      this.pauseLive();
    } else {
      this.startLive();
    }
  },

  _scheduleNextStep(immediate = false) {
    if (!this.isRunning || this.isCompleted) return;
    if (this.stepTimer) clearTimeout(this.stepTimer);

    const delay = immediate ? 50 : this.speedMs;
    this.stepTimer = setTimeout(async () => {
      if (!this.isRunning || this.isCompleted) return;
      await this.stepOnce();
      if (this.isRunning && !this.isCompleted) {
        this._scheduleNextStep(false);
      }
    }, delay);
  },

  async stepOnce() {
    if (this.isStepping) return;
    this.isStepping = true;
    try {
      const res = await fetch('/api/simulation/step', { method: 'POST' });
      const data = await res.json();
      if (data.status === 'success') {
        this.handleStepData(data.step_data);
      }
    } catch (err) {
      console.error("Step failed:", err);
    } finally {
      this.isStepping = false;
    }
  },

  async resetSimulation(params = {}, autoPlayAfter = false) {
    this.pauseLive();
    if (autoPlayAfter) {
      sessionStorage.setItem('gpar_autoplay', 'true');
    }
    try {
      await fetch('/api/simulation/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params)
      });
      this.isCompleted = false;
      this.historySeries = { steps: [], latency: [], throughput: [], loss: [], congestion: [] };
      window.location.reload();
    } catch (err) {
      console.error("Reset failed:", err);
    }
  },

  async setAlgorithm(algo) {
    try {
      await fetch('/api/simulation/set_algorithm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ algorithm: algo })
      });
      await this.fetchStatus();
      if (!this.isRunning && !this.isCompleted && this.activePage === 'simulator') {
        await this.stepOnce();
      }
    } catch (err) {
      console.error("Error setting algorithm:", err);
    }
  },

  handleStepData(stepData) {
    const m = stepData.metrics;

    // Buffer rolling series (last 30 ticks)
    this.historySeries.steps.push(stepData.step);
    this.historySeries.latency.push(m.avg_latency_ms);
    this.historySeries.throughput.push(m.total_throughput_mbps);
    this.historySeries.loss.push(m.packet_loss_pct);
    this.historySeries.congestion.push(m.congestion_pct);

    if (this.historySeries.steps.length > 30) {
      this.historySeries.steps.shift();
      this.historySeries.latency.shift();
      this.historySeries.throughput.shift();
      this.historySeries.loss.shift();
      this.historySeries.congestion.shift();
    }

    // Update navbar & progress
    const elStep = document.getElementById('navStepCount');
    if (elStep) elStep.innerText = stepData.step;

    this.maxSteps = stepData.max_steps;
    this.isCompleted = !!stepData.completed;
    this.updateDurationProgressUI(stepData.step, stepData.max_steps, this.isCompleted);

    // Auto-stop when simulation reaches configured duration
    if (this.isCompleted && this.isRunning) {
      this.pauseLive();
    } else if (this.isCompleted) {
      this.syncLiveUI();
    }

    // Dispatch to active page
    if (this.activePage === 'overview') {
      this.updateOverviewUI(stepData);
    } else if (this.activePage === 'simulator') {
      this.updateSimulatorUI(stepData);
    } else if (this.activePage === 'gpar') {
      this.updateGparUI(stepData);
    }
  },

  // ==================== PAGE 1: OVERVIEW ====================
  async initOverviewPage() {
    this.fetchOverviewData();
  },

  async fetchOverviewData() {
    try {
      const [topRes, statRes] = await Promise.all([
        fetch('/api/topology'),
        fetch('/api/status')
      ]);
      const topData = await topRes.json();
      const statData = await statRes.json();

      document.getElementById('ovTotalNodes').innerText = topData.data.node_count;
      document.getElementById('ovActiveLinks').innerText = topData.data.link_count;
      document.getElementById('ovActiveFlows').innerText = statData.active_flows_count || 0;
      document.getElementById('ovCurrentAlgo').innerText = (statData.algorithm || 'GPAR-Gradient').toUpperCase();

      const sum = statData.summary_metrics || {};
      document.getElementById('ovAvgLatency').innerText = (sum.mean_avg_latency_ms || 5.2).toFixed(1);
      document.getElementById('ovThroughput').innerText = (sum.mean_throughput_mbps || 0).toFixed(0);
      document.getElementById('ovCongestion').innerText = (sum.mean_congestion_pct || 0).toFixed(1) + '%';
      document.getElementById('ovPacketLoss').innerText = (sum.mean_loss_pct || 0).toFixed(2) + '%';

      // Initialize live chart
      this.renderOverviewChart();
    } catch (err) {
      console.error("Overview fetch error:", err);
    }
  },

  updateOverviewUI(stepData) {
    const m = stepData.metrics;
    document.getElementById('ovAvgLatency').innerText = m.avg_latency_ms.toFixed(1);
    document.getElementById('ovThroughput').innerText = m.total_throughput_mbps.toFixed(0);
    document.getElementById('ovCongestion').innerText = m.congestion_pct.toFixed(1) + '%';
    document.getElementById('ovPacketLoss').innerText = m.packet_loss_pct.toFixed(2) + '%';
    this.renderOverviewChart();
  },

  renderOverviewChart() {
    GPARCharts.createLineChart(
      'overviewChart',
      this.historySeries.steps,
      [
        { label: 'Latency (ms)', data: this.historySeries.latency, color: '#38bdf8' },
        { label: 'Loss (%)', data: this.historySeries.loss, color: '#ef4444' },
        { label: 'Congestion (%)', data: this.historySeries.congestion, color: '#f59e0b' }
      ],
      { yTitle: 'Metric Units' }
    );
  },

  // ==================== PAGE 2: NETWORK SIMULATOR & TOPOLOGY EDITOR ====================
  async initSimulatorPage() {
    this.networkViz = new NetworkVisualizer('networkCanvas', 'canvasTooltip');
    await this.loadSimulatorTopology();

    // Preset buttons
    document.getElementById('btnPresetHotspot')?.addEventListener('click', () => {
      this.configureTrafficPreset('hotspot');
    });
    document.getElementById('btnPresetBursty')?.addEventListener('click', () => {
      this.configureTrafficPreset('bursty');
    });
    document.getElementById('btnPresetDistributed')?.addEventListener('click', () => {
      this.configureTrafficPreset('distributed');
    });

    // Editor Mode Toolbar
    const setEditorMode = (mode) => {
      this.networkViz.setMode(mode);
      const map = {
        select: 'btnModeSelect',
        add_node: 'btnModeAddNode',
        add_edge: 'btnModeAddEdge'
      };
      Object.entries(map).forEach(([k, id]) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.classList.toggle('btn-cyan', k === mode);
        el.classList.toggle('btn-outline-custom', k !== mode);
      });
      const hint = document.getElementById('editorHintText');
      if (hint) {
        if (mode === 'add_node') hint.innerText = 'Click any empty space on canvas to create a router node';
        else if (mode === 'add_edge') hint.innerText = 'Click & drag from one node to another (or click 2 nodes) to connect';
        else hint.innerText = 'Drag nodes to move • Double-click canvas to add node • Shift+Drag to connect';
      }
    };

    document.getElementById('btnModeSelect')?.addEventListener('click', () => setEditorMode('select'));
    document.getElementById('btnModeAddNode')?.addEventListener('click', () => setEditorMode('add_node'));
    document.getElementById('btnModeAddEdge')?.addEventListener('click', () => setEditorMode('add_edge'));

    document.getElementById('chkDirectedEdge')?.addEventListener('change', (e) => {
      this.networkViz.setDirectedMode(e.target.checked);
    });

    document.getElementById('btnSimRunPause')?.addEventListener('click', () => this.togglePlayPause());
    document.getElementById('btnDeleteSelected')?.addEventListener('click', () => this.deleteSelectedElement());
    document.getElementById('btnClearGraph')?.addEventListener('click', () => this.clearTopologyGraph());
    document.getElementById('btnResetTopology')?.addEventListener('click', () => this.resetSimulation());

    // Keyboard Delete / Backspace shortcut on canvas
    document.getElementById('networkCanvas')?.addEventListener('keydown', (e) => {
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        this.deleteSelectedElement();
      }
    });

    // Forms
    document.getElementById('formAddFlow')?.addEventListener('submit', (e) => {
      e.preventDefault();
      this.addCustomFlow();
    });
    document.getElementById('formAddNode')?.addEventListener('submit', (e) => {
      e.preventDefault();
      this.addCustomNode();
    });
    document.getElementById('formAddLink')?.addEventListener('submit', (e) => {
      e.preventDefault();
      this.addCustomLink();
    });

    // Inspector actions
    document.getElementById('btnSaveNodeName')?.addEventListener('click', () => this.saveSelectedNodeName());
    document.getElementById('btnSetAsSource')?.addEventListener('click', () => {
      const nid = document.getElementById('inspNodeId').value;
      const srcSel = document.getElementById('flowSource');
      if (srcSel && nid) srcSel.value = nid;
      document.getElementById('tab-flow-btn')?.click();
    });
    document.getElementById('btnSetAsDest')?.addEventListener('click', () => {
      const nid = document.getElementById('inspNodeId').value;
      const dstSel = document.getElementById('flowDestination');
      if (dstSel && nid) dstSel.value = nid;
      document.getElementById('tab-flow-btn')?.click();
    });
    document.getElementById('btnInspDeleteNode')?.addEventListener('click', () => this.deleteSelectedElement());
    document.getElementById('btnInspDeleteEdge')?.addEventListener('click', () => this.deleteSelectedElement());
    document.getElementById('formEditEdge')?.addEventListener('submit', (e) => {
      e.preventDefault();
      this.saveSelectedEdgeProperties();
    });

    // Canvas custom events
    window.addEventListener('canvas-add-node', async (e) => {
      await this.createNodeAt(e.detail.x, e.detail.y);
    });
    window.addEventListener('canvas-add-link', async (e) => {
      await this.createLinkBetween(e.detail.source, e.detail.target, e.detail.directed);
    });
    window.addEventListener('node-moved', async (e) => {
      await this.persistNodePosition(e.detail.node_id, e.detail.x, e.detail.y);
    });

    window.addEventListener('node-selected', (e) => {
      const node = e.detail;
      this.showNodeInspector(node);
      // Also alternate quick flow selection
      const srcInput = document.getElementById('flowSource');
      const dstInput = document.getElementById('flowDestination');
      if (this.nextClickSetsSource && srcInput) {
        srcInput.value = node.id;
        this.nextClickSetsSource = false;
      } else if (dstInput) {
        dstInput.value = node.id;
        this.nextClickSetsSource = true;
      }
    });

    window.addEventListener('link-selected', (e) => {
      this.showEdgeInspector(e.detail);
    });

    window.addEventListener('selection-cleared', () => {
      this.clearInspector();
    });
  },

  _syncNodeDropdowns(nodes) {
    const srcSelect = document.getElementById('flowSource');
    const dstSelect = document.getElementById('flowDestination');
    const lSrcSelect = document.getElementById('linkSource');
    const lDstSelect = document.getElementById('linkTarget');

    const prevSrc = srcSelect?.value;
    const prevDst = dstSelect?.value;

    [srcSelect, dstSelect, lSrcSelect, lDstSelect].forEach(sel => {
      if (!sel) return;
      sel.innerHTML = '';
      (nodes || []).forEach(n => {
        sel.innerHTML += `<option value="${n.id}">${n.id} (${n.name})</option>`;
      });
    });

    if (srcSelect && prevSrc && [...srcSelect.options].some(o => o.value === prevSrc)) {
      srcSelect.value = prevSrc;
    }
    if (dstSelect) {
      if (prevDst && [...dstSelect.options].some(o => o.value === prevDst)) {
        dstSelect.value = prevDst;
      } else if (nodes && nodes.length > 1) {
        dstSelect.selectedIndex = 1;
      }
    }
    if (lDstSelect && nodes && nodes.length > 1) {
      lDstSelect.selectedIndex = 1;
    }
  },

  async loadSimulatorTopology() {
    try {
      const res = await fetch('/api/topology');
      const data = await res.json();
      const flows = data.flows || [];
      this.networkViz.updateData(data.data, data.data.links, flows);
      this.updateFlowsTable(flows);
      this._syncNodeDropdowns(data.data.nodes);

      const topSelect = document.getElementById('globalTopologySelect');
      if (topSelect && data.current_topology) topSelect.value = data.current_topology;
      const algoSelect = document.getElementById('globalAlgorithmSelect');
      if (algoSelect && data.current_algorithm) algoSelect.value = data.current_algorithm;
    } catch (err) {
      console.error("Topology error:", err);
    }
  },

  showNodeInspector(node) {
    document.getElementById('inspectorEmptyState').style.display = 'none';
    document.getElementById('edgeInspectorPanel').style.display = 'none';
    document.getElementById('nodeInspectorPanel').style.display = 'block';
    document.getElementById('btnDeleteSelected').disabled = false;
    document.getElementById('tab-inspector-btn')?.click();

    document.getElementById('inspNodeId').value = node.id;
    document.getElementById('inspNodeName').value = node.name || node.id;
    document.getElementById('inspNodeCoords').innerText = `(${Math.round(node.x)}, ${Math.round(node.y)})`;
    document.getElementById('inspNodeRole').innerText = (node.role || 'normal').toUpperCase();

    const connectedLinks = (this.networkViz?.links || []).filter(
      l => (l.source || l.u) === node.id || (l.target || l.v) === node.id
    );
    document.getElementById('inspNodeDegree').innerText = connectedLinks.length;

    const list = document.getElementById('inspNodeLinksList');
    list.innerHTML = '';
    if (connectedLinks.length === 0) {
      list.innerHTML = '<li class="list-group-item bg-transparent text-dim border-secondary px-0">No connected links</li>';
    } else {
      connectedLinks.forEach(l => {
        const u = l.source || l.u;
        const v = l.target || l.v;
        const peer = u === node.id ? v : u;
        const arrow = l.directed ? (l.directed_from === node.id ? '→' : '←') : '↔';
        const uPct = Math.round((l.utilization || 0) * 100);
        list.innerHTML += `
          <li class="list-group-item bg-transparent text-white border-secondary px-0 d-flex justify-content-between align-items-center">
            <a href="#" class="text-cyan text-decoration-none font-monospace" onclick="GPARApp.selectLinkById('${l.id}'); return false;">
              ${node.id} ${arrow} ${peer} <span class="text-muted">(${uPct}%)</span>
            </a>
            <button class="btn btn-sm btn-outline-danger py-0 px-1" onclick="GPARApp.deleteLinkById('${l.id}')" title="Delete Link">
              <i class="bi bi-x"></i>
            </button>
          </li>
        `;
      });
    }
  },

  showEdgeInspector(link) {
    document.getElementById('inspectorEmptyState').style.display = 'none';
    document.getElementById('nodeInspectorPanel').style.display = 'none';
    document.getElementById('edgeInspectorPanel').style.display = 'block';
    document.getElementById('btnDeleteSelected').disabled = false;
    document.getElementById('tab-inspector-btn')?.click();

    const u = link.source || link.u;
    const v = link.target || link.v;
    document.getElementById('inspEdgeId').innerText = link.id;
    document.getElementById('inspEdgeEndpoints').innerText = link.directed
      ? `${link.directed_from} → ${link.directed_to} (Directed)`
      : `${u} ↔ ${v} (Undirected)`;

    const statusBadge = document.getElementById('inspEdgeStatusBadge');
    statusBadge.innerText = (link.status || 'active').toUpperCase();
    statusBadge.className = `badge ${link.status === 'failed' ? 'bg-danger' : 'bg-success'}`;

    document.getElementById('inspEdgeCapacity').value = link.capacity_mbps || link.capacity || 100;
    document.getElementById('inspEdgeLatency').value = link.base_latency_ms || link.base_latency || 5;
    document.getElementById('inspEdgeUtil').value = Math.round((link.utilization || 0) * 100);
    document.getElementById('inspEdgeStatus').value = link.status || 'active';

    const dirSel = document.getElementById('inspEdgeDirection');
    if (!link.directed) dirSel.value = 'undirected';
    else if (link.directed_from === u) dirSel.value = 'directed_uv';
    else dirSel.value = 'directed_vu';

    document.getElementById('inspEdgeLiveU').innerText = `${Math.round((link.utilization || 0) * 100)}%`;
    document.getElementById('inspEdgeLiveUHat').innerText = `${Math.round((link.predicted_utilization || 0) * 100)}%`;
    document.getElementById('inspEdgeLiveC').innerText = (link.centrality || 0).toFixed(3);
    document.getElementById('inspEdgeLiveB').innerText = (link.burst_trend || 0).toFixed(3);
    document.getElementById('inspEdgeLivePhi').innerText = (link.potential || 0).toFixed(3);
  },

  clearInspector() {
    document.getElementById('inspectorEmptyState').style.display = 'block';
    document.getElementById('nodeInspectorPanel').style.display = 'none';
    document.getElementById('edgeInspectorPanel').style.display = 'none';
    const delBtn = document.getElementById('btnDeleteSelected');
    if (delBtn) delBtn.disabled = true;
  },

  selectLinkById(linkId) {
    const link = (this.networkViz?.links || []).find(l => l.id === linkId);
    if (link) {
      this.networkViz.selectLink(link);
    }
  },

  async createNodeAt(x, y) {
    try {
      const res = await fetch('/api/topology/node/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ x, y })
      });
      const data = await res.json();
      if (data.status === 'success') {
        this.networkViz.updateData(data.data, data.data.links, null);
        this._syncNodeDropdowns(data.data.nodes);
        const created = this.networkViz.nodes.find(n => n.id === data.node_id);
        if (created) this.networkViz.selectNode(created);
      }
    } catch (err) {
      console.error("Canvas add node error:", err);
    }
  },

  async createLinkBetween(source, target, directed = false) {
    const cap = parseFloat(document.getElementById('linkCapacity')?.value) || 100.0;
    const lat = parseFloat(document.getElementById('linkLatency')?.value) || 5.0;
    try {
      const res = await fetch('/api/topology/link/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source, target, capacity_mbps: cap, base_latency_ms: lat, directed })
      });
      const data = await res.json();
      if (data.status === 'success') {
        await this.loadSimulatorTopology();
        const created = (this.networkViz?.links || []).find(l => l.id === data.link_id);
        if (created) this.networkViz.selectLink(created);
      } else {
        alert(data.message || "Could not create connection");
      }
    } catch (err) {
      console.error("Canvas add link error:", err);
    }
  },

  async persistNodePosition(nodeId, x, y) {
    try {
      await fetch('/api/topology/node/update', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ node_id: nodeId, x, y })
      });
      if (this.networkViz?.selectedNode?.id === nodeId) {
        document.getElementById('inspNodeCoords').innerText = `(${Math.round(x)}, ${Math.round(y)})`;
      }
    } catch (err) {
      console.error("Update node pos error:", err);
    }
  },

  async saveSelectedNodeName() {
    const nodeId = document.getElementById('inspNodeId').value;
    const name = document.getElementById('inspNodeName').value.trim();
    if (!nodeId || !name) return;
    try {
      const res = await fetch('/api/topology/node/update', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ node_id: nodeId, name })
      });
      const data = await res.json();
      if (data.status === 'success') {
        this.networkViz.updateData(data.data, data.data.links, null);
        this._syncNodeDropdowns(data.data.nodes);
      }
    } catch (err) {
      console.error("Save node name error:", err);
    }
  },

  async saveSelectedEdgeProperties() {
    const linkId = document.getElementById('inspEdgeId').innerText;
    const link = (this.networkViz?.links || []).find(l => l.id === linkId);
    if (!link) return;

    const u = link.source || link.u;
    const v = link.target || link.v;
    const dirMode = document.getElementById('inspEdgeDirection').value;
    const directed = dirMode !== 'undirected';
    const directed_from = dirMode === 'directed_vu' ? v : u;

    const payload = {
      link_id: linkId,
      capacity_mbps: parseFloat(document.getElementById('inspEdgeCapacity').value),
      base_latency_ms: parseFloat(document.getElementById('inspEdgeLatency').value),
      utilization: parseFloat(document.getElementById('inspEdgeUtil').value) / 100.0,
      status: document.getElementById('inspEdgeStatus').value,
      directed,
      directed_from
    };

    try {
      const res = await fetch('/api/topology/link/update', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (data.status === 'success') {
        this.networkViz.updateData(data.data, data.data.links, data.flows);
        this.updateFlowsTable(data.flows);
        const updated = (this.networkViz?.links || []).find(l => l.id === linkId);
        if (updated) this.showEdgeInspector(updated);
      }
    } catch (err) {
      console.error("Save edge props error:", err);
    }
  },

  async deleteSelectedElement() {
    if (this.networkViz?.selectedNode) {
      const nid = this.networkViz.selectedNode.id;
      try {
        const res = await fetch('/api/topology/node/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ node_id: nid })
        });
        const data = await res.json();
        if (data.status === 'success') {
          this.networkViz.clearSelection();
          this.networkViz.updateData(data.data, data.data.links, data.flows);
          this.updateFlowsTable(data.flows);
          this._syncNodeDropdowns(data.data.nodes);
        }
      } catch (err) {
        console.error("Delete node error:", err);
      }
    } else if (this.networkViz?.selectedLink) {
      await this.deleteLinkById(this.networkViz.selectedLink.id);
    }
  },

  async deleteLinkById(linkId) {
    try {
      const res = await fetch('/api/topology/link/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ link_id: linkId })
      });
      const data = await res.json();
      if (data.status === 'success') {
        if (this.networkViz?.selectedLink?.id === linkId) {
          this.networkViz.clearSelection();
        }
        this.networkViz.updateData(data.data, data.data.links, data.flows);
        this.updateFlowsTable(data.flows);
        if (this.networkViz?.selectedNode) {
          this.showNodeInspector(this.networkViz.selectedNode);
        }
      }
    } catch (err) {
      console.error("Delete link error:", err);
    }
  },

  async clearTopologyGraph() {
    if (this.isRunning) this.pauseLive();
    try {
      const res = await fetch('/api/topology/clear', { method: 'POST' });
      const data = await res.json();
      if (data.status === 'success') {
        this.networkViz.packets = [];
        this.networkViz.clearSelection();
        this.networkViz.updateData(data.data, [], []);
        this.updateFlowsTable([]);
        this._syncNodeDropdowns([]);
        this.isCompleted = false;
        this.updateDurationProgressUI(0, this.maxSteps, false);
        const elStep = document.getElementById('navStepCount');
        if (elStep) elStep.innerText = '0';
      }
    } catch (err) {
      console.error("Clear graph error:", err);
    }
  },

  async configureTrafficPreset(scenario) {
    try {
      const res = await fetch('/api/traffic/configure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario })
      });
      const data = await res.json();
      if (data.data) {
        this.networkViz.updateData(data.data, data.data.links, data.flows);
      }
      this.updateFlowsTable(data.flows);
      if (!this.isRunning) {
        await this.stepOnce();
      }
    } catch (err) {
      console.error("Error setting traffic preset:", err);
    }
  },

  async addCustomFlow() {
    const src = document.getElementById('flowSource').value;
    const dst = document.getElementById('flowDestination').value;
    const rate = parseFloat(document.getElementById('flowRate').value) || 20.0;
    const type = document.getElementById('flowType').value;

    if (!src || !dst || src === dst) {
      alert('Please select two distinct routers for Source and Destination.');
      return;
    }

    try {
      const res = await fetch('/api/traffic/flow/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: src, destination: dst, rate_mbps: rate, traffic_type: type })
      });
      const data = await res.json();
      if (data.status === 'success') {
        if (data.data) {
          this.networkViz.updateData(data.data, data.data.links, data.flows);
        }
        this.updateFlowsTable(data.flows || []);
        if (!this.isRunning) {
          await this.stepOnce();
        }
      } else {
        alert(data.message || 'Could not add flow');
      }
    } catch (err) {
      console.error("Error adding flow:", err);
    }
  },

  async deleteFlow(flowId) {
    try {
      const res = await fetch('/api/traffic/flow/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ flow_id: flowId })
      });
      const data = await res.json();
      if (data.status === 'success') {
        if (data.data) {
          this.networkViz.updateData(data.data, data.data.links, data.flows);
        }
        this.updateFlowsTable(data.flows || []);
        if (!this.isRunning) {
          await this.stepOnce();
        }
      }
    } catch (err) {
      console.error("Error deleting flow:", err);
    }
  },

  async addCustomNode() {
    const nodeId = document.getElementById('newNodeId').value.trim();
    const name = document.getElementById('newNodeName').value.trim();
    const x = parseFloat(document.getElementById('newNodeX').value) || 450;
    const y = parseFloat(document.getElementById('newNodeY').value) || 280;

    try {
      const res = await fetch('/api/topology/node/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ node_id: nodeId || null, name: name || null, x: x, y: y })
      });
      const data = await res.json();
      if (data.status === 'success') {
        document.getElementById('newNodeId').value = '';
        await this.loadSimulatorTopology();
        const created = this.networkViz.nodes.find(n => n.id === data.node_id);
        if (created) this.networkViz.selectNode(created);
      } else {
        alert(data.message || "Failed to add node");
      }
    } catch (err) {
      console.error("Error adding node:", err);
    }
  },

  async addCustomLink() {
    const u = document.getElementById('linkSource').value;
    const v = document.getElementById('linkTarget').value;
    const cap = parseFloat(document.getElementById('linkCapacity').value) || 100.0;
    const lat = parseFloat(document.getElementById('linkLatency').value) || 5.0;
    const directed = !!document.getElementById('linkFormDirected')?.checked;

    if (!u || !v || u === v) {
      alert("Source and target nodes must be different!");
      return;
    }

    try {
      const res = await fetch('/api/topology/link/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: u, target: v, capacity_mbps: cap, base_latency_ms: lat, directed })
      });
      const data = await res.json();
      if (data.status === 'success') {
        await this.loadSimulatorTopology();
        const created = (this.networkViz?.links || []).find(l => l.id === data.link_id);
        if (created) this.networkViz.selectLink(created);
      } else {
        alert(data.message || "Failed to add link");
      }
    } catch (err) {
      console.error("Error adding link:", err);
    }
  },

  highlightFlowPath(path) {
    if (this.networkViz) {
      this.networkViz.setHighlightedPath(path);
    }
  },

  updateSimulatorUI(stepData) {
    if (this.networkViz) {
      this.networkViz.updateData(null, stepData.links, stepData.flows);
      if (this.networkViz.selectedLink) {
        this.showEdgeInspector(this.networkViz.selectedLink);
      } else if (this.networkViz.selectedNode) {
        // Refresh connected link utilization percentages without switching tabs
        const nodePanel = document.getElementById('nodeInspectorPanel');
        if (nodePanel && nodePanel.style.display !== 'none') {
          this.showNodeInspector(this.networkViz.selectedNode);
        }
      }
    }
    const m = stepData.metrics || {};
    const elLat = document.getElementById('simLatency');
    const elThru = document.getElementById('simThroughput');
    const elCong = document.getElementById('simCongestion');
    const elLoss = document.getElementById('simLoss');
    const elAlgo = document.getElementById('simAlgoLabel');

    if (elLat) elLat.innerText = (m.avg_latency_ms || 0).toFixed(1) + ' ms';
    if (elThru) elThru.innerText = (m.total_throughput_mbps || 0).toFixed(0) + ' Mbps';
    if (elCong) elCong.innerText = (m.congestion_pct || 0).toFixed(1) + '%';
    if (elLoss) elLoss.innerText = (m.packet_loss_pct || 0).toFixed(2) + '%';
    if (elAlgo && stepData.algorithm) elAlgo.innerText = stepData.algorithm.toUpperCase();

    this.updateFlowsTable(Object.values(stepData.flows || {}));
  },

  updateFlowsTable(flows) {
    const tbody = document.getElementById('activeFlowsBody');
    if (!tbody) return;
    tbody.innerHTML = '';
    flows.forEach(f => {
      const hasPath = f.path && f.path.length > 1;
      const pathStr = hasPath
        ? f.path.join(' → ')
        : '<span class="badge bg-danger">Unreachable (Disconnected)</span>';
      const lossColor = f.path_loss_ratio > 0.05 ? 'text-danger' : 'text-success';
      const pathJson = JSON.stringify(f.path || []).replace(/"/g, '&quot;');
      tbody.innerHTML += `
        <tr onmouseenter="GPARApp.highlightFlowPath(${pathJson})" onmouseleave="GPARApp.highlightFlowPath([])" onclick="GPARApp.highlightFlowPath(${pathJson})" style="cursor: pointer;">
          <td><strong class="text-cyan">${f.flow_id}</strong></td>
          <td>${f.source} → ${f.destination}</td>
          <td><span class="badge bg-secondary">${f.traffic_type.toUpperCase()}</span></td>
          <td>${f.current_rate_mbps.toFixed(1)} Mbps</td>
          <td>${f.path_latency_ms.toFixed(1)} ms</td>
          <td class="${lossColor}">${(f.path_loss_ratio * 100).toFixed(1)}%</td>
          <td><small class="font-monospace text-muted">${pathStr}</small></td>
          <td>
            <button class="btn btn-sm btn-outline-danger py-0 px-2" onclick="event.stopPropagation(); GPARApp.deleteFlow('${f.flow_id}')" title="Remove Flow">
              <i class="bi bi-trash"></i>
            </button>
          </td>
        </tr>
      `;
    });
  },

  // ==================== PAGE 3: AI TRAFFIC PREDICTION ====================
  async initPredictionPage() {
    await this.fetchPredictionMetrics();

    document.getElementById('btnRetrainModel')?.addEventListener('click', async () => {
      const btn = document.getElementById('btnRetrainModel');
      btn.disabled = true;
      btn.innerText = 'Retraining Models...';
      try {
        const res = await fetch('/api/ml/train', { method: 'POST' });
        const data = await res.json();
        btn.disabled = false;
        btn.innerText = 'Retrain Models';
        this.fetchPredictionMetrics();
      } catch (err) {
        btn.disabled = false;
        btn.innerText = 'Retrain Models';
      }
    });

    document.getElementById('predictionModelSelect')?.addEventListener('change', async (e) => {
      await fetch('/api/ml/select_model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_key: e.target.value })
      });
      this.fetchPredictionMetrics();
    });
  },

  async fetchPredictionMetrics() {
    try {
      const res = await fetch('/api/ml/metrics');
      const data = await res.json();
      const metrics = data.metrics || {};
      const active = data.active_model;

      const sel = document.getElementById('predictionModelSelect');
      if (sel) sel.value = active;

      // Update comparison table
      const tbody = document.getElementById('mlComparisonTableBody');
      if (tbody) {
        tbody.innerHTML = '';
        for (const [key, val] of Object.entries(metrics)) {
          const m = val.metrics;
          const isActive = (key === active);
          tbody.innerHTML += `
            <tr class="${isActive ? 'table-active' : ''}">
              <td><strong>${key.replace('_', ' ').toUpperCase()}</strong> ${isActive ? '<span class="badge bg-info">ACTIVE</span>' : ''}</td>
              <td class="font-monospace">${m.mae.toFixed(4)}</td>
              <td class="font-monospace">${m.mse.toFixed(4)}</td>
              <td class="font-monospace">${m.rmse.toFixed(4)}</td>
              <td class="font-monospace ${m.r2 > 0.5 ? 'text-success' : 'text-warning'}">${m.r2.toFixed(4)}</td>
            </tr>
          `;
        }
      }

      // Render Actual vs Predicted Chart
      const sampleData = metrics[active] || Object.values(metrics)[0];
      if (sampleData && sampleData.sample_actual) {
        const steps = sampleData.sample_actual.map((_, i) => i + 1);
        GPARCharts.createLineChart(
          'predictionCurveChart',
          steps,
          [
            { label: 'Actual Utilization U', data: sampleData.sample_actual, color: '#38bdf8' },
            { label: 'Predicted Utilization Û', data: sampleData.sample_predicted, color: '#f59e0b', borderDash: [4, 4] }
          ],
          { yTitle: 'Utilization Ratio (0 to 1)' }
        );
      }
    } catch (err) {
      console.error("Prediction fetch error:", err);
    }
  },

  // ==================== PAGE 4: GPAR ROUTING ====================
  async initGparPage() {
    await this.fetchGparData();

    // Populate route comparator select
    const topRes = await fetch('/api/topology');
    const topData = await topRes.json();
    const srcSel = document.getElementById('compRouteSource');
    const dstSel = document.getElementById('compRouteTarget');
    if (srcSel && dstSel) {
      srcSel.innerHTML = '';
      dstSel.innerHTML = '';
      topData.data.nodes.forEach(n => {
        srcSel.innerHTML += `<option value="${n.id}">${n.id} (${n.name})</option>`;
        dstSel.innerHTML += `<option value="${n.id}">${n.id} (${n.name})</option>`;
      });
      if (topData.data.nodes.length > 1) {
        dstSel.selectedIndex = topData.data.nodes.length - 1;
      }
    }

    document.getElementById('btnCompareRoutes')?.addEventListener('click', () => {
      this.compareRoutes();
    });

    document.getElementById('formWeights')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const alpha = parseFloat(document.getElementById('wAlpha').value);
      const beta = parseFloat(document.getElementById('wBeta').value);
      const gamma = parseFloat(document.getElementById('wGamma').value);
      const delta = parseFloat(document.getElementById('wDelta').value);

      await fetch('/api/gpar/weights', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ alpha, beta, gamma, delta })
      });
      this.fetchGparData();
    });
  },

  async fetchGparData() {
    try {
      const res = await fetch('/api/gpar/potentials');
      const data = await res.json();
      const w = data.weights || {};

      document.getElementById('valAlpha').innerText = w.alpha.toFixed(3);
      document.getElementById('valBeta').innerText = w.beta.toFixed(3);
      document.getElementById('valGamma').innerText = w.gamma.toFixed(3);
      document.getElementById('valDelta').innerText = w.delta.toFixed(3);

      if (document.getElementById('wAlpha')) {
        document.getElementById('wAlpha').value = w.alpha;
        document.getElementById('wBeta').value = w.beta;
        document.getElementById('wGamma').value = w.gamma;
        document.getElementById('wDelta').value = w.delta;
      }

      const tbody = document.getElementById('gparPotentialsBody');
      if (tbody) {
        tbody.innerHTML = '';
        data.links.forEach(l => {
          const isCongested = l.utilization >= 0.75;
          tbody.innerHTML += `
            <tr class="${isCongested ? 'table-danger' : ''}">
              <td><strong class="text-cyan">${l.id}</strong> (${l.u} ↔ ${l.v})</td>
              <td class="font-monospace">${(l.utilization * 100).toFixed(1)}%</td>
              <td class="font-monospace">${(l.predicted_utilization * 100).toFixed(1)}%</td>
              <td class="font-monospace">${l.centrality.toFixed(3)}</td>
              <td class="font-monospace">${l.burst_trend.toFixed(3)}</td>
              <td><strong class="text-info font-monospace">${l.potential.toFixed(3)}</strong></td>
              <td>${l.effective_latency_ms.toFixed(1)} ms</td>
              <td><span class="badge ${l.status === 'active' ? 'bg-success' : 'bg-danger'}">${l.status.toUpperCase()}</span></td>
            </tr>
          `;
        });
      }

      // Fetch and render Online Gradient Descent Weight Evolution Chart
      const histRes = await fetch('/api/gpar/weight_history');
      const histData = await histRes.json();
      const hist = histData.history || [];
      if (hist.length > 0) {
        const steps = hist.map(h => h.step);
        GPARCharts.createLineChart(
          'gparWeightsEvolutionChart',
          steps,
          [
            { label: 'Alpha α (Current Util)', data: hist.map(h => h.alpha), color: '#06b6d4' },
            { label: 'Beta β (Predicted Util)', data: hist.map(h => h.beta), color: '#f59e0b' },
            { label: 'Gamma γ (Centrality)', data: hist.map(h => h.gamma), color: '#818cf8' },
            { label: 'Delta δ (Burst Trend)', data: hist.map(h => h.delta), color: '#ef4444' }
          ],
          { yTitle: 'Weight Magnitude (0 to 1)' }
        );
      }
    } catch (err) {
      console.error("GPAR data error:", err);
    }
  },

  async compareRoutes() {
    const src = document.getElementById('compRouteSource').value;
    const dst = document.getElementById('compRouteTarget').value;
    try {
      const res = await fetch('/api/gpar/compare_route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: src, target: dst })
      });
      const data = await res.json();
      const comp = data.comparison;

      const dPath = comp.dijkstra.path.join(' → ');
      const gPath = comp.gpar.path.join(' → ');

      document.getElementById('dijkstraRouteResult').innerHTML = `
        <div class="p-3 border rounded bg-dark mb-2">
          <strong class="text-secondary">Dijkstra Shortest Path:</strong><br>
          <span class="font-monospace text-white">${dPath || 'No route'}</span><br>
          <small class="text-muted">Hops: ${comp.dijkstra.hops} | Latency: ${comp.dijkstra.base_latency_ms} ms | Cum. Potential: ${comp.dijkstra.cumulative_potential}</small>
        </div>
      `;

      document.getElementById('gparRouteResult').innerHTML = `
        <div class="p-3 border rounded bg-dark mb-2 ${comp.chose_alternate_path ? 'border-info' : ''}">
          <strong class="text-cyan">GPAR Min-Potential Path:</strong> ${comp.chose_alternate_path ? '<span class="badge bg-warning text-dark">PROACTIVE DETOUR AVOIDED CONGESTION</span>' : '<span class="badge bg-success">OPTIMAL PATH</span>'}<br>
          <span class="font-monospace text-info">${gPath || 'No route'}</span><br>
          <small class="text-muted">Hops: ${comp.gpar.hops} | Weighted Cost: ${comp.gpar.weighted_cost} | Cum. Potential: ${comp.gpar.cumulative_potential}</small>
        </div>
      `;
    } catch (err) {
      console.error("Compare route error:", err);
    }
  },

  updateGparUI(stepData) {
    this.fetchGparData();
  },

  // ==================== PAGE 5: ALGORITHM COMPARISON ====================
  async initComparisonPage() {
    document.getElementById('btnRunBenchmark')?.addEventListener('click', () => {
      this.runBenchmark();
    });
    // Auto-run benchmark on first view
    this.runBenchmark();
  },

  async runBenchmark() {
    const btn = document.getElementById('btnRunBenchmark');
    const topo = document.getElementById('benchTopologySelect')?.value || 'grid_4x4';
    const scenario = document.getElementById('benchScenarioSelect')?.value || 'hotspot';

    if (btn) {
      btn.disabled = true;
      btn.innerText = 'Simulating 4 Algorithms...';
    }

    try {
      const res = await fetch('/api/benchmark/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topology: topo, scenario: scenario, steps: 35, seed: 42 })
      });
      const data = await res.json();
      if (btn) {
        btn.disabled = false;
        btn.innerText = 'Run Benchmark';
      }

      this.renderBenchmarkResults(data.benchmark);
    } catch (err) {
      console.error("Benchmark error:", err);
      if (btn) {
        btn.disabled = false;
        btn.innerText = 'Run Benchmark';
      }
    }
  },

  renderBenchmarkResults(bm) {
    const algos = ['dijkstra', 'bellman_ford', 'gpar_prediction', 'gpar_gradient'];
    const labels = ['Dijkstra', 'Bellman-Ford', 'GPAR-Prediction', 'GPAR-Gradient'];
    const colors = ['#94a3b8', '#64748b', '#38bdf8', '#10b981'];

    const latData = algos.map(a => bm.algorithms[a].summary.mean_avg_latency_ms);
    const p95Data = algos.map(a => bm.algorithms[a].summary.mean_p95_latency_ms);
    const lossData = algos.map(a => bm.algorithms[a].summary.mean_loss_pct);
    const fairData = algos.map(a => bm.algorithms[a].summary.mean_jains_fairness);
    const congData = algos.map(a => bm.algorithms[a].summary.mean_congestion_pct);
    const thruData = algos.map(a => bm.algorithms[a].summary.mean_throughput_mbps);

    // Update Comparison Summary Table
    const tbody = document.getElementById('benchmarkTableBody');
    if (tbody) {
      tbody.innerHTML = '';
      algos.forEach((a, i) => {
        const s = bm.algorithms[a].summary;
        const isGpar = a.startsWith('gpar');
        tbody.innerHTML += `
          <tr class="${a === 'gpar_gradient' ? 'table-success' : ''}">
            <td><strong>${labels[i]}</strong></td>
            <td class="font-monospace">${s.mean_avg_latency_ms.toFixed(2)} ms</td>
            <td class="font-monospace">${s.mean_p95_latency_ms.toFixed(2)} ms</td>
            <td class="font-monospace ${s.mean_loss_pct > 2 ? 'text-danger' : 'text-success'}">${s.mean_loss_pct.toFixed(2)}%</td>
            <td class="font-monospace">${s.mean_throughput_mbps.toFixed(1)} Mbps</td>
            <td class="font-monospace">${s.mean_congestion_pct.toFixed(1)}%</td>
            <td class="font-monospace text-info">${s.mean_jains_fairness.toFixed(4)}</td>
          </tr>
        `;
      });
    }

    // Render comparison charts
    GPARCharts.createBarChart('benchLatencyChart', labels, [
      { label: 'Avg Latency (ms)', data: latData, backgroundColor: colors }
    ], { yTitle: 'Milliseconds' });

    GPARCharts.createBarChart('benchLossChart', labels, [
      { label: 'Packet Loss (%)', data: lossData, backgroundColor: colors }
    ], { yTitle: 'Packet Loss %' });

    GPARCharts.createBarChart('benchFairnessChart', labels, [
      { label: "Jain's Fairness Index", data: fairData, backgroundColor: colors }
    ], { yTitle: 'Fairness Index (0 to 1)' });

    // Time-series Latency comparison
    const steps = bm.algorithms.dijkstra.time_series.latency.map((_, i) => i + 1);
    GPARCharts.createLineChart('benchTimeSeriesChart', steps, [
      { label: 'Dijkstra', data: bm.algorithms.dijkstra.time_series.latency, color: '#94a3b8' },
      { label: 'Bellman-Ford', data: bm.algorithms.bellman_ford.time_series.latency, color: '#64748b' },
      { label: 'GPAR-Prediction', data: bm.algorithms.gpar_prediction.time_series.latency, color: '#38bdf8' },
      { label: 'GPAR-Gradient', data: bm.algorithms.gpar_gradient.time_series.latency, color: '#10b981' },
    ], { yTitle: 'Avg Latency (ms)' });
  },

  // ==================== PAGE 6: FAILURE SIMULATION ====================
  async initFailurePage() {
    await this.populateFailureLinks();

    document.getElementById('btnInjectFailure')?.addEventListener('click', async () => {
      const lid = document.getElementById('failureLinkSelect').value;
      await fetch('/api/failure/inject', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ link_id: lid })
      });
      alert(`Failure injected on link ${lid}. Observe automatic rerouting.`);
      this.stepOnce();
    });

    document.getElementById('btnRestoreFailure')?.addEventListener('click', async () => {
      const lid = document.getElementById('failureLinkSelect').value;
      await fetch('/api/failure/restore', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ link_id: lid })
      });
      alert(`Link ${lid} restored.`);
      this.stepOnce();
    });

    document.getElementById('btnRunFailureExperiment')?.addEventListener('click', () => {
      this.runFailureExperiment();
    });
  },

  async populateFailureLinks() {
    try {
      const res = await fetch('/api/topology');
      const data = await res.json();
      const sel = document.getElementById('failureLinkSelect');
      if (sel) {
        sel.innerHTML = '';
        data.data.links.forEach(l => {
          sel.innerHTML += `<option value="${l.id}">${l.id} (${l.source} ↔ ${l.target})</option>`;
        });
      }
    } catch (err) {
      console.error("Failure links load error:", err);
    }
  },

  async runFailureExperiment() {
    const btn = document.getElementById('btnRunFailureExperiment');
    if (btn) {
      btn.disabled = true;
      btn.innerText = 'Running Resilience Test...';
    }

    try {
      const res = await fetch('/api/failure/run_experiment', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topology: 'abilene', fail_step: 12, total_steps: 35 })
      });
      const data = await res.json();
      if (btn) {
        btn.disabled = false;
        btn.innerText = 'Run Automated Failure Test';
      }

      this.renderFailureExperimentResults(data.data);
    } catch (err) {
      console.error("Experiment error:", err);
      if (btn) {
        btn.disabled = false;
        btn.innerText = 'Run Automated Failure Test';
      }
    }
  },

  renderFailureExperimentResults(exp) {
    const dRes = exp.comparison.dijkstra;
    const gRes = exp.comparison.gpar_gradient;

    document.getElementById('failResultFailedLink').innerText = dRes.failed_link;
    document.getElementById('failDijkstraPeak').innerText = dRes.peak_latency_ms + ' ms';
    document.getElementById('failDijkstraSettled').innerText = dRes.settled_latency_ms + ' ms';
    document.getElementById('failDijkstraRec').innerText = `${dRes.recovery_steps} steps`;

    document.getElementById('failGparPeak').innerText = gRes.peak_latency_ms + ' ms';
    document.getElementById('failGparSettled').innerText = gRes.settled_latency_ms + ' ms';
    document.getElementById('failGparRec').innerText = `${gRes.recovery_steps} steps (Rapid)`;

    // Routes
    document.getElementById('failRoutesBeforeAfter').innerHTML = `
      <div class="row">
        <div class="col-md-6">
          <div class="p-2 border rounded bg-dark mb-2">
            <strong class="text-muted">Pre-Failure Primary Route:</strong><br>
            <span class="font-monospace text-white">${(gRes.pre_failure_route || []).join(' → ')}</span>
          </div>
        </div>
        <div class="col-md-6">
          <div class="p-2 border rounded bg-dark mb-2 border-info">
            <strong class="text-cyan">Post-Failure Rerouted Path (GPAR):</strong><br>
            <span class="font-monospace text-info">${(gRes.post_failure_route || []).join(' → ')}</span>
          </div>
        </div>
      </div>
    `;

    // Chart
    const steps = dRes.latency_series.map((_, i) => i + 1);
    GPARCharts.createLineChart('failureRecoveryChart', steps, [
      { label: 'Dijkstra Latency Recovery', data: dRes.latency_series, color: '#ef4444' },
      { label: 'GPAR-Gradient Latency Recovery', data: gRes.latency_series, color: '#10b981' }
    ], { yTitle: 'Latency (ms)' });
  },

  // ==================== PAGE 7: REPORTS ====================
  async initReportsPage() {
    this.loadHistoricalReports();

    document.getElementById('btnDownloadCsv')?.addEventListener('click', () => {
      window.location.href = '/api/reports/export_csv';
    });

    document.getElementById('btnPrintReport')?.addEventListener('click', () => {
      window.print();
    });
  },

  async loadHistoricalReports() {
    try {
      const res = await fetch('/api/reports/history');
      const data = await res.json();
      const tbody = document.getElementById('historyTableBody');
      if (tbody) {
        tbody.innerHTML = '';
        data.sessions.forEach(s => {
          tbody.innerHTML += `
            <tr>
              <td><strong class="text-cyan">${s.session_id}</strong></td>
              <td>${s.timestamp}</td>
              <td>${s.topology}</td>
              <td><span class="badge bg-secondary">${s.algorithm.toUpperCase()}</span></td>
              <td>${s.total_steps}</td>
              <td class="font-monospace">${(s.avg_latency || 0).toFixed(2)} ms</td>
              <td class="font-monospace">${(s.packet_loss_pct || 0).toFixed(2)}%</td>
              <td class="font-monospace">${(s.throughput_mbps || 0).toFixed(1)} Mbps</td>
              <td class="font-monospace">${(s.jains_fairness || 1.0).toFixed(4)}</td>
              <td><a href="/api/reports/export_csv?session_id=${s.session_id}" class="btn btn-sm btn-outline-info">CSV</a></td>
            </tr>
          `;
        });
      }
    } catch (err) {
      console.error("Reports load error:", err);
    }
  }
};

