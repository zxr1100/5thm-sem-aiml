/**
 * GPAR NET-AI Phase 1-4 Extensions for existing pages (/overview, /simulator, /gpar, /comparison, /reports).
 * Ensures Overview & Simulator stay synchronized, wires AI Control Centre + Queue Inspector on /simulator,
 * and enhances Benchmark & Reports pages cleanly without duplicating core app.js logic.
 */

(function () {
  if (typeof GPARApp === 'undefined') return;

  const origInit = GPARApp.init.bind(GPARApp);
  const origFetchStatus = GPARApp.fetchStatus ? GPARApp.fetchStatus.bind(GPARApp) : null;
  const origUpdateFromStep = GPARApp.updateDashboardFromStep ? GPARApp.updateDashboardFromStep.bind(GPARApp) : null;

  function renderQueueCellStrip(containerId, occupancyPct) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const totalCells = 20;
    const filled = Math.min(totalCells, Math.max(0, Math.round((occupancyPct / 100) * totalCells)));
    let fillClass = 'filled-green';
    if (occupancyPct >= 80) fillClass = 'filled-red';
    else if (occupancyPct >= 60) fillClass = 'filled-orange';
    else if (occupancyPct >= 35) fillClass = 'filled-yellow';

    let html = '';
    for (let i = 0; i < totalCells; i++) {
      html += `<div class="queue-cell ${i < filled ? fillClass : ''}"></div>`;
    }
    el.innerHTML = html;
  }

  window.renderQueueCellStrip = renderQueueCellStrip;

  function syncOverviewAndSimulatorFromStatus(statusData) {
    if (!statusData || statusData.status !== 'success') return;
    const latest = statusData.latest_metrics || {};
    const summary = statusData.summary_metrics || {};

    // Overview consistency fix: remove stale placeholders & distinguish latest tick vs cumulative mean
    const ovNodes = document.getElementById('ovTotalNodes');
    if (ovNodes) {
      const ovLinks = document.getElementById('ovActiveLinks');
      const ovFlows = document.getElementById('ovActiveFlows');
      const ovLat = document.getElementById('ovAvgLatency');
      const ovMeanLat = document.getElementById('ovMeanLatency');
      const ovThru = document.getElementById('ovThroughput');
      const ovCong = document.getElementById('ovCongestion');
      const ovLoss = document.getElementById('ovPacketLoss');
      const ovModel = document.getElementById('ovPredModel');
      const ovBottleneck = document.getElementById('ovBottleneckRef');
      const ovAlgo = document.getElementById('ovCurrentAlgo');

      if (ovLinks) ovLinks.innerText = statusData.active_links_count ?? statusData.total_links_count ?? '--';
      if (ovFlows) ovFlows.innerText = statusData.active_flows_count ?? '--';
      if (ovLat) ovLat.innerText = (latest.avg_latency_ms ?? 0).toFixed(2);
      if (ovMeanLat) ovMeanLat.innerText = (summary.mean_avg_latency_ms ?? 0).toFixed(2) + ' ms';
      if (ovThru) ovThru.innerText = (latest.total_throughput_mbps ?? 0).toFixed(1);
      if (ovCong) ovCong.innerText = (latest.congestion_pct ?? 0).toFixed(1) + '%';
      if (ovLoss) ovLoss.innerText = (latest.packet_loss_pct ?? 0).toFixed(2) + '%';
      if (ovModel && statusData.active_ml_model) {
        ovModel.innerText = statusData.active_ml_model.replace('_', ' ').toUpperCase();
      }
      if (ovBottleneck && statusData.bottleneck_capacity_mbps !== undefined) {
        ovBottleneck.innerText = statusData.bottleneck_capacity_mbps.toFixed(0) + ' Mbps min-cut ref';
      }
      if (ovAlgo && statusData.algorithm) {
        ovAlgo.innerText = statusData.algorithm.toUpperCase().replace('_', '-');
      }
    }

    // Simulator hydration fix: keep Simulator bar aligned with exact backend state even when paused/reloaded
    const simLat = document.getElementById('simLatency');
    if (simLat) {
      simLat.innerText = (latest.avg_latency_ms ?? 0).toFixed(2) + ' ms';
      const simThru = document.getElementById('simThroughput');
      const simCong = document.getElementById('simCongestion');
      const simLoss = document.getElementById('simLoss');
      const simAlgo = document.getElementById('simAlgoLabel');
      if (simThru) simThru.innerText = (latest.total_throughput_mbps ?? 0).toFixed(1) + ' Mbps';
      if (simCong) simCong.innerText = (latest.congestion_pct ?? 0).toFixed(1) + '%';
      if (simLoss) simLoss.innerText = (latest.packet_loss_pct ?? 0).toFixed(2) + '%';
      if (simAlgo) simAlgo.innerText = (statusData.ai_state?.active_routing_mode || statusData.algorithm || '').toUpperCase();
      if (GPARApp.simVisualizer) {
        GPARApp.simVisualizer.setAnimationActive(!!GPARApp.isPlaying, (statusData.step || 0) === 0);
      }
    }

    // AI Control Centre hydration on /simulator
    if (statusData.ai_state) {
      updateSimAiPanelUI(statusData.ai_state);
    }
  }

  function updateSimAiPanelUI(aiState) {
    const master = document.getElementById('simMasterAiSwitch');
    const lbl = document.getElementById('simMasterAiLabel');
    const formula = document.getElementById('simEffectiveFormula');
    const modeText = document.getElementById('simAiModeText');
    if (!master) return;

    master.checked = !!aiState.ai_enabled;
    if (lbl) lbl.innerText = aiState.ai_enabled ? 'AI Routing: ON' : 'AI Routing: OFF (Static)';
    if (formula && aiState.effective_formula) formula.innerText = aiState.effective_formula;
    if (modeText && aiState.active_routing_mode) modeText.innerText = aiState.active_routing_mode;

    const comp = aiState.components || {};
    document.querySelectorAll('.sim-ai-comp').forEach(cb => {
      const key = cb.dataset.comp;
      if (key in comp) cb.checked = !!comp[key];
      cb.disabled = !aiState.ai_enabled;
    });
  }

  async function refreshSimQueueInspector(linkId = null, nodeId = null) {
    const sel = document.getElementById('simQueueLinkSelect');
    if (!sel) return;
    try {
      const params = new URLSearchParams({ source: 'main' });
      const chosenLink = linkId || sel.value;
      if (nodeId) params.set('node_id', nodeId);
      else if (chosenLink) params.set('link_id', chosenLink);

      const res = await fetch('/api/queue/inspect?' + params.toString());
      const payload = await res.json();
      if (payload.status !== 'success') return;
      const d = payload.data;

      if (Array.isArray(d.available_links)) {
        const currentVal = d.selected_link_id || sel.value;
        sel.innerHTML = d.available_links.map(lid =>
          `<option value="${lid}" ${lid === currentVal ? 'selected' : ''}>${lid}</option>`
        ).join('');
      }

      const lnk = d.link;
      if (!lnk) return;

      document.getElementById('simQBufCap').innerText = (lnk.buffer_mbits || 10.0).toFixed(1);
      document.getElementById('simQBufPct').innerText =
        `${(lnk.buffer_occupancy_pct || 0).toFixed(1)}% (${(lnk.queue_occupancy_mbits || 0).toFixed(2)} Mbits)`;
      document.getElementById('simQIn').innerText = (lnk.current_load_mbps || 0).toFixed(1) + ' Mbps';
      document.getElementById('simQOut').innerText = (lnk.outgoing_mbps || 0).toFixed(1) + ' Mbps';
      document.getElementById('simQCap').innerText = (lnk.capacity_mbps || 100).toFixed(0) + ' Mbps';
      document.getElementById('simQDrop').innerText = (lnk.dropped_mbps || 0).toFixed(2) + ' Mbps';
      document.getElementById('simQQDelay').innerText = (lnk.queueing_delay_ms || 0).toFixed(2) + ' ms';
      document.getElementById('simQPred').innerText = ((lnk.predicted_utilization || 0) * 100).toFixed(1) + '%';

      renderQueueCellStrip('simQueueCells', lnk.buffer_occupancy_pct || 0);

      const hist = d.queue_history || [];
      const labels = hist.map(h => 'T' + h.step);
      GPARCharts.createLineChart('simQueueHistoryChart', labels, [
        { label: 'Buffer Occupancy (%)', data: hist.map(h => h.buffer_occupancy_pct), color: '#f59e0b', fillColor: 'rgba(245,158,11,0.1)' },
        { label: 'Incoming (Mbps)', data: hist.map(h => h.incoming_mbps), color: '#38bdf8' },
        { label: 'Dropped (Mbps)', data: hist.map(h => h.dropped_mbps), color: '#ef4444' }
      ], { yTitle: 'Queue / Rate', animate: false });
    } catch (err) {
      console.error('Queue inspector refresh error:', err);
    }
  }

  function wireSimulatorExtensions() {
    // Normal & Surge preset buttons
    document.getElementById('btnPresetNormal')?.addEventListener('click', async () => {
      await fetch('/api/traffic/configure', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario: 'normal' })
      });
      await GPARApp.fetchTopology?.();
      await GPARApp.fetchStatus?.();
    });

    document.getElementById('btnPresetSurge')?.addEventListener('click', async () => {
      await fetch('/api/traffic/configure', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario: 'surge' })
      });
      await GPARApp.fetchTopology?.();
      await GPARApp.fetchStatus?.();
    });

    // AI Control Centre on /simulator
    const pushAiConfig = async () => {
      const master = document.getElementById('simMasterAiSwitch');
      const comp = {};
      document.querySelectorAll('.sim-ai-comp').forEach(cb => {
        comp[cb.dataset.comp] = cb.checked;
      });
      const res = await fetch('/api/ai/configure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ai_enabled: master ? master.checked : true,
          components: comp
        })
      });
      const data = await res.json();
      if (data.status === 'success') {
        updateSimAiPanelUI(data.ai_state);
      }
    };

    document.getElementById('simMasterAiSwitch')?.addEventListener('change', pushAiConfig);
    document.querySelectorAll('.sim-ai-comp').forEach(cb => cb.addEventListener('change', pushAiConfig));

    // Queue link selector
    document.getElementById('simQueueLinkSelect')?.addEventListener('change', (e) => {
      refreshSimQueueInspector(e.target.value, null);
    });

    // Sync inspector with canvas selections
    window.addEventListener('object-selected', (e) => {
      const detail = e.detail || {};
      if (detail.type === 'link' && detail.id) {
        refreshSimQueueInspector(detail.id, null);
      } else if (detail.type === 'node' && detail.id) {
        refreshSimQueueInspector(null, detail.id);
      }
    });

    refreshSimQueueInspector();
  }

  // Override fetchStatus cleanly to update synced UI
  GPARApp.fetchStatus = async function () {
    let data = null;
    if (origFetchStatus) {
      data = await origFetchStatus();
    }
    try {
      const res = await fetch('/api/status');
      const statusData = await res.json();
      syncOverviewAndSimulatorFromStatus(statusData);
    } catch (e) {
      // ignore transient error
    }
    return data;
  };

  // Override updateDashboardFromStep cleanly
  GPARApp.updateDashboardFromStep = function (stepData) {
    if (origUpdateFromStep) origUpdateFromStep(stepData);
    if (stepData?.ai_state) updateSimAiPanelUI(stepData.ai_state);
    refreshSimQueueInspector();
  };

  GPARApp.init = async function (page) {
    await origInit(page);
    if (page === 'simulator') {
      wireSimulatorExtensions();
    }
    await GPARApp.fetchStatus();
  };
})();


// Populate extended Live Lab research history on /reports
document.addEventListener('DOMContentLoaded', async () => {
  const labBody = document.getElementById('liveLabHistoryBody');
  if (!labBody) return;
  try {
    const res = await fetch('/api/reports/research_history');
    const data = await res.json();
    const sessions = data.live_lab_sessions || [];
    labBody.innerHTML = sessions.map(s => `
      <tr>
        <td class="font-monospace text-cyan">${s.session_id}</td>
        <td>${s.timestamp}</td>
        <td>${s.topology}</td>
        <td>${s.scenario} (${s.intensity})</td>
        <td class="font-monospace">${s.seed}</td>
        <td class="font-monospace">${s.total_steps}</td>
        <td><span class="badge bg-info text-dark fw-bold">${(s.best_algorithm || '--').toUpperCase()}</span></td>
      </tr>
    `).join('') || '<tr><td colspan="7" class="text-center text-muted">No completed Live Lab runs recorded yet. Reset or finish a run on /live-lab to save.</td></tr>';
  } catch (e) {
    // ignore
  }
});


// Wire /gpar AI Control Centre + Explainable AI Decision Feed + dynamic Benchmark table support
(function () {
  if (typeof GPARApp === 'undefined') return;

  function syncGparPageExtensions(statusData) {
    if (!statusData) return;
    const gparSwitch = document.getElementById('gparMasterAiSwitch');
    if (gparSwitch && statusData.ai_state) {
      const st = statusData.ai_state;
      gparSwitch.checked = !!st.ai_enabled;
      const lbl = document.getElementById('gparMasterAiLabel');
      const formula = document.getElementById('gparEffectiveFormula');
      const modeText = document.getElementById('gparAiModeText');
      if (lbl) lbl.innerText = st.ai_enabled ? 'AI Routing: ON' : 'AI Routing: OFF (Static)';
      if (formula) formula.innerText = st.effective_formula || 'φ(u,v) = αU + βÛ + γC + δB';
      if (modeText) modeText.innerText = st.active_routing_mode || '';
      const comp = st.components || {};
      document.querySelectorAll('.gpar-ai-comp').forEach(cb => {
        if (cb.dataset.comp in comp) cb.checked = !!comp[cb.dataset.comp];
        cb.disabled = !st.ai_enabled;
      });
    }

    const feedBody = document.getElementById('gparDecisionFeedBody');
    if (feedBody && Array.isArray(statusData.decision_feed)) {
      feedBody.innerHTML = statusData.decision_feed.map(d => `
        <tr>
          <td class="font-monospace text-info">T${d.tick}</td>
          <td><span class="badge bg-dark border border-secondary text-cyan">${d.event_type}</span></td>
          <td class="font-monospace text-white">${d.target}</td>
          <td class="font-monospace small">${d.prev_state} → <span class="text-info">${d.new_state}</span></td>
          <td class="small text-muted">${d.reason}</td>
        </tr>
      `).join('') || '<tr><td colspan="5" class="text-center text-muted">Run simulation steps to populate AI decisions.</td></tr>';
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const gparSwitch = document.getElementById('gparMasterAiSwitch');
    if (gparSwitch) {
      const pushGparAi = async () => {
        const comp = {};
        document.querySelectorAll('.gpar-ai-comp').forEach(cb => { comp[cb.dataset.comp] = cb.checked; });
        const res = await fetch('/api/ai/configure', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ai_enabled: gparSwitch.checked, components: comp })
        });
        const payload = await res.json();
        if (payload.status === 'success') {
          syncGparPageExtensions(payload);
          GPARApp.loadGparPageData?.();
        }
      };
      gparSwitch.addEventListener('change', pushGparAi);
      document.querySelectorAll('.gpar-ai-comp').forEach(cb => cb.addEventListener('change', pushGparAi));
    }
  });

  const prevFetch = GPARApp.fetchStatus.bind(GPARApp);
  GPARApp.fetchStatus = async function () {
    const out = await prevFetch();
    try {
      const res = await fetch('/api/status');
      const st = await res.json();
      syncGparPageExtensions(st);
    } catch (e) {}
    return out;
  };
})();
