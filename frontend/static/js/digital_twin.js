/**
 * Predictive Network Digital Twin Controller
 */

const DigitalTwinController = {
  visCurrent: null,
  visFuture: null,
  lastRecommendedStrategy: null,

  async init() {
    this.visCurrent = new NetworkVisualizer('canvasTwinCurrent', 'tipTwinCurrent', {
      instanceId: 'twin_current',
      emitWindowEvents: false,
      readOnly: true
    });
    this.visFuture = new NetworkVisualizer('canvasTwinFuture', 'tipTwinFuture', {
      instanceId: 'twin_future',
      emitWindowEvents: false,
      readOnly: true
    });

    document.getElementById('btnRunTwinForecast')?.addEventListener('click', () => this.runForecast(null));
    document.getElementById('twinHorizonSelect')?.addEventListener('change', () => this.runForecast(null));
    document.getElementById('twinSourceSelect')?.addEventListener('change', () => this.runForecast(null));

    document.getElementById('btnRunWhatIf')?.addEventListener('click', () => {
      const whatIf = {
        traffic_multiplier: parseFloat(document.getElementById('whatIfTrafficMult').value || '1.0'),
      };
      const aiSel = document.getElementById('whatIfAiEnabled').value;
      if (aiSel === 'true') whatIf.ai_enabled = true;
      else if (aiSel === 'false') whatIf.ai_enabled = false;
      const failL = document.getElementById('whatIfFailLink').value;
      if (failL) whatIf.fail_link_id = failL;
      const bwL = document.getElementById('whatIfBwLink').value;
      if (bwL) {
        whatIf.bandwidth_reduce_link_id = bwL;
        whatIf.bandwidth_scale = 0.5;
      }
      this.runForecast(whatIf);
    });

    document.getElementById('btnResetWhatIf')?.addEventListener('click', () => {
      document.getElementById('whatIfTrafficMult').value = '1.0';
      document.getElementById('whatIfAiEnabled').value = 'unchanged';
      document.getElementById('whatIfFailLink').value = '';
      document.getElementById('whatIfBwLink').value = '';
      this.runForecast(null);
    });

    document.getElementById('btnApplyRecommendedRoute')?.addEventListener('click', async () => {
      if (!this.lastRecommendedStrategy) return;
      const res = await fetch('/api/digital_twin/apply_recommendation', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: 'main', strategy: this.lastRecommendedStrategy })
      });
      const data = await res.json();
      if (data.status === 'success') {
        alert(`Applied Digital Twin recommended strategy (${this.lastRecommendedStrategy}) to Primary Simulator.`);
      } else {
        alert(data.message || 'Could not apply recommendation');
      }
    });

    await this.runForecast(null);
  },

  async runForecast(whatIf = null) {
    const source = document.getElementById('twinSourceSelect').value;
    const horizon = parseInt(document.getElementById('twinHorizonSelect').value, 10);
    const res = await fetch('/api/digital_twin/forecast', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source, horizon_ticks: horizon, what_if: whatIf })
    });
    const payload = await res.json();
    if (payload.status === 'success') {
      this.renderBundle(payload.forecast);
    }
  },

  renderBundle(b) {
    document.getElementById('twinHorizonBadge').innerText = `Horizon: +${b.horizon_ticks} ticks (+${b.horizon_seconds}s)`;
    document.getElementById('twinUncertaintyBadge').innerText = `Recursive Forecast Uncertainty: ±${b.uncertainty_band_pct}%`;
    document.getElementById('twinHypotheticalBadge').style.display = b.is_hypothetical ? 'inline-block' : 'none';
    document.getElementById('twinCurTickBadge').innerText = `Observed Tick ${b.base_tick}`;
    document.getElementById('twinFutTickBadge').innerText = `Forecast Tick ${b.target_tick}`;

    // Populate link dropdowns
    const links = b.current?.snapshot?.links || [];
    ['whatIfFailLink', 'whatIfBwLink'].forEach(selId => {
      const sel = document.getElementById(selId);
      if (sel) {
        const cur = sel.value;
        sel.innerHTML = '<option value="">None</option>' + links.map(l =>
          `<option value="${l.id}" ${l.id === cur ? 'selected' : ''}>${l.id} (${l.capacity_mbps}M)</option>`
        ).join('');
      }
    });

    // Render dual graphs
    if (this.visCurrent) {
      const f0 = b.current?.flows?.[0];
      this.visCurrent.setHighlightedPath(f0?.path || []);
      this.visCurrent.updateData(b.current.snapshot, b.current.snapshot.links, b.current.flows);
    }
    if (this.visFuture) {
      const f0 = b.twin?.flows?.[0];
      this.visFuture.setHighlightedPath(f0?.path || []);
      this.visFuture.updateData(b.twin.snapshot, b.twin.snapshot.links, b.twin.flows);
    }

    const renderM = (elId, m) => {
      const el = document.getElementById(elId);
      if (!el || !m) return;
      el.innerHTML = `
        <div class="col-3"><div class="text-dim">Latency</div><strong class="text-cyan">${(m.avg_latency_ms || 0).toFixed(2)}ms</strong></div>
        <div class="col-3"><div class="text-dim">Loss</div><strong class="text-danger">${(m.packet_loss_pct || 0).toFixed(2)}%</strong></div>
        <div class="col-3"><div class="text-dim">Thruput</div><strong class="text-success">${(m.total_throughput_mbps || 0).toFixed(0)}M</strong></div>
        <div class="col-3"><div class="text-dim">Congestion</div><strong class="text-warning">${(m.congestion_pct || 0).toFixed(1)}%</strong></div>
      `;
    };
    renderM('twinCurrentMetrics', b.current.metrics);
    renderM('twinFutureMetrics', b.twin.metrics);

    // Warning Cards
    const wBox = document.getElementById('twinWarningCards');
    if (wBox) {
      wBox.innerHTML = (b.warning_cards || []).map(w => `
        <div class="p-2 mb-1 rounded border ${w.severity === 'critical' ? 'border-danger' : 'border-warning'} small" style="background:rgba(15,23,42,0.8);">
          <strong class="${w.severity === 'critical' ? 'text-danger' : 'text-warning'}">${w.link_id}:</strong> ${w.message}
        </div>
      `).join('') || '<div class="p-2 rounded border border-success small text-success">No congestion spikes or buffer overflows forecasted within this horizon.</div>';
    }

    // Candidate Routes
    const cr = b.candidate_routes || {};
    this.lastRecommendedStrategy = cr.recommended_strategy;
    const applyBtn = document.getElementById('btnApplyRecommendedRoute');
    if (applyBtn) {
      applyBtn.disabled = !this.lastRecommendedStrategy;
    }
    const cBody = document.getElementById('twinCandidateTable');
    if (cBody) {
      cBody.innerHTML = (cr.candidates || []).map((c, idx) => `
        <tr class="${idx === 0 ? 'table-success' : ''}">
          <td class="fw-bold">${c.label}</td>
          <td class="font-monospace">${(c.selected_path || []).join(' → ') || 'Unreachable'}</td>
          <td class="font-monospace">${c.avg_latency_ms.toFixed(2)} ms</td>
          <td class="font-monospace">${c.queue_occupancy_pct.toFixed(1)}%</td>
          <td class="font-monospace">${c.packet_loss_pct.toFixed(2)}%</td>
          <td class="font-monospace text-cyan fw-bold">${c.objective_score.toFixed(4)}</td>
        </tr>
      `).join('');
    }

    // Congestion Map
    const mBody = document.getElementById('twinCongestionMapBody');
    if (mBody) {
      mBody.innerHTML = (b.congestion_map || []).map(row => `
        <tr class="${row.category === 'newly_congested' || row.category === 'persistently_congested' ? 'table-danger' : ''}">
          <td class="font-monospace text-white">${row.link_id}</td>
          <td class="font-monospace">${row.current_util_pct.toFixed(1)}%</td>
          <td class="font-monospace text-warning">${row.predicted_util_pct.toFixed(1)}% <span class="text-dim">(${row.range_low_pct}–${row.range_high_pct}%)</span></td>
          <td class="font-monospace">${row.predicted_buffer_pct.toFixed(1)}%</td>
          <td><span class="badge bg-dark border border-secondary text-info">${row.category.replace('_', ' ')}</span></td>
        </tr>
      `).join('');
    }

    // Validation Ledger
    const vBody = document.getElementById('twinValidationBody');
    const hist = b.validation_history || [];
    if (vBody && hist.length > 0) {
      vBody.innerHTML = [...hist].reverse().map(v => `
        <tr>
          <td class="font-monospace">T${v.created_at_tick}</td>
          <td class="font-monospace text-info">T${v.target_tick}</td>
          <td class="font-monospace">+${v.horizon_ticks}</td>
          <td class="font-monospace">${v.predicted_mean_util_pct}%</td>
          <td class="font-monospace">${v.observed_mean_util_pct}%</td>
          <td class="font-monospace text-cyan">${v.mae_pct}%</td>
          <td class="font-monospace">${v.rmse_pct}%</td>
          <td class="font-monospace text-success">${v.warning_accuracy_pct}%</td>
          <td><span class="badge ${v.routing_changed_during_horizon ? 'bg-warning text-dark' : 'bg-success'}">${v.routing_changed_during_horizon ? 'Routing Changed' : 'Unchanged Routing'}</span></td>
        </tr>
      `).join('');
    }
  }
};

document.addEventListener('DOMContentLoaded', () => DigitalTwinController.init());
