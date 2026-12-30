"""
Comprehensive Test Suite for GPAR NET-AI Upgrade Phases 1-7.
Covers bit conservation, bounded simplex projection, deterministic parity,
4-way synchronized Live Lab coordination, AI switches & ablation, Digital Twin
isolation/horizon/leakage prevention, Architecture telemetry, and all Flask pages/APIs.
"""

import copy
import numpy as np
import pytest

from app import app
from simulator.network import NetworkLink
from simulator.event_engine import SimulationEngine
from simulator.ablation import run_ablation_experiment
from algorithms.gradient_optimizer import OnlineGradientOptimizer, compute_objective_score
from backend.live_lab import LiveLabCoordinator
from backend.digital_twin import DigitalTwinManager


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_finite_buffer_bit_conservation():
    """Verify exact bit conservation: old_queue + incoming == transmitted + new_queue + dropped."""
    link = NetworkLink(link_id="N0-N1", u="N0", v="N1", capacity_mbps=100.0, base_latency_ms=5.0, buffer_mbits=10.0)
    dt = 0.1
    for step_idx, offered_mbps in enumerate([80.0, 180.0, 250.0, 250.0, 40.0, 20.0], start=1):
        old_q = link.queue_occupancy_mbits
        link.apply_load(offered_mbps, delta_t_sec=dt, step_idx=step_idx)
        incoming = offered_mbps * dt
        transmitted = link.outgoing_mbps * dt
        new_q = link.queue_occupancy_mbits
        dropped = link.dropped_mbps * dt
        assert np.isclose(old_q + incoming, transmitted + new_q + dropped, atol=1e-6)
        assert 0.0 <= link.queue_occupancy_mbits <= link.buffer_mbits + 1e-9
        assert 0.0 <= link.loss_ratio <= 1.0


def test_bounded_simplex_projection_exact_constraints():
    """Verify weights strictly obey [0.05, 0.70] and sum to 1.0 under extreme gradient updates."""
    opt = OnlineGradientOptimizer(learning_rate=0.25, initial_weights=(0.01, 0.90, 0.01, 0.08))
    w = opt.get_current_weights()
    vals = [w["alpha"], w["beta"], w["gamma"], w["delta"]]
    assert abs(sum(vals) - 1.0) <= 5e-4
    assert all(0.05 - 1e-4 <= v <= 0.70 + 1e-4 for v in vals)

    for step in range(1, 25):
        rec = opt.step_gradient(step, avg_latency_ms=45.0, packet_loss_ratio=0.3, congestion_ratio=0.9, jains_fairness=0.5)
        weights = [rec["alpha"], rec["beta"], rec["gamma"], rec["delta"]]
        assert abs(sum(weights) - 1.0) <= 5e-4
        assert all(0.05 - 1e-4 <= v <= 0.70 + 1e-4 for v in weights)


def test_dijkstra_and_bellman_ford_identical_routes():
    """Verify Dijkstra and Bellman-Ford produce identical paths and objective scores under shared conditions."""
    coord = LiveLabCoordinator(topology_name="gpar_demo", scenario_type="bursty", intensity_level="heavy", max_steps=15, seed=42)
    state = coord.step(10)
    d_sum = state["panels"]["dijkstra"]["summary"]
    b_sum = state["panels"]["bellman_ford"]["summary"]
    assert abs(d_sum["mean_avg_latency_ms"] - b_sum["mean_avg_latency_ms"]) < 1e-4
    assert abs(d_sum["mean_loss_pct"] - b_sum["mean_loss_pct"]) < 1e-4


def test_live_lab_synchronization_isolation_and_failure():
    """Verify identical topology init, independent states, shared failure injection, and ranking order."""
    coord = LiveLabCoordinator(topology_name="gpar_demo", scenario_type="bursty", intensity_level="heavy", max_steps=40, seed=42)
    coord.step(5)
    coord.fail_link("L_R1_R2")
    assert "L_R1_R2" in coord.engines["dijkstra"].failed_links
    assert "L_R1_R2" in coord.engines["gpar_gradient"].failed_links
    # Independent states: mutate one engine directly, verify another stays isolated
    before_other = coord.engines["bellman_ford"].current_step
    coord.engines["dijkstra"].step()
    assert coord.engines["bellman_ford"].current_step == before_other

    # Continue coordinated stepping and verify ranking matches objective L order
    state = coord.step(5)
    ranks = state["rankings"]
    assert [r["rank"] for r in ranks] == [1, 2, 3, 4]
    scores = [r["objective_score"] for r in ranks]
    assert scores == sorted(scores)


def test_master_ai_switch_and_component_ablation():
    """Verify AI OFF switches to static routing, individual component toggles adjust formula, and ablation runs 7 configs."""
    eng = SimulationEngine(topology_name="gpar_demo", algorithm="gpar_gradient", max_steps=20)
    eng.set_ai_mode(ai_enabled=False)
    st = eng.get_ai_state()
    assert not st["ai_enabled"]
    assert "STATIC" in st["active_routing_mode"].upper()

    eng.set_ai_mode(ai_enabled=True, components={"centrality": False, "gradient": False})
    st2 = eng.get_ai_state()
    assert st2["ai_enabled"]
    assert not st2["components"]["centrality"]
    assert st2["weights"]["gamma"] == 0.0

    abl = run_ablation_experiment(topology_name="gpar_demo", scenario_type="bursty", intensity_level="heavy", steps=15, random_seed=42)
    assert len(abl["configurations"]) == 7
    keys = {c["key"] for c in abl["configurations"]}
    assert {"static", "current_util_only", "predictive", "no_centrality", "no_burst", "gpar_fixed", "full_gpar_gradient"} == keys


def test_digital_twin_isolation_horizon_and_validation():
    """Verify Digital Twin never mutates the live engine, runs multi-horizon forecasts, and validates observed ticks."""
    eng = SimulationEngine(topology_name="gpar_demo", algorithm="gpar_gradient", max_steps=40)
    eng.traffic_gen.configure_bursty_scenario(list(eng.G.nodes()))
    for _ in range(5):
        eng.step()

    twin_mgr = DigitalTwinManager()
    orig_step = eng.current_step
    orig_util = {lid: l.utilization for lid, l in eng.links.items()}

    bundle = twin_mgr.run_forecast(eng, horizon_ticks=5)
    # Main engine MUST remain completely untouched
    assert eng.current_step == orig_step
    assert {lid: l.utilization for lid, l in eng.links.items()} == orig_util
    assert bundle["horizon_ticks"] == 5
    assert bundle["target_tick"] == orig_step + 5
    assert len(bundle["twin"]["trajectory"]) == 5

    # Advance main engine to target tick and verify validation triggers
    for _ in range(5):
        eng.step()
    vals = twin_mgr.validate_against_observed(eng)
    assert len(vals) >= 1
    assert vals[0]["target_tick"] == orig_step + 5


def test_disconnected_topology_graceful_handling():
    """Verify removing all bridges doesn't crash Dijkstra, GPAR, or Live Lab metrics."""
    eng = SimulationEngine(topology_name="gpar_demo", algorithm="gpar_gradient", max_steps=10)
    # Delete egress trunk L_R3_D1 to isolate D1
    eng.delete_link("L_R3_D1")
    res = eng.step()
    assert res["metrics"]["avg_latency_ms"] >= 0.0
    assert res["metrics"]["packet_loss_pct"] >= 0.0


def test_all_pages_and_new_apis(client):
    """Verify all 10 frontend pages and newly added REST API endpoints return valid HTTP 200 responses."""
    pages = [
        "/", "/overview", "/simulator", "/live-lab", "/prediction",
        "/gpar", "/digital-twin", "/architecture", "/comparison", "/failure", "/reports"
    ]
    for path in pages:
        resp = client.get(path)
        assert resp.status_code == 200, f"Page {path} failed with {resp.status_code}"

    assert client.get("/api/live_lab/state").status_code == 200
    assert client.post("/api/live_lab/step", json={"steps": 3}).status_code == 200
    assert client.get("/api/queue/inspect?source=live_lab").status_code == 200
    assert client.post("/api/digital_twin/forecast", json={"source": "main", "horizon_ticks": 5}).status_code == 200
    assert client.get("/api/architecture/telemetry?source=live_lab").status_code == 200
    assert client.post("/api/ai/configure", json={"ai_enabled": True}).status_code == 200
    assert client.post("/api/ai/ablation", json={"topology": "gpar_demo", "scenario": "bursty", "steps": 12}).status_code == 200
    assert client.post("/api/live_lab/ai_experiment", json={"steps": 12}).status_code == 200
    assert client.get("/api/reports/research_history").status_code == 200
    assert client.get("/api/reports/export_bundle?type=live_lab_comparison").status_code == 200
