"""
Unit tests for traffic generator, link physics, event engine, and failure handling.
"""

import pytest
import networkx as nx
from simulator.network import NetworkLink
from simulator.traffic_generator import TrafficGenerator, TrafficFlow
from simulator.event_engine import SimulationEngine
from simulator.metrics import calculate_jains_fairness


def test_link_queue_physics():
    link = NetworkLink(
        link_id="L_test",
        u="N0",
        v="N1",
        capacity_mbps=100.0,
        base_latency_ms=5.0,
        buffer_mbits=10.0
    )

    # Moderate load (40 Mbps < 100 Mbps)
    res1 = link.apply_load(40.0, delta_t_sec=0.1)
    assert res1["loss_ratio"] == 0.0
    assert link.utilization == 0.4
    assert res1["latency_ms"] >= 5.0

    # Overload (150 Mbps > 100 Mbps)
    for _ in range(5):
        res2 = link.apply_load(150.0, delta_t_sec=0.1)
    assert link.utilization == 1.0
    assert link.queue_occupancy_mbits > 0.0
    assert res2["latency_ms"] > res1["latency_ms"]


def test_traffic_generator_hotspot():
    tg = TrafficGenerator()
    nodes = [f"N{i}" for i in range(16)]
    tg.configure_hotspot_scenario(nodes, hotspot_node="N5")

    assert len(tg.flows) == 12
    for fid, flow in tg.flows.items():
        assert flow.destination == "N5"
        rate = flow.compute_rate_at_step(1)
        assert rate > 0.0


def test_traffic_bursty():
    tg = TrafficGenerator()
    nodes = ["N0", "N1", "N2", "N3"]
    tg.configure_bursty_scenario(nodes, num_flows=2)
    demands = tg.step(1)
    assert len(demands) == 2


def test_jains_fairness():
    # Equal throughput -> J = 1.0
    assert calculate_jains_fairness([50.0, 50.0, 50.0, 50.0]) == pytest.approx(1.0, 0.001)
    # Skewed throughput -> J < 1.0
    unfair = calculate_jains_fairness([100.0, 1.0, 1.0, 1.0])
    assert unfair < 0.6


def test_event_engine_stepping():
    engine = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient")
    step_data = engine.step()

    assert step_data["step"] == 1
    assert "metrics" in step_data
    assert "links" in step_data
    assert "flows" in step_data
    assert step_data["metrics"]["avg_latency_ms"] > 0


def test_link_failure_and_restoration():
    engine = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient")
    link_id = list(engine.links.keys())[0]

    # Inject failure
    assert engine.fail_link(link_id) is True
    assert link_id in engine.failed_links
    assert engine.links[link_id].status == "failed"

    # Step simulation with failure
    step_with_fail = engine.step()
    assert link_id in step_with_fail["failed_links"]

    # Restore link
    assert engine.restore_link(link_id) is True
    assert link_id not in engine.failed_links
    assert engine.links[link_id].status == "active"


def test_simulation_duration_stop():
    engine = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient", max_steps=5)
    for expected_step in range(1, 5):
        res = engine.step()
        assert res["step"] == expected_step
        assert res["completed"] is False

    # 5th step completes the simulation
    res_final = engine.step()
    assert res_final["step"] == 5
    assert res_final["completed"] is True
    assert engine.is_completed() is True

    # Calling step again does not advance past max_steps
    res_extra = engine.step()
    assert res_extra["step"] == 5
    assert res_extra["completed"] is True


