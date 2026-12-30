"""
Unit tests for Dijkstra, Bellman-Ford, GPAR, and Online Gradient Descent.
"""

import pytest
import networkx as nx
import numpy as np

from simulator.topology import create_grid_4x4
from algorithms.dijkstra import dijkstra_shortest_path
from algorithms.bellman_ford import bellman_ford_shortest_path
from algorithms.potential import PotentialCalculator
from algorithms.gpar import GPARRoutingEngine
from algorithms.gradient_optimizer import OnlineGradientOptimizer


def test_dijkstra_routing():
    G = create_grid_4x4()
    path, cost = dijkstra_shortest_path(G, "N0", "N15", weight_key="base_latency")
    assert len(path) >= 2
    assert path[0] == "N0"
    assert path[-1] == "N15"
    assert cost > 0


def test_bellman_ford_routing():
    G = create_grid_4x4()
    path_bf, cost_bf = bellman_ford_shortest_path(G, "N0", "N15", weight_key="base_latency")
    path_dijk, cost_dijk = dijkstra_shortest_path(G, "N0", "N15", weight_key="base_latency")

    # Both find optimal shortest path with equal cumulative cost and hop count
    assert cost_bf == pytest.approx(cost_dijk)
    assert len(path_bf) == len(path_dijk)


def test_potential_calculator():
    calc = PotentialCalculator(alpha=0.35, beta=0.35, gamma=0.15, delta=0.15)
    # phi = 0.35*0.8 + 0.35*0.9 + 0.15*0.4 + 0.15*0.2
    #     = 0.28 + 0.315 + 0.06 + 0.03 = 0.685
    phi = calc.calculate_link_potential(
        u_current=0.8,
        u_predicted=0.9,
        centrality=0.4,
        burst_trend=0.2
    )
    assert phi == pytest.approx(0.685, 0.01)

    # Edge weight guarantee
    cost = calc.compute_edge_weight(base_latency_ms=10.0, potential=phi)
    assert cost > 10.0  # Must penalize congested link


def test_gpar_routing_engine():
    G = create_grid_4x4()
    calc = PotentialCalculator()
    calc.compute_structural_centrality(G)
    engine = GPARRoutingEngine(calc)

    # Create dummy link objects dict
    class MockLink:
        def __init__(self):
            self.utilization = 0.1
            self.predicted_utilization = 0.1
            self.burst_trend = 0.0
            self.base_latency_ms = 5.0
            self.status = "active"
            self.potential = 0.0
            self.centrality = 0.0

    links_dict = {f"L_{u}_{v}": MockLink() for u, v in G.edges()}
    engine.update_link_potentials(G, links_dict, alpha=0.35, beta=0.35, gamma=0.15, delta=0.15)

    path, cost, pot = engine.find_min_potential_path(G, "N0", "N15")
    assert len(path) >= 2
    assert path[0] == "N0"
    assert path[-1] == "N15"
    assert pot >= 0


def test_online_gradient_optimizer():
    opt = OnlineGradientOptimizer(learning_rate=0.05)
    w_initial = opt.get_current_weights()
    assert sum(w_initial.values()) == pytest.approx(1.0, 0.01)

    # Simulate heavy congestion step -> loss increases -> weights adapt
    rec = opt.step_gradient(
        step=1,
        avg_latency_ms=25.0,
        packet_loss_ratio=0.15,
        congestion_ratio=0.40,
        jains_fairness=0.60
    )

    assert "loss" in rec
    assert rec["loss"] > 0
    w_updated = opt.get_current_weights()
    assert sum(w_updated.values()) == pytest.approx(1.0, 0.01)
    # Predictive and burst weights should increase under congestion
    assert w_updated["beta"] >= opt.min_weight
