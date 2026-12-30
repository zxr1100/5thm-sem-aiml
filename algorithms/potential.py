"""
GPAR Potential Calculator.
Implements the core dynamic link potential formula:
φ(u, v) = α·U + β·Û + γ·C + δ·B

Where:
- U: Current link utilization in [0, 1]
- Û: Predicted link utilization in [0, 1]
- C: Structural Centrality in [0, 1] (Edge Betweenness)
- B: Burst Trend in [0, 1]
- α, β, γ, δ: Adaptive weights
"""

import networkx as nx
import numpy as np
from typing import Dict, Any, Tuple


class PotentialCalculator:
    """Computes dynamic link potential and edge costs for GPAR."""

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 0.35,
        gamma: float = 0.15,
        delta: float = 0.15,
        kappa: float = 4.0,
    ):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.kappa = float(kappa)
        self.cached_centrality: Dict[Tuple[str, str], float] = {}

    def compute_structural_centrality(self, G: nx.Graph):
        """
        Calculates Edge Betweenness Centrality for all links in the topology.
        Supports both undirected and directed links; normalized to [0, 1].
        High centrality indicates structural bridges/hubs.
        """
        has_directed = any(
            data.get("status", "active") == "active" and data.get("directed", False)
            for _, _, data in G.edges(data=True)
        )

        if has_directed:
            active_subgraph = nx.DiGraph()
            for node in G.nodes():
                active_subgraph.add_node(node)
            for u, v, data in G.edges(data=True):
                if data.get("status", "active") != "active":
                    continue
                if data.get("directed", False):
                    src = data.get("directed_from", u)
                    dst = data.get("directed_to", v)
                    active_subgraph.add_edge(src, dst)
                else:
                    active_subgraph.add_edge(u, v)
                    active_subgraph.add_edge(v, u)
        else:
            active_subgraph = nx.Graph()
            for node in G.nodes():
                active_subgraph.add_node(node)
            for u, v, data in G.edges(data=True):
                if data.get("status", "active") == "active":
                    active_subgraph.add_edge(u, v)

        if active_subgraph.number_of_edges() == 0:
            self.cached_centrality.clear()
            return

        raw_ebc = nx.edge_betweenness_centrality(active_subgraph, normalized=True)
        max_val = max(raw_ebc.values()) if raw_ebc else 1.0
        max_val = max_val if max_val > 0 else 1.0

        self.cached_centrality.clear()
        for (u, v), val in raw_ebc.items():
            norm_c = float(val / max_val)
            self.cached_centrality[(u, v)] = norm_c
            if not has_directed:
                self.cached_centrality[(v, u)] = norm_c

    def get_centrality(self, u: str, v: str) -> float:
        """Retrieve precomputed structural centrality for edge (u, v)."""
        return self.cached_centrality.get((u, v), self.cached_centrality.get((v, u), 0.1))

    def calculate_link_potential(
        self,
        u_current: float,
        u_predicted: float,
        centrality: float,
        burst_trend: float,
        alpha: float = None,
        beta: float = None,
        gamma: float = None,
        delta: float = None,
    ) -> float:
        """
        Compute φ(u, v) = αU + βÛ + γC + δB
        Ensures value is normalized and non-negative.
        """
        a = self.alpha if alpha is None else alpha
        b = self.beta if beta is None else beta
        g = self.gamma if gamma is None else gamma
        d = self.delta if delta is None else delta

        u = float(np.clip(u_current, 0.0, 1.0))
        u_hat = float(np.clip(u_predicted, 0.0, 1.0))
        c = float(np.clip(centrality, 0.0, 1.0))
        burst = float(np.clip(burst_trend, 0.0, 1.0))

        potential = (a * u) + (b * u_hat) + (g * c) + (d * burst)
        return float(np.clip(potential, 0.0, 2.0))

    def compute_edge_weight(
        self,
        base_latency_ms: float,
        potential: float,
        is_failed: bool = False
    ) -> float:
        """
        Compute potential-weighted routing cost for Dijkstra:
        Cost = base_latency * (1 + kappa * phi)
        If failed, returns infinity.
        """
        if is_failed:
            return float("inf")

        # Guaranteed strictly positive edge weight
        cost = base_latency_ms * (1.0 + self.kappa * potential)
        return float(max(0.1, cost))

