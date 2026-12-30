"""
GPAR (Gradient-based Potential-Aware Routing) Core Engine.
Computes link potentials:
φ(u, v) = α·U + β·Û + γ·C + δ·B

Finds the minimum cumulative potential path, avoiding congestion hotspots,
burst surges, and critical structural bottlenecks.
"""

import heapq
import networkx as nx
from typing import Dict, Any, List, Optional, Tuple
from algorithms.potential import PotentialCalculator
from algorithms.dijkstra import dijkstra_shortest_path


class GPARRoutingEngine:
    """Implements GPAR-Prediction and GPAR-Gradient route selection."""

    def __init__(self, potential_calculator: PotentialCalculator):
        self.potential_calc = potential_calculator

    def update_link_potentials(
        self,
        G: nx.Graph,
        links_dict: Dict[str, Any],
        alpha: float,
        beta: float,
        gamma: float,
        delta: float,
    ):
        """
        Calculates dynamic potential phi(u, v) and assigns weighted edge cost
        to every communication link in the graph.
        """
        for u, v, data in G.edges(data=True):
            link_id = data.get("id", f"L_{u}_{v}")
            link_obj = links_dict.get(link_id)

            if not link_obj or link_obj.status == "failed":
                data["gpar_potential"] = 999.0
                data["gpar_cost"] = float("inf")
                if link_obj:
                    link_obj.potential = 999.0
                continue

            # Retrieve signals
            u_curr = link_obj.utilization
            u_pred = link_obj.predicted_utilization
            if data.get("directed"):
                c_u = data.get("directed_from", u)
                c_v = data.get("directed_to", v)
                centrality = self.potential_calc.get_centrality(c_u, c_v)
            else:
                centrality = self.potential_calc.get_centrality(u, v)
            burst = link_obj.burst_trend

            link_obj.centrality = centrality

            # Compute phi(u, v) = alpha*U + beta*U_hat + gamma*C + delta*B
            phi = self.potential_calc.calculate_link_potential(
                u_current=u_curr,
                u_predicted=u_pred,
                centrality=centrality,
                burst_trend=burst,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                delta=delta,
            )
            link_obj.potential = phi
            data["gpar_potential"] = phi

            # Edge cost = base_latency * (1 + kappa * phi)
            cost = self.potential_calc.compute_edge_weight(
                base_latency_ms=link_obj.base_latency_ms,
                potential=phi,
                is_failed=False
            )
            data["gpar_cost"] = cost

    def find_min_potential_path(
        self,
        G: nx.Graph,
        source: str,
        target: str,
    ) -> Tuple[List[str], float, float]:
        """
        Find minimum-potential route from source to destination using Dijkstra
        on potential-weighted edge costs.
        Returns: (path_nodes, cumulative_cost, cumulative_potential)
        """
        if source not in G or target not in G:
            return [], float("inf"), float("inf")
        if source == target:
            return [source], 0.0, 0.0

        distances: Dict[str, float] = {node: float("inf") for node in G.nodes()}
        predecessors: Dict[str, Optional[str]] = {node: None for node in G.nodes()}
        distances[source] = 0.0

        # Priority queue stores (cost, path_tuple, node) for deterministic tie-breaking
        pq = [(0.0, (source,), source)]
        visited = set()
        paths: Dict[str, List[str]] = {node: [] for node in G.nodes()}
        paths[source] = [source]

        while pq:
            dist_u, path_tuple_u, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)

            if u == target:
                break

            for v in sorted(G.neighbors(u)):
                edge_data = G.get_edge_data(u, v, default={})
                if edge_data.get("status") == "failed":
                    continue
                if edge_data.get("directed") and edge_data.get("directed_from") != u:
                    continue

                cost = float(edge_data.get("gpar_cost", 1.0))
                if cost == float("inf"):
                    continue

                new_dist = dist_u + cost
                candidate_path = list(path_tuple_u) + [v]
                if (new_dist < distances[v] - 1e-7) or (
                    abs(new_dist - distances[v]) <= 1e-7 and (not paths[v] or candidate_path < paths[v])
                ):
                    distances[v] = new_dist
                    paths[v] = candidate_path
                    heapq.heappush(pq, (new_dist, tuple(candidate_path), v))

        if distances[target] == float("inf"):
            return [], float("inf"), float("inf")

        path = paths[target]

        # Compute cumulative potential along chosen path
        cum_potential = 0.0
        for i in range(len(path) - 1):
            u_node, v_node = path[i], path[i + 1]
            e_data = G.get_edge_data(u_node, v_node, default={})
            cum_potential += float(e_data.get("gpar_potential", 0.0))

        return path, distances[target], cum_potential

    def compare_routes(
        self,
        G: nx.Graph,
        source: str,
        target: str
    ) -> Dict[str, Any]:
        """
        Compare traditional shortest path vs GPAR minimum-potential path
        for inspection on the UI.
        """
        # Traditional Dijkstra on base latency
        dijkstra_path, dijkstra_dist = dijkstra_shortest_path(G, source, target, weight_key="base_latency")

        # GPAR path on dynamic potential
        gpar_path, gpar_cost, gpar_pot = self.find_min_potential_path(G, source, target)

        # Compute Dijkstra path potential for comparison
        dijkstra_pot = 0.0
        for i in range(len(dijkstra_path) - 1):
            u_n, v_n = dijkstra_path[i], dijkstra_path[i+1]
            e_data = G.get_edge_data(u_n, v_n, default={})
            dijkstra_pot += float(e_data.get("gpar_potential", 0.0))

        return {
            "source": source,
            "target": target,
            "dijkstra": {
                "path": dijkstra_path,
                "base_latency_ms": round(dijkstra_dist, 2),
                "cumulative_potential": round(dijkstra_pot, 4),
                "hops": max(0, len(dijkstra_path) - 1),
            },
            "gpar": {
                "path": gpar_path,
                "weighted_cost": round(gpar_cost, 2),
                "cumulative_potential": round(gpar_pot, 4),
                "hops": max(0, len(gpar_path) - 1),
            },
            "chose_alternate_path": (dijkstra_path != gpar_path),
        }

