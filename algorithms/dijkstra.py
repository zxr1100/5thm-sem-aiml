"""
Classical Dijkstra Routing Algorithm.
Calculates shortest path using static link metrics (propagation latency).
Uses deterministic lexicographical tie-breaking on equal-cost paths so
baseline comparisons against Bellman-Ford are 100% consistent.
"""

import heapq
import networkx as nx
from typing import Dict, List, Optional, Tuple


def dijkstra_shortest_path(
    G: nx.Graph,
    source: str,
    target: str,
    weight_key: str = "base_latency"
) -> Tuple[List[str], float]:
    """
    Find shortest path from source to target using Dijkstra's algorithm.
    Excludes any link marked with status == 'failed' and respects directed links.
    """
    if source not in G or target not in G:
        return [], float("inf")
    if source == target:
        return [source], 0.0

    distances: Dict[str, float] = {node: float("inf") for node in G.nodes()}
    paths: Dict[str, List[str]] = {node: [] for node in G.nodes()}
    distances[source] = 0.0
    paths[source] = [source]

    # Priority queue stores (cost, path_tuple, node) for deterministic tie-breaking
    pq: List[Tuple[float, Tuple[str, ...], str]] = [(0.0, (source,), source)]
    visited = set()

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

            edge_weight = float(edge_data.get(weight_key, 1.0))
            new_dist = dist_u + edge_weight
            candidate_path = list(path_tuple_u) + [v]

            if (new_dist < distances[v] - 1e-7) or (
                abs(new_dist - distances[v]) <= 1e-7 and (not paths[v] or candidate_path < paths[v])
            ):
                distances[v] = new_dist
                paths[v] = candidate_path
                heapq.heappush(pq, (new_dist, tuple(candidate_path), v))

    if distances[target] == float("inf"):
        return [], float("inf")

    return paths[target], distances[target]
