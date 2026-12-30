"""
Classical Bellman-Ford Routing Algorithm.
Calculates shortest path using dynamic programming edge relaxation.
Uses deterministic lexicographical tie-breaking on equal-cost paths to
guarantee benchmark parity with Dijkstra.
"""

import networkx as nx
from typing import Dict, List, Tuple


def bellman_ford_shortest_path(
    G: nx.Graph,
    source: str,
    target: str,
    weight_key: str = "base_latency"
) -> Tuple[List[str], float]:
    """
    Find shortest path from source to target using Bellman-Ford algorithm.
    Excludes any link marked with status == 'failed' and respects directed links.
    """
    if source not in G or target not in G:
        return [], float("inf")
    if source == target:
        return [source], 0.0

    nodes = sorted(G.nodes())
    distances: Dict[str, float] = {node: float("inf") for node in nodes}
    paths: Dict[str, List[str]] = {node: [] for node in nodes}
    distances[source] = 0.0
    paths[source] = [source]

    # Build active directed edge list respecting directionality, deterministically sorted
    active_edges = []
    for u, v, data in G.edges(data=True):
        if data.get("status") != "failed":
            w = float(data.get(weight_key, 1.0))
            if data.get("directed"):
                src = data.get("directed_from", u)
                dst = data.get("directed_to", v)
                active_edges.append((src, dst, w))
            else:
                active_edges.append((u, v, w))
                active_edges.append((v, u, w))
    active_edges.sort(key=lambda e: (e[0], e[1]))

    # Relax edges |V| - 1 times
    num_nodes = len(nodes)
    for _ in range(num_nodes - 1):
        updated = False
        for u, v, w in active_edges:
            if distances[u] == float("inf") or v in paths[u]:
                continue
            new_dist = distances[u] + w
            candidate_path = paths[u] + [v]
            if (new_dist < distances[v] - 1e-7) or (
                abs(new_dist - distances[v]) <= 1e-7 and (not paths[v] or candidate_path < paths[v])
            ):
                distances[v] = new_dist
                paths[v] = candidate_path
                updated = True
        if not updated:
            break

    # Negative cycle check
    for u, v, w in active_edges:
        if distances[u] != float("inf") and distances[u] + w < distances[v] - 1e-7:
            raise ValueError("Negative weight cycle detected in network topology")

    if distances[target] == float("inf"):
        return [], float("inf")

    return paths[target], distances[target]
