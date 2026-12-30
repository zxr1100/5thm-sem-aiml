"""
Topology generator for the GPAR Network Simulator.
Supports:
1. 4x4 Grid Network
2. Random Erdős–Rényi Network
3. Scale-Free Barabási–Albert Network
4. Abilene Backbone Network (US Research Network)
5. GÉANT Backbone Network (Pan-European Research Network)
"""

import networkx as nx
import numpy as np
import random
from typing import Dict, Any, List, Tuple


def create_grid_4x4(default_capacity: float = 100.0) -> nx.Graph:
    """Create a 4x4 regular grid network (16 nodes, 24 bidirectional links)."""
    G = nx.grid_2d_graph(4, 4)
    mapping = {node: f"N{node[0]*4 + node[1]}" for node in G.nodes()}
    G = nx.relabel_nodes(G, mapping)

    # Set 2D positions for UI display (normalized 0 to 1000)
    for r in range(4):
        for c in range(4):
            node_id = f"N{r*4 + c}"
            G.nodes[node_id]["id"] = node_id
            G.nodes[node_id]["name"] = f"Router {node_id}"
            G.nodes[node_id]["x"] = 150 + c * 220
            G.nodes[node_id]["y"] = 100 + r * 150

    # Assign link properties
    link_idx = 0
    for u, v in G.edges():
        G.edges[u, v]["id"] = f"L_{u}_{v}"
        G.edges[u, v]["capacity"] = default_capacity
        G.edges[u, v]["base_latency"] = 5.0  # ms propagation delay
        G.edges[u, v]["status"] = "active"
        link_idx += 1

    return G


def create_erdos_renyi(n: int = 16, p: float = 0.28, seed: int = 42, default_capacity: float = 100.0) -> nx.Graph:
    """Create an Erdős–Rényi random network, guaranteed connected."""
    random.seed(seed)
    np.random.seed(seed)

    while True:
        raw_g = nx.erdos_renyi_graph(n=n, p=p, seed=random.randint(1, 99999))
        if nx.is_connected(raw_g):
            break

    G = nx.Graph()
    # Map nodes
    for i in range(n):
        node_id = f"N{i}"
        G.add_node(node_id, id=node_id, name=f"Node {i}")

    # Use spring layout for coordinates
    pos = nx.spring_layout(raw_g, seed=seed)
    for i in range(n):
        node_id = f"N{i}"
        G.nodes[node_id]["x"] = float(150 + (pos[i][0] + 1.0) * 350)
        G.nodes[node_id]["y"] = float(80 + (pos[i][1] + 1.0) * 230)

    for u, v in raw_g.edges():
        u_id = f"N{u}"
        v_id = f"N{v}"
        # distance based latency
        dx = G.nodes[u_id]["x"] - G.nodes[v_id]["x"]
        dy = G.nodes[u_id]["y"] - G.nodes[v_id]["y"]
        dist = np.sqrt(dx*dx + dy*dy)
        latency = float(max(2.0, round(dist / 50.0, 1)))

        G.add_edge(
            u_id, v_id,
            id=f"L_{u_id}_{v_id}",
            capacity=default_capacity,
            base_latency=latency,
            status="active"
        )

    return G


def create_barabasi_albert(n: int = 16, m: int = 2, seed: int = 42, default_capacity: float = 100.0) -> nx.Graph:
    """Create a Scale-Free Barabási–Albert network."""
    raw_g = nx.barabasi_albert_graph(n=n, m=m, seed=seed)
    G = nx.Graph()

    for i in range(n):
        node_id = f"N{i}"
        G.add_node(node_id, id=node_id, name=f"Hub {i}" if i < m*2 else f"Node {i}")

    # Circular/spring layout
    pos = nx.spring_layout(raw_g, k=0.5, iterations=50, seed=seed)
    for i in range(n):
        node_id = f"N{i}"
        G.nodes[node_id]["x"] = float(150 + (pos[i][0] + 1.0) * 350)
        G.nodes[node_id]["y"] = float(80 + (pos[i][1] + 1.0) * 230)

    for u, v in raw_g.edges():
        u_id = f"N{u}"
        v_id = f"N{v}"
        latency = float(random.choice([3.0, 4.5, 6.0, 8.0]))
        # Hub links get slightly more capacity
        cap = default_capacity * (1.5 if (u < 4 or v < 4) else 1.0)
        G.add_edge(
            u_id, v_id,
            id=f"L_{u_id}_{v_id}",
            capacity=cap,
            base_latency=latency,
            status="active"
        )

    return G


def create_abilene_backbone(default_capacity: float = 150.0) -> nx.Graph:
    """
    Create the classic Abilene US Backbone network (11 nodes, 14 links).
    Used extensively in Internet traffic engineering research literature.
    """
    G = nx.Graph()

    nodes_info = {
        "ATLA": {"name": "Atlanta", "x": 680, "y": 380},
        "CHIC": {"name": "Chicago", "x": 600, "y": 180},
        "DNVR": {"name": "Denver", "x": 370, "y": 240},
        "HSTN": {"name": "Houston", "x": 480, "y": 460},
        "IPLS": {"name": "Indianapolis", "x": 620, "y": 260},
        "KSCY": {"name": "Kansas City", "x": 490, "y": 270},
        "LOSA": {"name": "Los Angeles", "x": 120, "y": 370},
        "NYCM": {"name": "New York", "x": 820, "y": 170},
        "SNVA": {"name": "Sunnyvale", "x": 110, "y": 260},
        "STTL": {"name": "Seattle", "x": 160, "y": 100},
        "WASH": {"name": "Washington DC", "x": 780, "y": 250},
    }

    for nid, data in nodes_info.items():
        G.add_node(nid, id=nid, name=data["name"], x=data["x"], y=data["y"])

    # Real Abilene topology edges with realistic propagation latencies (ms)
    edges_info = [
        ("NYCM", "WASH", 4.0),
        ("NYCM", "CHIC", 14.0),
        ("WASH", "ATLA", 11.0),
        ("ATLA", "HSTN", 13.0),
        ("ATLA", "IPLS", 9.0),
        ("IPLS", "CHIC", 5.0),
        ("IPLS", "KSCY", 8.0),
        ("CHIC", "KSCY", 8.0),
        ("HSTN", "KSCY", 12.0),
        ("HSTN", "LOSA", 24.0),
        ("KSCY", "DNVR", 10.0),
        ("DNVR", "STTL", 21.0),
        ("DNVR", "SNVA", 18.0),
        ("STTL", "SNVA", 13.0),
        ("SNVA", "LOSA", 6.0),
    ]

    for u, v, lat in edges_info:
        G.add_edge(
            u, v,
            id=f"L_{u}_{v}",
            capacity=default_capacity,
            base_latency=lat,
            status="active"
        )

    return G


def create_geant_backbone(default_capacity: float = 150.0) -> nx.Graph:
    """
    Create the GÉANT Pan-European Research Backbone network (22 nodes, 36 links).
    """
    G = nx.Graph()

    nodes_info = {
        "LON": {"name": "London (UK)", "x": 300, "y": 200},
        "PAR": {"name": "Paris (FR)", "x": 330, "y": 290},
        "AMS": {"name": "Amsterdam (NL)", "x": 380, "y": 170},
        "BRU": {"name": "Brussels (BE)", "x": 360, "y": 230},
        "FRA": {"name": "Frankfurt (DE)", "x": 450, "y": 250},
        "GEN": {"name": "Geneva (CH)", "x": 420, "y": 370},
        "ZUR": {"name": "Zurich (CH)", "x": 470, "y": 350},
        "MIL": {"name": "Milan (IT)", "x": 490, "y": 420},
        "ROM": {"name": "Rome (IT)", "x": 540, "y": 510},
        "MAD": {"name": "Madrid (ES)", "x": 190, "y": 470},
        "LIS": {"name": "Lisbon (PT)", "x": 110, "y": 500},
        "VIE": {"name": "Vienna (AT)", "x": 590, "y": 320},
        "PRG": {"name": "Prague (CZ)", "x": 540, "y": 260},
        "WAR": {"name": "Warsaw (PL)", "x": 670, "y": 200},
        "BER": {"name": "Berlin (DE)", "x": 510, "y": 170},
        "CPH": {"name": "Copenhagen (DK)", "x": 490, "y": 90},
        "STO": {"name": "Stockholm (SE)", "x": 600, "y": 70},
        "OSL": {"name": "Oslo (NO)", "x": 480, "y": 30},
        "HEL": {"name": "Helsinki (FI)", "x": 720, "y": 60},
        "DUB": {"name": "Dublin (IE)", "x": 210, "y": 180},
        "BUD": {"name": "Budapest (HU)", "x": 640, "y": 370},
        "ZAG": {"name": "Zagreb (HR)", "x": 570, "y": 410},
    }

    for nid, data in nodes_info.items():
        G.add_node(nid, id=nid, name=data["name"], x=data["x"], y=data["y"])

    # GÉANT major interconnection links with realistic latencies (ms)
    edges_info = [
        ("DUB", "LON", 8.0),
        ("LON", "AMS", 7.0),
        ("LON", "PAR", 6.5),
        ("LON", "BRU", 7.0),
        ("PAR", "BRU", 5.0),
        ("PAR", "GEN", 9.0),
        ("PAR", "MAD", 18.0),
        ("MAD", "LIS", 9.0),
        ("AMS", "BRU", 4.0),
        ("AMS", "FRA", 8.0),
        ("AMS", "CPH", 12.0),
        ("BRU", "FRA", 6.5),
        ("FRA", "BER", 8.5),
        ("FRA", "PRG", 9.5),
        ("FRA", "ZUR", 7.0),
        ("FRA", "GEN", 9.0),
        ("GEN", "ZUR", 4.5),
        ("GEN", "MIL", 6.0),
        ("ZUR", "MIL", 5.5),
        ("ZUR", "VIE", 11.0),
        ("MIL", "ROM", 9.5),
        ("MIL", "ZAG", 10.0),
        ("BER", "WAR", 10.0),
        ("BER", "CPH", 7.0),
        ("CPH", "STO", 9.0),
        ("CPH", "OSL", 10.0),
        ("STO", "OSL", 8.0),
        ("STO", "HEL", 8.5),
        ("PRG", "WAR", 9.0),
        ("PRG", "VIE", 6.0),
        ("WAR", "VIE", 11.0),
        ("VIE", "BUD", 4.5),
        ("VIE", "ZAG", 7.5),
        ("BUD", "ZAG", 6.5),
        ("ROM", "ZAG", 12.0),
    ]

    for u, v, lat in edges_info:
        G.add_edge(
            u, v,
            id=f"L_{u}_{v}",
            capacity=default_capacity,
            base_latency=lat,
            status="active"
        )

    return G


def create_gpar_demo_network(default_capacity: float = 100.0) -> nx.Graph:
    """
    Create the GPAR Intelligent Routing Demonstration Network (8 routers, 12 links).
    Designed with:
    - Low-latency primary core route (R1 - R2 - R3, 100 Mbps bottleneck)
    - Higher-latency spare-capacity upper path (R1 - R4 - R3, 160 Mbps)
    - Higher-latency spare-capacity lower path (R1 - R5 - R3, 160 Mbps)
    - Direct ingress/backup bypass links for failure recovery
    """
    G = nx.Graph()

    nodes_info = {
        "S1": {"name": "Source Gateway 1", "x": 110, "y": 170},
        "S2": {"name": "Source Gateway 2", "x": 110, "y": 390},
        "R1": {"name": "Ingress Hub R1", "x": 280, "y": 280},
        "R2": {"name": "Primary Core R2", "x": 490, "y": 280},
        "R3": {"name": "Egress Hub R3", "x": 700, "y": 280},
        "R4": {"name": "Upper Bypass R4", "x": 490, "y": 100},
        "R5": {"name": "Lower Bypass R5", "x": 490, "y": 460},
        "D1": {"name": "Destination Server D1", "x": 870, "y": 280},
    }

    for nid, data in nodes_info.items():
        G.add_node(nid, id=nid, name=data["name"], x=data["x"], y=data["y"])

    # (u, v, base_latency_ms, capacity_mbps)
    edges_info = [
        ("S1", "R1", 2.0, 180.0),
        ("S2", "R1", 2.0, 180.0),
        ("S1", "R4", 6.5, 160.0),
        ("S2", "R5", 6.5, 160.0),
        # Low-latency primary bottleneck route
        ("R1", "R2", 3.0, default_capacity),
        ("R2", "R3", 3.0, default_capacity),
        # Spare-capacity upper & lower alternative paths
        ("R1", "R4", 5.5, 160.0),
        ("R4", "R3", 5.5, 160.0),
        ("R1", "R5", 6.0, 160.0),
        ("R5", "R3", 6.0, 160.0),
        # Cross-connect backup links for resilience
        ("R4", "R2", 4.5, 130.0),
        ("R2", "R5", 4.5, 130.0),
        # High-capacity egress trunk to D1
        ("R3", "D1", 2.0, 320.0),
    ]

    for u, v, lat, cap in edges_info:
        G.add_edge(
            u, v,
            id=f"L_{u}_{v}",
            capacity=cap,
            base_latency=lat,
            status="active",
        )

    return G


TOPOLOGY_REGISTRY = {
    "gpar_demo": ("GPAR Intelligent Routing Demonstration Network", create_gpar_demo_network),
    "grid_4x4": ("4x4 Grid Network", create_grid_4x4),
    "erdos_renyi": ("Random Erdős–Rényi Network", create_erdos_renyi),
    "barabasi_albert": ("Scale-Free Barabási–Albert Network", create_barabasi_albert),
    "abilene": ("Abilene US Backbone", create_abilene_backbone),
    "geant": ("GÉANT European Backbone", create_geant_backbone),
}


def load_topology(topology_type: str = "grid_4x4", **kwargs) -> nx.Graph:
    """Factory function to load any supported network topology."""
    if topology_type not in TOPOLOGY_REGISTRY:
        topology_type = "grid_4x4"
    _, builder_func = TOPOLOGY_REGISTRY[topology_type]
    return builder_func(**kwargs)


def topology_to_json(G: nx.Graph) -> Dict[str, Any]:
    """Serialize NetworkX graph to frontend-friendly JSON format."""
    nodes = []
    for nid, data in G.nodes(data=True):
        nodes.append({
            "id": nid,
            "name": data.get("name", nid),
            "x": data.get("x", 200),
            "y": data.get("y", 200),
            "degree": G.degree(nid)
        })

    links = []
    for u, v, data in G.edges(data=True):
        links.append({
            "id": data.get("id", f"L_{u}_{v}"),
            "source": u,
            "target": v,
            "capacity": data.get("capacity", 100.0),
            "base_latency": data.get("base_latency", 5.0),
            "status": data.get("status", "active"),
            "directed": bool(data.get("directed", False)),
            "directed_from": data.get("directed_from"),
            "directed_to": data.get("directed_to"),
        })

    return {
        "nodes": nodes,
        "links": links,
        "node_count": len(nodes),
        "link_count": len(links),
        "density": nx.density(G)
    }

