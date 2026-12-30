"""
Unit tests for network topology generation and serialization.
"""

import pytest
import networkx as nx
from simulator.topology import (
    create_grid_4x4,
    create_erdos_renyi,
    create_barabasi_albert,
    create_abilene_backbone,
    create_geant_backbone,
    load_topology,
    topology_to_json,
    TOPOLOGY_REGISTRY,
)


def test_grid_4x4_topology():
    G = create_grid_4x4()
    assert G.number_of_nodes() == 16
    assert G.number_of_edges() == 24
    assert nx.is_connected(G)
    for u, v, d in G.edges(data=True):
        assert d["capacity"] > 0
        assert d["base_latency"] > 0
        assert d["status"] == "active"


def test_erdos_renyi_topology():
    G = create_erdos_renyi(n=16, p=0.3, seed=42)
    assert G.number_of_nodes() == 16
    assert nx.is_connected(G)
    assert G.number_of_edges() >= 15


def test_barabasi_albert_topology():
    G = create_barabasi_albert(n=16, m=2, seed=42)
    assert G.number_of_nodes() == 16
    assert nx.is_connected(G)


def test_abilene_backbone_topology():
    G = create_abilene_backbone()
    assert G.number_of_nodes() == 11
    assert G.number_of_edges() == 15
    assert nx.is_connected(G)
    assert "NYCM" in G.nodes
    assert "CHIC" in G.nodes
    assert "LOSA" in G.nodes


def test_geant_backbone_topology():
    G = create_geant_backbone()
    assert G.number_of_nodes() == 22
    assert G.number_of_edges() >= 35
    assert nx.is_connected(G)
    assert "LON" in G.nodes
    assert "PAR" in G.nodes
    assert "FRA" in G.nodes


def test_topology_to_json():
    G = create_grid_4x4()
    snap = topology_to_json(G)
    assert "nodes" in snap
    assert "links" in snap
    assert snap["node_count"] == 16
    assert snap["link_count"] == 24
    assert len(snap["nodes"]) == 16
