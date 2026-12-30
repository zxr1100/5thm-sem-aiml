"""
Tests for Interactive Network Topology Editor & GPAR Integration:
- Auto-ID node creation, repositioning, deletion
- Undirected & directed link creation, duplicate/self-loop prevention, editing, deletion
- Disconnected graphs, unreachable routes, empty graph stepping
- Centrality and potential recalculation on topology edits
- REST API endpoints for full editor workflow
"""

import pytest
from app import create_app
from simulator.event_engine import SimulationEngine


def test_build_custom_topology_from_blank_canvas():
    eng = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient")
    eng.clear_graph()
    assert eng.G.number_of_nodes() == 0
    assert eng.G.number_of_edges() == 0

    # Stepping an empty graph must not raise or produce NaN
    empty_res = eng.step()
    assert empty_res["step"] == 1
    assert empty_res["metrics"]["avg_latency_ms"] == 0.0

    # Auto-ID node creation
    n0 = eng.add_node(x=100, y=100)
    n1 = eng.add_node(x=300, y=100)
    n2 = eng.add_node(x=500, y=100)
    n3 = eng.add_node(x=300, y=280)
    assert [n0, n1, n2, n3] == ["N0", "N1", "N2", "N3"]

    # Reposition node
    assert eng.update_node("N1", x=320, y=120, name="Core Router") is True
    assert eng.G.nodes["N1"]["x"] == 320.0
    assert eng.G.nodes["N1"]["name"] == "Core Router"

    # Prevent self-loops and duplicates
    assert eng.add_link("N0", "N0") is None
    l01 = eng.add_link("N0", "N1", capacity_mbps=100.0, base_latency_ms=5.0)
    assert l01 is not None
    assert eng.add_link("N0", "N1") is None
    assert eng.add_link("N1", "N0") is None

    l12 = eng.add_link("N1", "N2", capacity_mbps=100.0, base_latency_ms=5.0)
    l03 = eng.add_link("N0", "N3", capacity_mbps=100.0, base_latency_ms=6.0)
    l32 = eng.add_link("N3", "N2", capacity_mbps=100.0, base_latency_ms=6.0)
    assert all([l12, l03, l32])

    # Add traffic flow N0 -> N2 and step simulation
    eng.traffic_gen.add_flow("F1", "N0", "N2", traffic_type="constant", rate_mbps=50.0)
    res1 = eng.step()
    assert res1["flows"]["F1"]["path"] in (["N0", "N1", "N2"], ["N0", "N3", "N2"])
    assert res1["flows"]["F1"]["delivered_rate_mbps"] == pytest.approx(50.0, 0.1)

    # Saturate L_N0_N1 manually -> GPAR should immediately prefer alternate path N0 -> N3 -> N2
    assert eng.update_link_properties(l01, utilization=0.95) is True
    assert eng.links[l01].potential > eng.links[l03].potential
    assert eng.traffic_gen.flows["F1"].current_path == ["N0", "N3", "N2"]


def test_directed_links_and_disconnected_graceful_handling():
    eng = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_prediction")
    eng.clear_graph()
    eng.add_node("A", x=100, y=200)
    eng.add_node("B", x=400, y=200)

    # Directed A -> B only
    lid = eng.add_link("A", "B", capacity_mbps=100.0, base_latency_ms=4.0, directed=True)
    assert lid is not None

    # Forward A -> B succeeds for all algorithms
    for algo in ("dijkstra", "bellman_ford", "gpar_prediction", "gpar_gradient"):
        eng.algorithm = algo
        assert eng._compute_route("A", "B") == ["A", "B"]
        # Reverse B -> A must be unreachable
        assert eng._compute_route("B", "A") == []

    # Add unreachable flow B -> A and verify graceful zero delivery without errors
    eng.traffic_gen.add_flow("F_REV", "B", "A", rate_mbps=40.0)
    res = eng.step()
    assert res["flows"]["F_REV"]["path"] == []
    assert res["flows"]["F_REV"]["delivered_rate_mbps"] == 0.0
    assert res["flows"]["F_REV"]["path_loss_ratio"] == 1.0


def test_delete_node_and_link_recalculates_state():
    eng = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient")
    eng.clear_graph()
    eng.add_node("N0", x=100, y=100)
    eng.add_node("N1", x=250, y=100)
    eng.add_node("N2", x=400, y=100)
    l01 = eng.add_link("N0", "N1")
    l12 = eng.add_link("N1", "N2")

    eng.traffic_gen.add_flow("F1", "N0", "N2", rate_mbps=20.0)
    eng.traffic_gen.add_flow("F2", "N0", "N1", rate_mbps=20.0)
    eng._refresh_topology_state()
    assert eng.traffic_gen.flows["F1"].current_path == ["N0", "N1", "N2"]

    # Delete N1 -> removes l01, l12, F2 (terminated at N1), and marks F1 unreachable
    assert eng.delete_node("N1") is True
    assert "N1" not in eng.G.nodes
    assert l01 not in eng.links and l12 not in eng.links
    assert "F2" not in eng.traffic_gen.flows
    assert eng.traffic_gen.flows["F1"].current_path == []


def test_topology_editor_api_workflow():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        # Clear graph
        res_clear = client.post("/api/topology/clear")
        assert res_clear.status_code == 200
        assert res_clear.get_json()["data"]["node_count"] == 0

        # Auto-ID create 2 nodes
        r1 = client.post("/api/topology/node/add", json={"x": 150, "y": 200})
        r2 = client.post("/api/topology/node/add", json={"x": 450, "y": 200})
        assert r1.status_code == 200 and r2.status_code == 200
        id1 = r1.get_json()["node_id"]
        id2 = r2.get_json()["node_id"]
        assert id1 != id2

        # Move node
        r_move = client.post("/api/topology/node/update", json={"node_id": id1, "x": 180, "y": 220, "name": "Gateway"})
        assert r_move.status_code == 200

        # Add link & reject duplicate
        r_link = client.post("/api/topology/link/add", json={"source": id1, "target": id2, "capacity_mbps": 200, "base_latency_ms": 3, "directed": False})
        assert r_link.status_code == 200
        lid = r_link.get_json()["link_id"]

        r_dup = client.post("/api/topology/link/add", json={"source": id2, "target": id1})
        assert r_dup.status_code == 400

        # Update edge properties
        r_upd = client.post("/api/topology/link/update", json={"link_id": lid, "capacity_mbps": 250, "base_latency_ms": 2.5, "utilization": 0.6})
        assert r_upd.status_code == 200
        assert r_upd.get_json()["link"]["capacity_mbps"] == 250.0
        assert r_upd.get_json()["link"]["utilization"] == pytest.approx(0.6, 0.01)

        # Delete link
        r_del_l = client.post("/api/topology/link/delete", json={"link_id": lid})
        assert r_del_l.status_code == 200
        assert r_del_l.get_json()["data"]["link_count"] == 0

        # Delete node
        r_del_n = client.post("/api/topology/node/delete", json={"node_id": id1})
        assert r_del_n.status_code == 200
        assert r_del_n.get_json()["data"]["node_count"] == 1

        # Reset back to grid_4x4 template cleanly
        r_reset = client.post("/api/simulation/reset", json={"topology": "grid_4x4"})
        assert r_reset.status_code == 200
