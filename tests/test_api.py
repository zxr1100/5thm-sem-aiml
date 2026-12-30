"""
Integration tests for Flask REST API endpoints and views.
"""

import pytest
from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_page_routes(client):
    pages = ["/", "/overview", "/simulator", "/prediction", "/gpar", "/comparison", "/failure", "/reports"]
    for p in pages:
        res = client.get(p)
        assert res.status_code == 200


def test_api_status(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert "topology" in data
    assert "algorithm" in data


def test_api_topology(client):
    res = client.get("/api/topology")
    assert res.status_code == 200
    data = res.get_json()
    assert "data" in data
    assert len(data["data"]["nodes"]) > 0


def test_api_step(client):
    res = client.post("/api/simulation/step")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert "step_data" in data


def test_api_traffic_configure(client):
    res = client.post("/api/traffic/configure", json={"scenario": "hotspot"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["scenario"] == "hotspot"
    assert data["flows_count"] == 12


def test_api_gpar_potentials(client):
    res = client.get("/api/gpar/potentials")
    assert res.status_code == 200
    data = res.get_json()
    assert "weights" in data
    assert "links" in data


def test_api_compare_route(client):
    res = client.post("/api/gpar/compare_route", json={"source": "N0", "target": "N15"})
    assert res.status_code == 200
    data = res.get_json()
    assert "comparison" in data
    assert "dijkstra" in data["comparison"]
    assert "gpar" in data["comparison"]


def test_api_failure_inject_restore(client):
    # Inject
    res1 = client.post("/api/failure/inject", json={"link_id": "L_N0_N1"})
    assert res1.status_code == 200
    # Restore
    res2 = client.post("/api/failure/restore", json={"link_id": "L_N0_N1"})
    assert res2.status_code == 200


def test_api_benchmark_compare(client):
    res = client.post("/api/benchmark/compare", json={
        "topology": "grid_4x4",
        "scenario": "hotspot",
        "steps": 10,
        "seed": 42
    })
    assert res.status_code == 200
    data = res.get_json()
    assert "benchmark" in data
    assert "dijkstra" in data["benchmark"]["algorithms"]
    assert "gpar_gradient" in data["benchmark"]["algorithms"]


def test_api_add_node_and_link(client):
    # Add new node
    res1 = client.post("/api/topology/node/add", json={"node_id": "TEST_R1", "name": "Router Test 1", "x": 500, "y": 300})
    assert res1.status_code == 200

    # Add new link
    res2 = client.post("/api/topology/link/add", json={"source": "N0", "target": "TEST_R1", "capacity_mbps": 150.0, "base_latency_ms": 4.0})
    assert res2.status_code == 200
    data2 = res2.get_json()
    assert data2["status"] == "success"
    assert "link_id" in data2


def test_api_set_duration_and_stop(client):
    res_reset = client.post("/api/simulation/reset", json={"topology": "grid_4x4", "max_steps": 3})
    assert res_reset.status_code == 200
    assert res_reset.get_json()["max_steps"] == 3

    for i in range(1, 4):
        step_res = client.post("/api/simulation/step").get_json()["step_data"]
        assert step_res["step"] == i
        assert step_res["completed"] is (i == 3)

    # Extra step remains capped at 3
    extra = client.post("/api/simulation/step").get_json()["step_data"]
    assert extra["step"] == 3
    assert extra["completed"] is True

    # Increasing duration allows continuing
    dur_res = client.post("/api/simulation/set_duration", json={"max_steps": 100})
    assert dur_res.status_code == 200
    assert dur_res.get_json()["completed"] is False



