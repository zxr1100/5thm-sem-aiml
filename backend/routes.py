"""
Flask REST API Routes for GPAR Network Simulator.
Provides full programmatic control and real-time data access for all UI pages.
"""

from flask import Blueprint, jsonify, request, send_file
from pathlib import Path
import tempfile
import numpy as np

from backend.simulation_manager import sim_manager
from ml.train_model import train_and_evaluate_all_models
from simulator.topology import TOPOLOGY_REGISTRY

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/status", methods=["GET"])
def get_status():
    """Return overall simulator state, instantaneous metrics, and cumulative KPI summary."""
    eng = sim_manager.engine
    summary = eng.metrics_collector.get_summary()
    latest = (
        eng.metrics_collector.step_history[-1]
        if eng.metrics_collector.step_history
        else {
            "step": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "packet_loss_pct": 0.0,
            "total_throughput_mbps": 0.0,
            "total_offered_mbps": round(sum(f.base_rate_mbps for f in eng.traffic_gen.flows.values() if f.is_active), 2),
            "congestion_pct": 0.0,
            "congested_links_count": 0,
            "avg_utilization": 0.0,
            "max_utilization": 0.0,
            "jains_fairness": 1.0,
            "objective_score": 0.0,
            "route_changes": 0,
        }
    )
    active_links = sum(1 for l in eng.links.values() if l.status != "failed")
    pred_congested = sum(
        1 for l in eng.links.values()
        if l.status != "failed" and l.predicted_utilization >= 0.75
    )
    return jsonify({
        "status": "success",
        "step": eng.current_step,
        "max_steps": eng.max_steps,
        "completed": eng.is_completed(),
        "topology": eng.topology_name,
        "algorithm": eng.algorithm,
        "is_running": eng.is_running,
        "active_flows_count": len([f for f in eng.traffic_gen.flows.values() if f.is_active]),
        "total_links_count": len(eng.links),
        "active_links_count": active_links,
        "failed_links": list(eng.failed_links),
        "predicted_congested_count": pred_congested,
        "active_ml_model": eng.predictor_manager.active_model_key,
        "bottleneck_capacity_mbps": eng.get_reference_bottleneck_capacity(),
        "total_route_changes": eng.total_route_changes,
        "ai_state": eng.get_ai_state(),
        "latest_metrics": latest,
        "summary_metrics": summary,
        "recent_history": eng.metrics_collector.step_history[-30:],
        "decision_feed": list(eng.decision_feed)[:12],
        "weights": eng.gradient_optimizer.get_current_weights(),
    })


@api_bp.route("/topology", methods=["GET"])
def get_topology():
    """Return topology nodes, links, layout coordinates, and active flows."""
    eng = sim_manager.engine
    snap = eng.get_topology_snapshot()
    available_topologies = [
        {"key": k, "label": label} for k, (label, _) in TOPOLOGY_REGISTRY.items()
    ]
    flows = [f.to_dict() for f in eng.traffic_gen.flows.values()]
    return jsonify({
        "status": "success",
        "step": eng.current_step,
        "max_steps": eng.max_steps,
        "completed": eng.is_completed(),
        "current_topology": eng.topology_name,
        "current_algorithm": eng.algorithm,
        "topologies": available_topologies,
        "flows": flows,
        "data": snap
    })


@api_bp.route("/simulation/step", methods=["POST"])
def step_simulation():
    """Advance simulation by 1 tick."""
    result = sim_manager.step()
    return jsonify({"status": "success", "step_data": result})


@api_bp.route("/simulation/run_steps", methods=["POST"])
def run_steps():
    """Advance simulation by N ticks."""
    data = request.get_json() or {}
    steps = int(data.get("steps", 10))
    steps = min(100, max(1, steps))

    history = []
    for _ in range(steps):
        history.append(sim_manager.step())

    return jsonify({
        "status": "success",
        "steps_executed": steps,
        "latest_step": sim_manager.engine.current_step,
        "latest_state": history[-1] if history else None
    })


@api_bp.route("/simulation/reset", methods=["POST"])
def reset_simulation():
    """Reset simulation with optional new topology, algorithm, or duration."""
    data = request.get_json() or {}
    topology = data.get("topology")
    algorithm = data.get("algorithm")
    max_steps = data.get("max_steps")
    if max_steps is not None:
        max_steps = int(max_steps)

    sim_manager.reset_session(topology_name=topology, algorithm=algorithm, max_steps=max_steps)
    return jsonify({
        "status": "success",
        "message": "Simulation reset successfully",
        "session_id": sim_manager.session_id,
        "topology": sim_manager.engine.topology_name,
        "algorithm": sim_manager.engine.algorithm,
        "max_steps": sim_manager.engine.max_steps,
    })


@api_bp.route("/simulation/set_duration", methods=["POST"])
def set_duration():
    """Set simulation stopping point (max_steps; <= 0 means unlimited)."""
    data = request.get_json() or {}
    try:
        raw_val = int(data.get("max_steps", 100))
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "Invalid max_steps value"}), 400

    sim_manager.engine.max_steps = None if raw_val <= 0 else raw_val
    return jsonify({
        "status": "success",
        "step": sim_manager.engine.current_step,
        "max_steps": sim_manager.engine.max_steps,
        "completed": sim_manager.engine.is_completed(),
    })


@api_bp.route("/simulation/set_algorithm", methods=["POST"])
def set_algorithm():
    """Change active routing algorithm without resetting the graph."""
    data = request.get_json() or {}
    algorithm = data.get("algorithm", "gpar_gradient").lower()
    valid = ["dijkstra", "bellman_ford", "dynamic_dijkstra", "gpar_prediction", "gpar_gradient"]
    if algorithm in valid:
        sim_manager.engine.algorithm = algorithm
        return jsonify({"status": "success", "algorithm": algorithm, "ai_state": sim_manager.engine.get_ai_state()})
    return jsonify({"status": "error", "message": f"Invalid algorithm: {algorithm}"}), 400


@api_bp.route("/traffic/configure", methods=["POST"])
def configure_traffic():
    """Switch traffic preset scenario: normal, surge, hotspot, bursty, distributed."""
    data = request.get_json() or {}
    scenario = data.get("scenario", "hotspot").lower()
    intensity = data.get("intensity")
    nodes = list(sim_manager.engine.G.nodes())

    if scenario == "hotspot":
        hotspot_node = data.get("hotspot_node")
        sim_manager.engine.traffic_gen.configure_hotspot_scenario(nodes, hotspot_node)
    elif scenario == "normal":
        sim_manager.engine.traffic_gen.configure_normal_scenario(
            nodes, sim_manager.engine.get_reference_bottleneck_capacity()
        )
    elif scenario == "surge":
        sim_manager.engine.traffic_gen.configure_surge_scenario(
            nodes, sim_manager.engine.get_reference_bottleneck_capacity()
        )
    elif scenario == "bursty":
        num_flows = int(data.get("num_flows", 6))
        sim_manager.engine.traffic_gen.configure_bursty_scenario(nodes, num_flows)
    elif scenario == "distributed":
        num_flows = int(data.get("num_flows", 8))
        sim_manager.engine.traffic_gen.configure_distributed_scenario(nodes, num_flows)

    if intensity:
        from backend.live_lab import _resolve_intensity_pct
        pct = _resolve_intensity_pct(intensity)
        if pct is not None:
            sim_manager.engine.traffic_gen.scale_to_intensity(
                pct, sim_manager.engine.get_reference_bottleneck_capacity()
            )

    sim_manager.engine._refresh_topology_state()
    flows = [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()]
    return jsonify({
        "status": "success",
        "scenario": scenario,
        "intensity": intensity,
        "bottleneck_capacity_mbps": sim_manager.engine.get_reference_bottleneck_capacity(),
        "flows_count": len(flows),
        "flows": flows,
        "data": sim_manager.engine.get_topology_snapshot(),
    })


@api_bp.route("/traffic/flow/add", methods=["POST"])
def add_custom_flow():
    """Add a user-defined custom traffic flow."""
    data = request.get_json() or {}
    source = data.get("source")
    destination = data.get("destination")
    rate = float(data.get("rate_mbps", 20.0))
    t_type = data.get("traffic_type", "constant")

    if not source or not destination or source == destination:
        return jsonify({"status": "error", "message": "Valid source and distinct destination required"}), 400

    flow_id = f"F_USR_{len(sim_manager.engine.traffic_gen.flows)+1}_{source}->{destination}"
    flow = sim_manager.engine.traffic_gen.add_flow(
        flow_id=flow_id,
        source=source,
        destination=destination,
        traffic_type=t_type,
        rate_mbps=rate,
        duration_steps=500
    )
    sim_manager.engine._refresh_topology_state()
    flows = [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()]
    return jsonify({
        "status": "success",
        "flow": flow.to_dict(),
        "flows": flows,
        "data": sim_manager.engine.get_topology_snapshot(),
    })


@api_bp.route("/traffic/flow/delete", methods=["POST"])
def delete_flow():
    """Remove a flow by flow_id."""
    data = request.get_json() or {}
    flow_id = data.get("flow_id")
    if flow_id in sim_manager.engine.traffic_gen.flows:
        del sim_manager.engine.traffic_gen.flows[flow_id]
        sim_manager.engine._refresh_topology_state()
        return jsonify({
            "status": "success",
            "message": f"Flow {flow_id} removed",
            "flows": [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()],
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": "Flow not found"}), 404


@api_bp.route("/ml/metrics", methods=["GET"])
def get_ml_metrics():
    """Return model prediction evaluation metrics and sample actual vs predicted curves."""
    pm = sim_manager.engine.predictor_manager
    metrics = pm.evaluation_metrics

    # If empty, run a quick evaluation
    if not metrics:
        train_and_evaluate_all_models(save_to_disk=True)
        pm.load_models()
        metrics = pm.evaluation_metrics

    return jsonify({
        "status": "success",
        "active_model": pm.active_model_key,
        "available_models": [
            {"key": "sma", "name": "Simple Moving Average (SMA)"},
            {"key": "ema", "name": "Exponential Smoothing (EMA)"},
            {"key": "linear_regression", "name": "Linear Regression"},
            {"key": "random_forest", "name": "Random Forest Regressor"},
        ],
        "metrics": metrics
    })


@api_bp.route("/ml/train", methods=["POST"])
def retrain_models():
    """Trigger retraining of the ML models on demand."""
    try:
        updated_manager = train_and_evaluate_all_models(save_to_disk=True)
        sim_manager.engine.predictor_manager = updated_manager
        return jsonify({
            "status": "success",
            "message": "ML models retrained successfully",
            "metrics": updated_manager.evaluation_metrics
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@api_bp.route("/ml/select_model", methods=["POST"])
def select_model():
    """Switch active prediction model."""
    data = request.get_json() or {}
    model_key = data.get("model_key")
    if model_key in sim_manager.engine.predictor_manager.predictors:
        sim_manager.engine.predictor_manager.set_active_model(model_key)
        return jsonify({"status": "success", "active_model": model_key})
    return jsonify({"status": "error", "message": f"Unknown model key: {model_key}"}), 400


@api_bp.route("/gpar/potentials", methods=["GET"])
def get_link_potentials():
    """Return detailed potential table breakdown: U, U_hat, C, B, phi, and queue state for all links."""
    eng = sim_manager.engine
    w = eng.gradient_optimizer.get_current_weights()
    comp = eng.gradient_optimizer.enabled_components
    alpha = w["alpha"] if comp.get("current_util", True) else 0.0
    beta = w["beta"] if comp.get("prediction", True) else 0.0
    gamma = w["gamma"] if comp.get("centrality", True) else 0.0
    delta = w["delta"] if comp.get("burst", True) else 0.0

    links_data = []
    for lid, link in eng.links.items():
        edge_weight = round(link.base_latency_ms * (1.0 + 4.0 * max(0.0, link.potential)), 3)
        links_data.append({
            "id": link.id,
            "u": link.u,
            "v": link.v,
            "capacity_mbps": link.capacity_mbps,
            "base_latency_ms": link.base_latency_ms,
            "current_load_mbps": round(link.current_load_mbps, 2),
            "outgoing_mbps": round(link.outgoing_mbps, 2),
            "dropped_mbps": round(link.dropped_mbps, 2),
            "utilization": round(link.utilization, 4),
            "predicted_utilization": round(link.predicted_utilization, 4),
            "centrality": round(link.centrality, 4),
            "burst_trend": round(link.burst_trend, 4),
            "potential": round(link.potential, 4),
            "edge_weight": edge_weight,
            "alpha_contrib": round(alpha * link.utilization, 4),
            "beta_contrib": round(beta * link.predicted_utilization, 4),
            "gamma_contrib": round(gamma * link.centrality, 4),
            "delta_contrib": round(delta * link.burst_trend, 4),
            "effective_latency_ms": round(link.effective_latency_ms, 2),
            "tx_delay_ms": round(link.tx_delay_ms, 2),
            "queueing_delay_ms": round(link.queueing_delay_ms, 2),
            "queue_occupancy_mbits": round(link.queue_occupancy_mbits, 3),
            "buffer_capacity_mbits": round(link.buffer_mbits, 3),
            "buffer_occupancy_pct": round((link.queue_occupancy_mbits / max(1e-6, link.buffer_mbits)) * 100.0, 2),
            "loss_ratio": round(link.loss_ratio, 4),
            "status": link.status,
        })
    return jsonify({
        "status": "success",
        "weights": w,
        "ai_state": eng.get_ai_state(),
        "effective_formula": eng.gradient_optimizer.get_effective_formula(),
        "decision_feed": list(eng.decision_feed)[:15],
        "links": links_data
    })


@api_bp.route("/gpar/weights", methods=["POST"])
def update_gpar_weights():
    """Manually update alpha, beta, gamma, delta weights using bounded simplex projection."""
    data = request.get_json() or {}
    try:
        a = float(data.get("alpha", 0.35))
        b = float(data.get("beta", 0.35))
        g = float(data.get("gamma", 0.15))
        d = float(data.get("delta", 0.15))
        if any(np.isnan(x) or np.isinf(x) or x < 0 for x in (a, b, g, d)):
            return jsonify({"status": "error", "message": "Weights must be non-negative finite numbers"}), 400
        if "learning_rate" in data:
            lr = float(data["learning_rate"])
            sim_manager.engine.gradient_optimizer.learning_rate = max(0.001, min(0.25, lr))

        sim_manager.engine.gradient_optimizer.reset((a, b, g, d), preserve_components=True)
        sim_manager.engine._refresh_topology_state()
        return jsonify({
            "status": "success",
            "weights": sim_manager.engine.gradient_optimizer.get_current_weights(),
            "ai_state": sim_manager.engine.get_ai_state(),
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@api_bp.route("/gpar/compare_route", methods=["POST"])
def compare_route():
    """Compare Dijkstra shortest path vs GPAR min-potential path."""
    data = request.get_json() or {}
    source = data.get("source")
    target = data.get("target")

    if not source or not target:
        return jsonify({"status": "error", "message": "Source and target required"}), 400

    comparison = sim_manager.engine.gpar_engine.compare_routes(
        sim_manager.engine.G, source, target
    )
    return jsonify({"status": "success", "comparison": comparison})


@api_bp.route("/failure/inject", methods=["POST"])
def inject_failure():
    """Inject a link failure."""
    data = request.get_json() or {}
    link_id = data.get("link_id")
    if not link_id:
        return jsonify({"status": "error", "message": "link_id is required"}), 400

    success = sim_manager.engine.fail_link(link_id)
    if success:
        return jsonify({"status": "success", "message": f"Link {link_id} failed successfully"})
    return jsonify({"status": "error", "message": f"Link {link_id} not found"}), 404


@api_bp.route("/failure/restore", methods=["POST"])
def restore_failure():
    """Restore a failed link."""
    data = request.get_json() or {}
    link_id = data.get("link_id")
    if not link_id:
        return jsonify({"status": "error", "message": "link_id is required"}), 400

    success = sim_manager.engine.restore_link(link_id)
    if success:
        return jsonify({"status": "success", "message": f"Link {link_id} restored successfully"})
    return jsonify({"status": "error", "message": f"Link {link_id} not found"}), 404


@api_bp.route("/failure/run_experiment", methods=["POST"])
def run_failure_experiment():
    """Execute mid-run failure experiment comparing Dijkstra and GPAR."""
    data = request.get_json() or {}
    topology = data.get("topology", "abilene")
    fail_step = int(data.get("fail_step", 12))
    total_steps = int(data.get("total_steps", 35))

    results = sim_manager.run_failure_experiment(
        topology_name=topology, fail_step=fail_step, total_steps=total_steps
    )
    return jsonify({"status": "success", "data": results})


@api_bp.route("/benchmark/compare", methods=["POST"])
def run_benchmark():
    """Run full comparative benchmark across algorithms on identical scenario & trace."""
    data = request.get_json() or {}
    topology = data.get("topology", "grid_4x4")
    scenario = data.get("scenario", "hotspot")
    steps = int(data.get("steps", 35))
    seed = int(data.get("seed", 42))
    include_dyn = bool(data.get("include_dynamic_dijkstra", True))
    intensity = data.get("intensity")

    comparison = sim_manager.run_benchmark_comparison(
        topology_name=topology,
        scenario_type=scenario,
        steps=steps,
        random_seed=seed,
        include_dynamic_dijkstra=include_dyn,
        intensity_level=intensity,
    )
    return jsonify({"status": "success", "benchmark": comparison})


@api_bp.route("/reports/history", methods=["GET"])
def get_reports_history():
    """Retrieve historical simulation sessions from SQLite."""
    sessions = sim_manager.db.get_recent_sessions(limit=20)
    return jsonify({"status": "success", "sessions": sessions})


@api_bp.route("/reports/export_csv", methods=["GET"])
def export_csv():
    """Download CSV export of step metrics."""
    session_id = request.args.get("session_id", sim_manager.session_id)
    temp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    temp_path = Path(temp_file.name)

    # Flush current buffer first
    sim_manager._flush_session_to_db()

    success = sim_manager.db.export_session_to_csv(session_id, temp_path)
    if success:
        return send_file(
            str(temp_path),
            as_attachment=True,
            download_name=f"gpar_simulation_{session_id}.csv",
            mimetype="text/csv"
        )
    return jsonify({"status": "error", "message": f"No data found for session {session_id}"}), 404


@api_bp.route("/topology/node/add", methods=["POST"])
def add_topology_node():
    """Dynamically add a custom router node (auto-generates unique ID if omitted)."""
    data = request.get_json() or {}
    node_id = data.get("node_id")
    name = data.get("name")
    x = float(data.get("x", 400))
    y = float(data.get("y", 250))

    created_id = sim_manager.engine.add_node(node_id=node_id, name=name, x=x, y=y)
    if created_id:
        return jsonify({
            "status": "success",
            "node_id": created_id,
            "message": f"Node {created_id} added successfully",
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Node {node_id} already exists"}), 400


@api_bp.route("/topology/node/update", methods=["POST"])
def update_topology_node():
    """Update node coordinates or display label."""
    data = request.get_json() or {}
    node_id = data.get("node_id")
    if not node_id:
        return jsonify({"status": "error", "message": "node_id is required"}), 400

    x = data.get("x")
    y = data.get("y")
    name = data.get("name")
    success = sim_manager.engine.update_node(node_id=node_id, x=x, y=y, name=name)
    if success:
        return jsonify({
            "status": "success",
            "node_id": node_id,
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Node {node_id} not found"}), 404


@api_bp.route("/topology/node/delete", methods=["POST"])
def delete_topology_node():
    """Delete a router node, its incident edges, and affected flows."""
    data = request.get_json() or {}
    node_id = data.get("node_id")
    if not node_id:
        return jsonify({"status": "error", "message": "node_id is required"}), 400

    success = sim_manager.engine.delete_node(node_id)
    if success:
        flows = [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()]
        return jsonify({
            "status": "success",
            "message": f"Node {node_id} deleted",
            "flows": flows,
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Node {node_id} not found"}), 404


@api_bp.route("/topology/link/add", methods=["POST"])
def add_topology_link():
    """Dynamically connect two nodes with a custom link (directed or undirected)."""
    data = request.get_json() or {}
    u = data.get("source")
    v = data.get("target")
    capacity = float(data.get("capacity_mbps", 100.0))
    latency = float(data.get("base_latency_ms", 5.0))
    directed = bool(data.get("directed", False))

    if not u or not v:
        return jsonify({"status": "error", "message": "source and target nodes required"}), 400
    if u == v:
        return jsonify({"status": "error", "message": "Self-connections are not allowed"}), 400

    link_id = sim_manager.engine.add_link(
        u=u, v=v, capacity_mbps=capacity, base_latency_ms=latency, directed=directed
    )
    if link_id:
        return jsonify({
            "status": "success",
            "link_id": link_id,
            "message": f"Link {link_id} created",
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Connection between {u} and {v} already exists or nodes missing"}), 400


@api_bp.route("/topology/link/update", methods=["POST"])
def update_topology_link():
    """Edit properties of an existing edge (capacity, latency, direction, status, utilization)."""
    data = request.get_json() or {}
    link_id = data.get("link_id")
    if not link_id:
        return jsonify({"status": "error", "message": "link_id is required"}), 400

    success = sim_manager.engine.update_link_properties(
        link_id=link_id,
        capacity_mbps=data.get("capacity_mbps"),
        base_latency_ms=data.get("base_latency_ms"),
        status=data.get("status"),
        directed=data.get("directed"),
        directed_from=data.get("directed_from"),
        utilization=data.get("utilization"),
    )
    if success:
        flows = [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()]
        return jsonify({
            "status": "success",
            "link": sim_manager.engine.links[link_id].to_dict(),
            "flows": flows,
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Link {link_id} not found"}), 404


@api_bp.route("/topology/link/delete", methods=["POST"])
def delete_topology_link():
    """Delete an individual link by link_id."""
    data = request.get_json() or {}
    link_id = data.get("link_id")
    if not link_id:
        return jsonify({"status": "error", "message": "link_id is required"}), 400

    success = sim_manager.engine.delete_link(link_id)
    if success:
        flows = [f.to_dict() for f in sim_manager.engine.traffic_gen.flows.values()]
        return jsonify({
            "status": "success",
            "message": f"Link {link_id} deleted",
            "flows": flows,
            "data": sim_manager.engine.get_topology_snapshot(),
        })
    return jsonify({"status": "error", "message": f"Link {link_id} not found"}), 404


@api_bp.route("/topology/clear", methods=["POST"])
def clear_topology():
    """Clear all nodes, links, and flows to start building from scratch."""
    sim_manager.engine.clear_graph()
    return jsonify({
        "status": "success",
        "message": "Graph cleared",
        "flows": [],
        "data": sim_manager.engine.get_topology_snapshot(),
    })


@api_bp.route("/gpar/weight_history", methods=["GET"])
def get_weight_history():
    """Return historical evolution of weights [alpha, beta, gamma, delta] and loss."""
    history = sim_manager.engine.gradient_optimizer.history
    return jsonify({"status": "success", "history": history})


@api_bp.route("/simulation/stream")
def stream_simulation():
    """Server-Sent Events (SSE) streaming live simulation steps in real-time."""
    import json
    import time
    from flask import Response

    def event_stream():
        # Stream 10 ticks or ongoing ticks
        for _ in range(30):
            step_data = sim_manager.step()
            yield f"data: {json.dumps(step_data)}\n\n"
            time.sleep(0.3)

    return Response(event_stream(), mimetype="text/event-stream")




# ==================== AI CONTROL CENTRE & ABLATION ====================

@api_bp.route("/ai/state", methods=["GET"])
def get_ai_state():
    """Return active AI switches, weights, and effective formula on the primary engine."""
    eng = sim_manager.engine
    return jsonify({
        "status": "success",
        "algorithm": eng.algorithm,
        "ai_state": eng.get_ai_state(),
        "weights": eng.gradient_optimizer.get_current_weights(),
        "effective_formula": eng.gradient_optimizer.get_effective_formula(),
        "route_hysteresis_margin": eng.route_hysteresis_margin,
    })


@api_bp.route("/ai/configure", methods=["POST"])
def configure_ai_switches():
    """Configure Master AI switch and individual component switches on the primary engine."""
    data = request.get_json() or {}
    eng = sim_manager.engine
    ai_enabled = data.get("ai_enabled")
    if ai_enabled is not None:
        ai_enabled = bool(ai_enabled)
    components = data.get("components")
    hysteresis = data.get("hysteresis_margin")
    if hysteresis is not None:
        hysteresis = max(0.0, min(0.5, float(hysteresis)))

    state = eng.set_ai_mode(
        ai_enabled=ai_enabled,
        components=components,
        hysteresis_margin=hysteresis,
    )
    return jsonify({
        "status": "success",
        "ai_state": state,
        "weights": eng.gradient_optimizer.get_current_weights(),
        "decision_feed": list(eng.decision_feed)[:12],
    })


@api_bp.route("/ai/ablation", methods=["POST"])
def run_ai_ablation():
    """Run controlled 7-configuration AI Component Ablation Experiment."""
    import uuid
    from simulator.ablation import run_ablation_experiment

    data = request.get_json() or {}
    topology = data.get("topology", sim_manager.live_lab.topology_name or "gpar_demo")
    scenario = data.get("scenario", sim_manager.live_lab.scenario_type or "bursty")
    intensity = data.get("intensity", "heavy")
    steps = int(data.get("steps", 35))
    seed = int(data.get("seed", 42))

    result = run_ablation_experiment(
        topology_name=topology,
        scenario_type=scenario,
        intensity_level=intensity,
        steps=steps,
        random_seed=seed,
        predictor_manager=sim_manager.engine.predictor_manager,
    )
    sim_manager.live_lab.ablation_last_result = result
    run_id = f"ABL_{uuid.uuid4().hex[:8].upper()}"
    sim_manager.research_db.save_ablation_run(run_id, result)
    return jsonify({"status": "success", "run_id": run_id, "ablation": result})


# ==================== QUEUE INSPECTOR ====================

@api_bp.route("/queue/inspect", methods=["GET"])
def inspect_queue():
    """Return actual link/router queue occupancy, packet drops, delays, and history."""
    source = request.args.get("source", "main")
    link_id = request.args.get("link_id")
    node_id = request.args.get("node_id")

    if source == "live_lab":
        data = sim_manager.live_lab.get_queue_comparison(link_id=link_id, node_id=node_id)
        return jsonify({"status": "success", "source": "live_lab", "data": data})

    eng = sim_manager.engine
    selected_links = []
    if node_id and node_id in eng.G:
        selected_links = [
            lid for lid, l in eng.links.items()
            if l.u == node_id or l.v == node_id
        ]
    elif link_id and link_id in eng.links:
        selected_links = [link_id]
    elif eng.links:
        best = max(eng.links.values(), key=lambda l: (l.utilization, l.queue_occupancy_mbits, -l.capacity_mbps))
        selected_links = [best.id]

    primary_id = selected_links[0] if selected_links else None
    link_obj = eng.links.get(primary_id) if primary_id else None
    return jsonify({
        "status": "success",
        "source": "main",
        "data": {
            "selected_link_id": primary_id,
            "selected_node_id": node_id,
            "available_links": list(eng.links.keys()),
            "link": link_obj.to_dict() if link_obj else None,
            "queue_history": list(link_obj.queue_history) if link_obj else [],
            "node_connected_links": {
                lid: eng.links[lid].to_dict()
                for lid in selected_links
                if lid in eng.links
            },
        },
    })


# ==================== LIVE LAB (4-WAY SYNCHRONIZED) ====================

@api_bp.route("/live_lab/state", methods=["GET"])
def get_live_lab_state():
    return jsonify(sim_manager.live_lab.get_state())


@api_bp.route("/live_lab/reset", methods=["POST"])
def reset_live_lab():
    import uuid
    data = request.get_json() or {}
    # Persist previous run if steps were executed
    if sim_manager.live_lab.current_step > 0:
        try:
            sim_manager.research_db.save_live_lab_run(
                sim_manager.live_lab_session_id,
                sim_manager.live_lab.get_state(),
            )
        except Exception:
            pass
    sim_manager.live_lab_session_id = f"LAB_{uuid.uuid4().hex[:8].upper()}"
    state = sim_manager.live_lab.reset(
        topology_name=data.get("topology"),
        scenario_type=data.get("scenario"),
        intensity_level=data.get("intensity"),
        max_steps=data.get("max_steps"),
        seed=data.get("seed"),
    )
    return jsonify(state)


@api_bp.route("/live_lab/step", methods=["POST"])
def step_live_lab():
    data = request.get_json() or {}
    steps = int(data.get("steps", 1))
    state = sim_manager.live_lab.step(steps=steps)
    if state.get("completed"):
        try:
            sim_manager.research_db.save_live_lab_run(sim_manager.live_lab_session_id, state)
        except Exception:
            pass
    return jsonify(state)


@api_bp.route("/live_lab/set_duration", methods=["POST"])
def set_live_lab_duration():
    data = request.get_json() or {}
    max_steps = int(data.get("max_steps", 100))
    return jsonify(sim_manager.live_lab.set_duration(max_steps))


@api_bp.route("/live_lab/traffic/configure", methods=["POST"])
def configure_live_lab_traffic():
    data = request.get_json() or {}
    scenario = data.get("scenario", "bursty")
    intensity = data.get("intensity")
    return jsonify(sim_manager.live_lab.configure_traffic(scenario=scenario, intensity=intensity))


@api_bp.route("/live_lab/traffic/intensity", methods=["POST"])
def set_live_lab_intensity():
    data = request.get_json() or {}
    intensity = data.get("intensity", "heavy")
    return jsonify(sim_manager.live_lab.set_intensity(intensity))


@api_bp.route("/live_lab/traffic/flow/add", methods=["POST"])
def add_live_lab_flow():
    data = request.get_json() or {}
    src = data.get("source")
    dst = data.get("destination")
    if not src or not dst or src == dst:
        return jsonify({"status": "error", "message": "Valid source and distinct destination required"}), 400
    rate = float(data.get("rate_mbps", 40.0))
    t_type = data.get("traffic_type", "constant")
    duration = int(data.get("duration_steps", 500))
    return jsonify(sim_manager.live_lab.add_custom_flow(src, dst, rate, t_type, duration))


@api_bp.route("/live_lab/event/fail_link", methods=["POST"])
def live_lab_fail_link():
    data = request.get_json() or {}
    lid = data.get("link_id")
    if not lid:
        return jsonify({"status": "error", "message": "link_id required"}), 400
    return jsonify(sim_manager.live_lab.fail_link(lid))


@api_bp.route("/live_lab/event/reduce_bandwidth", methods=["POST"])
def live_lab_reduce_bandwidth():
    data = request.get_json() or {}
    lid = data.get("link_id")
    factor = float(data.get("factor", 0.45))
    if not lid:
        return jsonify({"status": "error", "message": "link_id required"}), 400
    return jsonify(sim_manager.live_lab.reduce_bandwidth(lid, factor=factor))


@api_bp.route("/live_lab/event/restore", methods=["POST"])
def live_lab_restore():
    return jsonify(sim_manager.live_lab.restore_network())


@api_bp.route("/live_lab/topology/node/add", methods=["POST"])
def live_lab_add_node():
    data = request.get_json() or {}
    return jsonify(sim_manager.live_lab.add_node(
        node_id=data.get("node_id"),
        name=data.get("name"),
        x=float(data.get("x", 400.0)),
        y=float(data.get("y", 250.0)),
    ))


@api_bp.route("/live_lab/topology/node/update", methods=["POST"])
def live_lab_update_node():
    data = request.get_json() or {}
    nid = data.get("node_id")
    if not nid:
        return jsonify({"status": "error", "message": "node_id required"}), 400
    return jsonify(sim_manager.live_lab.update_node(
        node_id=nid, x=data.get("x"), y=data.get("y"), name=data.get("name")
    ))


@api_bp.route("/live_lab/topology/node/delete", methods=["POST"])
def live_lab_delete_node():
    data = request.get_json() or {}
    nid = data.get("node_id")
    if not nid:
        return jsonify({"status": "error", "message": "node_id required"}), 400
    return jsonify(sim_manager.live_lab.delete_node(nid))


@api_bp.route("/live_lab/topology/link/add", methods=["POST"])
def live_lab_add_link():
    data = request.get_json() or {}
    u = data.get("source")
    v = data.get("target")
    if not u or not v or u == v:
        return jsonify({"status": "error", "message": "Distinct source and target required"}), 400
    return jsonify(sim_manager.live_lab.add_link(
        u=u,
        v=v,
        capacity_mbps=float(data.get("capacity_mbps", 120.0)),
        base_latency_ms=float(data.get("base_latency_ms", 5.0)),
        directed=bool(data.get("directed", False)),
    ))


@api_bp.route("/live_lab/topology/link/update", methods=["POST"])
def live_lab_update_link():
    data = request.get_json() or {}
    lid = data.get("link_id")
    if not lid:
        return jsonify({"status": "error", "message": "link_id required"}), 400
    return jsonify(sim_manager.live_lab.update_link_properties(
        link_id=lid,
        capacity_mbps=data.get("capacity_mbps"),
        base_latency_ms=data.get("base_latency_ms"),
        status=data.get("status"),
        directed=data.get("directed"),
    ))


@api_bp.route("/live_lab/topology/link/delete", methods=["POST"])
def live_lab_delete_link():
    data = request.get_json() or {}
    lid = data.get("link_id")
    if not lid:
        return jsonify({"status": "error", "message": "link_id required"}), 400
    return jsonify(sim_manager.live_lab.delete_link(lid))


@api_bp.route("/live_lab/topology/clear", methods=["POST"])
def live_lab_clear():
    for eng in sim_manager.live_lab.engines.values():
        eng.clear_graph()
    sim_manager.live_lab.reference_traffic_gen.flows.clear()
    return jsonify(sim_manager.live_lab.get_state())


@api_bp.route("/live_lab/ai_experiment", methods=["POST"])
def live_lab_ai_experiment():
    data = request.get_json() or {}
    steps = int(data.get("steps", 35))
    res = sim_manager.live_lab.run_ai_on_off_experiment(steps=steps)
    return jsonify({"status": "success", "experiment": res})


# ==================== PREDICTIVE DIGITAL TWIN ====================

@api_bp.route("/digital_twin/forecast", methods=["POST", "GET"])
def digital_twin_forecast():
    """Capture snapshot and run independent multi-horizon recursive twin rollout."""
    data = request.get_json(silent=True) or {}
    source_key = data.get("source", request.args.get("source", "main"))
    horizon = int(data.get("horizon_ticks", request.args.get("horizon_ticks", 10)))
    what_if = data.get("what_if")

    if source_key == "live_lab":
        source_eng = sim_manager.live_lab.engines["gpar_gradient"]
    else:
        source_eng = sim_manager.engine

    # Validate any main forecasts if main engine progressed
    vals = sim_manager.digital_twin.validate_against_observed(source_eng)
    bundle = sim_manager.digital_twin.run_forecast(
        source_engine=source_eng,
        horizon_ticks=horizon,
        what_if=what_if,
    )
    try:
        sim_manager.research_db.save_twin_forecast(bundle, vals)
    except Exception:
        pass
    return jsonify({"status": "success", "source": source_key, "forecast": bundle})


@api_bp.route("/digital_twin/apply_recommendation", methods=["POST"])
def digital_twin_apply_recommendation():
    """Explicit opt-in action: apply the recommended strategy or toggle experimental closed-loop."""
    data = request.get_json() or {}
    target_source = data.get("source", "main")
    strategy = data.get("strategy", "gpar_gradient")
    closed_loop = data.get("closed_loop_experimental")
    if closed_loop is not None:
        sim_manager.digital_twin.closed_loop_experimental = bool(closed_loop)

    eng = sim_manager.engine if target_source == "main" else None
    if eng is None:
        return jsonify({
            "status": "error",
            "message": "Cannot overwrite canonical Live Lab panels; apply recommendations to Primary Engine (/simulator).",
        }), 400

    if strategy == "dijkstra":
        eng.set_ai_mode(ai_enabled=False)
    else:
        eng.algorithm = strategy if strategy in ("gpar_prediction", "gpar_gradient") else "gpar_gradient"
        eng.set_ai_mode(ai_enabled=True)

    return jsonify({
        "status": "success",
        "applied_strategy": strategy,
        "algorithm": eng.algorithm,
        "ai_state": eng.get_ai_state(),
        "closed_loop_experimental": sim_manager.digital_twin.closed_loop_experimental,
    })


@api_bp.route("/digital_twin/validation", methods=["GET"])
def digital_twin_validation():
    sim_manager.digital_twin.validate_against_observed(sim_manager.engine)
    return jsonify({
        "status": "success",
        "validation_history": sim_manager.digital_twin.validation_history,
        "pending_forecasts": len([f for f in sim_manager.digital_twin.forecast_ledger if not f["validated"]]),
    })


# ==================== ARCHITECTURE & PIPELINE TELEMETRY ====================

@api_bp.route("/architecture/telemetry", methods=["GET"])
def architecture_telemetry():
    """Expose live feature vector, phi breakdown, edge cost, and gradient internals for /architecture."""
    source = request.args.get("source", "main")
    eng = sim_manager.live_lab.engines["gpar_gradient"] if source == "live_lab" else sim_manager.engine
    link_id = request.args.get("link_id")

    if link_id and link_id in eng.links:
        link = eng.links[link_id]
    elif eng.links:
        link = max(eng.links.values(), key=lambda l: (l.potential, l.utilization))
    else:
        link = None

    features = {}
    phi_terms = {}
    w = eng.gradient_optimizer.get_current_weights()
    comp = eng.gradient_optimizer.enabled_components
    if link:
        from ml.data_preprocessing import extract_features_from_history
        vec = np.asarray(extract_features_from_history(list(link.utilization_history), eng.current_step)).ravel()
        names = [
            "u_current", "u_lag1", "u_lag2", "rolling_mean_3",
            "rolling_mean_5", "rolling_std_5", "burst_slope", "time_sin"
        ]
        features = {k: round(float(v), 4) for k, v in zip(names, vec)}
        phi_terms = {
            "link_id": link.id,
            "U": round(link.utilization, 4),
            "U_hat": round(link.predicted_utilization, 4),
            "C": round(link.centrality, 4),
            "B": round(link.burst_trend, 4),
            "alpha_U": round((w["alpha"] if comp.get("current_util", True) else 0.0) * link.utilization, 4),
            "beta_U_hat": round((w["beta"] if comp.get("prediction", True) else 0.0) * link.predicted_utilization, 4),
            "gamma_C": round((w["gamma"] if comp.get("centrality", True) else 0.0) * link.centrality, 4),
            "delta_B": round((w["delta"] if comp.get("burst", True) else 0.0) * link.burst_trend, 4),
            "phi": round(link.potential, 4),
            "base_latency_ms": link.base_latency_ms,
            "edge_cost_w_gpar": round(link.base_latency_ms * (1.0 + 4.0 * max(0.0, link.potential)), 3),
        }

    grad_hist = eng.gradient_optimizer.history
    latest_grad = grad_hist[-1] if grad_hist else {}
    return jsonify({
        "status": "success",
        "step": eng.current_step,
        "algorithm": eng.algorithm,
        "active_ml_model": eng.predictor_manager.active_model_key,
        "available_links": list(eng.links.keys()),
        "weights": w,
        "effective_formula": eng.gradient_optimizer.get_effective_formula(),
        "features": features,
        "phi_breakdown": phi_terms,
        "gradient": {
            "learning_rate": eng.gradient_optimizer.learning_rate,
            "method": latest_grad.get("method", "Surrogate Sensitivity + SPSA with Bounded Simplex Projection"),
            "current_loss": latest_grad.get("loss", 0.0),
            "prev_loss": latest_grad.get("prev_loss", 0.0),
            "weight_deltas": latest_grad.get("weight_deltas", {"alpha": 0.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0}),
            "projection_bounds": [0.05, 0.70],
        },
    })


# ==================== EXTENDED RESEARCH HISTORY & EXPORTS ====================

@api_bp.route("/reports/research_history", methods=["GET"])
def get_research_history():
    return jsonify({
        "status": "success",
        "live_lab_sessions": sim_manager.research_db.get_recent_live_lab_sessions(15),
        "ablation_runs": sim_manager.research_db.get_recent_ablation_runs(10),
        "digital_twin_validations": sim_manager.digital_twin.validation_history[-20:],
    })


@api_bp.route("/reports/export_bundle", methods=["GET"])
def export_research_bundle():
    """Export CSV bundles for Live Lab comparison, time-series, queue history, decisions, twin, or ablation."""
    export_type = request.args.get("type", "live_lab_comparison")
    temp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    temp_path = Path(temp_file.name)
    lab = sim_manager.live_lab
    rows = []

    if export_type == "live_lab_comparison":
        state = lab.get_state()
        for r in state.get("rankings", []):
            s = r["summary"]
            rows.append({
                "metadata_topology": state["topology"],
                "metadata_scenario": state["scenario"],
                "metadata_intensity": state["intensity"],
                "metadata_seed": state["seed"],
                "metadata_steps": state["step"],
                "metadata_software": "GPAR-NET-AI-2.0",
                "rank": r["rank"],
                "algorithm": r["algorithm"],
                "objective_score": r["objective_score"],
                "mean_avg_latency_ms": s.get("mean_avg_latency_ms", 0.0),
                "mean_p95_latency_ms": s.get("mean_p95_latency_ms", 0.0),
                "mean_loss_pct": s.get("mean_loss_pct", 0.0),
                "mean_throughput_mbps": s.get("mean_throughput_mbps", 0.0),
                "mean_congestion_pct": s.get("mean_congestion_pct", 0.0),
                "mean_jains_fairness": s.get("mean_jains_fairness", 1.0),
                "total_route_changes": s.get("total_route_changes", 0),
            })
    elif export_type == "live_lab_series":
        steps = len(lab.time_series["dijkstra"]["latency"])
        for i in range(steps):
            for algo in ("dijkstra", "bellman_ford", "gpar_prediction", "gpar_gradient"):
                ts = lab.time_series[algo]
                rows.append({
                    "topology": lab.topology_name,
                    "scenario": lab.scenario_type,
                    "seed": lab.seed,
                    "tick": i + 1,
                    "algorithm": algo,
                    "latency_ms": ts["latency"][i],
                    "p95_latency_ms": ts["p95_latency"][i],
                    "loss_pct": ts["loss"][i],
                    "throughput_mbps": ts["throughput"][i],
                    "congestion_pct": ts["congestion"][i],
                    "jains_fairness": ts["fairness"][i],
                    "objective_score": ts["objective"][i],
                })
    elif export_type == "queue_history":
        for algo, eng in lab.engines.items():
            for lid, lnk in eng.links.items():
                for q in lnk.queue_history:
                    rows.append({"algorithm": algo, "link_id": lid, **q})
    elif export_type == "ai_decisions":
        for d in lab.engines["gpar_gradient"].decision_feed:
            rows.append({
                "tick": d.get("tick"),
                "event_type": d.get("event_type"),
                "target": d.get("target"),
                "prev_state": d.get("prev_state"),
                "new_state": d.get("new_state"),
                "reason": d.get("reason"),
            })
    elif export_type == "digital_twin":
        for v in sim_manager.digital_twin.validation_history:
            rows.append(v)
    elif export_type == "ablation" and lab.ablation_last_result:
        for c in lab.ablation_last_result.get("configurations", []):
            s = c["summary"]
            rows.append({
                "topology": lab.ablation_last_result["topology"],
                "scenario": lab.ablation_last_result["scenario"],
                "seed": lab.ablation_last_result["seed"],
                "rank": c.get("rank"),
                "key": c["key"],
                "label": c["label"],
                "objective_score": c["objective_score"],
                "avg_latency_ms": s.get("mean_avg_latency_ms", 0.0),
                "loss_pct": s.get("mean_loss_pct", 0.0),
                "congestion_pct": s.get("mean_congestion_pct", 0.0),
                "throughput_mbps": s.get("mean_throughput_mbps", 0.0),
                "jains_fairness": s.get("mean_jains_fairness", 1.0),
            })

    if sim_manager.research_db.write_dict_rows_csv(rows, temp_path):
        return send_file(
            str(temp_path),
            as_attachment=True,
            download_name=f"gpar_{export_type}_{lab.topology_name}_seed{lab.seed}.csv",
            mimetype="text/csv",
        )
    return jsonify({"status": "error", "message": f"No data available yet for export type '{export_type}'. Run simulation first."}), 404
