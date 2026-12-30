"""
AI Component Ablation Experiment Runner for GPAR NET-AI.
Evaluates 7 distinct routing configurations under identical topology, traffic trace,
and random seed to measure the real contribution of each AI/potential component.
"""

import copy
import random
import numpy as np
from typing import Dict, Any, List, Optional

from ml.traffic_prediction import PredictorManager
from ml.train_model import train_and_evaluate_all_models
from simulator.event_engine import SimulationEngine
from backend.live_lab import _resolve_intensity_pct


ABLATION_CONFIGS = [
    {
        "key": "static",
        "label": "Static Shortest Path (AI OFF)",
        "ai_enabled": False,
        "components": {"current_util": False, "prediction": False, "centrality": False, "burst": False, "gradient": False},
    },
    {
        "key": "current_util_only",
        "label": "Current Utilization Only (U)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": False, "centrality": False, "burst": False, "gradient": False},
    },
    {
        "key": "predictive",
        "label": "Predictive Routing (U + Û)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": True, "centrality": False, "burst": False, "gradient": False},
    },
    {
        "key": "no_centrality",
        "label": "GPAR Without Centrality (U + Û + B)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": True, "centrality": False, "burst": True, "gradient": True},
    },
    {
        "key": "no_burst",
        "label": "GPAR Without Burst Detection (U + Û + C)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": True, "centrality": True, "burst": False, "gradient": True},
    },
    {
        "key": "gpar_fixed",
        "label": "GPAR Fixed Weights (Gradient OFF)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": True, "centrality": True, "burst": True, "gradient": False},
    },
    {
        "key": "full_gpar_gradient",
        "label": "Full GPAR-Gradient (All Components ON)",
        "ai_enabled": True,
        "components": {"current_util": True, "prediction": True, "centrality": True, "burst": True, "gradient": True},
    },
]


def run_ablation_experiment(
    topology_name: str = "gpar_demo",
    scenario_type: str = "bursty",
    intensity_level: str = "heavy",
    steps: int = 40,
    random_seed: int = 42,
    predictor_manager=None,
) -> Dict[str, Any]:
    """Run all 7 ablation configurations on identical trace & seed and return measured comparison."""
    if predictor_manager is not None:
        pm = predictor_manager
    else:
        pm = PredictorManager()
        if not pm.load_models():
            pm = train_and_evaluate_all_models(save_to_disk=True)
    steps = max(10, min(150, int(steps)))

    random.seed(random_seed)
    np.random.seed(random_seed)
    ref_eng = SimulationEngine(topology_name=topology_name, algorithm="dijkstra", max_steps=steps, predictor_manager=pm)
    nodes = list(ref_eng.G.nodes())

    sc = scenario_type.lower()
    if sc == "hotspot":
        ref_eng.traffic_gen.configure_hotspot_scenario(nodes)
    elif sc == "normal":
        ref_eng.traffic_gen.configure_normal_scenario(nodes)
    elif sc == "surge":
        ref_eng.traffic_gen.configure_surge_scenario(nodes)
    elif sc == "bursty":
        ref_eng.traffic_gen.configure_bursty_scenario(nodes)
    else:
        ref_eng.traffic_gen.configure_distributed_scenario(nodes)

    pct = _resolve_intensity_pct(intensity_level)
    if pct is not None:
        ref_eng.traffic_gen.scale_to_intensity(pct, ref_eng.get_reference_bottleneck_capacity())

    flow_specs = [
        {
            "flow_id": f.flow_id,
            "source": f.source,
            "destination": f.destination,
            "traffic_type": f.traffic_type,
            "rate_mbps": f.base_rate_mbps,
            "duration_steps": f.duration_steps,
        }
        for f in ref_eng.traffic_gen.flows.values()
    ]
    shared_demands = [ref_eng.traffic_gen.step(t + 1) for t in range(steps)]

    results: List[Dict[str, Any]] = []
    static_summary = None

    for cfg in ABLATION_CONFIGS:
        random.seed(random_seed)
        np.random.seed(random_seed)
        eng = SimulationEngine(
            topology_name=topology_name,
            algorithm="gpar_gradient" if cfg["ai_enabled"] else "dijkstra",
            max_steps=steps,
            predictor_manager=pm,
        )
        eng.traffic_gen.flows.clear()
        for spec in flow_specs:
            eng.traffic_gen.add_flow(**spec)
        eng.set_ai_mode(ai_enabled=cfg["ai_enabled"], components=cfg["components"])

        for t in range(steps):
            eng.step(external_demands=copy.deepcopy(shared_demands[t]))

        summary = eng.metrics_collector.get_summary()
        if cfg["key"] == "static":
            static_summary = summary

        results.append({
            "key": cfg["key"],
            "label": cfg["label"],
            "ai_enabled": cfg["ai_enabled"],
            "components": dict(cfg["components"]),
            "effective_formula": eng.gradient_optimizer.get_effective_formula(),
            "final_weights": eng.gradient_optimizer.get_current_weights(),
            "summary": summary,
            "route_changes": eng.total_route_changes,
            "objective_score": summary.get("mean_objective_score", 0.0),
        })

    # Compute measured delta relative to static baseline
    if static_summary:
        base_lat = static_summary.get("mean_avg_latency_ms", 0.0)
        base_loss = static_summary.get("mean_loss_pct", 0.0)
        base_cong = static_summary.get("mean_congestion_pct", 0.0)
        base_obj = static_summary.get("mean_objective_score", 0.0)
        for row in results:
            s = row["summary"]
            row["delta_vs_static"] = {
                "latency_ms": round(s.get("mean_avg_latency_ms", 0.0) - base_lat, 3),
                "loss_pct": round(s.get("mean_loss_pct", 0.0) - base_loss, 3),
                "congestion_pct": round(s.get("mean_congestion_pct", 0.0) - base_cong, 3),
                "objective": round(s.get("mean_objective_score", 0.0) - base_obj, 4),
            }

    ranked = sorted(results, key=lambda r: (r["objective_score"], r["summary"].get("mean_avg_latency_ms", 9999)))
    for rank_idx, r in enumerate(ranked, start=1):
        r["rank"] = rank_idx

    return {
        "topology": topology_name,
        "scenario": scenario_type,
        "intensity": intensity_level,
        "steps": steps,
        "seed": random_seed,
        "configurations": results,
        "best_configuration": ranked[0]["key"] if ranked else None,
    }
