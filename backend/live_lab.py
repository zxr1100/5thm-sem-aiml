"""
Four-Way Synchronized Simulation Coordinator for GPAR NET-AI Live Lab.
Executes Dijkstra, Bellman-Ford, GPAR-Prediction, and GPAR-Gradient in exact lockstep
under identical topologies, random seeds, shared traffic demand traces, and injected events.
"""

import copy
import random
import threading
import numpy as np
from typing import Dict, Any, List, Optional

from ml.traffic_prediction import PredictorManager
from ml.train_model import train_and_evaluate_all_models
from simulator.event_engine import SimulationEngine
from simulator.traffic_generator import TrafficGenerator


CANONICAL_ALGOS = ["dijkstra", "bellman_ford", "gpar_prediction", "gpar_gradient"]

INTENSITY_PCT_MAP = {
    "light": 30.0,
    "normal": 60.0,
    "heavy": 85.0,
    "congestion": 110.0,
    "extreme": 150.0,
}


def _resolve_intensity_pct(intensity) -> Optional[float]:
    if intensity is None or intensity == "raw":
        return None
    if isinstance(intensity, (int, float)):
        return float(intensity)
    key = str(intensity).strip().lower()
    if key in INTENSITY_PCT_MAP:
        return INTENSITY_PCT_MAP[key]
    try:
        return float(key)
    except ValueError:
        return 85.0


def _get_predictor_manager() -> PredictorManager:
    pm = PredictorManager()
    if not pm.load_models():
        pm = train_and_evaluate_all_models(save_to_disk=True)
    return pm


class LiveLabCoordinator:
    """Manages four isolated SimulationEngine instances running in lockstep."""

    def __init__(
        self,
        topology_name: str = "gpar_demo",
        scenario_type: str = "bursty",
        intensity_level: str = "heavy",
        max_steps: int = 100,
        seed: int = 42,
    ):
        self._lock = threading.RLock()
        self.shared_predictor_manager = _get_predictor_manager()
        self.topology_name = topology_name
        self.scenario_type = scenario_type
        self.intensity_level = intensity_level
        self.max_steps = max_steps
        self.seed = seed
        self.current_step = 0
        self.engines: Dict[str, SimulationEngine] = {}
        self.reference_traffic_gen = TrafficGenerator()
        self.event_timeline: List[Dict[str, Any]] = []
        self.time_series: Dict[str, Dict[str, List[float]]] = {}
        self.ablation_last_result: Optional[Dict[str, Any]] = None
        self.ai_experiment_last_result: Optional[Dict[str, Any]] = None
        self.reset(
            topology_name=topology_name,
            scenario_type=scenario_type,
            intensity_level=intensity_level,
            max_steps=max_steps,
            seed=seed,
        )

    def reset(
        self,
        topology_name: Optional[str] = None,
        scenario_type: Optional[str] = None,
        intensity_level: Optional[str] = None,
        max_steps: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Reset all four engines to identical starting topology, flows, and RNG seed."""
        with self._lock:
            if topology_name is not None:
                self.topology_name = topology_name
            if scenario_type is not None:
                self.scenario_type = scenario_type
            if intensity_level is not None:
                self.intensity_level = intensity_level
            if max_steps is not None:
                self.max_steps = None if int(max_steps) <= 0 else int(max_steps)
            if seed is not None:
                self.seed = int(seed)

            self.current_step = 0
            self.event_timeline = []
            self.engines = {}
            self.time_series = {
                algo: {
                    "latency": [],
                    "p95_latency": [],
                    "loss": [],
                    "throughput": [],
                    "congestion": [],
                    "fairness": [],
                    "objective": [],
                    "route_changes": [],
                }
                for algo in CANONICAL_ALGOS
            }

            for algo in CANONICAL_ALGOS:
                random.seed(self.seed)
                np.random.seed(self.seed)
                eng = SimulationEngine(
                    topology_name=self.topology_name,
                    algorithm=algo,
                    max_steps=self.max_steps,
                    predictor_manager=self.shared_predictor_manager,
                )
                self.engines[algo] = eng

            self._apply_shared_scenario(
                scenario=self.scenario_type,
                intensity=self.intensity_level,
                record_event=False,
            )
            self._record_event(
                "init",
                "all",
                f"Initialized 4-way Lab ({self.topology_name}, {self.scenario_type}, intensity={self.intensity_level}, seed={self.seed})",
            )
            return self.get_state()

    def _record_event(self, event_type: str, target: str, description: str):
        self.event_timeline.append({
            "tick": self.current_step,
            "event_type": event_type,
            "target": target,
            "description": description,
        })
        if len(self.event_timeline) > 120:
            self.event_timeline = self.event_timeline[-120:]

    def _sync_flows_from_reference(self):
        """Mirror reference_traffic_gen flows identically into all 4 isolated engines."""
        flow_specs = [
            {
                "flow_id": f.flow_id,
                "source": f.source,
                "destination": f.destination,
                "traffic_type": f.traffic_type,
                "rate_mbps": f.base_rate_mbps,
                "duration_steps": f.duration_steps,
            }
            for f in self.reference_traffic_gen.flows.values()
        ]
        for eng in self.engines.values():
            eng.traffic_gen.flows.clear()
            for spec in flow_specs:
                eng.traffic_gen.add_flow(
                    flow_id=spec["flow_id"],
                    source=spec["source"],
                    destination=spec["destination"],
                    traffic_type=spec["traffic_type"],
                    rate_mbps=spec["rate_mbps"],
                    duration_steps=spec["duration_steps"],
                )
            eng._refresh_topology_state()

    def _apply_shared_scenario(
        self,
        scenario: str,
        intensity: Optional[str] = None,
        record_event: bool = True,
    ):
        ref_eng = self.engines["dijkstra"]
        nodes = list(ref_eng.G.nodes())
        self.scenario_type = scenario
        if intensity:
            self.intensity_level = intensity

        random.seed(self.seed + self.current_step)
        np.random.seed(self.seed + self.current_step)

        sc = scenario.lower()
        if sc == "hotspot":
            self.reference_traffic_gen.configure_hotspot_scenario(nodes)
        elif sc == "normal":
            self.reference_traffic_gen.configure_normal_scenario(nodes)
        elif sc == "surge":
            self.reference_traffic_gen.configure_surge_scenario(nodes)
        elif sc == "bursty":
            self.reference_traffic_gen.configure_bursty_scenario(nodes)
        else:
            self.reference_traffic_gen.configure_distributed_scenario(nodes)

        pct = _resolve_intensity_pct(self.intensity_level)
        if pct is not None:
            self.reference_traffic_gen.scale_to_intensity(
                pct, ref_eng.get_reference_bottleneck_capacity()
            )

        self._sync_flows_from_reference()
        if record_event:
            self._record_event(
                "traffic_scenario",
                scenario,
                f"Applied '{scenario}' scenario (intensity={self.intensity_level}) across all 4 engines",
            )

    def configure_traffic(self, scenario: str, intensity: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            self._apply_shared_scenario(scenario=scenario, intensity=intensity, record_event=True)
            return self.get_state()

    def set_intensity(self, intensity: str) -> Dict[str, Any]:
        with self._lock:
            self.intensity_level = intensity
            ref_eng = self.engines["dijkstra"]
            pct = _resolve_intensity_pct(intensity)
            if pct is not None:
                self.reference_traffic_gen.scale_to_intensity(
                    pct, ref_eng.get_reference_bottleneck_capacity()
                )
            self._sync_flows_from_reference()
            self._record_event(
                "intensity_change",
                intensity,
                f"Scaled total offered demand to '{intensity}' of {ref_eng.get_reference_bottleneck_capacity()} Mbps bottleneck reference",
            )
            return self.get_state()

    def set_duration(self, max_steps: int) -> Dict[str, Any]:
        with self._lock:
            val = None if int(max_steps) <= 0 else int(max_steps)
            self.max_steps = val
            for eng in self.engines.values():
                eng.max_steps = val
            return self.get_state()

    def add_custom_flow(
        self,
        source: str,
        destination: str,
        rate_mbps: float,
        traffic_type: str = "constant",
        duration_steps: int = 500,
    ) -> Dict[str, Any]:
        with self._lock:
            flow_id = f"F_LAB_{len(self.reference_traffic_gen.flows) + 1}_{source}->{destination}"
            self.reference_traffic_gen.add_flow(
                flow_id=flow_id,
                source=source,
                destination=destination,
                traffic_type=traffic_type,
                rate_mbps=float(rate_mbps),
                duration_steps=int(duration_steps),
            )
            self._sync_flows_from_reference()
            self._record_event(
                "custom_flow",
                flow_id,
                f"Added custom {traffic_type} flow {source}->{destination} @ {rate_mbps} Mbps",
            )
            return self.get_state()

    def step(self, steps: int = 1) -> Dict[str, Any]:
        """Advance all 4 engines by `steps` synchronized ticks with identical demand vectors."""
        with self._lock:
            steps = max(1, min(100, int(steps)))
            latest_results: Dict[str, Any] = {}
            for _ in range(steps):
                if self.max_steps is not None and self.current_step >= self.max_steps:
                    break

                next_tick = self.current_step + 1
                random.seed(self.seed + next_tick * 31)
                np.random.seed(self.seed + next_tick * 31)
                step_demands = self.reference_traffic_gen.step(next_tick)

                for algo in CANONICAL_ALGOS:
                    res = self.engines[algo].step(external_demands=copy.deepcopy(step_demands))
                    latest_results[algo] = res
                    m = res["metrics"]
                    ts = self.time_series[algo]
                    ts["latency"].append(m["avg_latency_ms"])
                    ts["p95_latency"].append(m["p95_latency_ms"])
                    ts["loss"].append(m["packet_loss_pct"])
                    ts["throughput"].append(m["total_throughput_mbps"])
                    ts["congestion"].append(m["congestion_pct"])
                    ts["fairness"].append(m["jains_fairness"])
                    ts["objective"].append(m["objective_score"])
                    ts["route_changes"].append(m.get("route_changes", 0))

                self.current_step = self.engines["dijkstra"].current_step

            return self.get_state(latest_step_results=latest_results)

    # ---- Shared Topology & Network Events ----
    def add_node(self, node_id=None, name=None, x=400.0, y=250.0) -> Dict[str, Any]:
        with self._lock:
            created = None
            for algo in CANONICAL_ALGOS:
                nid = self.engines[algo].add_node(node_id=created or node_id, name=name, x=x, y=y)
                if created is None:
                    created = nid
            self._record_event("topology_node_add", str(created), f"Added router node {created} across all 4 engines")
            return self.get_state()

    def update_node(self, node_id: str, x=None, y=None, name=None) -> Dict[str, Any]:
        with self._lock:
            for eng in self.engines.values():
                eng.update_node(node_id=node_id, x=x, y=y, name=name)
            return self.get_state()

    def delete_node(self, node_id: str) -> Dict[str, Any]:
        with self._lock:
            self.reference_traffic_gen.flows = {
                fid: f for fid, f in self.reference_traffic_gen.flows.items()
                if f.source != node_id and f.destination != node_id
            }
            for eng in self.engines.values():
                eng.delete_node(node_id)
            self._record_event("topology_node_delete", node_id, f"Deleted router {node_id} and incident links")
            return self.get_state()

    def add_link(self, u: str, v: str, capacity_mbps=100.0, base_latency_ms=5.0, directed=False) -> Dict[str, Any]:
        with self._lock:
            lid = None
            for eng in self.engines.values():
                lid = eng.add_link(u, v, capacity_mbps=capacity_mbps, base_latency_ms=base_latency_ms, directed=directed)
            if lid:
                self._record_event("topology_link_add", lid, f"Connected link {lid} ({capacity_mbps} Mbps, {base_latency_ms} ms)")
            return self.get_state()

    def update_link_properties(self, link_id: str, **kwargs) -> Dict[str, Any]:
        with self._lock:
            for eng in self.engines.values():
                eng.update_link_properties(link_id=link_id, **kwargs)
            self._record_event("topology_link_edit", link_id, f"Updated link {link_id} properties identically")
            return self.get_state()

    def delete_link(self, link_id: str) -> Dict[str, Any]:
        with self._lock:
            for eng in self.engines.values():
                eng.delete_link(link_id)
            self._record_event("topology_link_delete", link_id, f"Deleted link {link_id} identically")
            return self.get_state()

    def fail_link(self, link_id: str) -> Dict[str, Any]:
        with self._lock:
            ok = True
            for eng in self.engines.values():
                ok = eng.fail_link(link_id) and ok
            if ok:
                self._record_event("link_failure", link_id, f"Injected simultaneous link failure on {link_id}")
            return self.get_state()

    def reduce_bandwidth(self, link_id: str, factor: float = 0.4) -> Dict[str, Any]:
        with self._lock:
            factor = max(0.1, min(1.0, float(factor)))
            ref_link = self.engines["dijkstra"].links.get(link_id)
            if not ref_link:
                return self.get_state()
            new_cap = round(max(10.0, ref_link.capacity_mbps * factor), 1)
            for eng in self.engines.values():
                eng.update_link_properties(link_id=link_id, capacity_mbps=new_cap)
            self._record_event(
                "bandwidth_reduction",
                link_id,
                f"Reduced capacity of {link_id} from {ref_link.capacity_mbps} Mbps to {new_cap} Mbps",
            )
            return self.get_state()

    def restore_network(self) -> Dict[str, Any]:
        with self._lock:
            restored = []
            for eng in self.engines.values():
                for lid in list(eng.failed_links):
                    eng.restore_link(lid)
                    if lid not in restored:
                        restored.append(lid)
            # Also restore original preset link capacities if topology wasn't custom
            from simulator.topology import create_topology
            if self.topology_name in ("grid_4x4", "erdos_renyi", "barabasi_albert", "abilene", "geant", "gpar_demo"):
                base_G = create_topology(self.topology_name)
                for u, v, data in base_G.edges(data=True):
                    lid = data.get("id") or f"L_{u}_{v}"
                    lid_rev = f"L_{v}_{u}"
                    orig_cap = data.get("capacity", data.get("capacity_mbps", 100.0))
                    for eng in self.engines.values():
                        target_id = lid if lid in eng.links else (lid_rev if lid_rev in eng.links else None)
                        if target_id:
                            eng.update_link_properties(
                                target_id,
                                capacity_mbps=orig_cap,
                                status="active",
                            )
            self._record_event(
                "network_restore",
                "all",
                f"Restored failed links ({', '.join(restored) or 'capacities reset'}) identically across all 4 engines",
            )
            return self.get_state()

    def get_queue_comparison(self, link_id: Optional[str] = None, node_id: Optional[str] = None) -> Dict[str, Any]:
        """Return actual per-link queue occupancy and telemetry across all 4 algorithms."""
        with self._lock:
            ref_eng = self.engines["dijkstra"]
            selected_links: List[str] = []
            if node_id and node_id in ref_eng.G:
                for lid, lnk in ref_eng.links.items():
                    if lnk.u == node_id or lnk.v == node_id:
                        selected_links.append(lid)
            elif link_id and link_id in ref_eng.links:
                selected_links = [link_id]
            elif ref_eng.links:
                # Default to most utilized or bottleneck link
                best_lid = max(
                    ref_eng.links.values(),
                    key=lambda l: (l.utilization, l.queue_occupancy_mbits, -l.capacity_mbps),
                ).id
                selected_links = [best_lid]

            primary_link = selected_links[0] if selected_links else None
            per_algo = {}
            if primary_link:
                for algo, eng in self.engines.items():
                    lnk = eng.links.get(primary_link)
                    if lnk:
                        per_algo[algo] = {
                            "link": lnk.to_dict(),
                            "queue_history": list(lnk.queue_history),
                        }

            node_queues = {}
            if node_id:
                for lid in selected_links:
                    node_queues[lid] = {
                        algo: self.engines[algo].links[lid].to_dict()
                        for algo in CANONICAL_ALGOS
                        if lid in self.engines[algo].links
                    }

            return {
                "selected_link_id": primary_link,
                "selected_node_id": node_id,
                "available_links": list(ref_eng.links.keys()),
                "per_algorithm": per_algo,
                "node_connected_links": node_queues,
            }

    def run_ai_on_off_experiment(
        self,
        steps: int = 35,
    ) -> Dict[str, Any]:
        """
        Run a controlled AI ON vs AI OFF experiment on the current topology & scenario
        under identical traffic demand traces without contaminating the canonical 4-way benchmark.
        """
        with self._lock:
            steps = max(10, min(100, int(steps)))
            ref_eng = self.engines["dijkstra"]
            nodes = list(ref_eng.G.nodes())
            flow_specs = [
                {
                    "flow_id": f.flow_id,
                    "source": f.source,
                    "destination": f.destination,
                    "traffic_type": f.traffic_type,
                    "rate_mbps": f.base_rate_mbps,
                    "duration_steps": f.duration_steps,
                }
                for f in self.reference_traffic_gen.flows.values()
            ]
            random.seed(self.seed + 777)
            np.random.seed(self.seed + 777)
            demands_trace = [self.reference_traffic_gen.step(i + 1) for i in range(steps)]

            outcomes = {}
            for label, ai_flag in [("ai_off", False), ("ai_on", True)]:
                random.seed(self.seed + 777)
                np.random.seed(self.seed + 777)
                eng = self.engines["gpar_gradient"].clone_state(max_extra_steps=steps)
                eng.reset(topology_name=self.topology_name, algorithm="gpar_gradient", max_steps=steps)
                eng.traffic_gen.flows.clear()
                for spec in flow_specs:
                    eng.traffic_gen.add_flow(**spec)
                eng.set_ai_mode(ai_enabled=ai_flag)
                for t in range(steps):
                    eng.step(external_demands=copy.deepcopy(demands_trace[t]))
                outcomes[label] = {
                    "ai_enabled": ai_flag,
                    "mode_label": eng.get_ai_state()["active_routing_mode"],
                    "summary": eng.metrics_collector.get_summary(),
                    "time_series": {
                        "latency": [s["avg_latency_ms"] for s in eng.metrics_collector.step_history],
                        "loss": [s["packet_loss_pct"] for s in eng.metrics_collector.step_history],
                        "congestion": [s["congestion_pct"] for s in eng.metrics_collector.step_history],
                        "objective": [s["objective_score"] for s in eng.metrics_collector.step_history],
                    },
                }

            self.ai_experiment_last_result = {
                "topology": self.topology_name,
                "scenario": self.scenario_type,
                "intensity": self.intensity_level,
                "steps": steps,
                "seed": self.seed,
                "outcomes": outcomes,
            }
            return self.ai_experiment_last_result

    def get_state(self, latest_step_results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            ref_eng = self.engines["dijkstra"]
            bottleneck = ref_eng.get_reference_bottleneck_capacity()
            total_offered = round(
                sum(f.base_rate_mbps for f in self.reference_traffic_gen.flows.values() if f.is_active), 2
            )

            panels = {}
            rankings = []
            for algo in CANONICAL_ALGOS:
                eng = self.engines[algo]
                summary = eng.metrics_collector.get_summary()
                latest_metrics = (
                    eng.metrics_collector.step_history[-1]
                    if eng.metrics_collector.step_history
                    else {
                        "step": 0,
                        "avg_latency_ms": 0.0,
                        "p95_latency_ms": 0.0,
                        "packet_loss_pct": 0.0,
                        "total_throughput_mbps": 0.0,
                        "total_offered_mbps": total_offered,
                        "congestion_pct": 0.0,
                        "congested_links_count": 0,
                        "avg_utilization": 0.0,
                        "max_utilization": 0.0,
                        "jains_fairness": 1.0,
                        "objective_score": 0.0,
                        "route_changes": 0,
                    }
                )
                snap = eng.get_topology_snapshot()
                pred_warnings = [
                    {
                        "link_id": l.id,
                        "utilization": round(l.utilization * 100, 1),
                        "predicted_utilization": round(l.predicted_utilization * 100, 1),
                    }
                    for l in eng.links.values()
                    if l.status != "failed" and l.predicted_utilization >= 0.75
                ]

                obj_score = (
                    summary.get("mean_objective_score", 0.0)
                    if eng.current_step > 0
                    else 0.0
                )
                panels[algo] = {
                    "algorithm": algo,
                    "is_proposed_ai": algo == "gpar_gradient",
                    "step": eng.current_step,
                    "latest_metrics": latest_metrics,
                    "summary": summary,
                    "topology": snap,
                    "flows": [f.to_dict() for f in eng.traffic_gen.flows.values()],
                    "weights": eng.gradient_optimizer.get_current_weights(),
                    "ai_state": eng.get_ai_state(),
                    "predicted_warnings": pred_warnings,
                    "total_route_changes": eng.total_route_changes,
                    "decision_feed": list(eng.decision_feed)[:12],
                    "route_explanation": eng.decision_feed[0] if eng.decision_feed else None,
                    "objective_score": obj_score,
                }
                rankings.append({
                    "algorithm": algo,
                    "objective_score": obj_score,
                    "summary": summary,
                })

            rankings.sort(key=lambda r: (r["objective_score"], r["summary"].get("mean_avg_latency_ms", 9999)))
            best_algo = rankings[0]["algorithm"] if self.current_step > 0 else None
            for idx, r in enumerate(rankings):
                r["rank"] = idx + 1
                if best_algo and r["algorithm"] in panels:
                    panels[r["algorithm"]]["is_best_performer"] = (r["algorithm"] == best_algo)

            gpar_eng = self.engines["gpar_gradient"]
            first_flow = next(iter(gpar_eng.traffic_gen.flows.values()), None)
            gpar_exp = None
            if first_flow is not None:
                dijk_flow = self.engines["dijkstra"].traffic_gen.flows.get(first_flow.flow_id)
                gpar_exp = gpar_eng.explain_flow_route(first_flow, [])
                gpar_exp["dijkstra_baseline_route"] = list(dijk_flow.current_path) if dijk_flow else []

            return {
                "status": "success",
                "step": self.current_step,
                "max_steps": self.max_steps,
                "completed": (self.max_steps is not None and self.current_step >= self.max_steps),
                "topology": self.topology_name,
                "scenario": self.scenario_type,
                "intensity": self.intensity_level,
                "seed": self.seed,
                "reference_bottleneck_mbps": bottleneck,
                "total_offered_mbps": total_offered,
                "best_performer": best_algo,
                "rankings": rankings,
                "panels": panels,
                "time_series": self.time_series,
                "event_timeline": self.event_timeline[-30:],
                "flows": [f.to_dict() for f in self.reference_traffic_gen.flows.values()],
                "gpar_route_explanations": gpar_exp,
            }
