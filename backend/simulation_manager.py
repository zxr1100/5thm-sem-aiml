"""
Simulation Manager.
Maintains active simulation engine instance, handles automated stepping,
failure injection tests, and multi-algorithm benchmark comparisons.
"""

import random
import time
import uuid
import numpy as np
from typing import Dict, Any, List, Optional

from simulator.event_engine import SimulationEngine
from simulator.traffic_generator import TrafficGenerator
from backend.database import Database
from backend.research_db import ResearchDatabase
from backend.live_lab import LiveLabCoordinator
from backend.digital_twin import DigitalTwinManager
from config import Config


class SimulationManager:
    """Singleton Manager for the Network Simulation Environment."""

    def __init__(self):
        self.engine = SimulationEngine(topology_name="grid_4x4", algorithm="gpar_gradient")
        self.db = Database()
        self.research_db = ResearchDatabase()
        self.live_lab = LiveLabCoordinator(
            topology_name="gpar_demo",
            scenario_type="bursty",
            intensity_level="heavy",
            max_steps=100,
            seed=42,
        )
        self.digital_twin = DigitalTwinManager()
        self.session_id = f"SIM_{uuid.uuid4().hex[:8].upper()}"
        self.live_lab_session_id = f"LAB_{uuid.uuid4().hex[:8].upper()}"
        self.recent_steps_buffer: List[Dict[str, Any]] = []

    def reset_session(
        self,
        topology_name: Optional[str] = None,
        algorithm: Optional[str] = None,
        max_steps: Optional[int] = None,
    ):
        """Save previous session if it has data, then start fresh session."""
        self._flush_session_to_db()
        self.session_id = f"SIM_{uuid.uuid4().hex[:8].upper()}"
        self.recent_steps_buffer.clear()
        self.engine.reset(topology_name=topology_name, algorithm=algorithm, max_steps=max_steps)

    def step(self) -> Dict[str, Any]:
        """Perform one step, validate pending Digital Twin forecasts, and buffer for persistence."""
        already_completed = self.engine.is_completed()
        step_result = self.engine.step()
        if not already_completed:
            self.recent_steps_buffer.append(step_result)
            validations = self.digital_twin.validate_against_observed(self.engine)
            if validations:
                step_result["twin_validations"] = validations
        # Periodic auto-flush every 50 steps or upon completion
        if len(self.recent_steps_buffer) >= 50 or step_result.get("completed"):
            self._flush_session_to_db()
        return step_result

    def _flush_session_to_db(self):
        """Persist buffered session steps to SQLite."""
        if not self.recent_steps_buffer:
            return

        summary = self.engine.metrics_collector.get_summary()
        session_data = {
            "session_id": self.session_id,
            "topology": self.engine.topology_name,
            "algorithm": self.engine.algorithm,
            "total_steps": self.engine.current_step,
            "avg_latency": summary.get("mean_avg_latency_ms", 0.0),
            "p95_latency": summary.get("mean_p95_latency_ms", 0.0),
            "packet_loss_pct": summary.get("mean_loss_pct", 0.0),
            "throughput_mbps": summary.get("mean_throughput_mbps", 0.0),
            "congestion_pct": summary.get("mean_congestion_pct", 0.0),
            "jains_fairness": summary.get("mean_jains_fairness", 1.0),
        }

        try:
            self.db.save_session(session_data, self.recent_steps_buffer)
            self.recent_steps_buffer.clear()
        except Exception as e:
            print(f"Error saving session to DB: {e}")

    def run_benchmark_comparison(
        self,
        topology_name: str = "grid_4x4",
        scenario_type: str = "hotspot",
        steps: int = 40,
        random_seed: int = 42,
        include_dynamic_dijkstra: bool = True,
        intensity_level: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a rigorous comparative benchmark across routing algorithms:
        1. Dijkstra
        2. Bellman-Ford
        3. Dynamic Dijkstra (optional congestion-aware baseline without ML)
        4. GPAR-Prediction
        5. GPAR-Gradient

        Under EXACTLY identical topologies, shared generated traffic traces, and seeds.
        """
        algorithms = ["dijkstra", "bellman_ford"]
        if include_dynamic_dijkstra:
            algorithms.append("dynamic_dijkstra")
        algorithms.extend(["gpar_prediction", "gpar_gradient"])

        # Pre-generate ONE shared deterministic traffic trace for fair comparison
        random.seed(random_seed)
        np.random.seed(random_seed)
        ref_engine = SimulationEngine(topology_name=topology_name, algorithm="dijkstra", max_steps=steps)
        nodes = list(ref_engine.G.nodes())
        if scenario_type == "hotspot":
            ref_engine.traffic_gen.configure_hotspot_scenario(nodes)
        elif scenario_type == "bursty":
            ref_engine.traffic_gen.configure_bursty_scenario(nodes)
        elif scenario_type == "normal":
            ref_engine.traffic_gen.configure_normal_scenario(nodes)
        elif scenario_type == "surge":
            ref_engine.traffic_gen.configure_surge_scenario(nodes)
        else:
            ref_engine.traffic_gen.configure_distributed_scenario(nodes)

        ref_bottleneck = ref_engine.get_reference_bottleneck_capacity()
        if intensity_level:
            from backend.live_lab import _resolve_intensity_pct
            pct = _resolve_intensity_pct(intensity_level)
            if pct is not None:
                ref_engine.traffic_gen.scale_to_intensity(pct, ref_bottleneck)

        shared_demands_trace: List[Dict[str, float]] = []
        for step_idx in range(1, steps + 1):
            shared_demands_trace.append(ref_engine.traffic_gen.step(step_idx))

        flow_specs = [
            {
                "flow_id": f.flow_id,
                "source": f.source,
                "destination": f.destination,
                "traffic_type": f.traffic_type,
                "rate_mbps": f.base_rate_mbps,
                "duration_steps": f.duration_steps,
            }
            for f in ref_engine.traffic_gen.flows.values()
        ]

        results: Dict[str, Any] = {}
        for algo in algorithms:
            random.seed(random_seed)
            np.random.seed(random_seed)

            test_engine = SimulationEngine(
                topology_name=topology_name,
                algorithm=algo,
                max_steps=steps,
            )
            test_engine.traffic_gen.flows.clear()
            for spec in flow_specs:
                test_engine.traffic_gen.add_flow(
                    flow_id=spec["flow_id"],
                    source=spec["source"],
                    destination=spec["destination"],
                    traffic_type=spec["traffic_type"],
                    rate_mbps=spec["rate_mbps"],
                    duration_steps=spec["duration_steps"],
                )

            step_history = []
            for step_idx in range(steps):
                step_history.append(test_engine.step(external_demands=shared_demands_trace[step_idx]))

            summary = test_engine.metrics_collector.get_summary()

            lat_series = [s["metrics"]["avg_latency_ms"] for s in step_history]
            p95_series = [s["metrics"]["p95_latency_ms"] for s in step_history]
            loss_series = [s["metrics"]["packet_loss_pct"] for s in step_history]
            cong_series = [s["metrics"]["congestion_pct"] for s in step_history]
            fair_series = [s["metrics"]["jains_fairness"] for s in step_history]
            thru_series = [s["metrics"]["total_throughput_mbps"] for s in step_history]
            obj_series = [s["metrics"]["objective_score"] for s in step_history]

            results[algo] = {
                "summary": summary,
                "time_series": {
                    "latency": lat_series,
                    "p95_latency": p95_series,
                    "loss": loss_series,
                    "congestion": cong_series,
                    "fairness": fair_series,
                    "throughput": thru_series,
                    "objective": obj_series,
                }
            }

        # Estimate reference offered load / capacity ratio cleanly
        total_offered = sum(f["rate_mbps"] for f in flow_specs)
        total_cap = sum(l.capacity_mbps for l in ref_engine.links.values()) or 1.0
        lp_bound = min(1.0, round(total_offered / max(ref_bottleneck, total_cap * 0.25), 4))

        return {
            "topology": topology_name,
            "scenario": scenario_type,
            "steps": steps,
            "seed": random_seed,
            "reference_bottleneck_mbps": ref_bottleneck,
            "lp_min_max_utilization_bound": round(lp_bound, 4),
            "algorithms": results,
        }

    def run_failure_experiment(
        self,
        topology_name: str = "abilene",
        fail_step: int = 12,
        total_steps: int = 35,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs the Failure Resilience Experiment from the synopsis:
        Fails a critical backbone link mid-run and compares actual stabilization
        time and post-failure latency for Dijkstra vs GPAR under identical traffic.
        """
        exp_results = {}

        random.seed(random_seed)
        np.random.seed(random_seed)
        ref_eng = SimulationEngine(topology_name=topology_name, algorithm="dijkstra", max_steps=total_steps)
        ref_nodes = list(ref_eng.G.nodes())
        ref_eng.traffic_gen.configure_hotspot_scenario(ref_nodes)
        shared_demands = [ref_eng.traffic_gen.step(s) for s in range(1, total_steps + 1)]

        link_to_fail = list(ref_eng.links.keys())[0]
        for lid in ref_eng.links.keys():
            if "CHIC" in lid or "IPLS" in lid or lid in ("L_R1_R2", "L_R2_R3"):
                link_to_fail = lid
                break

        for algo in ["dijkstra", "bellman_ford", "gpar_prediction", "gpar_gradient"]:
            random.seed(random_seed)
            np.random.seed(random_seed)
            eng = SimulationEngine(topology_name=topology_name, algorithm=algo, max_steps=total_steps)
            nodes = list(eng.G.nodes())
            eng.traffic_gen.configure_hotspot_scenario(nodes)

            latencies = []
            losses = []
            pre_route = None
            post_route = None
            recovery_steps = 1

            for s in range(1, total_steps + 1):
                if s == fail_step:
                    eng.fail_link(link_to_fail)

                res = eng.step(external_demands=shared_demands[s - 1])
                lat = res["metrics"]["avg_latency_ms"]
                loss = res["metrics"]["packet_loss_pct"]
                latencies.append(lat)
                losses.append(loss)

                first_flow = next(iter(eng.traffic_gen.flows.values()), None)
                if first_flow:
                    if s == fail_step - 1:
                        pre_route = list(first_flow.current_path)
                    elif s == fail_step:
                        post_route = list(first_flow.current_path)

            # Compute measured recovery steps from fail_step until latency within 10% of settled tail
            post_lats = latencies[fail_step - 1:]
            settled_tail = float(np.mean(latencies[-6:])) if latencies else 0.0
            for idx, l_val in enumerate(post_lats):
                if abs(l_val - settled_tail) <= max(1.0, 0.1 * settled_tail):
                    recovery_steps = idx + 1
                    break
            else:
                recovery_steps = len(post_lats)

            exp_results[algo] = {
                "failed_link": link_to_fail,
                "pre_failure_route": pre_route,
                "post_failure_route": post_route,
                "latency_series": latencies,
                "loss_series": losses,
                "peak_latency_ms": round(float(np.max(post_lats)), 2) if post_lats else 0.0,
                "settled_latency_ms": round(settled_tail, 2),
                "recovery_steps": int(recovery_steps),
            }

        return {
            "topology": topology_name,
            "fail_step": fail_step,
            "total_steps": total_steps,
            "comparison": exp_results
        }


# Global singleton instance
sim_manager = SimulationManager()

