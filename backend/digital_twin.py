"""
Predictive Network Digital Twin & Future Congestion Intelligence.
Captures an exact deep snapshot of a running SimulationEngine without modifying it,
runs independent recursive multi-horizon forward simulations, evaluates What-If experiments,
recommends routes, and validates past forecasts against actual observed simulation outcomes.
"""

import copy
import math
import networkx as nx
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from simulator.event_engine import SimulationEngine


VALID_HORIZONS = [1, 5, 10, 20, 50]


class DigitalTwinManager:
    """Manages snapshots, forward forecasts, what-if runs, and validation ledger."""

    def __init__(self):
        self.forecast_ledger: List[Dict[str, Any]] = []
        self.validation_history: List[Dict[str, Any]] = []
        self.last_forecast_bundle: Optional[Dict[str, Any]] = None
        self.closed_loop_experimental: bool = False

    def _forecast_flow_demands_without_leakage(
        self, twin_engine: SimulationEngine, future_step: int, traffic_multiplier: float = 1.0
    ) -> Dict[str, float]:
        """
        Estimate future demand for horizon steps WITHOUT peering into future main-simulation RNG draws.
        Uses only current/historical flow configuration expectations & deterministic waveform structure.
        """
        demands: Dict[str, float] = {}
        for fid, flow in twin_engine.traffic_gen.flows.items():
            if not flow.is_active:
                demands[fid] = 0.0
                continue
            rate = float(flow.base_rate_mbps)
            if flow.traffic_type == "bursty":
                # Deterministic expectation of periodic burst cycle (no future random noise)
                rate = rate * 2.2 if (future_step % 8 in (0, 1)) else rate * 0.85
            elif flow.traffic_type == "hotspot":
                if future_step % 12 in (3, 4, 5):
                    rate *= 1.3
            demands[fid] = round(max(0.0, rate * traffic_multiplier), 3)
        return demands

    def run_forecast(
        self,
        source_engine: SimulationEngine,
        horizon_ticks: int = 10,
        what_if: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Clone `source_engine` state cleanly and simulate `horizon_ticks` steps ahead.
        Produces side-by-side Current vs Predicted Twin state, congestion warnings, and candidate routes.
        """
        horizon = int(horizon_ticks) if int(horizon_ticks) in VALID_HORIZONS else max(1, min(50, int(horizon_ticks)))
        what_if = what_if or {}
        is_hypothetical = bool(
            what_if.get("traffic_multiplier", 1.0) != 1.0
            or what_if.get("fail_link_id")
            or what_if.get("bandwidth_reduce_link_id")
            or what_if.get("add_link")
            or what_if.get("ai_enabled") is not None
            or what_if.get("custom_weights")
            or what_if.get("forced_route")
        )

        # 1. Capture untouched CURRENT state snapshot
        current_snap = source_engine.get_topology_snapshot()
        current_summary = source_engine.metrics_collector.get_summary()
        current_latest = (
            dict(source_engine.metrics_collector.step_history[-1])
            if source_engine.metrics_collector.step_history
            else {
                "step": source_engine.current_step,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "packet_loss_pct": 0.0,
                "total_throughput_mbps": 0.0,
                "congestion_pct": 0.0,
                "jains_fairness": 1.0,
                "objective_score": 0.0,
            }
        )
        current_flows = [f.to_dict() for f in source_engine.traffic_gen.flows.values()]
        current_links_map = {l.id: l.to_dict() for l in source_engine.links.values()}

        # 2. Deep-clone into isolated twin engine
        twin = source_engine.clone_state(max_extra_steps=horizon + 5)

        # Apply optional What-If modifications strictly inside the cloned twin
        traffic_mult = float(what_if.get("traffic_multiplier", 1.0))
        if what_if.get("fail_link_id"):
            twin.fail_link(str(what_if["fail_link_id"]))
        if what_if.get("bandwidth_reduce_link_id"):
            rlid = str(what_if["bandwidth_reduce_link_id"])
            factor = max(0.1, min(2.0, float(what_if.get("bandwidth_scale", 0.5))))
            if rlid in twin.links:
                new_cap = round(max(10.0, twin.links[rlid].capacity_mbps * factor), 1)
                twin.update_link_properties(rlid, capacity_mbps=new_cap)
        if what_if.get("add_link"):
            al = what_if["add_link"]
            if al.get("u") and al.get("v"):
                twin.add_link(
                    al["u"],
                    al["v"],
                    capacity_mbps=float(al.get("capacity_mbps", 160.0)),
                    base_latency_ms=float(al.get("base_latency_ms", 4.0)),
                    directed=bool(al.get("directed", False)),
                )
        if what_if.get("ai_enabled") is not None:
            twin.set_ai_mode(ai_enabled=bool(what_if["ai_enabled"]))
        if what_if.get("custom_weights"):
            cw = what_if["custom_weights"]
            twin.gradient_optimizer.reset(
                (float(cw.get("alpha", 0.35)), float(cw.get("beta", 0.35)),
                 float(cw.get("gamma", 0.15)), float(cw.get("delta", 0.15))),
                preserve_components=True,
            )

        # 3. Execute forward recursive rollout
        twin_trajectory = []
        base_tick = source_engine.current_step
        for h in range(1, horizon + 1):
            est_demands = self._forecast_flow_demands_without_leakage(
                twin, base_tick + h, traffic_multiplier=traffic_mult
            )
            step_res = twin.step(external_demands=est_demands)
            twin_trajectory.append(step_res["metrics"])

        twin_snap = twin.get_topology_snapshot()
        twin_latest = twin_trajectory[-1] if twin_trajectory else current_latest
        twin_flows = [f.to_dict() for f in twin.traffic_gen.flows.values()]

        # Recursive uncertainty widens with sqrt(horizon)
        uncertainty_band = round(min(0.35, 0.045 * math.sqrt(horizon)), 4)

        # 4. Future Congestion Map & Warning Cards
        congestion_map = []
        warning_cards = []
        for lid, twin_link in twin.links.items():
            cur_link = current_links_map.get(lid)
            cur_u = cur_link["utilization"] if cur_link else 0.0
            fut_u = twin_link.utilization
            fut_u_hat = twin_link.predicted_utilization
            peak_pred_u = max(fut_u, fut_u_hat)
            cur_buf = cur_link["buffer_occupancy_pct"] if cur_link else 0.0
            fut_buf = round((twin_link.queue_occupancy_mbits / max(1e-6, twin_link.buffer_mbits)) * 100.0, 2)

            if twin_link.status == "failed":
                category = "failed"
            elif cur_u < 0.75 and peak_pred_u >= 0.75:
                category = "newly_congested"
                warning_cards.append({
                    "severity": "warning" if peak_pred_u < 0.90 else "critical",
                    "link_id": lid,
                    "message": (
                        f"Link {lid} is currently at {cur_u*100:.1f}% and is forecasted to reach "
                        f"{peak_pred_u*100:.1f}% (±{uncertainty_band*100:.1f}%) within {horizon} ticks."
                    ),
                })
            elif cur_u >= 0.75 and peak_pred_u >= 0.75:
                category = "persistently_congested"
                warning_cards.append({
                    "severity": "critical",
                    "link_id": lid,
                    "message": f"Link {lid} remains congested ({peak_pred_u*100:.1f}%) across the {horizon}-tick horizon.",
                })
            elif cur_u >= 0.75 and peak_pred_u < 0.75:
                category = "recovering"
            else:
                category = "normal"

            buffer_overflow_pred = twin_link.dropped_mbps > 0.05 or fut_buf >= 85.0
            if buffer_overflow_pred:
                warning_cards.append({
                    "severity": "critical",
                    "link_id": lid,
                    "message": f"Buffer overflow risk on {lid}: queue occupancy {fut_buf:.1f}%, drop rate {twin_link.dropped_mbps:.2f} Mbps.",
                })

            congestion_map.append({
                "link_id": lid,
                "u": twin_link.u,
                "v": twin_link.v,
                "current_util_pct": round(cur_u * 100.0, 2),
                "predicted_util_pct": round(fut_u * 100.0, 2),
                "ml_next_util_pct": round(fut_u_hat * 100.0, 2),
                "range_low_pct": round(max(0.0, (fut_u - uncertainty_band) * 100.0), 1),
                "range_high_pct": round(min(100.0, (fut_u + uncertainty_band) * 100.0), 1),
                "current_buffer_pct": cur_buf,
                "predicted_buffer_pct": fut_buf,
                "buffer_overflow_predicted": buffer_overflow_pred,
                "category": category,
            })

        # 5. Candidate Route Evaluation inside cloned twin
        candidate_evals = self._evaluate_candidate_routes(source_engine, horizon=horizon)

        # 6. Record non-hypothetical forecast in validation ledger
        target_tick = base_tick + horizon
        if not is_hypothetical:
            routing_sig = tuple(sorted((f.flow_id, tuple(f.current_path)) for f in source_engine.traffic_gen.flows.values()))
            self.forecast_ledger.append({
                "created_at_tick": base_tick,
                "target_tick": target_tick,
                "horizon_ticks": horizon,
                "routing_signature": hash(routing_sig),
                "predicted_utils": {lid: round(lnk.utilization, 4) for lid, lnk in twin.links.items()},
                "predicted_congested_links": {lid for lid, lnk in twin.links.items() if lnk.utilization >= 0.75},
                "validated": False,
            })
            if len(self.forecast_ledger) > 100:
                self.forecast_ledger = self.forecast_ledger[-100:]

        bundle = {
            "base_tick": base_tick,
            "target_tick": target_tick,
            "horizon_ticks": horizon,
            "horizon_seconds": round(horizon * 0.1, 2),
            "forecast_method": "recursive_twin_rollout" if horizon > 1 else "single_step_inference",
            "uncertainty_band_pct": round(uncertainty_band * 100.0, 2),
            "is_hypothetical": is_hypothetical,
            "what_if_assumptions": what_if if is_hypothetical else None,
            "current": {
                "snapshot": current_snap,
                "metrics": current_latest,
                "summary": current_summary,
                "flows": current_flows,
            },
            "twin": {
                "snapshot": twin_snap,
                "metrics": twin_latest,
                "flows": twin_flows,
                "trajectory": twin_trajectory,
                "weights": twin.gradient_optimizer.get_current_weights(),
            },
            "congestion_map": congestion_map,
            "warning_cards": warning_cards[:12],
            "candidate_routes": candidate_evals,
            "closed_loop_experimental": self.closed_loop_experimental,
            "validation_history": self.validation_history[-15:],
        }
        self.last_forecast_bundle = bundle
        return bundle

    def _evaluate_candidate_routes(
        self, source_engine: SimulationEngine, horizon: int = 10
    ) -> Dict[str, Any]:
        """Evaluate candidate path strategies (Shortest Path vs GPAR-Prediction vs GPAR-Gradient vs AI OFF)."""
        first_flow = next((f for f in source_engine.traffic_gen.flows.values() if f.is_active), None)
        if not first_flow:
            return {"primary_flow": None, "candidates": [], "recommended_strategy": None}

        candidates = []
        for strategy_key, label, algo_name, ai_flag in [
            ("dijkstra", "Shortest Base-Latency (Dijkstra)", "dijkstra", False),
            ("gpar_prediction", "GPAR-Prediction (Fixed Potential)", "gpar_prediction", True),
            ("gpar_gradient", "GPAR-Gradient (Adaptive AI)", "gpar_gradient", True),
        ]:
            sim = source_engine.clone_state(max_extra_steps=horizon + 2)
            sim.algorithm = algo_name
            sim.set_ai_mode(ai_enabled=ai_flag)
            for h in range(1, horizon + 1):
                demands = self._forecast_flow_demands_without_leakage(sim, source_engine.current_step + h)
                sim.step(external_demands=demands)
            summary = sim.metrics_collector.get_summary()
            flow_obj = sim.traffic_gen.flows.get(first_flow.flow_id)
            avg_buf = float(
                np.mean([
                    (l.queue_occupancy_mbits / max(1e-6, l.buffer_mbits)) * 100.0
                    for l in sim.links.values()
                ])
            ) if sim.links else 0.0
            candidates.append({
                "strategy": strategy_key,
                "label": label,
                "selected_path": list(flow_obj.current_path) if flow_obj else [],
                "avg_latency_ms": summary.get("mean_avg_latency_ms", 0.0),
                "queue_occupancy_pct": round(avg_buf, 2),
                "packet_loss_pct": summary.get("mean_loss_pct", 0.0),
                "throughput_mbps": summary.get("mean_throughput_mbps", 0.0),
                "congestion_pct": summary.get("mean_congestion_pct", 0.0),
                "objective_score": summary.get("mean_objective_score", 0.0),
            })

        candidates.sort(key=lambda c: c["objective_score"])
        recommended = candidates[0] if candidates else None
        return {
            "primary_flow": {
                "flow_id": first_flow.flow_id,
                "source": first_flow.source,
                "destination": first_flow.destination,
                "current_path": list(first_flow.current_path),
            },
            "candidates": candidates,
            "recommended_strategy": recommended["strategy"] if recommended else None,
            "recommended_path": recommended["selected_path"] if recommended else [],
        }

    def validate_against_observed(self, engine: SimulationEngine) -> List[Dict[str, Any]]:
        """Compare previously stored forecasts whose target_tick equals engine.current_step against observed link utilizations."""
        cur_tick = engine.current_step
        if cur_tick <= 0:
            return []

        current_sig = hash(
            tuple(sorted((f.flow_id, tuple(f.current_path)) for f in engine.traffic_gen.flows.values()))
        )
        observed_utils = {lid: l.utilization for lid, l in engine.links.items()}
        newly_validated = []

        for entry in self.forecast_ledger:
            if entry["validated"] or entry["target_tick"] != cur_tick:
                continue
            pred_map = entry["predicted_utils"]
            common_links = [lid for lid in pred_map if lid in observed_utils]
            if not common_links:
                entry["validated"] = True
                continue

            preds = np.array([pred_map[lid] for lid in common_links], dtype=float)
            obs = np.array([observed_utils[lid] for lid in common_links], dtype=float)
            mae = float(np.mean(np.abs(preds - obs)))
            rmse = float(np.sqrt(np.mean((preds - obs) ** 2)))

            pred_cong = entry["predicted_congested_links"]
            obs_cong = {lid for lid in common_links if observed_utils[lid] >= 0.75}
            tp = len(pred_cong & obs_cong)
            tn = len({lid for lid in common_links if lid not in pred_cong and lid not in obs_cong})
            warn_acc = float((tp + tn) / len(common_links))

            val_record = {
                "created_at_tick": entry["created_at_tick"],
                "target_tick": cur_tick,
                "horizon_ticks": entry["horizon_ticks"],
                "mae_pct": round(mae * 100.0, 2),
                "rmse_pct": round(rmse * 100.0, 2),
                "warning_accuracy_pct": round(warn_acc * 100.0, 2),
                "predicted_mean_util_pct": round(float(np.mean(preds)) * 100.0, 2),
                "observed_mean_util_pct": round(float(np.mean(obs)) * 100.0, 2),
                "routing_changed_during_horizon": (entry["routing_signature"] != current_sig),
            }
            entry["validated"] = True
            self.validation_history.append(val_record)
            newly_validated.append(val_record)

        if len(self.validation_history) > 80:
            self.validation_history = self.validation_history[-80:]
        return newly_validated
