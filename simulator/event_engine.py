"""
Event-Driven Network Simulator Engine.
Coordinates:
- Topology state, custom editor mutations, and link physics
- Traffic generation and synchronized external demands
- Routing decisions (Dijkstra, Bellman-Ford, Dynamic Dijkstra, GPAR-Prediction, GPAR-Gradient)
- Online ML traffic prediction & AI ON/OFF component controls
- Dynamic link potentials & deterministic Explainable AI decision feed
- Online Gradient Descent weight tuning
- Link failure injection, restoration, and deep state cloning for Digital Twin
"""

import copy
import collections
import networkx as nx
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from simulator.topology import load_topology, topology_to_json
from simulator.network import NetworkLink
from simulator.traffic_generator import TrafficGenerator, TrafficFlow
from simulator.metrics import MetricsCollector
from ml.traffic_prediction import PredictorManager
from algorithms.potential import PotentialCalculator
from algorithms.dijkstra import dijkstra_shortest_path
from algorithms.bellman_ford import bellman_ford_shortest_path
from algorithms.gpar import GPARRoutingEngine
from algorithms.gradient_optimizer import OnlineGradientOptimizer


class SimulationEngine:
    """Master Event-Driven Network Simulation Engine."""

    def __init__(
        self,
        topology_name: str = "grid_4x4",
        algorithm: str = "gpar_gradient",
        max_steps: Optional[int] = 100,
        predictor_manager: Optional[PredictorManager] = None,
    ):
        self.topology_name = topology_name
        self.algorithm = algorithm.lower()
        self.current_step = 0
        self.max_steps = max_steps  # None or 0 means unlimited
        self.is_running = False

        # AI Control Centre state (Section 8)
        self.ai_enabled = True
        self.route_hysteresis_margin = 0.12  # Route stability hysteresis preventing empty-link ping-pong oscillation
        self.total_route_changes = 0
        self.prev_flow_paths: Dict[str, List[str]] = {}
        self.last_route_explanation: Optional[Dict[str, Any]] = None
        self.decision_feed: collections.deque = collections.deque(maxlen=80)

        # Core components
        self.G: nx.Graph = load_topology(topology_name)
        self.links: Dict[str, NetworkLink] = {}
        self.traffic_gen = TrafficGenerator()
        self.metrics_collector = MetricsCollector()
        self.predictor_manager = predictor_manager or PredictorManager()
        self.potential_calc = PotentialCalculator()
        self.gpar_engine = GPARRoutingEngine(self.potential_calc)
        self.gradient_optimizer = OnlineGradientOptimizer()

        # Failure simulation state
        self.failed_links: set = set()
        self.failure_history: List[Dict[str, Any]] = []
        self.failure_step: Optional[int] = None
        self.stabilization_step: Optional[int] = None

        self._initialize_links()
        self._initialize_traffic_default()
        self.potential_calc.compute_structural_centrality(self.G)

    def _initialize_links(self):
        """Construct NetworkLink objects for all edges in the graph."""
        self.links.clear()
        for u, v, data in self.G.edges(data=True):
            link_id = data.get("id", f"L_{u}_{v}")
            link = NetworkLink(
                link_id=link_id,
                u=u,
                v=v,
                capacity_mbps=data.get("capacity", 100.0),
                base_latency_ms=data.get("base_latency", 5.0),
                directed=bool(data.get("directed", False)),
                directed_from=data.get("directed_from"),
                directed_to=data.get("directed_to"),
            )
            self.links[link_id] = link

    def _initialize_traffic_default(self):
        """Initialize default traffic scenario tailored to topology."""
        nodes = list(self.G.nodes())
        if self.topology_name == "gpar_demo":
            self.traffic_gen.configure_normal_scenario(
                nodes, reference_capacity_mbps=self.get_reference_bottleneck_capacity(), intensity_pct=110.0
            )
        else:
            self.traffic_gen.configure_hotspot_scenario(nodes)

    def get_reference_bottleneck_capacity(self) -> float:
        """
        Return the reference bottleneck capacity (Mbps) used for traffic
        intensity scaling (30% Light .. 150% Extreme Stress).
        """
        if not self.links:
            return 100.0
        active_caps = [l.capacity_mbps for l in self.links.values() if l.status == "active"]
        if not active_caps:
            return 100.0
        if self.topology_name == "gpar_demo" and "L_R1_R2" in self.links:
            return float(self.links["L_R1_R2"].capacity_mbps)
        return float(min(active_caps))

    def is_completed(self) -> bool:
        """Return True if a finite max_steps duration has been reached."""
        return bool(self.max_steps is not None and self.max_steps > 0 and self.current_step >= self.max_steps)

    def _record_decision(
        self,
        event_type: str,
        target: str,
        prev_state: Any,
        new_state: Any,
        reason: str,
    ):
        """Append deterministic AI/network event to decision feed."""
        self.decision_feed.appendleft({
            "tick": self.current_step,
            "algorithm": self.algorithm,
            "event_type": event_type,
            "target": target,
            "prev_state": str(prev_state),
            "new_state": str(new_state),
            "reason": reason,
        })

    def set_ai_mode(
        self,
        ai_enabled: Optional[bool] = None,
        components: Optional[Dict[str, bool]] = None,
        hysteresis_margin: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Configure Master AI switch and individual AI components without resetting."""
        prev_ai = self.ai_enabled
        if ai_enabled is not None:
            self.ai_enabled = bool(ai_enabled)
            if prev_ai != self.ai_enabled:
                self._record_decision(
                    "AI Mode Changed",
                    "Master AI Switch",
                    f"AI={'ON' if prev_ai else 'OFF'}",
                    f"AI={'ON' if self.ai_enabled else 'OFF'}",
                    "Master AI switch toggled; takes effect on next routing tick without resetting state.",
                )

        if components is not None:
            self.gradient_optimizer.set_components(components)
            self._record_decision(
                "AI Components Updated",
                "Potential Weights",
                "Previous Component Mask",
                self.gradient_optimizer.get_effective_formula(),
                "Individual AI components updated and remaining weights renormalized.",
            )

        if hysteresis_margin is not None:
            self.route_hysteresis_margin = max(0.0, float(hysteresis_margin))

        self._refresh_topology_state()
        return self.get_ai_state()

    def get_ai_state(self) -> Dict[str, Any]:
        """Return current AI Control Centre configuration and effective formula."""
        active_mode = self.algorithm
        if not self.ai_enabled and self.algorithm in ("gpar_prediction", "gpar_gradient"):
            active_mode = "static_base_latency (AI OFF)"
        elif self.algorithm in ("gpar_prediction", "gpar_gradient"):
            comp = self.gradient_optimizer.enabled_components
            if not any(comp.get(k, True) for k in ("current_util", "prediction", "centrality", "burst")):
                active_mode = "static_base_latency (All Terms Disabled)"

        return {
            "ai_enabled": self.ai_enabled,
            "active_routing_mode": active_mode,
            "components": dict(self.gradient_optimizer.enabled_components),
            "weights": self.gradient_optimizer.get_current_weights(),
            "effective_formula": self.gradient_optimizer.get_effective_formula(),
            "route_hysteresis_margin": self.route_hysteresis_margin,
        }

    def reset(
        self,
        topology_name: Optional[str] = None,
        algorithm: Optional[str] = None,
        max_steps: Optional[int] = None,
    ):
        """Reset simulation state, topology and flows."""
        if topology_name:
            self.topology_name = topology_name
        if algorithm:
            self.algorithm = algorithm.lower()
        if max_steps is not None:
            self.max_steps = None if max_steps <= 0 else int(max_steps)

        self.current_step = 0
        self.is_running = False
        self.total_route_changes = 0
        self.prev_flow_paths.clear()
        self.last_route_explanation = None
        self.decision_feed.clear()
        self.failed_links.clear()
        self.failure_history.clear()
        self.failure_step = None
        self.stabilization_step = None

        self.G = load_topology(self.topology_name)
        self._initialize_links()
        self.metrics_collector.clear()
        self.gradient_optimizer.reset(preserve_components=True)
        self.potential_calc.compute_structural_centrality(self.G)
        self._initialize_traffic_default()

    def _get_active_weights(self) -> Tuple[float, float, float, float]:
        """Return (alpha, beta, gamma, delta) respecting algorithm, AI switch, and component toggles."""
        if not self.ai_enabled:
            return 0.0, 0.0, 0.0, 0.0

        if self.algorithm == "dynamic_dijkstra":
            return 1.0, 0.0, 0.0, 0.0

        comp = self.gradient_optimizer.enabled_components
        if self.algorithm == "gpar_gradient":
            w = self.gradient_optimizer.get_current_weights()
            return w["alpha"], w["beta"], w["gamma"], w["delta"]

        if self.algorithm == "gpar_prediction":
            # Fixed base weights masked & normalized by enabled components
            base = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float64)
            keys = ("current_util", "prediction", "centrality", "burst")
            mask = np.array([1.0 if comp.get(k, True) else 0.0 for k in keys], dtype=np.float64)
            masked = base * mask
            s = float(np.sum(masked))
            if s > 0:
                masked = masked / s
            return float(masked[0]), float(masked[1]), float(masked[2]), float(masked[3])

        return 0.0, 0.0, 0.0, 0.0

    def _is_path_valid(self, path: List[str]) -> bool:
        """Verify all nodes and edges along path are present, active, and respect directionality."""
        if len(path) < 2:
            return False
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if not self.G.has_edge(u, v):
                return False
            e = self.G.get_edge_data(u, v, default={})
            if e.get("status") == "failed":
                return False
            if e.get("directed") and e.get("directed_from") != u:
                return False
        return True

    def _path_gpar_cost(self, path: List[str]) -> float:
        """Calculate cumulative GPAR edge cost along an existing valid path."""
        cost = 0.0
        for i in range(len(path) - 1):
            e = self.G.get_edge_data(path[i], path[i + 1], default={})
            c = float(e.get("gpar_cost", float("inf")))
            if c == float("inf"):
                return float("inf")
            cost += c
        return cost

    def _compute_route(self, src: str, dst: str, prev_path: Optional[List[str]] = None) -> List[str]:
        """Compute path from src to dst using the active routing algorithm & AI mode."""
        if src not in self.G or dst not in self.G:
            return []
        if src == dst:
            return [src]

        if not self.ai_enabled and self.algorithm in ("gpar_prediction", "gpar_gradient", "dynamic_dijkstra"):
            path, _ = dijkstra_shortest_path(self.G, src, dst, weight_key="base_latency")
            return path

        if self.algorithm == "dijkstra":
            path, _ = dijkstra_shortest_path(self.G, src, dst, weight_key="base_latency")
            return path

        if self.algorithm == "bellman_ford":
            path, _ = bellman_ford_shortest_path(self.G, src, dst, weight_key="base_latency")
            return path

        if self.algorithm in ("gpar_prediction", "gpar_gradient", "dynamic_dijkstra"):
            a, b, g, d = self._get_active_weights()
            if (a + b + g + d) <= 1e-9:
                path, _ = dijkstra_shortest_path(self.G, src, dst, weight_key="base_latency")
                return path

            new_path, new_cost, _ = self.gpar_engine.find_min_potential_path(self.G, src, dst)
            if (
                self.route_hysteresis_margin > 0.0
                and prev_path
                and new_path != prev_path
                and self._is_path_valid(prev_path)
            ):
                prev_cost = self._path_gpar_cost(prev_path)
                # Check whether current path is under congestion/predicted surge
                prev_under_pressure = False
                for idx_p in range(len(prev_path) - 1):
                    ed = self.G.get_edge_data(prev_path[idx_p], prev_path[idx_p + 1], default={})
                    lobj = self.links.get(ed.get("id", f"L_{prev_path[idx_p]}_{prev_path[idx_p+1]}"))
                    if lobj and (lobj.utilization >= 0.65 or lobj.predicted_utilization >= 0.70 or lobj.queue_occupancy_mbits > 1.5):
                        prev_under_pressure = True
                        break
                eff_margin = 0.02 if prev_under_pressure else self.route_hysteresis_margin
                if prev_cost < float("inf") and new_cost >= prev_cost * (1.0 - eff_margin):
                    return prev_path
            return new_path

        path, _ = dijkstra_shortest_path(self.G, src, dst, weight_key="base_latency")
        return path

    def _refresh_topology_state(self):
        """
        Invalidate and recalculate centrality, dynamic link potentials,
        and active flow routes after any topology modification.
        """
        self.potential_calc.compute_structural_centrality(self.G)
        alpha, beta, gamma, delta = self._get_active_weights()
        self.gpar_engine.update_link_potentials(
            self.G, self.links, alpha=alpha, beta=beta, gamma=gamma, delta=delta
        )
        for flow in self.traffic_gen.flows.values():
            if flow.is_active:
                flow.current_path = self._compute_route(flow.source, flow.destination)

    def generate_unique_node_id(self) -> str:
        """Generate the next available unique router ID (e.g. N0, N1, ...)."""
        idx = 0
        while f"N{idx}" in self.G.nodes:
            idx += 1
        return f"N{idx}"

    def add_node(self, node_id: Optional[str] = None, name: Optional[str] = None, x: float = 300, y: float = 300) -> Optional[str]:
        """Dynamically add a router node to the topology."""
        nid = (node_id or "").strip() or self.generate_unique_node_id()
        if nid in self.G.nodes:
            return None
        self.G.add_node(nid, id=nid, name=name or f"Router {nid}", x=float(x), y=float(y))
        self._refresh_topology_state()
        return nid

    def update_node(self, node_id: str, x: Optional[float] = None, y: Optional[float] = None, name: Optional[str] = None) -> bool:
        """Update an existing node's position or label."""
        if node_id not in self.G.nodes:
            return False
        if x is not None:
            self.G.nodes[node_id]["x"] = float(x)
        if y is not None:
            self.G.nodes[node_id]["y"] = float(y)
        if name is not None and name.strip():
            self.G.nodes[node_id]["name"] = name.strip()
        return True

    def delete_node(self, node_id: str) -> bool:
        """Delete a router node, all incident links, and affected flows."""
        if node_id not in self.G.nodes:
            return False

        incident_ids = [
            lid for lid, link in self.links.items()
            if link.u == node_id or link.v == node_id
        ]
        for lid in incident_ids:
            self.links.pop(lid, None)
            self.failed_links.discard(lid)

        self.G.remove_node(node_id)

        affected_flows = [
            fid for fid, f in self.traffic_gen.flows.items()
            if f.source == node_id or f.destination == node_id
        ]
        for fid in affected_flows:
            del self.traffic_gen.flows[fid]
            self.prev_flow_paths.pop(fid, None)

        self._refresh_topology_state()
        return True

    def add_link(
        self,
        u: str,
        v: str,
        capacity_mbps: float = 100.0,
        base_latency_ms: float = 5.0,
        directed: bool = False,
    ) -> Optional[str]:
        """Dynamically connect two distinct nodes, preventing duplicates & self-loops."""
        if u not in self.G.nodes or v not in self.G.nodes or u == v:
            return None
        if self.G.has_edge(u, v):
            return None

        link_id = f"L_{u}_{v}"
        if link_id in self.links:
            link_id = f"L_{u}_{v}_{len(self.links)}"

        directed_from = u if directed else None
        directed_to = v if directed else None

        self.G.add_edge(
            u,
            v,
            id=link_id,
            capacity=float(capacity_mbps),
            base_latency=float(base_latency_ms),
            status="active",
            directed=bool(directed),
            directed_from=directed_from,
            directed_to=directed_to,
        )
        link = NetworkLink(
            link_id=link_id,
            u=u,
            v=v,
            capacity_mbps=float(capacity_mbps),
            base_latency_ms=float(base_latency_ms),
            directed=bool(directed),
            directed_from=directed_from,
            directed_to=directed_to,
        )
        self.links[link_id] = link
        self._refresh_topology_state()
        return link_id

    def delete_link(self, link_id: str) -> bool:
        """Delete a communication link by link_id."""
        link = self.links.get(link_id)
        if not link:
            return False

        if self.G.has_edge(link.u, link.v):
            self.G.remove_edge(link.u, link.v)
        self.links.pop(link_id, None)
        self.failed_links.discard(link_id)
        self._refresh_topology_state()
        return True

    def update_link_properties(
        self,
        link_id: str,
        capacity_mbps: Optional[float] = None,
        base_latency_ms: Optional[float] = None,
        status: Optional[str] = None,
        directed: Optional[bool] = None,
        directed_from: Optional[str] = None,
        utilization: Optional[float] = None,
    ) -> bool:
        """Edit link bandwidth, latency, directionality, operational status, or utilization."""
        link = self.links.get(link_id)
        if not link:
            return False

        edge_data = self.G.get_edge_data(link.u, link.v) if self.G.has_edge(link.u, link.v) else None

        if capacity_mbps is not None and float(capacity_mbps) > 0:
            prev_cap = link.capacity_mbps
            link.capacity_mbps = float(capacity_mbps)
            if edge_data is not None:
                edge_data["capacity"] = float(capacity_mbps)
            if abs(prev_cap - link.capacity_mbps) > 1e-6:
                self._record_decision(
                    "Bandwidth Modified",
                    link_id,
                    f"{prev_cap:.0f} Mbps",
                    f"{link.capacity_mbps:.0f} Mbps",
                    f"Link {link_id} capacity updated to {link.capacity_mbps:.0f} Mbps.",
                )

        if base_latency_ms is not None and float(base_latency_ms) > 0:
            link.base_latency_ms = float(base_latency_ms)
            if link.status == "active":
                link.effective_latency_ms = float(base_latency_ms)
            if edge_data is not None:
                edge_data["base_latency"] = float(base_latency_ms)

        if directed is not None:
            link.directed = bool(directed)
            if link.directed:
                src = directed_from if directed_from in (link.u, link.v) else link.u
                dst = link.v if src == link.u else link.u
                link.directed_from = src
                link.directed_to = dst
            else:
                link.directed_from = None
                link.directed_to = None
            if edge_data is not None:
                edge_data["directed"] = link.directed
                edge_data["directed_from"] = link.directed_from
                edge_data["directed_to"] = link.directed_to

        if status in ("active", "failed"):
            if status == "failed" and link.status != "failed":
                self.fail_link(link_id)
            elif status == "active" and link.status == "failed":
                self.restore_link(link_id)

        if utilization is not None and link.status == "active":
            link.set_manual_utilization(utilization)

        self._refresh_topology_state()
        return True

    def clear_graph(self):
        """Clear all nodes, links, and flows to create an empty canvas."""
        self.current_step = 0
        self.is_running = False
        self.total_route_changes = 0
        self.prev_flow_paths.clear()
        self.last_route_explanation = None
        self.decision_feed.clear()
        self.G.clear()
        self.links.clear()
        self.failed_links.clear()
        self.failure_history.clear()
        self.failure_step = None
        self.stabilization_step = None
        self.traffic_gen.clear()
        self.metrics_collector.clear()
        self.potential_calc.cached_centrality.clear()
        self.gradient_optimizer.reset(preserve_components=True)

    def fail_link(self, link_id: str) -> bool:
        """Inject link failure into network."""
        link = self.links.get(link_id)
        if not link:
            return False

        link.set_failed()
        self.failed_links.add(link_id)
        if self.G.has_edge(link.u, link.v):
            self.G.edges[link.u, link.v]["status"] = "failed"

        self.failure_step = self.current_step
        self._refresh_topology_state()

        record = {
            "step": self.current_step,
            "type": "fail",
            "link_id": link_id,
            "u": link.u,
            "v": link.v,
        }
        self.failure_history.append(record)
        self._record_decision(
            "Link Failed",
            link_id,
            "ACTIVE",
            "FAILED (∞ Cost)",
            f"Connection {link.u}–{link.v} went down; excluded from routing graph and centrality recomputed.",
        )
        return True

    def restore_link(self, link_id: str) -> bool:
        """Restore failed link back to normal active state."""
        link = self.links.get(link_id)
        if not link:
            return False

        link.restore()
        if link_id in self.failed_links:
            self.failed_links.remove(link_id)
        if self.G.has_edge(link.u, link.v):
            self.G.edges[link.u, link.v]["status"] = "active"

        self._refresh_topology_state()

        record = {
            "step": self.current_step,
            "type": "restore",
            "link_id": link_id,
            "u": link.u,
            "v": link.v,
        }
        self.failure_history.append(record)
        self._record_decision(
            "Connection Restored",
            link_id,
            "FAILED",
            "ACTIVE",
            f"Connection {link.u}–{link.v} restored to service with {link.capacity_mbps:.0f} Mbps capacity.",
        )
        return True

    def explain_flow_route(self, flow: TrafficFlow, prev_path: List[str]) -> Dict[str, Any]:
        """Generate deterministic human-readable explanation for a flow's chosen route."""
        cur_path = flow.current_path
        cum_cost = self._path_gpar_cost(cur_path) if len(cur_path) > 1 else 0.0
        hop_details = []
        for i in range(len(cur_path) - 1):
            u_n, v_n = cur_path[i], cur_path[i + 1]
            e_data = self.G.get_edge_data(u_n, v_n, default={})
            lid = e_data.get("id", f"L_{u_n}_{v_n}")
            lobj = self.links.get(lid)
            if lobj:
                hop_details.append({
                    "link_id": lid,
                    "utilization": round(lobj.utilization, 4),
                    "predicted_utilization": round(lobj.predicted_utilization, 4),
                    "centrality": round(lobj.centrality, 4),
                    "burst_trend": round(lobj.burst_trend, 4),
                    "potential": round(lobj.potential, 4),
                })

        avg_u = float(np.mean([h["utilization"] for h in hop_details])) if hop_details else 0.0
        avg_u_hat = float(np.mean([h["predicted_utilization"] for h in hop_details])) if hop_details else 0.0
        avg_c = float(np.mean([h["centrality"] for h in hop_details])) if hop_details else 0.0
        avg_b = float(np.mean([h["burst_trend"] for h in hop_details])) if hop_details else 0.0
        cum_phi = float(sum(h["potential"] for h in hop_details))

        if not prev_path:
            reason = f"Initial minimum-potential route computed (cumulative potential φ={cum_phi:.3f})."
        elif prev_path != cur_path:
            # Find highest-potential link on previous path if still active
            max_prev_link = None
            max_prev_phi = -1.0
            for i in range(len(prev_path) - 1):
                e = self.G.get_edge_data(prev_path[i], prev_path[i + 1], default={})
                lid = e.get("id", f"L_{prev_path[i]}_{prev_path[i+1]}")
                lo = self.links.get(lid)
                if lo and lo.potential > max_prev_phi:
                    max_prev_phi = lo.potential
                    max_prev_link = lo
            if max_prev_link and max_prev_link.status == "failed":
                reason = f"Previous link {max_prev_link.id} failed; GPAR immediately rerouted around outage."
            elif max_prev_link:
                reason = (
                    f"Avoided {max_prev_link.id} (U={max_prev_link.utilization*100:.0f}%, "
                    f"Û={max_prev_link.predicted_utilization*100:.0f}%, C={max_prev_link.centrality:.2f}, "
                    f"φ={max_prev_link.potential:.3f}) in favor of lower-potential path (Σφ={cum_phi:.3f})."
                )
            else:
                reason = f"Topology changed; switched to lower-potential path (Σφ={cum_phi:.3f})."
        else:
            reason = f"Retained stable optimal path (Σφ={cum_phi:.3f}, avg Û={avg_u_hat*100:.0f}%)."

        return {
            "tick": self.current_step,
            "flow_id": flow.flow_id,
            "source": flow.source,
            "destination": flow.destination,
            "previous_path": prev_path,
            "current_path": cur_path,
            "cumulative_cost": round(cum_cost, 2) if cum_cost < float("inf") else None,
            "cumulative_potential": round(cum_phi, 4),
            "avg_utilization": round(avg_u, 4),
            "avg_predicted_utilization": round(avg_u_hat, 4),
            "avg_centrality": round(avg_c, 4),
            "avg_burst_trend": round(avg_b, 4),
            "hops": hop_details,
            "reason": reason,
        }

    def step(self, external_demands: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Advance simulation by one discrete time step:
        1. Predict future utilization U_hat for every link (if AI prediction enabled).
        2. Compute dynamic link potentials.
        3. Route all active traffic flows according to chosen algorithm & AI mode.
        4. Apply traffic load to links and compute conservation-consistent queueing/loss.
        5. For GPAR-Gradient (when AI & gradient enabled): run online gradient descent update.
        6. Compute aggregate metrics, record deterministic AI decision events, and return state.
        """
        if self.is_completed():
            self.is_running = False
            links_dict_serialized = {lid: l.to_dict() for lid, l in self.links.items()}
            flows_dict_serialized = {fid: f.to_dict() for fid, f in self.traffic_gen.flows.items()}
            last_metrics = (
                self.metrics_collector.step_history[-1]
                if self.metrics_collector.step_history
                else {
                    "step": self.current_step,
                    "algorithm": self.algorithm,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "packet_loss_ratio": 0.0,
                    "packet_loss_pct": 0.0,
                    "total_offered_mbps": 0.0,
                    "total_throughput_mbps": 0.0,
                    "congestion_ratio": 0.0,
                    "congestion_pct": 0.0,
                    "congested_links_count": 0,
                    "avg_utilization": 0.0,
                    "max_utilization": 0.0,
                    "jains_fairness": 1.0,
                    "objective_score": 0.0,
                    "route_changes": 0,
                }
            )
            return {
                "step": self.current_step,
                "max_steps": self.max_steps,
                "completed": True,
                "algorithm": self.algorithm,
                "ai_state": self.get_ai_state(),
                "metrics": last_metrics,
                "weights": self.gradient_optimizer.get_current_weights(),
                "gradient_record": self.gradient_optimizer.history[-1] if self.gradient_optimizer.history else None,
                "links": links_dict_serialized,
                "flows": flows_dict_serialized,
                "failed_links": list(self.failed_links),
                "route_changes": 0,
                "total_route_changes": self.total_route_changes,
                "decision_feed": list(self.decision_feed)[:25],
                "route_explanation": self.last_route_explanation,
                "failure_recovery": {
                    "failure_step": self.failure_step,
                    "stabilization_step": self.stabilization_step,
                    "recovery_time_steps": (self.stabilization_step - self.failure_step) if self.stabilization_step else None,
                },
            }

        self.current_step += 1
        step_idx = self.current_step
        comp = self.gradient_optimizer.enabled_components

        # 1. Update ML predictions U_hat for all links
        pred_enabled = self.ai_enabled and comp.get("prediction", True) and self.algorithm in ("gpar_prediction", "gpar_gradient")
        for link_id, link in self.links.items():
            if link.status != "failed" and link.utilization_history and pred_enabled:
                u_hat = self.predictor_manager.predict_link_utilization(
                    list(link.utilization_history), step_idx=step_idx
                )
                prev_u_hat = link.predicted_utilization
                link.predicted_utilization = u_hat
                if u_hat >= 0.72 and prev_u_hat < 0.72 and link.utilization < 0.75:
                    self._record_decision(
                        "Future Congestion Predicted",
                        link_id,
                        f"Û={prev_u_hat*100:.0f}%",
                        f"Û={u_hat*100:.0f}%",
                        f"ML predictor forecasts {link_id} exceeding threshold (U={link.utilization*100:.0f}% -> Û={u_hat*100:.0f}%).",
                    )
            else:
                # Still compute shadow forecast for telemetry/Digital Twin even if disabled in routing, or 0 if failed
                if link.status != "failed" and link.utilization_history and self.algorithm in ("gpar_prediction", "gpar_gradient"):
                    link.predicted_utilization = self.predictor_manager.predict_link_utilization(
                        list(link.utilization_history), step_idx=step_idx
                    )
                else:
                    link.predicted_utilization = 0.0

        # 2. Determine current weights [alpha, beta, gamma, delta] & update potentials
        alpha, beta, gamma, delta = self._get_active_weights()
        self.gpar_engine.update_link_potentials(
            self.G, self.links, alpha=alpha, beta=beta, gamma=gamma, delta=delta
        )

        # 3. Generate or apply synchronized traffic demands
        if external_demands is not None:
            flow_demands = dict(external_demands)
            for fid, flow in self.traffic_gen.flows.items():
                flow.current_rate_mbps = float(flow_demands.get(fid, 0.0))
        else:
            flow_demands = self.traffic_gen.step(step_idx)

        # 4. Route traffic flows & detect route transitions
        link_offered_loads: Dict[str, float] = {lid: 0.0 for lid in self.links.keys()}
        step_route_changes = 0
        flow_prev_paths: Dict[str, List[str]] = {}

        for flow_id, flow in self.traffic_gen.flows.items():
            if not flow.is_active or flow_demands.get(flow_id, 0.0) <= 0.0:
                flow.current_path = []
                flow.path_latency_ms = 0.0
                flow.path_loss_ratio = 0.0
                flow.delivered_rate_mbps = 0.0
                continue

            src, dst = flow.source, flow.destination
            prev_path = list(self.prev_flow_paths.get(flow_id, []))
            flow_prev_paths[flow_id] = prev_path

            path = self._compute_route(src, dst, prev_path=prev_path)
            flow.current_path = path

            if prev_path and path != prev_path:
                step_route_changes += 1
                self.total_route_changes += 1
                if self.algorithm in ("gpar_prediction", "gpar_gradient") and self.ai_enabled:
                    expl = self.explain_flow_route(flow, prev_path)
                    self.last_route_explanation = expl
                    self._record_decision(
                        "Route Changed",
                        flow_id,
                        "→".join(prev_path),
                        "→".join(path) if path else "UNREACHABLE",
                        expl["reason"],
                    )
                else:
                    self._record_decision(
                        "Route Changed",
                        flow_id,
                        "→".join(prev_path),
                        "→".join(path) if path else "UNREACHABLE",
                        f"{self.algorithm.upper()} updated path after topology/cost change.",
                    )
            elif not prev_path and path and self.algorithm in ("gpar_prediction", "gpar_gradient"):
                self.last_route_explanation = self.explain_flow_route(flow, [])

            self.prev_flow_paths[flow_id] = list(path)

            rate = flow_demands.get(flow_id, 0.0)
            is_dynamic = self.algorithm in ("gpar_prediction", "gpar_gradient", "dynamic_dijkstra") and (alpha + beta + gamma + delta) > 1e-9
            if len(path) > 1:
                for i in range(len(path) - 1):
                    u_n, v_n = path[i], path[i + 1]
                    e_data = self.G.get_edge_data(u_n, v_n, default={})
                    lid = e_data.get("id", f"L_{u_n}_{v_n}")
                    link_offered_loads[lid] = link_offered_loads.get(lid, 0.0) + rate
                    # Intra-tick sequential residual awareness prevents concurrent flows herding onto 1 bypass
                    if is_dynamic:
                        lobj = self.links.get(lid)
                        if lobj and lobj.status != "failed":
                            shadow_u = max(lobj.utilization, min(1.5, link_offered_loads[lid] / max(1e-6, lobj.capacity_mbps)))
                            adj_phi = self.potential_calc.calculate_link_potential(
                                u_current=min(1.0, shadow_u),
                                u_predicted=max(lobj.predicted_utilization, min(1.0, 0.5 * shadow_u)),
                                centrality=lobj.centrality,
                                burst_trend=lobj.burst_trend,
                                alpha=alpha, beta=beta, gamma=gamma, delta=delta,
                            )
                            overload_pen = 1.0 + (2.5 * max(0.0, shadow_u - 0.85))
                            e_data["gpar_potential"] = adj_phi
                            e_data["gpar_cost"] = self.potential_calc.compute_edge_weight(
                                lobj.base_latency_ms, adj_phi * overload_pen, is_failed=False
                            )

        # 5. Apply physical loads to all links and compute queueing dynamics
        for link_id, link in self.links.items():
            offered = link_offered_loads.get(link_id, 0.0)
            prev_dropped = link.dropped_mbps
            link.apply_load(offered, delta_t_sec=0.1, step_idx=step_idx)
            if link.status == "active" and link.dropped_mbps > 0.0 and prev_dropped <= 0.0:
                self._record_decision(
                    "Buffer Overflow Detected",
                    link_id,
                    f"Q={link.queue_occupancy_mbits:.2f}/{link.buffer_mbits:.1f}Mb",
                    f"Drop={link.dropped_mbps:.1f}Mbps",
                    f"Offered load ({offered:.1f} Mbps) exceeded capacity ({link.capacity_mbps:.0f} Mbps) and filled buffer on {link_id}.",
                )

        # 6. Evaluate flow end-to-end performance (gracefully handling unreachable paths)
        for flow_id, flow in self.traffic_gen.flows.items():
            if not flow.is_active:
                continue
            if len(flow.current_path) <= 1:
                if flow.source != flow.destination:
                    flow.path_latency_ms = 0.0
                    flow.path_loss_ratio = 1.0
                    flow.delivered_rate_mbps = 0.0
                continue

            path_lat = 0.0
            survival_prob = 1.0

            for i in range(len(flow.current_path) - 1):
                u_n, v_n = flow.current_path[i], flow.current_path[i + 1]
                e_data = self.G.get_edge_data(u_n, v_n, default={})
                lid = e_data.get("id", f"L_{u_n}_{v_n}")
                link_obj = self.links.get(lid)
                if link_obj:
                    path_lat += link_obj.effective_latency_ms
                    survival_prob *= (1.0 - link_obj.loss_ratio)

            flow.path_latency_ms = path_lat
            flow.path_loss_ratio = 1.0 - survival_prob
            flow.delivered_rate_mbps = flow.current_rate_mbps * (1.0 - flow.path_loss_ratio)

        # 7. Collect performance metrics
        links_dict_serialized = {lid: l.to_dict() for lid, l in self.links.items()}
        flows_dict_serialized = {fid: f.to_dict() for fid, f in self.traffic_gen.flows.items()}
        for fid, f_dict in flows_dict_serialized.items():
            f_dict["previous_path"] = flow_prev_paths.get(fid, [])

        step_metrics = self.metrics_collector.compute_step_metrics(
            step=step_idx,
            link_dict=links_dict_serialized,
            flow_dict=flows_dict_serialized,
            algorithm_name=self.algorithm,
            route_changes=step_route_changes,
        )

        # 8. For GPAR-Gradient (when AI is ON): Run Online Gradient Descent Update
        grad_record = None
        if self.algorithm == "gpar_gradient" and self.ai_enabled:
            prev_w = self.gradient_optimizer.get_current_weights()
            avg_burst = float(np.mean([l.burst_trend for l in self.links.values()])) if self.links else 0.0
            grad_record = self.gradient_optimizer.step_gradient(
                step=step_idx,
                avg_latency_ms=step_metrics["avg_latency_ms"],
                packet_loss_ratio=step_metrics["packet_loss_ratio"],
                congestion_ratio=step_metrics["congestion_ratio"],
                jains_fairness=step_metrics["jains_fairness"],
                avg_burst=avg_burst,
            )
            new_w = self.gradient_optimizer.get_current_weights()
            max_shift = max(abs(new_w[k] - prev_w[k]) for k in prev_w)
            if max_shift >= 0.015:
                self._record_decision(
                    "Routing Weights Updated",
                    "Online Gradient Optimizer",
                    f"α={prev_w['alpha']:.2f}, β={prev_w['beta']:.2f}",
                    f"α={new_w['alpha']:.2f}, β={new_w['beta']:.2f}, γ={new_w['gamma']:.2f}, δ={new_w['delta']:.2f}",
                    f"Gradient step minimized objective L={grad_record['loss']:.4f}.",
                )

        # Check failure recovery stabilization
        if self.failure_step is not None and self.stabilization_step is None:
            if step_idx > self.failure_step + 1 and step_metrics["packet_loss_ratio"] < 0.02:
                self.stabilization_step = step_idx

        completed = self.is_completed()
        if completed:
            self.is_running = False

        return {
            "step": step_idx,
            "max_steps": self.max_steps,
            "completed": completed,
            "algorithm": self.algorithm,
            "ai_state": self.get_ai_state(),
            "metrics": step_metrics,
            "weights": self.gradient_optimizer.get_current_weights(),
            "gradient_record": grad_record,
            "links": links_dict_serialized,
            "flows": flows_dict_serialized,
            "failed_links": list(self.failed_links),
            "route_changes": step_route_changes,
            "total_route_changes": self.total_route_changes,
            "decision_feed": list(self.decision_feed)[:25],
            "route_explanation": self.last_route_explanation,
            "failure_recovery": {
                "failure_step": self.failure_step,
                "stabilization_step": self.stabilization_step,
                "recovery_time_steps": (self.stabilization_step - self.failure_step) if self.stabilization_step else None,
            },
        }

    def run_n_steps(self, n: int = 50) -> List[Dict[str, Any]]:
        """Run N simulation steps and return history of states."""
        history = []
        for _ in range(n):
            history.append(self.step())
        return history

    def clone_state(self, max_extra_steps: int = 60) -> "SimulationEngine":
        """
        Create an independent deep-cloned SimulationEngine snapshot for the
        Predictive Network Digital Twin (preserving topology, buffers, flows,
        utilization histories, and optimization weights without mutating self).
        """
        twin = SimulationEngine.__new__(SimulationEngine)
        twin.topology_name = self.topology_name
        twin.algorithm = self.algorithm
        twin.current_step = self.current_step
        twin.max_steps = (self.current_step + max_extra_steps) if max_extra_steps > 0 else None
        twin.is_running = False
        twin.ai_enabled = self.ai_enabled
        twin.route_hysteresis_margin = self.route_hysteresis_margin
        twin.total_route_changes = self.total_route_changes
        twin.prev_flow_paths = {k: list(v) for k, v in self.prev_flow_paths.items()}
        twin.last_route_explanation = copy.deepcopy(self.last_route_explanation)
        twin.decision_feed = collections.deque(copy.deepcopy(list(self.decision_feed)), maxlen=80)

        twin.G = self.G.copy()
        twin.links = {}
        for lid, lobj in self.links.items():
            nl = NetworkLink(
                link_id=lobj.id,
                u=lobj.u,
                v=lobj.v,
                capacity_mbps=lobj.capacity_mbps,
                base_latency_ms=lobj.base_latency_ms,
                buffer_mbits=lobj.buffer_mbits,
                directed=lobj.directed,
                directed_from=lobj.directed_from,
                directed_to=lobj.directed_to,
            )
            nl.status = lobj.status
            nl.current_load_mbps = lobj.current_load_mbps
            nl.utilization = lobj.utilization
            nl.predicted_utilization = lobj.predicted_utilization
            nl.burst_trend = lobj.burst_trend
            nl.centrality = lobj.centrality
            nl.potential = lobj.potential
            nl.queue_occupancy_mbits = lobj.queue_occupancy_mbits
            nl.packets_transmitted = lobj.packets_transmitted
            nl.packets_dropped = lobj.packets_dropped
            nl.loss_ratio = lobj.loss_ratio
            nl.outgoing_mbps = lobj.outgoing_mbps
            nl.dropped_mbps = lobj.dropped_mbps
            nl.tx_delay_ms = lobj.tx_delay_ms
            nl.queueing_delay_ms = lobj.queueing_delay_ms
            nl.buffer_delay_ms = lobj.buffer_delay_ms
            nl.effective_latency_ms = lobj.effective_latency_ms
            nl.utilization_history = collections.deque(list(lobj.utilization_history), maxlen=60)
            nl.load_history = collections.deque(list(lobj.load_history), maxlen=60)
            nl.queue_history = collections.deque(copy.deepcopy(list(lobj.queue_history)), maxlen=60)
            twin.links[lid] = nl

        twin.traffic_gen = TrafficGenerator()
        twin.traffic_gen.scenario_name = self.traffic_gen.scenario_name
        for fid, fobj in self.traffic_gen.flows.items():
            nf = TrafficFlow(
                flow_id=fobj.flow_id,
                source=fobj.source,
                destination=fobj.destination,
                traffic_type=fobj.traffic_type,
                rate_mbps=fobj.base_rate_mbps,
                packet_size_bytes=fobj.packet_size_bytes,
                start_step=fobj.start_step,
                duration_steps=fobj.duration_steps,
                burst_amplitude=fobj.burst_amplitude,
            )
            nf.is_active = fobj.is_active
            nf.current_rate_mbps = fobj.current_rate_mbps
            nf.current_path = list(fobj.current_path)
            nf.path_latency_ms = fobj.path_latency_ms
            nf.path_loss_ratio = fobj.path_loss_ratio
            nf.delivered_rate_mbps = fobj.delivered_rate_mbps
            twin.traffic_gen.flows[fid] = nf

        twin.metrics_collector = MetricsCollector()
        twin.metrics_collector.step_history = copy.deepcopy(self.metrics_collector.step_history)

        twin.predictor_manager = self.predictor_manager
        twin.potential_calc = PotentialCalculator(
            alpha=self.potential_calc.alpha,
            beta=self.potential_calc.beta,
            gamma=self.potential_calc.gamma,
            delta=self.potential_calc.delta,
            kappa=self.potential_calc.kappa,
        )
        twin.potential_calc.cached_centrality = dict(self.potential_calc.cached_centrality)
        twin.gpar_engine = GPARRoutingEngine(twin.potential_calc)

        twin.gradient_optimizer = OnlineGradientOptimizer(
            learning_rate=self.gradient_optimizer.learning_rate,
            min_weight=self.gradient_optimizer.min_weight,
            max_weight=self.gradient_optimizer.max_weight,
        )
        twin.gradient_optimizer.enabled_components = dict(self.gradient_optimizer.enabled_components)
        twin.gradient_optimizer.weights = self.gradient_optimizer.weights.copy()
        twin.gradient_optimizer.prev_loss = self.gradient_optimizer.prev_loss
        twin.gradient_optimizer.prev_weights = self.gradient_optimizer.prev_weights.copy()
        twin.gradient_optimizer.prev_perturbation = self.gradient_optimizer.prev_perturbation.copy()
        twin.gradient_optimizer.history = copy.deepcopy(self.gradient_optimizer.history)

        twin.failed_links = set(self.failed_links)
        twin.failure_history = copy.deepcopy(self.failure_history)
        twin.failure_step = self.failure_step
        twin.stabilization_step = self.stabilization_step
        return twin

    def get_topology_snapshot(self) -> Dict[str, Any]:
        """Serialize topology for frontend rendering with node roles & link state."""
        snap = topology_to_json(self.G)

        sources = {f.source for f in self.traffic_gen.flows.values() if f.is_active}
        destinations = {f.destination for f in self.traffic_gen.flows.values() if f.is_active}
        for node_info in snap["nodes"]:
            nid = node_info["id"]
            is_src = nid in sources
            is_dst = nid in destinations
            if is_src and is_dst:
                node_info["role"] = "both"
            elif is_src:
                node_info["role"] = "source"
            elif is_dst:
                node_info["role"] = "destination"
            else:
                node_info["role"] = "normal"

        # Augment with current link metrics
        for link_info in snap["links"]:
            lid = link_info["id"]
            if lid in self.links:
                link_obj = self.links[lid]
                link_info["capacity_mbps"] = link_obj.capacity_mbps
                link_info["buffer_mbits"] = link_obj.buffer_mbits
                link_info["current_load_mbps"] = round(link_obj.current_load_mbps, 2)
                link_info["outgoing_mbps"] = round(link_obj.outgoing_mbps, 2)
                link_info["dropped_mbps"] = round(link_obj.dropped_mbps, 2)
                link_info["utilization"] = round(link_obj.utilization, 4)
                link_info["predicted_utilization"] = round(link_obj.predicted_utilization, 4)
                link_info["potential"] = round(link_obj.potential, 4)
                link_info["burst_trend"] = round(link_obj.burst_trend, 4)
                link_info["centrality"] = round(link_obj.centrality, 4)
                link_info["effective_latency_ms"] = round(link_obj.effective_latency_ms, 2)
                link_info["queueing_delay_ms"] = round(link_obj.queueing_delay_ms + link_obj.buffer_delay_ms, 2)
                link_info["loss_ratio"] = round(link_obj.loss_ratio, 4)
                link_info["queue_occupancy_mbits"] = round(link_obj.queue_occupancy_mbits, 3)
                link_info["status"] = link_obj.status
                link_info["directed"] = link_obj.directed
                link_info["directed_from"] = link_obj.directed_from
                link_info["directed_to"] = link_obj.directed_to
        return snap
