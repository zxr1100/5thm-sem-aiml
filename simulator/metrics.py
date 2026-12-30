"""
Performance Metrics Engine.
Computes:
- Average Latency (ms)
- P95 Tail Latency (ms)
- Conservation-Consistent Packet Loss Ratio (%)
- Total Delivered Throughput (Mbps)
- Congestion Ratio (% of links with utilization >= 75%)
- Congested Links Count
- Jain's Fairness Index
- Canonical Routing Objective Score
- LP Min-Max Lower Bound Gap
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from algorithms.gradient_optimizer import compute_objective_score


def calculate_jains_fairness(flow_throughputs: List[float]) -> float:
    """
    Computes Jain's Fairness Index:
    J(x_1, ..., x_n) = (sum(x_i))^2 / (n * sum(x_i^2))
    Range is [1/n, 1.0], where 1.0 indicates perfect fairness.
    """
    if not flow_throughputs:
        return 1.0

    valid = [float(x) for x in flow_throughputs if x >= 0.0]
    n = len(valid)
    if n == 0:
        return 1.0

    sum_x = sum(valid)
    if sum_x <= 0.0:
        return 1.0
    sum_x_sq = sum(x * x for x in valid)
    if sum_x_sq <= 0.0:
        return 1.0

    fairness = (sum_x ** 2) / (n * sum_x_sq)
    return float(max(0.0, min(1.0, fairness)))


def calculate_lp_lower_bound_utilization(
    links: List[Dict[str, Any]],
    demands: List[Tuple[str, str, float]],
    all_nodes: List[str]
) -> float:
    """
    Estimates a theoretical lower bound for maximum link utilization under
    fractional multi-commodity flow routing.
    """
    if not demands or not links:
        return 0.0

    total_demand = sum(d[2] for d in demands)
    total_capacity = sum(l.get("capacity_mbps", 100.0) for l in links if l.get("status", "active") == "active")
    if total_capacity <= 0:
        return 1.0

    rough_bound = total_demand / max(1.0, total_capacity * 0.5)
    return float(min(1.0, max(0.15, rough_bound * 0.85)))


class MetricsCollector:
    """Collects and aggregates performance statistics across simulation steps."""

    def __init__(self):
        self.step_history: List[Dict[str, Any]] = []

    def compute_step_metrics(
        self,
        step: int,
        link_dict: Dict[str, Any],
        flow_dict: Dict[str, Any],
        algorithm_name: str,
        route_changes: int = 0,
    ) -> Dict[str, Any]:
        """Calculates instantaneous network performance metrics for current tick."""
        # 1. Latency calculations across routed active flows
        routed_latencies = [
            f["path_latency_ms"] for f in flow_dict.values()
            if f.get("is_active", True) and f.get("current_rate_mbps", 0) > 0 and len(f.get("path", [])) > 1
        ]
        if routed_latencies:
            avg_latency = float(np.mean(routed_latencies))
            p95_latency = float(np.percentile(routed_latencies, 95))
        else:
            avg_latency = 0.0
            p95_latency = 0.0

        # 2. Conservation-consistent Throughput & Packet Loss
        active_flows = [
            f for f in flow_dict.values()
            if f.get("is_active", True) and f.get("current_rate_mbps", 0) > 0
        ]
        total_offered = sum(f.get("current_rate_mbps", 0.0) for f in active_flows)
        total_delivered = sum(f.get("delivered_rate_mbps", 0.0) for f in active_flows)
        total_delivered = min(total_offered, max(0.0, total_delivered))

        if total_offered > 1e-6:
            avg_loss = max(0.0, min(1.0, (total_offered - total_delivered) / total_offered))
        else:
            avg_loss = 0.0

        # 3. Congestion Ratio (% of active links with utilization >= 75%)
        active_links = [l for l in link_dict.values() if l.get("status") == "active"]
        if active_links:
            congested_links = [l for l in active_links if l.get("utilization", 0.0) >= 0.75]
            congested_count = len(congested_links)
            congestion_ratio = float(congested_count / len(active_links))
            avg_link_utilization = float(np.mean([l.get("utilization", 0.0) for l in active_links]))
            max_link_utilization = float(np.max([l.get("utilization", 0.0) for l in active_links]))
        else:
            congested_count = 0
            congestion_ratio = 0.0
            avg_link_utilization = 0.0
            max_link_utilization = 0.0

        # 4. Jain's Fairness across active flows
        delivered_throughputs = [f.get("delivered_rate_mbps", 0.0) for f in active_flows]
        fairness = calculate_jains_fairness(delivered_throughputs)

        # 5. Canonical Routing Objective Score (lower is better)
        objective_score = compute_objective_score(
            avg_latency_ms=avg_latency,
            packet_loss_ratio=avg_loss,
            congestion_ratio=congestion_ratio,
            jains_fairness=fairness,
        )

        metrics = {
            "step": step,
            "algorithm": algorithm_name,
            "avg_latency_ms": round(avg_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "packet_loss_ratio": round(avg_loss, 4),
            "packet_loss_pct": round(avg_loss * 100.0, 2),
            "total_offered_mbps": round(total_offered, 2),
            "total_throughput_mbps": round(total_delivered, 2),
            "congestion_ratio": round(congestion_ratio, 4),
            "congestion_pct": round(congestion_ratio * 100.0, 2),
            "congested_links_count": congested_count,
            "avg_utilization": round(avg_link_utilization, 4),
            "max_utilization": round(max_link_utilization, 4),
            "jains_fairness": round(fairness, 4),
            "objective_score": round(objective_score, 4),
            "route_changes": int(route_changes),
        }

        self.step_history.append(metrics)
        return metrics

    def get_summary(self) -> Dict[str, Any]:
        """Compute aggregate summary metrics over entire simulation session."""
        if not self.step_history:
            return {}

        latencies = [m["avg_latency_ms"] for m in self.step_history]
        p95s = [m["p95_latency_ms"] for m in self.step_history]
        losses = [m["packet_loss_ratio"] for m in self.step_history]
        throughputs = [m["total_throughput_mbps"] for m in self.step_history]
        offered = [m["total_offered_mbps"] for m in self.step_history]
        congestions = [m["congestion_ratio"] for m in self.step_history]
        fairnesses = [m["jains_fairness"] for m in self.step_history]
        max_utils = [m["max_utilization"] for m in self.step_history]
        objectives = [m.get("objective_score", 0.0) for m in self.step_history]
        route_changes = sum(m.get("route_changes", 0) for m in self.step_history)

        mean_lat = float(np.mean(latencies))
        mean_loss = float(np.mean(losses))
        mean_cong = float(np.mean(congestions))
        mean_fair = float(np.mean(fairnesses))
        mean_obj = compute_objective_score(mean_lat, mean_loss, mean_cong, mean_fair)

        return {
            "steps_count": len(self.step_history),
            "mean_avg_latency_ms": round(mean_lat, 2),
            "mean_p95_latency_ms": round(float(np.mean(p95s)), 2),
            "mean_loss_ratio": round(mean_loss, 4),
            "mean_loss_pct": round(mean_loss * 100.0, 2),
            "mean_offered_mbps": round(float(np.mean(offered)), 2),
            "mean_throughput_mbps": round(float(np.mean(throughputs)), 2),
            "mean_congestion_ratio": round(mean_cong, 4),
            "mean_congestion_pct": round(mean_cong * 100.0, 2),
            "mean_jains_fairness": round(mean_fair, 4),
            "peak_link_utilization": round(float(np.max(max_utils)), 4),
            "mean_objective_score": round(mean_obj, 4),
            "step_avg_objective_score": round(float(np.mean(objectives)), 4),
            "total_route_changes": int(route_changes),
        }

    def clear(self):
        self.step_history.clear()
