"""
Core Network components: NetworkLink, NetworkNode, and NetworkState.
Simulates queueing behavior, propagation delay, packet loss, and link health.
"""

import math
import collections
from typing import Dict, Any, List, Optional, Tuple


class NetworkLink:
    """Represents a communication link between two network routers."""

    def __init__(
        self,
        link_id: str,
        u: str,
        v: str,
        capacity_mbps: float = 100.0,
        base_latency_ms: float = 5.0,
        buffer_mbits: float = 10.0,
        directed: bool = False,
        directed_from: Optional[str] = None,
        directed_to: Optional[str] = None,
    ):
        self.id = link_id
        self.u = u
        self.v = v
        self.capacity_mbps = float(capacity_mbps)
        self.base_latency_ms = float(base_latency_ms)
        self.buffer_mbits = float(buffer_mbits)
        self.directed = bool(directed)
        self.directed_from = directed_from or (u if directed else None)
        self.directed_to = directed_to or (v if directed else None)

        # Dynamic state
        self.status = "active"  # "active" or "failed"
        self.current_load_mbps = 0.0
        self.utilization = 0.0          # U in [0, 1]
        self.predicted_utilization = 0.0  # U_hat in [0, 1]
        self.burst_trend = 0.0          # B in [0, 1]
        self.centrality = 0.0           # C in [0, 1]
        self.potential = 0.0            # phi(u, v)

        # Queue and performance dynamics
        self.queue_occupancy_mbits = 0.0
        self.packets_transmitted = 0
        self.packets_dropped = 0
        self.loss_ratio = 0.0
        self.outgoing_mbps = 0.0
        self.dropped_mbps = 0.0
        self.tx_delay_ms = (12000.0 / (self.capacity_mbps * 1e6)) * 1000.0
        self.queueing_delay_ms = 0.0
        self.buffer_delay_ms = 0.0
        self.effective_latency_ms = float(base_latency_ms)

        # Historical rolling metrics for prediction, burst analysis, and queue charts
        self.utilization_history = collections.deque(maxlen=60)
        self.load_history = collections.deque(maxlen=60)
        self.queue_history = collections.deque(maxlen=60)

    def set_failed(self):
        """Mark link as failed."""
        self.status = "failed"
        self.current_load_mbps = 0.0
        self.utilization = 0.0
        self.queue_occupancy_mbits = 0.0
        self.loss_ratio = 1.0
        self.outgoing_mbps = 0.0
        self.dropped_mbps = 0.0
        self.queueing_delay_ms = 0.0
        self.buffer_delay_ms = 0.0
        self.effective_latency_ms = 999999.0

    def restore(self):
        """Restore failed link to active operation."""
        self.status = "active"
        self.effective_latency_ms = self.base_latency_ms
        self.loss_ratio = 0.0
        self.queueing_delay_ms = 0.0
        self.buffer_delay_ms = 0.0

    def apply_load(self, incoming_load_mbps: float, delta_t_sec: float = 0.1, step_idx: int = 0) -> Dict[str, float]:
        """
        Simulate M/M/1 and finite-buffer queueing dynamics under incoming traffic.
        Enforces strict bit conservation:
          old_queue + incoming_mbits == transmitted_mbits + new_queue + dropped_mbits
        """
        if self.status == "failed":
            self.current_load_mbps = float(incoming_load_mbps)
            self.utilization = 0.0
            self.outgoing_mbps = 0.0
            self.dropped_mbps = float(incoming_load_mbps)
            self.loss_ratio = 1.0
            self.queueing_delay_ms = 0.0
            self.buffer_delay_ms = 0.0
            self.effective_latency_ms = 999999.0
            self.queue_history.append({
                "step": step_idx,
                "incoming_mbps": round(self.current_load_mbps, 2),
                "outgoing_mbps": 0.0,
                "dropped_mbps": round(self.dropped_mbps, 2),
                "occupancy_mbits": 0.0,
                "queueing_delay_ms": 0.0,
                "utilization": 0.0,
                "predicted_utilization": round(self.predicted_utilization, 4),
            })
            return {"loss_ratio": 1.0, "latency_ms": 999999.0, "delivered_mbps": 0.0}

        incoming_load_mbps = max(0.0, float(incoming_load_mbps))
        self.current_load_mbps = incoming_load_mbps
        prev_u = self.utilization
        self.utilization = min(1.0, incoming_load_mbps / max(0.1, self.capacity_mbps))
        self.utilization_history.append(self.utilization)
        self.load_history.append(incoming_load_mbps)

        # Calculate burst trend B: rate of change of utilization + short-term volatility
        if len(self.utilization_history) >= 2:
            delta_u = self.utilization - prev_u
            raw_b = max(0.0, delta_u * 3.0)
            recent = list(self.utilization_history)[-5:]
            mean_u = sum(recent) / len(recent)
            variance = sum((x - mean_u) ** 2 for x in recent) / len(recent)
            self.burst_trend = min(1.0, float(raw_b + 2.0 * math.sqrt(variance)))
        else:
            self.burst_trend = 0.0

        # Exact finite-buffer queueing with bit conservation
        incoming_mbits = incoming_load_mbps * delta_t_sec
        service_mbits = self.capacity_mbps * delta_t_sec
        available_mbits = self.queue_occupancy_mbits + incoming_mbits

        transmitted_mbits = min(service_mbits, available_mbits)
        remaining_mbits = available_mbits - transmitted_mbits
        dropped_mbits = max(0.0, remaining_mbits - self.buffer_mbits)
        self.queue_occupancy_mbits = min(self.buffer_mbits, remaining_mbits)

        # Conservation-consistent instantaneous rates
        self.outgoing_mbps = transmitted_mbits / max(1e-6, delta_t_sec)
        self.dropped_mbps = dropped_mbits / max(1e-6, delta_t_sec)

        if incoming_mbits > 1e-9:
            self.loss_ratio = min(1.0, dropped_mbits / incoming_mbits)
        else:
            self.loss_ratio = 0.0

        # Packet counters (1500-byte MTU = 12,000 bits = 0.012 Mbits)
        self.packets_transmitted += int(round(transmitted_mbits / 0.012))
        self.packets_dropped += int(round(dropped_mbits / 0.012))

        delivered_mbps = incoming_load_mbps * (1.0 - self.loss_ratio)

        # M/M/1 Non-linear latency model:
        # Latency = Propagation delay + Transmission delay + M/M/1 Queueing delay + Buffer wait delay
        u_clamped = min(0.96, self.utilization)
        queue_delay_factor = (u_clamped / (1.0 - u_clamped + 0.001))
        self.tx_delay_ms = (12000.0 / (self.capacity_mbps * 1e6)) * 1000.0
        self.queueing_delay_ms = float(0.8 * queue_delay_factor)
        self.buffer_delay_ms = float((self.queue_occupancy_mbits / max(0.1, self.capacity_mbps)) * 1000.0)

        self.effective_latency_ms = float(
            self.base_latency_ms + self.tx_delay_ms + self.queueing_delay_ms + self.buffer_delay_ms
        )

        self.queue_history.append({
            "step": step_idx,
            "incoming_mbps": round(self.current_load_mbps, 2),
            "outgoing_mbps": round(self.outgoing_mbps, 2),
            "dropped_mbps": round(self.dropped_mbps, 2),
            "occupancy_mbits": round(self.queue_occupancy_mbits, 3),
            "queueing_delay_ms": round(self.queueing_delay_ms + self.buffer_delay_ms, 2),
            "utilization": round(self.utilization, 4),
            "predicted_utilization": round(self.predicted_utilization, 4),
        })

        return {
            "loss_ratio": self.loss_ratio,
            "latency_ms": self.effective_latency_ms,
            "delivered_mbps": delivered_mbps,
        }

    def set_manual_utilization(self, util_ratio: float):
        """Allow manual utilization editing from the topology inspector."""
        if self.status == "failed":
            return
        clamped = max(0.0, min(1.0, float(util_ratio)))
        self.apply_load(clamped * self.capacity_mbps, delta_t_sec=0.1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert link state to dictionary for API responses."""
        return {
            "id": self.id,
            "u": self.u,
            "v": self.v,
            "capacity_mbps": self.capacity_mbps,
            "base_latency_ms": self.base_latency_ms,
            "buffer_mbits": self.buffer_mbits,
            "directed": self.directed,
            "directed_from": self.directed_from,
            "directed_to": self.directed_to,
            "current_load_mbps": round(self.current_load_mbps, 2),
            "outgoing_mbps": round(self.outgoing_mbps, 2),
            "dropped_mbps": round(self.dropped_mbps, 2),
            "utilization": round(self.utilization, 4),
            "predicted_utilization": round(self.predicted_utilization, 4),
            "centrality": round(self.centrality, 4),
            "burst_trend": round(self.burst_trend, 4),
            "potential": round(self.potential, 4),
            "status": self.status,
            "tx_delay_ms": round(self.tx_delay_ms, 3),
            "queueing_delay_ms": round(self.queueing_delay_ms + self.buffer_delay_ms, 2),
            "effective_latency_ms": round(self.effective_latency_ms, 2),
            "loss_ratio": round(self.loss_ratio, 4),
            "queue_occupancy_mbits": round(self.queue_occupancy_mbits, 3),
            "buffer_occupancy_pct": round((self.queue_occupancy_mbits / max(0.1, self.buffer_mbits)) * 100.0, 1),
        }

