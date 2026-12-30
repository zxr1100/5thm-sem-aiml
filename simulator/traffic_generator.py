"""
Realistic Traffic Generation Engine.
Supports:
1. Constant traffic
2. Random traffic
3. Bursty traffic
4. Hotspot traffic (12 concurrent flows of 60 Mbps targeting a central node)
5. Custom multi-flow configurations
"""

import math
import random
from typing import Dict, Any, List, Optional


class TrafficFlow:
    """Represents an active data stream from source to destination."""

    def __init__(
        self,
        flow_id: str,
        source: str,
        destination: str,
        traffic_type: str = "constant",
        rate_mbps: float = 20.0,
        packet_size_bytes: int = 1500,
        start_step: int = 0,
        duration_steps: int = 100,
        burst_amplitude: float = 3.0,
    ):
        self.flow_id = flow_id
        self.source = source
        self.destination = destination
        self.traffic_type = traffic_type.lower()
        self.base_rate_mbps = float(rate_mbps)
        self.packet_size_bytes = packet_size_bytes
        self.start_step = start_step
        self.duration_steps = duration_steps
        self.burst_amplitude = burst_amplitude
        self.is_active = True

        # Flow metrics
        self.current_rate_mbps = float(rate_mbps)
        self.current_path: List[str] = []
        self.path_latency_ms = 0.0
        self.path_loss_ratio = 0.0
        self.delivered_rate_mbps = 0.0

    def compute_rate_at_step(self, step: int) -> float:
        """Calculate generation rate at the given simulation tick."""
        if step < self.start_step or (step >= self.start_step + self.duration_steps):
            self.current_rate_mbps = 0.0
            return 0.0

        elapsed = step - self.start_step

        if self.traffic_type == "constant":
            rate = self.base_rate_mbps

        elif self.traffic_type == "random":
            # Smooth noise using low-frequency sin + gaussian variation
            sin_var = 0.25 * math.sin(elapsed * 0.3)
            rand_var = random.gauss(0, 0.15)
            rate = max(1.0, self.base_rate_mbps * (1.0 + sin_var + rand_var))

        elif self.traffic_type == "bursty":
            # Periodic bursts: e.g. every 12 ticks, burst for 4 ticks
            cycle = elapsed % 14
            if 6 <= cycle <= 9:
                rate = self.base_rate_mbps * self.burst_amplitude
            else:
                rate = self.base_rate_mbps * max(0.2, (1.0 + 0.15 * math.sin(elapsed * 0.5)))

        elif self.traffic_type == "hotspot":
            # Hotspot flows have a strong continuous demand with occasional surges
            surge = 1.2 if (elapsed % 8 in (2, 3)) else 1.0
            jitter = random.uniform(0.92, 1.08)
            rate = self.base_rate_mbps * surge * jitter

        elif self.traffic_type == "surge":
            # Moderate start, then sudden sustained demand surge from step 6 onward
            if elapsed >= 6:
                rate = self.base_rate_mbps * self.burst_amplitude
            else:
                rate = self.base_rate_mbps * 0.65

        else:
            rate = self.base_rate_mbps

        self.current_rate_mbps = max(0.5, round(rate, 2))
        return self.current_rate_mbps

    def to_dict(self) -> Dict[str, Any]:
        """Serialize flow state for dashboard."""
        return {
            "flow_id": self.flow_id,
            "source": self.source,
            "destination": self.destination,
            "traffic_type": self.traffic_type,
            "base_rate_mbps": self.base_rate_mbps,
            "current_rate_mbps": round(self.current_rate_mbps, 2),
            "delivered_rate_mbps": round(self.delivered_rate_mbps, 2),
            "path": self.current_path,
            "path_latency_ms": round(self.path_latency_ms, 2),
            "path_loss_ratio": round(self.path_loss_ratio, 4),
            "is_active": self.is_active,
        }


class TrafficGenerator:
    """Manages collections of flows and implements standard scenarios."""

    def __init__(self):
        self.flows: Dict[str, TrafficFlow] = {}
        self.scenario_name = "custom"

    def clear(self):
        """Remove all flows."""
        self.flows.clear()

    def add_flow(
        self,
        flow_id: str,
        source: str,
        destination: str,
        traffic_type: str = "constant",
        rate_mbps: float = 20.0,
        duration_steps: int = 200,
        burst_amplitude: float = 3.0,
    ) -> TrafficFlow:
        """Add a specific flow."""
        flow = TrafficFlow(
            flow_id=flow_id,
            source=source,
            destination=destination,
            traffic_type=traffic_type,
            rate_mbps=rate_mbps,
            duration_steps=duration_steps,
            burst_amplitude=burst_amplitude,
        )
        self.flows[flow_id] = flow
        return flow

    def configure_hotspot_scenario(self, nodes: List[str], hotspot_node: Optional[str] = None):
        """
        Creates the Synopsis-specified Hotspot Benchmark Scenario:
        12 concurrent flows of 60 Mbps directed towards a central hotspot node.
        """
        self.clear()
        self.scenario_name = "hotspot_12_flows"

        if not nodes:
            return

        # Pick hotspot node (center node if available, else middle)
        if hotspot_node and hotspot_node in nodes:
            target = hotspot_node
        else:
            # Pick a well-connected central node
            target = nodes[len(nodes) // 2]

        candidates = [n for n in nodes if n != target]
        if not candidates:
            return

        # Create 12 concurrent flows targeting the central node
        num_flows = min(12, len(candidates))
        selected_sources = (candidates * ((12 // len(candidates)) + 1))[:12]

        for i, src in enumerate(selected_sources):
            flow_id = f"F_HOT_{i+1:02d}_{src}->{target}"
            self.add_flow(
                flow_id=flow_id,
                source=src,
                destination=target,
                traffic_type="hotspot",
                rate_mbps=60.0,
                duration_steps=500,
                burst_amplitude=1.5,
            )

    def configure_distributed_scenario(self, nodes: List[str], num_flows: int = 8):
        """Configure random distributed traffic across network."""
        self.clear()
        self.scenario_name = "distributed_random"
        if len(nodes) < 2:
            return

        types = ["constant", "random", "bursty"]
        for i in range(num_flows):
            src, dst = random.sample(nodes, 2)
            t_type = types[i % len(types)]
            rate = random.choice([15.0, 25.0, 35.0, 45.0])
            self.add_flow(
                flow_id=f"F_DIST_{i+1:02d}_{src}->{dst}",
                source=src,
                destination=dst,
                traffic_type=t_type,
                rate_mbps=rate,
                duration_steps=400,
                burst_amplitude=2.5,
            )

    def configure_bursty_scenario(self, nodes: List[str], num_flows: int = 6):
        """Configure burst-heavy traffic scenario along shared multi-hop corridors."""
        self.clear()
        self.scenario_name = "bursty_spikes"
        if len(nodes) < 2:
            return

        if "S1" in nodes and "D1" in nodes:
            pairs = [("S1", "D1"), ("S2", "D1"), ("S1", "R3"), ("S2", "R3")]
            for i, (src, dst) in enumerate(pairs):
                self.add_flow(
                    flow_id=f"F_BURST_{i+1:02d}_{src}->{dst}",
                    source=src,
                    destination=dst,
                    traffic_type="bursty",
                    rate_mbps=22.0,
                    duration_steps=600,
                    burst_amplitude=2.6,
                )
            return

        # Converging corridor flows so bursts test core backbone sharing cleanly
        primary_sink = nodes[-1]
        secondary_sink = nodes[len(nodes) // 2] if len(nodes) > 4 else nodes[-1]
        if secondary_sink == primary_sink:
            secondary_sink = nodes[0]
        candidate_sources = [n for n in nodes if n not in (primary_sink, secondary_sink)]
        if not candidate_sources:
            candidate_sources = [nodes[0]]

        for i in range(num_flows):
            src = candidate_sources[i % len(candidate_sources)]
            dst = primary_sink if i % 3 != 2 else secondary_sink
            if src == dst:
                dst = nodes[0] if src != nodes[0] else nodes[-1]
            self.add_flow(
                flow_id=f"F_BURST_{i+1:02d}_{src}->{dst}",
                source=src,
                destination=dst,
                traffic_type="bursty",
                rate_mbps=28.0,
                duration_steps=600,
                burst_amplitude=2.6,
            )

    def configure_normal_scenario(self, nodes: List[str], reference_capacity_mbps: float = 100.0, intensity_pct: float = 60.0):
        """
        Configure moderate/realistic traffic relative to reference bottleneck capacity.
        On GPAR Demo Network, creates multi-source flows toward D1 so GPAR can
        load-balance around the 100 Mbps R1-R2-R3 bottleneck when demand grows.
        """
        self.clear()
        self.scenario_name = "normal"
        if len(nodes) < 2:
            return

        target_total = reference_capacity_mbps * (intensity_pct / 100.0)
        if "S1" in nodes and "D1" in nodes:
            specs = [
                ("S1", "D1", 0.40, "constant"),
                ("S2", "D1", 0.35, "random"),
                ("S1", "R3", 0.25, "bursty"),
            ]
            for i, (src, dst, frac, t_type) in enumerate(specs):
                self.add_flow(
                    flow_id=f"F_DEMO_{i+1:02d}_{src}->{dst}",
                    source=src,
                    destination=dst,
                    traffic_type=t_type,
                    rate_mbps=max(5.0, round(target_total * frac, 1)),
                    duration_steps=600,
                    burst_amplitude=1.8 if t_type == "bursty" else 1.5,
                )
            return

        num_flows = min(6, max(2, len(nodes) // 2))
        per_flow = max(5.0, round(target_total / num_flows, 1))
        for i in range(num_flows):
            src, dst = random.sample(nodes, 2)
            self.add_flow(
                flow_id=f"F_NORM_{i+1:02d}_{src}->{dst}",
                source=src,
                destination=dst,
                traffic_type="random" if i % 2 else "constant",
                rate_mbps=per_flow,
                duration_steps=600,
            )

    def configure_surge_scenario(self, nodes: List[str], reference_capacity_mbps: float = 100.0):
        """Configure sudden traffic surge scenario (moderate start -> 130% bottleneck surge)."""
        self.clear()
        self.scenario_name = "traffic_surge"
        if len(nodes) < 2:
            return

        if "S1" in nodes and "D1" in nodes:
            specs = [
                ("S1", "D1", 45.0, 1.5),
                ("S2", "D1", 40.0, 1.5),
                ("S1", "R3", 25.0, 1.6),
            ]
            for i, (src, dst, rate, amp) in enumerate(specs):
                self.add_flow(
                    flow_id=f"F_SURGE_{i+1:02d}_{src}->{dst}",
                    source=src,
                    destination=dst,
                    traffic_type="surge",
                    rate_mbps=rate,
                    duration_steps=600,
                    burst_amplitude=amp,
                )
            return

        primary_sink = nodes[-1]
        secondary_sink = nodes[len(nodes) // 2] if len(nodes) > 4 else nodes[-1]
        sources = [n for n in nodes if n not in (primary_sink, secondary_sink)] or [nodes[0]]
        num_flows = 6
        per_flow = max(12.0, round((reference_capacity_mbps * 0.9) / num_flows, 1))
        for i in range(num_flows):
            src = sources[i % len(sources)]
            dst = primary_sink if i % 3 != 2 else secondary_sink
            if src == dst:
                dst = nodes[0] if src != nodes[0] else nodes[-1]
            self.add_flow(
                flow_id=f"F_SURGE_{i+1:02d}_{src}->{dst}",
                source=src,
                destination=dst,
                traffic_type="surge",
                rate_mbps=per_flow,
                duration_steps=600,
                burst_amplitude=2.0,
            )

    def scale_to_intensity(self, intensity_pct: float, reference_capacity_mbps: float = 100.0):
        """Scale existing flows so total base offered traffic matches intensity_pct of reference bottleneck."""
        if not self.flows:
            return
        target_total = max(5.0, float(reference_capacity_mbps) * (float(intensity_pct) / 100.0))
        current_total = sum(f.base_rate_mbps for f in self.flows.values())
        if current_total <= 0:
            return
        factor = target_total / current_total
        for f in self.flows.values():
            f.base_rate_mbps = round(max(1.0, f.base_rate_mbps * factor), 2)
            f.current_rate_mbps = f.base_rate_mbps

    def step(self, current_step: int) -> Dict[str, float]:
        """Compute the instantaneous demand for all flows at step t."""
        demands = {}
        for fid, flow in self.flows.items():
            if flow.is_active:
                demands[fid] = flow.compute_rate_at_step(current_step)
        return demands

