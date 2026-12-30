"""
Online Gradient Descent Optimizer for GPAR Adaptive Weights.
Dynamically tunes α (current utilization), β (predicted utilization),
γ (structural centrality), and δ (burst trend).

Uses sensitivity surrogate gradients + SPSA perturbation estimation,
followed by exact bounded simplex projection so all enabled weights stay
strictly within [min_weight, max_weight] and sum to 1.0.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple


COMPONENT_KEYS = ("current_util", "prediction", "centrality", "burst")
WEIGHT_NAMES = ("alpha", "beta", "gamma", "delta")


def compute_objective_score(
    avg_latency_ms: float,
    packet_loss_ratio: float,
    congestion_ratio: float,
    jains_fairness: float,
) -> float:
    """
    Canonical GPAR objective loss function:
    L = 0.30 * (AvgLatency / 35) + 0.35 * Loss + 0.20 * CongestionRatio + 0.15 * (1 - JainFairness)
    where Loss and CongestionRatio are fractions in [0, 1].
    """
    norm_lat = max(0.0, float(avg_latency_ms) / 35.0)
    loss_frac = float(np.clip(packet_loss_ratio, 0.0, 1.0))
    cong_frac = float(np.clip(congestion_ratio, 0.0, 1.0))
    fair_deficit = float(np.clip(1.0 - float(jains_fairness), 0.0, 1.0))

    return float(
        0.30 * norm_lat
        + 0.35 * loss_frac
        + 0.20 * cong_frac
        + 0.15 * fair_deficit
    )


class OnlineGradientOptimizer:
    """
    Online Gradient Descent algorithm with exact bounded simplex projection.
    Dynamically adapts GPAR weights [alpha, beta, gamma, delta].
    """

    def __init__(
        self,
        learning_rate: float = 0.04,
        initial_weights: Tuple[float, float, float, float] = (0.35, 0.35, 0.15, 0.15),
        min_weight: float = 0.05,
        max_weight: float = 0.70,
    ):
        self.learning_rate = float(learning_rate)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)

        # Component enable flags (Section 8.2)
        self.enabled_components: Dict[str, bool] = {
            "current_util": True,
            "prediction": True,
            "centrality": True,
            "burst": True,
            "gradient": True,
        }

        # [alpha, beta, gamma, delta]
        self.weights = np.array(initial_weights, dtype=np.float64)
        self._normalize_and_project()

        # Loss function component penalties
        self.w_lat = 0.30
        self.w_loss = 0.35
        self.w_cong = 0.20
        self.w_fair = 0.15

        # Tracking history
        self.history: List[Dict[str, Any]] = []
        self.prev_loss: Optional[float] = None
        self.prev_weights = self.weights.copy()
        self.prev_perturbation = np.zeros(4, dtype=np.float64)

    def _active_mask(self) -> np.ndarray:
        return np.array([bool(self.enabled_components.get(k, True)) for k in COMPONENT_KEYS], dtype=bool)

    def _feasible_bounds(self, active_count: int) -> Tuple[float, float]:
        """Return feasible (low, high) bounds for active_count weights summing to 1.0."""
        if active_count <= 0:
            return 0.0, 0.0
        if active_count == 1:
            return 1.0, 1.0
        low = min(self.min_weight, (1.0 / active_count) * 0.5)
        high = max(self.max_weight, (1.0 / active_count) + 0.05)
        if active_count == 4:
            low, high = self.min_weight, self.max_weight
        return low, high

    def _normalize_and_project(self):
        """
        Exact Euclidean projection onto the bounded probability simplex:
          sum_{i in active} w_i = 1.0,  low <= w_i <= high,  w_j = 0 for disabled j.
        Solved via bisection on dual variable lambda: sum(clip(w_i - lambda, low, high)) = 1.0.
        """
        mask = self._active_mask()
        active_indices = np.where(mask)[0]
        k = len(active_indices)

        if k == 0:
            self.weights = np.zeros(4, dtype=np.float64)
            return

        if k == 1:
            w_out = np.zeros(4, dtype=np.float64)
            w_out[active_indices[0]] = 1.0
            self.weights = w_out
            return

        low, high = self._feasible_bounds(k)
        v = self.weights[active_indices].astype(np.float64)

        # Bisection for lambda such that sum(clip(v - lam, low, high)) == 1.0
        lo_lam = float(np.min(v) - high - 1.0)
        hi_lam = float(np.max(v) - low + 1.0)
        for _ in range(60):
            mid = 0.5 * (lo_lam + hi_lam)
            s = float(np.sum(np.clip(v - mid, low, high)))
            if s > 1.0:
                lo_lam = mid
            else:
                hi_lam = mid

        lam = 0.5 * (lo_lam + hi_lam)
        proj = np.clip(v - lam, low, high)

        # Guard tiny floating-point rounding drift while preserving bounds
        drift = 1.0 - float(np.sum(proj))
        if abs(drift) > 1e-9:
            for idx in range(k):
                room = (high - proj[idx]) if drift > 0 else (proj[idx] - low)
                adj = np.sign(drift) * min(abs(drift), max(0.0, room))
                proj[idx] += adj
                drift -= adj
                if abs(drift) <= 1e-12:
                    break

        w_out = np.zeros(4, dtype=np.float64)
        w_out[active_indices] = proj
        self.weights = w_out

    def set_components(self, components: Dict[str, bool]) -> Dict[str, bool]:
        """Enable/disable individual AI potential/gradient components and re-project."""
        for key in ("current_util", "prediction", "centrality", "burst", "gradient"):
            if key in components:
                self.enabled_components[key] = bool(components[key])

        # Re-seed disabled->enabled components softly if previously zeroed
        mask = self._active_mask()
        defaults = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float64)
        for i in range(4):
            if mask[i] and self.weights[i] <= 1e-6:
                self.weights[i] = defaults[i]
            elif not mask[i]:
                self.weights[i] = 0.0

        self._normalize_and_project()
        return dict(self.enabled_components)

    def get_effective_formula(self) -> str:
        """Return human-readable active potential formula string."""
        w = self.get_current_weights()
        terms = []
        symbols = [("alpha", "U"), ("beta", "Û"), ("gamma", "C"), ("delta", "B")]
        for w_name, sym in symbols:
            val = w[w_name]
            if val > 0.0:
                terms.append(f"{val:.3f}·{sym}")
        if not terms:
            return "φ(u,v) = 0 (Static Base-Latency Routing)"
        return "φ(u,v) = " + " + ".join(terms)

    def compute_loss(
        self,
        avg_latency_ms: float,
        packet_loss_ratio: float,
        congestion_ratio: float,
        jains_fairness: float,
    ) -> float:
        """Calculates scalar objective loss L(w)."""
        return compute_objective_score(
            avg_latency_ms=avg_latency_ms,
            packet_loss_ratio=packet_loss_ratio,
            congestion_ratio=congestion_ratio,
            jains_fairness=jains_fairness,
        )

    def step_gradient(
        self,
        step: int,
        avg_latency_ms: float,
        packet_loss_ratio: float,
        congestion_ratio: float,
        jains_fairness: float,
        avg_burst: float = 0.0,
        avg_centrality: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Executes one online gradient descent update step using surrogate
        sensitivity gradients + SPSA feedback, respecting enabled components
        and bounded simplex constraints.
        """
        current_loss = self.compute_loss(
            avg_latency_ms, packet_loss_ratio, congestion_ratio, jains_fairness
        )
        prev_loss_val = self.prev_loss
        prev_w = self.weights.copy()

        mask = self._active_mask()
        if not self.enabled_components.get("gradient", True) or not np.any(mask):
            # Gradient learning disabled or no potential terms active -> retain weights fixed
            self.prev_loss = current_loss
            record = {
                "step": step,
                "alpha": round(float(self.weights[0]), 4),
                "beta": round(float(self.weights[1]), 4),
                "gamma": round(float(self.weights[2]), 4),
                "delta": round(float(self.weights[3]), 4),
                "loss": round(float(current_loss), 4),
                "prev_loss": round(float(prev_loss_val), 4) if prev_loss_val is not None else None,
                "weight_deltas": [0.0, 0.0, 0.0, 0.0],
                "learning_rate": self.learning_rate,
                "method": "Fixed Weights (Gradient Optimization Paused)",
            }
            self.history.append(record)
            return record

        grad = np.zeros(4, dtype=np.float64)

        # Surrogate sensitivity gradients (since shortest-path selection is non-differentiable):
        # 1. Under congestion or packet drops, boost proactive prediction (beta) and burst (delta)
        if congestion_ratio > 0.12 or packet_loss_ratio > 0.015:
            grad[0] += 0.35
            grad[1] -= 0.55
            grad[3] -= 0.45

        # 2. Under calm low-congestion conditions, allow directness (alpha)
        if congestion_ratio < 0.05 and packet_loss_ratio < 0.005:
            grad[0] -= 0.35
            grad[2] += 0.25
            grad[3] += 0.20

        # 3. Under uneven load (low Jain's fairness), increase centrality dispersion (gamma)
        if jains_fairness < 0.75:
            grad[2] -= 0.45

        # 4. SPSA finite-difference surrogate feedback from previous perturbation
        if prev_loss_val is not None and np.any(self.prev_perturbation != 0):
            delta_loss = current_loss - prev_loss_val
            active_pert = np.where(np.abs(self.prev_perturbation) > 1e-9, self.prev_perturbation, 1.0)
            spsa_grad = np.where(mask, delta_loss / active_pert, 0.0)
            grad += 0.25 * np.clip(spsa_grad, -1.5, 1.5)

        # Zero out gradient on disabled components
        grad = np.where(mask, grad, 0.0)

        perturbation = np.where(
            mask, np.random.choice([-0.02, 0.02], size=4).astype(np.float64), 0.0
        )

        # Update & project onto bounded simplex
        self.weights = self.weights - (self.learning_rate * grad) + (0.01 * perturbation)
        self._normalize_and_project()

        deltas = [round(float(self.weights[i] - prev_w[i]), 5) for i in range(4)]
        self.prev_loss = current_loss
        self.prev_weights = prev_w
        self.prev_perturbation = perturbation

        record = {
            "step": step,
            "alpha": round(float(self.weights[0]), 4),
            "beta": round(float(self.weights[1]), 4),
            "gamma": round(float(self.weights[2]), 4),
            "delta": round(float(self.weights[3]), 4),
            "loss": round(float(current_loss), 4),
            "prev_loss": round(float(prev_loss_val), 4) if prev_loss_val is not None else None,
            "weight_deltas": deltas,
            "learning_rate": self.learning_rate,
            "method": "Surrogate Sensitivity + SPSA with Bounded Simplex Projection",
        }
        self.history.append(record)
        return record

    def get_current_weights(self) -> Dict[str, float]:
        """Return dict of current alpha, beta, gamma, delta."""
        return {
            "alpha": round(float(self.weights[0]), 4),
            "beta": round(float(self.weights[1]), 4),
            "gamma": round(float(self.weights[2]), 4),
            "delta": round(float(self.weights[3]), 4),
        }

    def reset(
        self,
        initial_weights: Tuple[float, float, float, float] = (0.35, 0.35, 0.15, 0.15),
        preserve_components: bool = False,
    ):
        if not preserve_components:
            self.enabled_components = {
                "current_util": True,
                "prediction": True,
                "centrality": True,
                "burst": True,
                "gradient": True,
            }
        self.weights = np.array(initial_weights, dtype=np.float64)
        self._normalize_and_project()
        self.history.clear()
        self.prev_loss = None
        self.prev_weights = self.weights.copy()
        self.prev_perturbation = np.zeros(4, dtype=np.float64)
