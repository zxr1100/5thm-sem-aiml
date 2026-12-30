"""
Data Preprocessing and Feature Engineering for Network Traffic Prediction.
Extracts chronological lag, rolling statistical, and burst-trend features
without data leakage.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any


def extract_features_from_history(history: List[float], step_idx: int = 0) -> np.ndarray:
    """
    Extract a feature vector for a single link from its utilization history.
    Vector structure (8 features):
    [U_t, U_lag1, U_lag2, rolling_mean3, rolling_mean5, rolling_std5, burst_slope, time_sin]
    """
    if not history:
        return np.zeros((1, 8))

    u_t = float(history[-1])
    u_lag1 = float(history[-2]) if len(history) >= 2 else u_t
    u_lag2 = float(history[-3]) if len(history) >= 3 else u_lag1

    recent3 = history[-3:] if len(history) >= 3 else history
    rolling_mean3 = float(np.mean(recent3))

    recent5 = history[-5:] if len(history) >= 5 else history
    rolling_mean5 = float(np.mean(recent5))
    rolling_std5 = float(np.std(recent5)) if len(recent5) > 1 else 0.0

    burst_slope = float(u_t - u_lag1)
    time_sin = float(np.sin(2.0 * np.pi * (step_idx % 24) / 24.0))

    feat = np.array([
        u_t,
        u_lag1,
        u_lag2,
        rolling_mean3,
        rolling_mean5,
        rolling_std5,
        burst_slope,
        time_sin
    ], dtype=np.float32)

    return feat.reshape(1, -1)


def generate_time_series_dataset(
    series_list: List[List[float]],
    lookback: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct (X, y) dataset for supervised learning from sequences of utilizations.
    Target y is the next-step utilization U_{t+1}.
    """
    X_rows = []
    y_vals = []

    for series in series_list:
        if len(series) <= lookback + 1:
            continue
        for t in range(lookback + 2, len(series)):
            history_slice = series[:t]
            feat = extract_features_from_history(history_slice, step_idx=t)
            target = float(series[t])  # Next step
            X_rows.append(feat[0])
            y_vals.append(target)

    if not X_rows:
        return np.empty((0, 8)), np.empty((0,))

    return np.array(X_rows, dtype=np.float32), np.array(y_vals, dtype=np.float32)


def chronological_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strict chronological split without shuffling to prevent temporal data leakage.
    """
    n = len(X)
    split_idx = int(n * train_ratio)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test


def generate_synthetic_training_traces(
    num_traces: int = 120,
    steps_per_trace: int = 80,
    seed: int = 42
) -> List[List[float]]:
    """
    Generates realistic, physically-grounded network link utilization traces:
    - Diurnal / cyclical baseline load
    - Poisson-like fluctuation
    - Periodic bursty spikes
    - Sustained congestion plateaus
    """
    np.random.seed(seed)
    traces = []

    for i in range(num_traces):
        base_load = np.random.uniform(0.15, 0.45)
        trend = np.random.uniform(-0.002, 0.002)
        trace = []

        is_bursting = False
        burst_duration = 0

        for t in range(steps_per_trace):
            # Diurnal sinusoidal variation
            cycle = 0.12 * np.sin(2.0 * np.pi * t / 30.0)
            noise = np.random.normal(0, 0.04)

            # Random burst trigger
            if not is_bursting and np.random.random() < 0.08:
                is_bursting = True
                burst_duration = np.random.randint(3, 7)

            burst_boost = 0.0
            if is_bursting:
                burst_boost = np.random.uniform(0.3, 0.5)
                burst_duration -= 1
                if burst_duration <= 0:
                    is_bursting = False

            val = base_load + (t * trend) + cycle + noise + burst_boost
            val = float(np.clip(val, 0.02, 0.98))
            trace.append(val)

        traces.append(trace)

    return traces

