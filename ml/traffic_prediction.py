"""
Machine Learning Traffic Prediction Models.
Implements:
1. Simple Moving Average (SMA)
2. Exponential Smoothing (EMA)
3. Linear Regression
4. Random Forest Regressor
5. Unified PredictorManager for runtime inference and model switching
"""

import os
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from ml.data_preprocessing import extract_features_from_history


class SMAPredictor:
    """Simple Moving Average Predictor."""
    name = "Simple Moving Average (SMA)"
    key = "sma"

    def __init__(self, window: int = 4):
        self.window = window

    def predict(self, history: List[float], **kwargs) -> float:
        if not history:
            return 0.0
        recent = history[-self.window:]
        return float(np.clip(np.mean(recent), 0.0, 1.0))


class EMAPredictor:
    """Exponential Smoothing (EMA) Predictor with trend awareness."""
    name = "Exponential Smoothing (EMA)"
    key = "ema"

    def __init__(self, alpha: float = 0.4, beta: float = 0.2):
        self.alpha = alpha  # Level smoothing
        self.beta = beta    # Trend smoothing

    def predict(self, history: List[float], **kwargs) -> float:
        if not history:
            return 0.0
        if len(history) == 1:
            return float(history[0])

        level = history[0]
        trend = history[1] - history[0] if len(history) > 1 else 0.0

        for t in range(1, len(history)):
            val = history[t]
            prev_level = level
            level = self.alpha * val + (1.0 - self.alpha) * (level + trend)
            trend = self.beta * (level - prev_level) + (1.0 - self.beta) * trend

        # 1-step forecast
        forecast = level + trend
        return float(np.clip(forecast, 0.0, 1.0))


class LinearRegressionPredictor:
    """Linear Regression Predictor trained on chronological lag features."""
    name = "Linear Regression"
    key = "linear_regression"

    def __init__(self):
        self.model = Ridge(alpha=1.0)
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, history: List[float], step_idx: int = 0) -> float:
        if not self.is_trained or len(history) < 3:
            # Fallback to EMA
            return EMAPredictor().predict(history)
        feat = extract_features_from_history(history, step_idx=step_idx)
        pred = self.model.predict(feat)[0]
        return float(np.clip(pred, 0.0, 1.0))


class RandomForestPredictor:
    """Random Forest Regressor for non-linear burst and trend forecasting."""
    name = "Random Forest Regressor"
    key = "random_forest"

    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=40,
            max_depth=6,
            min_samples_split=4,
            random_state=42,
            n_jobs=1
        )
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, history: List[float], step_idx: int = 0) -> float:
        if not self.is_trained or len(history) < 3:
            # Fallback to EMA
            return EMAPredictor().predict(history)
        feat = extract_features_from_history(history, step_idx=step_idx)
        pred = self.model.predict(feat)[0]
        return float(np.clip(pred, 0.0, 1.0))


class PredictorManager:
    """
    Central Coordinator for Traffic Prediction.
    Maintains instances of all 4 predictors and allows dynamic switching.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent / "saved_models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.predictors = {
            "sma": SMAPredictor(window=4),
            "ema": EMAPredictor(alpha=0.35, beta=0.2),
            "linear_regression": LinearRegressionPredictor(),
            "random_forest": RandomForestPredictor(),
        }
        self.active_model_key = "random_forest"
        self.evaluation_metrics: Dict[str, Dict[str, float]] = {}

        # Attempt to load pre-trained weights if present
        self.load_models()

    def set_active_model(self, model_key: str):
        if model_key in self.predictors:
            self.active_model_key = model_key

    def predict_link_utilization(
        self,
        history: List[float],
        step_idx: int = 0,
        model_key: Optional[str] = None
    ) -> float:
        """Forecast future utilization U_hat for a link."""
        key = model_key or self.active_model_key
        predictor = self.predictors.get(key, self.predictors["random_forest"])
        return predictor.predict(history, step_idx=step_idx)

    def save_models(self):
        """Serialize trained models to disk."""
        lr_path = self.models_dir / "linear_regression.joblib"
        rf_path = self.models_dir / "random_forest.joblib"
        metrics_path = self.models_dir / "evaluation_metrics.joblib"

        if self.predictors["linear_regression"].is_trained:
            joblib.dump(self.predictors["linear_regression"].model, lr_path)
        if self.predictors["random_forest"].is_trained:
            joblib.dump(self.predictors["random_forest"].model, rf_path)
        if self.evaluation_metrics:
            joblib.dump(self.evaluation_metrics, metrics_path)

    def load_models(self) -> bool:
        """Load trained weights from disk if they exist."""
        lr_path = self.models_dir / "linear_regression.joblib"
        rf_path = self.models_dir / "random_forest.joblib"
        metrics_path = self.models_dir / "evaluation_metrics.joblib"

        loaded = False
        try:
            if lr_path.exists():
                self.predictors["linear_regression"].model = joblib.load(lr_path)
                self.predictors["linear_regression"].is_trained = True
                loaded = True
            if rf_path.exists():
                self.predictors["random_forest"].model = joblib.load(rf_path)
                self.predictors["random_forest"].is_trained = True
                loaded = True
            if metrics_path.exists():
                self.evaluation_metrics = joblib.load(metrics_path)
        except Exception as e:
            print(f"Warning loading models: {e}")
        return loaded

