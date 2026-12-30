"""
Unit tests for Machine Learning Traffic Prediction Module.
"""

import pytest
import numpy as np
from ml.data_preprocessing import (
    extract_features_from_history,
    generate_synthetic_training_traces,
    generate_time_series_dataset,
    chronological_train_test_split,
)
from ml.traffic_prediction import (
    SMAPredictor,
    EMAPredictor,
    LinearRegressionPredictor,
    RandomForestPredictor,
    PredictorManager,
)
from ml.evaluate_model import evaluate_predictions


def test_feature_extraction():
    history = [0.1, 0.2, 0.3, 0.5, 0.7]
    feats = extract_features_from_history(history, step_idx=10)
    assert feats.shape == (1, 8)
    assert feats[0, 0] == pytest.approx(0.7, 0.01)  # U_t
    assert feats[0, 1] == pytest.approx(0.5, 0.01)  # U_lag1


def test_chronological_split():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    X_train, X_test, y_train, y_test = chronological_train_test_split(X, y, train_ratio=0.8)

    assert len(X_train) == 80
    assert len(X_test) == 20
    # Strict temporal ordering: max train index must be strictly less than min test index
    assert np.max(y_train) < np.min(y_test)


def test_predictors_inference():
    history = [0.2, 0.25, 0.3, 0.35, 0.4]

    sma = SMAPredictor(window=3)
    p_sma = sma.predict(history)
    assert 0.0 <= p_sma <= 1.0
    assert p_sma == pytest.approx(np.mean([0.3, 0.35, 0.4]), 0.01)

    ema = EMAPredictor()
    p_ema = ema.predict(history)
    assert 0.0 <= p_ema <= 1.0


def test_evaluate_predictions():
    y_true = np.array([0.5, 0.6, 0.7, 0.8])
    y_pred = np.array([0.48, 0.62, 0.69, 0.81])

    metrics = evaluate_predictions(y_true, y_pred)
    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics
    assert metrics["mae"] < 0.05
    assert metrics["r2"] > 0.90


def test_predictor_manager():
    manager = PredictorManager()
    history = [0.1, 0.2, 0.3, 0.4, 0.5]
    pred = manager.predict_link_utilization(history)
    assert 0.0 <= pred <= 1.0

