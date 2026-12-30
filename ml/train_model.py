"""
Training Pipeline for Network Traffic Prediction Models.
Uses chronological train/test split to prevent temporal data leakage.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data_preprocessing import (
    generate_synthetic_training_traces,
    generate_time_series_dataset,
    chronological_train_test_split,
)
from ml.traffic_prediction import PredictorManager
from ml.evaluate_model import compare_all_predictors_on_test_data


def train_and_evaluate_all_models(save_to_disk: bool = True) -> PredictorManager:
    """
    Generate chronological training traces, train ML regressors,
    evaluate on held-out test traces, and save models.
    """
    print("Generating simulated network traffic traces...")
    traces = generate_synthetic_training_traces(num_traces=150, steps_per_trace=90, seed=42)

    # 80/20 chronological split of traces
    split_idx = int(len(traces) * 0.8)
    train_traces = traces[:split_idx]
    test_traces = traces[split_idx:]

    print(f"Total traces: {len(traces)} (Train: {len(train_traces)}, Test: {len(test_traces)})")

    # Build feature dataset
    X_train, y_train = generate_time_series_dataset(train_traces, lookback=3)
    print(f"Training dataset shape: X={X_train.shape}, y={y_train.shape}")

    manager = PredictorManager()

    # Train Linear Regression
    print("Training Linear Regression...")
    manager.predictors["linear_regression"].fit(X_train, y_train)

    # Train Random Forest
    print("Training Random Forest Regressor...")
    manager.predictors["random_forest"].fit(X_train, y_train)

    # Evaluate all models on test traces
    print("Evaluating all models on held-out test data...")
    eval_results = compare_all_predictors_on_test_data(manager, test_traces)
    manager.evaluation_metrics = eval_results

    for key, data in eval_results.items():
        m = data["metrics"]
        print(f" -> {key.upper()}: MAE={m['mae']}, MSE={m['mse']}, RMSE={m['rmse']}, R2={m['r2']}")

    if save_to_disk:
        print("Saving trained models and metrics to ml/saved_models/...")
        manager.save_models()
        print("Models successfully saved.")

    return manager


if __name__ == "__main__":
    train_and_evaluate_all_models(save_to_disk=True)

