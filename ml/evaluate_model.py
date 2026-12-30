"""
Evaluation metrics and validation tools for traffic prediction.
Computes MAE, MSE, RMSE, R² Score with chronological train/test separation.
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard regression metrics:
    - MAE: Mean Absolute Error
    - MSE: Mean Squared Error
    - RMSE: Root Mean Squared Error
    - R2: Coefficient of Determination
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        return {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "r2": 0.0}

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))

    # Guard against negative R2 on constant or pathological test sets
    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = 0.0

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def compare_all_predictors_on_test_data(
    predictor_manager,
    test_traces: List[List[float]]
) -> Dict[str, Any]:
    """
    Run chronological test evaluation across all 4 predictors:
    SMA, EMA, Linear Regression, Random Forest.
    Returns comparison metrics and sample series for visualization.
    """
    results = {}
    actual_all = []
    preds_all = {
        "sma": [],
        "ema": [],
        "linear_regression": [],
        "random_forest": []
    }

    # Iterate through test traces chronologically
    for trace in test_traces:
        if len(trace) < 10:
            continue
        for t in range(5, len(trace)):
            history_slice = trace[:t]
            y_actual = trace[t]
            actual_all.append(y_actual)

            for key in preds_all.keys():
                pred = predictor_manager.predict_link_utilization(
                    history_slice, step_idx=t, model_key=key
                )
                preds_all[key].append(pred)

    y_actual_arr = np.array(actual_all, dtype=np.float32)

    for key, p_list in preds_all.items():
        y_pred_arr = np.array(p_list, dtype=np.float32)
        metrics = evaluate_predictions(y_actual_arr, y_pred_arr)
        results[key] = {
            "metrics": metrics,
            # Provide sample window for charting
            "sample_actual": [round(float(v), 3) for v in actual_all[:60]],
            "sample_predicted": [round(float(v), 3) for v in p_list[:60]]
        }

    return results

