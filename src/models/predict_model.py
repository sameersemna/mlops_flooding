import numpy as np
import mlflow
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from features.build_features import build_features
from models.utils import load_training_data, load_model_from_registry
from data.make_dataset import get_engine

PREDICTION_HORIZON = 7  # Predict next 7 days


def predict_station(station_id,
                    model,
                    start_date,
                    end_date,
                    log_to_mlflow=False):
    """
    Predicts groundwater levels for a given station and date range using a trained model.
    """
    gw_df, precip_df = load_training_data([station_id], start_date, end_date)
    X, y = build_features(gw_df, precip_df)  # <-- get y if available
    results = predict(model, X, y)

    # Optionally log metrics to MLflow
    if log_to_mlflow and y is not None:
        with mlflow.start_run(run_name=f"predict_station_{station_id}"):
            for day, m in results[1].items():
                mlflow.log_metric(f"{day}_RMSE", m["RMSE"])
                mlflow.log_metric(f"{day}_MAE", m["MAE"])
                mlflow.log_metric(f"{day}_R2", m["R2"])
    engine, _ = get_engine()
    pred_table = pd.DataFrame(results[0])
    pred_table.to_sql('pred_table', engine, if_exists='replace', index=False)
    return results


def predict(model, X, y=None):
    """
    Generates multi-output predictions for a station using the provided model and input features.
    If true values are provided, computes evaluation metrics.
    """
    y_pred = model.predict(X)

    predictions = {}
    metrics = {}

    print("\n" + "=" * 50)
    print("MULTI-OUTPUT PREDICTION RESULTS")
    print("=" * 50)

    for day in range(PREDICTION_HORIZON):
        day_key = f"day_{day+1}"
        y_pred_day = y_pred[:, day]
        predictions[day_key] = y_pred_day

        if y is not None:
            y_day = y[:, day]
            rmse = np.sqrt(mean_squared_error(y_day, y_pred_day))
            mae = mean_absolute_error(y_day, y_pred_day)
            r2 = r2_score(y_day, y_pred_day)
            metrics[day_key] = {"RMSE": rmse, "MAE": mae, "R2": r2}
            print(f"{day_key:>8}: RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.3f}")

    if y is not None:
        return predictions, metrics
    else:
        return predictions


# if __name__ == "__main__":
#     # Example: load the production model and run inference
#     model = load_model_from_registry("GroundwaterModel", stage="Production")
#     preds, metrics = predict_station(station_id="100",
#                                      model=model,
#                                      start_date="2024-01-01",
#                                      end_date="2024-04-30",
#                                      log_to_mlflow=True)
