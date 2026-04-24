import os
import sys
import time
import numpy as np
import mlflow
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.engine import Engine
from sqlalchemy import Table, MetaData

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(current_dir))
sys.path.append(os.path.join(os.path.abspath(current_dir), '..'))

from fe.constants import get_engine
from features.build_features import build_features
from models.utils import load_training_data, load_model_from_registry

PREDICTION_HORIZON = 7  # Predict next 7 days


def predict_station(station_id,
                    model,
                    start_date,
                    end_date,
                    log_to_mlflow=False,
                    return_row_count=False):
    """
    Predicts groundwater levels for a given station and date range using a trained model.
    """
    predict_start = time.time()
    gw_df, precip_df = load_training_data([station_id], start_date, end_date)
    X, y = build_features(gw_df, precip_df)  # <-- get y if available

    # Compute GW std from recent observations for uncertainty intervals
    gw_std = None
    if not gw_df.empty:
        gw_values = gw_df["value"].dropna()
        if len(gw_values) >= 2:
            gw_std = float(gw_values.std())

    results = predict(model, X, y, gw_std=gw_std)
    prediction_duration = time.time() - predict_start

    # results is (predictions, metrics_or_None, predictions_lower, predictions_upper)
    pred_values, pred_metrics, pred_lower, pred_upper = results

    # Optionally log metrics to MLflow
    mlflow_run_id = None
    if log_to_mlflow and pred_metrics is not None:
        with mlflow.start_run(run_name=f"predict_station_{station_id}"):
            try:
                for day, m in pred_metrics.items():
                    mlflow.log_metric(f"{day}_RMSE", m["RMSE"])
                    mlflow.log_metric(f"{day}_MAE", m["MAE"])
                    mlflow.log_metric(f"{day}_R2", m["R2"])
                mlflow.log_metric("prediction_duration_seconds", prediction_duration)
                mlflow.log_metric("prediction_rows", X.shape[0])
                run = mlflow.active_run()
                if run:
                    mlflow_run_id = run.info.run_id
                mlflow.set_tag("status", "FINISHED")
            except Exception as exc:
                print(f"⚠️ MLflow prediction logging skipped: {exc}")
                try:
                    mlflow.set_tag("status", "FINISHED")
                except Exception:
                    pass

    engine, _ = get_engine()
    n_rows = len(gw_df)
    pred_df = pd.DataFrame(pred_values)
    pred_lower_df = pd.DataFrame(pred_lower)
    pred_upper_df = pd.DataFrame(pred_upper)

    pred_df['station'] = station_id
    pred_df['date'] = gw_df.index[-len(pred_df):].values

    day_cols = [f"day_{i}" for i in range(1, PREDICTION_HORIZON + 1)]
    pred_long = pred_df.melt(
        id_vars=["date", "station"],
        value_vars=day_cols,
        var_name="day",
        value_name="value",
    )
    pred_long["day"] = pred_long["day"].str.replace("day_", "").astype(int)

    # Melt lower / upper bounds with same index
    pred_lower_df['date'] = gw_df.index[-len(pred_lower_df):].values
    pred_upper_df['date'] = gw_df.index[-len(pred_upper_df):].values
    lower_long = pred_lower_df.melt(id_vars=["date"], value_vars=day_cols, var_name="day", value_name="value_lower")
    upper_long = pred_upper_df.melt(id_vars=["date"], value_vars=day_cols, var_name="day", value_name="value_upper")
    lower_long["day"] = lower_long["day"].str.replace("day_", "").astype(int)
    upper_long["day"] = upper_long["day"].str.replace("day_", "").astype(int)

    pred_long = pred_long.merge(lower_long, on=["date", "day"]).merge(upper_long, on=["date", "day"])
    pred_long["model_name"] = f"model_station_{station_id}"
    if mlflow_run_id:
        pred_long["mlflow_run_id"] = mlflow_run_id

    rows_upserted = upsert_pred_table(pred_long, 'pred_table', engine)

    if return_row_count:
        return (pred_values, pred_metrics, pred_lower, pred_upper), rows_upserted
    return (pred_values, pred_metrics, pred_lower, pred_upper)

def upsert_pred_table(df: pd.DataFrame, table_name: str, engine: Engine):
    """
    Inserts or updates prediction records in the specified database table using 
    a single, efficient bulk operation.

    Args:
        df (pandas.DataFrame): DataFrame containing the prediction data with columns 
                               'date', 'station', 'day', and 'value'.
        table_name (str): Name of the target database table.
        engine (sqlalchemy.engine.Engine): SQLAlchemy Engine object for database connection.

    Returns:
        None
    """
    # Convert the entire DataFrame into a list of dictionaries (records).
    # This format is optimized for SQLAlchemy's bulk insert/execute methods.
    keep_cols = [c for c in ['date', 'station', 'day', 'value', 'value_lower', 'value_upper', 'model_name'] if c in df.columns]
    records = df[keep_cols].to_dict('records')

    try:
        # 1. Reflect the target table metadata
        metadata = MetaData()
        table = Table(table_name, metadata, autoload_with=engine)

        # 2. Define the base INSERT statement
        insert_stmt = insert(table)

        # 3. Define the ON DUPLICATE KEY UPDATE clause — update value + CI cols
        update_dict = {"value": insert_stmt.inserted.value}
        for ci_col in ("value_lower", "value_upper", "model_name"):
            if ci_col in keep_cols:
                update_dict[ci_col] = getattr(insert_stmt.inserted, ci_col)
        upsert_stmt = insert_stmt.on_duplicate_key_update(**update_dict)

        # 4. Execute the statement in a single transaction
        # The 'with engine.begin() as conn:' block:
        # - Starts a transaction.
        # - Ensures the connection is released back to the pool afterward.
        # - Automatically commits on success or rolls back on failure.
        with engine.begin() as conn:
            # By passing the 'records' list as the second argument, 
            # SQLAlchemy performs a single bulk execution (executemany).
            conn.execute(upsert_stmt, records)
        
        # Success message
        print(f"✅ Bulk upsert complete: {len(records)} records processed for table '{table_name}'.")
        return len(records)

    except Exception as e:
        # Error message
        print(f"❌ Bulk upsert failed for table '{table_name}': {e}")
        return 0


def predict(model, X, y=None, gw_std=None):
    """
    Generates multi-output predictions with uncertainty intervals.
    If true values are provided, computes evaluation metrics.
    Confidence intervals use residual-based uncertainty: CI half-width = z * gw_std * sqrt(day).
    gw_std: std of recent groundwater observations (used for CI). If None, uses residuals when y provided.
    """
    y_pred = model.predict(X)

    predictions = {}
    predictions_lower = {}
    predictions_upper = {}
    metrics = {}
    residual_stds = {}

    print("\n" + "=" * 50)
    print("MULTI-OUTPUT PREDICTION RESULTS")
    print("=" * 50)

    Z_90 = 1.645  # 90% confidence interval

    for day in range(PREDICTION_HORIZON):
        day_key = f"day_{day+1}"
        y_pred_day = y_pred[:, day]
        predictions[day_key] = y_pred_day

        if y is not None:
            y_day = y[:, day]
            residuals = y_day - y_pred_day
            rmse = np.sqrt(mean_squared_error(y_day, y_pred_day))
            mae = mean_absolute_error(y_day, y_pred_day)
            r2 = r2_score(y_day, y_pred_day)
            metrics[day_key] = {"RMSE": rmse, "MAE": mae, "R2": r2}
            residual_stds[day_key] = float(np.std(residuals))
            print(f"{day_key:>8}: RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.3f}")

        # CI half-width: grows with horizon and scales with GW variability
        if gw_std is not None:
            ci_half = Z_90 * gw_std * np.sqrt(day + 1)
        elif day_key in residual_stds:
            ci_half = Z_90 * residual_stds[day_key]
        else:
            # Fallback: 5% of predicted value, min 0.05 m
            ci_half = np.maximum(np.abs(y_pred_day) * 0.05, 0.05)

        predictions_lower[day_key] = y_pred_day - ci_half
        predictions_upper[day_key] = y_pred_day + ci_half

    if y is not None:
        return predictions, metrics, predictions_lower, predictions_upper
    else:
        return predictions, None, predictions_lower, predictions_upper


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: python  -m models.predict_model <station_id> <start_date> <end_date>"
        )
        print(
            "Example: python -m models.predict_model 100 2025-01-01 2025-04-30"
        )
        sys.exit(1)

    # Parse command line arguments
    station_id = int(sys.argv[1])
    start_date = sys.argv[2]
    end_date = sys.argv[3]
    print(
        f"Predicting with station_id: {station_id}, start_date: {start_date}, end_date: {end_date}"
    )
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    # print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
    model = load_model_from_registry(f"model_station_{station_id}")
    # model = load_model_from_local_path(
    #     model_dir="./mlruns/models/my_model/version-1")
    #preds, metrics =
    predict_station(station_id=station_id,
                    model=model,
                    start_date=start_date,
                    end_date=end_date,
                    log_to_mlflow=True)
    print("Prediction complete.")
