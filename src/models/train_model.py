import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from data.make_dataset import get_engine
from features.build_features import build_features
from models.utils import load_training_data
from models.predict_model import predict

# --------------------------
# CONFIGURATION
# --------------------------

N_GW_LAGS = 4
N_PRCP_LAGS = 4
SEASONALITY = True
PREDICTION_HORIZON = 7  # Predict next 7 days

engine, _ = get_engine()

# def train(station_ids, start_date, end_date, test_size=0):
#     '''
#     Trains a model for multiple stations using groundwater and precipitation data.
#     Performs time-based train/test split per station, then concatenates all splits.
#     Calls build_features for each station separately.
#     '''
#     gw_df, precip_df = load_training_data(station_ids, start_date, end_date)

#     # Build features per station
#     X_list, y_list, date_list, station_list = [], [], [], []
#     for station in station_ids:
#         gw_df_station = gw_df[gw_df['station'] == int(station)]
#         precip_df_station = precip_df[precip_df['station'] == int(station)]
#         X_station, y_station = build_features(gw_df_station, precip_df_station)
#         # Track dates for each feature row
#         # Reconstruct date index from gw_df_station
#         dates = gw_df_station.index[N_GW_LAGS:len(X_station) + N_GW_LAGS]
#         X_list.append(X_station)
#         y_list.append(y_station)
#         date_list.append(dates)
#         station_list.extend([int(station)] * len(X_station))

#     # Concatenate all stations
#     X = pd.concat(X_list, ignore_index=True)
#     y = np.vstack(y_list)
#     dates = np.concatenate(date_list)
#     X['date'] = dates
#     X['station'] = station_list

#     if test_size == 0:
#         print("Training multi-output XGBoost model...")
#         # Create multi-output regressor
#         base_model = xgb.XGBRegressor(n_estimators=200,
#                                       max_depth=5,
#                                       learning_rate=0.05,
#                                       subsample=0.8,
#                                       colsample_bytree=0.8,
#                                       random_state=42)
#         model = MultiOutputRegressor(base_model)
#         model.fit(X.drop(['date', 'station'], axis=1), y)
#         return model
#     else:
#         # Time-based split per station
#         X_train_list, X_test_list, y_train_list, y_test_list = [], [], [], []
#         for station in station_ids:
#             station_mask = X['station'] == int(station)
#             X_station = X[station_mask].copy()
#             y_station = y[station_mask.values]
#             # Sort by date
#             X_station = X_station.sort_values('date').reset_index(drop=True)
#             # y_station is already aligned with X_station after reset_index
#             n = len(X_station)
#             split_idx = int(n * (1 - test_size))
#             X_train_list.append(X_station.iloc[:split_idx].drop(
#                 ['station', 'date'], axis=1))
#             X_test_list.append(X_station.iloc[split_idx:].drop(
#                 ['station', 'date'], axis=1))
#             y_train_list.append(y_station[:split_idx])
#             y_test_list.append(y_station[split_idx:])
#         # Concatenate all stations
#         X_train = pd.concat(X_train_list)
#         X_test = pd.concat(X_test_list)
#         y_train = np.vstack(y_train_list)
#         y_test = np.vstack(y_test_list)

#         print("Training multi-output XGBoost model...")

#         # Create multi-output regressor
#         base_model = xgb.XGBRegressor(n_estimators=200,
#                                       max_depth=5,
#                                       learning_rate=0.05,
#                                       subsample=0.8,
#                                       colsample_bytree=0.8,
#                                       random_state=42)

#         model = MultiOutputRegressor(base_model)
#         model.fit(X_train, y_train)
#         predictions, metrics = predict(model, X_test, y_test)
#         return model, metrics, predictions, y_test

import mlflow
import mlflow.sklearn  # or mlflow.xgboost, depending on how you want to log


def train(station_ids, start_date, end_date, test_size=0):
    """
    Trains a model for multiple stations using groundwater and precipitation data.
    Tracks parameters, metrics, and model with MLflow.
    """
    gw_df, precip_df = load_training_data(station_ids, start_date, end_date)

    # Build features per station
    X_list, y_list, date_list, station_list = [], [], [], []
    for station in station_ids:
        gw_df_station = gw_df[gw_df['station'] == int(station)]
        precip_df_station = precip_df[precip_df['station'] == int(station)]
        X_station, y_station = build_features(gw_df_station, precip_df_station)
        dates = gw_df_station.index[N_GW_LAGS:len(X_station) + N_GW_LAGS]
        X_list.append(X_station)
        y_list.append(y_station)
        date_list.append(dates)
        station_list.extend([int(station)] * len(X_station))

    # Concatenate all stations
    X = pd.concat(X_list, ignore_index=True)
    y = np.vstack(y_list)
    dates = np.concatenate(date_list)
    X['date'] = dates
    X['station'] = station_list

    # --- MLflow run starts here ---
    with mlflow.start_run() as run:
        # log parameters
        mlflow.log_param("n_stations", len(station_ids))
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("model_type", "XGBRegressor+MultiOutput")

        base_model = xgb.XGBRegressor(n_estimators=200,
                                      max_depth=5,
                                      learning_rate=0.05,
                                      subsample=0.8,
                                      colsample_bytree=0.8,
                                      random_state=42)
        model = MultiOutputRegressor(base_model)

        if test_size == 0:
            print("Training multi-output XGBoost model...")
            model.fit(X.drop(['date', 'station'], axis=1), y)

            # log model artifact
            mlflow.sklearn.log_model(model, "model")
            # Register model
            result = mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/model", name="my_model")
            return model, result
        else:
            # Time-based split per station
            X_train_list, X_test_list, y_train_list, y_test_list = [], [], [], []
            for station in station_ids:
                station_mask = X['station'] == int(station)
                X_station = X[station_mask].copy()
                y_station = y[station_mask.values]
                X_station = X_station.sort_values('date').reset_index(
                    drop=True)
                n = len(X_station)
                split_idx = int(n * (1 - test_size))
                X_train_list.append(X_station.iloc[:split_idx].drop(
                    ['station', 'date'], axis=1))
                X_test_list.append(X_station.iloc[split_idx:].drop(
                    ['station', 'date'], axis=1))
                y_train_list.append(y_station[:split_idx])
                y_test_list.append(y_station[split_idx:])

            X_train = pd.concat(X_train_list)
            X_test = pd.concat(X_test_list)
            y_train = np.vstack(y_train_list)
            y_test = np.vstack(y_test_list)

            print("Training multi-output XGBoost model...")
            model.fit(X_train, y_train)

            y_pred, metrics = predict(model, X_test, y_test)

            # log metrics
            for k, v in metrics.items():
                if isinstance(v, dict):
                    for subk, subv in v.items():
                        mlflow.log_metric(f"{k}_{subk}", subv)
                else:
                    mlflow.log_metric(k, v)

            # log model artifact
            mlflow.sklearn.log_model(model, "model")
            # Register model
            result = mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/model", name="my_model")
            return model, metrics, y_pred, y_test, result


if __name__ == "__main__":
    # Example usage: train model for station 100 and 2, from 2020-01-01 to 2021-01-01, with 20% test split
    station_ids = [100]
    start_date = '2022-01-01'
    end_date = '2025-04-30'
    test_size = 0.2

    result = train(station_ids, start_date, end_date, test_size)
    print("Training complete.")
    if test_size == 0:
        model, reg_result = result
        print("Model:", model)
        print("Registration:", reg_result)
    else:
        model, metrics, predictions, y_test, reg_result = result
        print("Metrics:", metrics)
        print("Predictions shape:", predictions.shape)
        print("y_test shape:", y_test.shape)
        print("Registration:", reg_result)
