import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from datetime import timedelta
import matplotlib.pyplot as plt
import os
from sqlalchemy import create_engine, text
from data.make_dataset import get_engine

# from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, DATABASE_URL

# --------------------------
# CONFIGURATION
# --------------------------

N_GW_LAGS = 4
N_PRCP_LAGS = 4
SEASONALITY = True
PREDICTION_HORIZON = 7  # Predict next 7 days

# --------------------------
# DATABASE CONNECTION
# --------------------------

# DATABASE_URL = f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"
# engine = create_engine(DATABASE_URL, pool_pre_ping=True)
# try:
#     with engine.connect() as conn:
#         result = conn.execute(text("SELECT 1"))
#         print("✅ Connected to MySQL, test query result:", result.scalar())
# except Exception as e:
#     print("❌ Connection failed:", e)
# print(engine)

engine, _ = get_engine()

#--------------------------------------------------------------------------#


def predict_station(station_id, model, start_date, end_date):
    """
    Predicts groundwater levels for a given station and date range using a trained model.

    Parameters
    ----------
    station_id : str
        Identifier for the groundwater station.
    model : object
        Trained machine learning model with a `predict` method.
    start_date : str
        Start date for prediction in 'YYYY-MM-DD' format.
    end_date : str
        End date for prediction in 'YYYY-MM-DD' format.

    Returns
    -------
    predictions : dict
        Dictionary of predictions for each day in the prediction horizon, e.g. {'day_1': ..., 'day_2': ..., ...}.
    metrics : dict
        Dictionary of evaluation metrics (RMSE, MAE, R2) for each day if true values are available.
    """
    gw_df, precip_df = load_training_data([station_id], start_date, end_date)
    X, _ = build_features(gw_df, precip_df)
    predictions = prediction(model, X)
    return predictions


def train_station(station_ids, start_date, end_date, test_size=0):
    '''
    Trains a model for multiple stations using groundwater and precipitation data.
    Parameters
    ----------
    station_ids : list of str or int
        List of station identifiers.
    start_date : str or datetime
        Training start date.
    end_date : str or datetime
        Training end date.
    test_size : float, optional
        Test split ratio (default 0).
    Returns
    -------
    model : object
        Trained model.
    metrics : dict, optional
        Evaluation metrics if test_size > 0.
    '''
    gw_df, precip_df = load_training_data(station_ids, start_date, end_date)
    X, y = build_features(gw_df, precip_df)
    model, X_test, y_test = training(X, y, test_size)

    if test_size == 0:
        return model
    else:
        _, metrics = prediction(model, X_test, y_test)
        return model, metrics


#------------------------------------------------------------------------#


def training(X, y, test_size=0.2):
    """
    Splits the input features and targets into training and test sets, trains a multi-output XGBoost regressor, and returns the trained model along with test data.
    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix.
        y (pd.DataFrame or np.ndarray): Target matrix for multi-output regression.
        test_size (float, optional): Proportion of data to use for testing. Default is 0.2.
    Returns:
        model (MultiOutputRegressor): Trained multi-output XGBoost regressor.
        X_test (pd.DataFrame or np.ndarray): Test feature matrix.
        y_test (pd.DataFrame or np.ndarray): Test target matrix.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        # shuffle=False  # no shuffle for time series!
    )

    print("Training multi-output XGBoost model...")

    # Create multi-output regressor
    base_model = xgb.XGBRegressor(n_estimators=200,
                                  max_depth=5,
                                  learning_rate=0.05,
                                  subsample=0.8,
                                  colsample_bytree=0.8,
                                  random_state=42)

    model = MultiOutputRegressor(base_model)
    model.fit(X_train, y_train)
    return model, X_test, y_test


def get_precip_coords_for_station(station_id):
    """
    Returns the closest precipitation grid coordinates (latitude, longitude) for a given station.
    """
    station_row = pd.read_sql(
        f"SELECT lat, lon FROM stations_meta WHERE ID = '{station_id}'",
        engine)
    lat = station_row['lat'].iloc[0]
    lon = station_row['lon'].iloc[0]

    precip_grid = pd.read_sql("SELECT lat, lon FROM precip_table", engine)
    # Find the closest lat/lon combination from the SQL table
    dist = np.sqrt((precip_grid['lat'] - lat)**2 +
                   (precip_grid['lon'] - lon)**2)
    min_idx = dist.idxmin()
    closest_lat = precip_grid.loc[min_idx, 'lat']
    closest_lon = precip_grid.loc[min_idx, 'lon']
    return closest_lat, closest_lon


def load_training_data(station_ids, start_date, end_date):
    """
    Loads groundwater level and precipitation data for multiple stations and date range.
    Ensures columns have correct formats: value and precipitation as float, station as int.
    Parameters
    ----------
    station_ids : list of str or int
        List of identifiers for the groundwater stations.
    start_date : str or datetime-like
        Start date (inclusive) for data retrieval in 'YYYY-MM-DD' format.
    end_date : str or datetime-like
        End date (inclusive) for data retrieval in 'YYYY-MM-DD' format.
    Returns
    -------
    gw_df : pandas.DataFrame
        DataFrame containing groundwater levels indexed by date with station column.
    precip_df : pandas.DataFrame
        DataFrame containing precipitation values indexed by date with station column.
    """
    all_gw_data = []
    all_precip_data = []

    for station_id in station_ids:
        # Load Groundwater levels for this station
        gw_df = pd.read_sql(
            f"SELECT date, value FROM gw_table WHERE station = '{station_id}' AND date BETWEEN '{start_date}' AND '{end_date}'",
            engine,
            parse_dates=['date'])
        gw_df.set_index('date', inplace=True)
        gw_df['value'] = gw_df['value'].astype(float)
        gw_df['station'] = int(station_id)

        # Load precipitation for this station
        lat, lon = get_precip_coords_for_station(station_id)
        precip_df = pd.read_sql(
            f"SELECT date, precipitation FROM precip_table WHERE ABS(lat - '{lat}') < 0.0001 AND ABS(lon - '{lon}') < 0.0001  AND date BETWEEN '{start_date}' AND '{end_date}'",
            engine,
            parse_dates=['date'])
        precip_df.set_index('date', inplace=True)
        precip_df['precipitation'] = precip_df['precipitation'].astype(float)
        precip_df['station'] = int(station_id)

        # Get intersection of dates in both DataFrames for this station
        common_dates = gw_df.index.intersection(precip_df.index)
        gw_df = gw_df.loc[common_dates]
        precip_df = precip_df.loc[common_dates]

        all_gw_data.append(gw_df)
        all_precip_data.append(precip_df)

    # Concatenate all station data
    combined_gw_df = pd.concat(all_gw_data)
    combined_precip_df = pd.concat(all_precip_data)

    return combined_gw_df, combined_precip_df


def build_features(gw_df, precip_df):
    """
    Builds a supervised learning dataset for multi-output prediction of groundwater levels from multiple stations.
    This function constructs feature and target arrays for time series prediction using groundwater and precipitation data.
    Features include lagged groundwater values, rolling precipitation sums, and optional date-based features.
    Targets are groundwater levels for the next `PREDICTION_HORIZON` days.
    Args:
        gw_df (pd.DataFrame): DataFrame containing groundwater level time series, indexed by date with station column.
        precip_df (pd.DataFrame): DataFrame containing precipitation time series, indexed by date with station column.
    Returns:
        X (pd.DataFrame): Feature matrix with columns for groundwater lags, rolling precipitation sums, and month (if seasonality enabled).
        y (np.ndarray): Target matrix of shape (n_samples, PREDICTION_HORIZON), containing future groundwater levels.
    Notes:
        - Requires global variables: N_GW_LAGS, PREDICTION_HORIZON, SEASONALITY, pd, np..
        - Handles missing data by skipping rows with incomplete features or targets.
        - Processes each station separately then concatenates the results.
        - Prints the shape of the resulting feature and target datasets.
    """
    all_feature_rows = []
    all_target_rows = []

    # Process each station separately
    for station in gw_df['station'].unique():
        station_gw = gw_df[gw_df['station'] == station].drop('station', axis=1)
        station_precip = precip_df[precip_df['station'] == station].drop(
            'station', axis=1)

        feature_rows = []
        target_rows = []

        # Create rolling sums for this station
        precip_rolled_14 = station_precip.rolling(window=14).sum()
        precip_rolled_30 = station_precip.rolling(window=30).sum()

        for t in range(N_GW_LAGS, len(station_gw) - PREDICTION_HORIZON):

            date = station_gw.index[t]

            # Fetch rolling sums
            try:
                prcp_sum_14 = precip_rolled_14.loc[precip_rolled_14.index.date
                                                   == date.date()].values[0]
                prcp_sum_30 = precip_rolled_30.loc[precip_rolled_30.index.date
                                                   == date.date()].values[0]
            except (KeyError, IndexError):
                continue  # skip if data is missing

            # Groundwater lags
            gw_window = station_gw.iloc[t - N_GW_LAGS:t].values

            # Date-based features
            row = list(gw_window) + [prcp_sum_14, prcp_sum_30]
            if SEASONALITY:
                row += [
                    date.month,
                ]

            # Create target vector for next 7 days
            target_vector = []
            valid_targets = True

            for day in range(1, PREDICTION_HORIZON + 1):
                if t + day < len(station_gw):
                    target_val = station_gw.iloc[t + day].values[0]
                    if pd.notnull(
                            target_val):  # Check if target_val is a number
                        target_vector.append(target_val)
                    else:
                        valid_targets = False
                        break
                else:
                    valid_targets = False
                    break

            if valid_targets and len(target_vector) == PREDICTION_HORIZON:
                feature_rows.append(row)
                target_rows.append(target_vector)

        # Add this station's data to the combined dataset
        all_feature_rows.extend(feature_rows)
        all_target_rows.extend(target_rows)

    # --------------------------
    # TO DATAFRAME AND ARRAYS
    # --------------------------

    X = pd.DataFrame(all_feature_rows)
    X = X.apply(pd.to_numeric, errors='coerce')
    y = np.array(all_target_rows)  # Shape: (n_samples, 7)

    # Optional: name columns
    X.columns = ([f'gw_lag_{i}' for i in reversed(range(1, N_GW_LAGS + 1))] +
                 ['prcp_sum_14', 'prcp_sum_30'] + ['month'])

    print(f"Multi-station dataset shape: X={X.shape}, y={y.shape}")
    return X, y


def prediction(model, X, y=None):
    """
    Generates multi-output predictions for a station using the provided model and input features.
    For each day in the prediction horizon, predicts the target values and, if true values are provided,
    computes evaluation metrics (RMSE, MAE, R2) for each day.
    Args:
        model: Trained machine learning model with a `predict` method.
        X (array-like): Input features for prediction.
        y (array-like, optional): True target values for evaluation. Default is None.
    Returns:
        dict: Dictionary of predictions for each day in the format {'day_1': ..., 'day_2': ..., ...}.
        dict (optional): If `y` is provided, also returns a dictionary of metrics for each day in the format
            {'day_1': {'RMSE': ..., 'MAE': ..., 'R2': ...}, ...}.
    """
    y_pred = model.predict(X)

    predictions = {}
    metrics = {}

    print("\n" + "=" * 50)
    print("MULTI-OUTPUT PREDICTION RESULTS")
    print("=" * 50)

    for day in range(PREDICTION_HORIZON):
        day_key = f'day_{day+1}'
        y_pred_day = y_pred[:, day]
        predictions[day_key] = y_pred_day

        if y is not None:
            y_day = y[:, day]
            rmse = np.sqrt(mean_squared_error(y_day, y_pred_day))
            mae = mean_absolute_error(y_day, y_pred_day)
            r2 = r2_score(y_day, y_pred_day)
            metrics[day_key] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
            print(f"{day_key:>8}: RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.3f}")

    if y is not None:
        return predictions, metrics
    else:
        return predictions
