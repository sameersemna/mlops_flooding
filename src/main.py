import io
import os
import functools
import time as _time
import pandas as pd
import mysql.connector
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import datetime
from fastapi import Body
import numpy as np  # Add this import at the top

from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, DB_PORT, RESPONSE, DATE_START, DATE_END, SQL_TABLE_LIMIT_DEFAULT, \
MODEL_NAME,MLFLOW_TRACKING_URI
from data.make_dataset import fetch_wasserportal, update_precip, update_wasserportal, update_stations

import mlflow
from mlflow.tracking import MlflowClient
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import requests
import json
from typing import List, Dict, Optional

import logging
from prometheus_fastapi_instrumentator import Instrumentator

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

# FastAPI App initialization
app = FastAPI()
logger = logging.getLogger("fastapi_app")
logger.setLevel(logging.INFO)

# --- Initialize Prometheus Instrumentator ---
# This automatically adds a /metrics endpoint and middleware to track requests.
Instrumentator().instrument(app).expose(app)


def get_db_connection():
    """Establishes and returns a database connection."""
    return mysql.connector.connect(host=DB_HOST,
                                   user=DB_USER,
                                   password=DB_PASSWORD,
                                   database=DB_NAME,
                                   port=DB_PORT)


def init_db():
    """Initializes the database by creating the databases if they don't exist."""
    db_name = os.getenv("DB_NAME", "mlops_database")
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name};")
        cursor.execute("CREATE DATABASE IF NOT EXISTS mlflow_db;")

        # Use the configured database
        cursor.execute(f"USE {db_name};")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pred_table (
                date DATE NOT NULL,
                station VARCHAR(50) NOT NULL,
                day INT,
                value FLOAT,
                value_lower FLOAT,
                value_upper FLOAT,
                model_name VARCHAR(100),
                mlflow_run_id VARCHAR(100),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (date, station, day)
            );
        """)

        # Add new columns to pred_table if they don't exist (migration)
        for col_def in [
            ("value_lower", "FLOAT"),
            ("value_upper", "FLOAT"),
            ("model_name", "VARCHAR(100)"),
            ("mlflow_run_id", "VARCHAR(100)"),
            ("created_at", "DATETIME DEFAULT CURRENT_TIMESTAMP"),
        ]:
            try:
                cursor.execute(
                    f"ALTER TABLE pred_table ADD COLUMN {col_def[0]} {col_def[1]};"
                )
            except Exception:
                pass  # Column already exists

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS batch_runs (
                batch_id INT AUTO_INCREMENT PRIMARY KEY,
                start_time DATETIME NOT NULL,
                end_time DATETIME,
                status VARCHAR(20) NOT NULL DEFAULT 'running',
                num_stations INT,
                num_succeeded INT DEFAULT 0,
                num_failed INT DEFAULT 0,
                num_skipped INT DEFAULT 0,
                total_rows_upserted INT DEFAULT 0,
                start_date VARCHAR(20),
                end_date VARCHAR(20),
                summary_json TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_events (
                id INT AUTO_INCREMENT PRIMARY KEY,
                event_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                event_type VARCHAR(50) NOT NULL,
                station_id INT,
                batch_id INT,
                message TEXT,
                severity VARCHAR(20) DEFAULT 'info'
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                pref_id INT AUTO_INCREMENT PRIMARY KEY,
                user_key VARCHAR(100) NOT NULL UNIQUE,
                selected_stations TEXT,
                start_date VARCHAR(20),
                end_date VARCHAR(20),
                favorite_stations TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            );
        """)

        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Error initializing database: {e}")


@app.on_event("startup")
def on_startup():
    """Runs database initialization on application startup."""
    init_db()


# ---------------------------------------------------------------------------
# Performance profiling decorator
# ---------------------------------------------------------------------------
_SLOW_ENDPOINT_THRESHOLD_S = float(os.environ.get("SLOW_ENDPOINT_THRESHOLD_S", "2.0"))


def timed_endpoint(fn):
    """Decorator that measures endpoint execution time and logs slow calls to monitoring_events."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = _time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed = _time.perf_counter() - t0
        logger.info("Endpoint %s completed in %.3fs", fn.__name__, elapsed)
        if elapsed >= _SLOW_ENDPOINT_THRESHOLD_S:
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO monitoring_events (event_type, message, severity) VALUES (%s, %s, %s)",
                    (
                        "slow_endpoint",
                        f"{fn.__name__} took {elapsed:.3f}s (threshold {_SLOW_ENDPOINT_THRESHOLD_S}s)",
                        "warning",
                    ),
                )
                conn.commit()
                cursor.close()
                conn.close()
            except Exception as _e:
                logger.debug("Could not log slow endpoint to DB: %s", _e)
        return result
    return wrapper


@app.get("/")
def read_root():
    now = datetime.datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    return {"message": "FastAPI backend is running", "timestamp": timestamp}


@app.get("/update_db")
def update_db(STATION_ID=100):
    """Fetches Data from API and updates DB."""
    try:
        fetched_wasserportal = None
        fetched_wasserportal = fetch_wasserportal()
        updated_wasserportal = update_wasserportal(
            fetched_wasserportal['file'],
            STATION_ID) if fetched_wasserportal is not None else None
        STATIONS_PATH = '../data/wasserportal/stations_groundwater.csv'
        updated_stations = update_stations(STATIONS_PATH)
        PRECIP_ZARR_PATH = '../data/dwd/processed/radolan_berlin_' + DATE_START + '_' + DATE_END + '.zarr'
        updated_precip = update_precip(PRECIP_ZARR_PATH) if os.path.exists(
            PRECIP_ZARR_PATH) else None

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "fetched_wasserportal": fetched_wasserportal,
            "updated_wasserportal": updated_wasserportal,
            "updated_precip": updated_precip,
            "file_precip": PRECIP_ZARR_PATH,
            "file_precip_exists": os.path.exists(PRECIP_ZARR_PATH),
            "updated_stations": updated_stations,
            "updated": True,
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}


@app.get("/show_table")
def show_table(table='posts', limit=SQL_TABLE_LIMIT_DEFAULT):
    """Retrieves full table from the database."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(f"SELECT * FROM {table} LIMIT {limit}")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        return rows
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """Receives a CSV file, processes it, and inserts data into the database."""
    try:
        # Read the uploaded file into a BytesIO buffer
        contents = await file.read()
        file_buffer = io.BytesIO(contents)

        # Read the CSV file using pandas
        df = pd.read_csv(file_buffer)

        conn = get_db_connection()
        cursor = conn.cursor()

        # Clear existing data, added by Adili
        cursor.execute("TRUNCATE TABLE posts")

        # Prepare the SQL query for inserting data
        sql = "INSERT INTO posts (title, content, author) VALUES (%s, %s, %s)"

        # Iterate over DataFrame rows and insert into database
        for index, row in df.iterrows():
            values = (row['title'], row['content'], row['author'])
            cursor.execute(sql, values)

        conn.commit()
        cursor.close()
        conn.close()

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

        return {"message": RESPONSE['csv']['success'], "timestamp": timestamp}

    except Exception as e:
        return {"error": f"An error occurred: {e}"}


# -------------------
# MLflow configuration
# -------------------

# MLFLOW_TRACKING_URI = "http://backend:5000"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

experiment_name = "backend_experiment3"


def setup_experiment(exp_name=experiment_name):
    experiment = mlflow.get_experiment_by_name(exp_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(exp_name)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(exp_name)
    return experiment_id


@app.get("/train9")
def train_model9():

    experiment_id = setup_experiment()
    print(f"Using experiment_id={experiment_id} for {experiment_name}")

    X = np.array([[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Define model name
    name_prefix = "LogReg_model"
    # Generate intuitive run name: modelname_YYYYMMDD_HHMMSS
    run_name = f"{name_prefix}_{datetime.datetime.now():%Y%m%d_%H%M%S}"

    with mlflow.start_run(run_name=run_name,
                          experiment_id=experiment_id) as run:
        # Log model to MLflow server
        mlflow.sklearn.log_model(sk_model=model,
                                 name="logreg_model",
                                 registered_model_name=MODEL_NAME)

        # Log metrics
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", acc)

        artifact_uri = mlflow.get_artifact_uri()
        print(f"Run ID: {run.info.run_id}")
        print(f"Artifact URI: {artifact_uri}")
        return {
            "run_id": run.info.run_id,
            "accuracy": acc,
            "artifact_uri": artifact_uri
        }


class TrainRequest(BaseModel):
    station_ids: list[int]
    start_date: str
    end_date: str
    test_size: float = 0.2
    model_type: str = "xgboost"  # "xgboost" or "ensemble"


class PredictRequest(BaseModel):
    station_id: int
    start_date: str
    end_date: str


def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    return obj


@app.post("/train")
@timed_endpoint
def train_endpoint(req: TrainRequest):
    """
    Trains a model for given stations and date range.
    Supports model_type='xgboost' (default) or model_type='ensemble'.
    """
    try:
        if req.model_type == "ensemble":
            from models.train_model import train_ensemble
            result = train_ensemble(req.station_ids, req.start_date, req.end_date, req.test_size)
        else:
            from models.train_model import train
            result = train(req.station_ids, req.start_date, req.end_date, req.test_size)

        if req.test_size == 0:
            return {"message": "Training complete", "model_type": req.model_type, "registration": "Successful"}
        else:
            model, metrics, predictions, y_test = result
            return {
                "message": "Training complete",
                "model_type": req.model_type,
                "metrics": metrics,
                "registration": "Successful",
            }
    except Exception as e:
        return {"error": f"An error occurred during training: {e}"}


@app.get("/predict")
@timed_endpoint
def predict_endpoint(station_id: int, start_date: str, end_date: str):
    """
    Predicts groundwater levels for a given station and date range.
    """
    try:        
        from models.predict_model import predict_station
        from models.utils import load_model_from_registry
        model = load_model_from_registry(f"model_station_{station_id}")
        results = predict_station(station_id, model, start_date, end_date)
        if results is None:
            return {"error": "No prediction results returned."}
        if isinstance(results, tuple):
            predictions = results[0]
            metrics = results[1] if len(results) > 1 else None
            lower = results[2] if len(results) > 2 else None
            upper = results[3] if len(results) > 3 else None
            predictions = to_serializable(predictions)
            metrics = to_serializable(metrics)
            lower = to_serializable(lower)
            upper = to_serializable(upper)
            return {
                "predictions": predictions,
                "metrics": metrics,
                "predictions_lower": lower,
                "predictions_upper": upper,
            }
        else:
            predictions = to_serializable(results)
            return {"predictions": predictions}
    except Exception as e:
        return {"error": f"An error occurred during prediction: {e}"}




# numy type --> Python type
def df_to_json_safe(df: pd.DataFrame) -> list:
    """
    Convert a pandas DataFrame to a JSON-serializable list of dicts
    suitable for FastAPI responses.

    Faster column-wise conversion:
      - numpy integers -> Python int
      - numpy floats   -> Python float
      - datetime       -> ISO string
      - strings/booleans remain unchanged
    """
    return json.loads(df.to_json(orient="records", date_format="iso"))

from data.make_dataset import get_engine

@app.get("/load_station_meta")
def load_station_meta_from_db():
    engine, _ = get_engine()
    try:
        stations_df = pd.read_sql("SELECT * FROM stations_meta",engine) # numpy type
        return df_to_json_safe(stations_df)
    except Exception as e:
        print(f"Error loading stations_meta: {e}")



class DateRange(BaseModel):
    start_date: str
    end_date: str

class UploadPayload(BaseModel):
    points: List[Dict] = []       # each point can be a dict with lat/lon/ID etc.
    date_range: DateRange


@app.post("/fetch_predictions")
@timed_endpoint
def fetch_predictions_from_db(payload: UploadPayload):
    """
    Fetch actual model predictions from pred_table for the given points and date range,
    plus groundwater observation history for context.
    """
    start_date = payload.date_range.start_date
    end_date = payload.date_range.end_date
    points = payload.points

    engine, _ = get_engine()
    try:
        station_ids = [p.get("Closest Station ID") or p.get("id") for p in points if p]
        station_ids = [int(s) for s in station_ids if s is not None]

        if station_ids:
            ids_csv = ",".join(str(s) for s in station_ids)
            predictions_df = pd.read_sql(
                f"SELECT date, station, day, value, value_lower, value_upper, model_name "
                f"FROM pred_table "
                f"WHERE station IN ({ids_csv}) AND date BETWEEN '{start_date}' AND '{end_date}' "
                f"ORDER BY station, date, day",
                engine,
            )
            history_df = pd.read_sql(
                f"SELECT date, station, value FROM gw_table "
                f"WHERE station IN ({ids_csv}) AND date BETWEEN '{start_date}' AND '{end_date}' "
                f"ORDER BY station, date",
                engine,
            )
        else:
            predictions_df = pd.DataFrame(columns=["date", "station", "day", "value", "value_lower", "value_upper", "model_name"])
            history_df = pd.DataFrame(columns=["date", "station", "value"])

        return {
            "predictions": df_to_json_safe(predictions_df),
            "history": df_to_json_safe(history_df),
        }
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Error fetching predictions: {e}")


@app.get("/models")
def list_models():
    """List available trained models from MLflow registry."""
    try:
        client = MlflowClient()
        registered = client.search_registered_models()
        result = []
        for rm in registered:
            latest = rm.latest_versions
            result.append({
                "name": rm.name,
                "versions": [
                    {
                        "version": v.version,
                        "stage": v.current_stage,
                        "run_id": v.run_id,
                        "status": v.status,
                    }
                    for v in latest
                ],
            })
        return {"models": result, "count": len(result)}
    except Exception as e:
        return {"models": [], "error": str(e)}


@app.get("/batch_status")
def get_batch_status(limit: int = 10):
    """Return recent batch run summaries from the database."""
    engine, _ = get_engine()
    try:
        df = pd.read_sql(
            f"SELECT * FROM batch_runs ORDER BY start_time DESC LIMIT {int(limit)}",
            engine,
        )
        return {"batch_runs": df_to_json_safe(df)}
    except Exception as e:
        return {"batch_runs": [], "error": str(e)}


@app.get("/risk_assessment")
def risk_assessment(
    station_id: int,
    prediction_date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    """
    Compute flood risk level for a station based on predicted GW vs station height.
    Returns: risk_level (low/medium/high/critical), predicted_value, station_height, margin_m.
    """
    engine, _ = get_engine()
    try:
        meta = pd.read_sql(
            f"SELECT height FROM stations_meta WHERE ID = {int(station_id)}", engine
        )
        if meta.empty:
            return {"error": "Station not found"}
        station_height = float(meta.iloc[0]["height"])

        # Backward-compatible query modes:
        # 1) prediction_date=<yyyy-mm-dd> (legacy)
        # 2) start_date/end_date window (frontend integration)
        if prediction_date:
            pred = pd.read_sql(
                f"SELECT value, date FROM pred_table WHERE station = {int(station_id)} "
                f"AND date = '{prediction_date}' ORDER BY day DESC LIMIT 1",
                engine,
            )
        elif start_date and end_date:
            pred = pd.read_sql(
                f"SELECT value, date FROM pred_table WHERE station = {int(station_id)} "
                f"AND date BETWEEN '{start_date}' AND '{end_date}' "
                f"ORDER BY date DESC, day DESC LIMIT 1",
                engine,
            )
            prediction_date = end_date
        else:
            return {
                "error": "Provide either prediction_date or start_date and end_date"
            }

        if pred.empty:
            return {"error": "No predictions for this station/date"}
        predicted_value = float(pred.iloc[0]["value"])
        prediction_date = str(pred.iloc[0]["date"])[:10]
        margin_m = station_height - predicted_value

        if margin_m > 2.0:
            risk = "low"
        elif margin_m > 1.0:
            risk = "medium"
        elif margin_m > 0.2:
            risk = "high"
        else:
            risk = "critical"

        return {
            "station_id": station_id,
            "prediction_date": prediction_date,
            "predicted_value": predicted_value,
            "station_height": station_height,
            "margin_m": round(margin_m, 3),
            "risk_level": risk,
        }
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Export predictions endpoint
# ---------------------------------------------------------------------------

from fastapi.responses import StreamingResponse
import csv
import io as _io


@app.get("/export_predictions")
def export_predictions(
    station_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    format: str = "json",
):
    """
    Export predictions from pred_table with optional filters.
    Supports format=json (default) or format=csv.
    """
    engine, _ = get_engine()
    try:
        conditions = []
        params: dict = {}
        if station_id is not None:
            conditions.append(f"station = {int(station_id)}")
        if start_date:
            conditions.append("date >= :start_date")
            params["start_date"] = start_date
        if end_date:
            conditions.append("date <= :end_date")
            params["end_date"] = end_date

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        query = f"""
            SELECT date, station, day, value, value_lower, value_upper, model_name, created_at
            FROM pred_table
            {where}
            ORDER BY station, date, day
        """
        from sqlalchemy import text as _sa_text
        with engine.connect() as _conn:
            df = pd.read_sql(_sa_text(query), _conn, params=params if params else {})

        if format.lower() == "csv":
            output = _io.StringIO()
            df.to_csv(output, index=False)
            output.seek(0)
            filename = f"predictions_{station_id or 'all'}_{start_date or 'start'}_{end_date or 'end'}.csv"
            return StreamingResponse(
                iter([output.getvalue()]),
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename={filename}"},
            )
        return df_to_json_safe(df)
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Export failed: {e}")


# ---------------------------------------------------------------------------
# Monitoring events endpoint
# ---------------------------------------------------------------------------

@app.get("/monitoring_events")
def get_monitoring_events(limit: int = 50, severity: Optional[str] = None):
    """Return recent monitoring events (slow endpoint logs, etc.)."""
    engine, _ = get_engine()
    try:
        sev_filter = f"AND severity = '{severity}'" if severity else ""
        df = pd.read_sql(
            f"SELECT * FROM monitoring_events {sev_filter} ORDER BY event_time DESC LIMIT {int(limit)}",
            engine,
        )
        return {"events": df_to_json_safe(df)}
    except Exception as e:
        return {"events": [], "error": str(e)}


# ---------------------------------------------------------------------------
# Feature importance endpoint
# ---------------------------------------------------------------------------

@app.get("/feature_importance")
def feature_importance(station_id: int):
    """Return XGBoost feature importances for a trained station model."""
    try:
        from models.utils import load_model_from_registry
        model = load_model_from_registry(f"model_station_{station_id}")
        # MultiOutputRegressor wraps sub-estimators
        if hasattr(model, "estimators_"):
            # Average importance across all day-horizon estimators
            importances = np.mean(
                [est.feature_importances_ for est in model.estimators_], axis=0
            )
            feature_names = [f"gw_lag_{i}" for i in range(4, 0, -1)] + [
                "prcp_sum_14", "prcp_sum_30", "month"
            ]
            # Trim if lengths differ (model may have different feature count)
            n = min(len(importances), len(feature_names))
            result = [
                {"feature": feature_names[i], "importance": float(importances[i])}
                for i in range(n)
            ]
            result.sort(key=lambda x: x["importance"], reverse=True)
            return {"station_id": station_id, "importances": result}
        return {"station_id": station_id, "importances": [], "note": "Model has no feature_importances_"}
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Feature importance failed: {e}")


# ---------------------------------------------------------------------------
# User preferences endpoints
# ---------------------------------------------------------------------------

import json as _json_mod


class UserPrefsRequest(BaseModel):
    user_key: str = "default"
    selected_stations: Optional[List[int]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    favorite_stations: Optional[List[int]] = None


@app.get("/user_preferences")
def get_user_preferences(user_key: str = "default"):
    """Load saved user preferences by user_key."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM user_preferences WHERE user_key = %s", (user_key,)
        )
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        if not row:
            return {"user_key": user_key, "found": False}
        # Deserialize JSON lists
        for field in ("selected_stations", "favorite_stations"):
            if row.get(field):
                try:
                    row[field] = _json_mod.loads(row[field])
                except Exception:
                    pass
        row["found"] = True
        return row
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Failed to load preferences: {e}")


@app.post("/user_preferences")
def save_user_preferences(req: UserPrefsRequest):
    """Save or update user preferences."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        sel = _json_mod.dumps(req.selected_stations) if req.selected_stations is not None else None
        fav = _json_mod.dumps(req.favorite_stations) if req.favorite_stations is not None else None
        cursor.execute(
            """
            INSERT INTO user_preferences (user_key, selected_stations, start_date, end_date, favorite_stations)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                selected_stations = VALUES(selected_stations),
                start_date = VALUES(start_date),
                end_date = VALUES(end_date),
                favorite_stations = VALUES(favorite_stations),
                updated_at = CURRENT_TIMESTAMP
            """,
            (req.user_key, sel, req.start_date, req.end_date, fav),
        )
        conn.commit()
        cursor.close()
        conn.close()
        return {"saved": True, "user_key": req.user_key}
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Failed to save preferences: {e}")

