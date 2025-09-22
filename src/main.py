import io
import os
import pandas as pd
import mysql.connector
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import datetime
from fastapi import Body
import numpy as np  # Add this import at the top

from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, DB_PORT, RESPONSE, DATE_START, DATE_END, SQL_TABLE_LIMIT_DEFAULT
from data.make_dataset import fetch_wasserportal, update_precip, update_wasserportal, update_stations
from models.train_model import train
from models.predict_model import predict_station

# FastAPI App initialization
app = FastAPI()


def get_db_connection():
    """Establishes and returns a database connection."""
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        port=DB_PORT
    )

def init_db():
    """Initializes the database by creating the posts table if it doesn't exist."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # cursor.execute("""
        #     CREATE TABLE IF NOT EXISTS posts (
        #         id INT AUTO_INCREMENT PRIMARY KEY,
        #         title VARCHAR(255) NOT NULL,
        #         content TEXT,
        #         author VARCHAR(255)
        #     )
        # """)
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Error initializing database: {e}")


@app.on_event("startup")
def on_startup():
    """Runs database initialization on application startup."""
    init_db()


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
            fetched_wasserportal['file'], STATION_ID) if fetched_wasserportal is not None else None
        STATIONS_PATH = '../data/wasserportal/stations_groundwater.csv'
        updated_stations = update_stations(STATIONS_PATH)
        PRECIP_ZARR_PATH = '../data/dwd/processed/radolan_berlin_' + DATE_START + '_' + DATE_END + '.zarr'
        updated_precip = update_precip(PRECIP_ZARR_PATH) if os.path.exists(PRECIP_ZARR_PATH) else None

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
def show_table(table = 'posts', limit = SQL_TABLE_LIMIT_DEFAULT):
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
        return {"error": f"An error occurred: {e}"}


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


class TrainRequest(BaseModel):
    station_ids: list[int]
    start_date: str
    end_date: str
    test_size: float = 0.2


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
def train_endpoint(req: TrainRequest):
    """
    Trains a model for given stations and date range.
    """
    try:
        result = train(req.station_ids, req.start_date, req.end_date,
                       req.test_size)
        if req.test_size == 0:
            model, reg_result = result
            return {
                "message": "Training complete",
                "registration": str(reg_result)
            }
        else:
            model, metrics, predictions, y_test, reg_result = result
            return {
                "message": "Training complete",
                "metrics": metrics,
                "registration": str(reg_result)
            }
    except Exception as e:
        return {"error": f"An error occurred during training: {e}"}


@app.get("/predict")
def predict_endpoint(station_id: int, start_date: str, end_date: str):
    """
    Predicts groundwater levels for a given station and date range.
    """
    try:
        from models.utils import load_model_from_registry
        model = load_model_from_registry("my_model")
        results = predict_station(station_id, model, start_date, end_date)
        if results is None:
            return {"error": "No prediction results returned."}
        if isinstance(results, tuple):
            predictions, metrics = results
            predictions = to_serializable(predictions)
            metrics = to_serializable(metrics)
            return {"predictions": predictions, "metrics": metrics}
        else:
            predictions = to_serializable(results)
            return {"predictions": predictions}
    except Exception as e:
        return {"error": f"An error occurred during prediction: {e}"}
