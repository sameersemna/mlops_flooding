import io
import pandas as pd
import mysql.connector
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import datetime

from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, RESPONSE, DATE_START, DATE_END, SQL_TABLE_LIMIT_DEFAULT
from data.make_dataset import fetch_wasserportal, update_precip, update_wasserportal

# FastAPI App initialization
app = FastAPI()

def get_db_connection():
    """Establishes and returns a database connection."""
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

def init_db():
    """Initializes the database by creating the posts table if it doesn't exist."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS posts (
                id INT AUTO_INCREMENT PRIMARY KEY,
                title VARCHAR(255) NOT NULL,
                content TEXT,
                author VARCHAR(255)
            )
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

@app.get("/")
def read_root():
    now = datetime.datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "message": "FastAPI backend is running",
        "timestamp": timestamp
    }

@app.get("/update_db")
def update_db():
    """Fetches Data from API and updates DB."""
    try:
        fetched_wasserportal = fetch_wasserportal()
        updated_wasserportal = update_wasserportal(fetched_wasserportal['file'], STATION_ID=100)
        PRECIP_ZARR_PATH = '../data/dwd/processed/radolan_berlin_' + DATE_START + '_' + DATE_END + '.zarr'
        updated_precip = update_precip(PRECIP_ZARR_PATH)

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "fetched_wasserportal": fetched_wasserportal,
            "updated_wasserportal": updated_wasserportal,
            "updated_precip": updated_precip,
            "updated": True,
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}

@app.get("/show_table")
def show_table(table = 'posts', limit = SQL_TABLE_LIMIT_DEFAULT):
    """Retrieves all posts from the database."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(f"SELECT * FROM {table} LIMIT {limit}")
        posts = cursor.fetchall()
        cursor.close()
        conn.close()

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        return posts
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

        return {
            "message": RESPONSE['csv']['success'],
            "timestamp": timestamp
        }

    except Exception as e:
        return {"error": f"An error occurred: {e}"}


import mlflow
from mlflow.tracking import MlflowClient
import mlflow.sklearn
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import requests
# -------------------
# MLflow configuration
# -------------------

MLFLOW_TRACKING_URI = "http://backend:5000"
# MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


experiment_name = "backend_experiment3"
experiment = mlflow.get_experiment_by_name(experiment_name)
if experiment is None:
    experiment_id = mlflow.create_experiment(experiment_name)
else:
    experiment_id = experiment.experiment_id
mlflow.set_experiment(experiment_name)
MODEL_NAME = "fastapi-demo-model3" # registered model

print(f"Using experiment_id={experiment_id} for {experiment_name}")


@app.get("/train9")
def train_model9():
    X = np.array([[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Define model name
    name_prefix = "LogReg_model"
    # Generate intuitive run name: modelname_YYYYMMDD_HHMMSS
    run_name = f"{name_prefix}_{datetime.datetime.now():%Y%m%d_%H%M%S}"

    with mlflow.start_run(run_name=run_name, experiment_id=experiment_id) as run:
        # Log model to MLflow server
        mlflow.sklearn.log_model(
            sk_model=model,
            name="logreg_model",
            registered_model_name=MODEL_NAME
        )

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



