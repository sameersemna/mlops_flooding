import os
import io
import time
import datetime
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from sqlalchemy import create_engine, inspect, text
import mysql.connector
from pydantic import BaseModel
from datetime import datetime
import requests
import json
from typing import List, Dict
import uuid

# LOAD custom data loading functions
import sys
sys.path.append("..")
sys.path.append('../utils')
import importlib

from utils import load_new_data
importlib.reload(load_new_data)

from utils import MySQL_write_append
importlib.reload(MySQL_write_append)

from utils import MySQL_write_append_unique
importlib.reload(MySQL_write_append_unique)

import xarray as xr
from sqlalchemy.types import DateTime


#---------------------------------------------------------

# FastAPI app initialization
app = FastAPI()

# Simple in-memory job store (could later use Redis/DB if you want persistence)
jobs = {}

# Database connection details (from environment variables or defaults)
DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "mysecretpassword")
DB_NAME = os.getenv("DB_NAME", "mydatabase")

# SQLAlchemy engine (needed for pandas.to_sql)
engine = create_engine(f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}")

RESPONSE = {
    "csv": {
        "success": "CSV data uploaded and saved successfully."
    }
}

class DateRange(BaseModel):
    start_date: str
    end_date: str

class UploadPayload(BaseModel):
    points: List[Dict] = []       # each point can be a dict with lat/lon/ID etc.
    date_range: DateRange

# ---------------------------
# Database Helpers
# ---------------------------
def get_db_connection():
    """Establish and return a database connection (raw connector)."""
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )


def wait_for_db(max_retries=10, delay=3):
    """Retry until the database is ready."""
    for i in range(max_retries):
        try:
            conn = get_db_connection()
            conn.close()
            print("✅ Database is ready!")
            return True
        except mysql.connector.Error as err:
            print(f"⏳ Waiting for database... ({i+1}/{max_retries}) {err}")
            time.sleep(delay)
    raise Exception("❌ Database not ready after retries")


def init_db():
    """Initialize the database by creating the posts table if it doesn't exist."""
    conn, cursor = None, None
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
        print("✅ Database initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


def initialize_meta_table(engine, table_name="gw_table", timestamp_column="date"):
    """
    Initialize the meta table for unique timestamps.
    If the main table exists, populate meta with distinct timestamps.
    """
    meta_table = f"{table_name}_meta"
    inspector = inspect(engine)

    with engine.begin() as conn:  # begin transaction, auto commit
        # 1️⃣ Create meta table if it does not exist
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {meta_table} (
                {timestamp_column} DATETIME PRIMARY KEY
            )
        """))

        # 2️⃣ If main table exists, sync meta table
        if table_name in inspector.get_table_names():
            # Remove stale timestamps from meta
            # conn.execute(text(f"""
            #     DELETE FROM {meta_table}
            #     WHERE {timestamp_column} NOT IN (
            #         SELECT DISTINCT {timestamp_column} FROM {table_name}
            #     )
            # """))

            # Insert missing timestamps from main table
            conn.execute(text(f"""
                INSERT IGNORE INTO {meta_table} ({timestamp_column})
                SELECT DISTINCT {timestamp_column} FROM {table_name}
            """))
            print(f"✅ Meta table '{meta_table}' synchronized with main table '{table_name}'")
        else:
            print(f"⚠️ Main table '{table_name}' does not exist yet. Meta table created empty.")


def is_range_in_meta(meta_table: str, timestamp_column: str, start_date: str, end_date: str) -> bool:
    """
    Check if all timestamps in [start_date, end_date] exist in the meta table.
    """
    query = f"""
        SELECT {timestamp_column} FROM {meta_table}
        WHERE {timestamp_column} BETWEEN :start AND :end
    """
    df = pd.read_sql(text(query), engine, params={"start": start_date, "end": end_date})

    # Generate expected timestamps in the range
    expected_range = pd.date_range(start=start_date, end=end_date, freq="D")  # adjust freq if needed

    existing_times = set(df[timestamp_column])
    return set(expected_range).issubset(existing_times)


##########################################################################################################

@app.on_event("startup")
def on_startup():
    """Run database initialization on application startup."""
    wait_for_db()   # Ensure DB is ready first
    init_db()
    initialize_meta_table(engine, "gw_table", "date")
    initialize_meta_table(engine, "precip_data", "time")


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



def format_date_ddmmyyyy(date_str: str) -> str:
    """
    Convert a date string from 'YYYY-MM-DD' to 'DD.MM.YYYY'.
    Args:
        date_str (str): Input date string in 'YYYY-MM-DD' format.
    Returns:
        str: Date string in 'DD.MM.YYYY' format.
    """
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return dt.strftime("%d.%m.%Y")
    except ValueError:
        raise ValueError(f"Invalid date format: {date_str}. Expected 'YYYY-MM-DD'.")


# ---------------------------
# Routes
# ---------------------------
@app.get("/")
def read_root():
    """Health check endpoint."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "message": "FastAPI backend is running",
        "timestamp": timestamp
    }

@app.get("/load_station_meta")
def load_station_meta_from_db():
    try:
        stations_df = pd.read_sql("SELECT * FROM stations_meta",engine) # numpy type
        return df_to_json_safe(stations_df)
    except Exception as e:
        print(f"Error loading stations_meta: {e}")



# --------- HEAVY FUNCTION ----------
def load_new_data_and_insert_to_db(payload: UploadPayload, job_id: str):
    start_date = payload.date_range.start_date
    end_date = payload.date_range.end_date
    points = payload.points

    messages = []
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    messages.append(f"⏱ Function started at {start_time}")
    jobs[job_id]["messages"] = messages

    gw_covered = is_range_in_meta("gw_table_meta", "date", start_date, end_date) # true or false
    precip_covered = is_range_in_meta("precip_data_meta", "time", start_date, end_date) # true or false

    try:
        if precip_covered:
            print("⚠️ Database already covers this date range for DWD. Skipping processing.")
            messages.append(f"✅ All timestamps in range {start_date} to {end_date} exist in precip_data_meta")
            messages.append(f"✅ No need to download new data from DWD")
        else:
            # load data from DWD
            load_new_data.load_new_data_from_dwd(start_date, end_date)
            messages.append(f"✅ Loaded new data from DWD for {start_date} to {end_date}")
            jobs[job_id]["messages"] = messages

            # process files (your existing logic)
            PRECIP_ZARR_PATH = f"../data/dwd/processed/radolan_berlin_{start_date}_{end_date}.zarr"

            precip_ds = xr.open_zarr(PRECIP_ZARR_PATH)
            precip_df = precip_ds.to_dataframe().reset_index()
            precip_df["time"] = precip_df["time"].dt.date

            # append the new data to DB
            num_inserted = MySQL_write_append_unique.write_df_to_sql_unique(
                precip_df, engine, table_name="precip_data", time_column="time"
            )
            messages.append(f"✅ Appended {num_inserted} rows to 'precip_data'")
            jobs[job_id]["messages"] = messages

        if gw_covered:
            print("⚠️ Database already covers this date range for Wasserportal. Skipping processing.")
            messages.append(f"✅ All timestamps in range {start_date} to {end_date} exist in gw_table_meta")
            messages.append(f"✅ No need to download new data from Wasserportal")
        else:
            # load data from wasserportal
            start_date_r = format_date_ddmmyyyy(start_date)
            end_date_r = format_date_ddmmyyyy(end_date)

            load_new_data.load_new_data_from_wasserportal(start_date_r, end_date_r)
            messages.append(f"✅ Loaded new data from Wasserportal for {start_date_r} to {end_date_r}")
            jobs[job_id]["messages"] = messages

            GROUNDWATER_PATH = f"../data/wasserportal/processed/gw_data_{start_date}_{end_date}.parquet"

            gw_df = pd.read_parquet(GROUNDWATER_PATH)
            gw_df.index = pd.to_datetime(gw_df.index)

            num_inserted = MySQL_write_append_unique.write_df_to_sql_unique(
                gw_df, engine, table_name="gw_table", time_column="date"
            )
            messages.append(f"✅ Appended {num_inserted} rows to 'gw_table'")
            jobs[job_id]["messages"] = messages

        # Finish
        finish_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        messages.append(f"⏱ Function finished at {finish_time}")
        messages.append(f"--------------------------------------------------------")
        jobs[job_id]["messages"] = messages
        jobs[job_id]["status"] = "completed"

    except Exception as e:
        messages.append(f"❌ Error: {e}")
        jobs[job_id]["messages"] = messages
        jobs[job_id]["status"] = "failed"


# --------- API ENDPOINTS ----------

@app.post("/start_job")
def start_job(payload: UploadPayload, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "running", "messages": []}
    background_tasks.add_task(load_new_data_and_insert_to_db, payload, job_id)
    return {"job_id": job_id}

@app.get("/job_status/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        return {"error": "Invalid job_id"}
    return jobs[job_id]

@app.get("/jobs")
def get_all_jobs():
    return jobs

@app.post("/get_points", summary="Get closest station to a given location")
def get_closest_points(latitude: float, longitude: float, max_results: int = 10):
    """
    Returns up to `max_results` closest stations to the given latitude/longitude
    using absolute difference (approximate distance).
    """

    try:
        # Read stations from SQL table
        stations_df = pd.read_sql("SELECT * FROM stations_meta", engine)
    except Exception as e:
        return {"error": f"Failed to read stations from database: {e}"}

    # Compute approximate distance
    stations_df["distance"] = (stations_df["lat"] - latitude).abs() + (stations_df["lon"] - longitude).abs()

    # Sort by distance and take top N
    closest = stations_df.nsmallest(max_results, "distance")

    return closest.to_dict(orient="records")














































































































































































































@app.get("/posts")
def get_posts():
    """Retrieve all posts from the database."""
    conn, cursor = None, None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM posts")
        posts = cursor.fetchall()
        return posts
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

class Post(BaseModel):
    title: str
    content: str
    author: str

@app.post("/create-post")
def create_post(post: Post):
    """Create a new post and insert it into the database."""
    conn, cursor = None, None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        sql = "INSERT INTO posts (title, content, author) VALUES (%s, %s, %s)"
        values = (post.title, post.content, post.author)
        cursor.execute(sql, values)
        conn.commit()
        post_id = cursor.lastrowid
        return {
            "message": "Post created successfully.",
            "id": post_id,
            "title": post.title,
            "author": post.author
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """Upload CSV and overwrite the posts table with new data."""
    try:
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)
        df.to_sql("posts", con=engine, if_exists="replace", index=False)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "message": RESPONSE["csv"]["success"],
            "rows_written": len(df),
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}

@app.post("/append-csv")
async def append_csv(file: UploadFile = File(...)):
    """Truncate posts table then append CSV rows."""
    conn, cursor = None, None
    try:
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE posts")
        conn.commit()

        df.to_sql("posts", con=engine, if_exists="append", index=False)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "message": RESPONSE["csv"]["success"],
            "rows_written": len(df),
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

@app.post("/upload-csv-mode")
async def upload_csv_mode(file: UploadFile = File(...), mode: str = "append"):
    """Upload CSV with selectable insert mode (append, overwrite, replace)."""
    try:
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)

        if mode == "append":
            df.to_sql("posts", con=engine, if_exists="append", index=False)
        elif mode == "overwrite":
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("TRUNCATE TABLE posts")
            conn.commit()
            cursor.close()
            conn.close()
            df.to_sql("posts", con=engine, if_exists="append", index=False)
        elif mode == "replace":
            df.to_sql("posts", con=engine, if_exists="replace", index=False)
        else:
            return {"error": f"Invalid mode '{mode}'. Use append, overwrite, or replace."}

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "message": RESPONSE["csv"]["success"],
            "mode": mode,
            "rows_written": len(df),
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
