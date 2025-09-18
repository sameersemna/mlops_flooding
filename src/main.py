import io
import pandas as pd
import mysql.connector
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import datetime

from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, RESPONSE, DATE_START, DATE_END, SQL_TABLE_LIMIT_DEFAULT
from data.make_dataset import fetch_wasserportal, update_precip, update_wasserportal, update_stations

# FastAPI App initialization
app = FastAPI()


def get_db_connection():
    """Establishes and returns a database connection."""
    return mysql.connector.connect(host=DB_HOST,
                                   user=DB_USER,
                                   password=DB_PASSWORD,
                                   database=DB_NAME)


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
def update_db():
    """Fetches Data from API and updates DB."""
    try:
        fetched_wasserportal = fetch_wasserportal()
        updated_wasserportal = update_wasserportal(
            fetched_wasserportal['file'], STATION_ID=100)
        STATIONS_PATH = '../data/wasserportal/stations_groundwater.csv'
        updated_stations = update_stations(STATIONS_PATH)
        PRECIP_ZARR_PATH = '../data/dwd/processed/radolan_berlin_' + DATE_START + '_' + DATE_END + '.zarr'
        updated_precip = update_precip(PRECIP_ZARR_PATH)

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "fetched_wasserportal": fetched_wasserportal,
            "updated_wasserportal": updated_wasserportal,
            "updated_precip": updated_precip,
            "updated_stations": updated_stations,
            "updated": True,
            "timestamp": timestamp
        }
    except Exception as e:
        return {"error": f"An error occurred: {e}"}


@app.get("/show_table")
def show_table(table='posts', limit=SQL_TABLE_LIMIT_DEFAULT):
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

        return {"message": RESPONSE['csv']['success'], "timestamp": timestamp}

    except Exception as e:
        return {"error": f"An error occurred: {e}"}
