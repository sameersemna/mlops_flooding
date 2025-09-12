import os
import io
import datetime
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from sqlalchemy import create_engine
import mysql.connector

# FastAPI app initialization
app = FastAPI()

# Database connection details (from environment variables or defaults)
DB_HOST = os.getenv("DB_HOST", "localhost")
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


def init_db():
    """Initialize the database by creating the posts table if it doesn't exist."""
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
    except Exception as e:
        print(f"Error initializing database: {e}")
    finally:
        cursor.close()
        conn.close()


@app.on_event("startup")
def on_startup():
    """Run database initialization on application startup."""
    init_db()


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


@app.get("/posts")
def get_posts():
    """Retrieve all posts from the database."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM posts")
        posts = cursor.fetchall()
        return posts
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
    finally:
        cursor.close()
        conn.close()


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """
    Receive a CSV file, load into a DataFrame,
    and overwrite the posts table with new data.
    """
    try:
        # Read the uploaded file into a DataFrame
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)

        # Replace table with DataFrame content
        df.to_sql("posts", con=engine, if_exists="replace", index=False)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "message": RESPONSE["csv"]["success"],
            "rows_written": len(df),
            "timestamp": timestamp
        }

    except Exception as e:
        return {"error": f"An error occurred: {e}"}

### To run the app, use the command:
# uvicorn main:app --host
# uvicorn main:app --port 8000 --reload

from pydantic import BaseModel

# ---------------------------
# Request Model
# ---------------------------
class Post(BaseModel):
    title: str
    content: str
    author: str

@app.post("/create-post")
def create_post(post: Post):
    """
    Create a new post and insert it into the database (append).
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        sql = "INSERT INTO posts (title, content, author) VALUES (%s, %s, %s)"
        values = (post.title, post.content, post.author)
        cursor.execute(sql, values)

        conn.commit()
        post_id = cursor.lastrowid  # get auto-increment ID of the new row

        return {
            "message": "Post created successfully.",
            "id": post_id,
            "title": post.title,
            "author": post.author
        }

    except Exception as e:
        return {"error": f"An error occurred: {e}"}
    finally:
        cursor.close()
        conn.close()


# ---------------------------
# Routes
# ---------------------------
@app.post("/append-csv", operation_id="Preserve Schema and Append Data")
async def append_csv(file: UploadFile = File(...)):
    """
    Receive a CSV file, load into a DataFrame,
    and overwrite the posts table with new data
    while preserving the schema.
    """
    try:
        # Read uploaded file into a DataFrame
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)

        # Step 1: Truncate posts table (clear data, keep schema)
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE posts")
        conn.commit()
        cursor.close()
        conn.close()

        # Step 2: Append DataFrame data into posts table
        df.to_sql("posts", con=engine, if_exists="append", index=False)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "message": RESPONSE["csv"]["success"],
            "rows_written": len(df),
            "timestamp": timestamp
        }

    except Exception as e:
        return {"error": f"An error occurred: {e}"}



@app.post("/upload-csv-mode", summary="Select Upload Mode and Behavior for CSV Data")
async def upload_csv_mode(file: UploadFile = File(...), mode: str = "append"):
    """
    Upload a CSV file and insert into the posts table.
    Mode options:
      - append: add new rows (keep existing data)
      - overwrite: clear table first, then insert rows
      - replace: drop & recreate table (schema from CSV)
    """
    try:
        # Read uploaded file into DataFrame
        contents = await file.read()
        file_buffer = io.BytesIO(contents)
        df = pd.read_csv(file_buffer)

        if mode == "append":
            df.to_sql("posts", con=engine, if_exists="append", index=False)

        elif mode == "overwrite":
            # Clear existing table data, keep schema
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("TRUNCATE TABLE posts")
            conn.commit()
            cursor.close()
            conn.close()
            # Append fresh data
            df.to_sql("posts", con=engine, if_exists="append", index=False)

        elif mode == "replace":
            # Schema is inferred from CSV (so if your CSV has title, content, author, it creates those).
            # Auto-increment id will not exist unless you add it manually (because to_sql recreates the table).
            # Drop table & recreate schema from CSV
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

