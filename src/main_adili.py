import os
import io
import time
import datetime
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from sqlalchemy import create_engine
import mysql.connector
from pydantic import BaseModel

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


@app.on_event("startup")
def on_startup():
    """Run database initialization on application startup."""
    wait_for_db()   # Ensure DB is ready first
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
