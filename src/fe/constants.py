import os

# Database connection details from environment variables
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "mysecretpassword")
DB_NAME = os.getenv("DB_NAME", "mydatabase")

BACKEND_URL = "http://backend:8000" # FastAPI backend URL (service name in Docker Compose)
TITLE = "Jul25 B MLOPS Flooding"

RESPONSE = {
    "csv": {
        "success": "CSV data uploaded and saved successfully."
    }
}

DATA_TABLES = {
    "posts": "Posts",
    "stations_meta": "Stations Meta",
    "gw_table": "Ground Water",
    "precip_df": "Precipitation "
}

DATE_START = '2022-01-01'
DATE_END = '2025-04-30'

SQL_TABLE_LIMIT_DEFAULT = 1000
