import mysql.connector

from fe.constants import DB_HOST, DB_NAME, DB_PASSWORD, DB_USER, DB_PORT

def get_engine():
    """Establishes and returns a database connection."""
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        port=DB_PORT
    )