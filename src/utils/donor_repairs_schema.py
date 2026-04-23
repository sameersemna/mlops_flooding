"""
SQL schema and helper functions for donor repair audit tracking.
Used to record auto-repair decisions when stations lack sufficient data.
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

Base = declarative_base()


class DonorRepair(Base):
    """Model for tracking auto-repair decisions."""
    __tablename__ = 'donor_repairs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_station_id = Column(Integer, nullable=False, index=True)
    donor_station_id = Column(Integer, nullable=False, index=True)
    target_lat = Column(Float, nullable=True)
    target_lon = Column(Float, nullable=True)
    donor_lat = Column(Float, nullable=True)
    donor_lon = Column(Float, nullable=True)
    distance_km = Column(Float, nullable=False)
    donor_data_rows = Column(Integer, nullable=False)
    repair_reason = Column(String(100), nullable=False)  # e.g., 'insufficient_gw_data'
    repair_date = Column(DateTime, default=datetime.datetime.utcnow, nullable=False, index=True)
    success = Column(Integer, default=1, nullable=False)  # 1 = success, 0 = failed
    error_message = Column(String(500), nullable=True)
    rows_upserted = Column(Integer, nullable=True)
    mlflow_run_id = Column(String(100), nullable=True)  # Link to MLflow run


# SQL schema as raw string for manual creation
DONOR_REPAIRS_SCHEMA = """
CREATE TABLE IF NOT EXISTS donor_repairs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    target_station_id INT NOT NULL,
    donor_station_id INT NOT NULL,
    target_lat FLOAT NULL,
    target_lon FLOAT NULL,
    donor_lat FLOAT NULL,
    donor_lon FLOAT NULL,
    distance_km FLOAT NOT NULL,
    donor_data_rows INT NOT NULL,
    repair_reason VARCHAR(100) NOT NULL,
    repair_date DATETIME DEFAULT CURRENT_TIMESTAMP,
    success INT DEFAULT 1,
    error_message VARCHAR(500) NULL,
    rows_upserted INT NULL,
    mlflow_run_id VARCHAR(100) NULL,
    INDEX idx_target (target_station_id),
    INDEX idx_donor (donor_station_id),
    INDEX idx_date (repair_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


def init_donor_repairs_table(engine):
    """Create donor_repairs table if it doesn't exist."""
    try:
        with engine.begin() as conn:
            conn.execute(text(DONOR_REPAIRS_SCHEMA))
        print("✅ donor_repairs table created or already exists.")
        return True
    except Exception as e:
        print(f"⚠️ Failed to create donor_repairs table: {e}")
        return False


def log_donor_repair(
    engine,
    target_station_id: int,
    donor_station_id: int,
    distance_km: float,
    donor_data_rows: int,
    repair_reason: str,
    target_lat: float = None,
    target_lon: float = None,
    donor_lat: float = None,
    donor_lon: float = None,
    success: int = 1,
    error_message: str = None,
    rows_upserted: int = None,
    mlflow_run_id: str = None,
) -> bool:
    """Log a donor repair event to the audit table."""
    from sqlalchemy.orm import Session

    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        record = DonorRepair(
            target_station_id=target_station_id,
            donor_station_id=donor_station_id,
            target_lat=target_lat,
            target_lon=target_lon,
            donor_lat=donor_lat,
            donor_lon=donor_lon,
            distance_km=distance_km,
            donor_data_rows=donor_data_rows,
            repair_reason=repair_reason,
            success=success,
            error_message=error_message,
            rows_upserted=rows_upserted,
            mlflow_run_id=mlflow_run_id,
        )
        session.add(record)
        session.commit()
        return True
    except Exception as e:
        session.rollback()
        print(f"⚠️ Failed to log donor repair: {e}")
        return False
    finally:
        session.close()
