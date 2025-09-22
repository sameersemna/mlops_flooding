FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Create artifacts folder for MLflow
RUN mkdir -p /mlflow/artifacts
VOLUME /mlflow/artifacts

EXPOSE 8000 5000

# Start MLflow server in background, then FastAPI in foreground
CMD ["bash", "-c", "\
mlflow server --host 0.0.0.0 --port 5000 \
    --backend-store-uri mysql+mysqlconnector://root:mlops_password@db/mlflow_db \
    --default-artifact-root file:///mlflow/artifacts \
    > /mlflow/artifacts/mlflow.log 2>&1 & \
uvicorn main:app --host 0.0.0.0 --port 8000 --reload \
"]
# CMD ["uvicorn", "main_adili_mlflow:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]