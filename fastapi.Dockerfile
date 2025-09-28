FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Create artifacts folder for MLflow (done in compose files)
# RUN mkdir -p /mlflow/artifacts
# VOLUME /mlflow/artifacts

EXPOSE 8000 5000

# Start MLflow server in background, then FastAPI in foreground
CMD ["bash", "-c", "\
python /app/mlflow_run.py > /mlflow/mlflow.log 2>&1 & \
uvicorn main:app --host 0.0.0.0 --port 8000 --reload \
"]
