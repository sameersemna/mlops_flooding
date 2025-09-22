FROM mysql:8.0

# Copy inline SQL that creates your databases
RUN echo "CREATE DATABASE IF NOT EXISTS mlops_database; \
           CREATE DATABASE IF NOT EXISTS mlflow_db;" \
    > /docker-entrypoint-initdb.d/init.sql
