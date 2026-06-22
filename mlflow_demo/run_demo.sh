#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Starting MLflow + Postgres + MinIO..."
docker compose up -d --build postgres minio minio-init mlflow

echo "Waiting for MLflow UI..."
until curl -fsS http://127.0.0.1:5000 >/dev/null; do
  sleep 2
done

echo "Running training script..."
docker compose run --rm --no-deps trainer python train.py

echo
echo "Demo is ready:"
echo "  MLflow UI: http://127.0.0.1:5000"
echo "  MinIO UI:  http://127.0.0.1:9001  login: minioadmin / minioadmin"
