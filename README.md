# Harbour.Space Session 10

Materials for Session 10: MLflow tracking, artifact storage, model registry, and a small end-to-end MLflow demo.

## Contents

- `Harbour_MLFlow_10.pptx` — lecture deck.
- `mlflow_demo/` — Docker Compose demo with MLflow, PostgreSQL, MinIO, model training, and registry aliases.

## Run The Demo

```bash
cd mlflow_demo
./run_demo.sh
```

Open:

```text
MLflow UI: http://127.0.0.1:5000
MinIO UI:  http://127.0.0.1:9001
```

See `mlflow_demo/README.md` for the full step-by-step demo script.
