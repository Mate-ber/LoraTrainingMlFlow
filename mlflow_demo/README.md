# Session 10 MLflow Mini Demo

This is a tiny end-to-end MLflow demo for the lecture:

- MLflow Tracking UI
- PostgreSQL backend store
- MinIO S3-compatible artifact store
- a short sklearn training script
- registered model versions
- model aliases: `champion` and `challenger`

The dataset is Iris from scikit-learn, so the demo does not download external data.

## Architecture

```text
train.py
  -> MLflow Tracking Server :5000
       -> PostgreSQL: metadata, runs, registry
       -> MinIO/S3: artifacts, plots, model files
```

Open in browser:

```text
MLflow UI: http://127.0.0.1:5000
MinIO UI:  http://127.0.0.1:9001
MinIO login: minioadmin / minioadmin
```

## 1. Start The Demo

From this folder:

```bash
cd /Users/mak.a.novikov/PycharmProjects/Harbour.Space/Session_10/mlflow_demo
./run_demo.sh
```

Or run the steps manually:

```bash
docker compose up -d --build postgres minio minio-init mlflow
docker compose run --rm --no-deps trainer python train.py
```

## 2. What The Training Script Does

`train.py` trains two simple sklearn pipelines:

```text
StandardScaler + LogisticRegression
```

It logs:

- parameters: model type, `C`, random seed, dataset name;
- metrics: accuracy, macro F1, training time, latency per row;
- artifacts: metrics JSON and confusion matrix PNG;
- model signature and input example;
- registered model versions in `session-10-iris-classifier`;
- aliases:
  - `champion` for the best version;
  - `challenger` for the second version.

## 3. What To Show In MLflow UI

Open:

```text
http://127.0.0.1:5000
```

### Experiments

Click:

```text
Experiments -> session-10-iris-demo
```

Show:

- two runs;
- parameters: `C`, `model_type`, `random_seed`;
- metrics: `accuracy`, `f1_macro`, `train_seconds`;
- artifacts: `plots/...confusion_matrix.png`, `reports/...metrics.json`.

Suggested speech:

> Each row is one training run. The table tells us what we tried and what happened.
>
> Parameters are inputs to the experiment. Metrics are outputs from the experiment.
>
> Artifacts are files produced by the run: reports, plots, and model files.

### Models

Click:

```text
Models -> session-10-iris-classifier
```

Show:

- model versions;
- version tags;
- aliases:
  - `champion`;
  - `challenger`.

Suggested speech:

> The registry is the handoff point between experimentation and deployment.
>
> We do not want production code to guess which run is best. We register model versions and attach operational names.
>
> `champion` means the model version we currently prefer. `challenger` means the next candidate we may compare against it.

## 4. Load A Model By Alias

After `train.py` finishes:

```bash
docker compose run --rm --no-deps trainer python load_by_alias.py
```

Load the second alias:

```bash
docker compose run --rm \
  --no-deps \
  -e MLFLOW_MODEL_ALIAS=challenger \
  trainer python load_by_alias.py
```

Suggested speech:

> This is the pull method. The service asks the registry: which version is currently called `champion`?
>
> If we move the alias to another version later, the service can keep the same alias name and load the new approved version.

## 5. MinIO Artifact Store

Open:

```text
http://127.0.0.1:9001
```

Login:

```text
minioadmin / minioadmin
```

Open bucket:

```text
mlflow-artifacts
```

Show:

- MLflow stores metadata in Postgres;
- model files, plots, and reports live in object storage;
- this is why MLflow needs both a backend store and an artifact store.

## 6. Stop The Demo

Stop containers but keep data:

```bash
docker compose down
```

Stop containers and delete all demo data:

```bash
docker compose down -v
```

## 7. Troubleshooting

Check services:

```bash
docker compose ps
```

Read MLflow logs:

```bash
docker compose logs -f mlflow
```

If port `5000` is busy, change this mapping in `docker-compose.yml`:

```yaml
ports:
  - "5001:5000"
```

Then open:

```text
http://127.0.0.1:5001
```

## 8. Clean Mental Model

Use this sentence during the lecture:

> Tracking answers: what did we run?
>
> Artifacts answer: what files did the run produce?
>
> The registry answers: which model version should another system use?
