from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", TRACKING_URI)
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "session-10-iris-demo")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "session-10-iris-classifier")
ARTIFACT_DIR = Path("artifacts")


@dataclass(frozen=True)
class Candidate:
    name: str
    c_value: float
    max_iter: int = 300


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    iris = load_iris(as_frame=True)
    features = iris.data
    target = iris.target
    target_names = list(iris.target_names)
    return features, target, target_names


def build_model(candidate: Candidate) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=candidate.c_value,
                    max_iter=candidate.max_iter,
                    random_state=42,
                ),
            ),
        ]
    )


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred,
    target_names: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=target_names,
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Iris confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def wait_for_model_version(
    client: MlflowClient,
    model_name: str,
    run_id: str,
    timeout_seconds: int = 60,
):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        versions = client.search_model_versions(f"name='{model_name}'")
        for version in versions:
            if version.run_id == run_id:
                return version
        time.sleep(1)
    raise TimeoutError(f"Model version for run {run_id} was not created in time.")


def train_and_log_candidate(
    candidate: Candidate,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_names: list[str],
    client: MlflowClient,
):
    model = build_model(candidate)

    with mlflow.start_run(run_name=candidate.name) as run:
        tic = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - tic

        predict_tic = time.perf_counter()
        y_pred = model.predict(X_test)
        latency_ms_per_row = (
            (time.perf_counter() - predict_tic) / len(X_test)
        ) * 1000

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")

        mlflow.log_params(
            {
                "candidate": candidate.name,
                "model_type": "StandardScaler + LogisticRegression",
                "C": candidate.c_value,
                "max_iter": candidate.max_iter,
                "random_seed": 42,
                "test_size": 0.25,
                "dataset": "sklearn.load_iris",
            }
        )
        mlflow.log_metrics(
            {
                "accuracy": accuracy,
                "f1_macro": f1_macro,
                "train_seconds": train_seconds,
                "latency_ms_per_row": latency_ms_per_row,
            }
        )
        mlflow.set_tags(
            {
                "course": "Harbour.Space Building ML Solutions",
                "session": "10",
                "demo": "mlflow-ui-registry",
                "dataset_version": "sklearn-iris-static",
            }
        )

        ARTIFACT_DIR.mkdir(exist_ok=True)
        metrics_path = ARTIFACT_DIR / f"{candidate.name}_metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "accuracy": accuracy,
                    "f1_macro": f1_macro,
                    "train_seconds": train_seconds,
                    "latency_ms_per_row": latency_ms_per_row,
                },
                indent=2,
            )
        )
        mlflow.log_artifact(str(metrics_path), artifact_path="reports")

        cm_path = ARTIFACT_DIR / f"{candidate.name}_confusion_matrix.png"
        save_confusion_matrix(y_test, y_pred, target_names, cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        signature = infer_signature(X_test, y_pred)
        input_example = X_test.head(3)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=MODEL_NAME,
        )

        model_version = wait_for_model_version(client, MODEL_NAME, run.info.run_id)
        client.set_model_version_tag(
            MODEL_NAME,
            model_version.version,
            "candidate",
            candidate.name,
        )
        client.set_model_version_tag(
            MODEL_NAME,
            model_version.version,
            "dataset_version",
            "sklearn-iris-static",
        )
        client.set_model_version_tag(
            MODEL_NAME,
            model_version.version,
            "risk",
            "low-demo",
        )

        print(
            f"Logged {candidate.name}: run_id={run.info.run_id}, "
            f"version={model_version.version}, "
            f"accuracy={accuracy:.3f}, f1_macro={f1_macro:.3f}"
        )

        return {
            "candidate": candidate.name,
            "run_id": run.info.run_id,
            "version": model_version.version,
            "accuracy": accuracy,
            "f1_macro": f1_macro,
        }


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(REGISTRY_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=REGISTRY_URI)

    X, y, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    candidates = [
        Candidate(name="simple-baseline", c_value=0.2),
        Candidate(name="stronger-regularization-search", c_value=3.0),
    ]

    results = [
        train_and_log_candidate(
            candidate,
            X_train,
            X_test,
            y_train,
            y_test,
            target_names,
            client,
        )
        for candidate in candidates
    ]

    ranked = sorted(
        results,
        key=lambda item: (item["f1_macro"], item["accuracy"]),
        reverse=True,
    )
    champion = ranked[0]
    challenger = ranked[1]

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        champion["version"],
    )
    client.set_registered_model_alias(
        MODEL_NAME,
        "challenger",
        challenger["version"],
    )
    client.set_registered_model_tag(MODEL_NAME, "owner", "session-10-demo")
    client.set_registered_model_tag(MODEL_NAME, "task", "iris-classification")

    print("\nAliases updated:")
    print(
        f"  champion  -> version {champion['version']} "
        f"({champion['candidate']}, f1={champion['f1_macro']:.3f})"
    )
    print(
        f"  challenger -> version {challenger['version']} "
        f"({challenger['candidate']}, f1={challenger['f1_macro']:.3f})"
    )
    print("\nOpen MLflow UI:")
    print("  http://127.0.0.1:5000")
    print("\nOpen MinIO UI:")
    print("  http://127.0.0.1:9001  login: minioadmin / minioadmin")


if __name__ == "__main__":
    main()
