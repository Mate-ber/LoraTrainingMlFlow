from __future__ import annotations

import os

import mlflow
from mlflow import MlflowClient
from sklearn.datasets import load_iris


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", TRACKING_URI)
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "session-10-iris-classifier")
ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(REGISTRY_URI)

    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=REGISTRY_URI)
    model_version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)

    print(
        f"Alias '{ALIAS}' for model '{MODEL_NAME}' points to "
        f"version {model_version.version}"
    )

    model_uri = f"models:/{MODEL_NAME}@{ALIAS}"
    model = mlflow.pyfunc.load_model(model_uri)

    iris = load_iris(as_frame=True)
    sample = iris.data.head(3)
    predictions = model.predict(sample)

    print("\nInput sample:")
    print(sample)
    print("\nPredictions:")
    print(predictions)


if __name__ == "__main__":
    main()

