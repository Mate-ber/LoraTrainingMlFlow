FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/mlflow

COPY docker/mlflow/requirements-server.txt /tmp/requirements-server.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements-server.txt

