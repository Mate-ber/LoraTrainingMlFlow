FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY docker/trainer/requirements-trainer.txt /tmp/requirements-trainer.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements-trainer.txt

