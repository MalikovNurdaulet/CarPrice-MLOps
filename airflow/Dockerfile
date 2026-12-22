FROM apache/airflow:2.11.0-python3.12

USER root

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libpq5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ml

ENV UV_PROJECT_ENVIRONMENT=/opt/ml/venv

COPY service/pyproject.toml service/uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY training ./training

RUN mkdir -p /models \
    && chown 50000:0 /models \
    && chmod 775 /models

USER airflow

WORKDIR /opt/airflow