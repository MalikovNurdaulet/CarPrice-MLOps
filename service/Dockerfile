FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libpq5 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY service/pyproject.toml service/uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY training ./training

CMD ["python", "training/train.py"]

RUN mkdir -p /models \
    && chown 50000:0 /models \
    && chmod 775 /models