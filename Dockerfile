# ML service of Stockio, started by the docker-compose.yml of the parent folder.
# The trained models are not in the image: they are mounted on /app/models.
FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# OpenMP runtime used by LightGBM.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY stockio ./stockio
# The alert job compares its results with data/raw/ground_truth.
COPY data/raw ./data/raw

RUN useradd --system --no-create-home stockio \
    && mkdir -p models reports data/processed \
    && chown stockio reports data/processed

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib
USER stockio
EXPOSE 8000
# Reachable from the other containers; the port must not be published: the service has no authentication.
CMD ["uvicorn", "stockio.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
