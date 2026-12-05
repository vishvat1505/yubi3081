ARG BASE_IMAGE=python:3.12.8-slim-bookworm
FROM ${BASE_IMAGE}
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock .
RUN pip install --no-cache-dir --disable-pip-version-check --require-hashes -r requirements.lock
COPY config ./config
COPY data ./data
COPY src ./src
RUN mkdir outputs && chown 10001 outputs
USER 10001
EXPOSE 8000
# Runs the whole pipeline, then serves results at http://localhost:8000
CMD ["python", "-m", "market_maker.main", "all", "--quick", "--serve", "--host", "0.0.0.0", "--port", "8000"]
