# CIL clinical safety service image (FastAPI + in-process ML package).
# Build context is the REPOSITORY ROOT (see docker-compose.yml) so the image can
# include requirements.txt and regenerate the seeded synthetic study.
FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY services/cil-safety/requirements-service.txt /app/requirements-service.txt
RUN pip install -r /app/requirements.txt -r /app/requirements-service.txt

COPY services/cil-safety /app/services/cil-safety
COPY data/fixtures /app/data/fixtures

# Regenerate the fictional study deterministically (seed 42). Planted ground truth is
# deleted from the image: runtime only ever sees the dm/ex/ae/lb inputs.
RUN PYTHONPATH=/app/services/cil-safety python /app/services/cil-safety/ml/data_gen/run_generator.py \
        --seed 42 --output-dir /app/data/synthetic --ground-truth-dir /tmp/ground_truth \
    && rm -rf /tmp/ground_truth

RUN useradd --create-home --uid 10001 cil \
    && mkdir -p /app/var && chown -R cil:cil /app/var
USER cil

WORKDIR /app/services/cil-safety
ENV PYTHONPATH=/app/services/cil-safety \
    DATA_DIR=/app/data/synthetic \
    FIXTURES_DIR=/app/data/fixtures \
    DATABASE_PATH=/app/var/cil_safety.db

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ai/cil-safety/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
