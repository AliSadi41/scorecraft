# Scoring API for the published demo scorecard: standard library + FastAPI only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/scorecraft/__init__.py src/scorecraft/paths.py src/scorecraft/
COPY src/scorecraft/serving/ src/scorecraft/serving/
COPY models/demo_scorecard.json models/

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "scorecraft.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
