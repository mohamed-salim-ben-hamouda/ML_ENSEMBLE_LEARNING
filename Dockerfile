# ML API used by the n8n workflows and the site (TDSP pipeline for the 16 datasets)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore \
    GIT_PYTHON_REFRESH=quiet \
    PYTHONPATH=/app/src \
    TDSP_ROOT=/app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY site ./site
# DATA, outputs, results and docs are mounted as volumes by docker-compose (see docker-compose.yml)

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "tdsp_ensemble.api:app", "--host", "0.0.0.0", "--port", "8000"]
