# AI Document Classification & Routing: local demo image (FastAPI + Streamlit, baseline model).
# The model files are NOT copied into the image: docker-compose mounts models/baseline read-only
# (size, and the data licence). The image is the same for the API and the UI; only the command differs.
#
#   docker compose up --build        API on http://localhost:8000/docs, UI on http://localhost:8501
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. libraries first: this layer is rebuilt only when requirements-docker.txt changes
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2. the code and the settings (no data, no models, no secrets: see .dockerignore)
COPY config.yaml ./
COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/

# 3. run as a normal user, not root; logs/ must be writable for the request log (FR-17)
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p logs models \
    && chown -R appuser /app/logs
USER appuser

EXPOSE 8000 8501

# default command: the FastAPI service (docker-compose runs Streamlit with another command)
CMD ["uvicorn", "api:create_app", "--factory", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
