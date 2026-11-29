# One image for production: the Flask API also serves the built frontend.

# --- Stage 1: build the React frontend ---------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: API plus static frontend ---------------------------------------
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STATIC_DIR=/app/static \
    ARTIFACTS_DIR=/app/artifacts
WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY artifacts ./artifacts
COPY --from=frontend /frontend/dist ./static

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
# One worker, so the in-memory rate limits hold; threads, because a check
# mostly waits on SageMaker. The timeout allows for a cold endpoint.
CMD ["sh", "-c", "gunicorn app.server:app --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 8 --timeout 90"]
