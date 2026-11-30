FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["celery", "-A", "packages.core.celery_app:celery_app", "worker", "-Q", "ai_io", "--concurrency=4", "--loglevel=info", "-n", "ai@%h"]