from celery import Celery
from packages.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "video_pipeline",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "workers.media.tasks",
        "workers.ai.tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    result_expires=3600,
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_routes={
        "workers.media.*": {"queue": "media_cpu"},
        "workers.ai.*": {"queue": "ai_io"},
    },
)