from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    langgraph_db_uri: str

    celery_broker_url: str
    celery_result_backend: str
    redis_pubsub_url: str

    s3_endpoint_url: str
    s3_public_endpoint_url: str = ""
    s3_access_key: str
    s3_secret_key: str
    s3_bucket: str
    s3_region: str = "us-east-1"

    max_upload_bytes: int = 524_288_000
    presign_expiry_seconds: int = 900

    # STT configuration
    stt_provider: str = "deepgram"
    stt_fallback_provider: str = "sarvam"
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"
    sarvam_api_key: str = ""
    sarvam_model: str = "saaras:v4"
    sarvam_mode: str = "codemix"

    stt_chunk_target_sec: float = 24.0
    stt_chunk_max_sec: float = 28.0

    # LLM / Agent configuration
    llm_provider: str = "gemini"  # gemini | openai
    llm_fast_model: str = "gemini-3.5-flash-lite"
    llm_judge_model: str = "gemini-3.8-flash"
    llm_fallback_model: str = "gemini-3.5-flash"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    agent_max_retries: int = 2
    agent_pass_score: float = 4.0

    # Pre-deploy guardrails & cloud storage settings
    max_upload_size_mb: int = 50
    demo_access_code: str = ""
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()