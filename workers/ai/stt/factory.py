from __future__ import annotations

from packages.core.config import get_settings
from workers.ai.stt.base import STTProvider, STTProviderError
from workers.ai.stt.deepgram import DeepgramSTTProvider
from workers.ai.stt.sarvam import SarvamSTTProvider


def get_stt_provider(provider_name: str | None = None) -> STTProvider:
    settings = get_settings()
    name = (provider_name or settings.stt_provider).strip().lower()

    if name == "deepgram":
        return DeepgramSTTProvider(
            api_key=settings.deepgram_api_key,
            model=settings.deepgram_model,
        )
    if name == "sarvam":
        return SarvamSTTProvider(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_model,
            mode=settings.sarvam_mode,
        )
    raise STTProviderError(f"Unsupported STT provider: {name}", retryable=False)


def get_provider_cache_identity(provider_name: str | None = None) -> tuple[str, str]:
    settings = get_settings()
    name = (provider_name or settings.stt_provider).strip().lower()
    if name == "deepgram":
        return "deepgram", settings.deepgram_model
    if name == "sarvam":
        return "sarvam", f"{settings.sarvam_model}:{settings.sarvam_mode}"
    raise ValueError(f"Unknown STT provider: {name}")