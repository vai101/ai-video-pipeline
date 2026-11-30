from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class STTProviderError(RuntimeError):
    """Raised when an STT provider call fails."""

    def __init__(self, message: str, *, retryable: bool = True, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass
class RawWord:
    text: str
    start: float
    end: float
    confidence: float = 1.0
    speaker: int | None = None


@dataclass
class ChunkTranscript:
    provider: str
    model_version: str
    language: str
    words: list[RawWord] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


class STTProvider(ABC):
    name: str
    model_version: str

    @abstractmethod
    def transcribe_wav_bytes(self, audio_bytes: bytes, duration_sec: float) -> ChunkTranscript:
        """Transcribe a <= 30s 16 kHz mono WAV clip and return chunk-local word timings."""