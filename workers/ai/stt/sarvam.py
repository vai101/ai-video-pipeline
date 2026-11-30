from __future__ import annotations

import httpx

from workers.ai.stt.base import ChunkTranscript, RawWord, STTProvider, STTProviderError

# Saaras v4 REST rate (~₹0.49/min ≈ $0.0058/min)
SARVAM_USD_PER_MIN = 0.0058


def _distribute_phrase_to_words(phrase: str, start: float, end: float) -> list[RawWord]:
    """Distribute a phrase's [start, end] span across its whitespace-delimited words."""
    tokens = [t for t in phrase.strip().split() if t]
    if not tokens:
        return []

    span = max(end - start, 0.05)
    weights = [max(len(t), 1) for t in tokens]
    total_weight = sum(weights)

    words: list[RawWord] = []
    cursor = start
    for i, (tok, w) in enumerate(zip(tokens, weights)):
        tok_dur = span * (w / total_weight)
        tok_end = end if i == len(tokens) - 1 else cursor + tok_dur
        words.append(
            RawWord(
                text=tok,
                start=round(cursor, 3),
                end=round(max(tok_end, cursor + 0.02), 3),
                confidence=0.90,  # Sarvam REST does not expose per-word confidence
                speaker=None,
            )
        )
        cursor = tok_end
    return words


class SarvamSTTProvider(STTProvider):
    name = "sarvam"

    def __init__(self, api_key: str, model: str = "saaras:v4", mode: str = "codemix"):
        if not api_key:
            raise STTProviderError("SARVAM_API_KEY is not configured.", retryable=False)
        self.api_key = api_key
        self.model_version = f"{model}:{mode}"
        self.model = model
        self.mode = mode

    def transcribe_wav_bytes(self, audio_bytes: bytes, duration_sec: float) -> ChunkTranscript:
        headers = {"api-subscription-key": self.api_key}
        files = {"file": ("chunk.wav", audio_bytes, "audio/wav")}
        form_data = {
            "model": self.model,
            "mode": self.mode,
            "language_code": "unknown",
            "with_timestamps": "true",
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers=headers,
                    files=files,
                    data=form_data,
                )
        except httpx.TimeoutException as exc:
            raise STTProviderError(f"Sarvam timeout: {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise STTProviderError(f"Sarvam transport error: {exc}", retryable=True) from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            raise STTProviderError(
                f"Sarvam transient HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=True,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise STTProviderError(
                f"Sarvam HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=False,
                status_code=resp.status_code,
            )

        data = resp.json()
        language = data.get("language_code") or "hi-IN"
        ts = data.get("timestamps") or {}

        phrases = ts.get("words") or []
        starts = ts.get("start_time_seconds") or []
        ends = ts.get("end_time_seconds") or []

        words: list[RawWord] = []
        if phrases and len(phrases) == len(starts) == len(ends):
            for phrase, s, e in zip(phrases, starts, ends):
                words.extend(_distribute_phrase_to_words(str(phrase), float(s), float(e)))
        elif data.get("transcript"):
            # Graceful fallback if timestamps object is absent on very short utterances
            words.extend(
                _distribute_phrase_to_words(str(data["transcript"]), 0.0, max(duration_sec, 0.2))
            )

        return ChunkTranscript(
            provider=self.name,
            model_version=self.model_version,
            language=language,
            words=words,
            estimated_cost_usd=round((duration_sec / 60.0) * SARVAM_USD_PER_MIN, 6),
        )