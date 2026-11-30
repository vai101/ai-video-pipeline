from __future__ import annotations

import httpx

from workers.ai.stt.base import ChunkTranscript, RawWord, STTProvider, STTProviderError

# Nova-3 pre-recorded multilingual rate ($0.0052 / min)
DEEPGRAM_MULTILINGUAL_USD_PER_MIN = 0.0052


class DeepgramSTTProvider(STTProvider):
    name = "deepgram"

    def __init__(self, api_key: str, model: str = "nova-3"):
        if not api_key:
            raise STTProviderError("DEEPGRAM_API_KEY is not configured.", retryable=False)
        self.api_key = api_key
        self.model_version = model

    def transcribe_wav_bytes(self, audio_bytes: bytes, duration_sec: float) -> ChunkTranscript:
        params = {
            "model": self.model_version,
            "language": "multi",
            "smart_format": "true",
            "punctuate": "true",
            "filler_words": "true",
            "diarize_model": "latest",
        }
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav",
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    "https://api.deepgram.com/v1/listen",
                    params=params,
                    headers=headers,
                    content=audio_bytes,
                )
        except httpx.TimeoutException as exc:
            raise STTProviderError(f"Deepgram timeout: {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise STTProviderError(f"Deepgram transport error: {exc}", retryable=True) from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            raise STTProviderError(
                f"Deepgram transient HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=True,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise STTProviderError(
                f"Deepgram HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=False,
                status_code=resp.status_code,
            )

        data = resp.json()
        channels = data.get("results", {}).get("channels", [])
        if not channels:
            return ChunkTranscript(
                provider=self.name,
                model_version=self.model_version,
                language="multi",
                words=[],
                estimated_cost_usd=round((duration_sec / 60.0) * DEEPGRAM_MULTILINGUAL_USD_PER_MIN, 6),
            )

        alt = channels[0].get("alternatives", [{}])[0]
        detected_langs = alt.get("languages") or []
        language = detected_langs[0] if detected_langs else "multi"

        words: list[RawWord] = []
        for w in alt.get("words", []):
            token = (w.get("punctuated_word") or w.get("word") or "").strip()
            if not token:
                continue
            words.append(
                RawWord(
                    text=token,
                    start=round(float(w.get("start", 0.0)), 3),
                    end=round(float(w.get("end", 0.0)), 3),
                    confidence=round(float(w.get("confidence", 1.0)), 4),
                    speaker=int(w["speaker"]) if w.get("speaker") is not None else None,
                )
            )

        return ChunkTranscript(
            provider=self.name,
            model_version=self.model_version,
            language=language,
            words=words,
            estimated_cost_usd=round((duration_sec / 60.0) * DEEPGRAM_MULTILINGUAL_USD_PER_MIN, 6),
        )