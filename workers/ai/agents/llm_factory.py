from __future__ import annotations

import logging
from typing import Any, TypeVar
from pydantic import BaseModel

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from packages.core.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for cost observability
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.7-flash": (0.15, 0.60),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.1-pro-preview": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def _build_model(model_name: str, temperature: float = 0.1) -> BaseChatModel:
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")
        from langchain_google_genai import ChatGoogleGenerativeAI

        fallback_setting = getattr(settings, "llm_fallback_model", None)
        candidate_models: list[str] = []
        for m in [
            model_name,
            fallback_setting,
            "gemini-3.6-flash",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
        ]:
            if m and m.startswith("gemini-") and m not in candidate_models:
                candidate_models.append(m)

        clients = [
            ChatGoogleGenerativeAI(
                model=m,
                google_api_key=settings.gemini_api_key,
                temperature=temperature,
                thinking_level="low",
                timeout=45,
                max_retries=1,
            )
            for m in candidate_models
        ]
        if len(clients) > 1:
            return clients[0].with_fallbacks(clients[1:])
        return clients[0]

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured in .env")
        try:
            from importlib import import_module

            ChatOpenAI = import_module("langchain_openai").ChatOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The langchain-openai package is required for the OpenAI provider. "
                "Install it with: pip install langchain-openai"
            ) from exc

        return ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key,
            temperature=temperature,
            timeout=35.0,
            max_retries=1,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}. Use 'gemini' or 'openai'.")


def get_fast_llm() -> tuple[BaseChatModel, str]:
    settings = get_settings()
    return _build_model(settings.llm_fast_model, temperature=0.1), settings.llm_fast_model


def get_judge_llm() -> tuple[BaseChatModel, str]:
    settings = get_settings()
    return _build_model(settings.llm_judge_model, temperature=0.0), settings.llm_judge_model


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.30, 1.20))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def _call_once(
    llm: BaseChatModel,
    model_name: str,
    schema: type[T],
    messages: list[BaseMessage],
) -> tuple[T, dict[str, Any]]:
    structured = llm.with_structured_output(schema, include_raw=True)
    response = structured.invoke(messages)

    parsed: T | None = response.get("parsed")
    raw = response.get("raw")
    parsing_error = response.get("parsing_error")

    if parsed is None:
        raise RuntimeError(f"Structured output parsing failed ({model_name}): {parsing_error}")

    usage_meta = getattr(raw, "usage_metadata", None) or {}
    in_toks = int(usage_meta.get("input_tokens", 0) or 0)
    out_toks = int(usage_meta.get("output_tokens", 0) or 0)

    return parsed, {
        "model": model_name,
        "input_tokens": in_toks,
        "output_tokens": out_toks,
        "cost_usd": estimate_cost_usd(model_name, in_toks, out_toks),
    }


def invoke_structured(
    llm: BaseChatModel,
    model_name: str,
    schema: type[T],
    messages: list[BaseMessage],
) -> tuple[T, dict[str, Any]]:
    """Invoke structured output with automatic fallback on 503/429/timeout spikes."""
    settings = get_settings()
    try:
        return _call_once(llm, model_name, schema, messages)
    except Exception as primary_err:
        fb_name = settings.llm_fallback_model.strip()
        if not fb_name or fb_name == model_name:
            raise

        logger.warning(
            "Primary model '%s' failed (%s). Failing over to '%s'.",
            model_name,
            str(primary_err)[:200],
            fb_name,
        )
        fb_llm = _build_model(fb_name, temperature=0.1)
        return _call_once(fb_llm, fb_name, schema, messages)