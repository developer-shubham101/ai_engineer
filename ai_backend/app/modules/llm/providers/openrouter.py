"""OpenRouter provider implementation using its OpenAI-compatible API."""

import logging
import os
import time
from typing import Union, List, Dict, Any, Optional

from openai import AsyncOpenAI

from app.modules.llm.interfaces import ILLMProvider, LLMResponse

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct:free"


class OpenRouterLLMProvider(ILLMProvider):
    """OpenRouter LLM provider (access to many hosted models via one API key)."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
        self.provider_name = "openrouter"
        api_key = os.getenv("OPENROUTER_API_KEY")
        self.client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key) if api_key else None

    async def generate(self, prompt: Union[str, List[Dict[str, str]]], max_tokens: int = 256, temperature: float = 0.1, **kwargs) -> LLMResponse:
        """Generate a response. Accepts a string prompt or a list of message dicts."""
        if self.client is None:
            raise ConnectionError("OpenRouter API key not found. Set OPENROUTER_API_KEY environment variable.")

        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        start = time.time()

        try:
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as e:
            logger.exception("OpenRouter API call failed: %s", e)
            raise ConnectionError(f"OpenRouter API call failed: {e}")

        choice = response.choices[0]
        usage = response.usage
        duration_ms = (time.time() - start) * 1000
        logger.debug("OpenRouter response: model=%s duration_ms=%.1f", self.model_name, duration_ms)

        return LLMResponse(
            text=choice.message.content or "",
            metadata={"model": self.model_name, "provider": self.provider_name, "duration_ms": duration_ms},
            usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            } if usage else None,
            finish_reason=choice.finish_reason,
        )

    def get_provider_name(self) -> str:
        return self.provider_name

    def get_model_name(self) -> str:
        return self.model_name

    def is_available(self) -> bool:
        return self.client is not None

    def get_max_context_length(self) -> int:
        return 4096
