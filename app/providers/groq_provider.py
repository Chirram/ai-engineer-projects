from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider implementation (stub / mock for now)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or settings.DEFAULT_GROQ_MODEL
        
        content = f"[Groq Mock Response] Echoing prompt: '{prompt_text}' using model {model}"
        
        return GenerationResponse(
            id=f"groq-gen-{id(request)}",
            provider="groq",
            model=model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=8,
                completion_tokens=12,
                total_tokens=20,
                estimated_cost_usd=0.0001
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        chunks = [
            "[Groq Stream] ",
            f"Streaming response for: '{prompt_text}' ",
            f"using {settings.DEFAULT_GROQ_MODEL}."
        ]
        for chunk in chunks:
            yield chunk

