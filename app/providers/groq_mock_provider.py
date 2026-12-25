from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class GroqMockProvider(BaseLLMProvider):
    """Groq Mock LLM provider implementation for testing and development."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GROQ_API_KEY

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or settings.DEFAULT_GROQ_MODEL
        
        content = f"[Groq Mock Provider] Echoing prompt: '{prompt_text}' using model {model}"
        
        return GenerationResponse(
            id=f"groq-mock-{id(request)}",
            provider="groq",
            model=model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=15,
                total_tokens=25,
                estimated_cost_usd=0.0001
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or settings.DEFAULT_GROQ_MODEL
        chunks = [
            "[Groq Mock Stream] ",
            f"Streaming response for: '{prompt_text}' ",
            f"using {model}."
        ]
        for chunk in chunks:
            yield chunk
