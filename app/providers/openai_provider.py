from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider implementation (stub / mock for now)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        # Stub implementation returning a mock response
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or "gpt-4o-mini"
        
        content = f"[OpenAI Mock Response] Echoing prompt: '{prompt_text}' using model {model}"
        
        return GenerationResponse(
            id=f"openai-gen-{id(request)}",
            provider="openai",
            model=model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=15,
                total_tokens=25,
                estimated_cost_usd=0.0003
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        chunks = [
            "[OpenAI Stream] ",
            f"Streaming response for: '{prompt_text}' ",
            "using gpt-4o-mini."
        ]
        for chunk in chunks:
            yield chunk
