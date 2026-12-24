from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class AnthropicProvider(BaseLLMProvider):
    """Anthropic LLM provider implementation (stub / mock for now)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or "claude-3-haiku"
        
        content = f"[Anthropic Mock Response] Echoing prompt: '{prompt_text}' using model {model}"
        
        return GenerationResponse(
            id=f"anthropic-gen-{id(request)}",
            provider="anthropic",
            model=model,
            content=content,
            finish_reason="end_turn",
            usage=TokenUsage(
                prompt_tokens=12,
                completion_tokens=18,
                total_tokens=30,
                estimated_cost_usd=0.0004
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        chunks = [
            "[Anthropic Stream] ",
            f"Streaming response for: '{prompt_text}' ",
            "using claude-3-haiku."
        ]
        for chunk in chunks:
            yield chunk
