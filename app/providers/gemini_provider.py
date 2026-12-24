from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider implementation (stub / mock for now)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or "gemini-1.5-flash"
        
        content = f"[Gemini Mock Response] Echoing prompt: '{prompt_text}' using model {model}"
        
        return GenerationResponse(
            id=f"gemini-gen-{id(request)}",
            provider="gemini",
            model=model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=9,
                completion_tokens=14,
                total_tokens=23,
                estimated_cost_usd=0.0002
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        chunks = [
            "[Gemini Stream] ",
            f"Streaming response for: '{prompt_text}' ",
            "using gemini-1.5-flash."
        ]
        for chunk in chunks:
            yield chunk
