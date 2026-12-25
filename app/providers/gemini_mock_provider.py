from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class GeminiMockProvider(BaseLLMProvider):
    """Google Gemini Mock LLM provider implementation for testing and development."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GEMINI_API_KEY

    def _prepare_prompt(self, request: GenerateRequest) -> str:
        if request.prompt:
            return request.prompt
        elif request.messages:
            transcript = []
            for msg in request.messages:
                role = "User" if msg.role == "user" else ("Assistant" if msg.role == "assistant" else "System")
                transcript.append(f"{role}: {msg.content}")
            return "\n".join(transcript)
        return "Hello"

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)
        
        content = f"[Gemini Mock Provider] Echoing prompt: '{prompt}' using model {model_name}"
        
        return GenerationResponse(
            id=f"gemini-mock-{id(request)}",
            provider="gemini",
            model=model_name,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=12,
                completion_tokens=18,
                total_tokens=30,
                estimated_cost_usd=0.0002
            ),
            correlation_id="mock-correlation-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)
        chunks = [
            "[Gemini Mock Stream] ",
            f"Streaming response for: '{prompt}' ",
            f"using {model_name}."
        ]
        for chunk in chunks:
            yield chunk
