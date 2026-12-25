from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, ToolCall


class GeminiMockProvider(BaseLLMProvider):
    """Google Gemini Mock LLM provider implementation for testing and development."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GEMINI_API_KEY

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)
        
        tool_calls = None
        content = f"[Gemini Mock Provider] Echoing prompt: '{prompt}' using model {model_name}"

        if request.tools:
            tool_def = request.tools[0]
            args = {"ticker": "AAPL"} if "ticker" in tool_def.name or "stock" in tool_def.name.lower() else {"location": "New York", "unit": "fahrenheit"}
            tool_calls = [
                ToolCall(
                    id="call_gemini_mock_456",
                    name=tool_def.name,
                    arguments=args
                )
            ]
            content = f"Calling tool {tool_def.name}"

        return GenerationResponse(
            id=f"gemini-mock-{id(request)}",
            provider="gemini",
            model=model_name,
            content=content,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=TokenUsage(
                prompt_tokens=12,
                completion_tokens=18,
                total_tokens=30,
                estimated_cost_usd=0.0002
            ),
            correlation_id="mock-correlation-id",
            tool_calls=tool_calls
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



