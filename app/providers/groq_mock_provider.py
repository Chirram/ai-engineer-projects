import json
from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, ToolCall


class GroqMockProvider(BaseLLMProvider):
    """Groq Mock LLM provider implementation for testing and development."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GROQ_API_KEY

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
        model = request.model or settings.DEFAULT_GROQ_MODEL
        
        tool_calls = None
        content = f"[Groq Mock Provider] Echoing prompt: '{prompt_text}' using model {model}"

        if request.tools:
            tool_def = request.tools[0]
            tool_calls = [
                ToolCall(
                    id="call_mock_123",
                    name=tool_def.name,
                    arguments={"location": "San Francisco", "unit": "celsius"}
                )
            ]
            content = f"Calling tool {tool_def.name}"

        if request.response_schema:
            content = json.dumps({"result": f"Groq Mock structured output for: {prompt_text}", "status": "success"})
        
        structured_data = None
        if request.response_schema:
            try:
                structured_data = json.loads(content)
            except Exception:
                pass

        return GenerationResponse(
            id=f"groq-mock-{id(request)}",
            provider="groq",
            model=model,
            content=content,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=15,
                total_tokens=25,
                estimated_cost_usd=0.0001
            ),
            correlation_id="mock-correlation-id",
            structured_data=structured_data,
            tool_calls=tool_calls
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


