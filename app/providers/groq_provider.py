from typing import AsyncIterator, List
from groq import AsyncGroq
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, Message


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider implementation using official AsyncGroq SDK."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GROQ_API_KEY
        # Initialize official Groq async client
        self.client = AsyncGroq(api_key=self.api_key)

    def _prepare_messages(self, request: GenerateRequest) -> List[dict]:
        messages = []
        if request.messages:
            for msg in request.messages:
                messages.append({"role": msg.role, "content": msg.content})
        elif request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        else:
            messages.append({"role": "user", "content": "Hello"})
        return messages

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model = request.model or settings.DEFAULT_GROQ_MODEL
        messages = self._prepare_messages(request)

        # If using placeholder API key in test / offline mode, fall back to mock response
        if not self.api_key or "placeholder" in self.api_key:
            prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
            content = f"[Groq Mock SDK Response] Echoing prompt: '{prompt_text}' using model {model}"
            return GenerationResponse(
                id=f"groq-sdk-mock-{id(request)}",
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

        # Real SDK call via AsyncGroq
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=request.temperature if request.temperature is not None else 0.7,
            max_tokens=request.max_tokens,
        )

        choice = response.choices[0]
        usage = response.usage

        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)
        
        # Approximate Groq pricing estimation (e.g. $0.05 per 1M input, $0.08 per 1M output for llama-3.3-70b)
        estimated_cost = (prompt_tokens * 0.00000005) + (completion_tokens * 0.00000008)

        return GenerationResponse(
            id=response.id,
            provider="groq",
            model=model,
            content=choice.message.content or "",
            finish_reason=choice.finish_reason or "stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=round(estimated_cost, 6)
            ),
            correlation_id=response.id
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        model = request.model or settings.DEFAULT_GROQ_MODEL
        messages = self._prepare_messages(request)

        if not self.api_key or "placeholder" in self.api_key:
            prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
            chunks = [
                "[Groq SDK Stream Mock] ",
                f"Streaming response for: '{prompt_text}' ",
                f"using {model}."
            ]
            for chunk in chunks:
                yield chunk
            return

        stream_response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=request.temperature if request.temperature is not None else 0.7,
            max_tokens=request.max_tokens,
            stream=True
        )

        async for chunk in stream_response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


