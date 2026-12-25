import json
from typing import AsyncIterator, List
from groq import AsyncGroq
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, Message


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider implementation using official AsyncGroq SDK."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GROQ_API_KEY
        self.client = AsyncGroq(api_key=self.api_key)

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model = request.model or settings.DEFAULT_GROQ_MODEL
        messages = self._prepare_messages(request)

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature if request.temperature is not None else 0.7,
            "max_tokens": request.max_tokens,
        }

        if request.response_schema:
            kwargs["response_format"] = {"type": "json_object"}
            messages.append({
                "role": "system",
                "content": f"Please respond strictly in JSON format matching this JSON schema: {json.dumps(request.response_schema)}"
            })

        response = await self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        usage = response.usage

        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)
        
        estimated_cost = (prompt_tokens * 0.00000005) + (completion_tokens * 0.00000008)

        content = choice.message.content or ""
        structured_data = None
        if request.response_schema:
            try:
                structured_data = json.loads(content)
            except Exception:
                structured_data = {"raw_content": content}

        return GenerationResponse(
            id=response.id,
            provider="groq",
            model=model,
            content=content,
            finish_reason=choice.finish_reason or "stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=round(estimated_cost, 6)
            ),
            correlation_id=response.id,
            structured_data=structured_data
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        model = request.model or settings.DEFAULT_GROQ_MODEL
        messages = self._prepare_messages(request)

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature if request.temperature is not None else 0.7,
            "max_tokens": request.max_tokens,
            "stream": True
        }

        if request.response_schema:
            kwargs["response_format"] = {"type": "json_object"}
            messages.append({
                "role": "system",
                "content": f"Please respond strictly in JSON format matching this JSON schema: {json.dumps(request.response_schema)}"
            })

        stream_response = await self.client.chat.completions.create(**kwargs)

        async for chunk in stream_response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content




