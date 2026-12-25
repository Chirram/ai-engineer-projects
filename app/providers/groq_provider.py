import json
import asyncio
from typing import AsyncIterator, List
from groq import AsyncGroq
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log
import logging
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, Message, ToolCall

logger = logging.getLogger(__name__)


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider implementation using official AsyncGroq SDK with resilience (tenacity retries, timeouts, circuit breaker)."""

    _failure_count: int = 0
    _circuit_open_until: float = 0.0
    _FAILURE_THRESHOLD: int = 5
    _RECOVERY_TIME_SECONDS: float = 30.0

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 30.0) -> None:
        self.api_key = api_key or settings.GROQ_API_KEY
        self.timeout_seconds = timeout_seconds
        self.client = AsyncGroq(api_key=self.api_key, timeout=timeout_seconds)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((Exception,)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True
    )
    async def _call_groq_api(self, kwargs: dict):
        import time
        if GroqProvider._circuit_open_until > time.time():
            raise RuntimeError("Circuit breaker is OPEN for GroqProvider due to consecutive failures.")

        try:
            response = await asyncio.wait_for(
                self.client.chat.completions.create(**kwargs),
                timeout=self.timeout_seconds
            )
            GroqProvider._failure_count = 0
            return response
        except Exception as e:
            GroqProvider._failure_count += 1
            if GroqProvider._failure_count >= GroqProvider._FAILURE_THRESHOLD:
                GroqProvider._circuit_open_until = time.time() + GroqProvider._RECOVERY_TIME_SECONDS
                logger.error(f"Circuit breaker tripped for GroqProvider! Opening for {GroqProvider._RECOVERY_TIME_SECONDS}s.")
            raise e

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model = request.model or settings.DEFAULT_GROQ_MODEL
        messages = self._prepare_messages(request)

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature if request.temperature is not None else 0.7,
            "max_tokens": request.max_tokens,
        }

        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                }
                for tool in request.tools
            ]
            kwargs["tool_choice"] = "auto"

        if request.response_schema and not request.tools:
            kwargs["response_format"] = {"type": "json_object"}
            messages.append({
                "role": "system",
                "content": f"Please respond strictly in JSON format matching this JSON schema: {json.dumps(request.response_schema)}"
            })

        try:
            response = await self._call_groq_api(kwargs)
        except Exception as primary_err:
            logger.warning(f"GroqProvider primary call failed ({primary_err}). Attempting fallback to GeminiProvider.")
            try:
                from app.providers.gemini_provider import GeminiProvider
                gemini_fallback = GeminiProvider(api_key=settings.GEMINI_API_KEY)
                fallback_req = request.model_copy(update={"provider": "gemini", "model": settings.DEFAULT_GEMINI_MODEL})
                return await gemini_fallback.generate(fallback_req)
            except Exception as fallback_err:
                logger.error(f"GroqProvider fallback to GeminiProvider also failed: {fallback_err}")
                raise primary_err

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

        tool_calls = None
        if choice.message.tool_calls:
            tool_calls = []
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except Exception:
                    args = {"raw_arguments": tc.function.arguments}
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args
                    )
                )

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
            structured_data=structured_data,
            tool_calls=tool_calls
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

        try:
            stream_response = await self._call_groq_api(kwargs)
            async for chunk in stream_response:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as primary_err:
            logger.warning(f"GroqProvider stream failed ({primary_err}). Attempting fallback to GeminiProvider stream.")
            from app.providers.gemini_provider import GeminiProvider
            gemini_fallback = GeminiProvider(api_key=settings.GEMINI_API_KEY)
            fallback_req = request.model_copy(update={"provider": "gemini", "model": settings.DEFAULT_GEMINI_MODEL})
            async for chunk in gemini_fallback.stream(fallback_req):
                yield chunk






