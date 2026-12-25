import time
import logging
from typing import AsyncIterator
from app.providers.factory import LLMFactory
from app.config import settings
from app.models import GenerateRequest, GenerationResponse
from app.database import AsyncSessionLocal
from app.db_models import LLMUsageLog

logger = logging.getLogger(__name__)


class LLMService:
    """Enterprise LLM Service with PostgreSQL usage tracking and cost observability."""

    _failure_counts: dict[str, int] = {"groq": 0, "gemini": 0}
    _circuit_open_until: dict[str, float] = {"groq": 0.0, "gemini": 0.0}

    @staticmethod
    async def _log_usage(
        gen_id: str, correlation_id: str | None, provider: str, model: str,
        prompt_tokens: int, completion_tokens: int, total_tokens: int,
        estimated_cost_usd: float, latency_ms: float, status: str = "success", error_message: str | None = None
    ) -> None:
        try:
            async with AsyncSessionLocal() as session:
                log_entry = LLMUsageLog(
                    id=gen_id, correlation_id=correlation_id, provider=provider, model=model,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens,
                    estimated_cost_usd=estimated_cost_usd, latency_ms=round(latency_ms, 2), status=status, error_message=error_message
                )
                session.add(log_entry)
                await session.commit()
        except Exception as db_err:
            logger.error(f"Failed to persist LLM usage log: {db_err}")

    @staticmethod
    def _check_circuit(provider_name: str) -> bool:
        return LLMService._circuit_open_until.get(provider_name, 0.0) > time.time()

    @staticmethod
    def _record_failure(provider_name: str):
        LLMService._failure_counts[provider_name] = LLMService._failure_counts.get(provider_name, 0) + 1
        if LLMService._failure_counts[provider_name] >= settings.CIRCUIT_BREAKER_THRESHOLD:
            LLMService._circuit_open_until[provider_name] = time.time() + settings.CIRCUIT_BREAKER_RECOVERY_SECONDS

    @staticmethod
    def _record_success(provider_name: str):
        LLMService._failure_counts[provider_name] = 0

    @staticmethod
    async def generate(request: GenerateRequest) -> GenerationResponse:
        primary_name = (request.provider or settings.DEFAULT_PROVIDER).lower().strip()
        correlation_id = f"corr-{id(request)}"
        start_time = time.time()

        if LLMService._check_circuit(primary_name):
            raise RuntimeError(f"Circuit breaker is OPEN for '{primary_name}'.")

        try:
            provider = LLMFactory.get_provider(primary_name)
            response = await provider.generate(request)
            elapsed_ms = (time.time() - start_time) * 1000
            LLMService._record_success(primary_name)
            await LLMService._log_usage(
                response.id, correlation_id, primary_name, response.model,
                response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens,
                response.usage.estimated_cost_usd, elapsed_ms, "success"
            )
            return response
        except Exception as primary_err:
            elapsed_ms = (time.time() - start_time) * 1000
            LLMService._record_failure(primary_name)
            if not settings.ENABLE_FALLBACK:
                await LLMService._log_usage(
                    f"err-{id(request)}", correlation_id, primary_name, request.model or settings.DEFAULT_GROQ_MODEL,
                    0, 0, 0, 0.0, elapsed_ms, "error", str(primary_err)
                )
                raise primary_err

            fallback_name = "gemini" if primary_name == "groq" else "groq"
            fallback_start = time.time()
            try:
                fallback_provider = LLMFactory.get_provider(fallback_name)
                fallback_req = request.model_copy(update={"provider": fallback_name, "model": settings.DEFAULT_GEMINI_MODEL if fallback_name == "gemini" else settings.DEFAULT_GROQ_MODEL})
                response = await fallback_provider.generate(fallback_req)
                fallback_elapsed_ms = (time.time() - fallback_start) * 1000
                LLMService._record_success(fallback_name)
                await LLMService._log_usage(
                    response.id, correlation_id, fallback_name, response.model,
                    response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens,
                    response.usage.estimated_cost_usd, fallback_elapsed_ms, "success"
                )
                return response
            except Exception as fallback_err:
                fallback_elapsed_ms = (time.time() - fallback_start) * 1000
                await LLMService._log_usage(
                    f"err-{id(request)}", correlation_id, fallback_name, request.model or settings.DEFAULT_GEMINI_MODEL,
                    0, 0, 0, 0.0, fallback_elapsed_ms, "error", str(fallback_err)
                )
                raise primary_err

    @staticmethod
    async def stream(request: GenerateRequest) -> AsyncIterator[str]:
        primary_name = (request.provider or settings.DEFAULT_PROVIDER).lower().strip()
        provider = LLMFactory.get_provider(primary_name)
        async for chunk in provider.stream(request):
            yield chunk

