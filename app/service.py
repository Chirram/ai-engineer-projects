from app.providers.factory import LLMFactory

class LLMService:
    """Enterprise LLM Service implementing business logic, strategy resolution via LLMFactory,
    timeouts, circuit breaker state, and transparent cross-provider fallback.
    """

    _failure_counts: dict[str, int] = {"groq": 0, "gemini": 0}
    _circuit_open_until: dict[str, float] = {"groq": 0.0, "gemini": 0.0}

    @staticmethod
    def _check_circuit(provider_name: str) -> bool:
        import time
        if LLMService._circuit_open_until.get(provider_name, 0.0) > time.time():
            return True
        return False

    @staticmethod
    def _record_failure(provider_name: str):
        import time
        LLMService._failure_counts[provider_name] = LLMService._failure_counts.get(provider_name, 0) + 1
        if LLMService._failure_counts[provider_name] >= settings.CIRCUIT_BREAKER_THRESHOLD:
            LLMService._circuit_open_until[provider_name] = time.time() + settings.CIRCUIT_BREAKER_RECOVERY_SECONDS
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Circuit breaker tripped for provider '{provider_name}'! Open for {settings.CIRCUIT_BREAKER_RECOVERY_SECONDS}s.")

    @staticmethod
    def _record_success(provider_name: str):
        LLMService._failure_counts[provider_name] = 0

    @staticmethod
    async def generate(request: GenerateRequest) -> GenerationResponse:
        primary_name = (request.provider or settings.DEFAULT_PROVIDER).lower().strip()
        
        if LLMService._check_circuit(primary_name):
            raise RuntimeError(f"Circuit breaker is OPEN for provider '{primary_name}'.")

        try:
            provider = LLMFactory.get_provider(primary_name)
            response = await provider.generate(request)
            LLMService._record_success(primary_name)
            return response
        except Exception as primary_err:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Primary provider '{primary_name}' failed ({primary_err}).")
            LLMService._record_failure(primary_name)

            if not settings.ENABLE_FALLBACK:
                raise primary_err

            # Determine fallback provider
            fallback_name = "gemini" if primary_name == "groq" else "groq"
            logger.info(f"Attempting fallback from '{primary_name}' to '{fallback_name}'.")

            if LLMService._check_circuit(fallback_name):
                raise RuntimeError(f"Fallback provider '{fallback_name}' circuit breaker is also OPEN.") from primary_err

            try:
                fallback_provider = LLMFactory.get_provider(fallback_name)
                fallback_req = request.model_copy(update={"provider": fallback_name, "model": settings.DEFAULT_GEMINI_MODEL if fallback_name == "gemini" else settings.DEFAULT_GROQ_MODEL})
                response = await fallback_provider.generate(fallback_req)
                LLMService._record_success(fallback_name)
                return response
            except Exception as fallback_err:
                logger.error(f"Fallback provider '{fallback_name}' also failed: {fallback_err}")
                raise primary_err

    @staticmethod
    async def stream(request: GenerateRequest) -> AsyncIterator[str]:
        primary_name = (request.provider or settings.DEFAULT_PROVIDER).lower().strip()

        if LLMService._check_circuit(primary_name):
            raise RuntimeError(f"Circuit breaker is OPEN for provider '{primary_name}'.")

        try:
            provider = LLMFactory.get_provider(primary_name)
            async for chunk in provider.stream(request):
                yield chunk
            LLMService._record_success(primary_name)
        except Exception as primary_err:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Primary provider '{primary_name}' stream failed ({primary_err}).")
            LLMService._record_failure(primary_name)

            if not settings.ENABLE_FALLBACK:
                raise primary_err

            fallback_name = "gemini" if primary_name == "groq" else "groq"
            logger.info(f"Attempting stream fallback from '{primary_name}' to '{fallback_name}'.")

            if LLMService._check_circuit(fallback_name):
                raise RuntimeError(f"Fallback provider '{fallback_name}' circuit breaker is also OPEN.") from primary_err

            try:
                fallback_provider = LLMFactory.get_provider(fallback_name)
                fallback_req = request.model_copy(update={"provider": fallback_name, "model": settings.DEFAULT_GEMINI_MODEL if fallback_name == "gemini" else settings.DEFAULT_GROQ_MODEL})
                async for chunk in fallback_provider.stream(fallback_req):
                    yield chunk
                LLMService._record_success(fallback_name)
            except Exception as fallback_err:
                logger.error(f"Fallback provider '{fallback_name}' stream also failed: {fallback_err}")
                raise primary_err
