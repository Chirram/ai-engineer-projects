from app.config import settings
from app.providers.base import BaseLLMProvider
from app.providers.groq_provider import GroqProvider
from app.providers.gemini_provider import GeminiProvider
from app.providers.groq_mock_provider import GroqMockProvider
from app.providers.gemini_mock_provider import GeminiMockProvider


class LLMFactory:
    """Factory class to instantiate LLM providers based on configuration and feature flags."""

    @staticmethod
    def get_provider(provider_name: str | None = None) -> BaseLLMProvider:
        name = (provider_name or settings.DEFAULT_PROVIDER).lower().strip()

        if settings.USE_MOCK_PROVIDERS:
            if name == "groq":
                return GroqMockProvider(api_key=settings.GROQ_API_KEY)
            elif name == "gemini":
                return GeminiMockProvider(api_key=settings.GEMINI_API_KEY)
            else:
                raise ValueError(f"Unsupported mock LLM provider: '{provider_name}'.")

        if name == "groq":
            return GroqProvider(api_key=settings.GROQ_API_KEY)
        elif name == "gemini":
            return GeminiProvider(api_key=settings.GEMINI_API_KEY)
        else:
            raise ValueError(f"Unsupported LLM provider: '{provider_name}'. Supported providers: 'groq', 'gemini'.")




