from app.config import settings
from app.providers.base import BaseLLMProvider
from app.providers.openai_provider import OpenAIProvider
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.groq_provider import GroqProvider
from app.providers.gemini_provider import GeminiProvider


class LLMFactory:
    """Factory class to instantiate LLM providers based on request or configuration.

    Equivalent to a Spring @Service or Factory bean creating strategy implementations.
    """

    @staticmethod
    def get_provider(provider_name: str | None = None) -> BaseLLMProvider:
        name = (provider_name or settings.DEFAULT_PROVIDER).lower().strip()

        if name == "openai":
            return OpenAIProvider(api_key=settings.OPENAI_API_KEY)
        elif name == "anthropic":
            return AnthropicProvider(api_key=settings.ANTHROPIC_API_KEY)
        elif name == "groq":
            return GroqProvider(api_key=settings.GROQ_API_KEY)
        elif name == "gemini":
            return GeminiProvider(api_key=settings.GEMINI_API_KEY)
        else:
            raise ValueError(f"Unsupported LLM provider: '{provider_name}'. Supported providers: 'openai', 'anthropic', 'groq', 'gemini'.")


