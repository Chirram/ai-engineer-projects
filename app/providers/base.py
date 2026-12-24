from abc import ABC, abstractmethod
from typing import AsyncIterator, List
from app.models import GenerateRequest, GenerationResponse


class BaseLLMProvider(ABC):
    """Abstract base class (interface) for LLM providers.

    Equivalent to a Java interface or Spring service interface (e.g., LLMService)
    implementing the Strategy design pattern for OpenAI, Anthropic, etc.
    """

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        """Generate a complete response for the given request.

        Args:
            request: Standardized GenerateRequest containing prompt/messages, model, temperature, etc.

        Returns:
            Standardized GenerationResponse containing content, token usage, and metadata.
        """
        pass

    @abstractmethod
    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        """Stream chunks of text response for the given request using SSE.

        Args:
            request: Standardized GenerateRequest.

        Yields:
            String chunks of generated text as they arrive from the provider.
        """
        pass
