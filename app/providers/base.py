from abc import ABC, abstractmethod
from typing import AsyncIterator, List, Union
from app.models import GenerateRequest, GenerationResponse


class BaseLLMProvider(ABC):
    """Abstract base class (interface) for LLM providers.

    Equivalent to a Java interface or Spring service interface (e.g., LLMService)
    implementing the Strategy design pattern. Contains shared prompt/message preparation helpers
    to avoid code divergence between production and mock provider implementations.
    """

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        """Generate a complete response for the given request."""
        pass

    @abstractmethod
    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        """Stream chunks of text response for the given request using SSE."""
        pass

    def _prepare_prompt(self, request: GenerateRequest) -> Union[str, List[str]]:
        """Shared utility to prepare prompt or message transcript for Gemini models."""
        if request.prompt:
            return request.prompt
        elif request.messages:
            transcript = []
            for msg in request.messages:
                role = "User" if msg.role == "user" else ("Assistant" if msg.role == "assistant" else "System")
                transcript.append(f"{role}: {msg.content}")
            return "\n".join(transcript)
        return "Hello"

    def _prepare_messages(self, request: GenerateRequest) -> List[dict]:
        """Shared utility to prepare messages for chat completion models (Groq style)."""
        messages = []
        if request.messages:
            for msg in request.messages:
                messages.append({"role": msg.role, "content": msg.content})
        elif request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        else:
            messages.append({"role": "user", "content": "Hello"})
        return messages

