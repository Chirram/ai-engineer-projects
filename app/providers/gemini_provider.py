from typing import AsyncIterator, List
import google.generativeai as genai
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider implementation using official Google GenAI SDK."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GEMINI_API_KEY
        if self.api_key and "placeholder" not in self.api_key:
            genai.configure(api_key=self.api_key)

    def _prepare_prompt(self, request: GenerateRequest) -> str | List[str]:
        if request.prompt:
            return request.prompt
        elif request.messages:
            # Combine messages into a conversational transcript format for Gemini
            transcript = []
            for msg in request.messages:
                role = "User" if msg.role == "user" else ("Assistant" if msg.role == "assistant" else "System")
                transcript.append(f"{role}: {msg.content}")
            return "\n".join(transcript)
        return "Hello"

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)

        if not self.api_key or "placeholder" in self.api_key:
            prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
            content = f"[Gemini Mock SDK Response] Echoing prompt: '{prompt_text}' using model {model_name}"
            return GenerationResponse(
                id=f"gemini-sdk-mock-{id(request)}",
                provider="gemini",
                model=model_name,
                content=content,
                finish_reason="stop",
                usage=TokenUsage(
                    prompt_tokens=12,
                    completion_tokens=18,
                    total_tokens=30,
                    estimated_cost_usd=0.0002
                ),
                correlation_id="mock-correlation-id"
            )

        # Configure model parameters
        generation_config = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["max_output_tokens"] = request.max_tokens

        gemini_model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config if generation_config else None
        )

        # Run synchronously in executor since Google GenAI SDK calls are blocking/synchronous in python
        import asyncio
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: gemini_model.generate_content(prompt)
        )

        content = response.text if response and hasattr(response, "text") else ""
        
        # Estimate token usage
        prompt_tokens = len(prompt.split()) * 2
        completion_tokens = len(content.split()) * 2
        total_tokens = prompt_tokens + completion_tokens
        estimated_cost = (prompt_tokens * 0.000000075) + (completion_tokens * 0.0000003)

        return GenerationResponse(
            id=f"gemini-gen-{id(request)}",
            provider="gemini",
            model=model_name,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=round(estimated_cost, 6)
            ),
            correlation_id="gemini-corr-id"
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)

        if not self.api_key or "placeholder" in self.api_key:
            prompt_text = request.prompt or (request.messages[-1].content if request.messages else "Hello")
            chunks = [
                "[Gemini SDK Stream Mock] ",
                f"Streaming response for: '{prompt_text}' ",
                f"using {model_name}."
            ]
            for chunk in chunks:
                yield chunk
            return

        generation_config = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["max_output_tokens"] = request.max_tokens

        gemini_model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config if generation_config else None
        )

        import asyncio
        loop = asyncio.get_running_loop()
        
        def do_stream():
            return gemini_model.generate_content(prompt, stream=True)

        response_stream = await loop.run_in_executor(None, do_stream)

        for chunk in response_stream:
            if chunk.text:
                yield chunk.text

