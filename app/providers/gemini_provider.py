from typing import AsyncIterator, List
from app.providers.base import BaseLLMProvider
from app.config import settings
from app.models import GenerateRequest, GenerationResponse, TokenUsage, ToolCall


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider implementation using official Google GenAI SDK (with lazy import)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.GEMINI_API_KEY
        try:
            import google.generativeai as genai
            if self.api_key:
                genai.configure(api_key=self.api_key)
            self._genai = genai
        except Exception:
            self._genai = None

    def _prepare_prompt(self, request: GenerateRequest) -> str | List[str]:
        if request.prompt:
            return request.prompt
        elif request.messages:
            transcript = []
            for msg in request.messages:
                role = "User" if msg.role == "user" else ("Assistant" if msg.role == "assistant" else "System")
                transcript.append(f"{role}: {msg.content}")
            return "\n".join(transcript)
        return "Hello"

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)

        if not self._genai:
            raise RuntimeError("google.generativeai SDK is not installed or failed to initialize.")

        generation_config = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["max_output_tokens"] = request.max_tokens

        # Configure tools for Gemini if provided
        tools_param = None
        if request.tools:
            tools_param = [
                {
                    "function_declarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.parameters,
                        }
                        for tool in request.tools
                    ]
                }
            ]

        gemini_model = self._genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config if generation_config else None,
            tools=tools_param
        )

        import asyncio
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: gemini_model.generate_content(prompt)
        )

        content = response.text if response and hasattr(response, "text") else ""
        
        tool_calls = None
        finish_reason = "stop"
        
        # Check if Gemini response includes function calls
        try:
            if response and hasattr(response, "candidates") and response.candidates:
                candidate = response.candidates[0]
                if candidate.finish_reason:
                    finish_reason = str(candidate.finish_reason)
                if hasattr(candidate, "content") and candidate.content and candidate.content.parts:
                    for part in candidate.content.parts:
                        if hasattr(part, "function_call") and part.function_call:
                            fc = part.function_call
                            if tool_calls is None:
                                tool_calls = []
                            args_dict = dict(fc.args) if hasattr(fc, "args") else {}
                            tool_calls.append(
                                ToolCall(
                                    id=f"gemini_call_{id(fc)}",
                                    name=fc.name,
                                    arguments=args_dict
                                )
                            )
                            finish_reason = "tool_calls"
        except Exception:
            pass

        prompt_tokens = len(prompt.split()) * 2
        completion_tokens = len(content.split()) * 2
        total_tokens = prompt_tokens + completion_tokens
        estimated_cost = (prompt_tokens * 0.000000075) + (completion_tokens * 0.0000003)

        return GenerationResponse(
            id=f"gemini-gen-{id(request)}",
            provider="gemini",
            model=model_name,
            content=content,
            finish_reason=finish_reason,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=round(estimated_cost, 6)
            ),
            correlation_id="gemini-corr-id",
            tool_calls=tool_calls
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        model_name = request.model or settings.DEFAULT_GEMINI_MODEL
        prompt = self._prepare_prompt(request)

        if not self._genai:
            raise RuntimeError("google.generativeai SDK is not installed or failed to initialize.")

        generation_config = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["max_output_tokens"] = request.max_tokens

        gemini_model = self._genai.GenerativeModel(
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





