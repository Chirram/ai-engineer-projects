from typing import Literal, Dict, Any, Type, List
from pydantic import BaseModel, Field, conint, confloat


class Message(BaseModel):
    """Represents a chat message in a conversation."""

    role: Literal["system", "user", "assistant", "tool"] = Field(
        ..., description="The role of the message author"
    )
    content: str = Field(..., min_length=1, description="The content of the message")
    name: str | None = Field(None, description="Name of the tool/function (if role is tool)")


class ToolDefinition(BaseModel):
    """Definition of a tool/function available to the LLM (Phase 10)."""

    name: str = Field(..., description="Name of the function")
    description: str = Field(..., description="Description of what the function does")
    parameters: Dict[str, Any] = Field(..., description="JSON Schema for function parameters")


class ToolCall(BaseModel):
    """Represents a tool call initiated by the LLM."""

    id: str = Field(..., description="Unique tool call identifier")
    name: str = Field(..., description="Name of the function called")
    arguments: Dict[str, Any] = Field(..., description="Arguments passed to the function")


class GenerateRequest(BaseModel):
    """Request payload for text generation / chat completion.

    Equivalent to a Spring Boot @RequestBody DTO with validation annotations.
    """

    prompt: str | None = Field(
        None, description="Simple prompt text (convenience field)"
    )
    messages: list[Message] | None = Field(
        None, description="List of chat messages for conversational history"
    )
    provider: Literal["groq", "gemini"] = Field(
        "groq", description="LLM provider to use ('groq', 'gemini')"
    )
    model: str | None = Field(
        None, description="Model identifier (e.g. 'llama-3.3-70b-versatile', 'gemini-1.5-flash')"
    )
    temperature: confloat(ge=0.0, le=2.0) | None = Field(
        0.7, description="Sampling temperature between 0.0 and 2.0"
    )
    max_tokens: conint(gt=0, le=8192) | None = Field(
        1024, description="Maximum number of tokens to generate"
    )
    stream: bool = Field(False, description="Whether to stream response using SSE")
    response_schema: Dict[str, Any] | None = Field(
        None, description="JSON Schema dictionary for structured output validation (Phase 9)"
    )
    tools: List[ToolDefinition] | None = Field(
        None, description="List of available tools/functions for tool calling (Phase 10)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "Explain quantum computing in 2 sentences.",
                    "provider": "groq",
                    "model": "llama-3.3-70b-versatile",
                    "temperature": 0.7,
                    "max_tokens": 1024,
                    "stream": False
                },
                {
                    "prompt": "Write a short poem about an AI.",
                    "provider": "gemini",
                    "model": "gemini-1.5-flash",
                    "temperature": 0.8,
                    "max_tokens": 512,
                    "stream": True
                }
            ]
        }
    }


class TokenUsage(BaseModel):
    """Token usage statistics for cost calculation and observability."""

    model_config = {"extra": "allow"}

    prompt_tokens: int = Field(0, description="Number of tokens in the prompt")
    completion_tokens: int = Field(0, description="Number of tokens generated")
    total_tokens: int = Field(0, description="Total tokens consumed")
    estimated_cost_usd: float = Field(0.0, description="Estimated cost in USD")


class GenerationResponse(BaseModel):
    """Standardized response model for LLM generation."""

    id: str = Field(..., description="Unique response identifier")
    provider: str = Field(..., description="Provider used ('groq', 'gemini')")
    model: str = Field(..., description="Model used for generation")
    content: str = Field(..., description="Generated text content")
    finish_reason: str = Field("stop", description="Reason generation finished")
    usage: TokenUsage = Field(..., description="Token usage and cost breakdown")
    correlation_id: str = Field(..., description="Request correlation ID for tracing")
    structured_data: Dict[str, Any] | None = Field(
        None, description="Parsed and validated JSON data when response_schema is provided"
    )
    tool_calls: List[ToolCall] | None = Field(
        None, description="List of tool/function calls requested by the LLM (Phase 10)"
    )





