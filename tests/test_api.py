import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
from app.models import GenerateRequest, Message
from app.providers.factory import LLMFactory
from app.providers.openai_provider import OpenAIProvider
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.groq_provider import GroqProvider
from app.providers.gemini_provider import GeminiProvider

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "day3-llm-integration"


def test_settings_loaded():
    assert settings.APP_ENV is not None
    assert isinstance(settings.PORT, int)
    assert settings.DEFAULT_PROVIDER == "groq"
    assert settings.DEFAULT_GROQ_MODEL == "llama-3.3-70b-versatile"


def test_generate_request_validation():
    # Valid request
    req = GenerateRequest(prompt="Hello, world!", provider="groq", temperature=0.7)
    assert req.prompt == "Hello, world!"
    assert req.provider == "groq"

    # Invalid temperature should raise validation error via Pydantic
    with pytest.raises(Exception):
        GenerateRequest(prompt="Test", temperature=3.0)


def test_factory_returns_openai():
    provider = LLMFactory.get_provider("openai")
    assert isinstance(provider, OpenAIProvider)


def test_factory_returns_anthropic():
    provider = LLMFactory.get_provider("anthropic")
    assert isinstance(provider, AnthropicProvider)


def test_factory_returns_groq():
    provider = LLMFactory.get_provider("groq")
    assert isinstance(provider, GroqProvider)


def test_factory_returns_gemini():
    provider = LLMFactory.get_provider("gemini")
    assert isinstance(provider, GeminiProvider)


def test_factory_default_provider():
    provider = LLMFactory.get_provider()
    assert isinstance(provider, GroqProvider)


def test_factory_invalid_provider():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMFactory.get_provider("invalid-provider")


@pytest.mark.asyncio
async def test_openai_provider_generate():
    provider = OpenAIProvider()
    request = GenerateRequest(prompt="Hello OpenAI", provider="openai")
    response = await provider.generate(request)
    assert response.provider == "openai"
    assert "OpenAI Mock Response" in response.content
    assert response.usage.total_tokens == 25


@pytest.mark.asyncio
async def test_anthropic_provider_generate():
    provider = AnthropicProvider()
    request = GenerateRequest(prompt="Hello Anthropic", provider="anthropic")
    response = await provider.generate(request)
    assert response.provider == "anthropic"
    assert "Anthropic Mock Response" in response.content
    assert response.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_groq_provider_generate():
    provider = GroqProvider()
    request = GenerateRequest(prompt="Hello Groq", provider="groq")
    response = await provider.generate(request)
    assert response.provider == "groq"
    assert "Groq Mock Response" in response.content
    assert response.usage.total_tokens == 20


@pytest.mark.asyncio
async def test_gemini_provider_generate():
    provider = GeminiProvider()
    request = GenerateRequest(prompt="Hello Gemini", provider="gemini")
    response = await provider.generate(request)
    assert response.provider == "gemini"
    assert "Gemini Mock Response" in response.content
    assert response.usage.total_tokens == 23


@pytest.mark.asyncio
async def test_openai_provider_stream():
    provider = OpenAIProvider()
    request = GenerateRequest(prompt="Stream test", provider="openai")
    chunks = []
    async for chunk in provider.stream(request):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert "OpenAI Stream" in "".join(chunks)




