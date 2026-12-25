import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
from app.config import settings
from app.models import GenerateRequest
from app.providers.factory import LLMFactory
from app.providers.groq_mock_provider import GroqMockProvider
from app.providers.gemini_mock_provider import GeminiMockProvider


@pytest.fixture(autouse=True)
def enable_mock_providers():
    """Ensure USE_MOCK_PROVIDERS is True during provider unit tests."""
    original_flag = settings.USE_MOCK_PROVIDERS
    settings.USE_MOCK_PROVIDERS = True
    yield
    settings.USE_MOCK_PROVIDERS = original_flag


def test_factory_returns_groq_mock():
    provider = LLMFactory.get_provider("groq")
    assert isinstance(provider, GroqMockProvider)


def test_factory_returns_gemini_mock():
    provider = LLMFactory.get_provider("gemini")
    assert isinstance(provider, GeminiMockProvider)


def test_factory_default_provider():
    provider = LLMFactory.get_provider()
    assert isinstance(provider, GroqMockProvider)


def test_factory_invalid_provider():
    with pytest.raises(ValueError, match="Unsupported mock LLM provider"):
        LLMFactory.get_provider("invalid-provider")


@pytest.mark.asyncio
async def test_groq_provider_generate():
    provider = LLMFactory.get_provider("groq")
    request = GenerateRequest(prompt="Hello Groq", provider="groq")
    response = await provider.generate(request)
    assert response.provider == "groq"
    assert "Groq Mock Provider" in response.content
    assert response.usage.total_tokens == 25


@pytest.mark.asyncio
async def test_gemini_provider_generate():
    provider = LLMFactory.get_provider("gemini")
    request = GenerateRequest(prompt="Hello Gemini", provider="gemini")
    response = await provider.generate(request)
    assert response.provider == "gemini"
    assert "Gemini Mock Provider" in response.content
    assert response.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_groq_provider_stream():
    provider = LLMFactory.get_provider("groq")
    request = GenerateRequest(prompt="Stream test", provider="groq")
    chunks = []
    async for chunk in provider.stream(request):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert "Groq Mock Stream" in "".join(chunks)


@pytest.mark.asyncio
async def test_gemini_provider_stream():
    provider = LLMFactory.get_provider("gemini")
    request = GenerateRequest(prompt="Stream test", provider="gemini")
    chunks = []
    async for chunk in provider.stream(request):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert "Gemini Mock Stream" in "".join(chunks)



