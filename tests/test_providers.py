import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
from app.models import GenerateRequest
from app.providers.factory import LLMFactory
from app.providers.groq_provider import GroqProvider
from app.providers.gemini_provider import GeminiProvider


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
async def test_groq_provider_stream():
    provider = GroqProvider()
    request = GenerateRequest(prompt="Stream test", provider="groq")
    chunks = []
    async for chunk in provider.stream(request):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert "Groq Stream" in "".join(chunks)


@pytest.mark.asyncio
async def test_gemini_provider_stream():
    provider = GeminiProvider()
    request = GenerateRequest(prompt="Stream test", provider="gemini")
    chunks = []
    async for chunk in provider.stream(request):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert "Gemini Stream" in "".join(chunks)

