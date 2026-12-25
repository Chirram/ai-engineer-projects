import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

from fastapi.testclient import TestClient
from app.main import app
from app.config import settings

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


def test_generate_endpoint_groq():
    original_flag = settings.USE_MOCK_PROVIDERS
    settings.USE_MOCK_PROVIDERS = True
    try:
        response = client.post(
            "/api/v1/generate",
            json={"prompt": "Hello API", "provider": "groq", "stream": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["provider"] == "groq"
        assert "Groq" in data["content"]
    finally:
        settings.USE_MOCK_PROVIDERS = original_flag


def test_generate_endpoint_gemini():
    original_flag = settings.USE_MOCK_PROVIDERS
    settings.USE_MOCK_PROVIDERS = True
    try:
        response = client.post(
            "/api/v1/generate",
            json={"prompt": "Hello Gemini API", "provider": "gemini", "stream": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["provider"] == "gemini"
        assert "Gemini" in data["content"]
    finally:
        settings.USE_MOCK_PROVIDERS = original_flag


def test_generate_endpoint_invalid_provider():
    response = client.post(
        "/api/v1/generate",
        json={"prompt": "Hello", "provider": "unknown_provider"}
    )
    assert response.status_code == 422







