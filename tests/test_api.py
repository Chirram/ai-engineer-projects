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





