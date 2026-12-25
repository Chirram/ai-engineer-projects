import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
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
    response = client.post(
        "/api/v1/generate",
        json={"prompt": "Hello API", "provider": "groq", "stream": False}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "groq"
    assert "Groq" in data["content"]


def test_generate_endpoint_gemini():
    response = client.post(
        "/api/v1/generate",
        json={"prompt": "Hello Gemini API", "provider": "gemini", "stream": False}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "gemini"
    assert "Gemini" in data["content"]


def test_generate_endpoint_invalid_provider():
    response = client.post(
        "/api/v1/generate",
        json={"prompt": "Hello", "provider": "unknown_provider"}
    )
    assert response.status_code == 422


def test_generate_endpoint_structured_output():
    schema = {
        "type": "object",
        "properties": {
            "result": {"type": "string"},
            "status": {"type": "string"}
        },
        "required": ["result", "status"]
    }
    response = client.post(
        "/api/v1/generate",
        json={
            "prompt": "Give me JSON",
            "provider": "groq",
            "response_schema": schema
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["structured_data"] is not None
    assert "result" in data["structured_data"]
    assert data["structured_data"]["status"] == "success"


def test_generate_endpoint_tool_calling():
    tool = {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["location"]
        }
    }
    response = client.post(
        "/api/v1/generate",
        json={
            "prompt": "What is the weather in San Francisco?",
            "provider": "groq",
            "tools": [tool]
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["tool_calls"] is not None
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["name"] == "get_current_weather"
    assert "location" in data["tool_calls"][0]["arguments"]


def test_generate_endpoint_tool_calling_gemini():
    tool = {
        "name": "get_stock_price",
        "description": "Get the stock price for a given ticker symbol",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"}
            },
            "required": ["ticker"]
        }
    }
    response = client.post(
        "/api/v1/generate",
        json={
            "prompt": "What is the stock price of AAPL?",
            "provider": "gemini",
            "tools": [tool]
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "gemini"
    assert data["tool_calls"] is not None
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["name"] == "get_stock_price"
    assert "ticker" in data["tool_calls"][0]["arguments"]


def test_metrics_endpoint():
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "metrics" in data









