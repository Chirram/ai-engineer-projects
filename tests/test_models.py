import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
from app.models import GenerateRequest


def test_generate_request_validation():
    # Valid request
    req = GenerateRequest(prompt="Hello, world!", provider="groq", temperature=0.7)
    assert req.prompt == "Hello, world!"
    assert req.provider == "groq"

    # Invalid temperature should raise validation error via Pydantic
    with pytest.raises(Exception):
        GenerateRequest(prompt="Test", temperature=3.0)
