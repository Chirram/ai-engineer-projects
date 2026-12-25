import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

import pytest
from app.config import settings


@pytest.fixture(scope="session", autouse=True)
def configure_test_environment():
    """Configure environment settings globally for all test suites across the project.

    Automatically enables USE_MOCK_PROVIDERS during test runs so that API and provider
    tests execute against deterministic mock providers without needing external API keys.
    Equivalent to Spring Boot's @TestPropertySource or test profile configuration.
    """
    original_flag = settings.USE_MOCK_PROVIDERS
    settings.USE_MOCK_PROVIDERS = True
    yield
    settings.USE_MOCK_PROVIDERS = original_flag
