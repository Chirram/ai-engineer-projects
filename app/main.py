import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

from fastapi import FastAPI

app = FastAPI(
    title="Day 3 LLM Integration Platform",
    description="Production-quality LLM integration service supporting OpenAI, Anthropic, streaming, tools, and robustness patterns.",
    version="1.0.0",
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Health check endpoint to verify service availability.

    Similar to Spring Boot Actuator's /actuator/health endpoint.
    """
    return {"status": "healthy", "service": "day3-llm-integration"}


