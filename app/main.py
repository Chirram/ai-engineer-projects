from contextlib import asynccontextmanager
from typing import Any

import sys
import os

venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "Lib", "site-packages"))
if venv_site_packages not in sys.path:
    sys.path.insert(0, venv_site_packages)

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse
from app.models import GenerateRequest, GenerationResponse
from app.service import LLMService
from app.config import settings
from app.database import engine, Base
from app.db_models import LLMUsageLog


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Auto-create database tables on startup if they don't exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


app = FastAPI(
    title="Day 3 LLM Integration Platform",
    description="Production-quality LLM integration service supporting Groq and Gemini with Strategy pattern, streaming, and mock feature flags.",
    version="1.0.0",
    lifespan=lifespan,
)



@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Health check endpoint to verify service availability.

    Similar to Spring Boot Actuator's /actuator/health endpoint.
    """
    return {"status": "healthy", "service": "day3-llm-integration"}


@app.post("/api/v1/generate", response_model=GenerationResponse, tags=["Generation"])
async def generate_text(request: GenerateRequest) -> GenerationResponse:
    """Synchronous / Asynchronous generation endpoint.

    Uses LLMService to orchestrate provider resolution (via LLMFactory), timeouts,
    circuit breaker state, and transparent cross-provider fallback.
    If request.stream is True, streams the response via Server-Sent Events (SSE).
    """
    try:
        if request.stream:
            async def event_generator():
                async for chunk in LLMService.stream(request):
                    yield chunk
            return StreamingResponse(event_generator(), media_type="text/event-stream")
        
        response = await LLMService.generate(request)
        return response
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/api/v1/metrics", tags=["Observability"])
async def get_metrics() -> dict[str, Any]:
    """Retrieve aggregated usage metrics and cost reports from PostgreSQL."""
    try:
        from app.database import AsyncSessionLocal
        from app.db_models import LLMUsageLog
        from sqlalchemy import select, func

        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(
                    LLMUsageLog.provider,
                    func.count(LLMUsageLog.id).label("total_requests"),
                    func.sum(LLMUsageLog.total_tokens).label("total_tokens"),
                    func.sum(LLMUsageLog.estimated_cost_usd).label("total_cost_usd"),
                    func.avg(LLMUsageLog.latency_ms).label("avg_latency_ms")
                ).group_by(LLMUsageLog.provider)
            )
            rows = result.all()
            metrics = []
            for row in rows:
                metrics.append({
                    "provider": row.provider,
                    "total_requests": row.total_requests,
                    "total_tokens": row.total_tokens or 0,
                    "total_cost_usd": float(row.total_cost_usd or 0.0),
                    "avg_latency_ms": float(row.avg_latency_ms or 0.0)
                })
            return {"metrics": metrics}
    except Exception as e:
        return {"metrics": [], "error": str(e)}




