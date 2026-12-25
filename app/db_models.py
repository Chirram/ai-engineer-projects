import datetime
from sqlalchemy import Column, String, Integer, Float, DateTime, Text
from app.database import Base


class LLMUsageLog(Base):
    """ORM model representing LLM invocation logs, usage tracking, and cost calculation."""

    __tablename__ = "llm_usage_logs"

    id = Column(String(50), primary_key=True, index=True)
    correlation_id = Column(String(100), index=True, nullable=True)
    provider = Column(String(50), index=True, nullable=False)
    model = Column(String(100), index=True, nullable=False)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    estimated_cost_usd = Column(Float, default=0.0)
    latency_ms = Column(Float, default=0.0)
    status = Column(String(20), default="success", index=True)  # success, error
    error_message = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
