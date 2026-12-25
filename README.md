# Day 3: LLM Integration & Observability Service

A production-grade FastAPI service demonstrating multi-provider LLM orchestration (Groq & Gemini), circuit breaker resilience, asynchronous database persistence with PostgreSQL (`psycopg 3`), structured outputs, tool calling, Server-Sent Events (SSE) streaming, and usage observability metrics.

---

## Features

1. **Multi-Provider LLM Orchestration**:
   - Supports **Groq** (`openai/gpt-oss-120b`, etc.) and **Google Gemini** (`gemini-1.5-flash`, etc.).
   - Transparent provider resolution via `LLMFactory` and fallback orchestration via `LLMService`.
2. **Resilience & Circuit Breakers**:
   - Built-in circuit breaker pattern with configurable failure thresholds and auto-recovery timers.
3. **Streaming & Synchronous Generation**:
   - Synchronous JSON request-response generation (`stream: false`).
   - Real-time Server-Sent Events (SSE) streaming (`stream: true`).
4. **PostgreSQL Usage Observability & Metrics**:
   - Asynchronous usage persistence (`LLMUsageLog`) recording prompt tokens, completion tokens, total tokens, latency, estimated costs, and statuses.
   - Aggregated metrics reporting endpoint at `/api/v1/metrics`.
5. **Interactive OpenAPI / Swagger Documentation**:
   - Complete Swagger UI (`/docs`) and ReDoc (`/redoc`) with pre-configured request examples for both streaming and non-streaming modes.

---

## Project Structure

```text
day3-llm-integration/
├── app/
│   ├── config.py              # Application settings & environment variables
│   ├── database.py            # SQLAlchemy async engine & session factory
│   ├── db_models.py           # PostgreSQL ORM models (LLMUsageLog)
│   ├── main.py                # FastAPI application & API endpoints
│   ├── models.py              # Pydantic schemas, validation, & OpenAPI examples
│   ├── service.py             # LLM orchestration, metrics logging, & circuit breaker
│   └── providers/             # LLM provider implementations (Groq, Gemini, Mocks)
├── tests/                     # Pytest test suites (API, providers, models)
├── .env.example               # Environment variables template
├── Implementation.md          # Detailed implementation architectural doc
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Getting Started

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/Chirram/ai-engineer-projects.git
cd day3-llm-integration
python -m venv .venv
# On Windows:
.venv\Scripts\Activate
# On macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your API keys and database URL:
```bash
cp .env.example .env
```
Ensure `DATABASE_URL` uses the async `psycopg` v3 driver:
```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/llm_integration
GROQ_API_KEY=your-groq-api-key
GEMINI_API_KEY=your-gemini-api-key
```

### 4. Run the FastAPI Application
```bash
python -m uvicorn app.main:app --reload --port 8000
```

### 5. Access Interactive API Docs
Open your browser and navigate to:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Endpoints

### Generate Text / Chat Completion
- **URL**: `POST /api/v1/generate`
- **Description**: Generates text synchronously or via SSE streaming (`stream: true`).
- **Example Request (Non-Streaming)**:
  ```json
  {
    "prompt": "Explain quantum computing in 2 sentences.",
    "provider": "groq",
    "model": "openai/gpt-oss-120b",
    "temperature": 0.7,
    "max_tokens": 1024,
    "stream": false
  }
  ```
- **Example Request (Streaming)**:
  ```json
  {
    "prompt": "Write a short poem about an AI.",
    "provider": "gemini",
    "model": "gemini-1.5-flash",
    "temperature": 0.8,
    "max_tokens": 512,
    "stream": true
  }
  ```

### Usage Metrics & Observability
- **URL**: `GET /api/v1/metrics`
- **Description**: Returns aggregated usage statistics, total tokens, latency, and estimated costs grouped by LLM provider from PostgreSQL.

---

## Running Tests
Run the test suite using `pytest`:
```bash
python -m pytest
```
