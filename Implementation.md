# Task: Build Day 3 – LLM API Integration Platform (Groq & Gemini)

Act as a Senior Python Backend Engineer and help me implement a production-quality LLM integration service using Python and FastAPI.

## 1. Project Context

I am preparing for Senior AI Product / Platform Engineer roles.

My background:
- 10+ years of backend engineering experience, primarily Java.
- Strong understanding of Java, Spring Boot, REST APIs, microservices, design patterns and backend architecture.
- Beginner-level Python knowledge.
- Preparing to transition into AI engineering and AI platform development.

I want to understand the implementation, not just generate code.

## 2. Project Objective

Build a modular LLM integration service that supports:
- **Groq integration** (default provider).
- **Google Gemini integration**.
- Provider-independent abstraction.
- Asynchronous LLM API calls.
- Streaming responses using Server-Sent Events (SSE).
- Structured outputs using Pydantic and JSON Schema.
- Tool/function calling.
- Timeouts and retries.
- Exponential backoff with jitter.
- Rate limiting.
- Circuit breaker pattern.
- Token usage and cost tracking.
- Structured logging and observability.
- Automated testing.

## 3. Technology Stack

- Python 3.12+
- FastAPI
- Pydantic
- Pydantic Settings
- Groq Python SDK / httpx
- Google GenAI SDK / httpx
- pytest
- uvicorn

Use modern Python practices, type hints, async/await and dependency injection.

## 4. Architecture

Use a modular architecture focused strictly on Groq and Gemini.

Suggested structure:
day3-llm-integration/
    app/
        __init__.py
        main.py
        config.py
        models.py
        service.py
        providers/
            __init__.py
            base.py
            groq_provider.py
            gemini_provider.py
            factory.py
    tests/
        test_api.py
        test_models.py
        test_providers.py
    .env
    .env.example
    .gitignore
    requirements.txt

## 5. Engineering Guidelines & Optimization Rules

1. **Token Efficiency**: Read only relevant sections of files instead of loading entire files every time.
2. **Provider Focus**: Focus exclusively on **Groq** and **Gemini** providers, ignoring and omitting all others.
3. Do not generate the entire application in one shot; implement one logical feature at a time.
4. Explain architectural decisions using Java and Spring Boot comparisons wherever relevant.
5. Create complete files rather than disconnected code fragments.
6. Before modifying an existing file, inspect its current contents.
7. Avoid unnecessary dependencies and overengineering.
8. Follow SOLID principles where appropriate.
9. Keep business logic independent of provider-specific SDKs.
10. Use environment variables for secrets and configuration. Never hardcode API keys or expose them in logs.
11. Add meaningful error handling and automated tests using mocked provider responses.

- Connection and request timeouts.
- Bounded retries.
- Exponential backoff with jitter.
- Rate-limit handling.
- Provider error normalization.
- Cancellation and resource cleanup for streaming.
- Input/output token tracking.
- Estimated cost calculation.
- Request correlation IDs.
- Structured logs.
- Health checks.
- Unit and integration tests.

Avoid blindly retrying non-idempotent operations.

Do not log API keys, confidential prompts or sensitive user data.

## 7. Development Workflow

Follow this sequence:

Phase 1: Project setup and FastAPI health endpoint.

Phase 2: Configuration and Pydantic request/response models.

Phase 3: LLM provider interface and abstraction.

Phase 4: OpenAI adapter.

Phase 5: Anthropic adapter.

Phase 6: Provider selection and dependency injection.

Phase 7: Synchronous/asynchronous generation endpoints.

Phase 8: Streaming with SSE.

Phase 9: Structured outputs and JSON Schema validation.

Phase 10: Tool/function calling.

Phase 11: Reliability mechanisms.

- __Retries with Exponential Backoff (`tenacity`)__:

  - Wrap provider API calls (generate & stream) with intelligent retry logic using `tenacity` to handle transient network errors, rate limits (HTTP 429), and server errors (HTTP 5xx).
  - Configure configurable retry policies (max attempts, multiplier, wait intervals, and retryable exception filtering).

- __Timeout Handling__:

  - Enforce strict request-level and provider-level timeouts (e.g., using `asyncio.wait_for` or client timeout settings) to prevent hung requests or blocked connections when upstream LLM providers are slow or unresponsive.

- __Circuit Breaker Pattern__:

  - Implement a circuit breaker (or state tracking per provider) to temporarily short-circuit requests to a failing provider (e.g., if Groq or Gemini experiences an outage or consecutive failures), falling back gracefully or failing fast to preserve system stability.

- __Fallback Providers__:

  - Add capability to fallback from a primary provider (e.g., Groq) to a secondary provider (e.g., Gemini) or mock provider if the primary provider repeatedly fails or throws persistent errors.

- __Comprehensive Error Handling & Unit Tests__:

  - Define custom exception classes (`RateLimitError`, `ProviderTimeoutError`, `AuthenticationError`, `UpstreamServiceError`).


Phase 12: Usage tracking, cost calculation and observability.

Phase 13: Automated testing (unit+integration for all concerns) and final architecture review.
- API Layer -> FastAPI endpoints · Request validation · SSE
- Application Service Layer -> LLM orchestration · Provider selection · Business rules
- Provider Abstraction Layer -> Common interfaces · Request/response contracts
- Provider specific adapters -> external providers
- Cross cutting concerns
    - Reliability (Retries, Circuit breakers, timeouts, fallbacks, rate limiting)
        - Timeouts.
        - Retries.
        - Circuit breakers.
        - Fallback.
        - Graceful degradation.
        - Client disconnect handling.
        - Provider error normalization.
        - Cancellation and cleanup.
    - Cost tracking & optimization -> Review to get cost per customer/request/feature:
        - Token consumption per request.
        - Model selection.
        - Output limits.
        - Repeated prompt overhead.
        - Caching opportunities.
        - Provider pricing configuration.
        - Tenant-level cost attribution.
    - Observability -> Review whether we can understand what's happening in production -> We should have:
        Signal:	Examples
        Logs:	Request ID, provider, errors
        Metrics:	Latency, token usage, cost
        Traces:	API → service → provider
        Alerts:	Error spikes, cost anomalies
        Dashboards:	Provider performance
        Ideally, we should understand the difference between:
        - Time to first token (TTFT).
        - Total generation latency.
        - Provider response latency.
        - Application processing latency.
    - Security
        - Secret management.
        - Authentication.
        - Authorization.
        - Tenant isolation.
        - Input validation.
        - Prompt injection considerations.
        - Sensitive data handling.
        - Logging policies.
        - Tool execution permissions.
    - Scalability - We should evaluate:
        - Can the application handle concurrent LLM requests?
        - Are asynchronous operations used correctly?
        - Are connections reused?
        - Are concurrency limits enforced?
        - Can expensive requests be queued?
        - Can the service scale horizontally?
        - Are provider quotas considered?
    - Maintainability -> Ask:
        - Are type hints used consistently?
        - Are Pydantic models well-defined?
        - Are exceptions meaningful?
        - Are configurations centralized?
        - Is code duplicated?
        - Are dependencies justified?
        - Is the project structure understandable?
        - Can another engineer extend the system?
        The objective is not to maximize the number of design patterns. It's to make future changes predictable and safe.
    - Deployment readiness
        Even though we're not building a Kubernetes deployment as part of Day 3, we should evaluate:
        - Environment-based configuration.
        - Dependency pinning.
        - Health endpoints.
        - Container compatibility.
        - Graceful shutdown.
        - Resource limits.
        - Startup validation.
        - Deployment-specific secret injection.
## 8. Cline Operating Instructions

You must follow these rules:

- First inspect the current workspace.
- Identify existing files and folders.
- Do not overwrite existing work without checking it.
- Start with Phase 1 only.
- Explain the implementation plan before making changes.
- Create or modify only the files needed for the current phase.
- Show me which files you created or modified.
- Explain important code decisions.
- Run the relevant tests or commands.
- Report the actual execution results.
- Stop after completing each phase and wait for my approval before proceeding.

You may execute safe terminal commands and create project files, but ask before installing additional dependencies, changing system settings, deleting files or performing destructive operations.

## 9. Teaching Expectations

I am learning Python and AI engineering while building this project.

For every important implementation, explain:
- What the code does.
- Why it is needed.
- How it works internally.
- How the same design would look in Java/Spring Boot.
- Production considerations.
- Common mistakes.
- Senior-level interview relevance.

Do not assume I already understand Python-specific concepts.

## 10. Immediate Task

Start with Phase 1 only.

I have started setting up the project in VS Code and intend to create a Python virtual environment using:

python -m venv .venv

Help me verify the environment, activate it, configure the project and build the initial FastAPI health endpoint.

Do not start implementing LLM integrations yet.

Wait for my confirmation before moving to Phase 2.