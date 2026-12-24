# Task: Build Day 3 – LLM API Integration Platform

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

- OpenAI integration.
- Anthropic integration.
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
- OpenAI Python SDK
- Anthropic Python SDK
- httpx
- pytest
- uvicorn

Use modern Python practices, type hints, async/await and dependency injection.

## 4. Architecture

Use a modular architecture.

Suggested initial structure:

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
            openai_provider.py
            anthropic_provider.py
    tests/
        test_api.py
    .env
    .env.example
    .gitignore
    requirements.txt

Expand the structure only when there is a clear architectural reason.

## 5. Implementation Rules

IMPORTANT:

1. Do not generate the entire application in one shot.
2. Implement one logical feature at a time.
3. Before implementing a feature, explain what it does and why it is needed.
4. Explain architectural decisions using Java and Spring Boot comparisons wherever relevant.
5. Create complete files rather than disconnected code fragments.
6. Before modifying an existing file, inspect its current contents.
7. Avoid unnecessary dependencies and overengineering.
8. Follow SOLID principles where appropriate.
9. Keep business logic independent of provider-specific SDKs.
10. Use environment variables for secrets and configuration.
11. Never hardcode API keys.
12. Never commit secrets or expose them in logs.
13. Add meaningful error handling.
14. Write automated tests using mocked provider responses. Tests must not require paid API calls.
15. Run tests and resolve errors before declaring a feature complete.

## 6. Production Engineering Requirements

Implement appropriate:
- Request validation.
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

Phase 12: Usage tracking, cost calculation and observability.

Phase 13: Automated testing and final architecture review.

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