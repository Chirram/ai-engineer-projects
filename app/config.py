from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    Equivalent to Spring Boot @ConfigurationProperties.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    GROQ_API_KEY: str = "gsk-placeholder-groq-key"
    GEMINI_API_KEY: str = "AI-placeholder-gemini-key"

    # Feature Flag for Mock Providers
    USE_MOCK_PROVIDERS: bool = False

    # Application Settings
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Default LLM configurations (Groq as default provider and model)
    DEFAULT_PROVIDER: str = "groq"
    DEFAULT_GROQ_MODEL: str = "llama-3.3-70b-versatile"
    DEFAULT_GEMINI_MODEL: str = "gemini-1.5-flash"

    # Reliability and Fallback Configuration
    DEFAULT_TIMEOUT_SECONDS: float = 30.0
    CIRCUIT_BREAKER_THRESHOLD: int = 5
    CIRCUIT_BREAKER_RECOVERY_SECONDS: float = 30.0
    ENABLE_FALLBACK: bool = True
    FALLBACK_PROVIDER: str = "gemini"

    # Database Configuration
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/llm_integration"



# Global settings instance (singleton pattern)
settings = Settings()


