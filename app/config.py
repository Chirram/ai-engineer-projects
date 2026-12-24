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
    OPENAI_API_KEY: str = "sk-placeholder-openai-key"
    ANTHROPIC_API_KEY: str = "sk-ant-placeholder-anthropic-key"

    # Application Settings
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Default LLM configurations
    DEFAULT_PROVIDER: str = "openai"
    DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
    DEFAULT_ANTHROPIC_MODEL: str = "claude-3-haiku-20240307"


# Global settings instance (singleton pattern)
settings = Settings()
