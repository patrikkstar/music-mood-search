from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MLOps Service"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "postgresql://postgres:postgres@localhost:55432/postgres"

    # MLflow: модель выбирается через Model Registry по alias.
    # Чтобы сменить рабочую версию, достаточно переназначить alias
    # и перезапустить приложение, код при этом не меняется.
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "music-tagger"
    model_alias: str = "champion"
    model_load_retries: int = 3
    model_load_retry_delay_s: float = 5.0

    # Размерность эмбеддинга EffNet-Discogs.
    embedding_dim: int = 1280
    max_batch_size: int = 64

    # RabbitMQ (значения по умолчанию для локальной разработки).
    rabbitmq_url: str = "amqp://mood:mood_local_only@127.0.0.1:5672/"
    rabbitmq_queue_limit: int = 20
    inference_delay_s: float = 1.0

    # Агент подключается лениво: отсутствие ключа не мешает основному API.
    llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    llm_model: str = "bonsai2-27b"
    llm_api_key: SecretStr | None = None
    agent_timeout_s: float = Field(default=90, gt=0, le=180)
    agent_model_timeout_s: float = Field(default=25, gt=0, le=60)
    agent_request_limit: int = Field(default=6, ge=1, le=10)
    agent_tool_limit: int = Field(default=12, ge=1, le=20)
    agent_token_limit: int = Field(default=24000, ge=1000, le=50000)
    agent_requests_per_minute: int = Field(default=20, ge=1, le=20)
    agent_max_concurrent_runs: int = Field(default=2, ge=1, le=2)
    agent_history_turns: int = Field(default=6, ge=1, le=12)
    agent_history_bytes: int = Field(default=32000, ge=1000, le=64000)
    agent_context_bytes: int = Field(default=64000, ge=8000, le=128000)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def model_uri(self) -> str:
        return f"models:/{self.model_name}@{self.model_alias}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
