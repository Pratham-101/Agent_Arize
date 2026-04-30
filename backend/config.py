"""Application configuration from environment."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    arize_api_key: str = ""
    arize_space_id: str = ""
    arize_project_name: str = "indian-finance-agent"

    backend_cors_origins: str = "http://localhost:5173"

    chroma_persist_dir: str = "./data/chroma_db"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.backend_cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def arize_enabled(settings: Settings | None = None) -> bool:
    s = settings or get_settings()
    return bool(s.arize_api_key and s.arize_space_id)
