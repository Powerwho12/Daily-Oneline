from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """앱 실행에 필요한 환경변수를 한곳에서 관리합니다."""

    local_llm: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"
    ollama_num_ctx: int = 8192
    google_api_key: str | None = None
    google_model: str = "gemma-3-4b-it"
    open_browser: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
