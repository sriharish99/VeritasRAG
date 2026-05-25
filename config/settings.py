from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",        # ignore any .env keys not defined in this class
    )

    """
    Pydantic BaseSettings works like this.
    The app starts -> Pydantic reads the .env file -> For each field in the .env file
    If the field has a value use it,
    else use the default defined below.
    If default also does not exist show an error. The fields below with default values are already defined in .env
    So the fields takes the value from .env
    """
    # LLM / API keys
    groq_api_key: str
    langsmith_api_key: str = ""
    langsmith_project: str = "veritasrag"

    # Service URLs
    ollama_base_url: str = "http://host.docker.internal:11434"
    qdrant_host: str = "qdrant-db"
    qdrant_port: int = 6333

    # Feature flags
    use_finetuned_embedding: bool = False

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

"""
The @lru_cache on get_settings() - the Settings object is created once and cached. Every module that calls get_settings() gets the same instance, not a new one per call. This is the standard FastAPI dependency injection pattern.
"""
@lru_cache
def get_settings() -> Settings:
    return Settings()