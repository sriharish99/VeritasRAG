"""Environment-backed deployment settings and model selection."""

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Load constructor overrides, environment variables, .env values, then defaults.

    Unknown settings are ignored, so misspelled environment keys do not configure
    the application. Relative paths are resolved from the working directory.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Required credential for cloud calls.
    groq_api_key: str

    # Model identifiers can be overridden without changing application code.
    # Replacement models must support the client interface and configured budgets.
    groq_generation_model: str = "openai/gpt-oss-120b"
    groq_rewrite_model: str = "openai/gpt-oss-120b"
    ollama_model: str = "llama3.1:8b"

    # Initial runtime choice; admin changes are process-local and reset on restart.
    rewrite_backend_default: str = "cloud"  # "local" | "cloud"

    # External tracing is optional and enabled only when credentials are supplied.
    langsmith_api_key: str = ""
    langsmith_project: str = "veritasrag"

    # Native-development endpoints. Containers need network-reachable service/host
    # addresses; localhost refers to the container itself.
    ollama_base_url: str = "http://localhost:11434"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # Persist application state and the keyword index outside disposable containers.
    db_path: str = "data/veritasrag.db"
    bm25_index_path: str = "data/bm25_index.pkl"

    # Approved contact names/emails exempted where callers apply the allowlist.
    # Supply as a JSON list in the environment.
    pii_contact_allowlist: List[str] = Field(default_factory=list)

    # Allowed browser origins; restrict this list for a hosted deployment.
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    @property
    def qdrant_url(self) -> str:
        """Build the vector-store endpoint from the configured host and port."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache
def get_settings() -> Settings:
    """Reuse settings within this process; restart to apply environment changes."""
    return Settings()
