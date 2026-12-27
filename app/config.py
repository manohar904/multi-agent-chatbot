"""Application settings, loaded from environment variables and .env."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Provider(StrEnum):
    """Supported LLM providers (the allowed values of LLM_PROVIDER)."""

    GEMINI = "gemini"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"


class DateOrder(StrEnum):
    """How to read a date such as 01/03/2026 when a spreadsheet's column doesn't make it clear."""

    DAY_FIRST = "day_first"  # 1 March, as in most of the world
    MONTH_FIRST = "month_first"  # 3 January, as in the United States


class DocumentLanguages(StrEnum):
    """Which languages document search understands (the values of DOCUMENT_LANGUAGES)."""

    ENGLISH = "english"  # a small, fast model
    MULTILINGUAL = "multilingual"  # about 100 languages, a larger and slower model


class MemoryBackend(StrEnum):
    """Where conversations are stored (the allowed values of MEMORY_BACKEND)."""

    MEMORY = "memory"  # lost when the program exits
    SQLITE = "sqlite"  # kept in a local file


class Settings(BaseSettings):
    """Typed settings. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # "OPENAI_API_KEY=" counts as not set
        extra="ignore",
    )

    llm_provider: Provider = Provider.GEMINI
    llm_model: str | None = None  # None = the provider's default in llm.py
    llm_backup_provider: Provider | None = None  # None = the same provider
    # None = the backup provider's default in llm.py, "none" = no backup.
    llm_backup_model: str | None = None
    llm_backup_after_seconds: float = Field(default=6, gt=0)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # SecretStr keeps keys out of logs and tracebacks.
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    azure_openai_api_key: SecretStr | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment: str | None = None
    azure_openai_api_version: str | None = None

    ollama_base_url: str = "http://localhost:11434"

    tavily_api_key: SecretStr | None = None  # used when the free engines return nothing
    # Comma-separated ddgs engines.
    search_backend: str = "duckduckgo,yahoo"

    memory_backend: MemoryBackend = MemoryBackend.MEMORY
    sqlite_path: Path = PROJECT_ROOT / "data" / "conversations.db"
    documents_path: Path = PROJECT_ROOT / "data" / "documents.db"
    document_languages: DocumentLanguages = DocumentLanguages.ENGLISH
    date_order: DateOrder = DateOrder.DAY_FIRST
    users_path: Path = PROJECT_ROOT / "data" / "users.json"  # web chat logins, if any
    # Refuse to show the web chat until a user exists. Set by compose.https.yaml.
    require_login: bool = False
    # Facts about the user, such as their name, kept across conversations.
    remember_facts: bool = True
    facts_path: Path = PROJECT_ROOT / "data" / "facts.db"
    # With sqlite, encrypts every file in data/. Lose it and the saved data can't be read.
    data_encryption_key: SecretStr | None = None

    log_level: str = "INFO"

    @property
    def mixes_providers(self) -> bool:
        """Whether the backup model comes from a different provider."""
        return self.llm_backup_provider not in (None, self.llm_provider)


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
