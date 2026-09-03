"""Configuration owned exclusively by the Maia service."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    maia_variant: str = "maia3-79m"
    maia_device: str = "auto"
    maia_elo: int = 2000
    maia_batch_size: int = 256
    maia_service_token: str = ""
    maia_warmup_on_startup: bool = True
    maia_source_url: str = ""
    maia_source_revision: str = "development"
    maia_enforce_source_url: bool = False

    persist_cache: bool = True
    cache_dir: str = str(PROJECT_ROOT / ".cache")
    # Bounds are deliberately above the current production-shaped working set;
    # they stop indefinite growth without turning today's multi-million-row cache
    # into a destructive migration on the first write.
    policy_disk_cache_entries: int = 3_000_000
    value_disk_cache_entries: int = 8_000_000


settings = Settings()
