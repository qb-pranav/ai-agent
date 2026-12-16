from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "scripting-agent"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    database_path: Path = Path("./data/jobs.db")
    workspace_root: Path = Path("./workspaces")
    cleanup_workspace: bool = True

    agent_provider: Literal["codex", "gemini"] = "codex"

    codex_bin: str = "codex"
    codex_model: str = "gpt-6-luna"
    codex_timeout_seconds: int = Field(default=300, ge=10, le=3600)

    gemini_bin: str = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: int = Field(default=300, ge=10, le=3600)

    max_retries: int = Field(default=2, ge=0, le=5)

    execution_timeout_seconds: int = Field(default=180, ge=10, le=1800)
    capture_aria_snapshot_on_failure: bool = True
    aria_snapshot_max_chars: int = Field(default=3500, ge=500, le=12000)
    aria_snapshot_timeout_seconds: int = Field(default=20, ge=5, le=120)
    allowed_repos: str = ""
    authorized_branch_prefixes: str = ""
    restricted_path_prefixes: str = ".git/,.github/,node_modules/,.env"
    allowed_modification_extensions: str = ".ts,.js,.py,.json,.md"

    git_token: Optional[SecretStr] = None
    git_author_name: str = "AI Scripting Agent"
    git_author_email: str = "scripting-agent@example.com"

    worker_poll_interval_seconds: float = Field(default=1.0, ge=0.1, le=60.0)
    enable_in_process_worker: bool = True

    @property
    def active_model(self) -> str:
        """Model name corresponding to the configured agent provider."""
        if self.agent_provider == "gemini":
            return self.gemini_model
        return self.codex_model

    @property
    def allowed_repo_list(self) -> List[str]:
        return _split_csv(self.allowed_repos)

    @property
    def authorized_branch_prefix_list(self) -> List[str]:
        return _split_csv(self.authorized_branch_prefixes)

    @property
    def restricted_path_prefix_list(self) -> List[str]:
        return _split_csv(self.restricted_path_prefixes)

    @property
    def allowed_modification_extension_list(self) -> List[str]:
        return _split_csv(self.allowed_modification_extensions)


@lru_cache
def get_settings() -> Settings:
    return Settings()

