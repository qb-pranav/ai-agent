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

    agent_provider: Literal["codex", "gemini", "llm_gateway"] = "codex"

    codex_bin: str = "codex"
    codex_model: str = "gpt-6-luna"
    codex_timeout_seconds: int = Field(default=600, ge=10, le=3600)

    gemini_bin: str = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: int = Field(default=600, ge=10, le=3600)

    llm_gateway_url: Optional[str] = None
    llm_gateway_completion_path: str = "/v1/chat/completions"
    llm_gateway_api_key: Optional[SecretStr] = None
    llm_gateway_model: str = "gpt-5-mini"
    llm_gateway_timeout_seconds: int = Field(default=120, ge=10, le=600)

    enable_playwright_mcp: bool = False
    playwright_mcp_mode: Literal["always", "on_retry", "off"] = "always"

    max_retries: int = Field(default=2, ge=0, le=5)
    step_batch_size: int = Field(default=6, ge=0, le=50)

    execution_timeout_seconds: int = Field(default=180, ge=10, le=1800)
    capture_aria_snapshot_on_failure: bool = True
    aria_snapshot_max_chars: int = Field(default=3500, ge=500, le=12000)
    aria_snapshot_timeout_seconds: int = Field(default=20, ge=5, le=120)
    capture_failure_dom_on_failure: bool = True
    failure_dom_max_chars: int = Field(default=1800, ge=300, le=8000)
    restricted_path_prefixes: str = ".git/,.github/,node_modules/,.env"
    allowed_modification_extensions: str = ".ts,.js,.py,.json,.md"

    worker_poll_interval_seconds: float = Field(default=1.0, ge=0.1, le=60.0)
    enable_in_process_worker: bool = True

    langfuse_enabled: bool = False
    langfuse_public_key: Optional[SecretStr] = None
    langfuse_secret_key: Optional[SecretStr] = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_host: Optional[str] = None
    langfuse_environment: str = "development"
    langfuse_release: Optional[str] = None

    @property
    def resolved_langfuse_base_url(self) -> str:
        """Resolve Langfuse base URL supporting both LANGFUSE_BASE_URL and LANGFUSE_HOST."""
        default_url = "https://cloud.langfuse.com"
        if self.langfuse_base_url and self.langfuse_base_url.rstrip("/") != default_url:
            return self.langfuse_base_url.rstrip("/")
        if self.langfuse_host and self.langfuse_host.strip():
            return self.langfuse_host.strip().rstrip("/")
        return (self.langfuse_base_url or default_url).rstrip("/")

    @property
    def is_langfuse_configured(self) -> bool:
        pub = self.langfuse_public_key.get_secret_value() if self.langfuse_public_key else ""
        sec = self.langfuse_secret_key.get_secret_value() if self.langfuse_secret_key else ""
        return self.langfuse_enabled and bool(pub.strip()) and bool(sec.strip())

    @property
    def active_model(self) -> str:
        """Model name corresponding to the configured agent provider."""
        if self.agent_provider == "gemini":
            return self.gemini_model
        if self.agent_provider == "llm_gateway":
            return self.llm_gateway_model
        return self.codex_model

    @property
    def restricted_path_prefix_list(self) -> List[str]:
        return _split_csv(self.restricted_path_prefixes)

    @property
    def allowed_modification_extension_list(self) -> List[str]:
        return _split_csv(self.allowed_modification_extensions)

    def should_use_playwright_mcp(self, attempt: int) -> bool:
        """Return whether Playwright MCP should be active for the given 1-based attempt."""
        if self.agent_provider == "llm_gateway":
            return False
        if not self.enable_playwright_mcp or self.playwright_mcp_mode == "off":
            return False
        if self.playwright_mcp_mode == "always":
            return True
        if self.playwright_mcp_mode == "on_retry":
            return attempt > 1
        return False


@lru_cache
def get_settings() -> Settings:
    return Settings()

