import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None  # type: ignore[assignment]

from app.api.schemas import JobCreateRequest, TokenUsage
from app.config import Settings
from app.services.agent_base import (
    CodexResponse,
    build_cli_env,
    build_response_from_text,
    build_scripting_prompt,
    extract_structured_json,
)


class CodexExecutionError(RuntimeError):
    """Raised when Codex CLI fails or times out."""


logger = logging.getLogger(__name__)


class CodexAdapter:
    """Adapter for invoking Codex CLI in non-interactive `codex exec` mode."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @staticmethod
    def _has_playwright_mcp_config() -> bool:
        """Check whether [mcp_servers.playwright] is defined in Codex config.toml."""
        codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
        config_path = codex_home / "config.toml"
        if not config_path.is_file() or tomllib is None:
            return False
        try:
            data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        mcp_servers = data.get("mcp_servers")
        return isinstance(mcp_servers, dict) and "playwright" in mcp_servers

    def build_prompt(
        self,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
        previous_failures: Optional[List[str]] = None,
        failure_dom_html: Optional[str] = None,
        verified_script: Optional[str] = None,
        batch_info: Optional[Tuple[int, int]] = None,
    ) -> str:
        return build_scripting_prompt(
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=use_playwright_mcp,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
        )

    def run_codex(
        self,
        workspace: Path,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
        previous_failures: Optional[List[str]] = None,
        failure_dom_html: Optional[str] = None,
        verified_script: Optional[str] = None,
        batch_info: Optional[Tuple[int, int]] = None,
    ) -> CodexResponse:
        prompt = self.build_prompt(
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=use_playwright_mcp,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
        )
        cmd = [
            self.settings.codex_bin,
            "-a",
            "never",
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write",
            "--model",
            self.settings.codex_model,
            "--cd",
            str(workspace),
        ]
        if self._has_playwright_mcp_config():
            enabled_value = "true" if use_playwright_mcp else "false"
            cmd.extend(["-c", f"mcp_servers.playwright.enabled={enabled_value}"])
        elif use_playwright_mcp:
            logger.warning(
                "Playwright MCP is requested for this attempt, but [mcp_servers.playwright] "
                "is not configured in Codex config.toml; running Codex without Playwright MCP override."
            )
        cmd.append(prompt)
        env = build_cli_env(self.settings.codex_bin)

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.settings.codex_timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise CodexExecutionError(
                f"Codex CLI binary '{self.settings.codex_bin}' not found in PATH ({exc})"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise CodexExecutionError(
                f"Codex CLI timed out after {self.settings.codex_timeout_seconds}s"
            ) from exc

        if proc.returncode != 0:
            error_detail = proc.stderr.strip() or proc.stdout.strip()
            raise CodexExecutionError(
                f"Codex CLI exited with code {proc.returncode}: {error_detail[:1000]}"
            )

        return self.parse_jsonl_output(proc.stdout, prompt=prompt)

    def parse_jsonl_output(
        self,
        stdout: str,
        prompt: Optional[str] = None,
    ) -> CodexResponse:
        token_usage = TokenUsage()
        agent_messages: List[str] = []
        events_count = 0

        for line in stdout.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event: Dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            events_count += 1
            event_type = event.get("type", "")

            if event_type == "turn.completed":
                usage = event.get("usage") or {}
                in_tok = int(usage.get("input_tokens", 0) or 0)
                cached_tok = int(usage.get("cached_input_tokens", 0) or 0)
                out_tok = int(usage.get("output_tokens", 0) or 0)
                token_usage.input_tokens += in_tok
                token_usage.cached_input_tokens += cached_tok
                token_usage.output_tokens += out_tok
                token_usage.total_tokens = (
                    token_usage.input_tokens + token_usage.output_tokens
                )

            elif event_type == "item.completed":
                item = event.get("item") or {}
                if item.get("type") in {"agent_message", "message"}:
                    text = item.get("text") or ""
                    if text:
                        agent_messages.append(text)

            elif event_type == "error":
                message = event.get("message") or "Unknown Codex JSONL error event"
                raise CodexExecutionError(message)

        final_text = agent_messages[-1] if agent_messages else stdout.strip()
        return build_response_from_text(
            final_text=final_text,
            token_usage=token_usage,
            raw_events_count=events_count,
            prompt=prompt,
        )

    def _extract_structured_json(self, text: str) -> Dict[str, Any]:
        return extract_structured_json(text)
