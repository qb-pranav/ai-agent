import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.api.schemas import JobCreateRequest, TokenUsage
from app.config import Settings
from app.services.agent_base import (
    CodexResponse,
    build_cli_env,
    build_response_from_text,
    build_scripting_prompt,
)


class GeminiExecutionError(RuntimeError):
    """Raised when Gemini CLI fails or times out."""


def _first_int(mapping: Dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return int(value or 0)
    return 0


class GeminiAdapter:
    """Adapter for invoking Gemini CLI in non-interactive headless JSON mode."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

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
        """Uniform adapter entrypoint used by JobOrchestrator."""
        return self.run_gemini(
            workspace,
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=use_playwright_mcp,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
        )

    def run_gemini(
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
            self.settings.gemini_bin,
            "--yolo",
            "--output-format",
            "json",
            "--model",
            self.settings.gemini_model,
            "--prompt",
            prompt,
        ]
        env = build_cli_env(self.settings.gemini_bin)

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.settings.gemini_timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GeminiExecutionError(
                f"Gemini CLI binary '{self.settings.gemini_bin}' not found in PATH ({exc})"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GeminiExecutionError(
                f"Gemini CLI timed out after {self.settings.gemini_timeout_seconds}s"
            ) from exc

        if proc.returncode != 0:
            error_detail = proc.stderr.strip() or proc.stdout.strip()
            raise GeminiExecutionError(
                f"Gemini CLI exited with code {proc.returncode}: {error_detail[:1000]}"
            )

        return self.parse_json_output(proc.stdout, prompt=prompt)

    def parse_json_output(
        self,
        stdout: str,
        prompt: Optional[str] = None,
    ) -> CodexResponse:
        payload = self._decode_json_payload(stdout)

        error_obj = payload.get("error")
        if error_obj:
            message = (
                error_obj.get("message")
                if isinstance(error_obj, dict)
                else str(error_obj)
            )
            raise GeminiExecutionError(message or "Unknown Gemini CLI error")

        stats = payload.get("stats") or {}
        token_usage = self._extract_token_usage(stats)
        models = stats.get("models") if isinstance(stats, dict) else None
        events_count = len(models) if isinstance(models, dict) and models else (1 if stats else 0)

        final_text = str(payload.get("response") or stdout.strip())
        return build_response_from_text(
            final_text=final_text,
            token_usage=token_usage,
            raw_events_count=events_count,
            prompt=prompt,
        )

    def _decode_json_payload(self, stdout: str) -> Dict[str, Any]:
        stripped = stdout.strip()
        if not stripped:
            raise GeminiExecutionError("Gemini CLI returned empty output")

        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Fallback if CLI printed log lines before the final JSON payload.
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(stripped):
            if ch != "{":
                continue
            try:
                parsed, end_idx = decoder.raw_decode(stripped[idx:])
                if isinstance(parsed, dict) and not stripped[idx + end_idx :].strip():
                    return parsed
            except json.JSONDecodeError:
                continue

        raise GeminiExecutionError(f"Failed to parse Gemini CLI JSON output: {stripped[:500]}")

    def _extract_token_usage(self, stats: Any) -> TokenUsage:
        if not isinstance(stats, dict):
            return TokenUsage()

        models = stats.get("models")
        if isinstance(models, dict) and models:
            total = TokenUsage()
            for model_data in models.values():
                if not isinstance(model_data, dict):
                    continue
                tokens = model_data.get("tokens")
                source = tokens if isinstance(tokens, dict) else model_data
                part = self._usage_from_mapping(source)
                total.input_tokens += part.input_tokens
                total.cached_input_tokens += part.cached_input_tokens
                total.output_tokens += part.output_tokens
            total.total_tokens = total.input_tokens + total.output_tokens
            return total

        return self._usage_from_mapping(stats)

    def _usage_from_mapping(self, source: Dict[str, Any]) -> TokenUsage:
        input_tokens = _first_int(
            source, "prompt", "input", "promptTokens", "input_tokens", "promptTokenCount"
        )
        cached_tokens = _first_int(
            source, "cached", "cachedTokens", "cached_input_tokens", "cachedContentTokenCount"
        )
        output_tokens = _first_int(
            source, "candidates", "output", "completionTokens", "output_tokens", "candidatesTokenCount"
        )
        return TokenUsage(
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )
