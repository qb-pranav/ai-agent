import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.api.schemas import JobCreateRequest, TokenUsage
from app.config import Settings


class CodexExecutionError(RuntimeError):
    """Raised when Codex CLI fails or times out."""


@dataclass
class CodexResponse:
    action_taken: str
    matched_scripts: List[str]
    test_command: Optional[str]
    summary: str
    token_usage: TokenUsage
    raw_events_count: int


class CodexAdapter:
    """Adapter for invoking Codex CLI in non-interactive `codex exec` mode."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_prompt(
        self,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
    ) -> str:
        requirements_json = json.dumps(
            [
                req.model_dump() if hasattr(req, "model_dump") else req
                for req in request.test_requirements
            ],
            indent=2,
        )
        base_url_line = f"Base URL: {request.base_url}\n" if request.base_url else ""

        prompt_parts = [
            "You are an expert QA Automation Engineer working inside an existing test repository.",
            f"Target framework: {request.framework}",
            f"Target environment: {request.target_environment}",
            base_url_line.strip(),
            "",
            "Test Requirements:",
            requirements_json,
            "",
            "Scripting Instructions:",
            request.scripting_instructions,
            "",
            "Mandatory Rules:",
            "1. Inspect the existing automation framework, page objects, fixtures, and test files first.",
            "2. Reuse existing test scripts if sufficient coverage already exists; otherwise generate or extend scripts following the repository's existing POM and coding conventions.",
            "3. Do NOT run `git commit` or `git push`. Git operations are controlled externally.",
            "4. Do NOT modify `.git/`, `.github/`, `node_modules/`, `.env`, or unrelated configuration files.",
            "5. Correct scripting-related errors without modifying assertions to hide genuine application failures.",
        ]

        if failure_context:
            prompt_parts.extend(
                [
                    "",
                    "Previous Test Execution Failure Output:",
                    failure_context[:4000],
                    "",
                    "Fix only scripting-related issues (selectors, waits, imports, syntax, or test setup). "
                    "Do NOT weaken or alter assertions to mask real application bugs.",
                ]
            )

        prompt_parts.extend(
            [
                "",
                "At the very end of your response, output a single JSON object inside a ```json code block with this exact schema:",
                '{',
                '  "action_taken": "reused" | "generated" | "extended",',
                '  "matched_scripts": ["relative/path/to/spec.ts"],',
                '  "test_command": "npx playwright test ...",',
                '  "summary": "Brief summary of what was reused, generated, or fixed."',
                '}',
            ]
        )
        return "\n".join(part for part in prompt_parts if part is not None)

    def run_codex(
        self,
        workspace: Path,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
    ) -> CodexResponse:
        prompt = self.build_prompt(request, failure_context=failure_context)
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
            prompt,
        ]

        env = os.environ.copy()
        codex_path = Path(self.settings.codex_bin)
        if codex_path.is_absolute():
            bin_dir = str(codex_path.parent)
            existing_path = env.get("PATH", "")
            if bin_dir not in existing_path.split(os.pathsep):
                env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir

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

        return self.parse_jsonl_output(proc.stdout)

    def parse_jsonl_output(self, stdout: str) -> CodexResponse:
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
        structured = self._extract_structured_json(final_text)

        return CodexResponse(
            action_taken=str(structured.get("action_taken", "generated")),
            matched_scripts=[str(p) for p in structured.get("matched_scripts", [])],
            test_command=structured.get("test_command"),
            summary=str(structured.get("summary", final_text[:500])),
            token_usage=token_usage,
            raw_events_count=events_count,
        )

    def _extract_structured_json(self, text: str) -> Dict[str, Any]:
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        candidates = list(reversed(fenced)) + [text.strip()]
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        return {}

