import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.api.schemas import JobCreateRequest
from app.config import Settings
from app.services.codex_adapter import CodexAdapter, CodexExecutionError


def test_parse_jsonl_output_extracts_tokens_and_structured_json(test_settings: Settings) -> None:
    adapter = CodexAdapter(test_settings)
    jsonl_lines = [
        json.dumps({"type": "thread.started", "thread_id": "t-1"}),
        json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": (
                        "Updated auth.spec.ts.\n"
                        "```json\n"
                        '{"action_taken": "extended", "matched_scripts": ["tests/auth.spec.ts"], '
                        '"test_command": "npx playwright test tests/auth.spec.ts", '
                        '"summary": "Added empty credential test"}\n'
                        "```"
                    ),
                },
            }
        ),
        json.dumps(
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 1200, "cached_input_tokens": 300, "output_tokens": 250},
            }
        ),
    ]

    result = adapter.parse_jsonl_output("\n".join(jsonl_lines))

    assert result.action_taken == "extended"
    assert result.matched_scripts == ["tests/auth.spec.ts"]
    assert result.test_command == "npx playwright test tests/auth.spec.ts"
    assert result.summary == "Added empty credential test"
    assert result.token_usage.input_tokens == 1200
    assert result.token_usage.cached_input_tokens == 300
    assert result.token_usage.output_tokens == 250
    assert result.token_usage.total_tokens == 1450
    assert result.raw_events_count == 3


def test_parse_jsonl_output_raises_on_error_event(test_settings: Settings) -> None:
    adapter = CodexAdapter(test_settings)
    jsonl = json.dumps({"type": "error", "message": "Model quota exceeded"})

    with pytest.raises(CodexExecutionError, match="Model quota exceeded"):
        adapter.parse_jsonl_output(jsonl)


def test_run_codex_invokes_codex_exec_non_interactively(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    adapter = CodexAdapter(test_settings)
    mock_proc = MagicMock(
        returncode=0,
        stdout=json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": '{"action_taken": "reused", "matched_scripts": ["tests/auth.spec.ts"], "test_command": "npx playwright test", "summary": "Existing coverage sufficient"}',
                },
            }
        ),
        stderr="",
    )

    with patch("app.services.codex_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        res = adapter.run_codex(tmp_path, sample_job_request)

    assert res.action_taken == "reused"
    cmd = run_mock.call_args[0][0]
    assert cmd[:11] == [
        "codex",
        "-a",
        "never",
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--model",
        "gpt-6-luna",
        "--cd",
    ]
    assert cmd[11] == str(tmp_path)


def test_run_codex_timeout_raises(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    adapter = CodexAdapter(test_settings)
    with patch(
        "app.services.codex_adapter.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="codex", timeout=10),
    ):
        with pytest.raises(CodexExecutionError, match="timed out"):
            adapter.run_codex(tmp_path, sample_job_request)


def test_build_prompt_preserves_failure_context_and_aria_snapshot(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
) -> None:
    adapter = CodexAdapter(test_settings)
    prompt = adapter.build_prompt(
        sample_job_request,
        failure_context="X" * 4000,
        aria_snapshot='- button "Sign In"\n- textbox "Username"',
    )

    assert "Previous Test Execution Failure Output:" in prompt
    assert "Captured Page ARIA Snapshot on Failure" in prompt
    assert '- button "Sign In"' in prompt
    assert "transient loading items" in prompt
    assert "normalize consecutive whitespace" in prompt

