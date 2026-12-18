import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.api.schemas import JobCreateRequest
from app.config import Settings
from app.services.gemini_adapter import GeminiAdapter, GeminiExecutionError


def test_parse_json_output_extracts_model_stats_and_structured_json(
    test_settings: Settings,
) -> None:
    adapter = GeminiAdapter(test_settings)
    payload = {
        "response": (
            "Created orangehrm spec.\n"
            "```json\n"
            '{"action_taken": "generated", '
            '"matched_scripts": ["tests/orangehrm.spec.js"], '
            '"test_command": "npx playwright test tests/orangehrm.spec.js", '
            '"summary": "Generated OrangeHRM PIM navigation test"}\n'
            "```"
        ),
        "stats": {
            "models": {
                "gemini-2.5-flash": {
                    "tokens": {
                        "prompt": 4200,
                        "cached": 1800,
                        "candidates": 310,
                    }
                }
            }
        },
        "error": None,
    }

    result = adapter.parse_json_output(json.dumps(payload))

    assert result.action_taken == "generated"
    assert result.matched_scripts == ["tests/orangehrm.spec.js"]
    assert result.test_command == "npx playwright test tests/orangehrm.spec.js"
    assert result.summary == "Generated OrangeHRM PIM navigation test"
    assert result.token_usage.input_tokens == 4200
    assert result.token_usage.cached_input_tokens == 1800
    assert result.token_usage.output_tokens == 310
    assert result.token_usage.total_tokens == 4510
    assert result.raw_events_count == 1


def test_parse_json_output_supports_flat_stats_and_prefixed_logs(
    test_settings: Settings,
) -> None:
    adapter = GeminiAdapter(test_settings)
    raw = (
        "Loaded cached credentials.\n"
        + json.dumps(
            {
                "response": '{"action_taken": "reused", "matched_scripts": ["tests/auth.spec.ts"], "test_command": "npx playwright test", "summary": "Reused existing test"}',
                "stats": {
                    "promptTokens": 900,
                    "cachedTokens": 400,
                    "completionTokens": 120,
                },
            }
        )
    )

    result = adapter.parse_json_output(raw)

    assert result.action_taken == "reused"
    assert result.token_usage.input_tokens == 900
    assert result.token_usage.cached_input_tokens == 400
    assert result.token_usage.output_tokens == 120
    assert result.token_usage.total_tokens == 1020


def test_parse_json_output_raises_on_error_field(test_settings: Settings) -> None:
    adapter = GeminiAdapter(test_settings)
    raw = json.dumps({"error": {"message": "API quota exceeded"}})

    with pytest.raises(GeminiExecutionError, match="API quota exceeded"):
        adapter.parse_json_output(raw)


def test_run_gemini_invokes_headless_cli(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    gemini_settings = test_settings.model_copy(
        update={
            "agent_provider": "gemini",
            "gemini_bin": "gemini",
            "gemini_model": "gemini-2.5-flash",
        }
    )
    adapter = GeminiAdapter(gemini_settings)
    mock_proc = MagicMock(
        returncode=0,
        stdout=json.dumps(
            {
                "response": '{"action_taken": "generated", "matched_scripts": ["tests/login.spec.js"], "test_command": "npx playwright test tests/login.spec.js", "summary": "Generated login test"}',
                "stats": {"promptTokens": 1000, "completionTokens": 150},
            }
        ),
        stderr="",
    )

    with patch("app.services.gemini_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        res = adapter.run_codex(tmp_path, sample_job_request)

    assert res.action_taken == "generated"
    cmd = run_mock.call_args[0][0]
    assert cmd[:6] == [
        "gemini",
        "--yolo",
        "--output-format",
        "json",
        "--model",
        "gemini-2.5-flash",
    ]
    assert cmd[6] == "--prompt"
    assert run_mock.call_args.kwargs["cwd"] == str(tmp_path)


def test_run_gemini_timeout_raises(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    adapter = GeminiAdapter(test_settings)
    with patch(
        "app.services.gemini_adapter.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="gemini", timeout=10),
    ):
        with pytest.raises(GeminiExecutionError, match="timed out"):
            adapter.run_codex(tmp_path, sample_job_request)


def test_run_gemini_forwards_playwright_mcp_prompt_flag(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    adapter = GeminiAdapter(test_settings.model_copy(update={"agent_provider": "gemini"}))
    mock_proc = MagicMock(
        returncode=0,
        stdout=json.dumps(
            {
                "response": '{"action_taken": "generated", "matched_scripts": ["tests/generated_test.spec.js"], "test_command": "npx playwright test", "summary": "ok"}',
                "stats": {},
            }
        ),
        stderr="",
    )

    with patch("app.services.gemini_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        adapter.run_codex(tmp_path, sample_job_request, use_playwright_mcp=True)

    cmd = run_mock.call_args[0][0]
    assert cmd[6] == "--prompt"
    assert "Live Browser Inspection (Playwright MCP):" in cmd[7]

