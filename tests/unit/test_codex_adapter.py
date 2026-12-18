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
    assert "/Searching|Loading/i" in prompt
    assert "normalize consecutive whitespace on BOTH sides" in prompt
    assert "Keep already-passing earlier steps unchanged" in prompt
    assert "CSS `::before` pseudo-elements" in prompt
    assert "CSS `::after` pseudo-elements" in prompt
    assert "Never hardcode counts, names, IDs, dates" in prompt
    assert "confirm the change you describe in your summary is actually present" in prompt
    assert "Live Browser Inspection (Playwright MCP):" not in prompt


def test_build_prompt_includes_playwright_mcp_instructions_when_enabled(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
) -> None:
    adapter = CodexAdapter(test_settings)
    initial_prompt = adapter.build_prompt(sample_job_request, use_playwright_mcp=True)
    assert "Live Browser Inspection (Playwright MCP):" in initial_prompt
    assert "walk through the target URL and steps live" in initial_prompt
    assert "CSS `::after` pseudo-elements" in initial_prompt
    assert "tests/generated_test.spec.js" in initial_prompt

    retry_prompt = adapter.build_prompt(
        sample_job_request,
        failure_context="Error: timeout",
        use_playwright_mcp=True,
        previous_failures=["Attempt 1: Error: strict mode violation"],
    )
    assert "Make minimal targeted edits to fix only the failing step" in retry_prompt
    assert "`browser_evaluate` to inspect the element's `outerHTML`" in retry_prompt
    assert "Earlier Failed Attempts (do NOT repeat these failed locators or approaches):" in retry_prompt
    assert "- Attempt 1: Error: strict mode violation" in retry_prompt


def test_build_prompt_includes_batch_info_verified_script_and_failure_dom(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
) -> None:
    adapter = CodexAdapter(test_settings)
    batch1 = adapter.build_prompt(sample_job_request, batch_info=(1, 3))
    assert "Incremental Batch Generation (Batch 1 of 3):" in batch1
    assert "without adding `(Batch 1)`" in batch1
    assert "Do NOT invent or include future steps" in batch1

    batch2 = adapter.build_prompt(
        sample_job_request,
        batch_info=(2, 3),
        verified_script="test('x', async ({ page }) => {\n  await page.goto('/');\n});",
        failure_dom_html='<span class="oxd-chip">Pending Approval<i class="bi-x"></i></span>',
    )
    assert "Incremental Batch Generation (Batch 2 of 3):" in batch2
    assert "LOCKED" in batch2
    assert "await page.goto('/');" in batch2
    assert "Captured Live DOM HTML Snippet on Failure" in batch2
    assert '<span class="oxd-chip">Pending Approval<i class="bi-x"></i></span>' in batch2

    batch2_retry = adapter.build_prompt(
        sample_job_request,
        batch_info=(2, 3),
        failure_context="Error: failed line",
        verified_script="should not be emitted on retry",
    )
    assert "Incremental Batch Retry (Batch 2 of 3):" in batch2_retry
    assert "Do NOT rewrite Batch 2 from scratch" in batch2_retry
    assert "should not be emitted on retry" not in batch2_retry


def test_run_codex_playwright_mcp_override_depends_on_config_toml(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    adapter = CodexAdapter(test_settings)
    mock_proc = MagicMock(
        returncode=0,
        stdout=json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": '{"action_taken": "generated", "matched_scripts": ["tests/generated_test.spec.js"], "test_command": "npx playwright test", "summary": "ok"}',
                },
            }
        ),
        stderr="",
    )

    # Without [mcp_servers.playwright] in config.toml, no -c override is passed.
    with patch("app.services.codex_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        adapter.run_codex(tmp_path, sample_job_request, use_playwright_mcp=False)
    assert "-c" not in run_mock.call_args[0][0]

    # With [mcp_servers.playwright] configured, -c explicitly toggles enabled=false/true.
    (codex_home / "config.toml").write_text(
        '[mcp_servers.playwright]\ncommand = "playwright-mcp"\nargs = ["--headless"]\n',
        encoding="utf-8",
    )
    with patch("app.services.codex_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        adapter.run_codex(tmp_path, sample_job_request, use_playwright_mcp=False)
    cmd_off = run_mock.call_args[0][0]
    assert "-c" in cmd_off
    assert "mcp_servers.playwright.enabled=false" in cmd_off
    assert "Live Browser Inspection (Playwright MCP):" not in cmd_off[-1]

    with patch("app.services.codex_adapter.subprocess.run", return_value=mock_proc) as run_mock:
        adapter.run_codex(tmp_path, sample_job_request, use_playwright_mcp=True)
    cmd_on = run_mock.call_args[0][0]
    assert "-c" in cmd_on
    assert "mcp_servers.playwright.enabled=true" in cmd_on
    assert "Live Browser Inspection (Playwright MCP):" in cmd_on[-1]

