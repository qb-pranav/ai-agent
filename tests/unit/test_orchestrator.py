from pathlib import Path
from unittest.mock import MagicMock

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    JobCreateRequest,
    JobStatus,
    TokenUsage,
)
from app.config import Settings
from app.db.repository import JobRepository
from app.services.codex_adapter import CodexAdapter, CodexResponse
from app.services.gemini_adapter import GeminiAdapter
from app.services.orchestrator import JobOrchestrator


def test_orchestrator_retries_with_aria_snapshot_and_stores_generated_code(
    test_settings: Settings,
    repository: JobRepository,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    job = repository.create_job("job-1", test_settings.codex_model, sample_job_request)

    initial_script = "test('broken', async () => {});\n"
    fixed_script = (
        "test('fixed', async ({ page }) => {\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "});\n"
    )

    workspace_manager = MagicMock()
    workspace_manager.prepare_workspace.return_value = tmp_path / "ws"
    workspace_manager.snapshot_files.return_value = {}
    workspace_manager.collect_generated_files.side_effect = [
        [GeneratedFileInfo(path="tests/auth.spec.js", change_type="created", content=initial_script)],
        [GeneratedFileInfo(path="tests/auth.spec.js", change_type="created", content=fixed_script)],
    ]

    codex_adapter = MagicMock()
    codex_adapter.run_codex.side_effect = [
        CodexResponse(
            action_taken="generated",
            matched_scripts=["tests/auth.spec.js"],
            test_command="npx playwright test tests/auth.spec.js",
            summary="Initial script",
            token_usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            raw_events_count=2,
        ),
        CodexResponse(
            action_taken="generated",
            matched_scripts=["tests/auth.spec.js"],
            test_command="npx playwright test tests/auth.spec.js",
            summary="Fixed selector wait",
            token_usage=TokenUsage(input_tokens=80, output_tokens=40, total_tokens=120),
            raw_events_count=2,
        ),
    ]

    validator = MagicMock()
    validator.capture_failure_aria_snapshot.return_value = '- link "PIM"\n- button "Login"'
    validator.extract_selectors_map.return_value = {
        "line_2": "getByRole('button', { name: 'Login' })"
    }
    validator.run_tests.side_effect = [
        ExecutionResult(
            passed=False,
            exit_code=1,
            command="npx playwright test tests/auth.spec.js",
            output_summary="Locator timeout",
        ),
        ExecutionResult(
            passed=True,
            exit_code=0,
            command="npx playwright test tests/auth.spec.js",
            total_tests=1,
            passed_tests=1,
            output_summary="1 passed",
        ),
    ]

    orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=repository,
        workspace_manager=workspace_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )
    orchestrator.execute_job(job.job_id, sample_job_request)

    stored = repository.get_job(job.job_id)
    assert stored is not None
    assert stored.status == JobStatus.COMPLETED
    assert stored.message == "Completed"
    assert stored.retries_used == 1
    assert stored.data == fixed_script
    assert stored.code == fixed_script
    assert stored.selectors == {"line_2": "getByRole('button', { name: 'Login' })"}
    assert stored.token_usage is not None
    assert stored.token_usage.total_tokens == 270
    workspace_manager.cleanup_workspace.assert_called_once_with(job.job_id)
    validator.capture_failure_aria_snapshot.assert_called_once()
    retry_call = codex_adapter.run_codex.call_args_list[1]
    assert retry_call.kwargs["aria_snapshot"] == '- link "PIM"\n- button "Login"'


def test_orchestrator_skips_aria_snapshot_when_first_run_passes(
    test_settings: Settings,
    repository: JobRepository,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    job = repository.create_job("job-pass", test_settings.codex_model, sample_job_request)

    workspace_manager = MagicMock()
    workspace_manager.prepare_workspace.return_value = tmp_path / "ws"
    workspace_manager.snapshot_files.return_value = {}
    workspace_manager.collect_generated_files.return_value = [
        GeneratedFileInfo(path="tests/auth.spec.js", change_type="created", content="// ok\n")
    ]

    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="generated",
        matched_scripts=["tests/auth.spec.js"],
        test_command="npx playwright test tests/auth.spec.js",
        summary="Passed first try",
        token_usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
        raw_events_count=1,
    )

    validator = MagicMock()
    validator.extract_selectors_map.return_value = {}
    validator.run_tests.return_value = ExecutionResult(
        passed=True,
        exit_code=0,
        command="npx playwright test tests/auth.spec.js",
        total_tests=1,
        passed_tests=1,
    )

    orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=repository,
        workspace_manager=workspace_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )
    orchestrator.execute_job(job.job_id, sample_job_request)

    validator.capture_failure_aria_snapshot.assert_not_called()


def test_orchestrator_selects_adapter_from_agent_provider(
    test_settings: Settings,
    repository: JobRepository,
) -> None:
    codex_orch = JobOrchestrator(settings=test_settings, repository=repository)
    assert isinstance(codex_orch.codex_adapter, CodexAdapter)

    gemini_settings = test_settings.model_copy(update={"agent_provider": "gemini"})
    gemini_orch = JobOrchestrator(settings=gemini_settings, repository=repository)
    assert isinstance(gemini_orch.codex_adapter, GeminiAdapter)


def test_settings_should_use_playwright_mcp_modes_and_timeouts(test_settings: Settings) -> None:
    assert test_settings.codex_timeout_seconds == 600
    assert test_settings.gemini_timeout_seconds == 600
    assert not test_settings.should_use_playwright_mcp(1)
    assert not test_settings.should_use_playwright_mcp(2)

    off = test_settings.model_copy(
        update={"enable_playwright_mcp": True, "playwright_mcp_mode": "off"}
    )
    assert not off.should_use_playwright_mcp(1)
    assert not off.should_use_playwright_mcp(2)

    always = test_settings.model_copy(
        update={"enable_playwright_mcp": True, "playwright_mcp_mode": "always"}
    )
    assert always.should_use_playwright_mcp(1)
    assert always.should_use_playwright_mcp(2)

    on_retry = test_settings.model_copy(
        update={"enable_playwright_mcp": True, "playwright_mcp_mode": "on_retry"}
    )
    assert not on_retry.should_use_playwright_mcp(1)
    assert on_retry.should_use_playwright_mcp(2)


def test_orchestrator_passes_playwright_mcp_flag_on_retry_only(
    test_settings: Settings,
    repository: JobRepository,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    mcp_settings = test_settings.model_copy(
        update={"enable_playwright_mcp": True, "playwright_mcp_mode": "on_retry"}
    )
    job = repository.create_job("job-mcp", mcp_settings.codex_model, sample_job_request)

    workspace_manager = MagicMock()
    workspace_manager.prepare_workspace.return_value = tmp_path / "ws"
    workspace_manager.snapshot_files.return_value = {}
    workspace_manager.collect_generated_files.return_value = [
        GeneratedFileInfo(path="tests/auth.spec.js", change_type="created", content="// ok\n")
    ]

    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="generated",
        matched_scripts=["tests/auth.spec.js"],
        test_command="npx playwright test tests/auth.spec.js",
        summary="done",
        token_usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        raw_events_count=1,
    )

    validator = MagicMock()
    validator.capture_failure_aria_snapshot.return_value = None
    validator.extract_selectors_map.return_value = {}
    validator.run_tests.side_effect = [
        ExecutionResult(
            passed=False,
            exit_code=1,
            command="npx playwright test tests/auth.spec.js",
            output_summary="fail",
        ),
        ExecutionResult(
            passed=True,
            exit_code=0,
            command="npx playwright test tests/auth.spec.js",
            total_tests=1,
            passed_tests=1,
        ),
    ]

    orchestrator = JobOrchestrator(
        settings=mcp_settings,
        repository=repository,
        workspace_manager=workspace_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )
    orchestrator.execute_job(job.job_id, sample_job_request)

    assert codex_adapter.run_codex.call_args_list[0].kwargs["use_playwright_mcp"] is False
    assert codex_adapter.run_codex.call_args_list[1].kwargs["use_playwright_mcp"] is True


def test_orchestrator_passes_prior_failure_history_across_retries(
    test_settings: Settings,
    repository: JobRepository,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    job = repository.create_job("job-hist", test_settings.codex_model, sample_job_request)

    workspace_manager = MagicMock()
    workspace_manager.prepare_workspace.return_value = tmp_path / "ws"
    workspace_manager.snapshot_files.return_value = {}
    workspace_manager.collect_generated_files.return_value = [
        GeneratedFileInfo(path="tests/auth.spec.js", change_type="created", content="// ok\n")
    ]

    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="generated",
        matched_scripts=["tests/auth.spec.js"],
        test_command="npx playwright test tests/auth.spec.js",
        summary="done",
        token_usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        raw_events_count=1,
    )

    validator = MagicMock()
    validator.capture_failure_aria_snapshot.return_value = None
    validator.extract_selectors_map.return_value = {}
    validator.run_tests.side_effect = [
        ExecutionResult(
            passed=False,
            exit_code=1,
            command="npx playwright test tests/auth.spec.js",
            output_summary="Error: strict mode violation\nLocator: locator('.chip i')",
        ),
        ExecutionResult(
            passed=False,
            exit_code=1,
            command="npx playwright test tests/auth.spec.js",
            output_summary="Error: element(s) not found\n- waiting for getByText('Missing')",
        ),
        ExecutionResult(
            passed=True,
            exit_code=0,
            command="npx playwright test tests/auth.spec.js",
            total_tests=1,
            passed_tests=1,
        ),
    ]

    orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=repository,
        workspace_manager=workspace_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )
    orchestrator.execute_job(job.job_id, sample_job_request)

    # Attempt 2 (retry 1) has no earlier history beyond failure_context
    assert codex_adapter.run_codex.call_args_list[1].kwargs["previous_failures"] is None
    # Attempt 3 (retry 2) receives Attempt 1's concise summary
    retry2_hist = codex_adapter.run_codex.call_args_list[2].kwargs["previous_failures"]
    assert retry2_hist == ["Attempt 1: Error: strict mode violation | Locator: locator('.chip i')"]
