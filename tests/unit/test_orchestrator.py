from pathlib import Path
from unittest.mock import MagicMock

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    GitResult,
    JobCreateRequest,
    JobStatus,
    TokenUsage,
)
from app.config import Settings
from app.db.repository import JobRepository
from app.services.codex_adapter import CodexAdapter, CodexResponse
from app.services.gemini_adapter import GeminiAdapter
from app.services.orchestrator import JobOrchestrator


def test_orchestrator_retries_once_and_completes_with_push(
    test_settings: Settings,
    repository: JobRepository,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    job = repository.create_job("job-1", test_settings.codex_model, sample_job_request)

    git_manager = MagicMock()
    git_manager.prepare_workspace.return_value = tmp_path / "repo"
    git_manager.get_changed_files.return_value = [
        GeneratedFileInfo(path="tests/auth.spec.ts", change_type="modified")
    ]
    git_manager.commit_and_push.return_value = GitResult(
        commit_id="deadbeef", push_status="pushed", branch=sample_job_request.branch
    )

    codex_adapter = MagicMock()
    codex_adapter.run_codex.side_effect = [
        CodexResponse(
            action_taken="extended",
            matched_scripts=["tests/auth.spec.ts"],
            test_command="npx playwright test tests/auth.spec.ts",
            summary="Initial script update",
            token_usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            raw_events_count=2,
        ),
        CodexResponse(
            action_taken="extended",
            matched_scripts=["tests/auth.spec.ts"],
            test_command="npx playwright test tests/auth.spec.ts",
            summary="Fixed selector wait",
            token_usage=TokenUsage(input_tokens=80, output_tokens=40, total_tokens=120),
            raw_events_count=2,
        ),
    ]

    validator = MagicMock()
    validator.capture_failure_aria_snapshot.return_value = '- link "PIM"\n- button "Login"'
    validator.run_tests.side_effect = [
        ExecutionResult(
            passed=False,
            exit_code=1,
            command="npx playwright test tests/auth.spec.ts",
            output_summary="Locator timeout",
        ),
        ExecutionResult(
            passed=True,
            exit_code=0,
            command="npx playwright test tests/auth.spec.ts",
            total_tests=4,
            passed_tests=4,
            output_summary="4 passed",
        ),
    ]

    orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=repository,
        git_manager=git_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )
    orchestrator.execute_job(job.job_id, sample_job_request)

    stored = repository.get_job(job.job_id)
    assert stored is not None
    assert stored.status == JobStatus.COMPLETED
    assert stored.retries_used == 1
    assert stored.token_usage is not None
    assert stored.token_usage.total_tokens == 270
    assert stored.git_result is not None
    assert stored.git_result.commit_id == "deadbeef"
    assert stored.git_result.push_status == "pushed"
    git_manager.cleanup_workspace.assert_called_once_with(job.job_id)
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

    git_manager = MagicMock()
    git_manager.prepare_workspace.return_value = tmp_path / "repo"
    git_manager.get_changed_files.return_value = [
        GeneratedFileInfo(path="tests/auth.spec.ts", change_type="modified")
    ]
    git_manager.commit_and_push.return_value = GitResult(
        commit_id="feed1234", push_status="pushed", branch=sample_job_request.branch
    )

    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="reused",
        matched_scripts=["tests/auth.spec.ts"],
        test_command="npx playwright test tests/auth.spec.ts",
        summary="Passed first try",
        token_usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
        raw_events_count=1,
    )

    validator = MagicMock()
    validator.run_tests.return_value = ExecutionResult(
        passed=True,
        exit_code=0,
        command="npx playwright test tests/auth.spec.ts",
        total_tests=1,
        passed_tests=1,
    )

    orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=repository,
        git_manager=git_manager,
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

