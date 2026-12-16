import logging
from typing import Optional, Union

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
from app.services.codex_adapter import CodexAdapter
from app.services.gemini_adapter import GeminiAdapter
from app.services.git_manager import GitManager
from app.services.reporting import merge_token_usage
from app.services.script_validator import ScriptValidator

logger = logging.getLogger(__name__)

AgentAdapter = Union[CodexAdapter, GeminiAdapter]


def build_agent_adapter(settings: Settings) -> AgentAdapter:
    if settings.agent_provider == "gemini":
        return GeminiAdapter(settings)
    return CodexAdapter(settings)


class JobOrchestrator:
    """Coordinates workspace setup, AI CLI execution, validation, test runs, and Git push."""

    def __init__(
        self,
        settings: Settings,
        repository: JobRepository,
        git_manager: Optional[GitManager] = None,
        codex_adapter: Optional[AgentAdapter] = None,
        script_validator: Optional[ScriptValidator] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.git_manager = git_manager or GitManager(settings)
        self.codex_adapter = codex_adapter or build_agent_adapter(settings)
        self.script_validator = script_validator or ScriptValidator(settings)

    def execute_job(self, job_id: str, request: JobCreateRequest) -> None:
        total_tokens = TokenUsage()
        retries_used = 0
        changed_files: list[GeneratedFileInfo] = []
        execution_result: Optional[ExecutionResult] = None
        git_result: Optional[GitResult] = None

        try:
            repo_dir = self.git_manager.prepare_workspace(
                job_id=job_id,
                repo_url=request.repo_url,
                branch=request.branch,
            )

            codex_res = self.codex_adapter.run_codex(repo_dir, request)
            total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

            changed_files = self.git_manager.get_changed_files(repo_dir)
            self.script_validator.validate_changed_files(changed_files)

            test_command = request.test_command or codex_res.test_command
            base_url = request.base_url or (
                request.target_environment
                if request.target_environment.startswith(("http://", "https://"))
                else None
            )

            execution_result = self.script_validator.run_tests(
                repo_dir=repo_dir,
                command=test_command,
                framework=request.framework,
                base_url=base_url,
            )

            while not execution_result.passed and retries_used < self.settings.max_retries:
                retries_used += 1
                logger.info("Job %s retrying Codex fix (%d/%d)", job_id, retries_used, self.settings.max_retries)
                raw_snapshot = self.script_validator.capture_failure_aria_snapshot(
                    repo_dir=repo_dir,
                    execution_result=execution_result,
                    base_url=base_url,
                )
                aria_snapshot = (
                    raw_snapshot.strip()
                    if isinstance(raw_snapshot, str) and raw_snapshot.strip()
                    else None
                )
                if aria_snapshot:
                    execution_result.aria_snapshot = aria_snapshot

                codex_res = self.codex_adapter.run_codex(
                    repo_dir,
                    request,
                    failure_context=execution_result.output_summary,
                    aria_snapshot=aria_snapshot,
                )
                total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

                changed_files = self.git_manager.get_changed_files(repo_dir)
                self.script_validator.validate_changed_files(changed_files)

                test_command = request.test_command or codex_res.test_command or test_command
                execution_result = self.script_validator.run_tests(
                    repo_dir=repo_dir,
                    command=test_command,
                    framework=request.framework,
                    base_url=base_url,
                )

            if not execution_result.passed:
                self.repository.complete_job(
                    job_id,
                    status=JobStatus.FAILED,
                    action_taken=codex_res.action_taken,
                    matched_scripts=codex_res.matched_scripts,
                    generated_files=changed_files,
                    execution_result=execution_result,
                    git_result=GitResult(branch=request.branch, push_status="not_pushed"),
                    token_usage=total_tokens,
                    retries_used=retries_used,
                    error=f"Tests failed with exit code {execution_result.exit_code}",
                    metadata={"codex_summary": codex_res.summary},
                )
                return

            commit_message = f"chore(qa): {codex_res.action_taken} automation scripts for job {job_id}"
            git_result = self.git_manager.commit_and_push(
                repo_dir=repo_dir,
                branch=request.branch,
                commit_message=commit_message,
                files=changed_files,
            )

            final_status = (
                JobStatus.FAILED if git_result.push_status == "failed" else JobStatus.COMPLETED
            )
            error_msg = (
                "Git push failed after successful test execution"
                if git_result.push_status == "failed"
                else None
            )

            self.repository.complete_job(
                job_id,
                status=final_status,
                action_taken=codex_res.action_taken,
                matched_scripts=codex_res.matched_scripts,
                generated_files=changed_files,
                execution_result=execution_result,
                git_result=git_result,
                token_usage=total_tokens,
                retries_used=retries_used,
                error=error_msg,
                metadata={"codex_summary": codex_res.summary},
            )
        except Exception as exc:
            logger.exception("Job %s failed with error: %s", job_id, exc)
            self.repository.complete_job(
                job_id,
                status=JobStatus.FAILED,
                generated_files=changed_files,
                execution_result=execution_result,
                git_result=git_result,
                token_usage=total_tokens,
                retries_used=retries_used,
                error=str(exc),
            )
        finally:
            self.git_manager.cleanup_workspace(job_id)

